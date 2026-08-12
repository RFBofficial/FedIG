import math

import numpy as np
import torch

from layerwise_cosine import cosine_similarity


def resolve_active_attack_labels(
    clients,
    identity_labels,
    attack_method,
):
    """Return whether each participating client attacked in this round."""
    if len(clients) != len(identity_labels):
        raise ValueError("clients and identity_labels must have the same length")

    active_attack_labels = []
    for client, identity_label in zip(clients, identity_labels):
        is_malicious_identity = bool(identity_label)
        if not is_malicious_identity:
            attack_active = False
        elif attack_method == "ACE":
            attack_active = bool(
                getattr(
                    client,
                    "submitted_malicious_update",
                    getattr(client, "used_ace", False),
                )
            )
        else:
            attack_active = True
        active_attack_labels.append(int(attack_active))

    return active_attack_labels


def model_update_vector(reference_model, client_model):
    """Flatten client parameters minus the corresponding server parameters."""
    reference_parameters = dict(reference_model.named_parameters())
    client_parameters = dict(client_model.named_parameters())

    if reference_parameters.keys() != client_parameters.keys():
        raise ValueError("Reference and client model parameter names differ")

    updates = []
    for name, reference_parameter in reference_parameters.items():
        client_parameter = client_parameters[name]
        if reference_parameter.shape != client_parameter.shape:
            raise ValueError(
                f"Parameter shape differs for {name}: "
                f"{tuple(reference_parameter.shape)} != "
                f"{tuple(client_parameter.shape)}"
            )
        updates.append(
            (
                client_parameter.detach()
                - reference_parameter.detach().to(client_parameter.device)
            ).reshape(-1)
        )

    if not updates:
        raise ValueError("Models do not contain trainable parameters")
    return torch.cat(updates)


def contribution_values_to_float_list(
    values,
    metric_name,
    decimal_places=6,
):
    """Convert one-dimensional metric values to CSV-safe real scalars."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().reshape(-1).tolist()
    else:
        values = np.asarray(values).reshape(-1).tolist()

    result = []
    for value in values:
        if np.iscomplexobj(value):
            if not math.isclose(
                float(np.imag(value)),
                0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"{metric_name} contains a non-zero imaginary component"
                )
            value = np.real(value)

        scalar = float(value)
        if math.isfinite(scalar):
            scalar = round(scalar, decimal_places)
        result.append(scalar)

    return result


def compute_gradient_cosine_similarities(client_updates):
    """Compare each accepted update with their mean update."""
    if client_updates.ndim != 2:
        raise ValueError("client_updates must have shape [clients, parameters]")
    if client_updates.shape[0] == 0:
        return torch.empty(0, dtype=client_updates.dtype)

    with torch.no_grad():
        reference_update = client_updates.mean(dim=0)
        return torch.stack([
            cosine_similarity(update, reference_update)
            for update in client_updates
        ]).detach().cpu()


def compute_cgsv_values(client_updates, eps=1e-12):
    """Compute the paper's efficient cosine gradient Shapley approximation.

    Each finite, non-zero client update is normalized independently before
    constructing the grand-coalition direction. Invalid and zero updates keep
    a contribution value of zero and are excluded from that direction.
    """
    if client_updates.ndim != 2:
        raise ValueError("client_updates must have shape [clients, parameters]")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    client_count = client_updates.shape[0]
    if client_count == 0:
        return {
            "values": torch.empty(0, dtype=client_updates.dtype),
            "method": "approximate_cosine_gradient_shapley",
            "fallback_reason": "no_contribution_clients",
            "invalid_indices": [],
            "zero_update_indices": [],
        }

    with torch.no_grad():
        finite_rows = torch.isfinite(client_updates).all(dim=1)
        safe_updates = torch.where(
            finite_rows.unsqueeze(1),
            client_updates,
            torch.zeros_like(client_updates),
        )
        update_norms = torch.norm(safe_updates, p=2, dim=1)
        nonzero_rows = update_norms > eps
        valid_rows = finite_rows & nonzero_rows

        normalized_updates = torch.zeros_like(safe_updates)
        normalized_updates[valid_rows] = (
            safe_updates[valid_rows]
            / update_norms[valid_rows].unsqueeze(1)
        )
        values = torch.zeros(
            client_count,
            device=client_updates.device,
            dtype=client_updates.dtype,
        )

        fallback_reasons = []
        invalid_indices = (
            torch.nonzero(~finite_rows, as_tuple=False)
            .reshape(-1)
            .cpu()
            .tolist()
        )
        zero_update_indices = (
            torch.nonzero(finite_rows & ~nonzero_rows, as_tuple=False)
            .reshape(-1)
            .cpu()
            .tolist()
        )
        if invalid_indices:
            fallback_reasons.append(
                "nonfinite_update_indices="
                + ",".join(str(index) for index in invalid_indices)
            )
        if zero_update_indices:
            fallback_reasons.append(
                "zero_update_indices="
                + ",".join(str(index) for index in zero_update_indices)
            )

        if bool(valid_rows.any().item()):
            grand_coalition_update = normalized_updates[valid_rows].sum(dim=0)
            grand_coalition_norm = torch.norm(
                grand_coalition_update
            )
            if bool((grand_coalition_norm > eps).item()):
                values[valid_rows] = torch.matmul(
                    normalized_updates[valid_rows],
                    grand_coalition_update / grand_coalition_norm,
                )
                values = torch.clamp(values, min=-1.0, max=1.0)
            else:
                fallback_reasons.append("zero_grand_coalition_direction")
        else:
            fallback_reasons.append("no_valid_nonzero_updates")

    return {
        "values": values.detach().cpu(),
        "method": "approximate_cosine_gradient_shapley",
        "fallback_reason": ";".join(fallback_reasons),
        "invalid_indices": invalid_indices,
        "zero_update_indices": zero_update_indices,
    }


def compute_validation_loo_metrics(
    clients,
    utility_function,
):
    """Compute validation leave-one-out contribution values."""
    client_count = len(clients)
    if client_count == 0:
        raise ValueError("At least one accepted client is required")

    utility_cache = {}

    def coalition_value(mask):
        if mask not in utility_cache:
            coalition = [
                clients[index]
                for index in range(client_count)
                if mask & (1 << index)
            ]
            utility_cache[mask] = float(utility_function(coalition))
        return utility_cache[mask]

    full_mask = (1 << client_count) - 1
    full_value = coalition_value(full_mask)
    loo_values = np.zeros(client_count, dtype=np.float64)
    for client_index in range(client_count):
        without_client_mask = full_mask ^ (1 << client_index)
        loo_values[client_index] = (
            full_value - coalition_value(without_client_mask)
        )

    return {
        "loo_values": loo_values,
        "full_validation_accuracy": full_value,
        "coalitions_evaluated": len(utility_cache),
    }


def compute_validation_mc_shapley_metrics(
    clients,
    utility_function,
    samples,
    seed,
):
    """Estimate validation Shapley values with sampled permutations."""
    client_count = len(clients)
    if client_count == 0:
        raise ValueError("At least one accepted client is required")

    samples = int(samples)
    if samples <= 0:
        raise ValueError("mc_shapley_samples must be a positive integer")

    rng = np.random.default_rng(int(seed))
    utility_cache = {}

    def coalition_value(mask):
        if mask not in utility_cache:
            coalition = [
                clients[index]
                for index in range(client_count)
                if mask & (1 << index)
            ]
            utility_cache[mask] = float(utility_function(coalition))
        return utility_cache[mask]

    values = np.zeros(client_count, dtype=np.float64)
    for _ in range(samples):
        permutation = rng.permutation(client_count)
        current_mask = 0
        current_value = coalition_value(current_mask)
        for client_index in permutation:
            next_mask = current_mask | (1 << int(client_index))
            next_value = coalition_value(next_mask)
            values[int(client_index)] += next_value - current_value
            current_mask = next_mask
            current_value = next_value

    values /= float(samples)
    full_mask = (1 << client_count) - 1
    return {
        "mc_shapley_values": values,
        "method": "monte_carlo_validation_shapley",
        "samples": samples,
        "seed": int(seed),
        "coalitions_evaluated": len(utility_cache),
        "full_validation_accuracy": coalition_value(full_mask),
        "baseline_validation_accuracy": coalition_value(0),
    }

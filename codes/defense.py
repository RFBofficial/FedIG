from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np
import torch


SUPPORTED_DEFENSE_METHODS = (
    "FedIG",
    "none",
    "Multi-Krum",
    "Trimmed-Mean",
    "Foolsgold",
    "SignGuard",
    "CosDefense",
)

IMPLEMENTED_DEFENSE_METHODS = {
    "FedIG",
    "none",
    "Multi-Krum",
    "Trimmed-Mean",
    "Foolsgold",
    "SignGuard",
    "CosDefense",
}

_DEFENSE_METHOD_ALIASES = {
    "fedig": "FedIG",
    "none": "none",
    "no-defense": "none",
    "nodefense": "none",
    "multi-krum": "Multi-Krum",
    "multikrum": "Multi-Krum",
    "trimmed-mean": "Trimmed-Mean",
    "trimmedmean": "Trimmed-Mean",
    "trmean": "Trimmed-Mean",
    "foolsgold": "Foolsgold",
    "signguard": "SignGuard",
    "cosdefense": "CosDefense",
}


@dataclass
class DefenseResult:
    method: str
    accepted_clients: List[Any]
    predicted_labels: np.ndarray
    scores: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def normalize_defense_method(method):
    if method is None:
        method = "FedIG"
    normalized_key = str(method).strip().lower().replace("_", "-")
    normalized_method = _DEFENSE_METHOD_ALIASES.get(normalized_key)
    if normalized_method is None:
        raise ValueError(
            f"Unsupported defense_method={method!r}. Supported methods: "
            + ", ".join(SUPPORTED_DEFENSE_METHODS)
        )
    return normalized_method


def ensure_defense_implemented(method):
    normalized_method = normalize_defense_method(method)
    if normalized_method not in IMPLEMENTED_DEFENSE_METHODS:
        raise NotImplementedError(
            f"Defense method {normalized_method!r} is registered but not "
            "implemented yet. Its selection entry is reserved for the "
            "corresponding defense implementation."
        )
    return normalized_method


def resolve_configured_defense_method(
    configured_method=None,
    aggregation_mode="fedavg",
):
    if configured_method is None:
        configured_method = (
            "FedIG"
            if "fedig" in str(aggregation_mode).lower()
            else "none"
        )
    return ensure_defense_implemented(configured_method)


def apply_passthrough_defense(clients: Sequence[Any]):
    accepted_clients = list(clients)
    return DefenseResult(
        method="none",
        accepted_clients=accepted_clients,
        predicted_labels=np.zeros(len(accepted_clients), dtype=int),
        metadata={"reason": "defense_disabled"},
    )


def _validate_update_sequence(updates):
    if not updates:
        raise ValueError("updates must contain at least one client update")

    first_update = updates[0]
    if isinstance(first_update, torch.Tensor):
        expected_shape = first_update.shape
        for index, update in enumerate(updates):
            if not isinstance(update, torch.Tensor):
                raise TypeError(
                    "All updates must have the same Tensor or mapping type"
                )
            if update.shape != expected_shape:
                raise ValueError(
                    f"Update {index} has shape {tuple(update.shape)}, "
                    f"expected {tuple(expected_shape)}"
                )
        return

    if not isinstance(first_update, Mapping):
        raise TypeError(
            "Each update must be a torch.Tensor or a parameter mapping"
        )

    expected_keys = list(first_update.keys())
    if not expected_keys:
        raise ValueError("Parameter update mappings cannot be empty")
    for index, update in enumerate(updates):
        if not isinstance(update, Mapping):
            raise TypeError(
                "All updates must have the same Tensor or mapping type"
            )
        if list(update.keys()) != expected_keys:
            raise ValueError(
                f"Update {index} parameter keys or key order differ"
            )
        for key in expected_keys:
            if not isinstance(update[key], torch.Tensor):
                raise TypeError(
                    f"Update parameter {key!r} must be a torch.Tensor"
                )
            if update[key].shape != first_update[key].shape:
                raise ValueError(
                    f"Update {index} parameter {key!r} has shape "
                    f"{tuple(update[key].shape)}, expected "
                    f"{tuple(first_update[key].shape)}"
                )


def flatten_update(update):
    if isinstance(update, torch.Tensor):
        return update.detach().reshape(-1)
    if isinstance(update, Mapping):
        return torch.cat([
            tensor.detach().reshape(-1)
            for tensor in update.values()
        ])
    raise TypeError(
        "update must be a torch.Tensor or a parameter mapping"
    )


def unflatten_update(flat_update, template):
    flat_update = flat_update.reshape(-1)
    if isinstance(template, torch.Tensor):
        if flat_update.numel() != template.numel():
            raise ValueError("Flat update size does not match Tensor template")
        return flat_update.reshape_as(template).to(
            device=template.device,
            dtype=template.dtype,
        )

    if not isinstance(template, Mapping):
        raise TypeError(
            "template must be a torch.Tensor or a parameter mapping"
        )

    restored_items = []
    offset = 0
    for key, tensor in template.items():
        next_offset = offset + tensor.numel()
        if next_offset > flat_update.numel():
            raise ValueError(
                "Flat update size does not match mapping template"
            )
        restored_items.append((
            key,
            flat_update[offset:next_offset].reshape_as(tensor).to(
                device=tensor.device,
                dtype=tensor.dtype,
            ),
        ))
        offset = next_offset
    if offset != flat_update.numel():
        raise ValueError(
            "Flat update contains extra values beyond mapping template"
        )
    if isinstance(template, OrderedDict):
        return OrderedDict(restored_items)
    return dict(restored_items)


def stack_flattened_updates(updates):
    _validate_update_sequence(updates)
    flattened_updates = [flatten_update(update) for update in updates]
    reference = flattened_updates[0]
    return torch.stack([
        update.to(device=reference.device, dtype=reference.dtype)
        for update in flattened_updates
    ])


def multi_krum(
    updates,
    f,
    select_count=None,
):
    """Aggregate updates with the Multi-Krum rule."""
    update_matrix = stack_flattened_updates(updates)
    n_clients = update_matrix.shape[0]
    f = int(f)
    if f < 0:
        raise ValueError("Multi-Krum f must be non-negative")
    if n_clients <= 2 * f + 2:
        raise ValueError(
            "Multi-Krum requires n > 2f + 2, but received "
            f"n={n_clients}, f={f}"
        )

    neighbor_count = n_clients - f - 2
    if select_count is None:
        select_count = n_clients - f
    select_count = int(select_count)
    maximum_select_count = n_clients - f
    if not 1 <= select_count <= maximum_select_count:
        raise ValueError(
            "Multi-Krum select_count must be between 1 and n - f"
        )

    squared_distances = torch.cdist(
        update_matrix,
        update_matrix,
        p=2,
    ).pow(2)
    squared_distances.fill_diagonal_(float("inf"))
    nearest_distances = torch.topk(
        squared_distances,
        k=neighbor_count,
        dim=1,
        largest=False,
    ).values
    scores = nearest_distances.sum(dim=1)
    selected_indices = torch.topk(
        scores,
        k=select_count,
        largest=False,
    ).indices
    aggregated_flat_update = update_matrix[
        selected_indices
    ].mean(dim=0)

    return (
        unflatten_update(aggregated_flat_update, updates[0]),
        selected_indices.detach().cpu().tolist(),
        scores.detach().cpu(),
    )


def trimmed_mean(
    updates,
    trim_num=None,
    trim_ratio=None,
):
    """Aggregate updates using coordinate-wise Trimmed-Mean."""
    update_matrix = stack_flattened_updates(updates)
    n_clients = update_matrix.shape[0]

    if trim_num is not None and trim_ratio is not None:
        raise ValueError(
            "Specify only one of trim_num or trim_ratio"
        )
    if trim_num is None:
        if trim_ratio is None:
            raise ValueError(
                "Trimmed-Mean requires trim_num or trim_ratio"
            )
        trim_ratio = float(trim_ratio)
        if not 0.0 <= trim_ratio < 0.5:
            raise ValueError(
                "Trimmed-Mean trim_ratio must be in [0, 0.5)"
            )
        trim_num = int(n_clients * trim_ratio)
    else:
        trim_num = int(trim_num)
        if trim_num < 0:
            raise ValueError(
                "Trimmed-Mean trim_num must be non-negative"
            )

    if 2 * trim_num >= n_clients:
        raise ValueError(
            "Trimmed-Mean requires 2 * trim_num < n, but received "
            f"n={n_clients}, trim_num={trim_num}"
        )

    sorted_updates = torch.sort(update_matrix, dim=0).values
    retained_updates = sorted_updates[
        trim_num:n_clients - trim_num
    ]
    aggregated_flat_update = retained_updates.mean(dim=0)
    return (
        unflatten_update(aggregated_flat_update, updates[0]),
        trim_num,
    )

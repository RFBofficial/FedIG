from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

from defense import stack_flattened_updates, unflatten_update


@dataclass(frozen=True)
class FoolsGoldConfig:
    detection_threshold: float = 0.5

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]] = None):
        values = values or {}
        config = cls(
            detection_threshold=float(values.get(
                "foolsgold_detection_threshold",
                cls.detection_threshold,
            )),
        )
        config.validate()
        return config

    def validate(self):
        if (
            not np.isfinite(self.detection_threshold)
            or not 0.0 <= self.detection_threshold <= 1.0
        ):
            raise ValueError(
                "foolsgold_detection_threshold must be in [0, 1]"
            )

    def to_hyperparameters(self):
        return {
            "foolsgold_detection_threshold": self.detection_threshold,
        }


@dataclass
class FoolsGoldDiagnostics:
    client_weights: list
    max_cosine_similarities: list
    detection_threshold: float
    similarity_parameter_name: str
    predicted_malicious_indices: list
    fallback_reason: str = ""

    def to_csv_record(self, predicted_malicious_client_ids):
        return {
            "foolsgold_client_weights": self.client_weights,
            "foolsgold_max_cosine_similarities": (
                self.max_cosine_similarities
            ),
            "foolsgold_detection_threshold": self.detection_threshold,
            "foolsgold_similarity_parameter_name": (
                self.similarity_parameter_name
            ),
            "foolsgold_predicted_malicious_client_ids": list(
                predicted_malicious_client_ids
            ),
            "foolsgold_fallback_reason": self.fallback_reason,
        }


def _append_fallback(fallback_reasons, reason):
    if reason and reason not in fallback_reasons:
        fallback_reasons.append(reason)


def _as_history_matrix(history_vectors, reference):
    if isinstance(history_vectors, torch.Tensor):
        history_matrix = history_vectors.detach()
    else:
        if not history_vectors:
            raise ValueError(
                "FoolsGold requires at least one history vector"
            )
        history_matrix = torch.stack([
            vector.detach().reshape(-1)
            for vector in history_vectors
        ])

    if history_matrix.ndim != 2:
        raise ValueError(
            "FoolsGold history must have shape [clients, parameters]"
        )
    return history_matrix.to(
        device=reference.device,
        dtype=torch.float64,
    )


def compute_foolsgold_weights(history_vectors):
    """Port the original FoolsGold pardoning and logit weight sequence."""
    if isinstance(history_vectors, torch.Tensor):
        history_matrix = history_vectors.detach()
    else:
        if not history_vectors:
            raise ValueError(
                "FoolsGold requires at least one history vector"
            )
        history_matrix = torch.stack([
            vector.detach().reshape(-1)
            for vector in history_vectors
        ])

    if history_matrix.ndim != 2:
        raise ValueError(
            "FoolsGold history must have shape [clients, parameters]"
        )
    if history_matrix.shape[0] == 0 or history_matrix.shape[1] == 0:
        raise ValueError(
            "FoolsGold history must contain clients and parameters"
        )

    history_array = (
        history_matrix
        .to(device="cpu", dtype=torch.float64)
        .numpy()
    )
    finite_rows = np.isfinite(history_array).all(axis=1)
    sanitized_history = np.where(
        np.isfinite(history_array),
        history_array,
        0.0,
    )

    # Use the same implementation as deep-fg/fg/foolsgold.py. Tiny
    # diagonal rounding differences are amplified by pardoning and logit.
    cosine_matrix = (
        cosine_similarity(sanitized_history)
        - np.eye(sanitized_history.shape[0])
    )
    max_cosine = np.max(cosine_matrix, axis=1)

    pardoned_cosine = cosine_matrix.copy()
    for source_index in range(cosine_matrix.shape[0]):
        for target_index in range(cosine_matrix.shape[0]):
            if source_index == target_index:
                continue
            if max_cosine[source_index] < max_cosine[target_index]:
                pardoned_cosine[source_index][target_index] *= (
                    max_cosine[source_index]
                    / max_cosine[target_index]
                )

    weights = 1.0 - np.max(pardoned_cosine, axis=1)
    weights[weights > 1.0] = 1.0
    weights[weights < 0.0] = 0.0
    maximum_weight = np.max(weights)
    if maximum_weight == 0.0:
        # The original code divides by zero here. Keep the intended result
        # finite so the surrounding experiment can continue.
        weights = np.zeros_like(weights)
    else:
        weights = weights / maximum_weight
        weights[weights == 1.0] = 0.99
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.log(weights / (1.0 - weights)) + 0.5
            weights[(np.isinf(weights) + weights) > 1.0] = 1.0
        weights[weights < 0.0] = 0.0

    weights[~finite_rows] = 0.0
    return (
        torch.from_numpy(weights),
        torch.from_numpy(max_cosine),
        torch.from_numpy(~finite_rows),
    )


def foolsgold(
    updates,
    history_vectors,
    similarity_parameter_name,
    config=None,
):
    """Aggregate full client updates using FoolsGold history weights."""
    if config is None:
        config = FoolsGoldConfig()
    elif not isinstance(config, FoolsGoldConfig):
        config = FoolsGoldConfig.from_mapping(config)
    config.validate()

    update_matrix = stack_flattened_updates(updates).clone()
    history_matrix = _as_history_matrix(
        history_vectors,
        update_matrix,
    )
    if history_matrix.shape[0] != update_matrix.shape[0]:
        raise ValueError(
            "FoolsGold history and updates must have the same client count"
        )

    fallback_reasons = []
    finite_update_rows = torch.isfinite(update_matrix).all(dim=1)
    if not bool(finite_update_rows.all().detach().cpu().item()):
        _append_fallback(
            fallback_reasons,
            "nonfinite_updates_zero_weighted",
        )
        update_matrix = torch.where(
            torch.isfinite(update_matrix),
            update_matrix,
            torch.zeros_like(update_matrix),
        )

    weights, max_cosine, invalid_history_rows = (
        compute_foolsgold_weights(
            history_matrix,
        )
    )
    if bool(invalid_history_rows.any().item()):
        _append_fallback(
            fallback_reasons,
            "nonfinite_history_zero_weighted",
        )
    elif bool((weights == 0.0).all().item()):
        _append_fallback(
            fallback_reasons,
            "zero_maximum_weight_all_zero_weights",
        )

    weights = weights.to(
        device=update_matrix.device,
        dtype=update_matrix.dtype,
    )
    weights = torch.where(
        finite_update_rows,
        weights,
        torch.zeros_like(weights),
    )

    aggregated_flat_update = (
        update_matrix * weights.unsqueeze(1)
    ).sum(dim=0) / update_matrix.shape[0]
    predicted_malicious_indices = torch.nonzero(
        weights <= config.detection_threshold,
        as_tuple=False,
    ).reshape(-1).detach().cpu().tolist()

    diagnostics = FoolsGoldDiagnostics(
        client_weights=[
            float(value)
            for value in weights.detach().cpu().tolist()
        ],
        max_cosine_similarities=[
            float(value)
            for value in max_cosine.tolist()
        ],
        detection_threshold=config.detection_threshold,
        similarity_parameter_name=similarity_parameter_name,
        predicted_malicious_indices=predicted_malicious_indices,
        fallback_reason=";".join(fallback_reasons),
    )
    return (
        unflatten_update(aggregated_flat_update, updates[0]),
        diagnostics,
    )

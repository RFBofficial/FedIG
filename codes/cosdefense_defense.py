from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class CosDefenseConfig:
    last_layer_name: Optional[str] = None
    epsilon: float = 1e-12

    @classmethod
    def from_mapping(cls, values=None):
        values = values or {}
        configured_name = values.get("cosdefense_last_layer_name")
        if configured_name is not None:
            configured_name = str(configured_name).strip() or None
        config = cls(
            last_layer_name=configured_name,
            epsilon=float(values.get(
                "cosdefense_epsilon",
                cls.epsilon,
            )),
        )
        config.validate()
        return config

    def validate(self):
        if not np.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError(
                "cosdefense_epsilon must be finite and positive"
            )

    def to_hyperparameters(self):
        return {
            "cosdefense_last_layer_name": self.last_layer_name,
            "cosdefense_epsilon": self.epsilon,
        }


@dataclass
class CosDefenseDiagnostics:
    raw_scores: list
    normalized_scores: list
    threshold: float
    score_min: float
    score_max: float
    last_layer_name: str
    invalid_indices: list
    fallback_reason: str = ""

    def to_csv_record(
        self,
        selected_client_ids,
        invalid_client_ids,
    ):
        return {
            "cosdefense_selected_client_ids": list(
                selected_client_ids
            ),
            "cosdefense_raw_scores": self.raw_scores,
            "cosdefense_normalized_scores": (
                self.normalized_scores
            ),
            "cosdefense_threshold": self.threshold,
            "cosdefense_score_min": self.score_min,
            "cosdefense_score_max": self.score_max,
            "cosdefense_last_layer_name": self.last_layer_name,
            "cosdefense_invalid_client_ids": list(
                invalid_client_ids
            ),
            "cosdefense_fallback_reason": self.fallback_reason,
        }


def _append_fallback(fallback_reasons, reason):
    if reason and reason not in fallback_reasons:
        fallback_reasons.append(reason)


def _validate_inputs(global_parameters, updates):
    if not updates:
        raise ValueError(
            "CosDefense requires at least one client update"
        )

    if isinstance(global_parameters, torch.Tensor):
        for index, update in enumerate(updates):
            if not isinstance(update, torch.Tensor):
                raise TypeError(
                    "Global parameters and all updates must have the "
                    "same Tensor or mapping type"
                )
            if update.shape != global_parameters.shape:
                raise ValueError(
                    f"Update {index} has shape {tuple(update.shape)}, "
                    f"expected {tuple(global_parameters.shape)}"
                )
        return

    if not isinstance(global_parameters, Mapping):
        raise TypeError(
            "global_parameters must be a Tensor or parameter mapping"
        )
    expected_keys = list(global_parameters.keys())
    if not expected_keys:
        raise ValueError(
            "Global parameter mapping cannot be empty"
        )
    for index, update in enumerate(updates):
        if not isinstance(update, Mapping):
            raise TypeError(
                "Global parameters and all updates must have the "
                "same Tensor or mapping type"
            )
        if list(update.keys()) != expected_keys:
            raise ValueError(
                f"Update {index} parameter keys or key order differ"
            )
        for name in expected_keys:
            global_parameter = global_parameters[name]
            update_parameter = update[name]
            if not isinstance(global_parameter, torch.Tensor):
                raise TypeError(
                    f"Global parameter {name!r} must be a Tensor"
                )
            if not isinstance(update_parameter, torch.Tensor):
                raise TypeError(
                    f"Update parameter {name!r} must be a Tensor"
                )
            if update_parameter.shape != global_parameter.shape:
                raise ValueError(
                    f"Update {index} parameter {name!r} has shape "
                    f"{tuple(update_parameter.shape)}, expected "
                    f"{tuple(global_parameter.shape)}"
                )


def resolve_last_layer_name(
    global_parameters,
    configured_name=None,
):
    if isinstance(global_parameters, torch.Tensor):
        if configured_name is not None:
            raise ValueError(
                "cosdefense_last_layer_name cannot be used with a "
                "Tensor update"
            )
        return "__tensor__"

    parameter_names = list(global_parameters.keys())
    if configured_name is not None:
        if configured_name not in global_parameters:
            raise ValueError(
                "Configured CosDefense last layer "
                f"{configured_name!r} is not a model parameter"
            )
        if global_parameters[configured_name].ndim < 2:
            raise ValueError(
                "Configured CosDefense last layer must be a weight "
                "matrix, not a bias or scalar parameter"
            )
        return configured_name

    weight_candidates = [
        name
        for name, parameter in global_parameters.items()
        if parameter.ndim >= 2
        and (
            name == "weight"
            or name.endswith(".weight")
        )
    ]
    if weight_candidates:
        return weight_candidates[-1]

    matrix_candidates = [
        name
        for name, parameter in global_parameters.items()
        if parameter.ndim >= 2
    ]
    if matrix_candidates:
        return matrix_candidates[-1]
    return parameter_names[-1]


def _layer_tensor(parameters, layer_name):
    if isinstance(parameters, torch.Tensor):
        return parameters
    return parameters[layer_name]


def _update_is_finite(update):
    if isinstance(update, torch.Tensor):
        return bool(torch.isfinite(update).all().detach().cpu().item())
    return all(
        bool(torch.isfinite(parameter).all().detach().cpu().item())
        for parameter in update.values()
    )


def cosdefense_filter(
    global_parameters,
    updates,
    config=None,
):
    """Filter client updates using Algorithm 1 from CosDefense."""
    if config is None:
        config = CosDefenseConfig()
    elif not isinstance(config, CosDefenseConfig):
        config = CosDefenseConfig.from_mapping(config)
    config.validate()
    _validate_inputs(global_parameters, updates)

    layer_name = resolve_last_layer_name(
        global_parameters,
        configured_name=config.last_layer_name,
    )
    global_layer = _layer_tensor(
        global_parameters,
        layer_name,
    ).detach().reshape(-1).to(dtype=torch.float64)
    if not bool(
        torch.isfinite(global_layer).all().detach().cpu().item()
    ):
        raise ValueError(
            "CosDefense cannot score a non-finite global last layer"
        )

    fallback_reasons = []
    global_norm = torch.linalg.vector_norm(global_layer)
    global_norm_value = float(global_norm.detach().cpu().item())
    if global_norm_value <= config.epsilon:
        _append_fallback(
            fallback_reasons,
            "zero_global_last_layer_norm",
        )

    raw_scores = [None] * len(updates)
    valid_indices = []
    invalid_indices = []
    zero_update_norm_found = False
    for index, update in enumerate(updates):
        if not _update_is_finite(update):
            invalid_indices.append(index)
            continue

        update_layer = _layer_tensor(
            update,
            layer_name,
        ).detach().reshape(-1).to(
            device=global_layer.device,
            dtype=global_layer.dtype,
        )
        update_norm = torch.linalg.vector_norm(update_layer)
        update_norm_value = float(
            update_norm.detach().cpu().item()
        )
        denominator = global_norm_value * update_norm_value
        if denominator <= config.epsilon:
            raw_score = 0.0
            if update_norm_value <= config.epsilon:
                zero_update_norm_found = True
        else:
            raw_score = abs(float(
                torch.dot(
                    global_layer,
                    update_layer,
                ).detach().cpu().item()
                / denominator
            ))
            raw_score = min(1.0, max(0.0, raw_score))
        raw_scores[index] = raw_score
        valid_indices.append(index)

    if invalid_indices:
        _append_fallback(
            fallback_reasons,
            "nonfinite_updates_rejected",
        )
    if zero_update_norm_found:
        _append_fallback(
            fallback_reasons,
            "zero_update_last_layer_norm_scored_zero",
        )
    if not valid_indices:
        raise ValueError(
            "CosDefense received no finite client updates"
        )

    valid_raw_scores = np.asarray([
        raw_scores[index]
        for index in valid_indices
    ], dtype=np.float64)
    score_min = float(valid_raw_scores.min())
    score_max = float(valid_raw_scores.max())
    score_range = score_max - score_min
    normalized_scores = [None] * len(updates)

    if score_range <= config.epsilon:
        valid_normalized_scores = np.zeros(
            len(valid_indices),
            dtype=np.float64,
        )
        threshold = 0.0
        selected_indices = list(valid_indices)
        _append_fallback(
            fallback_reasons,
            "constant_scores_all_finite_clients",
        )
    else:
        valid_normalized_scores = (
            valid_raw_scores - score_min
        ) / score_range
        threshold = float(valid_normalized_scores.mean())
        selected_indices = [
            index
            for index, normalized_score in zip(
                valid_indices,
                valid_normalized_scores,
            )
            if float(normalized_score) < threshold
        ]
        if not selected_indices:
            selected_indices = [
                valid_indices[int(valid_raw_scores.argmin())]
            ]
            _append_fallback(
                fallback_reasons,
                "empty_selection_minimum_score_client",
            )

    for index, normalized_score in zip(
        valid_indices,
        valid_normalized_scores,
    ):
        normalized_scores[index] = float(normalized_score)

    diagnostics = CosDefenseDiagnostics(
        raw_scores=raw_scores,
        normalized_scores=normalized_scores,
        threshold=threshold,
        score_min=score_min,
        score_max=score_max,
        last_layer_name=layer_name,
        invalid_indices=invalid_indices,
        fallback_reason=";".join(fallback_reasons),
    )
    return selected_indices, diagnostics

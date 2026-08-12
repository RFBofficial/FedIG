from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
from sklearn.cluster import MeanShift, estimate_bandwidth

from defense import stack_flattened_updates, unflatten_update


@dataclass(frozen=True)
class SignGuardConfig:
    norm_lower: float = 0.1
    norm_upper: float = 3.0
    sign_fraction: float = 0.1
    bandwidth_quantile: float = 0.5

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]] = None):
        values = values or {}
        config = cls(
            norm_lower=float(values.get(
                "signguard_norm_lower",
                cls.norm_lower,
            )),
            norm_upper=float(values.get(
                "signguard_norm_upper",
                cls.norm_upper,
            )),
            sign_fraction=float(values.get(
                "signguard_sign_fraction",
                cls.sign_fraction,
            )),
            bandwidth_quantile=float(values.get(
                "signguard_bandwidth_quantile",
                cls.bandwidth_quantile,
            )),
        )
        config.validate()
        return config

    def validate(self):
        if not np.isfinite(self.norm_lower) or self.norm_lower < 0.0:
            raise ValueError(
                "signguard_norm_lower must be finite and non-negative"
            )
        if (
            not np.isfinite(self.norm_upper)
            or self.norm_upper <= self.norm_lower
        ):
            raise ValueError(
                "signguard_norm_upper must be finite and greater than "
                "signguard_norm_lower"
            )
        if (
            not np.isfinite(self.sign_fraction)
            or not 0.0 < self.sign_fraction <= 1.0
        ):
            raise ValueError(
                "signguard_sign_fraction must be in (0, 1]"
            )
        if (
            not np.isfinite(self.bandwidth_quantile)
            or not 0.0 < self.bandwidth_quantile <= 1.0
        ):
            raise ValueError(
                "signguard_bandwidth_quantile must be in (0, 1]"
            )

    def to_hyperparameters(self):
        return {
            "signguard_norm_lower": self.norm_lower,
            "signguard_norm_upper": self.norm_upper,
            "signguard_sign_fraction": self.sign_fraction,
            "signguard_bandwidth_quantile": (
                self.bandwidth_quantile
            ),
        }


@dataclass
class SignGuardDiagnostics:
    update_norms: list
    cluster_labels: list
    norm_median: float
    clip_threshold: float
    sample_start: int
    sample_size: int
    bandwidth: float
    fallback_reason: str = ""
    nonfinite_values_replaced: int = 0

    def to_csv_record(self, selected_client_ids):
        return {
            "signguard_selected_client_ids": list(
                selected_client_ids
            ),
            "signguard_update_norms": self.update_norms,
            "signguard_cluster_labels": self.cluster_labels,
            "signguard_norm_median": self.norm_median,
            "signguard_clip_threshold": self.clip_threshold,
            "signguard_sample_start": self.sample_start,
            "signguard_sample_size": self.sample_size,
            "signguard_bandwidth": self.bandwidth,
            "signguard_fallback_reason": self.fallback_reason,
        }


def _append_fallback(fallback_reasons, reason):
    if reason and reason not in fallback_reasons:
        fallback_reasons.append(reason)


def _largest_cluster_indices(labels):
    labels = np.asarray(labels, dtype=int)
    valid_labels = sorted(
        int(label)
        for label in np.unique(labels)
        if int(label) >= 0
    )
    if not valid_labels:
        return []
    largest_label = min(
        valid_labels,
        key=lambda label: (
            -int(np.sum(labels == label)),
            label,
        ),
    )
    return np.flatnonzero(labels == largest_label).tolist()


def _identical_feature_clusters(sign_features):
    rounded_features = np.round(sign_features, decimals=12)
    _, inverse_labels, counts = np.unique(
        rounded_features,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    largest_label = int(np.flatnonzero(counts == counts.max())[0])
    selected_indices = np.flatnonzero(
        inverse_labels == largest_label
    ).tolist()
    return inverse_labels.astype(int), selected_indices


def _cluster_sign_features(sign_features, config, fallback_reasons):
    n_clients = sign_features.shape[0]
    try:
        bandwidth = float(estimate_bandwidth(
            sign_features,
            quantile=config.bandwidth_quantile,
            n_samples=min(50, n_clients),
        ))
    except (TypeError, ValueError, FloatingPointError):
        bandwidth = float("nan")

    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        labels, selected_indices = _identical_feature_clusters(
            sign_features
        )
        _append_fallback(
            fallback_reasons,
            "invalid_bandwidth_identical_feature_groups",
        )
        return labels, selected_indices, bandwidth

    try:
        mean_shift = MeanShift(
            bandwidth=bandwidth,
            bin_seeding=True,
            cluster_all=False,
        )
        labels = mean_shift.fit_predict(sign_features).astype(int)
        selected_indices = _largest_cluster_indices(labels)
    except (TypeError, ValueError, FloatingPointError):
        labels = np.zeros(n_clients, dtype=int)
        selected_indices = list(range(n_clients))
        _append_fallback(
            fallback_reasons,
            "meanshift_failed_all_sign_candidates",
        )
        return labels, selected_indices, bandwidth

    if not selected_indices:
        selected_indices = list(range(n_clients))
        _append_fallback(
            fallback_reasons,
            "no_valid_cluster_all_sign_candidates",
        )
    return labels, selected_indices, bandwidth


def _median(values):
    sorted_values = torch.sort(values.reshape(-1)).values
    middle = sorted_values.numel() // 2
    if sorted_values.numel() % 2:
        return sorted_values[middle]
    return (
        sorted_values[middle - 1] + sorted_values[middle]
    ) / 2.0


def signguard(
    updates,
    config=None,
    seed=0,
):
    """Filter and aggregate client model updates with SignGuard."""
    if config is None:
        config = SignGuardConfig()
    elif not isinstance(config, SignGuardConfig):
        config = SignGuardConfig.from_mapping(config)
    config.validate()

    update_matrix = stack_flattened_updates(updates).clone()
    n_clients, n_parameters = update_matrix.shape
    if n_parameters == 0:
        raise ValueError(
            "SignGuard requires updates with at least one parameter"
        )

    finite_mask = torch.isfinite(update_matrix)
    nonfinite_values_replaced = int(
        (~finite_mask).sum().detach().cpu().item()
    )
    if nonfinite_values_replaced:
        update_matrix = torch.where(
            finite_mask,
            update_matrix,
            torch.zeros_like(update_matrix),
        )

    fallback_reasons = []
    if nonfinite_values_replaced:
        _append_fallback(
            fallback_reasons,
            "nonfinite_values_replaced",
        )

    update_norms = torch.linalg.vector_norm(
        update_matrix,
        ord=2,
        dim=1,
    )
    norm_median_tensor = _median(update_norms)
    norm_median = float(
        norm_median_tensor.detach().cpu().item()
    )
    lower_bound = config.norm_lower * norm_median
    upper_bound = config.norm_upper * norm_median
    norm_indices = torch.nonzero(
        (update_norms > lower_bound)
        & (update_norms < upper_bound),
        as_tuple=False,
    ).reshape(-1).detach().cpu().tolist()

    sample_size = max(
        1,
        min(
            n_parameters,
            int(n_parameters * config.sign_fraction),
        ),
    )
    maximum_start = n_parameters - sample_size
    rng = np.random.default_rng(int(seed))
    sample_start = (
        int(rng.integers(0, maximum_start + 1))
        if maximum_start > 0
        else 0
    )
    sampled_updates = update_matrix[
        :,
        sample_start:sample_start + sample_size,
    ]
    sampled_signs = torch.sign(sampled_updates)
    sign_proportions = torch.stack([
        (sampled_signs > 0).to(torch.float32).mean(dim=1),
        (sampled_signs == 0).to(torch.float32).mean(dim=1),
        (sampled_signs < 0).to(torch.float32).mean(dim=1),
    ], dim=1)
    feature_maximums = sign_proportions.max(dim=0).values
    normalized_features = sign_proportions / (
        feature_maximums + 1e-8
    )
    sign_features = normalized_features.detach().cpu().numpy()
    labels, sign_indices, bandwidth = _cluster_sign_features(
        sign_features,
        config,
        fallback_reasons,
    )

    norm_index_set = set(norm_indices)
    selected_indices = sorted(
        norm_index_set.intersection(sign_indices)
    )
    if not norm_indices:
        selected_indices = list(range(n_clients))
        _append_fallback(
            fallback_reasons,
            "empty_norm_candidates_all_clients",
        )
    elif not selected_indices:
        selected_indices = sorted(norm_indices)
        _append_fallback(
            fallback_reasons,
            "empty_intersection_norm_candidates",
        )

    positive_norms = update_norms > 0.0
    clip_scales = torch.ones_like(update_norms)
    clip_scales[positive_norms] = torch.clamp(
        norm_median_tensor / update_norms[positive_norms],
        max=1.0,
    )
    clipped_updates = update_matrix * clip_scales.unsqueeze(1)
    aggregated_flat_update = clipped_updates[
        selected_indices
    ].mean(dim=0)
    aggregated_update = unflatten_update(
        aggregated_flat_update,
        updates[0],
    )
    diagnostics = SignGuardDiagnostics(
        update_norms=update_norms.detach().cpu().tolist(),
        cluster_labels=labels.tolist(),
        norm_median=norm_median,
        clip_threshold=norm_median,
        sample_start=sample_start,
        sample_size=sample_size,
        bandwidth=bandwidth,
        fallback_reason=";".join(fallback_reasons),
        nonfinite_values_replaced=nonfinite_values_replaced,
    )
    return aggregated_update, selected_indices, diagnostics

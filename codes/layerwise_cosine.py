import math

import torch


GRADIENT_MATCHING_LOSS_MODES = {
    "cosine",
    "cosine_l2",
}
RECONSTRUCTION_LOSS_MODES = {
    "original_relative_mse",
    *GRADIENT_MATCHING_LOSS_MODES,
}


def original_relative_parameter_mse(
    final_params,
    starting_params,
    target_params,
):
    """Compute the original FedIG relative parameter MSE.

    L = ||final_params - target_params||_2^2
        / ||starting_params - target_params||_2^2
    """
    tensors = (final_params, starting_params, target_params)
    if any(tensor.ndim != 1 for tensor in tensors):
        raise ValueError(
            "original_relative_parameter_mse expects flattened 1D tensors"
        )
    if len({tensor.numel() for tensor in tensors}) != 1:
        raise ValueError("All parameter tensors must have the same length")

    reconstruction_error = torch.sum((final_params - target_params) ** 2)
    initial_distance = torch.sum((starting_params - target_params) ** 2)
    return reconstruction_error / initial_distance


def cosine_similarity(flat_a, flat_b, eps=1e-8):
    """Compute ordinary cosine similarity over two full flattened updates."""
    if flat_a.ndim != 1 or flat_b.ndim != 1:
        raise ValueError("cosine_similarity expects flattened 1D tensors")
    if flat_a.numel() != flat_b.numel():
        raise ValueError(
            f"Tensor sizes differ: {flat_a.numel()} != {flat_b.numel()}"
        )

    norm_a = torch.norm(flat_a, p=2)
    norm_b = torch.norm(flat_b, p=2)
    norm_product = norm_a * norm_b
    similarity = torch.dot(flat_a, flat_b) / (norm_product + eps)

    both_zero = (norm_a <= eps) & (norm_b <= eps)
    similarity = torch.where(
        both_zero,
        torch.ones_like(similarity),
        similarity,
    )
    return torch.clamp(similarity, min=-1.0, max=1.0)


def cosine_distance(flat_a, flat_b, eps=1e-8):
    """Compute 1 minus ordinary cosine similarity over full updates."""
    return 1.0 - cosine_similarity(flat_a, flat_b, eps=eps)


def gradient_l2_distance(flat_a, flat_b):
    """Compute the standard L2 norm between two flattened model updates."""
    if flat_a.ndim != 1 or flat_b.ndim != 1:
        raise ValueError("gradient_l2_distance expects flattened 1D tensors")
    if flat_a.numel() != flat_b.numel():
        raise ValueError(
            f"Tensor sizes differ: {flat_a.numel()} != {flat_b.numel()}"
        )

    return torch.norm(flat_a - flat_b, p=2)


def mixed_gradient_matching_loss(
    flat_a,
    flat_b,
    cosine_weight=0.5,
    l2_weight=0.5,
    eps=1e-8,
):
    """Combine ordinary cosine distance and full-update L2 distance.

    The objective is:
        cosine_weight * cosine_distance
        + l2_weight * ||flat_a - flat_b||_2

    The weights are intentionally not normalized, so callers can control both
    the relative contribution and the overall objective scale.
    """
    cosine_weight = float(cosine_weight)
    l2_weight = float(l2_weight)

    if not math.isfinite(cosine_weight) or not math.isfinite(l2_weight):
        raise ValueError("Loss weights must be finite")
    if cosine_weight < 0.0 or l2_weight < 0.0:
        raise ValueError("Loss weights must be non-negative")
    if cosine_weight == 0.0 and l2_weight == 0.0:
        raise ValueError("At least one loss weight must be greater than zero")

    cosine_loss = cosine_distance(flat_a, flat_b, eps=eps)
    l2_loss = gradient_l2_distance(flat_a, flat_b)

    return cosine_weight * cosine_loss + l2_weight * l2_loss


def reconstruction_gradient_matching_loss(
    flat_a,
    flat_b,
    mode="cosine_l2",
    cosine_weight=0.5,
    l2_weight=0.5,
    eps=1e-8,
):
    """Select ordinary cosine loss or the cosine-plus-L2 loss."""
    if mode not in GRADIENT_MATCHING_LOSS_MODES:
        supported = ", ".join(sorted(GRADIENT_MATCHING_LOSS_MODES))
        raise ValueError(
            f"Unsupported reconstruction loss mode: {mode}. "
            f"Supported modes: {supported}"
        )

    if mode == "cosine":
        return cosine_distance(flat_a, flat_b, eps=eps)

    return mixed_gradient_matching_loss(
        flat_a,
        flat_b,
        cosine_weight=cosine_weight,
        l2_weight=l2_weight,
        eps=eps,
    )


def fedre_reconstruction_loss(
    final_params,
    starting_params,
    target_params,
    mode="cosine_l2",
    cosine_weight=0.5,
    l2_weight=0.5,
    eps=1e-8,
):
    """Select the original FedIG loss or an update-matching loss."""
    if mode not in RECONSTRUCTION_LOSS_MODES:
        supported = ", ".join(sorted(RECONSTRUCTION_LOSS_MODES))
        raise ValueError(
            f"Unsupported reconstruction loss mode: {mode}. "
            f"Supported modes: {supported}"
        )

    if mode == "original_relative_mse":
        return original_relative_parameter_mse(
            final_params,
            starting_params,
            target_params,
        )

    reconstructed_update = final_params - starting_params
    target_update = target_params - starting_params
    return reconstruction_gradient_matching_loss(
        reconstructed_update,
        target_update,
        mode=mode,
        cosine_weight=cosine_weight,
        l2_weight=l2_weight,
        eps=eps,
    )


def update_diagnostics(final_params, starting_params, target_params, eps=1e-8):
    """Return L2 distance and cosine similarity between full model updates."""
    reconstructed_update = final_params - starting_params
    target_update = target_params - starting_params
    return {
        "l2_distance": gradient_l2_distance(
            reconstructed_update,
            target_update,
        ),
        "cosine_similarity": cosine_similarity(
            reconstructed_update,
            target_update,
            eps=eps,
        ),
    }

import math

import numpy as np


def _rounded_allocation(values, target_total, decimal_places):
    rounded = np.round(values, decimal_places)
    if rounded.size == 0:
        return []

    residual = round(
        float(target_total) - float(rounded.sum()),
        decimal_places,
    )
    if residual:
        recipient_index = int(np.argmax(values))
        rounded[recipient_index] = round(
            float(rounded[recipient_index]) + residual,
            decimal_places,
        )
    return [float(value) for value in rounded.tolist()]


def compute_reward_distribution(
    contribution_values,
    round_reward_budget,
    decimal_places=6,
    no_positive_reason="no_positive_contribution",
):
    """Truncate non-positive values and normalize rewards to the budget."""
    round_reward_budget = float(round_reward_budget)
    if (
        not math.isfinite(round_reward_budget)
        or round_reward_budget < 0.0
    ):
        raise ValueError(
            "round_reward_budget must be finite and non-negative"
        )

    contribution_values = np.asarray(
        contribution_values,
        dtype=np.float64,
    ).reshape(-1)
    if contribution_values.size == 0:
        return {
            "percentages": [],
            "rewards": [],
            "fallback_reason": "no_contribution_clients",
        }

    positive_scores = np.where(
        np.isfinite(contribution_values) & (contribution_values > 0.0),
        contribution_values,
        0.0,
    )
    positive_total = float(positive_scores.sum())
    if positive_total <= 0.0:
        zeros = [0.0] * contribution_values.size
        return {
            "percentages": zeros,
            "rewards": list(zeros),
            "fallback_reason": no_positive_reason,
        }

    shares = positive_scores / positive_total
    return {
        "percentages": _rounded_allocation(
            shares * 100.0,
            100.0,
            decimal_places,
        ),
        "rewards": _rounded_allocation(
            shares * round_reward_budget,
            round_reward_budget,
            decimal_places,
        ),
        "fallback_reason": "",
    }


def compute_cosine_reward_distribution(
    cosine_similarities,
    round_reward_budget,
    decimal_places=6,
):
    return compute_reward_distribution(
        cosine_similarities,
        round_reward_budget,
        decimal_places=decimal_places,
        no_positive_reason="no_positive_cosine_similarity",
    )


def summarize_reward_groups(
    client_ids,
    malicious_client_ids,
    percentages,
    rewards,
    decimal_places=6,
):
    """Summarize benign and malicious shares for one reward method."""
    client_ids = list(client_ids)
    percentages = list(percentages)
    rewards = list(rewards)
    if not (
        len(client_ids) == len(percentages) == len(rewards)
    ):
        raise ValueError(
            "client_ids, percentages, and rewards must have "
            "the same length"
        )

    malicious_client_ids = set(malicious_client_ids)
    malicious_percentage = sum(
        percentage
        for client_id, percentage in zip(client_ids, percentages)
        if client_id in malicious_client_ids
    )
    malicious_reward = sum(
        reward
        for client_id, reward in zip(client_ids, rewards)
        if client_id in malicious_client_ids
    )
    benign_percentage = sum(percentages) - malicious_percentage
    benign_reward = sum(rewards) - malicious_reward
    return {
        "benign_percentage": round(
            float(benign_percentage),
            decimal_places,
        ),
        "malicious_percentage": round(
            float(malicious_percentage),
            decimal_places,
        ),
        "benign_reward": round(
            float(benign_reward),
            decimal_places,
        ),
        "malicious_reward": round(
            float(malicious_reward),
            decimal_places,
        ),
    }

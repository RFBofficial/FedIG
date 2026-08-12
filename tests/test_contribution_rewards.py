import os
import sys
import unittest

import numpy as np


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from contribution_rewards import (  # noqa: E402
    compute_cosine_reward_distribution,
    compute_reward_distribution,
    summarize_reward_groups,
)


class ContributionRewardsTest(unittest.TestCase):
    def test_negative_scores_are_truncated_and_positive_scores_normalized(self):
        result = compute_cosine_reward_distribution(
            [0.8, -0.4, 0.2],
            round_reward_budget=100.0,
        )

        self.assertEqual(result["percentages"], [80.0, 0.0, 20.0])
        self.assertEqual(result["rewards"], [80.0, 0.0, 20.0])
        self.assertEqual(result["fallback_reason"], "")

    def test_percentages_and_rewards_preserve_requested_totals(self):
        result = compute_cosine_reward_distribution(
            [1.0, 1.0, 1.0],
            round_reward_budget=10.0,
        )

        self.assertAlmostEqual(sum(result["percentages"]), 100.0)
        self.assertAlmostEqual(sum(result["rewards"]), 10.0)

    def test_zero_budget_keeps_percentages_but_pays_zero(self):
        result = compute_cosine_reward_distribution(
            [0.75, 0.25],
            round_reward_budget=0.0,
        )

        self.assertEqual(result["percentages"], [75.0, 25.0])
        self.assertEqual(result["rewards"], [0.0, 0.0])

    def test_nonfinite_scores_receive_no_share(self):
        result = compute_cosine_reward_distribution(
            [np.nan, np.inf, 0.5],
            round_reward_budget=25.0,
        )

        self.assertEqual(result["percentages"], [0.0, 0.0, 100.0])
        self.assertEqual(result["rewards"], [0.0, 0.0, 25.0])

    def test_no_positive_scores_produce_zero_distribution(self):
        result = compute_cosine_reward_distribution(
            [-1.0, 0.0, np.nan],
            round_reward_budget=100.0,
        )

        self.assertEqual(result["percentages"], [0.0, 0.0, 0.0])
        self.assertEqual(result["rewards"], [0.0, 0.0, 0.0])
        self.assertEqual(
            result["fallback_reason"],
            "no_positive_cosine_similarity",
        )

    def test_invalid_budget_is_rejected(self):
        for budget in (-1.0, np.nan, np.inf):
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    compute_cosine_reward_distribution(
                        [1.0],
                        round_reward_budget=budget,
                    )

    def test_generic_distribution_supports_cgsv_and_loo_values(self):
        result = compute_reward_distribution(
            [-0.2, 0.3, 0.7],
            round_reward_budget=50.0,
            no_positive_reason="no_positive_cgsv_value",
        )

        self.assertEqual(result["percentages"], [0.0, 30.0, 70.0])
        self.assertEqual(result["rewards"], [0.0, 15.0, 35.0])
        self.assertEqual(result["fallback_reason"], "")

    def test_reward_groups_split_benign_and_malicious_totals(self):
        result = summarize_reward_groups(
            client_ids=[0, 7, 2],
            malicious_client_ids={7},
            percentages=[20.0, 50.0, 30.0],
            rewards=[20.0, 50.0, 30.0],
        )

        self.assertEqual(result["benign_percentage"], 50.0)
        self.assertEqual(result["malicious_percentage"], 50.0)
        self.assertEqual(result["benign_reward"], 50.0)
        self.assertEqual(result["malicious_reward"], 50.0)

    def test_reward_groups_reject_misaligned_client_data(self):
        with self.assertRaises(ValueError):
            summarize_reward_groups(
                client_ids=[0, 1],
                malicious_client_ids={1},
                percentages=[100.0],
                rewards=[100.0],
            )


if __name__ == "__main__":
    unittest.main()

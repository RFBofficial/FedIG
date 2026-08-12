import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))

from gradient_contribution import (  # noqa: E402
    compute_cgsv_values,
    compute_gradient_cosine_similarities,
    compute_validation_mc_shapley_metrics,
    compute_validation_loo_metrics,
    contribution_values_to_float_list,
    resolve_active_attack_labels,
)


class GradientContributionTests(unittest.TestCase):
    def test_cgsv_matches_normalized_update_formula(self):
        updates = torch.tensor([
            [3.0, 0.0],
            [0.0, 4.0],
        ], dtype=torch.float64)

        result = compute_cgsv_values(updates)

        expected = 1.0 / math.sqrt(2.0)
        self.assertEqual(
            result["method"],
            "approximate_cosine_gradient_shapley",
        )
        self.assertEqual(result["fallback_reason"], "")
        torch.testing.assert_close(
            result["values"],
            torch.tensor([expected, expected], dtype=torch.float64),
        )

    def test_cgsv_differs_from_raw_cosine_when_update_norms_differ(self):
        updates = torch.tensor([
            [10.0, 0.0],
            [0.0, 1.0],
        ], dtype=torch.float64)

        cgsv = compute_cgsv_values(updates)["values"]
        raw_cosine = compute_gradient_cosine_similarities(updates)

        torch.testing.assert_close(
            cgsv,
            torch.tensor(
                [1.0 / math.sqrt(2.0)] * 2,
                dtype=torch.float64,
            ),
        )
        self.assertGreater(raw_cosine[0].item(), 0.99)
        self.assertLess(raw_cosine[1].item(), 0.11)

    def test_single_nonzero_client_receives_unit_cgsv(self):
        result = compute_cgsv_values(
            torch.tensor([[2.0, -3.0]], dtype=torch.float64)
        )

        torch.testing.assert_close(
            result["values"],
            torch.tensor([1.0], dtype=torch.float64),
        )
        self.assertEqual(result["fallback_reason"], "")

    def test_negative_cgsv_is_preserved_before_reward_truncation(self):
        side = math.sqrt(0.19)
        result = compute_cgsv_values(
            torch.tensor([
                [1.0, 0.0],
                [-0.9, side],
                [-0.9, -side],
            ], dtype=torch.float64)
        )

        torch.testing.assert_close(
            result["values"],
            torch.tensor([-1.0, 0.9, 0.9], dtype=torch.float64),
        )

    def test_zero_and_nonfinite_updates_are_excluded_stably(self):
        result = compute_cgsv_values(
            torch.tensor([
                [1.0, 0.0],
                [0.0, 0.0],
                [float("nan"), 1.0],
            ], dtype=torch.float64)
        )

        torch.testing.assert_close(
            result["values"],
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        )
        self.assertEqual(result["invalid_indices"], [2])
        self.assertEqual(result["zero_update_indices"], [1])
        self.assertIn(
            "nonfinite_update_indices=2",
            result["fallback_reason"],
        )
        self.assertIn(
            "zero_update_indices=1",
            result["fallback_reason"],
        )

    def test_opposite_updates_have_zero_grand_coalition_direction(self):
        result = compute_cgsv_values(
            torch.tensor([
                [1.0, 0.0],
                [-1.0, 0.0],
            ], dtype=torch.float64)
        )

        torch.testing.assert_close(
            result["values"],
            torch.zeros(2, dtype=torch.float64),
        )
        self.assertEqual(
            result["fallback_reason"],
            "zero_grand_coalition_direction",
        )

    def test_validation_loo_uses_only_required_coalitions(self):
        clients = [
            SimpleNamespace(value=0.1),
            SimpleNamespace(value=-0.05),
            SimpleNamespace(value=0.2),
        ]

        result = compute_validation_loo_metrics(
            clients,
            utility_function=lambda coalition: (
                0.5 + sum(client.value for client in coalition)
            ),
        )

        self.assertAlmostEqual(
            result["full_validation_accuracy"],
            0.75,
            places=6,
        )
        self.assertEqual(result["coalitions_evaluated"], 4)
        for actual, expected in zip(
            result["loo_values"],
            [0.1, -0.05, 0.2],
        ):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_validation_mc_shapley_matches_additive_utility(self):
        clients = [
            SimpleNamespace(value=0.1),
            SimpleNamespace(value=-0.05),
            SimpleNamespace(value=0.2),
        ]

        result = compute_validation_mc_shapley_metrics(
            clients,
            utility_function=lambda coalition: (
                0.5 + sum(client.value for client in coalition)
            ),
            samples=5,
            seed=11,
        )

        self.assertEqual(
            result["method"],
            "monte_carlo_validation_shapley",
        )
        self.assertEqual(result["samples"], 5)
        self.assertEqual(result["seed"], 11)
        self.assertAlmostEqual(
            result["baseline_validation_accuracy"],
            0.5,
            places=6,
        )
        self.assertAlmostEqual(
            result["full_validation_accuracy"],
            0.75,
            places=6,
        )
        for actual, expected in zip(
            result["mc_shapley_values"],
            [0.1, -0.05, 0.2],
        ):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_validation_mc_shapley_is_reproducible_with_seed(self):
        clients = [
            SimpleNamespace(value=0.1),
            SimpleNamespace(value=0.2),
            SimpleNamespace(value=0.4),
        ]

        def utility(coalition):
            values = [client.value for client in coalition]
            return sum(values) + (0.25 if len(values) >= 2 else 0.0)

        first = compute_validation_mc_shapley_metrics(
            clients,
            utility_function=utility,
            samples=4,
            seed=7,
        )
        second = compute_validation_mc_shapley_metrics(
            clients,
            utility_function=utility,
            samples=4,
            seed=7,
        )

        self.assertEqual(
            first["mc_shapley_values"].tolist(),
            second["mc_shapley_values"].tolist(),
        )
        self.assertLessEqual(first["coalitions_evaluated"], 13)

    def test_ace_latent_client_participates_in_reference(self):
        clients = [
            SimpleNamespace(),
            SimpleNamespace(submitted_malicious_update=False),
            SimpleNamespace(submitted_malicious_update=True),
        ]

        active_labels = resolve_active_attack_labels(
            clients,
            identity_labels=[0, 1, 1],
            attack_method="ACE",
        )

        self.assertEqual(active_labels, [0, 0, 1])

    def test_non_ace_malicious_identity_is_active(self):
        active_labels = resolve_active_attack_labels(
            [SimpleNamespace(), SimpleNamespace()],
            identity_labels=[0, 1],
            attack_method="Scaling",
        )

        self.assertEqual(active_labels, [0, 1])

    def test_metric_values_are_rounded_real_floats_for_log_and_csv(self):
        values = contribution_values_to_float_list(
            torch.tensor([0.12345678, -0.25]),
            metric_name="test_metric",
        )

        self.assertEqual(values, [0.123457, -0.25])
        self.assertTrue(all(type(value) is float for value in values))

    def test_metric_values_reject_nonzero_imaginary_components(self):
        with self.assertRaises(ValueError):
            contribution_values_to_float_list(
                [complex(0.5, 0.1)],
                metric_name="test_metric",
            )

    def test_cgsv_requires_a_client_parameter_matrix(self):
        with self.assertRaises(ValueError):
            compute_cgsv_values(torch.tensor([1.0, 2.0]))

    def test_validation_loo_requires_at_least_one_client(self):
        with self.assertRaises(ValueError):
            compute_validation_loo_metrics(
                [],
                utility_function=lambda coalition: 0.0,
            )

    def test_validation_mc_shapley_requires_positive_samples(self):
        with self.assertRaises(ValueError):
            compute_validation_mc_shapley_metrics(
                [SimpleNamespace(value=1.0)],
                utility_function=lambda coalition: 0.0,
                samples=0,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()

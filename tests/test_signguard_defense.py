import os
import sys
import unittest
from collections import OrderedDict

import torch


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from server import Server  # noqa: E402
from signguard_defense import (  # noqa: E402
    SignGuardConfig,
    signguard,
)


class DummyClient:
    def __init__(self, client_id, update):
        self.id = client_id
        self.model_name = "model"
        self.W = OrderedDict([
            ("weight", update.clone()),
        ])


class SignGuardDefenseTest(unittest.TestCase):
    def setUp(self):
        self.config = SignGuardConfig(
            sign_fraction=1.0,
        )

    def test_filters_sign_and_norm_outliers(self):
        updates = [
            torch.ones(20)
            for _ in range(5)
        ]
        updates.extend([
            -torch.ones(20),
            torch.full((20,), 100.0),
        ])

        aggregated, selected_indices, diagnostics = signguard(
            updates,
            config=self.config,
            seed=11,
        )

        self.assertEqual(selected_indices, [0, 1, 2, 3, 4])
        torch.testing.assert_close(aggregated, torch.ones(20))
        self.assertEqual(len(diagnostics.cluster_labels), 7)

    def test_aggregate_is_mean_of_clipped_selected_updates(self):
        updates = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([2.0, 0.0]),
            torch.tensor([3.0, 0.0]),
        ]
        aggregated, selected_indices, diagnostics = signguard(
            updates,
            config=self.config,
            seed=2,
        )

        median = diagnostics.clip_threshold
        clipped = []
        for index in selected_indices:
            update = updates[index]
            scale = min(1.0, median / float(update.norm()))
            clipped.append(update * scale)
        expected = torch.stack(clipped).mean(dim=0)
        torch.testing.assert_close(aggregated, expected)

    def test_ordered_dict_shape_and_server_writeback(self):
        server = Server.__new__(Server)
        server.parameter_dict = {
            "model": OrderedDict([
                ("weight", torch.zeros(4)),
            ]),
        }
        clients = [
            DummyClient(index, torch.ones(4) * value)
            for index, value in enumerate([1.0, 1.1, 0.9])
        ]

        prepared = server.prepare_signguard(
            clients,
            config=self.config,
            seed=4,
        )
        server.apply_aggregated_update(
            prepared["model_name"],
            prepared["aggregated_update"],
        )

        self.assertIsInstance(
            prepared["aggregated_update"],
            OrderedDict,
        )
        self.assertEqual(
            prepared["aggregated_update"]["weight"].shape,
            torch.Size([4]),
        )
        torch.testing.assert_close(
            server.parameter_dict["model"]["weight"],
            prepared["aggregated_update"]["weight"],
        )

    def test_same_seed_is_reproducible(self):
        updates = [
            torch.arange(1.0, 101.0) * scale
            for scale in [0.8, 0.9, 1.0, 1.1]
        ]
        first = signguard(updates, seed=23)
        second = signguard(updates, seed=23)

        self.assertEqual(first[1], second[1])
        self.assertEqual(
            first[2].sample_start,
            second[2].sample_start,
        )
        self.assertEqual(
            first[2].cluster_labels,
            second[2].cluster_labels,
        )
        torch.testing.assert_close(first[0], second[0])

    def test_zero_bandwidth_uses_deterministic_fallback(self):
        updates = [torch.ones(20) for _ in range(4)]
        _, selected_indices, diagnostics = signguard(
            updates,
            config=self.config,
        )

        self.assertEqual(selected_indices, [0, 1, 2, 3])
        self.assertIn(
            "invalid_bandwidth_identical_feature_groups",
            diagnostics.fallback_reason,
        )

    def test_empty_norm_candidates_and_nonfinite_values_are_safe(self):
        updates = [
            torch.zeros(10),
            torch.full((10,), float("nan")),
            torch.full((10,), float("inf")),
        ]
        aggregated, selected_indices, diagnostics = signguard(
            updates,
            config=self.config,
        )

        self.assertEqual(selected_indices, [0, 1, 2])
        self.assertTrue(torch.isfinite(aggregated).all())
        self.assertIn(
            "nonfinite_values_replaced",
            diagnostics.fallback_reason,
        )
        self.assertIn(
            "empty_norm_candidates_all_clients",
            diagnostics.fallback_reason,
        )

    def test_empty_intersection_falls_back_to_norm_candidates(self):
        updates = [
            torch.ones(20),
            torch.ones(20),
            -torch.ones(20) * 2.0,
            -torch.ones(20) * 2.0,
            -torch.ones(20) * 2.0,
        ]
        strict_norm_config = SignGuardConfig(
            norm_lower=0.4,
            norm_upper=0.6,
            sign_fraction=1.0,
        )
        _, selected_indices, diagnostics = signguard(
            updates,
            config=strict_norm_config,
        )

        self.assertEqual(selected_indices, [0, 1])
        self.assertIn(
            "empty_intersection_norm_candidates",
            diagnostics.fallback_reason,
        )


if __name__ == "__main__":
    unittest.main()

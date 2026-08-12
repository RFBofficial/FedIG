import os
import sys
import unittest
from collections import OrderedDict

import torch


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from cosdefense_defense import (  # noqa: E402
    CosDefenseConfig,
    cosdefense_filter,
    resolve_last_layer_name,
)
from server import Server  # noqa: E402


class DummyClient:
    def __init__(self, client_id, parameters):
        self.id = client_id
        self.model_name = "model"
        self.W = parameters


class CosDefenseTest(unittest.TestCase):
    def test_algorithm_one_normalizes_and_filters_high_scores(self):
        global_parameters = OrderedDict([
            ("classifier.weight", torch.tensor([1.0, 0.0])),
        ])
        updates = [
            OrderedDict([
                ("classifier.weight", torch.tensor([0.0, 1.0])),
            ]),
            OrderedDict([
                ("classifier.weight", torch.tensor([1.0, 1.0])),
            ]),
            OrderedDict([
                ("classifier.weight", torch.tensor([1.0, 0.0])),
            ]),
        ]

        selected_indices, diagnostics = cosdefense_filter(
            global_parameters,
            updates,
        )

        self.assertEqual(selected_indices, [0])
        self.assertAlmostEqual(diagnostics.raw_scores[0], 0.0)
        self.assertAlmostEqual(diagnostics.raw_scores[2], 1.0)
        self.assertAlmostEqual(
            diagnostics.normalized_scores[2],
            1.0,
        )
        self.assertLess(
            diagnostics.normalized_scores[0],
            diagnostics.threshold,
        )

    def test_last_matrix_weight_is_selected_instead_of_bias(self):
        global_parameters = OrderedDict([
            ("features.weight", torch.zeros(4, 4)),
            ("classification_layer.weight", torch.zeros(2, 4)),
            ("classification_layer.bias", torch.zeros(2)),
        ])

        self.assertEqual(
            resolve_last_layer_name(global_parameters),
            "classification_layer.weight",
        )

    def test_only_last_layer_controls_the_score(self):
        global_parameters = OrderedDict([
            ("features.weight", torch.ones(2, 2)),
            (
                "classifier.weight",
                torch.tensor([[1.0, 0.0]]),
            ),
            ("classifier.bias", torch.zeros(1)),
        ])
        updates = [
            OrderedDict([
                ("features.weight", torch.full((2, 2), 1000.0)),
                (
                    "classifier.weight",
                    torch.tensor([[0.0, 1.0]]),
                ),
                ("classifier.bias", torch.zeros(1)),
            ]),
            OrderedDict([
                ("features.weight", torch.full((2, 2), -1000.0)),
                (
                    "classifier.weight",
                    torch.tensor([[1.0, 0.0]]),
                ),
                ("classifier.bias", torch.zeros(1)),
            ]),
        ]

        selected_indices, _ = cosdefense_filter(
            global_parameters,
            updates,
        )
        self.assertEqual(selected_indices, [0])

    def test_cosine_score_uses_absolute_value(self):
        global_parameters = torch.tensor([1.0, 0.0])
        updates = [
            torch.tensor([-1.0, 0.0]),
            torch.tensor([0.0, 1.0]),
        ]

        selected_indices, diagnostics = cosdefense_filter(
            global_parameters,
            updates,
        )

        self.assertEqual(selected_indices, [1])
        self.assertAlmostEqual(diagnostics.raw_scores[0], 1.0)
        self.assertAlmostEqual(diagnostics.raw_scores[1], 0.0)

    def test_constant_scores_keep_all_finite_clients(self):
        global_parameters = torch.tensor([1.0, 0.0])
        updates = [
            torch.tensor([0.0, 1.0]),
            torch.tensor([0.0, 2.0]),
            torch.tensor([0.0, -1.0]),
        ]

        selected_indices, diagnostics = cosdefense_filter(
            global_parameters,
            updates,
        )

        self.assertEqual(selected_indices, [0, 1, 2])
        self.assertIn(
            "constant_scores_all_finite_clients",
            diagnostics.fallback_reason,
        )

    def test_zero_norm_and_nonfinite_updates_are_handled(self):
        global_parameters = torch.tensor([1.0, 0.0])
        updates = [
            torch.zeros(2),
            torch.tensor([float("nan"), 1.0]),
            torch.tensor([1.0, 0.0]),
        ]

        selected_indices, diagnostics = cosdefense_filter(
            global_parameters,
            updates,
        )

        self.assertEqual(selected_indices, [0])
        self.assertEqual(diagnostics.invalid_indices, [1])
        self.assertIsNone(diagnostics.raw_scores[1])
        self.assertIn(
            "zero_update_last_layer_norm_scored_zero",
            diagnostics.fallback_reason,
        )
        self.assertIn(
            "nonfinite_updates_rejected",
            diagnostics.fallback_reason,
        )

    def test_configured_last_layer_name_is_respected(self):
        global_parameters = OrderedDict([
            ("first.weight", torch.ones(2, 2)),
            ("second.weight", torch.ones(2, 2)),
        ])
        config = CosDefenseConfig(
            last_layer_name="first.weight",
        )

        self.assertEqual(
            resolve_last_layer_name(
                global_parameters,
                config.last_layer_name,
            ),
            "first.weight",
        )

    def test_configured_bias_parameter_is_rejected(self):
        global_parameters = OrderedDict([
            ("classifier.weight", torch.ones(2, 2)),
            ("classifier.bias", torch.ones(2)),
        ])

        with self.assertRaisesRegex(
            ValueError,
            "weight matrix",
        ):
            resolve_last_layer_name(
                global_parameters,
                "classifier.bias",
            )

    def test_server_returns_selected_clients_without_writeback(self):
        server = Server.__new__(Server)
        server.parameter_dict = {
            "model": OrderedDict([
                (
                    "classifier.weight",
                    torch.tensor([1.0, 0.0]),
                ),
            ]),
        }
        clients = [
            DummyClient(
                3,
                OrderedDict([
                    (
                        "classifier.weight",
                        torch.tensor([1.0, 1.0]),
                    ),
                ]),
            ),
            DummyClient(
                7,
                OrderedDict([
                    (
                        "classifier.weight",
                        torch.tensor([2.0, 0.0]),
                    ),
                ]),
            ),
        ]
        original_global = server.parameter_dict[
            "model"
        ]["classifier.weight"].clone()

        prepared = server.prepare_cosdefense(clients)

        self.assertEqual(
            [client.id for client in prepared["selected_clients"]],
            [3],
        )
        torch.testing.assert_close(
            server.parameter_dict["model"]["classifier.weight"],
            original_global,
        )


if __name__ == "__main__":
    unittest.main()

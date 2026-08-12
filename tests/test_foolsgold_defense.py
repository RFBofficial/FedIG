import os
import sys
import unittest
from collections import OrderedDict

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from foolsgold_defense import (  # noqa: E402
    FoolsGoldConfig,
    compute_foolsgold_weights,
    foolsgold,
)
from server import Server  # noqa: E402


class DummyClient:
    def __init__(self, client_id, parameters):
        self.id = client_id
        self.model_name = "model"
        self.W = parameters


def reference_foolsgold_weights(history):
    cosine = cosine_similarity(history) - np.eye(len(history))
    maximum_cosine = np.max(cosine, axis=1)
    for source_index in range(len(history)):
        for target_index in range(len(history)):
            if source_index == target_index:
                continue
            if maximum_cosine[source_index] < maximum_cosine[target_index]:
                cosine[source_index, target_index] *= (
                    maximum_cosine[source_index]
                    / maximum_cosine[target_index]
                )
    weights = 1 - np.max(cosine, axis=1)
    weights[weights > 1] = 1
    weights[weights < 0] = 0
    if np.max(weights) == 0:
        return np.zeros_like(weights), maximum_cosine
    weights = weights / np.max(weights)
    weights[weights == 1] = 0.99
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.log(weights / (1 - weights)) + 0.5
        weights[(np.isinf(weights) + weights) > 1] = 1
    weights[weights < 0] = 0
    return weights, maximum_cosine


class FoolsGoldDefenseTest(unittest.TestCase):
    def test_weights_match_original_algorithm(self):
        history = np.array([
            [1.0, 0.0, 0.0],
            [0.5, np.sqrt(0.75), 0.0],
            [0.0, 0.0, 1.0],
        ])
        expected_weights, expected_max_cosine = (
            reference_foolsgold_weights(history.copy())
        )

        weights, max_cosine, invalid_rows = (
            compute_foolsgold_weights(torch.tensor(history))
        )

        np.testing.assert_allclose(
            weights.numpy(),
            expected_weights,
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            max_cosine.numpy(),
            expected_max_cosine,
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertFalse(bool(invalid_rows.any().item()))

    def test_random_histories_match_original_algorithm(self):
        random = np.random.default_rng(20260611)
        for client_count in range(1, 9):
            for parameter_count in (1, 2, 7, 31):
                for _ in range(10):
                    history = random.normal(
                        size=(client_count, parameter_count)
                    )
                    expected_weights, expected_max_cosine = (
                        reference_foolsgold_weights(history.copy())
                    )

                    weights, max_cosine, invalid_rows = (
                        compute_foolsgold_weights(
                            torch.tensor(history)
                        )
                    )

                    np.testing.assert_allclose(
                        weights.numpy(),
                        expected_weights,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        max_cosine.numpy(),
                        expected_max_cosine,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    self.assertFalse(
                        bool(invalid_rows.any().item())
                    )

    def test_colluding_updates_are_downweighted(self):
        histories = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])

        weights, _, _ = compute_foolsgold_weights(histories)

        torch.testing.assert_close(
            weights,
            torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        )

    def test_single_client_receives_full_weight(self):
        weights, max_cosine, invalid_rows = (
            compute_foolsgold_weights(
                torch.tensor([[1.0, -1.0]])
            )
        )

        torch.testing.assert_close(
            weights,
            torch.ones(1, dtype=torch.float64),
        )
        torch.testing.assert_close(
            max_cosine,
            torch.zeros(1, dtype=torch.float64),
        )
        self.assertFalse(invalid_rows[0].item())

    def test_full_updates_are_weighted_and_divided_by_client_count(self):
        updates = [
            OrderedDict([
                ("features", torch.tensor([10.0, 0.0])),
                ("classifier", torch.tensor([1.0])),
            ]),
            OrderedDict([
                ("features", torch.tensor([20.0, 0.0])),
                ("classifier", torch.tensor([2.0])),
            ]),
            OrderedDict([
                ("features", torch.tensor([0.0, 30.0])),
                ("classifier", torch.tensor([3.0])),
            ]),
        ]
        histories = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])

        aggregated, diagnostics = foolsgold(
            updates,
            histories,
            similarity_parameter_name="features",
        )

        torch.testing.assert_close(
            aggregated["features"],
            torch.tensor([0.0, 10.0]),
        )
        torch.testing.assert_close(
            aggregated["classifier"],
            torch.tensor([1.0]),
        )
        self.assertEqual(
            diagnostics.predicted_malicious_indices,
            [0, 1],
        )

    def test_detection_threshold_does_not_change_soft_aggregation(self):
        updates = [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.5, np.sqrt(0.75), 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
        ]
        histories = torch.stack(updates)

        low_threshold_result = foolsgold(
            updates,
            histories,
            similarity_parameter_name="weight",
            config=FoolsGoldConfig(detection_threshold=0.4),
        )
        high_threshold_result = foolsgold(
            updates,
            histories,
            similarity_parameter_name="weight",
            config=FoolsGoldConfig(detection_threshold=0.6),
        )

        torch.testing.assert_close(
            low_threshold_result[0],
            high_threshold_result[0],
        )
        self.assertNotEqual(
            low_threshold_result[1].predicted_malicious_indices,
            high_threshold_result[1].predicted_malicious_indices,
        )

    def test_identical_zero_and_nonfinite_updates_are_stable(self):
        identical = torch.ones(3, 4)
        weights, _, _ = compute_foolsgold_weights(identical)
        torch.testing.assert_close(
            weights,
            torch.zeros(3, dtype=torch.float64),
        )
        _, identical_diagnostics = foolsgold(
            [row.clone() for row in identical],
            identical,
            similarity_parameter_name="weight",
        )
        self.assertIn(
            "zero_maximum_weight_all_zero_weights",
            identical_diagnostics.fallback_reason,
        )

        zero_weights, _, _ = compute_foolsgold_weights(
            torch.zeros(2, 4)
        )
        torch.testing.assert_close(
            zero_weights,
            torch.ones(2, dtype=torch.float64),
        )

        aggregated, diagnostics = foolsgold(
            [
                torch.tensor([1.0, 0.0]),
                torch.tensor([float("nan"), 2.0]),
            ],
            torch.tensor([
                [1.0, 0.0],
                [0.0, 1.0],
            ]),
            similarity_parameter_name="weight",
        )
        self.assertTrue(torch.isfinite(aggregated).all())
        self.assertEqual(diagnostics.client_weights[1], 0.0)
        self.assertIn(
            "nonfinite_updates_zero_weighted",
            diagnostics.fallback_reason,
        )

        history_weights, _, invalid_rows = compute_foolsgold_weights(
            torch.tensor([
                [1.0, 0.0],
                [float("inf"), 1.0],
            ])
        )
        self.assertEqual(history_weights[1].item(), 0.0)
        self.assertTrue(invalid_rows[1].item())

    def test_server_keeps_history_by_client_id_across_participation(self):
        server = Server.__new__(Server)
        server.parameter_dict = {
            "model": OrderedDict([
                (
                    "frozen.weight",
                    torch.zeros(2, requires_grad=False),
                ),
                (
                    "features.weight",
                    torch.zeros(2, requires_grad=True),
                ),
                (
                    "classifier.weight",
                    torch.zeros(2, requires_grad=True),
                ),
                (
                    "classifier.bias",
                    torch.zeros(1, requires_grad=True),
                ),
            ]),
        }
        server.foolsgold_history = {}

        def client(client_id, similarity_update):
            return DummyClient(
                client_id,
                OrderedDict([
                    ("frozen.weight", torch.zeros(2)),
                    ("features.weight", torch.zeros(2)),
                    (
                        "classifier.weight",
                        torch.tensor(similarity_update, dtype=torch.float32),
                    ),
                    ("classifier.bias", torch.zeros(1)),
                ]),
            )

        server.prepare_foolsgold([
            client(2, [1.0, 0.0]),
            client(7, [0.0, 1.0]),
        ])
        server.prepare_foolsgold([
            client(2, [1.0, 0.0]),
        ])

        torch.testing.assert_close(
            server.foolsgold_history["model"][2],
            torch.tensor([2.0, 0.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            server.foolsgold_history["model"][7],
            torch.tensor([0.0, 1.0], dtype=torch.float64),
        )

        prepared = server.prepare_foolsgold([
            client(7, [0.0, 1.0]),
            client(2, [1.0, 0.0]),
        ])
        self.assertEqual(
            prepared["diagnostics"].similarity_parameter_name,
            "classifier.weight",
        )
        self.assertEqual(
            [item.id for item in prepared["selected_clients"]],
            [7, 2],
        )
        server.apply_aggregated_update(
            prepared["model_name"],
            prepared["aggregated_update"],
        )
        torch.testing.assert_close(
            server.parameter_dict["model"]["classifier.weight"],
            torch.tensor([0.5, 0.5]),
        )


if __name__ == "__main__":
    unittest.main()

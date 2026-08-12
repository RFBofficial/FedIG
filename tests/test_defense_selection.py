import os
import sys
import unittest
from collections import OrderedDict

import numpy as np
import torch


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from defense import (  # noqa: E402
    SUPPORTED_DEFENSE_METHODS,
    apply_passthrough_defense,
    ensure_defense_implemented,
    multi_krum,
    normalize_defense_method,
    resolve_configured_defense_method,
    trimmed_mean,
)


class DummyClient:
    def __init__(self, client_id):
        self.id = client_id


class DefenseSelectionTest(unittest.TestCase):
    def test_all_requested_methods_are_registered(self):
        self.assertEqual(
            set(SUPPORTED_DEFENSE_METHODS),
            {
                "FedIG",
                "none",
                "Multi-Krum",
                "Trimmed-Mean",
                "Foolsgold",
                "SignGuard",
                "CosDefense",
            },
        )

    def test_method_aliases_are_normalized(self):
        self.assertEqual(
            normalize_defense_method("multi_krum"),
            "Multi-Krum",
        )
        self.assertEqual(
            normalize_defense_method("trimmedmean"),
            "Trimmed-Mean",
        )
        self.assertEqual(
            normalize_defense_method("cosdefense"),
            "CosDefense",
        )
        self.assertEqual(
            normalize_defense_method("FOOLSGOLD"),
            "Foolsgold",
        )

    def test_requested_methods_are_implemented(self):
        self.assertEqual(
            ensure_defense_implemented("SignGuard"),
            "SignGuard",
        )
        self.assertEqual(
            ensure_defense_implemented("CosDefense"),
            "CosDefense",
        )
        self.assertEqual(
            ensure_defense_implemented("Foolsgold"),
            "Foolsgold",
        )

    def test_fedig_aggregation_mode_is_supported(self):
        self.assertEqual(
            resolve_configured_defense_method(
                aggregation_mode="FedIG_fedavg",
            ),
            "FedIG",
        )

    def test_none_accepts_every_client(self):
        clients = [DummyClient(1), DummyClient(3)]
        result = apply_passthrough_defense(clients)
        self.assertEqual(result.accepted_clients, clients)
        np.testing.assert_array_equal(
            result.predicted_labels,
            np.zeros(2, dtype=int),
        )

    def test_multi_krum_filters_distant_tensor_update(self):
        updates = [
            torch.tensor([0.00, 1.00]),
            torch.tensor([0.01, 1.01]),
            torch.tensor([-0.01, 0.99]),
            torch.tensor([0.02, 1.00]),
            torch.tensor([0.00, 0.98]),
            torch.tensor([0.01, 0.99]),
            torch.tensor([100.0, -100.0]),
        ]
        aggregated, selected_indices, scores = multi_krum(
            updates,
            f=1,
        )

        self.assertNotIn(6, selected_indices)
        self.assertEqual(len(selected_indices), 6)
        torch.testing.assert_close(
            aggregated,
            torch.stack(updates[:6]).mean(dim=0),
        )
        self.assertEqual(tuple(scores.shape), (7,))

    def test_multi_krum_rejects_invalid_client_count(self):
        with self.assertRaisesRegex(ValueError, "n > 2f"):
            multi_krum(
                [torch.tensor([float(i)]) for i in range(4)],
                f=1,
            )

    def test_trimmed_mean_supports_ordered_parameter_updates(self):
        updates = [
            OrderedDict([
                ("weight", torch.tensor([value, value + 10.0])),
                ("bias", torch.tensor([value])),
            ])
            for value in [-100.0, 0.0, 1.0, 2.0, 100.0]
        ]
        aggregated, trim_num = trimmed_mean(
            updates,
            trim_num=1,
        )

        self.assertIsInstance(aggregated, OrderedDict)
        self.assertEqual(trim_num, 1)
        torch.testing.assert_close(
            aggregated["weight"],
            torch.tensor([1.0, 11.0]),
        )
        torch.testing.assert_close(
            aggregated["bias"],
            torch.tensor([1.0]),
        )

    def test_trimmed_mean_ratio_and_constraint(self):
        updates = [
            torch.tensor([float(value)])
            for value in [-10, 0, 1, 2, 10]
        ]
        aggregated, trim_num = trimmed_mean(
            updates,
            trim_ratio=0.2,
        )
        self.assertEqual(trim_num, 1)
        torch.testing.assert_close(
            aggregated,
            torch.tensor([1.0]),
        )

        with self.assertRaisesRegex(ValueError, "2 \\* trim_num < n"):
            trimmed_mean(updates, trim_num=3)


if __name__ == "__main__":
    unittest.main()

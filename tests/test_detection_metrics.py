import os
import sys
import unittest


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from detection_metrics import (  # noqa: E402
    detection_metrics_from_labels,
    update_average_attack_rounds,
)


class DummyClient:
    def __init__(self, client_id):
        self.id = client_id


class DetectionMetricsTest(unittest.TestCase):
    def test_dacc_all_dacc_mali_fpr_and_fnr_use_definitions(self):
        dacc_all, dacc_mali, fpr, fnr, counts = (
            detection_metrics_from_labels(
                [0, 0, 1, 1],
                [0, 1, 1, 0],
            )
        )

        self.assertEqual(dacc_all, 0.5)
        self.assertEqual(dacc_mali, 0.5)
        self.assertEqual(fpr, 0.5)
        self.assertEqual(fnr, 0.5)
        self.assertEqual(
            counts,
            {
                "tp": 1,
                "tn": 1,
                "fp": 1,
                "fn": 1,
                "malicious_count": 2,
                "benign_count": 2,
                "total_count": 4,
            },
        )

    def test_all_malicious_clients_missed_matches_requested_example(self):
        dacc_all, dacc_mali, fpr, fnr, _ = (
            detection_metrics_from_labels(
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            )
        )

        self.assertEqual(dacc_all, 0.8)
        self.assertEqual(dacc_mali, 0.0)
        self.assertEqual(fpr, 0.0)
        self.assertEqual(fnr, 1.0)

    def test_dacc_mali_is_zero_without_malicious_clients(self):
        dacc_all, dacc_mali, _, fnr, _ = (
            detection_metrics_from_labels(
                [0, 0],
                [0, 0],
            )
        )

        self.assertEqual(dacc_all, 1.0)
        self.assertEqual(dacc_mali, 0.0)
        self.assertEqual(fnr, 0.0)

    def test_aar_accumulates_only_undetected_aggregated_attackers(self):
        cumulative_rounds = {2: 0, 3: 0}
        clients = {
            client_id: DummyClient(client_id)
            for client_id in range(4)
        }

        aar = update_average_attack_rounds(
            cumulative_rounds,
            [clients[0], clients[2], clients[3]],
            [0, 0, 1],
            [clients[0], clients[2], clients[3]],
        )
        self.assertEqual(aar, 0.5)
        self.assertEqual(cumulative_rounds, {2: 1, 3: 0})

        aar = update_average_attack_rounds(
            cumulative_rounds,
            [clients[2], clients[3]],
            [0, 0],
            [clients[2]],
        )
        self.assertEqual(aar, 1.0)
        self.assertEqual(cumulative_rounds, {2: 2, 3: 0})

        aar = update_average_attack_rounds(
            cumulative_rounds,
            [clients[2], clients[3]],
            [1, 0],
            [clients[2], clients[3]],
        )
        self.assertEqual(aar, 1.5)
        self.assertEqual(cumulative_rounds, {2: 2, 3: 1})

    def test_aar_is_unchanged_when_attackers_do_not_participate(self):
        cumulative_rounds = {2: 3, 3: 1}
        benign_client = DummyClient(0)

        aar = update_average_attack_rounds(
            cumulative_rounds,
            [benign_client],
            [0],
            [benign_client],
        )

        self.assertEqual(aar, 2.0)
        self.assertEqual(cumulative_rounds, {2: 3, 3: 1})

    def test_aar_is_non_mali_without_malicious_clients(self):
        benign_client = DummyClient(0)

        aar = update_average_attack_rounds(
            {},
            [benign_client],
            [0],
            [benign_client],
        )

        self.assertEqual(aar, "non_mali")


if __name__ == "__main__":
    unittest.main()

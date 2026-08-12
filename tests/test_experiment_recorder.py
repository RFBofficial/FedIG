import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from experiment_recorder import (  # noqa: E402
    COSDEFENSE_CSV_FIELDS,
    ExperimentRecorder,
    FEDIG_CSV_FIELDS,
    FOOLSGOLD_CSV_FIELDS,
    SIGNGUARD_CSV_FIELDS,
)
from detection_metrics import (  # noqa: E402
    AAR_CSV_FIELD,
    DACC_ALL_CSV_FIELD,
    DACC_MALI_CSV_FIELD,
    FNR_CSV_FIELD,
    FPR_CSV_FIELD,
)


COMMON_METRIC_CSV_FIELDS = {
    DACC_ALL_CSV_FIELD,
    DACC_MALI_CSV_FIELD,
    FPR_CSV_FIELD,
    FNR_CSV_FIELD,
    AAR_CSV_FIELD,
}

OLD_METRIC_CSV_FIELDS = {
    "DACC(detection_accuracy)",
    "detection_accuracy",
    "false_positive_rate",
    "false_negative_rate",
    "average_attack_rounds",
}

OLD_SHAPLEY_CSV_FIELDS = {
    "validation_shapley_contribution_enabled",
    "validation_shapley_values",
    "validation_shapley_contribution_percentages",
    "validation_shapley_rewards",
    "validation_shapley_reward_fallback_reason",
    "validation_shapley_benign_reward_percentage",
    "validation_shapley_malicious_reward_percentage",
    "validation_shapley_benign_reward",
    "validation_shapley_malicious_reward",
    "validation_shapley_method",
    "validation_shapley_samples",
    "contribution_baseline_validation_accuracy",
}


class ExperimentRecorderTest(unittest.TestCase):
    def test_skipped_tacc_is_explicit_and_accuracy_is_blank(self):
        hp = {
            "log_id": 11,
            "dataset": "fmnist",
            "attack_method": "ACE",
            "defense_method": "none",
            "aggregation_mode": "fedavg",
            "models": {"ConvNet": 10},
            "random_seed": 4,
            "alpha": 0.1,
            "attack_rate": 0.3,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = ExperimentRecorder(temp_dir, hp)
            recorder.append_round({
                "log_id": 11,
                "round": 1,
                "tacc_tested_this_round": False,
            })
            recorder.append_round({
                "log_id": 11,
                "round": 2,
                "tacc_tested_this_round": True,
                "global_test_accuracy_after_aggregation": 0.75,
            })
            with open(
                recorder.csv_path,
                newline="",
                encoding="utf-8",
            ) as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(rows[0]["tacc_tested_this_round"], "False")
        self.assertEqual(
            rows[0]["global_test_accuracy_after_aggregation"],
            "",
        )
        self.assertEqual(rows[1]["tacc_tested_this_round"], "True")
        self.assertEqual(
            rows[1]["global_test_accuracy_after_aggregation"],
            "0.75",
        )

    def test_writes_hyperparameters_and_round_csv(self):
        hp = {
            "log_id": 7,
            "dataset": "fmnist",
            "attack_method": "ACE",
            "defense_method": "none",
            "aggregation_mode": "fedavg",
            "models": {"ConvNet": 10},
            "random_seed": 4,
            "alpha": 0.1,
            "attack_rate": 0.3,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = ExperimentRecorder(temp_dir, hp)
            recorder.append_round({
                "log_id": 7,
                "round": 1,
                "participating_clients": [0, 1],
                "predicted_labels": np.array([0, 1]),
                DACC_ALL_CSV_FIELD: 0.75,
                DACC_MALI_CSV_FIELD: 0.5,
                FPR_CSV_FIELD: 0.1,
                FNR_CSV_FIELD: 0.2,
                AAR_CSV_FIELD: "non_mali",
                "gradient_cosine_contribution_percentages": [
                    80.0,
                    20.0,
                ],
                "round_reward_budget": 100.0,
                "gradient_cosine_rewards": [80.0, 20.0],
                "contribution_reward_fallback_reason": "",
                "gradient_cosine_benign_reward_percentage": 80.0,
                "gradient_cosine_malicious_reward_percentage": 20.0,
                "gradient_cosine_benign_reward": 80.0,
                "gradient_cosine_malicious_reward": 20.0,
                "cgsv_contribution_percentages": [
                    60.0,
                    40.0,
                ],
                "cgsv_rewards": [60.0, 40.0],
                "cgsv_benign_reward_percentage": 60.0,
                "cgsv_malicious_reward_percentage": 40.0,
                "cgsv_benign_reward": 60.0,
                "cgsv_malicious_reward": 40.0,
                "validation_loo_contribution_percentages": [
                    70.0,
                    30.0,
                ],
                "validation_loo_rewards": [70.0, 30.0],
                "validation_loo_benign_reward_percentage": 70.0,
                "validation_loo_malicious_reward_percentage": 30.0,
                "validation_loo_benign_reward": 70.0,
                "validation_loo_malicious_reward": 30.0,
                "mc_shapley_values": [0.1, 0.2],
                "mc_shapley_contribution_percentages": [
                    33.333333,
                    66.666667,
                ],
                "mc_shapley_rewards": [33.333333, 66.666667],
                "mc_shapley_reward_fallback_reason": "",
                "mc_shapley_benign_reward_percentage": 33.333333,
                "mc_shapley_malicious_reward_percentage": 66.666667,
                "mc_shapley_benign_reward": 33.333333,
                "mc_shapley_malicious_reward": 66.666667,
                "mc_shapley_method": "monte_carlo_validation_shapley",
                "mc_shapley_samples": 8,
                "mc_shapley_seed": 5,
                "mc_shapley_coalitions_evaluated": 4,
                "mc_shapley_full_validation_accuracy": 0.75,
                "mc_shapley_baseline_validation_accuracy": 0.5,
                "hyperparameters_json": hp,
            })

            with open(
                recorder.hyperparameters_path,
                encoding="utf-8",
            ) as hp_file:
                self.assertEqual(json.load(hp_file), hp)

            with open(
                recorder.csv_path,
                newline="",
                encoding="utf-8",
            ) as csv_file:
                rows = list(csv.DictReader(csv_file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["round"], "1")
            self.assertEqual(
                json.loads(rows[0]["participating_clients"]),
                [0, 1],
            )
            self.assertEqual(
                json.loads(rows[0]["predicted_labels"]),
                [0, 1],
            )
            self.assertEqual(
                json.loads(rows[0]["hyperparameters_json"]),
                hp,
            )
            self.assertEqual(
                rows[0][DACC_ALL_CSV_FIELD],
                "0.75",
            )
            self.assertEqual(
                rows[0][DACC_MALI_CSV_FIELD],
                "0.5",
            )
            self.assertEqual(rows[0][FPR_CSV_FIELD], "0.1")
            self.assertEqual(rows[0][FNR_CSV_FIELD], "0.2")
            self.assertEqual(rows[0][AAR_CSV_FIELD], "non_mali")
            self.assertEqual(
                json.loads(
                    rows[0][
                        "gradient_cosine_contribution_percentages"
                    ]
                ),
                [80.0, 20.0],
            )
            self.assertEqual(rows[0]["round_reward_budget"], "100.0")
            self.assertEqual(
                json.loads(rows[0]["gradient_cosine_rewards"]),
                [80.0, 20.0],
            )
            self.assertEqual(
                json.loads(
                    rows[0][
                        "cgsv_contribution_percentages"
                    ]
                ),
                [60.0, 40.0],
            )
            self.assertEqual(
                json.loads(rows[0]["validation_loo_rewards"]),
                [70.0, 30.0],
            )
            self.assertEqual(
                json.loads(rows[0]["mc_shapley_values"]),
                [0.1, 0.2],
            )
            self.assertEqual(rows[0]["mc_shapley_samples"], "8")
            self.assertEqual(
                rows[0]["mc_shapley_method"],
                "monte_carlo_validation_shapley",
            )
            self.assertEqual(
                rows[0][
                    "gradient_cosine_malicious_reward_percentage"
                ],
                "20.0",
            )
            self.assertEqual(
                rows[0][
                    "cgsv_benign_reward_percentage"
                ],
                "60.0",
            )
            self.assertTrue(
                set(SIGNGUARD_CSV_FIELDS).isdisjoint(rows[0])
            )
            self.assertTrue(
                set(FOOLSGOLD_CSV_FIELDS).isdisjoint(rows[0])
            )
            self.assertTrue(
                set(COSDEFENSE_CSV_FIELDS).isdisjoint(rows[0])
            )
            self.assertTrue(
                COMMON_METRIC_CSV_FIELDS.issubset(rows[0])
            )
            self.assertTrue(
                OLD_METRIC_CSV_FIELDS.isdisjoint(rows[0])
            )
            self.assertTrue(
                OLD_SHAPLEY_CSV_FIELDS.isdisjoint(rows[0])
            )
            self.assertIn("cgsv_values", rows[0])
            self.assertIn("cgsv_method", rows[0])
            self.assertIn("mc_shapley_values", rows[0])
            self.assertIn("mc_shapley_method", rows[0])
            self.assertTrue(
                set(FEDIG_CSV_FIELDS).isdisjoint(rows[0])
            )

    def test_defense_specific_columns_are_conditional(self):
        for log_id, defense_method in enumerate([
            "FedIG",
            "none",
            "Multi-Krum",
            "Trimmed-Mean",
            "CosDefense",
        ], start=20):
            hp = {
                "log_id": log_id,
                "dataset": "fmnist",
                "attack_method": "ACE",
                "defense_method": defense_method,
                "aggregation_mode": "fedavg",
                "models": {"ConvNet": 10},
                "random_seed": 4,
                "alpha": 0.1,
                "attack_rate": 0.3,
            }
            with self.subTest(defense_method=defense_method):
                with tempfile.TemporaryDirectory() as temp_dir:
                    recorder = ExperimentRecorder(temp_dir, hp)
                    with open(
                        recorder.csv_path,
                        newline="",
                        encoding="utf-8",
                    ) as csv_file:
                        fieldnames = csv.DictReader(
                            csv_file
                        ).fieldnames
                    self.assertTrue(
                        COMMON_METRIC_CSV_FIELDS.issubset(
                            fieldnames
                        )
                    )
                    self.assertTrue(
                        OLD_METRIC_CSV_FIELDS.isdisjoint(
                            fieldnames
                        )
                    )
                    self.assertTrue(
                        OLD_SHAPLEY_CSV_FIELDS.isdisjoint(
                            fieldnames
                        )
                    )
                    self.assertIn("cgsv_values", fieldnames)
                    self.assertIn("mc_shapley_values", fieldnames)
                    if defense_method == "FedIG":
                        self.assertTrue(
                            set(FEDIG_CSV_FIELDS).issubset(
                                fieldnames
                            )
                        )
                    else:
                        self.assertTrue(
                            set(FEDIG_CSV_FIELDS).isdisjoint(
                                fieldnames
                            )
                        )
                    self.assertTrue(
                        set(SIGNGUARD_CSV_FIELDS).isdisjoint(
                            fieldnames
                        )
                    )
                    if defense_method == "CosDefense":
                        self.assertTrue(
                            set(COSDEFENSE_CSV_FIELDS).issubset(
                                fieldnames
                            )
                        )
                    else:
                        self.assertTrue(
                            set(COSDEFENSE_CSV_FIELDS).isdisjoint(
                                fieldnames
                            )
                        )
                    self.assertTrue(
                        set(FOOLSGOLD_CSV_FIELDS).isdisjoint(
                            fieldnames
                        )
                    )

    def test_signguard_columns_are_created_only_for_signguard(self):
        hp = {
            "log_id": 8,
            "dataset": "fmnist",
            "attack_method": "ACE",
            "defense_method": "SignGuard",
            "aggregation_mode": "fedavg",
            "models": {"ConvNet": 10},
            "random_seed": 4,
            "alpha": 0.1,
            "attack_rate": 0.3,
        }
        signguard_values = {
            "signguard_selected_client_ids": [1, 2],
            "signguard_update_norms": [0.5, 0.7, 10.0],
            "signguard_cluster_labels": [0, 0, 1],
            "signguard_norm_median": 0.7,
            "signguard_clip_threshold": 0.7,
            "signguard_sample_start": 3,
            "signguard_sample_size": 5,
            "signguard_bandwidth": 0.2,
            "signguard_fallback_reason": "",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = ExperimentRecorder(temp_dir, hp)
            recorder.append_round({
                "log_id": 8,
                "round": 1,
                **signguard_values,
            })
            with open(
                recorder.csv_path,
                newline="",
                encoding="utf-8",
            ) as csv_file:
                reader = csv.DictReader(csv_file)
                row = next(reader)
                self.assertTrue(
                    set(SIGNGUARD_CSV_FIELDS).issubset(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    COMMON_METRIC_CSV_FIELDS.issubset(
                        reader.fieldnames
                    )
                )

            self.assertEqual(
                json.loads(row["signguard_selected_client_ids"]),
                [1, 2],
            )
            self.assertEqual(
                json.loads(row["signguard_cluster_labels"]),
                [0, 0, 1],
            )
            self.assertTrue(
                set(COSDEFENSE_CSV_FIELDS).isdisjoint(row)
            )
            self.assertTrue(
                set(FOOLSGOLD_CSV_FIELDS).isdisjoint(row)
            )
            self.assertTrue(
                set(FEDIG_CSV_FIELDS).isdisjoint(row)
            )

    def test_cosdefense_columns_are_created_only_for_cosdefense(self):
        hp = {
            "log_id": 9,
            "dataset": "fmnist",
            "attack_method": "ACE",
            "defense_method": "CosDefense",
            "aggregation_mode": "fedavg",
            "models": {"ConvNet": 10},
            "random_seed": 4,
            "alpha": 0.1,
            "attack_rate": 0.3,
        }
        cosdefense_values = {
            "cosdefense_selected_client_ids": [0, 2],
            "cosdefense_raw_scores": [0.1, 0.9, 0.2],
            "cosdefense_normalized_scores": [0.0, 1.0, 0.125],
            "cosdefense_threshold": 0.375,
            "cosdefense_score_min": 0.1,
            "cosdefense_score_max": 0.9,
            "cosdefense_last_layer_name": "classifier.weight",
            "cosdefense_invalid_client_ids": [],
            "cosdefense_fallback_reason": "",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = ExperimentRecorder(temp_dir, hp)
            recorder.append_round({
                "log_id": 9,
                "round": 1,
                **cosdefense_values,
            })
            with open(
                recorder.csv_path,
                newline="",
                encoding="utf-8",
            ) as csv_file:
                reader = csv.DictReader(csv_file)
                row = next(reader)
                self.assertTrue(
                    set(COSDEFENSE_CSV_FIELDS).issubset(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(SIGNGUARD_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(FOOLSGOLD_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(FEDIG_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )

            self.assertEqual(
                json.loads(row["cosdefense_selected_client_ids"]),
                [0, 2],
            )
            self.assertEqual(
                row["cosdefense_last_layer_name"],
                "classifier.weight",
            )

    def test_foolsgold_columns_are_created_only_for_foolsgold(self):
        hp = {
            "log_id": 10,
            "dataset": "fmnist",
            "attack_method": "ACE",
            "defense_method": "Foolsgold",
            "aggregation_mode": "fedavg",
            "models": {"ConvNet": 10},
            "random_seed": 4,
            "alpha": 0.1,
            "attack_rate": 0.3,
        }
        foolsgold_values = {
            "foolsgold_client_weights": [1.0, 0.0],
            "foolsgold_max_cosine_similarities": [0.0, 1.0],
            "foolsgold_detection_threshold": 0.5,
            "foolsgold_similarity_parameter_name": "classifier.weight",
            "foolsgold_predicted_malicious_client_ids": [7],
            "foolsgold_fallback_reason": "",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = ExperimentRecorder(temp_dir, hp)
            recorder.append_round({
                "log_id": 10,
                "round": 1,
                **foolsgold_values,
            })
            with open(
                recorder.csv_path,
                newline="",
                encoding="utf-8",
            ) as csv_file:
                reader = csv.DictReader(csv_file)
                row = next(reader)
                self.assertTrue(
                    set(FOOLSGOLD_CSV_FIELDS).issubset(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    COMMON_METRIC_CSV_FIELDS.issubset(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(SIGNGUARD_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(COSDEFENSE_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )
                self.assertTrue(
                    set(FEDIG_CSV_FIELDS).isdisjoint(
                        reader.fieldnames
                    )
                )

            self.assertEqual(
                json.loads(row["foolsgold_client_weights"]),
                [1.0, 0.0],
            )
            self.assertEqual(
                json.loads(
                    row["foolsgold_predicted_malicious_client_ids"]
                ),
                [7],
            )
            self.assertEqual(
                row["foolsgold_similarity_parameter_name"],
                "classifier.weight",
            )


if __name__ == "__main__":
    unittest.main()

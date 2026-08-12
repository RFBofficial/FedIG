import csv
import json
import os
import re
from datetime import datetime

import numpy as np

from detection_metrics import (
    AAR_CSV_FIELD,
    DACC_ALL_CSV_FIELD,
    DACC_MALI_CSV_FIELD,
    FNR_CSV_FIELD,
    FPR_CSV_FIELD,
)


DETECTION_CSV_FIELDS = [
    "log_id",
    "round",
    "participating_clients",
    "participating_clients_count",
    "malicious_clients_in_round",
    "benign_clients_in_round",
    "active_attack_labels",
    "defense_method",
    "effective_defense_method",
    "fedig_active_rounds",
    "fedig_active_this_round",
    "fedig_skip_reason",
    "defense_scores",
    "defense_selected_client_ids",
    "permanently_excluded_client_ids_this_round",
    "permanently_excluded_client_ids_total",
    "multi_krum_f",
    "multi_krum_neighbor_count",
    "trimmed_mean_trim_num",
    "trimmed_mean_trim_ratio",
    "contribution_clients",
    "gradient_cosine_contribution_enabled",
    "cgsv_contribution_enabled",
    "validation_loo_contribution_enabled",
    "mc_shapley_contribution_enabled",
    DACC_ALL_CSV_FIELD,
    DACC_MALI_CSV_FIELD,
    FPR_CSV_FIELD,
    FNR_CSV_FIELD,
    AAR_CSV_FIELD,
    "tacc_tested_this_round",
    "global_test_accuracy_after_aggregation",
    "gradient_cosine_similarities",
    "gradient_cosine_contribution_percentages",
    "round_reward_budget",
    "gradient_cosine_rewards",
    "contribution_reward_fallback_reason",
    "gradient_cosine_benign_reward_percentage",
    "gradient_cosine_malicious_reward_percentage",
    "gradient_cosine_benign_reward",
    "gradient_cosine_malicious_reward",
    "cgsv_values",
    "cgsv_contribution_percentages",
    "cgsv_rewards",
    "cgsv_reward_fallback_reason",
    "cgsv_benign_reward_percentage",
    "cgsv_malicious_reward_percentage",
    "cgsv_benign_reward",
    "cgsv_malicious_reward",
    "validation_loo_values",
    "validation_loo_contribution_percentages",
    "validation_loo_rewards",
    "validation_loo_reward_fallback_reason",
    "validation_loo_benign_reward_percentage",
    "validation_loo_malicious_reward_percentage",
    "validation_loo_benign_reward",
    "validation_loo_malicious_reward",
    "mc_shapley_values",
    "mc_shapley_contribution_percentages",
    "mc_shapley_rewards",
    "mc_shapley_reward_fallback_reason",
    "mc_shapley_benign_reward_percentage",
    "mc_shapley_malicious_reward_percentage",
    "mc_shapley_benign_reward",
    "mc_shapley_malicious_reward",
    "cgsv_method",
    "mc_shapley_method",
    "mc_shapley_samples",
    "mc_shapley_seed",
    "mc_shapley_coalitions_evaluated",
    "mc_shapley_full_validation_accuracy",
    "mc_shapley_baseline_validation_accuracy",
    "contribution_full_validation_accuracy",
    "contribution_coalitions_evaluated",
    "contribution_evaluation_total_time_sec",
    "true_positive",
    "true_negative",
    "false_positive",
    "false_negative",
    "missed_malicious_users",
    "avg_missed_malicious_users_so_far",
    "detected_malicious_users",
    "benign_users_wrongly_filtered",
    "filtered_clients_count",
    "remaining_client_count_after_detection",
    "benign_avg_reconstruction_loss",
    "malicious_avg_reconstruction_loss",
    "reconstruction_losses",
    "real_labels",
    "predicted_labels",
    "defense_detection_total_time_sec",
    "avg_client_defense_time_sec",
    "client_defense_time_sec_list",
    "avg_client_bilevel_iters",
    "client_bilevel_iter_list",
    "hyperparameters_json",
]

FEDIG_CSV_FIELDS = [
    "bilevel_stop_threshold",
    "detection_threshold",
    "reconstruction_loss",
    "reconstruction_loss_mode",
    "cosine_loss_weight",
    "l2_loss_weight",
    "client_gaussian_noise_levels",
]

SIGNGUARD_CSV_FIELDS = [
    "signguard_selected_client_ids",
    "signguard_update_norms",
    "signguard_cluster_labels",
    "signguard_norm_median",
    "signguard_clip_threshold",
    "signguard_sample_start",
    "signguard_sample_size",
    "signguard_bandwidth",
    "signguard_fallback_reason",
]

COSDEFENSE_CSV_FIELDS = [
    "cosdefense_selected_client_ids",
    "cosdefense_raw_scores",
    "cosdefense_normalized_scores",
    "cosdefense_threshold",
    "cosdefense_score_min",
    "cosdefense_score_max",
    "cosdefense_last_layer_name",
    "cosdefense_invalid_client_ids",
    "cosdefense_fallback_reason",
]

FOOLSGOLD_CSV_FIELDS = [
    "foolsgold_client_weights",
    "foolsgold_max_cosine_similarities",
    "foolsgold_detection_threshold",
    "foolsgold_similarity_parameter_name",
    "foolsgold_predicted_malicious_client_ids",
    "foolsgold_fallback_reason",
]


def detection_csv_fields(defense_method):
    fields = list(DETECTION_CSV_FIELDS)
    if defense_method == "FedIG":
        fields.extend(FEDIG_CSV_FIELDS)
    elif defense_method == "SignGuard":
        fields.extend(SIGNGUARD_CSV_FIELDS)
    elif defense_method == "CosDefense":
        fields.extend(COSDEFENSE_CSV_FIELDS)
    elif defense_method == "Foolsgold":
        fields.extend(FOOLSGOLD_CSV_FIELDS)
    return fields


def json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def sanitize_path_component(value, max_length=80):
    text = re.sub(r"[^A-Za-z0-9._=-]+", "_", str(value))
    text = text.strip("._-")
    return (text or "na")[:max_length]


def get_model_summary(hp):
    models_hp = hp.get("models", {})
    if not isinstance(models_hp, dict):
        return sanitize_path_component(models_hp)
    return "-".join(
        sanitize_path_component(f"{model_name}{count}")
        for model_name, count in sorted(models_hp.items())
    )


def build_detection_result_dir(base_path, hp):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_parts = [
        timestamp,
        hp.get("dataset", "dataset"),
        hp.get("attack_method", "attack"),
        hp.get("defense_method", "FedIG"),
        hp.get("aggregation_mode", "aggregation"),
        f"models_{get_model_summary(hp)}",
        f"seed{hp.get('random_seed', 'na')}",
        f"alpha{hp.get('alpha', 'na')}",
        f"attack_rate{hp.get('attack_rate', 'na')}",
        f"log{hp.get('log_id', 'na')}",
    ]
    folder_name = "__".join(
        sanitize_path_component(part)
        for part in folder_parts
    )
    return os.path.join(base_path or "exper_results", folder_name)


class ExperimentRecorder:
    def __init__(self, exper_results_path, hp):
        self.csv_fields = detection_csv_fields(
            hp.get("defense_method")
        )
        self.record_dir = build_detection_result_dir(
            exper_results_path,
            hp,
        )
        os.makedirs(self.record_dir, exist_ok=True)
        log_id = hp["log_id"]
        self.csv_path = os.path.join(
            self.record_dir,
            f"detection_round_metrics_xp_{log_id}.csv",
        )
        self.hyperparameters_path = os.path.join(
            self.record_dir,
            f"hyperparameters_xp_{log_id}.txt",
        )

        with open(
            self.csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=self.csv_fields,
            )
            writer.writeheader()

        with open(
            self.hyperparameters_path,
            "w",
            encoding="utf-8",
        ) as hp_file:
            hp_file.write(
                json.dumps(
                    hp,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    default=json_default,
                )
            )
            hp_file.write("\n")

    def print_paths(self):
        print({
            "detection_record_dir": self.record_dir,
            "detection_round_metrics_csv": self.csv_path,
            "hyperparameters_txt": self.hyperparameters_path,
        })

    def append_round(self, row):
        serializable_row = {}
        for key in self.csv_fields:
            value = row.get(key, "")
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, (list, tuple, dict)):
                value = json.dumps(
                    value,
                    ensure_ascii=False,
                    default=json_default,
                )
            serializable_row[key] = value

        with open(
            self.csv_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=self.csv_fields,
            )
            writer.writerow(serializable_row)

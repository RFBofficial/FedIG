from copy import deepcopy
import itertools as it
from client import *
from utils import *
from server import Server
from image_synthesizer import Synthesizer
from experiment_recorder import ExperimentRecorder
from defense import (
  SUPPORTED_DEFENSE_METHODS,
  apply_passthrough_defense,
  resolve_configured_defense_method,
)
from signguard_defense import SignGuardConfig
from cosdefense_defense import CosDefenseConfig
from foolsgold_defense import FoolsGoldConfig
from detection_metrics import (
  AAR_CSV_FIELD,
  DACC_ALL_CSV_FIELD,
  DACC_MALI_CSV_FIELD,
  FNR_CSV_FIELD,
  FPR_CSV_FIELD,
  detection_counts,
  detection_metrics_from_labels,
  update_average_attack_rounds,
)
from gradient_contribution import (
  compute_cgsv_values,
  compute_gradient_cosine_similarities,
  compute_validation_mc_shapley_metrics,
  compute_validation_loo_metrics,
  contribution_values_to_float_list,
  model_update_vector,
  resolve_active_attack_labels,
)
from contribution_rewards import (
  compute_cosine_reward_distribution,
  compute_reward_distribution,
  summarize_reward_groups,
)
from fedig_schedule import (
  has_any_fedig_active_round,
  is_fedig_active_round,
  resolve_fedig_active_rounds,
  resolve_fedig_threshold_schedule,
  resolve_fedig_thresholds_for_round,
)
from tacc_evaluation import (
  evaluate_tacc_after_round,
  resolve_tacc_evaluation_enabled,
  resolve_tacc_evaluation_rounds,
  tacc_evaluation_skip_reason,
)
import resource
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist, pdist
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (2048, rlimit[1]))
np.set_printoptions(precision=4, suppress=True)
import json
def reduce_average(target, sources):
  for name in target:
      target[name].data = torch.mean(torch.stack([source[name].detach() for source in sources]), dim=0).clone()

channel_dict =  {
  "cifar10": 3,
  "cinic10": 3,
  "fmnist": 1,
}
imsize_dict =  {
  "cifar10": (32, 32),
  "cinic10": (32, 32),
  "fmnist": (28, 28),
}
parser = argparse.ArgumentParser()
parser.add_argument("--start", default=0, type=int)
parser.add_argument("--end", default=None, type=int)
parser.add_argument("--hp", default=None, type=str)
parser.add_argument("--DATA_PATH", default=None, type=str)
parser.add_argument("--CHECKPOINT_PATH", default=None, type=str)
parser.add_argument("--EXPER_RESULTS_PATH", default="exper_results", type=str)

parser.add_argument('--ipc', type=int, default=1, help='image(s) per class')
parser.add_argument('--label_init', type=float, default=0, help='how to init label')
parser.add_argument('--batch_syn', type=int, default=None, help='should only use this if you run out of VRAM')



args = parser.parse_args()

def safe_mean(values):
  values = np.array(values)
  return float(np.mean(values)) if values.size else float("nan")


def is_log_round(hp, c_round):
  log_frequency = int(hp["log_frequency"])
  if log_frequency < 0:
    log_frequency = int(
      np.ceil(
        hp["communication_rounds"] / (-log_frequency)
      )
    )
  return (
    c_round == 1
    or c_round % log_frequency == 0
    or c_round == hp["communication_rounds"]
  )


def get_all_hp_combinations(hp):
  combinations = it.product(*(hp[name] for name in hp))
  return [
    {
      key: values[index]
      for index, key in enumerate(hp)
    }
    for values in combinations
  ]


def resolve_assumed_malicious_count(hp, n_clients):
  configured_f = hp.get("multi_krum_f")
  if configured_f is None:
    configured_f = int(
      n_clients * float(hp.get("attack_rate", 0.0))
    )
  return int(configured_f)


def resolve_trimmed_mean_parameters(hp, n_clients):
  trim_num = hp.get("trimmed_mean_trim_num")
  trim_ratio = hp.get("trimmed_mean_trim_ratio")
  if trim_num is None and trim_ratio is None:
    trim_num = int(
      n_clients * float(hp.get("attack_rate", 0.0))
    )
  return trim_num, trim_ratio


def detection_metric_per_round(real_label, label_pred):
  real_label = np.array(real_label).astype(int).reshape(-1)
  label_pred = np.array(label_pred).astype(int).reshape(-1)
  acc, recall, fpr, fnr, counts = detection_metrics_from_labels(real_label, label_pred)
  return acc, recall, fpr, fnr, label_pred

def threshold_detection(loss, real_label, threshold=0.6):
  loss = np.array(loss).reshape(-1)
  # import pdb; pdb.set_trace()
  if np.isnan(loss).any() == True:
      label_pred =np.where(np.isnan(loss), 1, 0).squeeze()
  else:
    label_pred = loss > threshold
  # import pdb; pdb.set_trace()
  label_pred = np.array(label_pred).astype(int).reshape(-1)
  real_label = np.array(real_label).astype(int).reshape(-1)
  benign_pred_losses = loss[label_pred == 0]
  malicious_pred_losses = loss[label_pred == 1]
  if benign_pred_losses.size > 0 and malicious_pred_losses.size > 0 and np.mean(benign_pred_losses) > np.mean(malicious_pred_losses):
      #1 is the label of malicious clients
      label_pred = 1 - label_pred
      
  # import pdb; pdb.set_trace()
  acc, recall, fpr, fnr, counts = detection_metrics_from_labels(real_label, label_pred)
  return acc, recall, fpr, fnr, label_pred


def permanently_exclude_unaccepted_clients(
  clients_flags,
  participating_clients,
  filtered_clients,
):
  """Permanently prevent unaccepted clients from future participation.

  A client that is filtered out once should never be selected again in this
  experiment, even if a time-limited defense later becomes inactive.
  """
  accepted_client_ids = {
    client.id
    for client in filtered_clients
  }
  newly_excluded_client_ids = []
  for client in participating_clients:
    if client.id not in accepted_client_ids:
      if clients_flags[client.id]:
        newly_excluded_client_ids.append(client.id)
      clients_flags[client.id] = False
  return newly_excluded_client_ids


def merge_fallback_reasons(*reasons):
  merged = []
  for reason_text in reasons:
    for reason in str(reason_text or "").split(";"):
      if reason and reason not in merged:
        merged.append(reason)
  return ";".join(merged)


def evaluate_round_contributions(
  server,
  filtered_clients,
  malicious_client_ids,
  c_round,
  hp,
  validation_loo_enabled,
):
  contribution_clients = [client.id for client in filtered_clients]
  empty_reward_groups = {
    "benign_percentage": 0.0,
    "malicious_percentage": 0.0,
    "benign_reward": 0.0,
    "malicious_reward": 0.0,
  }
  gradient_cosine_similarities = []
  gradient_cosine_contribution_percentages = []
  gradient_cosine_rewards = []
  gradient_cosine_reward_groups = dict(empty_reward_groups)
  contribution_reward_fallback_reason = (
    "no_contribution_clients"
    if args.enable_gradient_cosine_contribution
    else "gradient_cosine_contribution_disabled"
  )
  cgsv_values = []
  cgsv_contribution_percentages = []
  cgsv_rewards = []
  cgsv_reward_fallback_reason = (
    "no_contribution_clients"
    if args.enable_cgsv_contribution
    else "cgsv_contribution_disabled"
  )
  cgsv_reward_groups = dict(empty_reward_groups)
  cgsv_method = (
    "unavailable_no_accepted_clients"
    if args.enable_cgsv_contribution
    else "disabled"
  )
  validation_loo_values = []
  validation_loo_contribution_percentages = []
  validation_loo_rewards = []
  validation_loo_reward_fallback_reason = (
    "no_contribution_clients"
    if args.enable_validation_loo_contribution
    else "validation_loo_contribution_disabled"
  )
  validation_loo_reward_groups = dict(empty_reward_groups)
  mc_shapley_values = []
  mc_shapley_contribution_percentages = []
  mc_shapley_rewards = []
  mc_shapley_reward_fallback_reason = (
    "no_contribution_clients"
    if args.enable_mc_shapley_contribution
    else "mc_shapley_contribution_disabled"
  )
  mc_shapley_reward_groups = dict(empty_reward_groups)
  mc_shapley_method = (
    "unavailable_no_accepted_clients"
    if args.enable_mc_shapley_contribution
    else "disabled"
  )
  mc_shapley_seed = int(hp["random_seed"]) + int(c_round)
  mc_shapley_coalitions_evaluated = 0
  mc_shapley_full_validation_accuracy = float("nan")
  mc_shapley_baseline_validation_accuracy = float("nan")
  contribution_full_validation_accuracy = float("nan")
  contribution_coalitions_evaluated = 0

  contribution_evaluation_start_time = time.time()
  if filtered_clients:
    contribution_updates_enabled = (
      args.enable_gradient_cosine_contribution
      or args.enable_cgsv_contribution
    )
    accepted_update_vectors = []
    accepted_client_updates = None
    same_update_dimension = False
    if contribution_updates_enabled:
      with torch.no_grad():
        accepted_update_vectors = [
          model_update_vector(
            server.model_dict[client.model_name],
            client.model,
          )
          for client in filtered_clients
        ]
      same_update_dimension = len({
        update.numel()
        for update in accepted_update_vectors
      }) == 1
      if same_update_dimension:
        accepted_client_updates = torch.stack(
          accepted_update_vectors
        )

    if args.enable_gradient_cosine_contribution:
      if same_update_dimension:
        raw_gradient_cosine_similarities = (
          compute_gradient_cosine_similarities(
            accepted_client_updates
          )
        )
        reward_distribution = compute_cosine_reward_distribution(
          raw_gradient_cosine_similarities.numpy(),
          args.round_reward_budget,
        )
        gradient_cosine_similarities = (
          contribution_values_to_float_list(
            raw_gradient_cosine_similarities,
            metric_name="gradient_cosine_similarities",
          )
        )
        gradient_cosine_contribution_percentages = (
          reward_distribution["percentages"]
        )
        gradient_cosine_rewards = reward_distribution["rewards"]
        contribution_reward_fallback_reason = (
          reward_distribution["fallback_reason"]
        )
        gradient_cosine_reward_groups = summarize_reward_groups(
          contribution_clients,
          malicious_client_ids,
          gradient_cosine_contribution_percentages,
          gradient_cosine_rewards,
        )
        del raw_gradient_cosine_similarities
      else:
        gradient_cosine_similarities = [
          float("nan")
          for _ in filtered_clients
        ]
        gradient_cosine_contribution_percentages = [
          0.0
          for _ in filtered_clients
        ]
        gradient_cosine_rewards = [
          0.0
          for _ in filtered_clients
        ]
        contribution_reward_fallback_reason = (
          "incompatible_update_dimensions"
        )

    if args.enable_cgsv_contribution:
      same_model_structure = len({
        client.model_name
        for client in filtered_clients
      }) == 1
      if same_update_dimension and same_model_structure:
        cgsv_metrics = compute_cgsv_values(
          accepted_client_updates
        )
        cgsv_values = contribution_values_to_float_list(
          cgsv_metrics["values"],
          metric_name="cgsv_values",
        )
        cgsv_reward_distribution = compute_reward_distribution(
          cgsv_metrics["values"],
          args.round_reward_budget,
          no_positive_reason="no_positive_cgsv_value",
        )
        cgsv_contribution_percentages = (
          cgsv_reward_distribution["percentages"]
        )
        cgsv_rewards = cgsv_reward_distribution["rewards"]
        cgsv_reward_fallback_reason = merge_fallback_reasons(
          cgsv_metrics["fallback_reason"],
          cgsv_reward_distribution["fallback_reason"],
        )
        cgsv_reward_groups = summarize_reward_groups(
          contribution_clients,
          malicious_client_ids,
          cgsv_contribution_percentages,
          cgsv_rewards,
        )
        cgsv_method = cgsv_metrics["method"]
      else:
        cgsv_values = [
          0.0
          for _ in filtered_clients
        ]
        cgsv_contribution_percentages = [
          0.0
          for _ in filtered_clients
        ]
        cgsv_rewards = [
          0.0
          for _ in filtered_clients
        ]
        cgsv_reward_fallback_reason = (
          "incompatible_model_structures"
          if not same_model_structure
          else "incompatible_update_dimensions"
        )
        cgsv_method = "unavailable_incompatible_updates"

    if accepted_client_updates is not None:
      del accepted_client_updates
    if accepted_update_vectors:
      del accepted_update_vectors

    if validation_loo_enabled:
      validation_loo_metrics = (
        compute_validation_loo_metrics(
          filtered_clients,
          utility_function=(
            server.evaluate_client_coalition_validation
          ),
        )
      )
      validation_loo_values = contribution_values_to_float_list(
        validation_loo_metrics["loo_values"],
        metric_name="validation_loo_values",
      )
      loo_reward_distribution = compute_reward_distribution(
        validation_loo_metrics["loo_values"],
        args.round_reward_budget,
        no_positive_reason="no_positive_loo_value",
      )
      validation_loo_contribution_percentages = (
        loo_reward_distribution["percentages"]
      )
      validation_loo_rewards = loo_reward_distribution["rewards"]
      validation_loo_reward_fallback_reason = (
        loo_reward_distribution["fallback_reason"]
      )
      validation_loo_reward_groups = summarize_reward_groups(
        contribution_clients,
        malicious_client_ids,
        validation_loo_contribution_percentages,
        validation_loo_rewards,
      )
      contribution_full_validation_accuracy = float(
        validation_loo_metrics[
          "full_validation_accuracy"
        ]
      )
      contribution_coalitions_evaluated = int(
        validation_loo_metrics["coalitions_evaluated"]
      )

    if args.enable_mc_shapley_contribution:
      mc_shapley_metrics = (
        compute_validation_mc_shapley_metrics(
          filtered_clients,
          utility_function=(
            server.evaluate_client_coalition_validation
          ),
          samples=args.mc_shapley_samples,
          seed=mc_shapley_seed,
        )
      )
      mc_shapley_values = contribution_values_to_float_list(
        mc_shapley_metrics["mc_shapley_values"],
        metric_name="mc_shapley_values",
      )
      mc_shapley_reward_distribution = compute_reward_distribution(
        mc_shapley_metrics["mc_shapley_values"],
        args.round_reward_budget,
        no_positive_reason="no_positive_mc_shapley_value",
      )
      mc_shapley_contribution_percentages = (
        mc_shapley_reward_distribution["percentages"]
      )
      mc_shapley_rewards = (
        mc_shapley_reward_distribution["rewards"]
      )
      mc_shapley_reward_fallback_reason = (
        mc_shapley_reward_distribution["fallback_reason"]
      )
      mc_shapley_reward_groups = summarize_reward_groups(
        contribution_clients,
        malicious_client_ids,
        mc_shapley_contribution_percentages,
        mc_shapley_rewards,
      )
      mc_shapley_method = mc_shapley_metrics["method"]
      mc_shapley_coalitions_evaluated = int(
        mc_shapley_metrics["coalitions_evaluated"]
      )
      mc_shapley_full_validation_accuracy = float(
        mc_shapley_metrics["full_validation_accuracy"]
      )
      mc_shapley_baseline_validation_accuracy = float(
        mc_shapley_metrics["baseline_validation_accuracy"]
      )

  contribution_evaluation_total_time = (
    time.time() - contribution_evaluation_start_time
  )
  print({
    "event": "contribution_evaluation_finished",
    "round": c_round,
    "defense_method": args.defense_method,
    "contribution_clients": contribution_clients,
    "gradient_cosine_contribution_enabled": (
      args.enable_gradient_cosine_contribution
    ),
    "round_reward_budget": args.round_reward_budget,
    "gradient_cosine_contribution_percentages": (
      gradient_cosine_contribution_percentages
    ),
    "gradient_cosine_rewards": gradient_cosine_rewards,
    "contribution_reward_fallback_reason": (
      contribution_reward_fallback_reason
    ),
    "gradient_cosine_reward_groups": (
      gradient_cosine_reward_groups
    ),
    "cgsv_contribution_enabled": args.enable_cgsv_contribution,
    "validation_loo_contribution_enabled": (
      args.enable_validation_loo_contribution
    ),
    "validation_utility": (
      "accuracy" if validation_loo_enabled else "disabled"
    ),
    "cgsv_method": cgsv_method,
    "cgsv_values": cgsv_values,
    "cgsv_contribution_percentages": (
      cgsv_contribution_percentages
    ),
    "cgsv_rewards": cgsv_rewards,
    "cgsv_reward_fallback_reason": (
      cgsv_reward_fallback_reason
    ),
    "cgsv_reward_groups": cgsv_reward_groups,
    "validation_loo_contribution_percentages": (
      validation_loo_contribution_percentages
    ),
    "validation_loo_rewards": validation_loo_rewards,
    "validation_loo_reward_fallback_reason": (
      validation_loo_reward_fallback_reason
    ),
    "validation_loo_reward_groups": validation_loo_reward_groups,
    "mc_shapley_contribution_enabled": (
      args.enable_mc_shapley_contribution
    ),
    "mc_shapley_method": mc_shapley_method,
    "mc_shapley_samples": args.mc_shapley_samples,
    "mc_shapley_seed": mc_shapley_seed,
    "mc_shapley_values": mc_shapley_values,
    "mc_shapley_contribution_percentages": (
      mc_shapley_contribution_percentages
    ),
    "mc_shapley_rewards": mc_shapley_rewards,
    "mc_shapley_reward_fallback_reason": (
      mc_shapley_reward_fallback_reason
    ),
    "mc_shapley_reward_groups": mc_shapley_reward_groups,
    "mc_shapley_coalitions_evaluated": (
      mc_shapley_coalitions_evaluated
    ),
    "mc_shapley_full_validation_accuracy": (
      mc_shapley_full_validation_accuracy
    ),
    "mc_shapley_baseline_validation_accuracy": (
      mc_shapley_baseline_validation_accuracy
    ),
    "coalitions_evaluated": contribution_coalitions_evaluated,
    "full_validation_accuracy": (
      contribution_full_validation_accuracy
    ),
    "contribution_evaluation_total_time_sec": round(
      contribution_evaluation_total_time,
      4,
    ),
  })
  for contribution_index, client in enumerate(filtered_clients):
    contribution_log_parts = [
      "Client contribution evaluation finished | "
      f"client_id={client.id}"
    ]
    if args.enable_gradient_cosine_contribution:
      contribution_log_parts.append(
        "gradient_cosine_similarity="
        f"{gradient_cosine_similarities[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "contribution_percentage="
        f"{gradient_cosine_contribution_percentages[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "reward="
        f"{gradient_cosine_rewards[contribution_index]:.6f}"
      )
    if args.enable_cgsv_contribution:
      contribution_log_parts.append(
        "cgsv_value="
        f"{cgsv_values[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "cgsv_percentage="
        f"{cgsv_contribution_percentages[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "cgsv_reward="
        f"{cgsv_rewards[contribution_index]:.6f}"
      )
    if args.enable_validation_loo_contribution:
      contribution_log_parts.append(
        "validation_loo_value="
        f"{validation_loo_values[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "validation_loo_percentage="
        f"{validation_loo_contribution_percentages[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "validation_loo_reward="
        f"{validation_loo_rewards[contribution_index]:.6f}"
      )
    if args.enable_mc_shapley_contribution:
      contribution_log_parts.append(
        "mc_shapley_value="
        f"{mc_shapley_values[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "mc_shapley_percentage="
        f"{mc_shapley_contribution_percentages[contribution_index]:.6f}"
      )
      contribution_log_parts.append(
        "mc_shapley_reward="
        f"{mc_shapley_rewards[contribution_index]:.6f}"
      )
    if len(contribution_log_parts) > 1:
      print(" | ".join(contribution_log_parts))

  return {
    "contribution_clients": contribution_clients,
    "gradient_cosine_similarities": gradient_cosine_similarities,
    "gradient_cosine_contribution_percentages": (
      gradient_cosine_contribution_percentages
    ),
    "round_reward_budget": args.round_reward_budget,
    "gradient_cosine_rewards": gradient_cosine_rewards,
    "contribution_reward_fallback_reason": (
      contribution_reward_fallback_reason
    ),
    "gradient_cosine_benign_reward_percentage": (
      gradient_cosine_reward_groups["benign_percentage"]
    ),
    "gradient_cosine_malicious_reward_percentage": (
      gradient_cosine_reward_groups["malicious_percentage"]
    ),
    "gradient_cosine_benign_reward": (
      gradient_cosine_reward_groups["benign_reward"]
    ),
    "gradient_cosine_malicious_reward": (
      gradient_cosine_reward_groups["malicious_reward"]
    ),
    "cgsv_values": cgsv_values,
    "cgsv_contribution_percentages": (
      cgsv_contribution_percentages
    ),
    "cgsv_rewards": cgsv_rewards,
    "cgsv_reward_fallback_reason": (
      cgsv_reward_fallback_reason
    ),
    "cgsv_benign_reward_percentage": (
      cgsv_reward_groups["benign_percentage"]
    ),
    "cgsv_malicious_reward_percentage": (
      cgsv_reward_groups["malicious_percentage"]
    ),
    "cgsv_benign_reward": (
      cgsv_reward_groups["benign_reward"]
    ),
    "cgsv_malicious_reward": (
      cgsv_reward_groups["malicious_reward"]
    ),
    "cgsv_method": cgsv_method,
    "validation_loo_values": validation_loo_values,
    "validation_loo_contribution_percentages": (
      validation_loo_contribution_percentages
    ),
    "validation_loo_rewards": validation_loo_rewards,
    "validation_loo_reward_fallback_reason": (
      validation_loo_reward_fallback_reason
    ),
    "validation_loo_benign_reward_percentage": (
      validation_loo_reward_groups["benign_percentage"]
    ),
    "validation_loo_malicious_reward_percentage": (
      validation_loo_reward_groups["malicious_percentage"]
    ),
    "validation_loo_benign_reward": (
      validation_loo_reward_groups["benign_reward"]
    ),
    "validation_loo_malicious_reward": (
      validation_loo_reward_groups["malicious_reward"]
    ),
    "mc_shapley_values": mc_shapley_values,
    "mc_shapley_contribution_percentages": (
      mc_shapley_contribution_percentages
    ),
    "mc_shapley_rewards": mc_shapley_rewards,
    "mc_shapley_reward_fallback_reason": (
      mc_shapley_reward_fallback_reason
    ),
    "mc_shapley_benign_reward_percentage": (
      mc_shapley_reward_groups["benign_percentage"]
    ),
    "mc_shapley_malicious_reward_percentage": (
      mc_shapley_reward_groups["malicious_percentage"]
    ),
    "mc_shapley_benign_reward": (
      mc_shapley_reward_groups["benign_reward"]
    ),
    "mc_shapley_malicious_reward": (
      mc_shapley_reward_groups["malicious_reward"]
    ),
    "mc_shapley_method": mc_shapley_method,
    "mc_shapley_samples": args.mc_shapley_samples,
    "mc_shapley_seed": mc_shapley_seed,
    "mc_shapley_coalitions_evaluated": (
      mc_shapley_coalitions_evaluated
    ),
    "mc_shapley_full_validation_accuracy": (
      mc_shapley_full_validation_accuracy
    ),
    "mc_shapley_baseline_validation_accuracy": (
      mc_shapley_baseline_validation_accuracy
    ),
    "contribution_full_validation_accuracy": (
      contribution_full_validation_accuracy
    ),
    "contribution_coalitions_evaluated": (
      contribution_coalitions_evaluated
    ),
    "contribution_evaluation_total_time_sec": (
      contribution_evaluation_total_time
    ),
  }


def aggregate_clients(server, clients, aggregation_mode):
  if not clients:
    return False
  normalized_mode = str(aggregation_mode).strip().lower()
  if "median" in normalized_mode:
    server.median(clients)
  elif "fedavg" in normalized_mode:
    server.fedavg(clients)
  else:
    raise ValueError(
      "aggregation_mode must contain either 'fedavg' or 'median' "
      f"for the current run_ours pipeline, got {aggregation_mode!r}"
    )
  return True


def run_experiment(hp, xp_count, n_experiments):
  legacy_shapley_keys = {
    "enable_validation_shapley_contribution",
    "validation_shapley_samples",
    "gradient_shapley_samples",
  }
  configured_legacy_keys = sorted(
    legacy_shapley_keys.intersection(hp)
  )
  if configured_legacy_keys:
    raise ValueError(
      "Validation Shapley configuration has been replaced by CGSV. "
      "Remove legacy keys: "
      + ", ".join(configured_legacy_keys)
    )

  legacy_aggregation_mode = str(
    hp.get("aggregation_mode", "fedavg")
  )
  args.defense_method = resolve_configured_defense_method(
    configured_method=hp.get("defense_method"),
    aggregation_mode=legacy_aggregation_mode,
  )
  hp["defense_method"] = args.defense_method
  signguard_config = None
  cosdefense_config = None
  foolsgold_config = None
  if args.defense_method == "SignGuard":
    signguard_config = SignGuardConfig.from_mapping(hp)
    hp.update(signguard_config.to_hyperparameters())
  elif args.defense_method == "CosDefense":
    cosdefense_config = CosDefenseConfig.from_mapping(hp)
    hp.update(cosdefense_config.to_hyperparameters())
  elif args.defense_method == "Foolsgold":
    foolsgold_config = FoolsGoldConfig.from_mapping(hp)
    hp.update(foolsgold_config.to_hyperparameters())
  hp["fedig_active_rounds"] = resolve_fedig_active_rounds(hp)
  hp["fedig_threshold_schedule"] = (
    resolve_fedig_threshold_schedule(hp)
  )
  hp["evaluate_tacc_after_each_round"] = (
    resolve_tacc_evaluation_enabled(hp)
  )
  hp["tacc_evaluation_rounds"] = (
    resolve_tacc_evaluation_rounds(hp)
  )
  hp["round_reward_budget"] = float(
    hp.get("round_reward_budget", 0.0)
  )
  hp["enable_gradient_cosine_contribution"] = bool(
    hp.get("enable_gradient_cosine_contribution", True)
  )
  hp["enable_cgsv_contribution"] = bool(
    hp.get("enable_cgsv_contribution", True)
  )
  hp["enable_validation_loo_contribution"] = bool(
    hp.get("enable_validation_loo_contribution", True)
  )
  hp["enable_mc_shapley_contribution"] = bool(
    hp.get("enable_mc_shapley_contribution", False)
  )
  hp["mc_shapley_samples"] = int(
    hp.get("mc_shapley_samples", 8)
  )
  hp["server_validation_fraction"] = float(
    hp.get("server_validation_fraction", 0.1)
  )
  if (
    not np.isfinite(hp["round_reward_budget"])
    or hp["round_reward_budget"] < 0.0
  ):
    raise ValueError(
      "round_reward_budget must be finite and non-negative"
    )
  if hp["mc_shapley_samples"] <= 0:
    raise ValueError("mc_shapley_samples must be a positive integer")
  experiment_recorder = ExperimentRecorder(
    args.EXPER_RESULTS_PATH,
    hp,
  )
  experiment_recorder.print_paths()
  args.attack_method = hp["attack_method"] 
  num_classes = {"mnist" : 10, "fmnist" : 10,"femnist" : 62, "cifar10" : 10,"cinic10" : 10, "cifar100" : 100, "nlp" : 4, 'news20': 20}[hp["dataset"]]
  if hp.get("loader_mode", "normal") != "normal":
    num_classes = 3

  args.num_classes = num_classes
  args.channel = channel_dict[hp['dataset']]
  args.imsize = imsize_dict[hp['dataset']]
  args.dataset = hp['dataset']

  args.syn_steps = hp["syn_steps"]
  args.fedig_active_rounds = hp["fedig_active_rounds"]
  args.fedig_threshold_schedule = hp["fedig_threshold_schedule"]
  args.evaluate_tacc_after_each_round = (
    hp["evaluate_tacc_after_each_round"]
  )
  args.tacc_evaluation_rounds = hp["tacc_evaluation_rounds"]
  args.default_bilevel_stop_threshold = float(
    hp.get("bilevel_stop_threshold", 0.6)
  )
  args.default_detection_threshold = float(
    hp.get("detection_threshold", 0.6)
  )
  default_thresholds = resolve_fedig_thresholds_for_round(
    [],
    1,
    args.default_bilevel_stop_threshold,
    args.default_detection_threshold,
  )
  args.bilevel_stop_threshold = default_thresholds[
    "bilevel_stop_threshold"
  ]
  args.detection_threshold = default_thresholds[
    "detection_threshold"
  ]
  args.reconstruction_loss_mode = hp.get(
    "reconstruction_loss_mode",
    "cosine_l2",
  )
  supported_reconstruction_loss_modes = {
    "original_relative_mse",
    "cosine",
    "cosine_l2",
  }
  if args.reconstruction_loss_mode not in supported_reconstruction_loss_modes:
    raise ValueError(
      "reconstruction_loss_mode must be one of: "
      + ", ".join(sorted(supported_reconstruction_loss_modes))
    )
  args.cosine_loss_weight = float(hp.get("cosine_loss_weight", 0.5))
  args.l2_loss_weight = float(hp.get("l2_loss_weight", 0.5))
  args.round_reward_budget = hp["round_reward_budget"]
  args.enable_gradient_cosine_contribution = bool(
    hp["enable_gradient_cosine_contribution"]
  )
  args.enable_cgsv_contribution = bool(
    hp["enable_cgsv_contribution"]
  )
  args.enable_validation_loo_contribution = bool(
    hp["enable_validation_loo_contribution"]
  )
  args.enable_mc_shapley_contribution = bool(
    hp["enable_mc_shapley_contribution"]
  )
  args.mc_shapley_samples = int(hp["mc_shapley_samples"])
  args.server_validation_fraction = float(
    hp["server_validation_fraction"]
  )
  if (
    (
      args.enable_validation_loo_contribution
      or args.enable_mc_shapley_contribution
    )
    and not 0.0 < args.server_validation_fraction < 1.0
  ):
    raise ValueError("server_validation_fraction must be in (0, 1)")
  if args.reconstruction_loss_mode == "cosine_l2" and (
    not np.isfinite(args.cosine_loss_weight)
    or not np.isfinite(args.l2_loss_weight)
    or args.cosine_loss_weight < 0.0
    or args.l2_loss_weight < 0.0
    or (
      args.cosine_loss_weight == 0.0
      and args.l2_loss_weight == 0.0
    )
  ):
    raise ValueError(
      "cosine_loss_weight and l2_loss_weight must be finite, "
      "non-negative, and not both zero"
    )
  print({
    "defense_parameters": {
      "defense_method": args.defense_method,
      "supported_defense_methods": SUPPORTED_DEFENSE_METHODS,
      "multi_krum_f": hp.get("multi_krum_f"),
      "multi_krum_select_count": hp.get(
        "multi_krum_select_count"
      ),
      "trimmed_mean_trim_num": hp.get(
        "trimmed_mean_trim_num"
      ),
      "trimmed_mean_trim_ratio": hp.get(
        "trimmed_mean_trim_ratio"
      ),
      "signguard_norm_lower": hp.get(
        "signguard_norm_lower"
      ),
      "signguard_norm_upper": hp.get(
        "signguard_norm_upper"
      ),
      "signguard_sign_fraction": hp.get(
        "signguard_sign_fraction"
      ),
      "signguard_bandwidth_quantile": hp.get(
        "signguard_bandwidth_quantile"
      ),
      "cosdefense_last_layer_name": hp.get(
        "cosdefense_last_layer_name"
      ),
      "cosdefense_epsilon": hp.get(
        "cosdefense_epsilon"
      ),
      "foolsgold_detection_threshold": hp.get(
        "foolsgold_detection_threshold"
      ),
      "fedig_active_rounds": args.fedig_active_rounds,
      "fedig_threshold_schedule": args.fedig_threshold_schedule,
      "evaluate_tacc_after_each_round": (
        args.evaluate_tacc_after_each_round
      ),
      "tacc_evaluation_rounds": args.tacc_evaluation_rounds,
      "syn_steps": args.syn_steps,
      "bilevel_stop_threshold": args.bilevel_stop_threshold,
      "detection_threshold": args.detection_threshold,
      "reconstruction_loss": args.reconstruction_loss_mode,
      "reconstruction_loss_mode": args.reconstruction_loss_mode,
      "cosine_loss_weight": args.cosine_loss_weight,
      "l2_loss_weight": args.l2_loss_weight,
      "round_reward_budget": args.round_reward_budget,
      "enable_gradient_cosine_contribution": (
        args.enable_gradient_cosine_contribution
      ),
      "enable_cgsv_contribution": args.enable_cgsv_contribution,
      "enable_validation_loo_contribution": (
        args.enable_validation_loo_contribution
      ),
      "enable_mc_shapley_contribution": (
        args.enable_mc_shapley_contribution
      ),
      "mc_shapley_method": (
        "monte_carlo_validation_shapley"
        if args.enable_mc_shapley_contribution
        else "disabled"
      ),
      "mc_shapley_samples": args.mc_shapley_samples,
      "cgsv_method": (
        "approximate_cosine_gradient_shapley"
        if args.enable_cgsv_contribution
        else "disabled"
      ),
      "server_validation_fraction": args.server_validation_fraction,
    }
  })
  args.lr_img = hp["lr_img"]
  args.lr_teacher= hp["lr_teacher"]
  args.lr_label=hp["lr_label"]
  args.lr_lr=hp["lr_lr"]
  args.img_optim=hp["img_optim"]
  args.lr_optim=hp["lr_optim"]
  args.Iteration= hp["Iteration"]
  args.Max_Iter = hp["Max_Iter"]
  
  # ============================================================
  # iDLG preprocessing settings
  # ------------------------------------------------------------
  # iDLG 在这里不是生成 1 张图塞进某个 slot，
  # 而是直接生成完整的 10 张虚拟图像，
  # 再把这 10 张图整体交给 FedIG / TESLA 做双层优化。
  # ============================================================
  args.use_idlg_preprocess = hp.get("use_idlg_preprocess", False)

  # iDLG 预处理的迭代次数
  args.idlg_iteration = hp.get("idlg_iteration", 20)

  # iDLG 原始代码常用 LBFGS(lr=1.0)
  args.idlg_lr = hp.get("idlg_lr", 1.0)

  # 这里明确指定：生成的 dummy 图像总数
  # 对应当前 FedIG 的 synthetic set 大小。
  args.idlg_num_dummy = hp.get(
      "idlg_num_dummy",
      args.num_classes * 1   # 默认每类 1 张，总共 10 张
  )

  # 什么时候运行 iDLG：
  # "cold" 只在没有历史 synthetic data 时运行
  # "always" 每轮都运行（不推荐）
  args.idlg_when = hp.get("idlg_when", "cold")

  # 用于将客户端模型更新近似成梯度
  args.local_lr = hp.get("local_lr", hp["local_optimizer"][1].get("lr", 1.0))


  if args.batch_syn is None:
    args.batch_syn = num_classes * args.ipc
  print(f"num classes {num_classes}, dsa mode {hp.get('dsa', True)}")
  model_names = [model_name for model_name, k in hp["models"].items() for _ in range(k)]
  optimizer, optimizer_hp = getattr(torch.optim, hp["local_optimizer"][0]), hp["local_optimizer"][1]
  optimizer_fn = lambda x : optimizer(x, **{k : hp[k] if k in hp else v for k, v in optimizer_hp.items()})
  print(f"dataset : {hp['dataset']}")
  train_data_all, test_data = data.get_data(hp["dataset"], args.DATA_PATH)
  
  # Creating data indices for training and validation splits:
  np.random.seed(hp["random_seed"])
  torch.manual_seed(hp["random_seed"])
  validation_loo_enabled = args.enable_validation_loo_contribution
  validation_contribution_enabled = (
    args.enable_validation_loo_contribution
    or args.enable_mc_shapley_contribution
  )
  if validation_contribution_enabled:
    train_data, server_validation_data = data.split_train_validation(
      train_data_all,
      validation_fraction=args.server_validation_fraction,
      seed=hp["random_seed"],
    )
  else:
    train_data = train_data_all
    server_validation_data = None
  requested_training_data = hp.get("total_data", None)
  effective_training_data = requested_training_data
  available_training_labels = data.dataset_targets(train_data)
  _, available_class_counts = np.unique(
    available_training_labels,
    return_counts=True,
  )
  maximum_balanced_training_data = int(
    np.min(available_class_counts) * len(available_class_counts)
  )
  if requested_training_data is not None:
    effective_training_data = min(
      int(requested_training_data),
      maximum_balanced_training_data,
    )
  print({
    "event": "server_validation_split_configured",
    "validation_loo_enabled": validation_loo_enabled,
    "mc_shapley_enabled": args.enable_mc_shapley_contribution,
    "server_validation_fraction": args.server_validation_fraction,
    "server_validation_samples": (
      len(server_validation_data)
      if server_validation_data is not None
      else 0
    ),
    "requested_training_data": requested_training_data,
    "effective_training_data": effective_training_data,
  })
  del available_training_labels
  client_gaussian_noise_levels = data.resolve_client_gaussian_noise_levels(
        hp.get("client_gaussian_noise_levels", None),
        len(model_names),
  )
  client_loaders, test_loader = data.get_loaders(train_data, test_data, n_clients=len(model_names),
        alpha=hp["alpha"], batch_size=hp["batch_size"], n_data=effective_training_data, num_workers=4, seed=hp["random_seed"],
        client_gaussian_noise_levels=client_gaussian_noise_levels)
  server_validation_loader = None
  if server_validation_data is not None:
    server_validation_loader = torch.utils.data.DataLoader(
      server_validation_data,
      batch_size=256,
      shuffle=False,
      num_workers=4,
    )
  print({
    "event": "client_gaussian_noise_configured",
    "client_gaussian_noise_levels": client_gaussian_noise_levels,
  })
  

  # initialize server and clients
  server = Server(
    np.unique(model_names),
    test_loader,
    num_classes=num_classes,
    dataset=hp['dataset'],
    val_loader=server_validation_loader,
  )
  initial_model_state = server.models[0].state_dict().copy()
  if hp["attack_rate"] == 0:
        clients = [Client(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) for i, (loader, model_name) in enumerate(zip(client_loaders, model_names))]
  else:
    clients = []
    for i, (loader, model_name) in enumerate(zip(client_loaders, model_names)):
        if i < (1 - hp["attack_rate"])* len(client_loaders):
          clients.append(Client(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
        else:
          print(i)
          if hp["attack_method"] == "label_flip":
            clients.append(Client_flip(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']))
          elif hp["attack_method"] == "Fang":
            clients.append(Client_Fang(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
          elif hp["attack_method"] == "MPAF":
            clients.append(Client_MPAF(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
            clients[-1].init_model = initial_model_state
          elif hp["attack_method"] == "Min-Max":
            clients.append(Client_MinMax(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
          elif hp["attack_method"] == "Min-Sum":
            clients.append(Client_MinSum(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
          elif hp["attack_method"] == "Scaling":
            clients.append(Client_Scaling(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
          elif hp["attack_method"] == "DBA":
            clients.append(Client_DBA(model_name, optimizer_fn, loader, idnum=i, num_classes=num_classes, dataset = hp['dataset']) )
          elif hp["attack_method"] == "ACE":
            clients.append(Client_ACE(
              model_name,
              optimizer_fn,
              loader,
              idnum=i,
              num_classes=num_classes,
              dataset=hp['dataset'],
              buffer_size=hp.get("ace_buffer_size", 3),
              ace_scale=hp.get("ace_scale", 2.0),
              ace_filter_l=hp.get("ace_filter_l", 1.0),
              ace_fallback=hp.get("ace_fallback", "benign"),
              ace_start_round=hp.get("ace_start_round", None),
              ace_min_history=hp.get("ace_min_history", 3),
              ace_skip_nan=hp.get("ace_skip_nan", True),
              ace_clip_norm=hp.get("ace_clip_norm", None)
            ))
          else:
            import pdb; pdb.set_trace()  

  print(clients[0].model)
  # FedIG alone needs the gradient-reconstruction synthesizer.
  synthesizer = None
  if (
    args.defense_method == "FedIG"
    and has_any_fedig_active_round(args.fedig_active_rounds)
  ):
    synthesizer = Synthesizer(deepcopy(clients[0].model), args)
  server.number_client_all = len(client_loaders)
  
  models.print_model(clients[0].model)
  
  clients_flags = [True] * len(clients)
  overall_label = [True] * int((1-hp["attack_rate"])* len(client_loaders)) + [False] * int(hp["attack_rate"]* len(client_loaders))
  malicious_client_ids = {
    client.id
    for client in clients
    if client.id >= (1 - hp["attack_rate"]) * len(client_loaders)
  }
  malicious_client_aggregation_rounds = {
    client_id: 0
    for client_id in malicious_client_ids
  }
  # Start Distributed Training Process
  print("Start Distributed Training..\n")
  start_trajectories = []
  end_trajectories = []
  syn_data = []
  syn_label = []
  syn_lr = []
  missed_malicious_counts = []
  for i in range(len(clients)):
      start_trajectories.append([])
      end_trajectories.append([])
      syn_data.append([])
      syn_label.append([])
      syn_lr.append([])
  
  print(f"model key {list(server.model_dict.keys())[0]}")
  overall_iter = 0
  max_iter = 0
  max_first_iter = 0
  for c_round in range(1, hp["communication_rounds"]+1):

    effective_thresholds = resolve_fedig_thresholds_for_round(
      args.fedig_threshold_schedule,
      c_round,
      args.default_bilevel_stop_threshold,
      args.default_detection_threshold,
    )
    args.bilevel_stop_threshold = effective_thresholds[
      "bilevel_stop_threshold"
    ]
    args.detection_threshold = effective_thresholds[
      "detection_threshold"
    ]
    if synthesizer is not None:
      synthesizer.bilevel_stop_threshold = (
        args.bilevel_stop_threshold
      )

    fedig_active_this_round = (
      args.defense_method == "FedIG"
      and is_fedig_active_round(
        args.fedig_active_rounds,
        c_round,
      )
    )
    fedig_skip_reason = ""
    if (
      args.defense_method == "FedIG"
      and not fedig_active_this_round
    ):
      fedig_skip_reason = (
        "round_outside_fedig_active_rounds"
      )

    selection_mask = clients_flags

    participating_clients = server.select_clients_masked(
      clients,
      hp["participation_rate"],
      selection_mask,
    )
    print({"Remaining Client Count": sum(selection_mask)})
    print({"participating_clients": [c.id for c in participating_clients]})
    if args.defense_method == "FedIG":
      print({
        "event": "fedig_round_mode",
        "round": c_round,
        "fedig_active_rounds": args.fedig_active_rounds,
        "fedig_active_this_round": fedig_active_this_round,
        "fedig_skip_reason": fedig_skip_reason,
        "fedig_threshold_matched_range": (
          effective_thresholds["matched_range"]
        ),
        "bilevel_stop_threshold": (
          args.bilevel_stop_threshold
        ),
        "detection_threshold": args.detection_threshold,
      })
    if not participating_clients:
      print({
        "event": "round_skipped_no_eligible_clients",
        "round": c_round,
        "remaining_client_count": sum(clients_flags),
      })
      global_test_metrics_after_aggregation = evaluate_tacc_after_round(
        server,
        args.evaluate_tacc_after_each_round,
        args.tacc_evaluation_rounds,
        c_round,
      )
      if global_test_metrics_after_aggregation is None:
        print({
          "event": "tacc_evaluation_skipped",
          "round": c_round,
          "reason": tacc_evaluation_skip_reason(
            args.evaluate_tacc_after_each_round,
            args.tacc_evaluation_rounds,
            c_round,
          ),
        })
      elif is_log_round(hp, c_round):
        print({
          "server_{}_a_{}".format(key, hp["alpha"]): value
          for key, value in global_test_metrics_after_aggregation.items()
        })
      continue
    if hp["attack_method"] in ["Fang", "Min-Max", "Min-Sum"]:
      mali_clients = []
      flag = False
      for client in participating_clients:
        if client.id >= (1 - hp["attack_rate"])* len(client_loaders):
          client.synchronize_with_server(server)
          benign_stats = client.compute_weight_benign_update(hp["local_epochs"])
          mali_clients.append(client)
          flag = True
      if flag == True:
        mal_user_grad_mean2, mal_user_grad_std2, all_updates = get_benign_updates(mali_clients, server)
      for client in participating_clients:
        if client.id >= (1 - hp["attack_rate"])* len(client_loaders):
          client.mal_user_grad_mean2 = mal_user_grad_mean2
          client.mal_user_grad_std2 = mal_user_grad_std2
          client.all_updates = all_updates
    
    for client in participating_clients:
      is_malicious = client.id >= (1 - hp["attack_rate"])* len(client_loaders)
      train_start_time = time.time()
      client.synchronize_with_server(server)
      train_stats = client.compute_weight_update(hp["local_epochs"])
      train_elapsed_time = time.time() - train_start_time
      print({
        "event": "client_training_finished",
        "client_id": client.id,
        "is_malicious": is_malicious,
        "gaussian_noise_level": client_gaussian_noise_levels[client.id],
        "train_time_sec": round(train_elapsed_time, 4)
      })

    if args.defense_method == "FedIG" and fedig_active_this_round:
      defense_detection_start_time = time.time()
      loss = []
      labels = [
        int(
          client.id
          >= (1 - hp["attack_rate"]) * len(client_loaders)
        )
        for client in participating_clients
      ]
      client_defense_times = []
      client_bilevel_iters = []
      round_iter = 0
      active_attack_labels = (
        resolve_active_attack_labels(
          participating_clients,
          labels,
          hp["attack_method"],
        )
      )

      for client_index, client in enumerate(participating_clients):
        current_label = labels[client_index]
        if len(syn_data[client.id]) == 0:
          first = True
        else:
          first = False
        start_trajectories[client.id].append([server.models[0].state_dict().copy()[name].cpu().clone() for name in server.models[0].state_dict()])
        end_trajectories[client.id].append([client.model.state_dict().copy()[name].cpu().clone() for name in client.model.state_dict()])

        reconstruction_start_time = time.time()
        client_loss, syn_data_client, syn_label_client, syn_lr_client, cur_iter = synthesizer.synthesize_single(start_trajectories, end_trajectories, syn_data, syn_label, syn_lr,  client.id, args, c_round)
        reconstruction_elapsed_time = time.time() - reconstruction_start_time
        client_defense_times.append(reconstruction_elapsed_time)
        client_bilevel_iters.append(cur_iter)
        diagnostic_status_text = ""
        if args.reconstruction_loss_mode == "original_relative_mse":
          diagnostics = synthesizer.last_reconstruction_diagnostics
          if diagnostics is not None:
            diagnostic_status_text = (
              f" | update_l2_distance={diagnostics['l2_distance']:.6f}"
              f" | update_cosine_similarity={diagnostics['cosine_similarity']:.6f}"
            )
        ace_status_text = ""
        if hp["attack_method"] == "ACE" and current_label == 1:
          ace_attack_started = bool(getattr(client, "used_ace", False))
          ace_fallback_used = bool(getattr(client, "used_fallback", False))
          ace_fallback_reason = getattr(client, "fallback_reason", None)
          ace_status_text = (
            f" | ace_attack_started={ace_attack_started}"
            f" | ace_fallback_used={ace_fallback_used}"
          )
          if ace_fallback_reason is not None:
            ace_status_text += f" | ace_fallback_reason={ace_fallback_reason}"
        print(
          "Gradient reconstruction defense finished | "
          f"client_id={client.id} | "
          f"is_malicious={current_label == 1} | "
          f"attack_active={active_attack_labels[client_index] == 1} | "
          f"loss={client_loss:.6f} | "
          f"bilevel_iters={cur_iter} | "
          f"time_sec={reconstruction_elapsed_time:.4f}"
          f"{diagnostic_status_text}"
          f"{ace_status_text}"
        )
        round_iter += cur_iter
        if first == False and cur_iter > max_iter and current_label == 0:
          max_iter = cur_iter
        if first == True and cur_iter > max_first_iter and current_label == 0:
          max_first_iter = cur_iter
        loss.append(client_loss)
        syn_data[client.id] = syn_data_client
        syn_label[client.id] = syn_label_client
        syn_lr[client.id] = syn_lr_client

      avg_round_iter = round_iter/len(participating_clients)
      overall_iter += avg_round_iter
      avg_client_defense_time = safe_mean(client_defense_times)
      avg_client_bilevel_iters = safe_mean(client_bilevel_iters)
      print({
        "event": "client_defense_time_summary",
        "round": c_round,
        "participating_clients_count": len(participating_clients),
        "avg_client_defense_time_sec": round(avg_client_defense_time, 4),
        "client_defense_time_sec_list": [round(t, 4) for t in client_defense_times],
        "avg_client_bilevel_iters": round(avg_client_bilevel_iters, 4),
        "client_bilevel_iter_list": client_bilevel_iters,
      })
      acc, recall, fpr, fnr, pred_label = threshold_detection(loss, labels, threshold=args.detection_threshold)
      defense_detection_total_time = time.time() - defense_detection_start_time
      print({
        "event": "defense_detection_finished",
        "round": c_round,
        "participating_clients_count": len(participating_clients),
        "defense_detection_total_time_sec": round(defense_detection_total_time, 4)
      })
      
      real_label = np.array(labels)
      loss = np.array(loss).reshape(-1, 1)
      benign_avg_loss = safe_mean(loss[real_label == 0])
      mali_avg_loss = safe_mean(loss[real_label == 1])
      print({
        "dacc_all": acc,
        "dacc_mali": recall,
        "dfpr": fpr,
        "dfnr": fnr,
        "benign_avg_loss": benign_avg_loss,
        "mali_avg_loss": mali_avg_loss,
      })

      filtered_clients = [item for item, label in zip(participating_clients, pred_label) if label==0]
      newly_excluded_client_ids = (
        permanently_exclude_unaccepted_clients(
          clients_flags,
          participating_clients,
          filtered_clients,
        )
      )
      if newly_excluded_client_ids:
        print({
          "event": "clients_permanently_excluded",
          "round": c_round,
          "client_ids": newly_excluded_client_ids,
        })
      average_attack_rounds = update_average_attack_rounds(
        malicious_client_aggregation_rounds,
        participating_clients,
        pred_label,
        filtered_clients,
      )
      round_counts = detection_counts(labels, pred_label)
      missed_malicious_counts.append(round_counts["fn"])
      avg_missed_malicious_users = float(np.mean(missed_malicious_counts))
      round_detection_metrics = {
        "round": c_round,
        DACC_ALL_CSV_FIELD: float(acc),
        DACC_MALI_CSV_FIELD: float(recall),
        FPR_CSV_FIELD: float(fpr),
        FNR_CSV_FIELD: float(fnr),
        AAR_CSV_FIELD: average_attack_rounds,
        "missed_malicious_users": round_counts["fn"],
        "avg_missed_malicious_users_so_far": avg_missed_malicious_users,
        "detected_malicious_users": round_counts["tp"],
        "benign_users_wrongly_filtered": round_counts["fp"],
        "defense_detection_total_time_sec": round(defense_detection_total_time, 4),
        "avg_client_defense_time_sec": round(avg_client_defense_time, 4),
        "avg_client_bilevel_iters": round(avg_client_bilevel_iters, 4),
      }
      print({"round_detection_metrics": round_detection_metrics})

      contribution_metrics = evaluate_round_contributions(
        server,
        filtered_clients,
        malicious_client_ids,
        c_round,
        hp,
        validation_loo_enabled,
      )
      contribution_clients = contribution_metrics[
        "contribution_clients"
      ]
      gradient_cosine_similarities = contribution_metrics[
        "gradient_cosine_similarities"
      ]
      gradient_cosine_contribution_percentages = (
        contribution_metrics[
          "gradient_cosine_contribution_percentages"
        ]
      )
      gradient_cosine_rewards = contribution_metrics[
        "gradient_cosine_rewards"
      ]
      contribution_reward_fallback_reason = contribution_metrics[
        "contribution_reward_fallback_reason"
      ]
      cgsv_values = contribution_metrics["cgsv_values"]
      validation_loo_values = contribution_metrics[
        "validation_loo_values"
      ]
      cgsv_method = contribution_metrics["cgsv_method"]
      contribution_full_validation_accuracy = contribution_metrics[
        "contribution_full_validation_accuracy"
      ]
      contribution_coalitions_evaluated = contribution_metrics[
        "contribution_coalitions_evaluated"
      ]
      contribution_evaluation_total_time = contribution_metrics[
        "contribution_evaluation_total_time_sec"
      ]

      round_record = {
        "log_id": hp["log_id"],
        "round": c_round,
        "participating_clients": [c.id for c in participating_clients],
        "participating_clients_count": len(participating_clients),
        "malicious_clients_in_round": round_counts["malicious_count"],
        "benign_clients_in_round": round_counts["benign_count"],
        "active_attack_labels": active_attack_labels,
        "defense_method": args.defense_method,
        "effective_defense_method": "FedIG",
        "fedig_active_rounds": args.fedig_active_rounds,
        "fedig_active_this_round": fedig_active_this_round,
        "fedig_skip_reason": fedig_skip_reason,
        "defense_scores": loss.squeeze().tolist(),
        "defense_selected_client_ids": [
          client.id for client in filtered_clients
        ],
        "permanently_excluded_client_ids_this_round": (
          newly_excluded_client_ids
        ),
        "permanently_excluded_client_ids_total": [
          client_id
          for client_id, client_is_allowed in enumerate(clients_flags)
          if not client_is_allowed
        ],
        "contribution_clients": contribution_clients,
        "gradient_cosine_contribution_enabled": (
          args.enable_gradient_cosine_contribution
        ),
        "cgsv_contribution_enabled": args.enable_cgsv_contribution,
        "validation_loo_contribution_enabled": (
          args.enable_validation_loo_contribution
        ),
        "mc_shapley_contribution_enabled": (
          args.enable_mc_shapley_contribution
        ),
        DACC_ALL_CSV_FIELD: float(acc),
        DACC_MALI_CSV_FIELD: float(recall),
        FPR_CSV_FIELD: float(fpr),
        FNR_CSV_FIELD: float(fnr),
        AAR_CSV_FIELD: average_attack_rounds,
        "bilevel_stop_threshold": float(args.bilevel_stop_threshold),
        "detection_threshold": float(args.detection_threshold),
        "reconstruction_loss": args.reconstruction_loss_mode,
        "reconstruction_loss_mode": args.reconstruction_loss_mode,
        "cosine_loss_weight": float(args.cosine_loss_weight),
        "l2_loss_weight": float(args.l2_loss_weight),
        "client_gaussian_noise_levels": client_gaussian_noise_levels,
        "gradient_cosine_similarities": gradient_cosine_similarities,
        "gradient_cosine_contribution_percentages": (
          gradient_cosine_contribution_percentages
        ),
        "round_reward_budget": args.round_reward_budget,
        "gradient_cosine_rewards": gradient_cosine_rewards,
        "contribution_reward_fallback_reason": (
          contribution_reward_fallback_reason
        ),
        "gradient_cosine_benign_reward_percentage": (
          contribution_metrics[
            "gradient_cosine_benign_reward_percentage"
          ]
        ),
        "gradient_cosine_malicious_reward_percentage": (
          contribution_metrics[
            "gradient_cosine_malicious_reward_percentage"
          ]
        ),
        "gradient_cosine_benign_reward": contribution_metrics[
          "gradient_cosine_benign_reward"
        ],
        "gradient_cosine_malicious_reward": (
          contribution_metrics[
            "gradient_cosine_malicious_reward"
          ]
        ),
        "cgsv_values": cgsv_values,
        "cgsv_contribution_percentages": (
          contribution_metrics[
            "cgsv_contribution_percentages"
          ]
        ),
        "cgsv_rewards": contribution_metrics[
          "cgsv_rewards"
        ],
        "cgsv_reward_fallback_reason": (
          contribution_metrics[
            "cgsv_reward_fallback_reason"
          ]
        ),
        "cgsv_benign_reward_percentage": (
          contribution_metrics[
            "cgsv_benign_reward_percentage"
          ]
        ),
        "cgsv_malicious_reward_percentage": (
          contribution_metrics[
            "cgsv_malicious_reward_percentage"
          ]
        ),
        "cgsv_benign_reward": contribution_metrics[
          "cgsv_benign_reward"
        ],
        "cgsv_malicious_reward": (
          contribution_metrics[
            "cgsv_malicious_reward"
          ]
        ),
        "validation_loo_values": validation_loo_values,
        "validation_loo_contribution_percentages": (
          contribution_metrics[
            "validation_loo_contribution_percentages"
          ]
        ),
        "validation_loo_rewards": contribution_metrics[
          "validation_loo_rewards"
        ],
        "validation_loo_reward_fallback_reason": (
          contribution_metrics[
            "validation_loo_reward_fallback_reason"
          ]
        ),
        "validation_loo_benign_reward_percentage": (
          contribution_metrics[
            "validation_loo_benign_reward_percentage"
          ]
        ),
        "validation_loo_malicious_reward_percentage": (
          contribution_metrics[
            "validation_loo_malicious_reward_percentage"
          ]
        ),
        "validation_loo_benign_reward": contribution_metrics[
          "validation_loo_benign_reward"
        ],
        "validation_loo_malicious_reward": contribution_metrics[
          "validation_loo_malicious_reward"
        ],
        "mc_shapley_values": contribution_metrics[
          "mc_shapley_values"
        ],
        "mc_shapley_contribution_percentages": (
          contribution_metrics[
            "mc_shapley_contribution_percentages"
          ]
        ),
        "mc_shapley_rewards": contribution_metrics[
          "mc_shapley_rewards"
        ],
        "mc_shapley_reward_fallback_reason": (
          contribution_metrics[
            "mc_shapley_reward_fallback_reason"
          ]
        ),
        "mc_shapley_benign_reward_percentage": (
          contribution_metrics[
            "mc_shapley_benign_reward_percentage"
          ]
        ),
        "mc_shapley_malicious_reward_percentage": (
          contribution_metrics[
            "mc_shapley_malicious_reward_percentage"
          ]
        ),
        "mc_shapley_benign_reward": contribution_metrics[
          "mc_shapley_benign_reward"
        ],
        "mc_shapley_malicious_reward": contribution_metrics[
          "mc_shapley_malicious_reward"
        ],
        "cgsv_method": cgsv_method,
        "mc_shapley_method": contribution_metrics[
          "mc_shapley_method"
        ],
        "mc_shapley_samples": contribution_metrics[
          "mc_shapley_samples"
        ],
        "mc_shapley_seed": contribution_metrics[
          "mc_shapley_seed"
        ],
        "mc_shapley_coalitions_evaluated": (
          contribution_metrics[
            "mc_shapley_coalitions_evaluated"
          ]
        ),
        "mc_shapley_full_validation_accuracy": (
          contribution_metrics[
            "mc_shapley_full_validation_accuracy"
          ]
        ),
        "mc_shapley_baseline_validation_accuracy": (
          contribution_metrics[
            "mc_shapley_baseline_validation_accuracy"
          ]
        ),
        "contribution_full_validation_accuracy": (
          contribution_full_validation_accuracy
        ),
        "contribution_coalitions_evaluated": (
          contribution_coalitions_evaluated
        ),
        "contribution_evaluation_total_time_sec": (
          contribution_evaluation_total_time
        ),
        "true_positive": round_counts["tp"],
        "true_negative": round_counts["tn"],
        "false_positive": round_counts["fp"],
        "false_negative": round_counts["fn"],
        "missed_malicious_users": round_counts["fn"],
        "avg_missed_malicious_users_so_far": avg_missed_malicious_users,
        "detected_malicious_users": round_counts["tp"],
        "benign_users_wrongly_filtered": round_counts["fp"],
        "filtered_clients_count": len(filtered_clients),
        "remaining_client_count_after_detection": sum(clients_flags),
        "benign_avg_reconstruction_loss": float(benign_avg_loss),
        "malicious_avg_reconstruction_loss": float(mali_avg_loss),
        "reconstruction_losses": loss.squeeze().tolist(),
        "real_labels": real_label.astype(int).tolist(),
        "predicted_labels": np.array(pred_label).astype(int).tolist(),
        "defense_detection_total_time_sec": float(defense_detection_total_time),
        "avg_client_defense_time_sec": float(avg_client_defense_time),
        "client_defense_time_sec_list": client_defense_times,
        "avg_client_bilevel_iters": float(avg_client_bilevel_iters),
        "client_bilevel_iter_list": client_bilevel_iters,
        "hyperparameters_json": hp,
      }
      if not aggregate_clients(
        server,
        filtered_clients,
        hp["aggregation_mode"],
      ):
        print({
          "event": "server_aggregation_skipped",
          "round": c_round,
          "reason": "no_clients_passed_defense",
        })
      global_test_metrics_after_aggregation = evaluate_tacc_after_round(
        server,
        args.evaluate_tacc_after_each_round,
        args.tacc_evaluation_rounds,
        c_round,
      )
      round_record["tacc_tested_this_round"] = (
        global_test_metrics_after_aggregation is not None
      )
      if global_test_metrics_after_aggregation is not None:
        round_record["global_test_accuracy_after_aggregation"] = float(
          global_test_metrics_after_aggregation["test_accuracy"]
        )
      else:
        print({
          "event": "tacc_evaluation_skipped",
          "round": c_round,
          "reason": tacc_evaluation_skip_reason(
            args.evaluate_tacc_after_each_round,
            args.tacc_evaluation_rounds,
            c_round,
          ),
        })
      experiment_recorder.append_round(round_record)
      acc, recall, fpr, fnr, pred_label = detection_metric_per_round([1 - x for x in overall_label], [1 - x for x in clients_flags])
      
      print({
        "overall_dacc_all": acc,
        "overall_dacc_mali": recall,
        "overall_dfpr": fpr,
        "overall_dfnr": fnr,
      })
    elif args.defense_method in {
      "none",
      "Multi-Krum",
      "Trimmed-Mean",
      "Foolsgold",
      "SignGuard",
      "CosDefense",
    } or (
      args.defense_method == "FedIG"
      and not fedig_active_this_round
    ):
      effective_defense_method = (
        "none"
        if (
          args.defense_method == "FedIG"
          and not fedig_active_this_round
        )
        else args.defense_method
      )
      defense_detection_start_time = time.time()
      labels = [
        int(
          client.id
          >= (1 - hp["attack_rate"]) * len(client_loaders)
        )
        for client in participating_clients
      ]
      active_attack_labels = resolve_active_attack_labels(
        participating_clients,
        labels,
        hp["attack_method"],
      )
      prepared_aggregation = None
      defense_scores = []
      multi_krum_f = ""
      multi_krum_neighbor_count = ""
      trimmed_mean_trim_num = ""
      trimmed_mean_trim_ratio = ""
      signguard_csv_record = {}
      cosdefense_csv_record = {}
      foolsgold_csv_record = {}

      if effective_defense_method == "none":
        defense_result = apply_passthrough_defense(
          participating_clients
        )
        filtered_clients = defense_result.accepted_clients
        pred_label = defense_result.predicted_labels
      elif effective_defense_method == "Multi-Krum":
        multi_krum_f = resolve_assumed_malicious_count(
          hp,
          len(participating_clients),
        )
        prepared_aggregation = server.prepare_multi_krum(
          participating_clients,
          f=multi_krum_f,
          select_count=hp.get("multi_krum_select_count"),
        )
        filtered_clients = prepared_aggregation[
          "selected_clients"
        ]
        selected_index_set = set(
          prepared_aggregation["selected_indices"]
        )
        pred_label = np.array([
          0 if index in selected_index_set else 1
          for index in range(len(participating_clients))
        ], dtype=int)
        defense_scores = (
          prepared_aggregation["scores"].reshape(-1).tolist()
        )
        multi_krum_neighbor_count = prepared_aggregation[
          "neighbor_count"
        ]
      elif effective_defense_method == "Trimmed-Mean":
        (
          configured_trim_num,
          trimmed_mean_trim_ratio,
        ) = resolve_trimmed_mean_parameters(
          hp,
          len(participating_clients),
        )
        prepared_aggregation = server.prepare_trimmed_mean(
          participating_clients,
          trim_num=configured_trim_num,
          trim_ratio=trimmed_mean_trim_ratio,
        )
        trimmed_mean_trim_num = prepared_aggregation["trim_num"]
        filtered_clients = list(participating_clients)
        pred_label = np.zeros(
          len(participating_clients),
          dtype=int,
        )
      elif effective_defense_method == "Foolsgold":
        prepared_aggregation = server.prepare_foolsgold(
          participating_clients,
          config=foolsgold_config,
        )
        filtered_clients = list(participating_clients)
        predicted_malicious_index_set = set(
          prepared_aggregation[
            "diagnostics"
          ].predicted_malicious_indices
        )
        pred_label = np.array([
          1 if index in predicted_malicious_index_set else 0
          for index in range(len(participating_clients))
        ], dtype=int)
        defense_scores = [
          1.0 - weight
          for weight in prepared_aggregation[
            "diagnostics"
          ].client_weights
        ]
        foolsgold_csv_record = prepared_aggregation[
          "csv_record"
        ]
      elif effective_defense_method == "SignGuard":
        prepared_aggregation = server.prepare_signguard(
          participating_clients,
          config=signguard_config,
          seed=int(hp["random_seed"]) + int(c_round),
        )
        filtered_clients = prepared_aggregation[
          "selected_clients"
        ]
        selected_index_set = set(
          prepared_aggregation["selected_indices"]
        )
        pred_label = np.array([
          0 if index in selected_index_set else 1
          for index in range(len(participating_clients))
        ], dtype=int)
        defense_scores = prepared_aggregation[
          "diagnostics"
        ].update_norms
        signguard_csv_record = prepared_aggregation[
          "csv_record"
        ]
      else:
        prepared_aggregation = server.prepare_cosdefense(
          participating_clients,
          config=cosdefense_config,
        )
        filtered_clients = prepared_aggregation[
          "selected_clients"
        ]
        selected_index_set = set(
          prepared_aggregation["selected_indices"]
        )
        pred_label = np.array([
          0 if index in selected_index_set else 1
          for index in range(len(participating_clients))
        ], dtype=int)
        defense_scores = prepared_aggregation[
          "diagnostics"
        ].normalized_scores
        cosdefense_csv_record = prepared_aggregation[
          "csv_record"
        ]

      defense_detection_total_time = (
        time.time() - defense_detection_start_time
      )
      newly_excluded_client_ids = (
        permanently_exclude_unaccepted_clients(
          clients_flags,
          participating_clients,
          filtered_clients,
        )
      )
      if newly_excluded_client_ids:
        print({
          "event": "clients_permanently_excluded",
          "round": c_round,
          "client_ids": newly_excluded_client_ids,
        })
      acc, recall, fpr, fnr, _ = detection_metrics_from_labels(
        labels,
        pred_label,
      )
      average_attack_rounds = update_average_attack_rounds(
        malicious_client_aggregation_rounds,
        participating_clients,
        pred_label,
        filtered_clients,
      )
      round_counts = detection_counts(labels, pred_label)
      missed_malicious_counts.append(round_counts["fn"])
      avg_missed_malicious_users = float(
        np.mean(missed_malicious_counts)
      )
      print({
        "event": "server_defense_finished",
        "round": c_round,
        "defense_method": args.defense_method,
        "effective_defense_method": effective_defense_method,
        "fedig_active_rounds": args.fedig_active_rounds,
        "fedig_active_this_round": fedig_active_this_round,
        "fedig_skip_reason": fedig_skip_reason,
        "defense_detection_total_time_sec": round(
          defense_detection_total_time,
          4,
        ),
        "accepted_clients": [client.id for client in filtered_clients],
        "multi_krum_f": multi_krum_f,
        "multi_krum_neighbor_count": multi_krum_neighbor_count,
        "trimmed_mean_trim_num": trimmed_mean_trim_num,
        "trimmed_mean_trim_ratio": trimmed_mean_trim_ratio,
        "signguard_fallback_reason": signguard_csv_record.get(
          "signguard_fallback_reason",
          "",
        ),
        "cosdefense_last_layer_name": cosdefense_csv_record.get(
          "cosdefense_last_layer_name",
          "",
        ),
        "cosdefense_threshold": cosdefense_csv_record.get(
          "cosdefense_threshold",
          "",
        ),
        "cosdefense_fallback_reason": cosdefense_csv_record.get(
          "cosdefense_fallback_reason",
          "",
        ),
        "foolsgold_detection_threshold": (
          foolsgold_csv_record.get(
            "foolsgold_detection_threshold",
            "",
          )
        ),
        "foolsgold_fallback_reason": foolsgold_csv_record.get(
          "foolsgold_fallback_reason",
          "",
        ),
      })

      contribution_metrics = evaluate_round_contributions(
        server,
        filtered_clients,
        malicious_client_ids,
        c_round,
        hp,
        validation_loo_enabled,
      )
      round_record = {
        "log_id": hp["log_id"],
        "round": c_round,
        "participating_clients": [
          client.id for client in participating_clients
        ],
        "participating_clients_count": len(participating_clients),
        "malicious_clients_in_round": round_counts["malicious_count"],
        "benign_clients_in_round": round_counts["benign_count"],
        "active_attack_labels": active_attack_labels,
        "defense_method": args.defense_method,
        "effective_defense_method": effective_defense_method,
        "fedig_active_rounds": args.fedig_active_rounds,
        "fedig_active_this_round": fedig_active_this_round,
        "fedig_skip_reason": fedig_skip_reason,
        "defense_scores": defense_scores,
        "defense_selected_client_ids": [
          client.id for client in filtered_clients
        ],
        "permanently_excluded_client_ids_this_round": (
          newly_excluded_client_ids
        ),
        "permanently_excluded_client_ids_total": [
          client_id
          for client_id, client_is_allowed in enumerate(clients_flags)
          if not client_is_allowed
        ],
        "multi_krum_f": multi_krum_f,
        "multi_krum_neighbor_count": multi_krum_neighbor_count,
        "trimmed_mean_trim_num": trimmed_mean_trim_num,
        "trimmed_mean_trim_ratio": trimmed_mean_trim_ratio,
        "contribution_clients": contribution_metrics[
          "contribution_clients"
        ],
        "gradient_cosine_contribution_enabled": (
          args.enable_gradient_cosine_contribution
        ),
        "cgsv_contribution_enabled": args.enable_cgsv_contribution,
        "validation_loo_contribution_enabled": (
          args.enable_validation_loo_contribution
        ),
        "mc_shapley_contribution_enabled": (
          args.enable_mc_shapley_contribution
        ),
        DACC_ALL_CSV_FIELD: float(acc),
        DACC_MALI_CSV_FIELD: float(recall),
        FPR_CSV_FIELD: float(fpr),
        FNR_CSV_FIELD: float(fnr),
        AAR_CSV_FIELD: average_attack_rounds,
        "gradient_cosine_similarities": contribution_metrics[
          "gradient_cosine_similarities"
        ],
        "gradient_cosine_contribution_percentages": (
          contribution_metrics[
            "gradient_cosine_contribution_percentages"
          ]
        ),
        "round_reward_budget": contribution_metrics[
          "round_reward_budget"
        ],
        "gradient_cosine_rewards": contribution_metrics[
          "gradient_cosine_rewards"
        ],
        "contribution_reward_fallback_reason": contribution_metrics[
          "contribution_reward_fallback_reason"
        ],
        "gradient_cosine_benign_reward_percentage": (
          contribution_metrics[
            "gradient_cosine_benign_reward_percentage"
          ]
        ),
        "gradient_cosine_malicious_reward_percentage": (
          contribution_metrics[
            "gradient_cosine_malicious_reward_percentage"
          ]
        ),
        "gradient_cosine_benign_reward": contribution_metrics[
          "gradient_cosine_benign_reward"
        ],
        "gradient_cosine_malicious_reward": (
          contribution_metrics[
            "gradient_cosine_malicious_reward"
          ]
        ),
        "cgsv_values": contribution_metrics[
          "cgsv_values"
        ],
        "cgsv_contribution_percentages": (
          contribution_metrics[
            "cgsv_contribution_percentages"
          ]
        ),
        "cgsv_rewards": contribution_metrics[
          "cgsv_rewards"
        ],
        "cgsv_reward_fallback_reason": (
          contribution_metrics[
            "cgsv_reward_fallback_reason"
          ]
        ),
        "cgsv_benign_reward_percentage": (
          contribution_metrics[
            "cgsv_benign_reward_percentage"
          ]
        ),
        "cgsv_malicious_reward_percentage": (
          contribution_metrics[
            "cgsv_malicious_reward_percentage"
          ]
        ),
        "cgsv_benign_reward": contribution_metrics[
          "cgsv_benign_reward"
        ],
        "cgsv_malicious_reward": (
          contribution_metrics[
            "cgsv_malicious_reward"
          ]
        ),
        "validation_loo_values": contribution_metrics[
          "validation_loo_values"
        ],
        "validation_loo_contribution_percentages": (
          contribution_metrics[
            "validation_loo_contribution_percentages"
          ]
        ),
        "validation_loo_rewards": contribution_metrics[
          "validation_loo_rewards"
        ],
        "validation_loo_reward_fallback_reason": (
          contribution_metrics[
            "validation_loo_reward_fallback_reason"
          ]
        ),
        "validation_loo_benign_reward_percentage": (
          contribution_metrics[
            "validation_loo_benign_reward_percentage"
          ]
        ),
        "validation_loo_malicious_reward_percentage": (
          contribution_metrics[
            "validation_loo_malicious_reward_percentage"
          ]
        ),
        "validation_loo_benign_reward": contribution_metrics[
          "validation_loo_benign_reward"
        ],
        "validation_loo_malicious_reward": contribution_metrics[
          "validation_loo_malicious_reward"
        ],
        "mc_shapley_values": contribution_metrics[
          "mc_shapley_values"
        ],
        "mc_shapley_contribution_percentages": (
          contribution_metrics[
            "mc_shapley_contribution_percentages"
          ]
        ),
        "mc_shapley_rewards": contribution_metrics[
          "mc_shapley_rewards"
        ],
        "mc_shapley_reward_fallback_reason": (
          contribution_metrics[
            "mc_shapley_reward_fallback_reason"
          ]
        ),
        "mc_shapley_benign_reward_percentage": (
          contribution_metrics[
            "mc_shapley_benign_reward_percentage"
          ]
        ),
        "mc_shapley_malicious_reward_percentage": (
          contribution_metrics[
            "mc_shapley_malicious_reward_percentage"
          ]
        ),
        "mc_shapley_benign_reward": contribution_metrics[
          "mc_shapley_benign_reward"
        ],
        "mc_shapley_malicious_reward": contribution_metrics[
          "mc_shapley_malicious_reward"
        ],
        "cgsv_method": contribution_metrics["cgsv_method"],
        "mc_shapley_method": contribution_metrics[
          "mc_shapley_method"
        ],
        "mc_shapley_samples": contribution_metrics[
          "mc_shapley_samples"
        ],
        "mc_shapley_seed": contribution_metrics[
          "mc_shapley_seed"
        ],
        "mc_shapley_coalitions_evaluated": (
          contribution_metrics[
            "mc_shapley_coalitions_evaluated"
          ]
        ),
        "mc_shapley_full_validation_accuracy": (
          contribution_metrics[
            "mc_shapley_full_validation_accuracy"
          ]
        ),
        "mc_shapley_baseline_validation_accuracy": (
          contribution_metrics[
            "mc_shapley_baseline_validation_accuracy"
          ]
        ),
        "contribution_full_validation_accuracy": (
          contribution_metrics[
            "contribution_full_validation_accuracy"
          ]
        ),
        "contribution_coalitions_evaluated": contribution_metrics[
          "contribution_coalitions_evaluated"
        ],
        "contribution_evaluation_total_time_sec": (
          contribution_metrics[
            "contribution_evaluation_total_time_sec"
          ]
        ),
        "true_positive": round_counts["tp"],
        "true_negative": round_counts["tn"],
        "false_positive": round_counts["fp"],
        "false_negative": round_counts["fn"],
        "missed_malicious_users": round_counts["fn"],
        "avg_missed_malicious_users_so_far": (
          avg_missed_malicious_users
        ),
        "detected_malicious_users": round_counts["tp"],
        "benign_users_wrongly_filtered": round_counts["fp"],
        "filtered_clients_count": len(filtered_clients),
        "remaining_client_count_after_detection": sum(clients_flags),
        "reconstruction_losses": [],
        "real_labels": labels,
        "predicted_labels": pred_label.astype(int).tolist(),
        "defense_detection_total_time_sec": (
          defense_detection_total_time
        ),
        "avg_client_defense_time_sec": 0.0,
        "client_defense_time_sec_list": [],
        "avg_client_bilevel_iters": 0.0,
        "client_bilevel_iter_list": [],
        "hyperparameters_json": hp,
        **signguard_csv_record,
        **cosdefense_csv_record,
        **foolsgold_csv_record,
      }
      if effective_defense_method in {"none", "CosDefense"}:
        aggregate_clients(
          server,
          filtered_clients,
          hp["aggregation_mode"],
        )
      else:
        server.apply_aggregated_update(
          prepared_aggregation["model_name"],
          prepared_aggregation["aggregated_update"],
        )
      global_test_metrics_after_aggregation = evaluate_tacc_after_round(
        server,
        args.evaluate_tacc_after_each_round,
        args.tacc_evaluation_rounds,
        c_round,
      )
      round_record["tacc_tested_this_round"] = (
        global_test_metrics_after_aggregation is not None
      )
      if global_test_metrics_after_aggregation is not None:
        round_record["global_test_accuracy_after_aggregation"] = float(
          global_test_metrics_after_aggregation["test_accuracy"]
        )
      else:
        print({
          "event": "tacc_evaluation_skipped",
          "round": c_round,
          "reason": tacc_evaluation_skip_reason(
            args.evaluate_tacc_after_each_round,
            args.tacc_evaluation_rounds,
            c_round,
          ),
        })
      experiment_recorder.append_round(round_record)
      print({
        "round_dacc_all": acc,
        "round_dacc_mali": recall,
        "round_dfpr": fpr,
        "round_dfnr": fnr,
      })
    else:
      raise RuntimeError(
        f"Unhandled defense method {args.defense_method!r}"
      )
    if is_log_round(hp, c_round):
      if global_test_metrics_after_aggregation is not None:
        print({"server_{}_a_{}".format(key, hp["alpha"]) : value for key, value in global_test_metrics_after_aggregation.items()})
      if hp["attack_method"] in ["DBA", "Scaling"]:
        print({"server_att_{}_a_{}".format(key, hp["alpha"]) : value for key, value in server.evaluate_attack().items()})

  # Save model to disk
  server.save_model(path=args.CHECKPOINT_PATH, name=hp["save_model"])
  # Delete objects to free up GPU memory
  del server; clients.clear()
  torch.cuda.empty_cache()


def run():
  experiments_raw = json.loads(args.hp)
  hp_dicts = [
    hp
    for experiment_hp in experiments_raw
    for hp in get_all_hp_combinations(experiment_hp)
  ][args.start:args.end]

  print("Running {} Experiments..\n".format(len(hp_dicts)))
  for xp_count, hp in enumerate(hp_dicts):
    hp = dict(hp)
    hp.setdefault("log_id", int(np.random.randint(10000000)))
    run_experiment(hp, xp_count, len(hp_dicts))
 
  
if __name__ == "__main__":

  
  run()
   

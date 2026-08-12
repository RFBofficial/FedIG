cmdargs=$1

TRAIN_DATA_TOTAL=30000
MC_SHAPLEY_SAMPLES="${MC_SHAPLEY_SAMPLES:-64}"

if ! [[ "$MC_SHAPLEY_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
  echo "MC_SHAPLEY_SAMPLES must be a positive integer, got: $MC_SHAPLEY_SAMPLES" >&2
  exit 1
fi

# `gpu=$1`
# `echo "export CUDA_VISIBLE_DEVICES=${gpu}"`
#export CUDA_VISIBLE_DEVICES='0,1'
#"FedAVG","median", "NormBound","trmean","krum","flame"
#"client_gaussian_noise_levels": [[0,0,0,0,0,0.6,0.6,0.6,0.6,0.6]],

export CUDA_VISIBLE_DEVICES='0,1'
# Loss switch: original_relative_mse restores FedIG; cosine_l2 uses the new loss.
# defense_method: FedIG, none, Multi-Krum, Trimmed-Mean, Foolsgold, SignGuard, CosDefense
# Multi-Krum f and Trimmed-Mean trim count default to int(round_clients * attack_rate) when null.
# CosDefense last layer is auto-detected when cosdefense_last_layer_name is null.
hyperparameters04='[{

    "use_idlg_preprocess": [false],
    "idlg_iteration": [20],
    "idlg_lr": [1.0],
    "idlg_num_dummy": [10],
    "idlg_when": ["cold"],

    "random_seed" : [4],
    "client_gaussian_noise_levels": [null],

    "dataset" : ["fmnist"],
    "models" : [{"ConvNet" : 50}],


    "attack_rate" :  [0.3],
    "attack_method": ["ACE"],
    "participation_rate" : [1],

    "alpha" : ["0.1"],
    "total_data" : ['$TRAIN_DATA_TOTAL'],

    "distill_interval": [1],
    "communication_rounds" : [100],
    "evaluate_tacc_after_each_round": [true],
    "tacc_evaluation_rounds": ["99-100"],
    "local_epochs" : [1],
    "batch_size" : [32],

    "local_optimizer" : [ ["SGD", {"lr": 0.001}]],

    "defense_method": [
    "FedIG"
],
    "fedig_active_rounds": ["1-100"],

    "aggregation_mode" : ["fedavg"],
    "multi_krum_f": [14],
    "multi_krum_select_count": [24],
    "trimmed_mean_trim_num": [21],
    "trimmed_mean_trim_ratio": [0.3],
    "signguard_norm_lower": [0.1],
    "signguard_norm_upper": [3.0],
    "signguard_sign_fraction": [0.1],
    "signguard_bandwidth_quantile": [0.5],
    "cosdefense_last_layer_name": [null],
    "cosdefense_epsilon": [1e-12],


    "bilevel_stop_threshold": [0.4],
    "detection_threshold": [0.4],
    "reconstruction_loss_mode": ["cosine_l2"],
    "cosine_loss_weight": [1],
    "l2_loss_weight": [0],
    "enable_gradient_cosine_contribution": [true],
    "enable_cgsv_contribution": [false],
    "enable_validation_loo_contribution": [true],
    "enable_mc_shapley_contribution": [true],
    "mc_shapley_samples": ['$MC_SHAPLEY_SAMPLES'],
    "round_reward_budget": [100],
    "server_validation_fraction": [0.1],
    "sample_size": [0],
    "syn_steps" : [1],
    "lr_img": [0.5],
    "lr_teacher": [0.1],
    "lr_label": [0.2],
    "lr_lr": [5e-6],
    "img_optim": ["sgd"],
    "lr_optim": ["sgd"],
    "save_scores" : [false],
    "Iteration": [800],
    "Max_Iter": [800],

    "interval": [20],
    "pretrained" : [null],
    "save_model" : [null],
    "log_frequency" : [1],
    "log_path" : ["new_noniid/"],

    "ace_buffer_size": [3],
    "ace_scale": [1.0],
    "ace_filter_l": [1.0],
    "ace_fallback": ["benign"],
    "ace_start_round": [null],
    "ace_min_history": [3],
    "ace_skip_nan": [true],
    "ace_clip_norm": [null]}]

'


DATA_PATH="../data/"
CHECKPOINT_PATH="checkpoints/"

python -u codes/run_ours.py --hp="$hyperparameters04" --DATA_PATH="$DATA_PATH" --CHECKPOINT_PATH="$CHECKPOINT_PATH" $cmdargs 

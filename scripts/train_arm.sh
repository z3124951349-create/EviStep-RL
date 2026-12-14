#!/usr/bin/env bash
# Unified EviStep-RL historical ablation & Qwen3-8B scaling trainer.
# Same per-turn context cap. Total trajectory lengths and training costs vary.
# Each global step samples 16 prompts with 8 trajectories each.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

arm="$1"
model="$2"
ngpus="$3"
steps="$4"
exp_name="$5"
shift 5

export HOTPOTQA_CORPUS_DATA_ROOT="$ROOT/data/raw_ms/hotpotqa_corpus"
export HOTPOTQA_EMBEDDING_MODEL="$ROOT/artifacts/bge-large-en-v1.5"
export EVISTEP_EMBEDDING_DEVICE="cpu"
export EVISTEP_ENABLE_THINKING=0

export EVISTEP_CONTROL=full
if [[ "$arm" == C-* ]]; then
  export EVISTEP_CONTROL="${arm#C-}"
  python -c 'import os; from evistep.algorithm.controls import CONTROLS; print("Control", CONTROLS[os.environ["EVISTEP_CONTROL"]])'
  arm=R3
fi
vendor_dir="$ROOT/vendor_legacy"
adv="grpo"
rollout_is="null"
max_prompt_len=3072
gpu_mem_util=0.40
micro_bsz=4
logprob_micro_bsz=8
param_offload="false"
optim_offload="false"
agent_cfg="$ROOT/configs/agent_r1_vanilla.yaml"

case "$arm" in
  R1)
    agent_cfg="$ROOT/configs/agent_r1_vanilla.yaml"
    ;;
  R2)
    agent_cfg="$ROOT/configs/agent_r2_mmr_fsm.yaml"
    ;;
  R3)
    vendor_dir="$ROOT/vendor_fp32"
    adv="ig_grpo"
    rollout_is="token"
    agent_cfg="$ROOT/configs/agent_r3_ig_grpo.yaml"
    ;;
  R4)
    vendor_dir="$ROOT/vendor_fp32"
    adv="ig_grpo"
    rollout_is="token"
    agent_cfg="$ROOT/configs/agent_r3_ig_grpo.yaml"
    gpu_mem_util=0.35
    micro_bsz=2
    logprob_micro_bsz=4
    optim_offload="true"
    ;;
  *)
    echo "Unknown arm: $arm"; exit 2 ;;
esac

export PYTHONPATH="$vendor_dir:$ROOT"
export RAY_ADDRESS=local
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=false

python -m verl.trainer.main_ppo \
  "++ray_kwargs.ray_init.runtime_env.env_vars.EVISTEP_CONTROL=$EVISTEP_CONTROL" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.HOTPOTQA_CORPUS_DATA_ROOT=$HOTPOTQA_CORPUS_DATA_ROOT" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.HOTPOTQA_EMBEDDING_MODEL=$HOTPOTQA_EMBEDDING_MODEL" \
  algorithm.adv_estimator="$adv" \
  algorithm.gamma=0.99 \
  algorithm.use_kl_in_reward=false \
  algorithm.rollout_correction.rollout_is="$rollout_is" \
  algorithm.rollout_correction.rollout_is_threshold=2.0 \
  data.train_files="$ROOT/data/train_multihop.parquet" \
  data.val_files="$ROOT/data/smoke_val.parquet" \
  data.train_batch_size=16 \
  data.max_prompt_length="$max_prompt_len" \
  data.max_response_length=640 \
  data.filter_overlong_prompts=true \
  data.dataloader_num_workers=2 \
  actor_rollout_ref.model.path="$(realpath "$model")" \
  actor_rollout_ref.model.use_fused_kernels=false \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro_bsz" \
  actor_rollout_ref.actor.use_dynamic_bsz=false \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=false \
  actor_rollout_ref.actor.fsdp_config.param_offload="$param_offload" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$optim_offload" \
  actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.checkpoint.save_contents='[hf_model]' \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.calculate_log_probs=true \
  actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$logprob_micro_bsz" \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.gpu_memory_utilization="$gpu_mem_util" \
  actor_rollout_ref.rollout.max_model_len="$((max_prompt_len + 1024))" \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.agent.default_agent_loop=evistep_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$agent_cfg" \
  actor_rollout_ref.rollout.agent.num_workers=4 \
  reward.num_workers=1 \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node="$ngpus" \
  trainer.project_name=EviStep-RL \
  trainer.experiment_name="$exp_name" \
  trainer.logger='[console]' \
  trainer.resume_mode=disable \
  trainer.val_before_train=false \
  trainer.test_freq=-1 \
  trainer.save_freq="$steps" \
  trainer.default_local_dir="$ROOT/checkpoints/$exp_name" \
  trainer.total_training_steps="$steps" \
  trainer.total_epochs=1 \
  transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
  ray_kwargs.ray_init.num_cpus=20 \
  +ray_kwargs.ray_init.include_dashboard=false \
  +ray_kwargs.ray_init._node_ip_address=127.0.0.1 \
  +ray_kwargs.ray_init.object_store_memory=4294967296 \
  "$@"

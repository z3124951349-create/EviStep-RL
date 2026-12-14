#!/usr/bin/env bash
# Short paired systems check. Only the local advantage weight changes.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in shaping|full) rule=$1 ;; *) exit 2 ;; esac
name="pilot_${rule}"
if [[ -e "checkpoints/$name" ]]; then echo "Use a clean run directory"; exit 2; fi
bash scripts/train_arm.sh "C-$rule" artifacts/Qwen3-4B-Instruct-2507 1 6 "$name" \
    data.train_batch_size=4 data.shuffle=false actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.34 \
    actor_rollout_ref.rollout.agent.num_workers=2 \
    ray_kwargs.ray_init.num_cpus=12

#!/usr/bin/env bash
# Strict multi-tenant GPU & disk safety wrapper (never touches occupied GPUs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs runs checkpoints

devices="$1"; shift
[[ "$devices" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
IFS=, read -ra gpu_ids <<< "$devices"
for i in "${gpu_ids[@]}"; do
  [[ "$i" =~ ^[0-9]+$ ]] || { echo "Invalid GPU id: $i"; exit 2; }
  exec {lock}>"logs/gpu-$i.lock"
  flock -n "$lock" || { echo "Project lock held on GPU $i"; exit 3; }
done
for check in 1 2; do
  for i in "${gpu_ids[@]}"; do
    used=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)
    util=$(nvidia-smi -i "$i" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    clients=$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)
    [[ "$used" =~ ^[0-9]+$ && "$used" -le 12 && "$util" == 0 && -z "$clients" ]] || {
      echo "GPU $i occupied (${used}MiB, ${util}%), aborting"; exit 4;
    }
  done
  if [[ "$check" == 1 ]]; then sleep 2; fi
done

# Require at least 80 GB free on /data
avail_kb=$(df -Pk . | awk 'NR==2 {print $4}')
[[ "$avail_kb" -gt 83886080 ]] || { echo "Insufficient free disk (${avail_kb} KB < 80 GB)"; exit 5; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Ray/vLLM 0.19 parse integer ordinals. Verify PCI ordering before binding.
mapfile -t order < <(nvidia-smi --query-gpu=pci.bus_id,index --format=csv,noheader | sort | cut -d, -f2 | tr -d ' ')
for i in "${gpu_ids[@]}"; do
  [[ "${order[$i]}" == "$i" ]] || { echo "GPU order differs from PCI order"; exit 6; }
done
export CUDA_VISIBLE_DEVICES="$devices"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=4
export RAY_USAGE_STATS_ENABLED=0
export VLLM_NO_USAGE_STATS=1
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PATH="$PWD/.venv/bin:$PATH"
"$@"

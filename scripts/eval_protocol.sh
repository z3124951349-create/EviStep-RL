#!/usr/bin/env bash
# Re-evaluate one frozen policy without training. Use on_gpu.sh to select idle devices.
set -euo pipefail
cd "$(dirname "$0")/.."
arm=${1:?output name}
model=${2:?checkpoint directory}
memory=${3:?memory mode}
protocol=${4:?answer protocol}
shift 4
export PYTHONPATH="$PWD/vendor_fp32:$PWD"
d=data/raw_ms/hotpotqa
python -u -m eval.evaluate_multihop --arm "$arm" --model "$model" \
  --corpus-dir data/raw_ms/hotpotqa_corpus --bge-model artifacts/bge-large-en-v1.5 \
  --hotpot "$d/validation.parquet" --wiki2 "$d/2wikimultihopqa_validation.parquet" \
  --musique "$d/musique_validation.parquet" --memory-mode "$memory" --protocol-mode "$protocol" \
  --max-prompt-tokens 3072 --max-memory-chars 3600 --limit 400 "$@"

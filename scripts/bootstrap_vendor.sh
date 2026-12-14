#!/usr/bin/env bash
# Source must be an upstream clone with the pinned commit or its exact git archive.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=24385f9dea3c6a746e6e71cff1751fe0352348a7
source_path=${1:?Pass a local verl clone or verified archive}
mkdir -p logs runs artifacts data
if [[ -d "$source_path" ]]; then
  git -C "$source_path" archive --format=tar.gz "$rev" verl setup.py pyproject.toml LICENSE README.md requirements.txt > logs/verl.tar.gz
  source_path=logs/verl.tar.gz
else
  echo "84700cee6821f08fe155354911b808c077a37e6f5cee786748ccab682bf8cdc5  $source_path" | sha256sum -c -
fi
for name in vendor_legacy vendor_fp32; do
  if [[ -e "$name" || -L "$name" ]]; then
    echo "Refusing to patch an existing $name. Use a fresh checkout." >&2
    exit 2
  fi
done
export GIT_CEILING_DIRECTORIES="$PWD"
for name in vendor_legacy vendor_fp32; do
  mkdir "$name"
  tar xzf "$source_path" -C "$name"
  args=()
  if [[ "$name" == vendor_fp32 ]]; then args+=(--fp32); fi
  python -m evistep.alignment.patch_verl "$name" "${args[@]}"
  python -m compileall -q "$name/verl/trainer/ppo/v1" "$name/verl/workers/engine/fsdp"
done
python -c 'import pyarrow.parquet as pq; pq.write_table(pq.read_table("data/raw_ms/hotpotqa/validation.parquet").slice(0,16),"data/smoke_val.parquet")'

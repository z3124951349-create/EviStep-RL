"""Export a closed list of numeric fields. Raw questions and responses stay local."""

import argparse
import json
import re
from pathlib import Path

from eval.report import ARMS, SPLITS, TRAIN


def export_eval(root, dest, label, source):
    metadata = json.loads((root / f"{source}_summary.json").read_text())
    raw = json.loads((root / f"{source}_predictions.json").read_text())
    if metadata["arm"] != source or set(raw) != set(SPLITS):
        raise ValueError("Unexpected evaluation output")
    lines = []
    for dataset in SPLITS:
        meta = metadata["benchmarks"][dataset]
        if not re.fullmatch(r"[a-f0-9]{64}", meta["sha256_parquet"]):
            raise ValueError("Missing data fingerprint")
        lines.append("# " + dataset + " " + meta["sha256_parquet"])
        for r in raw[dataset]:
            row = [
                int(r["row_idx"]),
                int(r["em"]),
                float(r["f1"]),
                int(r["search_calls"]),
                int(r["dup_queries"]),
                int(r["synthesized"]),
                int(not r["pred"]),
                int(r.get("prompt_tokens", -1)),
                int(r.get("generated_tokens", -1)),
            ]
            lines.append(",".join(map(str, row)))
    (dest / f"{label}.csv").write_text("\n".join(lines) + "\n")


def export_training(log, dest, label, steps):
    metrics = (
        "perf/total_num_tokens",
        "actor/entropy",
        "rollout_corr/kl",
        "training/rollout_logprobs_diff_mean",
        "actor/perf/max_memory_reserved_gb",
        "critic/score/mean",
        "timing_s/step",
    )
    records = []
    for line in log.read_text(errors="replace").splitlines():
        step = re.search(r" step:(\d+) - ", line)
        if not step:
            continue
        row = [int(step[1])]
        for name in metrics:
            m = re.search(r"\b" + re.escape(name) + r":([-+0-9.eE]+)", line)
            if not m:
                raise ValueError(f"Missing {name} at step {row[0]}")
            row.append(float(m[1]))
        records.append(row)
    if [r[0] for r in records] != list(range(1, steps + 1)):
        raise ValueError(f"Expected {steps} consecutive steps for {label}, got {len(records)}")
    lines = [",".join(["step", *metrics])] + [",".join(map(str, row)) for row in records]
    (dest / f"train_{label}.csv").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--followup", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("runs/paired"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for label, source in ARMS.items():
        root = args.followup if label in ("R1S", "R1M") else args.original
        export_eval(root / "runs/eval", args.output, label, source)
        if label in TRAIN:
            export_training(root / "logs" / f"train-{source}.log", args.output, label, TRAIN[label])


if __name__ == "__main__":
    main()

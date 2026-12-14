"""Paired analysis of the two six-update training runs on the second HotpotQA split."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from eval.pilot_eval import pilot_indices
from eval.report import SPLITS, compare, holm, load_scores, summary


def read_arm(root, name):
    rows = {}
    with (root / f"{name}.csv").open() as stream:
        for r in csv.DictReader(stream):
            idx, em, f1 = int(r["row_idx"]), int(r["em"]), float(r["f1"])
            calls, dup = int(r["search_calls"]), int(r["dup_queries"])
            guard = int(r["synthesized"])
            cost = int(r["generated_tokens"]) + int(r["prompt_tokens"])
            if (
                idx in rows
                or em not in (0, 1)
                or not 0 <= f1 <= 1
                or not 0 <= dup < calls
                or guard not in (0, 1)
                or cost <= 0
            ):
                raise ValueError("Malformed pilot record")
            rows[idx] = em, f1, calls, dup, guard, cost
    if set(rows) != set(pilot_indices(SPLITS["hotpotqa"])):
        raise ValueError("Incomplete pilot or wrong split")
    training = []
    if name in ("full", "shaping"):
        with (root / f"train_{name}.csv").open() as stream:
            training = list(csv.DictReader(stream))
        if [int(r["step"]) for r in training] != list(range(1, 7)):
            raise ValueError("Expected six training updates")
    em, f1, calls, dup, guard, cost = zip(*rows.values())
    return {idx: row[:2] for idx, row in rows.items()}, dict(
        n=len(rows),
        correct=sum(em),
        em=mean(em),
        f1=round(mean(f1), 7),
        calls=mean(calls),
        duplicates=sum(dup),
        synthesized=sum(guard),
        tokens_per_question=mean(cost),
        train_tokens=sum(int(float(r["perf/total_num_tokens"])) for r in training) if training else None,
    )


def pilot_report(root):
    a, x = read_arm(root, "shaping")
    b, y = read_arm(root, "full")
    result = compare(a, b)
    del result["wins_from_empty"]
    frozen = {name: read_arm(root, name) for name in ("R0M", "R1M", "R2", "R3")}
    pairs = []
    for name in ("R0M", "R1M", "R2"):
        test = compare(frozen[name][0], frozen["R3"][0])
        del test["wins_from_empty"]
        pairs.append(dict(a=name, b="R3", **test))
    holm(pairs)
    combined = {}
    fingerprints = {}
    for name, (scores, totals) in frozen.items():
        original = load_scores(root.parent / "paired" / f"{name}.csv", fingerprints)["hotpotqa"]
        if scores.keys() & original.keys():
            raise ValueError("Overlapping HotpotQA samples")
        main = summary(original)
        combined[name] = dict(
            n=main["n"] + totals["n"],
            correct=main["correct"] + totals["correct"],
            em=(main["correct"] + totals["correct"]) / (main["n"] + totals["n"]),
            calls=(main["searches"] + round(totals["calls"] * totals["n"])) / (main["n"] + totals["n"]),
            synthesized=main["synthesized"] + totals["synthesized"],
        )
    return dict(
        combined_hotpotqa=combined,
        shaping=x,
        full=y,
        full_minus_shaping=result,
        frozen={k: v for k, (_, v) in frozen.items()},
        comparisons=pairs,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/pilot"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    dest = args.root / "report.json"
    r = pilot_report(args.root)
    if args.check:
        if json.loads(dest.read_text()) != r:
            raise SystemExit("Pilot report mismatch")
        print("Verified pilot split, 12 updates and 6 x 400 matched scores")
    else:
        dest.write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps(r))

"""Recompute paired estimates using only the standard library and numeric release files."""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean

SPLITS = {"hotpotqa": 7405, "2wikimultihopqa": 12576, "musique": 2417}
ARMS = {
    "R0": "R0_ReAct_4B",
    "R0M": "R0_MMRFold_FSM_4B",
    "R1": "R1_VanillaStepGRPO_4B",
    "R1S": "R1_Synth",
    "R1M": "R1_Matched",
    "R2": "R2_MMRFold_FSM_4B",
    "R3": "R3_EviStep_IGGRPO_4B",
    "B8": "R0_ReAct_8B",
    "R4": "R4_EviStep_IGGRPO_8B",
}
TRAIN = {"R1": 45, "R2": 45, "R3": 45, "R4": 36}
HISTORICAL = [
    ("R0", "R0M"),
    ("R0", "R1"),
    ("R0", "R3"),
    ("R0M", "R2"),
    ("R0M", "R3"),
    ("R1", "R2"),
    ("R2", "R3"),
    ("R1", "R3"),
    ("B8", "R4"),
    ("R3", "R4"),
]
FOLLOWUP = [("R1", "R1S"), ("R1S", "R1M"), ("R1", "R1M"), ("R1M", "R3")]


def load_scores(path, hashes, sizes=SPLITS, count=400):
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            _, dataset, fingerprint = line.split()
            if dataset in out or dataset not in sizes or hashes.setdefault(dataset, fingerprint) != fingerprint:
                raise ValueError("Repeated, unknown or inconsistent split")
            rows = out[dataset] = {}
            continue
        i, correct, f1, calls, dup, guard, empty, prompt, generated = map(float, line.split(","))
        if (
            i in rows
            or i != int(i)
            or correct not in (0, 1)
            or not 0 <= f1 <= 1
            or not 0 <= dup < calls
            or guard not in (0, 1)
            or empty not in (0, 1)
            or empty * correct
        ):
            raise ValueError("Invalid or duplicated example")
        rows[int(i)] = (
            int(correct),
            f1,
            int(calls),
            int(dup),
            int(guard),
            int(empty),
            int(prompt),
            int(generated),
        )
    for key, n in sizes.items():
        if set(out[key]) != set(random.Random(2026).sample(range(n), count)):
            raise ValueError(f"Sampling mismatch in {key}")
    return out


def summary(rows):
    em, f1, calls, dup, guard, empty, prompt, generated = zip(*rows.values())
    return dict(
        n=len(rows),
        correct=sum(em),
        em=mean(em),
        f1=round(mean(f1), 7),
        searches=sum(calls),
        calls=mean(calls),
        duplicates=sum(dup),
        duplicate_rate=round(sum(dup) / max(1, sum(calls) - len(calls)), 7),
        synthesized=sum(guard),
        empty=sum(empty),
        total_tokens=sum(prompt) + sum(generated) if min(prompt) >= 0 and min(generated) >= 0 else None,
    )


def compare(x, y):
    if x.keys() != y.keys() or not x:
        raise ValueError("Incomplete or empty pairing")
    delta = [y[i][0] - x[i][0] for i in sorted(x)]
    wins, losses = delta.count(1), delta.count(-1)
    p = min(1.0, 2 * sum(math.comb(wins + losses, j) for j in range(min(wins, losses) + 1)) / 2 ** (wins + losses))
    # Resampling matched question IDs is equivalent to resampling the three delta counts.
    rng = random.Random(911)
    cdf = [wins, wins + losses, len(delta)]
    boot = sorted(
        100 * sum(rng.choices([1, -1, 0], cum_weights=cdf, k=len(delta))) / len(delta) for _ in range(4000)
    )
    return dict(
        wins=wins,
        losses=losses,
        delta_pp=round(mean(delta) * 100, 5),
        p=p,
        ci95_pp=[boot[99], boot[3899]],
        wins_from_empty=sum(y[i][0] for i in x if x[i][5]) if all(len(r) > 5 for r in x.values()) else None,
    )


def holm(records):
    adj = 0
    for i, t in enumerate(sorted(records, key=lambda item: item["p"])):
        adj = min(1, max(adj, (len(records) - i) * t["p"]))
        t["holm"] = adj


def report(root):
    hashes = {}
    data = {arm: load_scores(root / f"{arm}.csv", hashes) for arm in ARMS}
    stats = {a: {s: summary(r) for s, r in scores.items()} for a, scores in data.items()}
    tests = {}
    for family, pairs in [("historical", HISTORICAL), ("followup", FOLLOWUP)]:
        records = [dict(a=a, b=b, split=s, **compare(data[a][s], data[b][s])) for a, b in pairs for s in SPLITS]
        holm(records)
        tests[family] = records
    prefix = {}
    for s in SPLITS:
        original, extended = data["R1"][s], data["R1S"][s]
        prefix[s] = dict(
            search_count_changes=sum(original[i][2:4] != extended[i][2:4] for i in original),
            em_changes_without_synthesis=sum(
                original[i][0] != extended[i][0] for i in original if not extended[i][4]
            ),
            correct_after_synthesis=sum(r[0] * r[4] for r in extended.values()),
        )
    training = {}
    for a, n in TRAIN.items():
        with (root / f"train_{a}.csv").open() as f:
            logs = list(csv.DictReader(f))
        if [int(r["step"]) for r in logs] != list(range(1, n + 1)):
            raise ValueError("Incomplete training log")
        training[a] = {"steps": n, "mean_tokens": mean(float(r["perf/total_num_tokens"]) for r in logs)}
    return dict(fingerprints=hashes, arms=stats, training=training, comparisons=tests, protocol_check=prefix)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/paired"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    r = report(args.root)
    f = args.root / "report.json"
    if args.check:
        if json.loads(f.read_text()) != r:
            raise SystemExit("Paired report mismatch")
        print("Verified all 9 arms and 42 paired comparisons")
    else:
        f.write_text(json.dumps(r, indent=2) + "\n")

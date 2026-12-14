"""Replay only credit assignments. This does not optimize a policy or measure new task accuracies."""

import argparse
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from evistep.algorithm.controls import CONTROLS, search_reward
from evistep.algorithm.ig_grpo import build_evidence_equivalence_groups, compute_ig_grpo_advantage


def text_groups(items, threshold=0.95):
    # Greedy representative grouping on displayed evidence, inspired by GiGPO.
    buckets = defaultdict(list)
    result = []
    for question, text in items:
        reps = buckets[question]
        for idx, rep in enumerate(reps):
            if rep == text:
                break
            sm = SequenceMatcher(None, text, rep)
            if sm.real_quick_ratio() >= threshold and sm.quick_ratio() >= threshold and sm.ratio() >= threshold:
                break
        else:
            idx = len(reps)
            reps.append(text)
        result.append(f"text:{idx}")
    return result


def encode(records):
    events, texts = [], []
    for trajectory, rec in enumerate(records):
        final = (0.8 * rec["em"] + 0.2 * rec["f1"]) if rec["has_tag"] else 0.5 * rec["em"]
        for t, step in enumerate(rec["trace"]):
            texts.append((rec["row_idx"], step["text"]))
            events.append(
                [
                    rec["row_idx"],
                    trajectory,
                    t,
                    step["action"],
                    step["ids"],
                    int(step["dup"]),
                    int(step["novel"]),
                    round(step["gain"], 9),
                    round(final, 9) if t == len(rec["trace"]) - 1 else 0,
                    len(step["response"]),
                ]
            )
    return [row + [group] for row, group in zip(events, text_groups(texts), strict=True)]


def advantages(rows, mode):
    rule = CONTROLS["full" if mode == "text" else mode]
    anchors, rewards = [], []
    for q, uid, t, action, ids, dup, novel, gain, terminal, ntok, text_key in rows:
        anchors.append(text_key if mode == "text" else "evi:" + ",".join(map(str, ids)))
        reward = terminal
        if action == "search":
            reward += search_reward(rule.rewards, dup, novel, gain)
        if action == "repair" and rule.rewards == "all":
            reward -= 0.05
        rewards.append(reward)
    prompts, trajs, steps = (np.asarray([r[i] for r in rows]) for i in (0, 1, 2))
    r = torch.tensor(rewards, dtype=torch.float32)[:, None]
    threshold = 1.0 if rule.grouping == "exact" else 0.5
    horizon = rule.grouping == "horizon"
    adv, _, _ = compute_ig_grpo_advantage(
        r,
        torch.ones_like(r),
        np.asarray(anchors),
        prompts,
        trajs,
        steps,
        gamma=0.99,
        step_advantage_w=rule.weight,
        jaccard_thresh=threshold,
        match_horizon=horizon,
    )
    groups, _ = build_evidence_equivalence_groups(
        np.asarray(anchors), prompts, threshold, steps if horizon else None
    )
    return adv[:, 0].numpy(), groups


def audit(rows):
    duplicate = np.array([r[3] == "search" and bool(r[5]) for r in rows])
    novel = np.array([r[3] == "search" and not r[5] and r[6] > 0 for r in rows])
    actions = Counter(r[3] for r in rows)
    stats = {
        "decisions": len(rows),
        "actions": dict(actions),
        "repeat": int(duplicate.sum()),
        "new_docs": int(novel.sum()),
        "rules": {},
    }
    base, _ = advantages(rows, "outcome")
    for name in [*CONTROLS, "text"]:
        adv, keys = advantages(rows, name)
        ts, sessions = defaultdict(set), defaultdict(set)
        for row, key in zip(rows, keys, strict=True):
            ts[key].add(row[2])
            sessions[key].add(row[1])
        stats["rules"][name] = {
            "repeat_positive": int((adv[duplicate] > 1e-6).sum()),
            "repeat_negative": int((adv[duplicate] < -1e-6).sum()),
            "new_docs_positive": int((adv[novel] > 1e-6).sum()),
            "mean_abs_delta_from_outcome": round(float(np.mean(abs(adv - base))), 6),
            "mixed_turn_rows": sum(len(ts[k]) > 1 for k in keys)
            if name not in ("outcome", "repeat", "shaping")
            else None,
            "cross_session_rows": sum(len(sessions[k]) > 1 for k in keys)
            if name not in ("outcome", "repeat", "shaping")
            else None,
        }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Project private traces onto a numeric-only schema")
    ap.add_argument("--root", type=Path, default=Path("runs"))
    args = ap.parse_args()
    out = args.root / "credit"
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    for policy, part in [("base", ""), ("r2", "r2")]:
        for seed in (41, 42, 43):
            key = f"{policy}_{seed}"
            f = out / (key + ".jsonl")
            if args.export:
                raw = args.root / "private" / part / f"credit_{seed}.json"
                rows = encode(json.loads(raw.read_text()))
                f.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
            rows = [json.loads(line) for line in f.read_text().splitlines()]
            starts = Counter(r[0] for r in rows if r[2] == 0)
            if len(starts) != 32 or set(starts.values()) != {8} or len({r[1] for r in rows}) != 256:
                raise ValueError("Expected 32 questions x 8 unique trajectories")
            stats[key] = audit(rows)
            print(key, stats[key]["decisions"], stats[key]["repeat"])
    (out / "report.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()

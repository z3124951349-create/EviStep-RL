import json
import unittest
from pathlib import Path

import numpy as np
import torch

from eval.credit_audit import advantages, audit, text_groups
from eval.pilot_eval import pilot_indices
from eval.pilot_report import read_arm
from eval.report import SPLITS, compare, holm, load_scores
from evistep.algorithm.controls import search_reward
from evistep.algorithm.ig_grpo import build_evidence_equivalence_groups, compute_ig_grpo_advantage


class ReleaseChecks(unittest.TestCase):
    def test_reward_interventions(self):
        self.assertEqual(search_reward("repeat", False, 0, 0), 0)
        self.assertEqual(search_reward("all", False, 0, 0), -0.06)
        self.assertEqual(search_reward("repeat", True, 2, 1), -0.06)
        self.assertEqual(search_reward("all", False, 2, 1), 0.04)
        self.assertEqual(search_reward("none", True, 0, 0), 0)
        with self.assertRaises(ValueError):
            search_reward("unknown", False, 2, 1)

    def test_horizon_control(self):
        obs = np.array(["evi:1,2", "evi:1,2", "evi:1,2,3", "evi:1,2"])
        q = np.array(["a", "a", "a", "b"])
        groups, frac = build_evidence_equivalence_groups(obs, q, stages=np.array([0, 1, 0, 0]))
        self.assertEqual(frac, 0.5)
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[3])

    def test_exact_match_and_text(self):
        obs = np.array(["evi:1,2", "evi:1,2,3"])
        q = np.array(["a", "a"])
        self.assertEqual(build_evidence_equivalence_groups(obs, q, 1.0)[1], 0)
        self.assertEqual(text_groups([("a", "abc"), ("a", "abc"), ("a", "xyz")]), ["text:0", "text:0", "text:1"])

    def test_duplicate_decision_rejected(self):
        with self.assertRaises(ValueError):
            compute_ig_grpo_advantage(
                torch.ones(2, 1),
                torch.ones(2, 1),
                np.array(["a", "a"]),
                np.array([0, 0]),
                np.array([0, 0]),
                np.array([1, 1]),
            )

    def test_credit_mask_and_singleton(self):
        r = torch.tensor([[1.0, 999.0], [0.0, 999.0]])
        m = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        a, _, _ = compute_ig_grpo_advantage(
            r, m, np.array(["evi:1", "evi:2"]), np.array([0, 0]), np.array([0, 1]), np.array([1, 1])
        )
        self.assertTrue(torch.allclose(a, torch.tensor([[0.707107, 0.0], [-0.707107, 0.0]]), atol=1e-5))

    def test_no_repeat_no_change(self):
        rows = [[1, i, 0, "answer", [1], 0, 0, 0, t, 4, "text:0"] for i, t in enumerate([0, 1])]
        self.assertTrue(np.array_equal(advantages(rows, "outcome")[0], advantages(rows, "repeat")[0]))

    def test_complete_pairs_and_new_split(self):
        a = load_scores(Path("runs/paired/R1.csv"), {})
        self.assertFalse(set(pilot_indices(SPLITS["hotpotqa"])) & a["hotpotqa"].keys())
        with self.assertRaises(ValueError):
            compare(a["hotpotqa"], {})
        b = load_scores(Path("runs/paired/R1S.csv"), {})
        t = compare(a["2wikimultihopqa"], b["2wikimultihopqa"])
        self.assertEqual((t["wins"], t["losses"]), (20, 0))
        self.assertAlmostEqual(t["p"], 2**-19)

    def test_heldout_pairing(self):
        arms = {name: read_arm(Path("runs/pilot"), name) for name in ("full", "shaping", "R1M", "R0M", "R3", "R2")}
        ids = set(pilot_indices(SPLITS["hotpotqa"]))
        for scores, totals in arms.values():
            self.assertEqual(set(scores), ids)
            self.assertEqual(totals["correct"], sum(x[0] for x in scores.values()))
        pair = compare(arms["shaping"][0], arms["full"][0])
        self.assertEqual((pair["wins"], pair["losses"]), (6, 5))

    def test_synthesis_only(self):
        ids = {}
        a = load_scores(Path("runs/paired/R1.csv"), ids)
        b = load_scores(Path("runs/paired/R1S.csv"), ids)
        for split in SPLITS:
            for i, row in a[split].items():
                other = b[split][i]
                self.assertEqual(row[2:4], other[2:4])
                if not other[4]:
                    self.assertEqual(row[0], other[0])

    def test_multiple_testing(self):
        rows = [{"p": p} for p in [0.05, 0.03, 0.0005]]
        holm(rows)
        self.assertEqual([x["holm"] for x in rows], [0.06, 0.06, 0.0015])

    def test_credit_replay(self):
        ref = json.loads(Path("runs/credit/report.json").read_text())
        for key, expected in ref.items():
            rows = [json.loads(line) for line in Path(f"runs/credit/{key}.jsonl").read_text().splitlines()]
            r = audit(rows)
            for rule, ref_stats in expected["rules"].items():
                for metric, v in ref_stats.items():
                    if metric.startswith("mean"):
                        self.assertAlmostEqual(v, r["rules"][rule][metric], places=5)
                    else:
                        self.assertEqual(v, r["rules"][rule][metric])


if __name__ == "__main__":
    unittest.main()

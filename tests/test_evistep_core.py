"""Unit tests for EviStep-RL core modules (MMR working memory, IG-GRPO, QA verifier, tool parser)."""

from __future__ import annotations

import os
import unittest

import numpy as np
import torch

from evistep.algorithm.ig_grpo import (
    build_evidence_equivalence_groups,
    compute_ig_grpo_advantage,
)
from evistep.flow.retrieval_fsm import salvage_tool_queries
from evistep.memory.mmr_folding import EvidenceWorkingMemory
from evistep.reward.qa_metrics import compute_score, evaluate_prediction


class TestEviStepCore(unittest.TestCase):
    def test_mmr_preserves_anchor_and_bridge_while_fifo_drops_bridge(self) -> None:
        question = "What year was the director of the film Inception born?"
        mem_fifo = EvidenceWorkingMemory(mode="fifo_truncate", max_chars=420, chunk_chars=180)
        mem_mmr = EvidenceWorkingMemory(mode="mmr_fold", max_chars=420, chunk_chars=180, protect_latest_k=1)

        hop1_hits = [
            (101, "Inception is a 2010 science fiction action film written and directed by Christopher Nolan."),
            (
                102,
                "Inception stars Leonardo DiCaprio as a professional thief who steals information by infiltrating.",
            ),
            (
                103,
                "The film Inception received critical acclaim for its screenplay, visual effects, and musical score.",
            ),
        ]
        hop2_hits = [
            (205, "Christopher Edward Nolan CBE was born on 30 July 1970 in Westminster, London, England."),
        ]

        for m in (mem_fifo, mem_mmr):
            m.ingest(question, question, hop1_hits, step_idx=0)
            stat = m.ingest(question, "Christopher Nolan birth year", hop2_hits, step_idx=1)
            self.assertEqual(stat["novel_docs"], 1)
            self.assertGreater(float(stat["marginal_gain"]), 0.0)

        fifo_text, fifo_ids = mem_fifo.format_memory(question, current_step=1)
        mmr_text, mmr_ids = mem_mmr.format_memory(question, current_step=1)

        # FIFO blows its 420-char budget on Hop-0 passages and truncates Hop-1 bridge passage 205!
        self.assertNotIn(205, fifo_ids)
        # MMR protects latest bridge passage 205 AND retains Hop-0 anchor passage 101!
        self.assertIn(205, mmr_ids)
        self.assertIn(101, mmr_ids)
        self.assertIn("1970", mmr_text)

    def test_duplicate_query_detection_and_zero_gain(self) -> None:
        q = "Which river flows through the capital of France?"
        mem = EvidenceWorkingMemory(mode="mmr_fold", max_chars=1000)
        s1 = mem.ingest(
            q, "capital of France", [(11, "Paris is the capital and most populous city of France.")], 1
        )
        self.assertFalse(bool(s1["duplicate_query"]))
        self.assertEqual(s1["novel_docs"], 1)

        s2 = mem.ingest(
            q, "the capital of France?", [(11, "Paris is the capital and most populous city of France.")], 2
        )
        self.assertTrue(bool(s2["duplicate_query"]))
        self.assertEqual(s2["novel_docs"], 0)

    def test_ig_grpo_evidence_equivalence_and_step_credit(self) -> None:
        # 3 trajectories for prompt 'p0', each with 2 steps (6 rows total):
        # Traj A: step 0 gets evi:10,20; step 1 (good bridge) -> final reward 1.0
        # Traj B: step 0 gets evi:10,20,30 (Jaccard 2/3 >= 0.5 with Traj A!); step 1 (dup -0.06) -> final reward 0.0
        # Traj C: step 0 gets evi:99 (unrelated singleton); step 1 -> final reward 1.0
        prompt_uids = np.array(["p0"] * 6, dtype=object)
        traj_uids = np.array(["tA", "tA", "tB", "tB", "tC", "tC"], dtype=object)
        step_indices = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        anchor_obs = np.array(
            ["evi:10,20", "evi:10,20,55", "evi:10,20,30", "evi:10,20,30", "evi:99", "evi:99,100"],
            dtype=object,
        )

        # Verify Traj A step 0 and Traj B step 0 merge into the same canonical evidence equivalence group
        groups, match_rate = build_evidence_equivalence_groups(anchor_obs, prompt_uids, jaccard_thresh=0.5)
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[4])
        self.assertGreater(match_rate, 0.3)

        rewards = torch.zeros((6, 4), dtype=torch.float32)
        mask = torch.ones((6, 4), dtype=torch.float32)
        rewards[0, -1] = 0.03  # tA step 0 positive gain
        rewards[1, -1] = 1.00  # tA step 1 correct answer
        rewards[2, -1] = -0.06  # tB step 0 duplicate/zero-gain
        rewards[3, -1] = 0.00  # tB step 1 wrong answer
        rewards[4, -1] = 0.00  # tC step 0 singleton
        rewards[5, -1] = 1.00  # tC step 1 correct answer

        adv, ret, diag = compute_ig_grpo_advantage(
            token_level_rewards=rewards,
            response_mask=mask,
            anchor_obs=anchor_obs,
            prompt_uids=prompt_uids,
            trajectory_uids=traj_uids,
            step_indices=step_indices,
            gamma=0.99,
            step_advantage_w=0.5,
        )
        self.assertEqual(adv.shape, (6, 4))
        # Traj A step 0 gets BOTH positive trajectory advantage AND positive local state-cluster advantage over Traj B!
        self.assertGreater(adv[0, 0].item(), adv[4, 0].item())
        self.assertLess(adv[2, 0].item(), 0.0)
        self.assertGreater(diag["evistep/evidence_cluster_match_rate"], 0.3)

    def test_qa_metrics_and_salvage_parser(self) -> None:
        res = evaluate_prediction("<analysis>ok</analysis><answer>The 1970s</answer>", ["1970s", "1970"])
        self.assertEqual(res["em"], 1.0)
        self.assertEqual(res["f1"], 1.0)

        os.environ["EVISTEP_REWARD_MODE"] = "hybrid_f1"
        train_sc = compute_score(
            "hotpotqa_distractor", "<answer>Christopher Edward Nolan</answer>", "Christopher Nolan"
        )
        val_sc = compute_score(
            "hotpotqa_distractor", "<answer>Christopher Edward Nolan</answer>", "Christopher Nolan", validate=True
        )
        self.assertEqual(train_sc["acc"], 0.0)
        self.assertGreater(train_sc["score"], 0.10)  # F1 shaping active in train
        self.assertEqual(val_sc["score"], 0.0)  # strict EM in validation
        os.environ.pop("EVISTEP_REWARD_MODE", None)

        salvaged = salvage_tool_queries(
            "<tool_call>{'name': 'search', 'arguments': {'query': 'Nolan birth',}}</tool_call>"
        )
        self.assertEqual(salvaged, ["Nolan birth"])


if __name__ == "__main__":
    unittest.main()

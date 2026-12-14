"""IG-GRPO: Canonical Evidence-Set & Marginal Information-Gain Step Credit Assignment.

Critic-free dual-level advantage estimator for Step-level MDP multi-turn agents:
  1. Trajectory-level group-normalized outcome advantage A_traj (over total shaped return),
  2. Step-level canonical evidence-state equivalence clustering: groups intermediate steps
     across the G parallel rollouts of a prompt whenever their working memories hold
     equivalent or overlapping retrieved document sets (Jaccard >= tau_evi), regardless
     of surface query phrasing differences,
  3. Step-to-go discounted return normalization within multi-member evidence clusters:
         A_{i,t} = A_i^{traj} + omega * A_{i,t}^{evi-cluster}
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch


def parse_evidence_signature(sig: Any) -> set[str]:
    """Parse `'evi:12,48,901'` into `{'12', '48', '901'}`. Returns empty set for non-evi strings."""
    if not isinstance(sig, str) or not sig.startswith("evi:"):
        return set()
    body = sig[4:].strip()
    if not body or body == "empty":
        return set()
    return {tok for tok in body.split(",") if tok}


def evidence_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def build_evidence_equivalence_groups(
    anchor_obs: np.ndarray,
    prompt_uids: np.ndarray,
    jaccard_thresh: float = 0.50,
    stages: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Cluster intermediate steps within each prompt group by canonical evidence-set overlap.

    Returns `(step_group_uids, non_singleton_fraction)` where `non_singleton_fraction` logs
    what proportion of steps successfully found >= 1 other row in the same cluster. This can include steps from one trajectory.
    """
    n = len(anchor_obs)
    if len(prompt_uids) != n or (stages is not None and len(stages) != n):
        raise ValueError("One group key required per observation")
    if not 0 < jaccard_thresh <= 1:
        raise ValueError("Jaccard threshold must be in (0,1]")
    step_group_uids = np.empty(n, dtype=object)
    non_singleton_steps = 0

    for p_uid in np.unique(prompt_uids):
        locs = np.where(prompt_uids == p_uid)[0]
        # Fast exact-signature buckets first, then greedy Jaccard merging for `evi:*` sets
        clusters: list[dict[str, Any]] = []
        for loc in locs:
            obs = anchor_obs[loc]
            evi_set = parse_evidence_signature(obs)
            placed = False
            for cl in clusters:
                if stages is not None and stages[loc] != stages[cl["locs"][0]]:
                    continue
                if obs == cl["raw"]:
                    cl["locs"].append(loc)
                    placed = True
                    break
                if cl["is_evi"] and (evi_set or cl["rep_set"]):
                    if evidence_jaccard(evi_set, cl["rep_set"]) >= jaccard_thresh:
                        cl["locs"].append(loc)
                        placed = True
                        break
            if not placed:
                clusters.append(
                    {
                        "raw": obs,
                        "is_evi": isinstance(obs, str) and obs.startswith("evi:"),
                        "rep_set": evi_set,
                        "locs": [loc],
                    }
                )

        for cid, cl in enumerate(clusters):
            g_id = (p_uid, cid)
            if len(cl["locs"]) > 1:
                non_singleton_steps += len(cl["locs"])
            for loc in cl["locs"]:
                step_group_uids[loc] = g_id

    frac = float(non_singleton_steps) / float(max(1, n))
    return step_group_uids, frac


def normalize_within_groups(
    scores: torch.Tensor,
    group_uids: np.ndarray,
    epsilon: float = 1e-6,
    norm_by_std: bool = True,
    singleton_zero: bool = True,
) -> torch.Tensor:
    buckets: dict[Any, list[torch.Tensor]] = defaultdict(list)
    for i in range(scores.shape[0]):
        buckets[group_uids[i]].append(scores[i])

    means: dict[Any, torch.Tensor] = {}
    stds: dict[Any, torch.Tensor] = {}
    for g, vals in buckets.items():
        if len(vals) == 1 and singleton_zero:
            means[g] = vals[0]
            stds[g] = scores.new_tensor(1.0)
        else:
            st = torch.stack(vals)
            means[g] = st.mean()
            stds[g] = st.std() if len(vals) > 1 else scores.new_tensor(1.0)

    out = torch.zeros_like(scores)
    for i in range(scores.shape[0]):
        g = group_uids[i]
        diff = scores[i] - means[g]
        out[i] = diff / (stds[g] + epsilon) if norm_by_std else diff
    return out


def compute_ig_grpo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.ndarray,
    prompt_uids: np.ndarray,
    trajectory_uids: np.ndarray,
    step_indices: np.ndarray,
    gamma: float = 0.99,
    step_advantage_w: float = 0.50,
    jaccard_thresh: float = 0.50,
    norm_by_std: bool = True,
    epsilon: float = 1e-6,
    match_horizon: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute IG-GRPO dual-level step advantages without a Critic network."""
    n = len(prompt_uids)
    if (
        not n
        or token_level_rewards.ndim != 2
        or response_mask.shape != token_level_rewards.shape
        or not all(len(x) == n for x in (anchor_obs, trajectory_uids, step_indices, token_level_rewards))
    ):
        raise ValueError("Expected one non-empty aligned row per decision")
    if min(step_indices) < 0 or len(set(zip(trajectory_uids, step_indices))) != n:
        raise ValueError("Invalid or duplicate (trajectory, step) keys")
    if len(set(zip(trajectory_uids, prompt_uids))) != len(set(trajectory_uids)):
        raise ValueError("Trajectory crosses prompt boundaries")
    device = token_level_rewards.device
    with torch.no_grad():
        step_rewards = (token_level_rewards * response_mask).sum(dim=-1)

        # 1. Discounted step-to-go return G_{i,t} = sum_{tau >= t} gamma^{tau - t} r_{i,tau}
        unique_traj, traj_inv_np = np.unique(trajectory_uids, return_inverse=True)
        num_traj = len(unique_traj)
        traj_inv = torch.as_tensor(traj_inv_np, dtype=torch.long, device=device)
        step_ids = torch.as_tensor(step_indices, dtype=torch.long, device=device)
        max_step = int(step_ids.max().item()) + 1 if step_rewards.numel() > 0 else 0

        rmap = torch.zeros((num_traj, max_step), dtype=step_rewards.dtype, device=device)
        present = torch.zeros((num_traj, max_step), dtype=torch.bool, device=device)
        rmap[traj_inv, step_ids] = step_rewards
        present[traj_inv, step_ids] = True

        gmap = torch.zeros_like(rmap)
        running = torch.zeros((num_traj,), dtype=step_rewards.dtype, device=device)
        for t in reversed(range(max_step)):
            has_t = present[:, t]
            running = torch.where(has_t, rmap[:, t] + gamma * running, running)
            gmap[:, t] = running
        step_to_go = gmap[traj_inv, step_ids]

        # 2. Trajectory-level outcome advantage across the G rollouts of each prompt
        traj_totals = rmap.sum(dim=-1)
        traj_prompt_uids = np.empty(num_traj, dtype=object)
        for row_idx, t_idx in enumerate(traj_inv_np):
            traj_prompt_uids[t_idx] = prompt_uids[row_idx]

        traj_adv = normalize_within_groups(
            scores=traj_totals,
            group_uids=traj_prompt_uids,
            epsilon=epsilon,
            norm_by_std=norm_by_std,
            singleton_zero=True,
        )
        episode_adv = traj_adv[traj_inv]

        # 3. Canonical evidence-equivalence cluster advantage across sibling rollouts
        step_groups, cluster_match_rate = build_evidence_equivalence_groups(
            anchor_obs=anchor_obs,
            prompt_uids=prompt_uids,
            jaccard_thresh=jaccard_thresh,
            stages=step_indices if match_horizon else None,
        )
        local_step_adv = normalize_within_groups(
            scores=step_to_go,
            group_uids=step_groups,
            epsilon=epsilon,
            norm_by_std=norm_by_std,
            singleton_zero=True,
        )

        combined = (episode_adv + step_advantage_w * local_step_adv).unsqueeze(-1) * response_mask
        diag = {
            "evistep/evidence_cluster_match_rate": cluster_match_rate,
            "evistep/step_reward_mean": float(step_rewards.mean().item()) if step_rewards.numel() else 0.0,
        }
        return combined, combined, diag

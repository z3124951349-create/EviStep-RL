"""Disposable verl 0.11+ patcher for EviStep-RL (`vendor_legacy` and `vendor_fp32`).

Applies three clean, isolated adaptations to project-local copies of `verl` ONLY
(never modifies global site-packages):
  1. `vLLM 0.19.0` direct dense BF16 weight reload for `Qwen2ForCausalLM` and `Qwen3ForCausalLM`
     + isolated ZMQ IPC socket namespace (`ipc:///tmp/evistep-{uid}-`).
  2. Step-level MDP reward preservation & canonical evidence ID (`evi_doc_ids`) plumbing in
     `verl/trainer/ppo/v1/{agent_loop_tq.py, trainer_base.py, utils.py}` + `ig_grpo` registration.
  3. Optional `verl#9148` FP32 lazy non-unit temperature log-prob alignment (`--fp32`).
"""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def patch_vllm_019(verl_root: Path) -> None:
    assert version("vllm") == "0.19.0", f"Expected vllm 0.19.0, got {version('vllm')}"
    vllm_dir = verl_root / "verl" / "workers" / "rollout" / "vllm"
    mod = vllm_dir / "utils" / "vllm_utils.py"
    src = mod.read_text(encoding="utf-8")

    if "from vllm.model_executor.model_loader.reload import start_reload" in src:
        src = src.replace(
            "from vllm.model_executor.model_loader.reload import start_reload",
            "from vllm.model_executor.model_loader.reload import initialize_layerwise_reload as start_reload",
        )
        src = src.replace(
            "from vllm.model_executor.model_loader.reload import finish_reload",
            "from vllm.model_executor.model_loader.reload import finalize_layerwise_processing as finish_reload",
        )
        src = src.replace("finish_reload(model, model_config, self.device)", "finish_reload(model, model_config)")
        mod.write_text(src, encoding="utf-8")

    src = mod.read_text(encoding="utf-8")
    if "import initialize_layerwise_reload as start_reload" in src:
        begin = src.index(
            "            from vllm.model_executor.model_loader.reload import initialize_layerwise_reload"
        )
        end = src.index("        elif not is_quantized_model", begin)
        src = (
            src[:begin]
            + """            for model in self._iter_all_models():
                if type(model).__name__ not in ("Qwen2ForCausalLM", "Qwen3ForCausalLM") or is_quantized_model(self.model_runner.vllm_config):
                    raise RuntimeError(f"Direct adapter supports dense BF16 Qwen2/Qwen3, got {type(model).__name__}")
                if model.model.embed_tokens.weight.dtype != torch.bfloat16:
                    raise RuntimeError("Expected bf16 embeddings")
"""
            + src[end:]
        )
        begin = src.index(
            "                from vllm.model_executor.model_loader.reload import finalize_layerwise_processing"
        )
        end = src.index("                if is_quantized_model", begin)
        src = (
            src[:begin]
            + """                torch.cuda.synchronize()
"""
            + src[end:]
        )
        mod.write_text(src, encoding="utf-8")

    for f in (mod, vllm_dir / "vllm_rollout.py"):
        s = f.read_text(encoding="utf-8")
        if "ipc:///tmp/rl-colocate-zmq-" in s:
            s = s.replace("ipc:///tmp/rl-colocate-zmq-", "ipc:///tmp/evistep-{os.getuid()}-")
            if "import os\n" not in s:
                s = s.replace("import logging\n", "import logging\nimport os\n", 1)
            f.write_text(s, encoding="utf-8")


def patch_step_mdp_and_ig_grpo(verl_root: Path) -> None:
    # 1. Preserve intermediate step reward_score & store canonical evi_doc_ids tensor in AgentLoopWorkerTQ
    tq_file = verl_root / "verl" / "trainer" / "ppo" / "v1" / "agent_loop_tq.py"
    s = tq_file.read_text(encoding="utf-8")
    old_bcast = """        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]"""
    new_bcast = """        if final_output.reward_score is not None:
            preserve_step_rew = self.config.algorithm.adv_estimator == "ig_grpo"
            for output in outputs[:-1]:
                if not preserve_step_rew or output.reward_score is None:
                    output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]"""
    if old_bcast not in s and new_bcast not in s:
        raise ValueError("Unexpected upstream reward propagation. Check the pinned revision.")
    if old_bcast in s:
        s = s.replace(old_bcast, new_bcast, 1)

    old_field = '            field["multi_modal_inputs"] = multi_modal_inputs'
    new_field = """            field["multi_modal_inputs"] = multi_modal_inputs
            evi_ids = field.get("extra_fields", {}).get("evi_doc_ids")
            if evi_ids is not None:
                field["evi_doc_ids"] = torch.tensor(evi_ids, dtype=torch.int64)"""
    if 'field["evi_doc_ids"]' not in s:
        assert old_field in s, "Could not locate multi_modal_inputs assignment in agent_loop_tq.py"
        s = s.replace(old_field, new_field, 1)
    tq_file.write_text(s, encoding="utf-8")

    # 2. Fetch optional `evi_doc_ids` in TrainerBase._compute_advantage
    tb_file = verl_root / "verl" / "trainer" / "ppo" / "v1" / "trainer_base.py"
    tb = tb_file.read_text(encoding="utf-8")
    old_sel = '        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob"]'
    new_sel = """        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob"]
        if self.config.algorithm.adv_estimator == "ig_grpo":
            fields.append("evi_doc_ids")"""
    if 'fields.append("evi_doc_ids")' not in tb:
        assert old_sel in tb, "Could not locate _compute_advantage fields in trainer_base.py"
        tb = tb.replace(old_sel, new_sel, 1)
    tb_file.write_text(tb, encoding="utf-8")

    # 3. Register `"ig_grpo"` in AdvantageEstimator enum & config validation + multi-trajectory utils
    ca_file = verl_root / "verl" / "trainer" / "ppo" / "core_algos.py"
    ca = ca_file.read_text(encoding="utf-8")
    if 'IG_GRPO = "ig_grpo"' not in ca:
        ca = ca.replace('    GRPO = "grpo"\n', '    GRPO = "grpo"\n    IG_GRPO = "ig_grpo"\n', 1)
        ca_file.write_text(ca, encoding="utf-8")

    ut_file = verl_root / "verl" / "trainer" / "ppo" / "v1" / "utils.py"
    ut = ut_file.read_text(encoding="utf-8")
    ig_hook = """    if str(adv_estimator) == "ig_grpo" or getattr(adv_estimator, "value", None) == "ig_grpo":
        from evistep.algorithm.ig_grpo import compute_ig_grpo_advantage
        from evistep.algorithm.controls import CONTROLS
        import os
        import numpy as np
        rule = CONTROLS[os.getenv("EVISTEP_CONTROL", "full")]
        prompt_uids, traj_uids, step_idxs, anchors = [], [], [], []
        evi_mat = data.batch.get("evi_doc_ids")
        for i, key in enumerate(batch_keys):
            parsed = tq_schema.parse_trajectory_key(key)
            assert parsed is not None, f"Unexpected key format: {key}"
            p_uid, sess_id, s_idx = parsed
            prompt_uids.append(p_uid)
            traj_uids.append(tq_schema.session_key(p_uid, sess_id))
            step_idxs.append(int(s_idx))
            if evi_mat is not None:
                valid_ids = [str(int(x)) for x in evi_mat[i].tolist() if int(x) >= 0]
                anchors.append("evi:" + (",".join(valid_ids) if valid_ids else "empty"))
            else:
                raise ValueError("Missing evidence IDs in the training batch")
        adv, ret, _ = compute_ig_grpo_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            anchor_obs=np.array(anchors, dtype=object),
            prompt_uids=np.array(prompt_uids, dtype=object),
            trajectory_uids=np.array(traj_uids, dtype=object),
            step_indices=np.array(step_idxs, dtype=np.int64),
            gamma=float(gamma),
            step_advantage_w=rule.weight,
            jaccard_thresh=1.0 if rule.grouping == "exact" else 0.50,
            match_horizon=rule.grouping == "horizon",
            norm_by_std=bool(norm_adv_by_std_in_grpo),
        )
        data.batch["advantages"] = adv
        data.batch["returns"] = ret
        return data
"""
    if "compute_ig_grpo_advantage" not in ut:
        target = "    if adv_estimator != core_algos.AdvantageEstimator.GRPO:"
        assert target in ut, "Could not locate GRPO check in v1/utils.py"
        ut = ut.replace(target, ig_hook + "\n" + target, 1)
        ut_file.write_text(ut, encoding="utf-8")


def main() -> None:
    folder = Path(sys.argv[1]).resolve()
    if not (folder / "verl/trainer/ppo/v1").is_dir():
        raise ValueError("Expected an unpacked checkout of the pinned verl revision")
    apply_fp32 = "--fp32" in sys.argv[2:]
    patch_vllm_019(folder)
    patch_step_mdp_and_ig_grpo(folder)
    if apply_fp32:
        patch_file = Path(__file__).resolve().parent / "temperature_fp32.patch"
        impl_file = folder / "verl" / "workers" / "engine" / "fsdp" / "transformer_impl.py"
        if "def _use_sampler_logprob_path" not in impl_file.read_text(encoding="utf-8"):
            subprocess.run(
                ["git", "apply", "--ignore-space-change", str(patch_file)],
                cwd=str(folder),
                check=True,
            )
        assert "def _use_sampler_logprob_path" in impl_file.read_text(encoding="utf-8")
    print(f"[patch_verl] Ready: {folder.name} (fp32={apply_fp32})")


if __name__ == "__main__":
    main()

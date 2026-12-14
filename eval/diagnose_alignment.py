"""Step-0 Rollout-vs-Trainer Log-Probability Alignment Diagnostic on Multi-Hop Retrieval Prompts.

Samples real multi-hop tool-calling completions from vLLM (`processed_logprobs`) on Qwen3-4B/8B
at T=1.0 and T=0.7, then measures exact token-level log-probability discrepancy against:
  1. `legacy`: upstream verl BF16 temperature pre-scaling (`_scale_logits_by_temperature`),
  2. `bf16_div_fp32_softmax`: BF16 temperature division followed by FP32 `log_softmax`,
  3. `fp32_sampler` (`verl#9148`): FP32 temperature scaling matching vLLM's sampler kernel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.evaluate_multihop import load_eval_rows, tokenize_chat
from evistep.flow.prompts import (
    EVISTEP_SYSTEM_PROMPT,
    EVISTEP_USER_PROMPT,
)
from evistep.memory.mmr_folding import EvidenceWorkingMemory
from evistep.tools.faiss_retriever import LocalFAISSRetriever


def run_sample(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    retriever = LocalFAISSRetriever(args.corpus_dir, args.bge_model, device="cpu", top_k=5)
    rows = load_eval_rows(Path(args.hotpot), limit=16, seed=2026)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    prompt_ids_list: list[list[int]] = []
    for r in rows:
        q = r["question"]
        hits = retriever.batch_search([q])[0]
        mem = EvidenceWorkingMemory(mode="mmr_fold", max_chars=4200)
        mem.ingest(q, q, hits, step_idx=0)
        p_block, _ = mem.format_memory(q, current_step=1)
        u_txt = EVISTEP_USER_PROMPT.format(
            user_query=q,
            history_actions=f"[Search] {q}",
            passage_list=p_block,
            tool_feedback="None",
        )
        msgs = [
            {"role": "system", "content": EVISTEP_SYSTEM_PROMPT},
            {"role": "user", "content": u_txt},
        ]
        pids = tokenize_chat(tokenizer, msgs, synthesis_only=False, enable_thinking=False)
        prompt_ids_list.append(pids[:4096])

    llm = LLM(
        model=args.model,
        max_model_len=4608,
        max_num_seqs=16,
        gpu_memory_utilization=0.45,
        enforce_eager=True,
        dtype="bfloat16",
        generation_config="vllm",
        logprobs_mode="processed_logprobs",
    )
    reqs = [{"prompt_token_ids": pids} for pids in prompt_ids_list]

    with (out_dir / "step0_rollouts.jsonl").open("w", encoding="utf-8") as f:
        for temp in (1.0, 0.7):
            sp = SamplingParams(temperature=temp, top_p=1.0, top_k=-1, logprobs=0, max_tokens=160, seed=42)
            for idx, res in enumerate(llm.generate(reqs, sp, use_tqdm=False)):
                o = res.outputs[0]
                lps = [v[t].logprob for t, v in zip(o.token_ids, o.logprobs, strict=True)]
                f.write(
                    json.dumps(
                        {
                            "idx": idx,
                            "temp": temp,
                            "prompt_ids": list(res.prompt_token_ids),
                            "token_ids": list(o.token_ids),
                            "rollout_logps": lps,
                        }
                    )
                    + "\n"
                )


def run_measure(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM
    from verl.utils.tensor.torch_functional import logprobs_from_logits
    from verl.workers.engine.fsdp.transformer_impl import _scale_logits_by_temperature

    out_dir = Path(args.out_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
    )
    model.eval()

    buckets: dict[tuple[float, str], list[torch.Tensor]] = {}
    with torch.inference_mode():
        for line in (out_dir / "step0_rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            x = torch.tensor(row["prompt_ids"] + row["token_ids"], device="cuda", dtype=torch.long).view(1, -1)
            y = x[0, len(row["prompt_ids"]) :]
            if y.numel() == 0:
                continue
            temp_val = float(row["temp"])
            t_vec = torch.full((len(y),), temp_val, dtype=torch.float32, device="cuda")
            logits = model(x[:, :-1], use_cache=False, logits_to_keep=len(y)).logits[0].to(torch.bfloat16)
            lp_vllm = torch.tensor(row["rollout_logps"], device="cuda", dtype=torch.float32)

            scaled_bf16 = _scale_logits_by_temperature(
                logits, t_vec[:, None], is_unit_temperature=(temp_val == 1.0)
            )
            lp_legacy = logprobs_from_logits(scaled_bf16, y).float()
            lp_bf16_fp32sm = torch.log_softmax(scaled_bf16.float(), dim=-1).gather(-1, y[:, None]).flatten()
            lp_fp32_sampler = (
                logprobs_from_logits(logits, y, batch_invariant=True, temperature=t_vec).float()
                if temp_val != 1.0
                else lp_legacy
            )

            for name, pred in (
                ("legacy_bf16", lp_legacy),
                ("bf16_div_fp32_softmax", lp_bf16_fp32sm),
                ("fp32_sampler_aligned", lp_fp32_sampler),
            ):
                buckets.setdefault((temp_val, name), []).append((pred - lp_vllm).cpu())

    report = []
    for (temp_val, name), diffs in buckets.items():
        d = torch.cat(diffs).float()
        ratio = d.exp()
        report.append(
            {
                "temperature": temp_val,
                "path": name,
                "tokens": int(d.numel()),
                "mae": round(d.abs().mean().item(), 6),
                "p99_abs_err": round(d.abs().quantile(0.99).item(), 6),
                "out_of_clip_20pct": round(((ratio < 0.8) | (ratio > 1.2)).float().mean().item(), 6),
            }
        )
    print(json.dumps(report, indent=2), flush=True)
    (out_dir / "step0_alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "measure"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus-dir", default="")
    ap.add_argument("--bge-model", default="")
    ap.add_argument("--hotpot", default="")
    ap.add_argument("--out-dir", default="runs/diag")
    args = ap.parse_args()
    if args.stage == "sample":
        run_sample(args)
    else:
        run_measure(args)


if __name__ == "__main__":
    main()

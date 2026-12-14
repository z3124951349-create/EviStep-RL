"""Standalone batched multi-hop QA evaluator on vLLM across HotpotQA, 2WikiMultiHopQA, and MuSiQue.

Evaluates frozen checkpoints using configurable retrieval and greedy decoding by default,
reporting Exact Match (EM), Token-F1, mean prompt tokens/step, search calls, duplicate query rate,
and SHA-256 provenance for reproducible comparison across R0..R4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from evistep.flow.prompts import (
    EVISTEP_SYNTHESIS_PROMPT,
    EVISTEP_SYSTEM_PROMPT,
    EVISTEP_TOOL_SCHEMAS,
    EVISTEP_USER_PROMPT,
)
from evistep.flow.retrieval_fsm import format_history_actions, salvage_tool_queries
from evistep.memory.mmr_folding import EvidenceWorkingMemory
from evistep.reward.qa_metrics import evaluate_prediction
from evistep.tools.faiss_retriever import LocalFAISSRetriever


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_user_question(prompt_col: Any) -> str:
    if isinstance(prompt_col, str):
        return prompt_col
    if hasattr(prompt_col, "tolist"):
        prompt_col = prompt_col.tolist()
    if isinstance(prompt_col, (list, tuple)):
        for m in reversed(prompt_col):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content", ""))
        if prompt_col and isinstance(prompt_col[0], dict):
            return str(prompt_col[0].get("content", ""))
    return str(prompt_col)


def load_eval_rows(parquet_path: Path, limit: int | None = None, seed: int = 2026) -> list[dict[str, Any]]:
    table = pq.read_table(parquet_path)
    cols = table.to_pydict()
    n = len(cols["prompt"])
    indices = list(range(n))
    if limit is not None and 0 < limit < n:
        # Deterministic random subsample when limit < n
        import random

        rng = random.Random(seed)
        indices = sorted(rng.sample(indices, limit))

    rows: list[dict[str, Any]] = []
    for idx in indices:
        rm = cols["reward_model"][idx] or {}
        extra = cols.get("extra_info", [None] * n)[idx]
        ds = cols.get("data_source", ["hotpotqa_distractor"] * n)[idx]
        rows.append(
            {
                "row_idx": int(idx),
                "data_source": str(ds),
                "question": extract_user_question(cols["prompt"][idx]),
                "ground_truth": rm.get("ground_truth", ""),
                "extra_info": extra if isinstance(extra, dict) else None,
            }
        )
    return rows


def tokenize_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    synthesis_only: bool,
    enable_thinking: bool = False,
) -> list[int]:
    tools_arg = None if synthesis_only else EVISTEP_TOOL_SCHEMAS
    kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
    try:
        ids = tokenizer.apply_chat_template(
            messages, tools=tools_arg, add_generation_prompt=True, tokenize=True, **kwargs
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(messages, tools=tools_arg, add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def build_prompt_ids(
    tokenizer: Any,
    question: str,
    mem: EvidenceWorkingMemory,
    history_actions: list[str],
    feedback: str,
    current_step: int,
    max_prompt_tokens: int,
    max_memory_chars: int,
    synthesis_only: bool = False,
    enable_thinking: bool = False,
    trace: list | None = None,
) -> list[int]:
    budget = max_memory_chars
    min_chars = 400
    last_ids: list[int] = []
    while True:
        p_block, active_ids = mem.format_memory(question, current_step, max_chars=budget)
        if synthesis_only:
            u_txt = EVISTEP_SYNTHESIS_PROMPT.format(
                user_query=question,
                history_actions=format_history_actions(history_actions),
                passage_list=p_block,
            )
        else:
            fb = feedback.strip() if feedback.strip() else "None"
            u_txt = EVISTEP_USER_PROMPT.format(
                user_query=question,
                history_actions=format_history_actions(history_actions),
                passage_list=p_block,
                tool_feedback=fb,
            )
        msgs = [
            {"role": "system", "content": EVISTEP_SYSTEM_PROMPT},
            {"role": "user", "content": u_txt},
        ]
        last_ids = tokenize_chat(tokenizer, msgs, synthesis_only=synthesis_only, enable_thinking=enable_thinking)
        if len(last_ids) <= max_prompt_tokens or budget <= min_chars:
            break
        budget = max(min_chars, int(budget * 0.72))
    if trace is not None:
        if len(last_ids) > max_prompt_tokens:
            raise ValueError("Cannot assign evidence to a truncated prompt")
        trace.append(
            dict(
                ids=active_ids[:6],
                text=p_block,
                dup=False,
                novel=0,
                gain=0.0,
                action="synthesis" if synthesis_only else "answer",
                prompt=last_ids,
            )
        )
    return last_ids[:max_prompt_tokens]


def evaluate_split(
    llm: LLM,
    tokenizer: Any,
    retriever: LocalFAISSRetriever,
    rows: list[dict[str, Any]],
    *,
    memory_mode: str,
    protocol_mode: str,
    max_steps: int = 5,
    max_prompt_tokens: int = 8192,
    max_response_tokens: int = 1024,
    max_memory_chars: int = 4200,
    enable_thinking: bool = False,
    trace_seed: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_start = time.monotonic()
    n = len(rows)
    states: list[dict[str, Any]] = []
    chunk_c = 1200 if memory_mode == "fifo_truncate" else 800
    for r in rows:
        states.append(
            {
                "row": r,
                "mem": EvidenceWorkingMemory(mode=memory_mode, max_chars=max_memory_chars, chunk_chars=chunk_c),
                "history": [],
                "feedback": [],
                "done": False,
                "final_text": "",
                "prompt_toks": [],
                "dup_queries": 0,
                "zero_gain": 0,
                "parse_repairs": 0,
                "synthesized": 0,
                "out_tokens": 0,
                "trace": [] if trace_seed is not None else None,
            }
        )

    # Initial forced search (batched across all questions in one GPU/CPU BGE pass!)
    init_queries = [s["row"]["question"] for s in states]
    for start in range(0, n, 128):
        batch_q = init_queries[start : start + 128]
        hits_list = retriever.batch_search(batch_q)
        for st, q, hits in zip(states[start : start + 128], batch_q, hits_list, strict=True):
            st["mem"].ingest(q, q, hits, step_idx=0)
            st["history"].append(q)

    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=max_response_tokens)

    def generate(batch, requests, turn):
        if trace_seed is None:
            return llm.generate(requests, sampling_params, use_tqdm=False)
        options = [
            SamplingParams(
                temperature=0.7,
                top_p=1.0,
                top_k=-1,
                max_tokens=max_response_tokens,
                seed=trace_seed * 1_000_000 + s["index"] * 100 + turn,
            )
            for s in batch
        ]
        outputs = llm.generate(requests, options, use_tqdm=False)
        for s, out in zip(batch, outputs, strict=True):
            s["trace"][-1]["response"] = list(out.outputs[0].token_ids)
        return outputs

    for idx, state in enumerate(states):
        state["index"] = idx
    for step_idx in range(1, max_steps + 1):
        active = [s for s in states if not s["done"]]
        if not active:
            break

        reqs = []
        for s in active:
            fb = "\n".join(s["feedback"][-2:]) if s["feedback"] else ""
            pids = build_prompt_ids(
                tokenizer,
                s["row"]["question"],
                s["mem"],
                s["history"],
                fb,
                current_step=step_idx,
                max_prompt_tokens=max_prompt_tokens,
                max_memory_chars=max_memory_chars,
                synthesis_only=False,
                enable_thinking=enable_thinking,
                trace=s["trace"],
            )
            s["prompt_toks"].append(len(pids))
            reqs.append({"prompt_token_ids": pids})

        vllm_outs = generate(active, reqs, step_idx)

        pending_search_states: list[tuple[dict[str, Any], list[str]]] = []
        for s, out in zip(active, vllm_outs, strict=True):
            s["out_tokens"] += len(out.outputs[0].token_ids)
            text = out.outputs[0].text
            queries = salvage_tool_queries(text)[:4]
            broken = (not queries) and ("<tool_call>" in text)

            if broken and protocol_mode == "recovery_fsm" and step_idx < max_steps:
                s["feedback"].append(
                    'Malformed <tool_call> JSON. Emit strict JSON: {"name": "search", "arguments": {"query": "..."}} '
                    "or output <answer>...</answer>."
                )
                if s["trace"] is not None:
                    s["trace"][-1]["action"] = "repair"
                s["parse_repairs"] += 1
                continue

            if not queries:
                s["final_text"] = text
                s["done"] = True
                continue

            pending_search_states.append((s, queries))

        # Batch all search queries across all active episodes in one vectorized FAISS call!
        flat_queries: list[str] = []
        owners: list[tuple[dict[str, Any], str]] = []
        for s, qs in pending_search_states:
            for q in qs:
                flat_queries.append(q)
                owners.append((s, q))

        if flat_queries:
            all_hits: list[list[tuple[int, str]]] = []
            for start in range(0, len(flat_queries), 128):
                all_hits.extend(retriever.batch_search(flat_queries[start : start + 128]))

            per_state_novel: dict[int, int] = {}
            for (s, q), hits in zip(owners, all_hits, strict=True):
                stat = s["mem"].ingest(s["row"]["question"], q, hits, step_idx=step_idx)
                s["history"].append(q)
                if s["trace"] is not None:
                    turn = s["trace"][-1]
                    turn["action"] = "search"
                    turn["dup"] |= bool(stat["duplicate_query"])
                    turn["gain"] += float(stat["marginal_gain"])
                    turn["novel"] += int(stat["novel_docs"])
                sid = id(s)
                per_state_novel[sid] = per_state_novel.get(sid, 0) + int(stat["novel_docs"])
                if stat["duplicate_query"]:
                    s["dup_queries"] += 1

            for s, _ in pending_search_states:
                if per_state_novel.get(id(s), 0) == 0:
                    s["zero_gain"] += 1

    # Bounded-horizon synthesis pass for unfinished episodes under `recovery_fsm`
    unfinished = [s for s in states if not s["done"]]
    if unfinished and protocol_mode in {"recovery_fsm", "synthesis_only"}:
        reqs = []
        for s in unfinished:
            s["synthesized"] = 1
            pids = build_prompt_ids(
                tokenizer,
                s["row"]["question"],
                s["mem"],
                s["history"],
                "",
                current_step=max_steps + 1,
                max_prompt_tokens=max_prompt_tokens,
                max_memory_chars=max_memory_chars,
                synthesis_only=True,
                enable_thinking=enable_thinking,
                trace=s["trace"],
            )
            s["prompt_toks"].append(len(pids))
            reqs.append({"prompt_token_ids": pids})
        vllm_outs = generate(unfinished, reqs, max_steps + 1)
        for s, out in zip(unfinished, vllm_outs, strict=True):
            s["out_tokens"] += len(out.outputs[0].token_ids)
            s["final_text"] = out.outputs[0].text
            s["done"] = True

    records: list[dict[str, Any]] = []
    em_sum = 0.0
    f1_sum = 0.0
    ptok_sum = 0.0
    steps_sum = 0.0
    dup_sum = 0
    zgain_sum = 0
    total_user_searches = 0

    for s in states:
        ev = evaluate_prediction(s["final_text"], s["row"]["ground_truth"], s["row"]["extra_info"])
        em_sum += ev["em"]
        f1_sum += ev["f1"]
        mean_pt = sum(s["prompt_toks"]) / float(max(1, len(s["prompt_toks"])))
        ptok_sum += mean_pt
        user_searches = max(0, len(s["history"]) - 1)
        total_user_searches += user_searches
        steps_sum += len(s["history"])
        dup_sum += s["dup_queries"]
        zgain_sum += s["zero_gain"]
        records.append(
            {
                **({"trace": s["trace"]} if s["trace"] is not None else {}),
                "row_idx": s["row"]["row_idx"],
                "em": ev["em"],
                "f1": ev["f1"],
                "pred": ev["pred"],
                "has_tag": ev["has_tag"],
                "search_calls": len(s["history"]),
                "dup_queries": s["dup_queries"],
                "zero_gain_steps": s["zero_gain"],
                "mean_prompt_tokens": round(mean_pt, 1),
                "synthesized": s["synthesized"],
                "prompt_tokens": sum(s["prompt_toks"]),
                "generated_tokens": s["out_tokens"],
                "parse_repairs": s["parse_repairs"],
            }
        )

    em_mean = em_sum / max(1, n)
    se = (em_mean * (1.0 - em_mean) / max(1, n)) ** 0.5
    summary = {
        "n": n,
        "em": round(em_mean, 5),
        "em_se": round(se, 5),
        "f1": round(f1_sum / max(1, n), 5),
        "mean_prompt_tokens": round(ptok_sum / max(1, n), 1),
        "mean_search_calls": round(steps_sum / max(1, n), 3),
        "duplicate_query_rate": round(dup_sum / float(max(1, total_user_searches)), 5),
        "zero_gain_step_rate": round(zgain_sum / float(max(1, total_user_searches)), 5),
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    return summary, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--bge-model", required=True)
    ap.add_argument("--bge-device", default="cuda:0")
    ap.add_argument("--hotpot", required=True)
    ap.add_argument("--wiki2", required=True)
    ap.add_argument("--musique", required=True)
    ap.add_argument("--limit", type=int, default=500, help="Questions per benchmark (0 = all)")
    ap.add_argument("--memory-mode", choices=["fifo_truncate", "sliding_window", "mmr_fold"], default="mmr_fold")
    ap.add_argument(
        "--protocol-mode", choices=["vanilla", "recovery_fsm", "synthesis_only"], default="recovery_fsm"
    )
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--max-prompt-tokens", type=int, default=3072)
    ap.add_argument("--max-memory-chars", type=int, default=3600)
    ap.add_argument("--gpu-mem", type=float, default=0.62)
    ap.add_argument("--out-dir", default="runs/eval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=max(4096, args.max_prompt_tokens + 1024),
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=True,
    )
    retriever = LocalFAISSRetriever(
        corpus_dir=args.corpus_dir,
        model_path=args.bge_model,
        device=args.bge_device,
        top_k=5,
    )

    lim = None if args.limit <= 0 else args.limit
    benchmarks = [
        ("hotpotqa", Path(args.hotpot)),
        ("2wikimultihopqa", Path(args.wiki2)),
        ("musique", Path(args.musique)),
    ]

    arm_result: dict[str, Any] = {
        "arm": args.arm,
        "model": args.model,
        "memory_mode": args.memory_mode,
        "protocol_mode": args.protocol_mode,
        "max_steps": args.max_steps,
        "limit": lim,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_memory_chars": args.max_memory_chars,
        "sample_seed": 2026,
        "benchmarks": {},
    }
    all_preds: dict[str, list[dict[str, Any]]] = {}

    for bname, bpath in benchmarks:
        rows = load_eval_rows(bpath, limit=lim, seed=2026)
        print(f"[Eval {args.arm}] {bname} (n={len(rows)}) ...", flush=True)
        summary, recs = evaluate_split(
            llm,
            tokenizer,
            retriever,
            rows,
            memory_mode=args.memory_mode,
            protocol_mode=args.protocol_mode,
            max_steps=args.max_steps,
            max_prompt_tokens=args.max_prompt_tokens,
            max_memory_chars=args.max_memory_chars,
        )
        summary["sha256_parquet"] = sha256_file(bpath)
        arm_result["benchmarks"][bname] = summary
        all_preds[bname] = recs
        print(
            f"  -> {bname}: EM={summary['em'] * 100:.2f}% | F1={summary['f1'] * 100:.2f}% | "
            f"PromptToks={summary['mean_prompt_tokens']} | DupRate={summary['duplicate_query_rate'] * 100:.2f}%",
            flush=True,
        )

    (out_dir / f"{args.arm}_summary.json").write_text(json.dumps(arm_result, indent=2), encoding="utf-8")
    (out_dir / f"{args.arm}_predictions.json").write_text(json.dumps(all_preds), encoding="utf-8")
    print(f"[Eval {args.arm}] Saved to {out_dir / f'{args.arm}_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

"""Predeclared holdout for the short local-advantage intervention."""

import argparse
import json
import random
from pathlib import Path

from eval.report import ARMS


def pilot_indices(size):
    prior = set(random.Random(2026).sample(range(size), 400))
    return sorted(random.Random(7301).sample(sorted(set(range(size)) - prior), 400))


def main():
    from eval.evaluate_multihop import (
        LLM,
        AutoTokenizer,
        LocalFAISSRetriever,
        evaluate_split,
        load_eval_rows,
        sha256_file,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("rule", choices=("full", "shaping", "R0M", "R1M", "R2", "R3"))
    rule = ap.parse_args().rule
    path = Path("data/raw_ms/hotpotqa/validation.parquet")
    if sha256_file(path) != "b15bb7a1a63e59cd018adfb041972f2c4f353d17023b35c0c67827e8152ab5e0":
        raise ValueError("Unexpected validation file")
    data = load_eval_rows(path)
    rows = [data[i] for i in pilot_indices(len(data))]
    model = f"checkpoints/pilot_{rule}/global_step_6/actor/huggingface"
    if rule == "R0M":
        model = "artifacts/Qwen3-4B-Instruct-2507"
    elif rule in ("R1M", "R2", "R3"):
        run = ARMS["R1" if rule == "R1M" else rule]
        model = f"checkpoints/{run}/global_step_45/actor/huggingface"
    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.55, enforce_eager=True)
    retriever = LocalFAISSRetriever(
        corpus_dir="data/raw_ms/hotpotqa_corpus",
        model_path="artifacts/bge-large-en-v1.5",
        device="cuda:0",
        top_k=5,
    )
    metrics, records = evaluate_split(
        llm,
        tok,
        retriever,
        rows,
        memory_mode="mmr_fold",
        protocol_mode="recovery_fsm",
        max_prompt_tokens=3072,
        max_memory_chars=3600,
    )
    fields = [
        "row_idx",
        "em",
        "f1",
        "search_calls",
        "dup_queries",
        "synthesized",
        "generated_tokens",
        "prompt_tokens",
    ]
    public = [{k: float(x[k]) if k == "f1" else int(x[k]) for k in fields} for x in records]
    out = Path("runs/pilot")
    out.mkdir(parents=True, exist_ok=True)
    (out / (rule + ".csv")).write_text(
        ",".join(fields) + "\n" + "".join(",".join(map(str, r.values())) + "\n" for r in public)
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()

"""Sample matched, private train-only trajectories once for every credit rule."""

import argparse
import json
from pathlib import Path

from eval.evaluate_multihop import (
    LLM,
    AutoTokenizer,
    LocalFAISSRetriever,
    evaluate_split,
    load_eval_rows,
    sha256_file,
)


def main():
    src = Path("data/train_multihop.parquet")
    expected = json.loads(Path("data/split_manifest.json").read_text())["multihop_sha256"]
    if sha256_file(src) != expected:
        raise ValueError("Training file does not match split manifest")
    prompts = load_eval_rows(src, limit=32, seed=31415)
    rows = [row for row in prompts for _ in range(8)]
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", action="store_true")
    stress = ap.parse_args().r2
    model = (
        "checkpoints/R2_MMRFold_FSM_4B/global_step_45/actor/huggingface"
        if stress
        else "artifacts/Qwen3-4B-Instruct-2507"
    )
    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.55, enforce_eager=True)
    retriever = LocalFAISSRetriever(
        corpus_dir="data/raw_ms/hotpotqa_corpus",
        model_path="artifacts/bge-large-en-v1.5",
        device="cuda:0",
        top_k=5,
    )
    dest = Path("runs/private")
    if stress:
        dest = dest / "r2"
    dest.mkdir(exist_ok=True, parents=True)
    for seed in [41, 42, 43]:
        print("Sampling", seed, flush=True)
        summary, records = evaluate_split(
            llm,
            tok,
            retriever,
            rows,
            memory_mode="mmr_fold",
            protocol_mode="recovery_fsm",
            max_prompt_tokens=3072,
            max_memory_chars=3600,
            max_response_tokens=640,
            trace_seed=seed,
        )
        assert len(records) == 256 and all(x["trace"] and all(t["response"] for t in x["trace"]) for x in records)
        print(seed, summary, flush=True)
        (dest / f"credit_{seed}.json").write_text(json.dumps(records))


if __name__ == "__main__":
    main()

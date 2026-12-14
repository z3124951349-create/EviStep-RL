# Reproducing EviStep-RL

[Overview](README.md) · [中文说明](README_zh.md) · [Main report](runs/paired/report.json) · [Second sample](runs/pilot/report.json)

## 1. Audit without model access

Run commands from the repository root. The first three use Python 3.10+ and its standard library. They verify the published statistics given the scoring records. They cannot re-grade generated text. The optional CPU tests include replay of the step advantages.

```bash
python -m eval.report --check
python -m eval.pilot_report --check
python -m eval.plot_results
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

### Data contract

- `runs/paired/{arm}.csv` has three blocks. Each starts with `# dataset sha256` for the exact Parquet file, followed by `row_idx,em,f1,search_calls,dup_queries,synthesized,empty,prompt_tokens,generated_tokens`. Row indices are zero-based within the named validation file. A token count of −1 means it was unavailable. The counts distinguish an extra synthesis call from an empty extracted prediction.
- `runs/pilot/*.csv` includes headers. Six arms share 400 different HotpotQA indices. The two short runs and four frozen models answer distinct research questions. Files prefixed `train_` contain per-update metrics, including the total tokens recorded by verl.
- `runs/credit/*.jsonl` stores one decision per line in the order `[question_index, trajectory_id, turn, action, active_ids, duplicate, novel_count, gain, terminal_reward, response_length, text_group]`. The last field is a local cluster label. Raw text is needed to form new text groups. Each sampling seed has its own trajectory namespace.
- No user queries, raw benchmark passages, generated reasoning, weights, activation tensors, environment dumps or full logs are distributed. The numeric release contains public dataset row and passage references. Respect the source terms when obtaining those datasets.

### Sampling and inference

Main results use `random.Random(2026).sample(range(n), 400)` independently for HotpotQA (7,405 rows), 2WikiMultiHopQA (12,576) and MuSiQue (2,417). The [second sample](eval/pilot_eval.py) excludes the first 400 HotpotQA rows by ID, then draws 400 with seed 7301 from the sorted remainder. Both are validation samples. We use local normalized answer EM and token F1, without supporting-fact scoring. These scores should only be compared within this protocol.

The agent always performs one first lookup, then up to five decisions with up to four searches per decision. The search count includes the first lookup. Duplicate rate uses only subsequent searches as its denominator. A bounded synthesis pass may generate another answer without tools. It costs additional decoding. All three datasets use the same 509,308-passage HotpotQA corpus, BGE-large-en-v1.5 and FAISS top 5. This tests transfer with a fixed index and can restrict answer coverage on the other two datasets.

We cap the prompt at 3,072 tokens per turn and working memory at 3,600 characters. FIFO uses 1,200-character chunks. MMR uses 800-character chunks. The generation cap is 640 during training and 1,024 during greedy evaluation. Thinking mode is disabled. The budget per episode varies with action count. CPU retrieval embeddings during training and GPU embeddings in evaluation can give slightly different rankings.

### Statistical estimands

[Paired analysis](eval/report.py) matches questions by file fingerprint and index, rejects incomplete pairs, and compares binary EM. A win is an incorrect-to-correct change and a loss the reverse. For a fixed pair of models, resample 400 paired differences with replacement 4,000 times using seed 911. The implementation samples from the empirical counts of −1, 0 and +1, and reports order statistics 100 and 3,900. The exact two-sided McNemar test conditions on discordant questions.

Holm adjustments are separate for the 30 historical comparisons, 12 follow-up comparisons and three second-sample frozen comparisons. The pilot has one primary pair. These are exploratory families, with no correction across families. Intervals capture question sampling only. They omit training randomness, repeated model selection and potential overlap in facts across questions.

## 2. Rebuild the training environment

Use a separate Linux CUDA environment for training. Tested components include A100 80 GB, Python 3.13.9, PyTorch 2.10.0+cu128, vLLM 0.19.0, Transformers 5.8.1 and Ray 2.55.1. The [dependency list](requirements-overlay.txt) captures the main components of the experiment environment. It is not a full transitive lockfile. A clean installation can require platform-specific wheels.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-overlay.txt
git clone https://github.com/verl-project/verl.git vendor_source
git -C vendor_source cat-file -e 24385f9dea3c6a746e6e71cff1751fe0352348a7^{commit}
mkdir -p data/raw_ms artifacts logs runs
```

Obtain the [Agent-R1 data](https://huggingface.co/datasets/Melmaphother/Agent-R1-data) files and model snapshots before launching the offline wrapper. Use the source file names and directories below. Only these dataset files are required.

```text
data/raw_ms/
  hotpotqa/{train,validation,2wikimultihopqa_validation,musique_validation}.parquet
  hotpotqa_corpus/{hpqa_corpus.jsonl,index.bin}
artifacts/
  bge-large-en-v1.5/
  Qwen3-4B-Instruct-2507/
  Qwen3-8B/                 # for B8 and R4 plus the full checksum check
```

Model sources are [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [BGE](https://huggingface.co/BAAI/bge-large-en-v1.5). The manifest checks dataset and index bytes plus the three model configs, not model weights. Validation fingerprints must match even when using another mirror. The processed training file hash can depend on PyArrow version.

```bash
python scripts/prepare_train_split.py
sha256sum -c data/inputs.sha256
bash scripts/bootstrap_vendor.sh vendor_source
```

The bootstrap generates `vendor_legacy` and `vendor_fp32` once from [pinned verl](https://github.com/verl-project/verl/tree/24385f9dea3c6a746e6e71cff1751fe0352348a7). Both have the agent-loop and transfer-queue integration. Only the second receives the temperature patch. Validation during training is disabled. A small validation file is provided to satisfy trainer initialization. The original 90,447 training rows yield a shuffled pool of 72,475 medium/hard questions. The number of actual prompt slots is 720 per 45-update arm and 576 for the 36-update arm.

## 3. Train and evaluate

In the following commands set `ONE` and `TWO` to assigned physical GPU indices. The wrapper checks for idle GPUs twice, checks disk space and binds PCI-ordered ordinals. It cannot reserve GPUs against other users or replace a scheduler. Use a fresh checkout or new names for new runs to preserve results.

```bash
set -eo pipefail
ONE=0
TWO=0,1
q4=artifacts/Qwen3-4B-Instruct-2507
q8=artifacts/Qwen3-8B
run_arm() {
  bash scripts/on_gpu.sh "$1" bash scripts/train_arm.sh "$2" "$3" "$4" "$5" "$6" 2>&1 | tee "logs/train-$6.log"
}
run_arm "$TWO" R1 "$q4" 2 45 R1_VanillaStepGRPO_4B
run_arm "$TWO" R2 "$q4" 2 45 R2_MMRFold_FSM_4B
run_arm "$ONE" R3 "$q4" 1 45 R3_EviStep_IGGRPO_4B
run_arm "$TWO" R4 "$q8" 2 36 R4_EviStep_IGGRPO_8B
```

Use the final saved Hugging Face checkpoint. The main runs used FSDP full-parameter optimization, learning rate 1e-6, 16 questions × 8 trajectories per global update, temperature 0.7, no KL loss and no cold-start SFT stage in this project. R1 and R2 use terminal EM. The R3/R4 configuration changes multiple training variables, including the terminal reward, step rewards, advantage estimator, log-probability path and truncated importance sampling. The public code adds controls and explicit failure checks to the historical runner.

```bash
r1=checkpoints/R1_VanillaStepGRPO_4B/global_step_45/actor/huggingface
r2=checkpoints/R2_MMRFold_FSM_4B/global_step_45/actor/huggingface
r3=checkpoints/R3_EviStep_IGGRPO_4B/global_step_45/actor/huggingface
r4=checkpoints/R4_EviStep_IGGRPO_8B/global_step_36/actor/huggingface
score() { bash scripts/on_gpu.sh "$ONE" bash scripts/eval_protocol.sh "$@"; }
score R0_ReAct_4B "$q4" fifo_truncate vanilla
score R0_MMRFold_FSM_4B "$q4" mmr_fold recovery_fsm
score R1_VanillaStepGRPO_4B "$r1" fifo_truncate vanilla
score R1_Synth "$r1" fifo_truncate synthesis_only
score R1_Matched "$r1" mmr_fold recovery_fsm
score R2_MMRFold_FSM_4B "$r2" mmr_fold recovery_fsm
score R3_EviStep_IGGRPO_4B "$r3" mmr_fold recovery_fsm
score R0_ReAct_8B "$q8" fifo_truncate vanilla
score R4_EviStep_IGGRPO_8B "$r4" mmr_fold recovery_fsm
python -m eval.export_release --original . --followup . --output runs/live/paired
python -m eval.report --root runs/live/paired
```

The extra `R1_Synth` pass changes only the completion rule on unfinished trajectories. `R1_Matched` also changes memory ranking, chunk size and tool-call recovery. They share R1 weights. Raw outputs under `runs/eval` remain local. Re-running a stochastic training job can change behavior even with the same configuration.

## 4. Isolate credit assignment

[Controls](evistep/algorithm/controls.py) prefixed `C-` share the R3 setup. `C-outcome` uses only hybrid terminal reward, `C-repeat` adds a duplicate penalty, `C-shaping` uses all step rewards, `C-group` adds local advantages to outcome only, and `C-full` combines shaping and local advantages. `C-exact` and `C-horizon` vary only the matching rule relative to `C-full`. Historical R2 uses a different terminal reward and estimator path.

To reproduce the short intervention, use a separate checkout with the same model and data paths. The scripts write into `runs/pilot`. The descriptive 800-item table also reads `runs/paired`, so use the matching first-sample records when comparing fresh checkpoints. Each arm has six updates, four prompts × eight samples, no dataloader shuffle, one GPU and optimizer offload. This changes only the configured local coefficient from 0 to 0.5. Both runs start with the same ordered input pool. On-policy trajectories and total token counts may differ.

```bash
for rule in shaping full; do
  bash scripts/on_gpu.sh "$ONE" bash scripts/pilot.sh "$rule" 2>&1 | tee "logs/pilot_$rule.log"
  bash scripts/on_gpu.sh "$ONE" python -m eval.pilot_eval "$rule"
done
for rule in R0M R1M R2 R3; do
  bash scripts/on_gpu.sh "$ONE" python -m eval.pilot_eval "$rule"
done
python - <<'PY'
from pathlib import Path
from eval.export_release import export_training
for rule in ("shaping", "full"):
    export_training(Path(f"logs/pilot_{rule}.log"), Path("runs/pilot"), rule, 6)
PY
python -m eval.pilot_report
```

To replay the public decision records on CPU, run `python -m eval.credit_audit`. For fresh traces from the 4B initial model and R2, run the following in a scratch copy. Train-only questions are sampled with seed 31415. Sampling seeds 41, 42 and 43 repeat the same 32 prompts, with eight trajectories per question at temperature 0.7. The text proxy clusters displayed passage strings greedily by Python SequenceMatcher ratio ≥ 0.95. This tests sensitivity to grouping, without implementing a full external agent baseline.

```bash
bash scripts/on_gpu.sh "$ONE" python -m eval.sample_credit
bash scripts/on_gpu.sh "$ONE" python -m eval.sample_credit --r2
python -m eval.credit_audit --export
```

Optional numerical check on a small sampling and scoring diagnostic set, separate from the policy comparisons. At temperature 0.7, mean absolute log-probability error fell from 0.017321 to 0.014409 over 2,347 tokens. The 99th percentile grew from 0.269923 to 0.276289. The [measurement](runs/diag/step0_alignment.json) does not establish a downstream performance gain.

```bash
bash scripts/on_gpu.sh "$ONE" python -m eval.diagnose_alignment sample --model "$q4" --corpus-dir data/raw_ms/hotpotqa_corpus --bge-model artifacts/bge-large-en-v1.5 --hotpot data/raw_ms/hotpotqa/validation.parquet
PYTHONPATH="$PWD/vendor_fp32:$PWD" bash scripts/on_gpu.sh "$ONE" python -m eval.diagnose_alignment measure --model "$q4"
```

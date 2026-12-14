# EviStep-RL

**What did the search agent learn, and what did the inference loop fix?**

[中文解读](README_zh.md) · [Reproduce](REPRODUCING.md) · [Paired results](runs/paired/report.json) · [Held-out comparisons](runs/pilot/report.json) · [Credit replay](runs/credit/report.json)

A post-training study of multi-turn retrieval with Qwen3, [verl](https://github.com/verl-project/verl) and vLLM. A model can keep searching until the environment forces an answer. A stronger inference loop can also improve exact match with no parameter updates. We use frozen-checkpoint interventions, online training and paired evaluations to separate those effects.

**Main finding.** Across two disjoint HotpotQA validation samples, the 4B post-trained policy answered 437/800 questions correctly, up from 385/800 with the initial instruction model **under the same inference protocol**. A simpler GRPO checkpoint evaluated with that protocol reached 432/800 with fewer searches. The evidence supports a gain from post-training. The extra value of local credit remains uncertain.

```bash
# No model download, CUDA or third-party packages required
python -m eval.report --check
python -m eval.pilot_report --check
```

## 1. Freeze the weights and vary inference

![Frozen-checkpoint comparisons with paired uncertainty](assets/protocol.svg)

On 400 2WikiMultiHopQA questions, the gap between R1 and R3 is 36 net correct answers. Reuse the R1 checkpoint for the first two interventions.

| Comparison | What changes | EM | Wins / losses | Change in percentage points, 95% CI |
|---|---|---:|---:|---:|
| R1 → R1S | Add a final answer pass for unfinished episodes | 14.25 → 19.25 | 20 / 0 | +5.00 [3.00, 7.25] |
| R1S → R1M | MMR memory, chunk length and tool-call recovery | 19.25 → 20.50 | 28 / 23 | +1.25 [−2.25, 4.75] |
| R1M → R3 | Change the trained checkpoint, hold inference fixed | 20.50 → 23.25 | 35 / 24 | +2.75 [−1.00, 6.50] |

All 20 gains in the first row were previously empty answers. Across the three samples, R1 and R1S agree on search and duplicate counts for every question. Synthesis adds inference cost. The full inference change alone gives +6.25 points on 2Wiki (Holm-adjusted p = 0.0112). The last comparison changes several training choices together. This decomposition is specific to the order of interventions.

## 2. Detect a policy that will not stop

![Per-update training token volume and HotpotQA search behavior](assets/training.svg)

R2 and R3 use the same retrieval and recovery rules. On the first HotpotQA sample, R2 used **5.97** searches per question and needed the final synthesis pass on **397/400** episodes. R3 averaged **1.64** searches and used that pass on **14/400**. The fraction of duplicate follow-up searches fell from 67.9% to 21.9%. Average recorded training tokens per update fell from 858k to 264k. R1M averaged just 1.45 searches. The large reduction is specific to the looping R2 baseline.

### Main validation samples

Each column uses the same 400 questions for every arm. Values are answer EM percentages with local normalization. Searches and extra final passes refer to HotpotQA. All datasets use one HotpotQA index. Cross-dataset results therefore reflect retrieval coverage as well as reasoning.

| ID | Policy and inference | HotpotQA | 2Wiki | MuSiQue | Searches | Final passes |
|---|---|---:|---:|---:|---:|---:|
| R0 | Initial 4B · FIFO | 40.75 | 11.00 | 6.25 | 1.66 | disabled |
| R0M | Initial 4B · MMR + recovery | 46.25 | 18.50 | 9.50 | 1.48 | 15 |
| R1 | Terminal GRPO · FIFO | 48.25 | 14.25 | 8.50 | 1.66 | disabled |
| R1S | R1 weights · FIFO + synthesis | 49.00 | 19.25 | 9.00 | 1.66 | 34 |
| R1M | R1 weights · MMR + recovery | 51.75 | 20.50 | 10.75 | 1.45 | 12 |
| R2 | Terminal GRPO trained with MMR + recovery | 51.75 | 17.00 | 9.25 | 5.97 | 397 |
| R3 | Full 4B training · MMR + recovery | 53.75 | 23.25 | 11.00 | 1.64 | 14 |
| B8 | Initial 8B · FIFO | 31.25 | 8.75 | 3.25 | 1.17 | disabled |
| R4 | Full 8B training · MMR + recovery | 51.00 | 24.75 | 8.75 | 1.22 | 4 |

The first seven rows use Qwen3-4B-Instruct-2507. B8 and R4 use Qwen3-8B. R1–R3 each ran for 45 global updates, R4 for 36. Evaluation uses final checkpoints. R4 has a different model and budget, and B8 uses a different inference loop. These comparisons do not establish a scaling trend.

### Second HotpotQA sample

The [follow-up](runs/pilot/report.json) excludes all 400 original IDs before sampling another 400. Under identical inference settings, R0M scored 50.00%, R1M 56.25% and R3 55.50%. The R3 margin over R0M was positive in both samples (+30 and +22 answers). Against R1M it changed sign (+8 and −3). R2 scored 54.50% and still needed forced synthesis on 395/400 items. Total input and output tokens averaged 8,436 for R2, 2,056 for R3 and 1,868 for R1M. For a cost-sensitive deployment, R1M deserves a direct comparison at the target latency budget.

## 3. Test step-level credit

The [agent loop](evistep/flow/evistep_agent_loop.py) retrieves top-five passages with BGE and FAISS. [Memory selection](evistep/memory/mmr_folding.py) trades off relevance to the question and recent queries against redundant evidence. A [recovery protocol](evistep/flow/retrieval_fsm.py) handles malformed tool calls. The final pass asks for an answer without tools.

The [estimator](evistep/algorithm/ig_grpo.py) combines a normalized trajectory score with a local return-to-go advantage. It groups decisions within a prompt by comparing up to six active document IDs to the first matching representative at Jaccard ≥ 0.5. This greedy rule is order-dependent and can group two steps of one trajectory.

- Terminal reward is 0.8 EM + 0.2 token F1 for tagged answers and 0.5 EM otherwise.
- A duplicate search or a search finding no new documents costs 0.06. Positive reward uses a lexical relevance improvement proxy and is capped at 0.04. A repair step costs 0.05.
- Trajectory scores sum rewards without discounting. Local returns use γ = 0.99. Normalize each component within its own group, assign zero to singleton groups and add the local term with weight 0.5. Mask out non-response tokens.
- The full recipe also changes temperature scaling precision and adds token-level truncated importance sampling with cap 2. [Numerical diagnostics](runs/diag/step0_alignment.json) show a lower mean error and a slightly larger tail at temperature 0.7.

**Online control.** Two additional 4B runs changed only the local coefficient (0 versus 0.5) in a shortened training configuration. With six updates per run, 24 prompt slots and eight trajectories per prompt, the scores were 208/400 and 209/400. The paired change was +0.25 points [−1.50, 1.75], with six wins and five losses. This pilot checks the intervention at a small budget. One training run per condition cannot support a stable effect estimate.

**Frozen credit replay.** We sampled 1,536 trajectories across two policies, 32 training questions, eight rollouts and three sampling seeds. On R2, 2,671 of 4,595 decisions contained a repeated search. Restricting document groups to the same turn removed cross-turn matches, but fewer repeated decisions received negative advantage.

| Rule on the same R2 decisions | Repeats with negative advantage |
|---|---:|
| Hybrid terminal only | 297 |
| Shaping with no local advantage | 1,302 |
| Shaping + document overlap | 1,633 |
| Shaping + exact document set | 1,769 |
| Shaping + overlap at the same turn | 1,405 |
| Shaping + text-similarity proxy | 1,768 |

A negative advantage measures a training signal. It does not show that a new policy will search less or answer more accurately. [All eight rules](eval/credit_audit.py) can be replayed from the sanitized decision records.

## Scope and attribution

This repository contains an experimental extension of a pinned [verl revision](https://github.com/verl-project/verl/tree/24385f9dea3c6a746e6e71cff1751fe0352348a7). The local [overlay](evistep/alignment/patch_verl.py) includes step-reward propagation, evidence IDs and the estimator hook. The temperature patch is related to [verl #9148](https://github.com/verl-project/verl/pull/9148). No upstream acceptance is assumed.

Related work includes [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [GiGPO](https://arxiv.org/abs/2505.10978) and [IG-Search](https://arxiv.org/abs/2604.15148). The text control is a local approximation inspired by [GiGPO's grouping implementation](https://github.com/langfengQ/verl-agent/blob/master/gigpo/core_gigpo.py). These projects have not been benchmarked head-to-head here. Datasets and retrieval files come from [Agent-R1 data](https://huggingface.co/datasets/Melmaphother/Agent-R1-data).

The 10,800 main scores and 2,400 second-sample scores cover 1,600 distinct validation rows. Intervals resample questions conditional on fixed checkpoints. The next decisive test is a full-budget, multi-seed comparison against R1M and the shaping-only control at matched inference cost. See [reproduction details](REPRODUCING.md) for data fingerprints, statistical assumptions and commands.

Project code is distributed under [Apache-2.0](LICENSE). Models, datasets and upstream code retain their respective terms.

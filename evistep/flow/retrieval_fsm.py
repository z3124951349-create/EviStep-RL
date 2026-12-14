"""Bounded-Horizon Recovery & Working-Memory Multi-Hop Retrieval Agent Flow.

Supports controlled single-factor ablation across:
  - `memory_mode`: `'fifo_truncate'` | `'sliding_window'` | `'mmr_fold'`
  - `protocol_mode`: `'vanilla'` | `'recovery_fsm'`
  - `anchor_mode`: `'raw_text'` | `'canonical_evidence'`
  - `step_shaping`: `False` | `True`
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from typing import Any
from uuid import uuid4

from evistep.flow.prompts import (
    EVISTEP_SYNTHESIS_PROMPT,
    EVISTEP_SYSTEM_PROMPT,
    EVISTEP_TOOL_SCHEMAS,
    EVISTEP_USER_PROMPT,
)
from evistep.memory.mmr_folding import EvidenceWorkingMemory

logger = logging.getLogger(__name__)

_TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_VALID_SEARCH_NAMES = frozenset({"search", "local_search", "wikipedia_search"})


def _parse_dict_loose(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if not s:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    fixed = re.sub(r",\s*([}\]])", r"\1", s)
    if fixed != s:
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(fixed)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def salvage_tool_queries(text: str) -> list[str]:
    """Recover valid search queries from `<tool_call>...</tool_call>` blocks."""
    queries: list[str] = []
    for raw in _TOOL_CALL_BLOCK.findall(text or ""):
        obj = _parse_dict_loose(raw)
        if not obj or str(obj.get("name", "")) not in _VALID_SEARCH_NAMES:
            continue
        args = obj.get("arguments")
        if isinstance(args, str):
            args = _parse_dict_loose(args)
        if isinstance(args, dict):
            q = str(args.get("query", "")).strip()
            if q:
                queries.append(q)
    return queries


def format_history_actions(actions: list[str]) -> str:
    if not actions:
        return "None"
    return "\n".join(f"[Search] {q}" for q in actions)


def build_evistep_flow_class(
    AgentFlowBase: type, AgentFlowStep: type, AgentFlowOutput: type, ToolParser: Any, simple_timer: Any
):
    """Dynamically bind EviStepRetrievalFlow onto the runtime AgentFlowBase class."""

    class EviStepRetrievalFlow(AgentFlowBase):
        def __init__(
            self,
            trainer_config: Any,
            server_manager: Any,
            reward_loop_worker: Any,
            tokenizer: Any,
            processor: Any,
            dataset_cls: Any,
            dataset_config: Any,
            **kwargs: Any,
        ) -> None:
            super().__init__(
                trainer_config,
                server_manager,
                reward_loop_worker,
                tokenizer,
                processor,
                dataset_cls,
                dataset_config,
                **kwargs,
            )
            self.max_steps = int(kwargs.get("max_steps", 5))
            self.max_parallel_calls = int(kwargs.get("max_parallel_calls", 4))
            self.force_first_search = bool(kwargs.get("force_first_search", True))

            self.memory_mode = str(kwargs.get("memory_mode", os.environ.get("EVISTEP_MEMORY_MODE", "mmr_fold")))
            self.max_memory_chars = int(
                kwargs.get("max_memory_chars", os.environ.get("EVISTEP_MEMORY_CHARS", "4200"))
            )
            self.chunk_chars = int(kwargs.get("chunk_chars", 900))
            self.protocol_mode = str(
                kwargs.get("protocol_mode", os.environ.get("EVISTEP_PROTOCOL_MODE", "recovery_fsm"))
            )
            self.anchor_mode = str(
                kwargs.get("anchor_mode", os.environ.get("EVISTEP_ANCHOR_MODE", "canonical_evidence"))
            )
            self.step_shaping = bool(
                kwargs.get(
                    "step_shaping", os.environ.get("EVISTEP_STEP_SHAPING", "1").lower() in {"1", "true", "yes"}
                )
            )
            self.eta_gain = float(kwargs.get("eta_gain", 0.08))
            self.eta_dup = float(kwargs.get("eta_dup", 0.06))
            self.eta_parse_err = float(kwargs.get("eta_parse_err", 0.05))

            self.tool_parser = ToolParser.get_tool_parser(
                self.config.actor_rollout_ref.rollout.multi_turn.format,
                self.tokenizer,
            )
            self.prompt_length = self.config.actor_rollout_ref.rollout.prompt_length
            self.response_length = self.config.actor_rollout_ref.rollout.response_length
            self.tool_schemas = EVISTEP_TOOL_SCHEMAS

            corpus_dir = kwargs.get("corpus_data_dir") or os.environ.get("HOTPOTQA_CORPUS_DATA_ROOT")
            emb_model = kwargs.get("embedding_model_name") or os.environ.get("HOTPOTQA_EMBEDDING_MODEL")
            worker_idx = kwargs.get("agent_flow_worker_index")
            per_worker_gpu = os.environ.get("HOTPOTQA_EMBEDDING_PER_WORKER_GPU", "").lower() in {
                "1",
                "true",
                "yes",
            }
            emb_dev = kwargs.get("embedding_devices")
            if not emb_dev and per_worker_gpu and worker_idx is not None:
                emb_dev = f"cuda:{int(worker_idx)}"
            from evistep.tools.faiss_retriever import LocalFAISSRetriever

            self.retriever = LocalFAISSRetriever(
                corpus_dir=corpus_dir,
                model_path=emb_model,
                device=emb_dev,
                top_k=5,
            )

        def _render_messages(
            self,
            question: str,
            passage_block: str,
            history_actions: list[str],
            feedback: str,
            synthesis_only: bool = False,
        ) -> list[dict[str, str]]:
            if synthesis_only:
                user_text = EVISTEP_SYNTHESIS_PROMPT.format(
                    user_query=question,
                    history_actions=format_history_actions(history_actions),
                    passage_list=passage_block,
                )
            else:
                fb = feedback.strip() if feedback.strip() else "None"
                user_text = EVISTEP_USER_PROMPT.format(
                    user_query=question,
                    history_actions=format_history_actions(history_actions),
                    passage_list=passage_block,
                    tool_feedback=fb,
                )
            return [
                {"role": "system", "content": EVISTEP_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]

        async def _tokenize_within_budget(
            self,
            question: str,
            mem: EvidenceWorkingMemory,
            history_actions: list[str],
            feedback: str,
            current_step: int,
            synthesis_only: bool = False,
        ) -> tuple[list[int], str]:
            char_budget = (
                (self.prompt_length * 3) if self.memory_mode == "fifo_truncate" else self.max_memory_chars
            )
            min_chars = 400
            tools_arg = None if synthesis_only else self.tool_schemas
            last_ids: list[int] = []
            passage_block = "None"
            while True:
                passage_block, _ = mem.format_memory(question, current_step, max_chars=char_budget)
                msgs = self._render_messages(question, passage_block, history_actions, feedback, synthesis_only)
                last_ids = await self.apply_chat_template(msgs, tools=tools_arg)
                if len(last_ids) <= self.prompt_length or char_budget <= min_chars:
                    break
                char_budget = max(min_chars, int(char_budget * 0.72))
            return last_ids[: self.prompt_length], passage_block

        def _compute_anchor(
            self,
            question: str,
            mem: EvidenceWorkingMemory,
            passage_block: str,
            history_actions: list[str],
            feedback: str,
            current_step: int,
        ) -> str:
            if self.anchor_mode == "canonical_evidence":
                return mem.canonical_signature(question, current_step)
            fb = feedback.strip() if feedback.strip() else "None"
            return EVISTEP_USER_PROMPT.format(
                user_query=question,
                history_actions=format_history_actions(history_actions),
                passage_list=passage_block,
                tool_feedback=fb,
            )

        async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> Any:
            raw_prompt = list(kwargs["raw_prompt"])
            question = raw_prompt[0]["content"]

            metrics: dict[str, Any] = {}
            steps: list[Any] = []
            history_actions: list[str] = []
            feedback_lines: list[str] = []

            mem = EvidenceWorkingMemory(
                mode=self.memory_mode,
                max_chars=self.max_memory_chars,
                chunk_chars=self.chunk_chars,
            )

            if self.force_first_search:
                hits_batch = self.retriever.batch_search([question])
                mem.ingest(question, question, hits_batch[0] if hits_batch else [], step_idx=0)
                history_actions.append(question)

            dup_queries = 0
            zero_gain_steps = 0
            parse_repairs = 0
            budget_synthesized = 0
            prompt_token_counts: list[int] = []

            def make_extra(anchor: str, acc: float = 0.0, f1: float = 0.0) -> dict[str, Any]:
                mean_ptoks = sum(prompt_token_counts) / float(max(1, len(prompt_token_counts)))
                return {
                    "anchor_obs": anchor,
                    "reward_extra_info": {
                        "acc": float(acc),
                        "f1": float(f1),
                        "num_tool_steps": len(history_actions),
                        "duplicate_queries": dup_queries,
                        "zero_gain_steps": zero_gain_steps,
                        "mean_prompt_tokens": mean_ptoks,
                        "parse_repaired": parse_repairs,
                        "budget_synthesized": budget_synthesized,
                    },
                }

            step_idx = 0
            terminated_with_answer = False

            while step_idx < self.max_steps:
                step_idx += 1
                fb_text = "\n".join(feedback_lines[-2:]) if feedback_lines else ""
                prompt_ids, passage_block = await self._tokenize_within_budget(
                    question, mem, history_actions, fb_text, current_step=step_idx, synthesis_only=False
                )
                prompt_token_counts.append(len(prompt_ids))
                anchor_obs = self._compute_anchor(question, mem, passage_block, history_actions, fb_text, step_idx)

                with simple_timer("generate_sequences", metrics):
                    output = await self.server_manager.generate(
                        request_id=uuid4().hex,
                        prompt_ids=prompt_ids,
                        sampling_params=sampling_params,
                    )

                response_ids = output.token_ids[: self.response_length]
                response_logprobs = output.log_probs[: self.response_length] if output.log_probs else None
                _, parsed_calls = await self.tool_parser.extract_tool_calls(response_ids)
                response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)

                queries: list[str] = []
                if parsed_calls:
                    for tc in parsed_calls[: self.max_parallel_calls]:
                        if getattr(tc, "name", "") not in _VALID_SEARCH_NAMES:
                            continue
                        arg_obj = _parse_dict_loose(getattr(tc, "arguments", ""))
                        if isinstance(arg_obj, dict):
                            q = str(arg_obj.get("query", "")).strip()
                            if q:
                                queries.append(q)

                if not queries:
                    queries = salvage_tool_queries(response_text)[: self.max_parallel_calls]

                has_broken_tool_tag = (not queries) and ("<tool_call>" in response_text)

                # Case A: Malformed <tool_call> tag -> self-repair in `recovery_fsm` instead of dead-code abort!
                if has_broken_tool_tag and self.protocol_mode == "recovery_fsm" and step_idx < self.max_steps:
                    feedback_lines.append(
                        'Malformed <tool_call> JSON. Emit strict JSON: {"name": "search", "arguments": {"query": "..."}} '
                        "or output final <answer>...</answer>."
                    )
                    parse_repairs += 1
                    step_rew = -self.eta_parse_err if self.step_shaping else 0.0
                    st = AgentFlowStep(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        response_logprobs=response_logprobs,
                        reward_score=step_rew,
                        extra_fields=make_extra(anchor_obs),
                    )
                    steps.append(await self._postprocess(st, **kwargs))
                    continue

                # Case B: Model chose to answer (no tool call)
                if not queries:
                    st = AgentFlowStep(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        response_logprobs=response_logprobs,
                        reward_score=None,
                        extra_fields=make_extra(anchor_obs),
                    )
                    post_st = await self._postprocess(st, **kwargs)
                    ri = post_st.extra_fields.get("reward_extra_info", {})
                    post_st.extra_fields["reward_extra_info"] = make_extra(
                        anchor_obs, acc=ri.get("acc", 0.0), f1=ri.get("f1", 0.0)
                    )["reward_extra_info"]
                    steps.append(post_st)
                    terminated_with_answer = True
                    break

                # Case C: Execute batch dense retrieval & measure marginal evidence information gain
                with simple_timer("tool_calls", metrics):
                    hits_per_query = self.retriever.batch_search(queries)

                step_gain_total = 0.0
                step_novel_docs = 0
                step_had_dup = False
                for q, hits in zip(queries, hits_per_query, strict=False):
                    stat = mem.ingest(question, q, hits, step_idx=step_idx)
                    history_actions.append(q)
                    step_novel_docs += int(stat["novel_docs"])
                    step_gain_total += float(stat["marginal_gain"])
                    if stat["duplicate_query"]:
                        dup_queries += 1
                        step_had_dup = True

                if step_novel_docs == 0:
                    zero_gain_steps += 1

                step_rew = 0.0
                if self.step_shaping:
                    if step_had_dup or step_novel_docs == 0:
                        step_rew -= self.eta_dup
                    else:
                        step_rew += min(0.04, self.eta_gain * step_gain_total)

                st = AgentFlowStep(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_logprobs=response_logprobs,
                    reward_score=step_rew,
                    extra_fields=make_extra(anchor_obs),
                )
                steps.append(await self._postprocess(st, **kwargs))

            # Bounded-Horizon Synthesis Step: if step budget was spent retrieving final-hop evidence, synthesize answer!
            if (not terminated_with_answer) and self.protocol_mode == "recovery_fsm":
                budget_synthesized = 1
                synth_step_idx = step_idx + 1
                prompt_ids, passage_block = await self._tokenize_within_budget(
                    question, mem, history_actions, "", current_step=synth_step_idx, synthesis_only=True
                )
                prompt_token_counts.append(len(prompt_ids))
                anchor_obs = self._compute_anchor(
                    question, mem, passage_block, history_actions, "", synth_step_idx
                )

                with simple_timer("generate_sequences", metrics):
                    output = await self.server_manager.generate(
                        request_id=uuid4().hex,
                        prompt_ids=prompt_ids,
                        sampling_params=sampling_params,
                    )
                response_ids = output.token_ids[: self.response_length]
                response_logprobs = output.log_probs[: self.response_length] if output.log_probs else None

                st = AgentFlowStep(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_logprobs=response_logprobs,
                    reward_score=None,
                    extra_fields=make_extra(anchor_obs),
                )
                post_st = await self._postprocess(st, **kwargs)
                ri = post_st.extra_fields.get("reward_extra_info", {})
                post_st.extra_fields["reward_extra_info"] = make_extra(
                    anchor_obs, acc=ri.get("acc", 0.0), f1=ri.get("f1", 0.0)
                )["reward_extra_info"]
                steps.append(post_st)

            # Synchronize final episode-level diagnostic counters onto all steps for uniform batch aggregation
            final_ri = steps[-1].extra_fields.get("reward_extra_info", {})
            for s in steps[:-1]:
                s.extra_fields["reward_extra_info"] = dict(final_ri)

            return AgentFlowOutput(steps=steps, metrics=metrics)

    return EviStepRetrievalFlow

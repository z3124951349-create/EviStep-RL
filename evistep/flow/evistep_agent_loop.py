"""Native verl 0.11+ AgentLoopBase implementation for EviStep-RL.

Training configurations:
  - R1 (vanilla step GRPO): `memory_mode='fifo_truncate'`,
    `protocol_mode='vanilla'`, `step_shaping=False`
  - R2 (+MMR Working-Memory Folding & Recovery FSM): `memory_mode='mmr_fold'`,
    `protocol_mode='recovery_fsm'`, `step_shaping=False`
  - R3 / R4 (Full EviStep-RL: +IG-GRPO Canonical Evidence Credit & FP32/TIS Alignment):
    `memory_mode='mmr_fold'`, `protocol_mode='recovery_fsm'`, `step_shaping=True`
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from verl.experimental.agent_loop.tool_parser import ToolParser

from evistep.algorithm.controls import CONTROLS, search_reward
from evistep.flow.prompts import (
    EVISTEP_SYNTHESIS_PROMPT,
    EVISTEP_SYSTEM_PROMPT,
    EVISTEP_TOOL_SCHEMAS,
    EVISTEP_USER_PROMPT,
)
from evistep.flow.retrieval_fsm import format_history_actions, salvage_tool_queries
from evistep.memory.mmr_folding import EvidenceWorkingMemory
from evistep.reward.qa_metrics import compute_score

logger = logging.getLogger(__name__)

_VALID_SEARCH_NAMES = frozenset({"search", "local_search", "wikipedia_search"})


def _extract_question(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, (list, tuple)):
        for msg in reversed(raw_prompt):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        if raw_prompt and isinstance(raw_prompt[0], dict):
            return str(raw_prompt[0].get("content", ""))
    return str(raw_prompt)


def _pad_doc_ids(ids: list[int], width: int = 6) -> list[int]:
    """Pad/truncate canonical sorted active corpus IDs to fixed width with -1."""
    clean = sorted({int(x) for x in ids if int(x) >= 0})[:width]
    return clean + [-1] * (width - len(clean))


class EviStepAgentLoop(AgentLoopBase):
    """Step-level MDP multi-hop retrieval agent loop for verl 0.11+."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_steps = int(kwargs.get("max_steps", os.environ.get("EVISTEP_MAX_STEPS", "5")))
        self.max_parallel_calls = int(kwargs.get("max_parallel_calls", 4))
        self.force_first_search = bool(
            str(kwargs.get("force_first_search", os.environ.get("EVISTEP_FORCE_FIRST_SEARCH", "1"))).lower()
            in {"1", "true", "yes"}
        )
        self.memory_mode = str(kwargs.get("memory_mode", os.environ.get("EVISTEP_MEMORY_MODE", "mmr_fold")))
        self.max_memory_chars = int(kwargs.get("max_memory_chars", os.environ.get("EVISTEP_MEMORY_CHARS", "4200")))
        self.chunk_chars = int(kwargs.get("chunk_chars", os.environ.get("EVISTEP_CHUNK_CHARS", "900")))
        self.protocol_mode = str(
            kwargs.get("protocol_mode", os.environ.get("EVISTEP_PROTOCOL_MODE", "recovery_fsm"))
        )
        self.step_shaping = bool(
            str(kwargs.get("step_shaping", os.environ.get("EVISTEP_STEP_SHAPING", "1"))).lower()
            in {"1", "true", "yes"}
        )
        self.reward_mode = str(kwargs.get("reward_mode", os.environ.get("EVISTEP_REWARD_MODE", "em_only")))
        self.shaping_mode = CONTROLS[os.getenv("EVISTEP_CONTROL", "full")].rewards if self.step_shaping else "none"
        self.eta_gain = float(kwargs.get("eta_gain", 0.08))
        self.eta_dup = float(kwargs.get("eta_dup", 0.06))
        self.eta_parse_err = float(kwargs.get("eta_parse_err", 0.05))
        self.enable_thinking = bool(
            str(kwargs.get("enable_thinking", os.environ.get("EVISTEP_ENABLE_THINKING", "0"))).lower()
            in {"1", "true", "yes"}
        )

        fmt = getattr(self.rollout_config.multi_turn, "format", None) or "hermes"
        self.tool_parser = ToolParser.get_tool_parser(fmt, self.tokenizer)
        self.prompt_length = int(self.rollout_config.prompt_length)
        self.response_length = int(self.rollout_config.response_length)

        from evistep.tools.faiss_retriever import LocalFAISSRetriever

        corpus_dir = kwargs.get("corpus_data_dir") or os.environ["HOTPOTQA_CORPUS_DATA_ROOT"]
        emb_model = kwargs.get("embedding_model_name") or os.environ["HOTPOTQA_EMBEDDING_MODEL"]
        emb_dev = kwargs.get("embedding_devices") or os.environ.get("EVISTEP_EMBEDDING_DEVICE", "cpu")
        self.retriever = LocalFAISSRetriever(
            corpus_dir=corpus_dir,
            model_path=emb_model,
            device=emb_dev,
            top_k=5,
        )

    def _tokenize_messages(self, messages: list[dict[str, str]], synthesis_only: bool) -> list[int]:
        tools_arg = None if synthesis_only else EVISTEP_TOOL_SCHEMAS
        tpl_kwargs: dict[str, Any] = dict(self.apply_chat_template_kwargs or {})
        tpl_kwargs.setdefault("enable_thinking", self.enable_thinking)
        try:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tools=tools_arg,
                add_generation_prompt=True,
                tokenize=True,
                **tpl_kwargs,
            )
        except TypeError:
            tpl_kwargs.pop("enable_thinking", None)
            ids = self.tokenizer.apply_chat_template(
                messages,
                tools=tools_arg,
                add_generation_prompt=True,
                tokenize=True,
                **tpl_kwargs,
            )
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    async def _build_step_prompt(
        self,
        question: str,
        mem: EvidenceWorkingMemory,
        history_actions: list[str],
        feedback: str,
        current_step: int,
        synthesis_only: bool = False,
    ) -> tuple[list[int], list[int]]:
        char_budget = self.max_memory_chars
        min_chars = 400
        last_ids: list[int] = []
        active_ids: list[int] = []

        while True:
            passage_block, active_ids = mem.format_memory(question, current_step, max_chars=char_budget)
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
            messages = [
                {"role": "system", "content": EVISTEP_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]
            last_ids = await self.loop.run_in_executor(None, self._tokenize_messages, messages, synthesis_only)
            if len(last_ids) <= self.prompt_length or char_budget <= min_chars:
                break
            char_budget = max(min_chars, int(char_budget * 0.72))

        return last_ids[: self.prompt_length], _pad_doc_ids(active_ids, width=6)

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> list[AgentLoopOutput]:
        question = _extract_question(kwargs["raw_prompt"])
        reward_model_info = kwargs.get("reward_model") or {}
        ground_truth = reward_model_info.get("ground_truth", "")
        extra_info = kwargs.get("extra_info") if isinstance(kwargs.get("extra_info"), dict) else None
        data_source = str(kwargs.get("data_source", "hotpotqa_distractor"))
        is_validate = float(sampling_params.get("temperature", 1.0)) == 0.0

        mem = EvidenceWorkingMemory(
            mode=self.memory_mode,
            max_chars=self.max_memory_chars,
            chunk_chars=self.chunk_chars,
        )
        history_actions: list[str] = []
        feedback_lines: list[str] = []

        gen_time = 0.0
        tool_time = 0.0

        if self.force_first_search:
            t0 = time.monotonic()
            hits0 = await asyncio.to_thread(self.retriever.batch_search, [question])
            tool_time += time.monotonic() - t0
            mem.ingest(question, question, hits0[0] if hits0 else [], step_idx=0)
            history_actions.append(question)

        outputs: list[AgentLoopOutput] = []
        version_extra: dict[str, Any] = {}
        dup_queries = 0
        zero_gain_steps = 0
        parse_repairs = 0
        budget_synthesized = 0
        prompt_tok_lens: list[int] = []
        final_response_text = ""
        terminated_with_answer = False

        step_idx = 0
        while step_idx < self.max_steps:
            step_idx += 1
            fb_text = "\n".join(feedback_lines[-2:]) if feedback_lines else ""
            prompt_ids, evi_doc_ids = await self._build_step_prompt(
                question, mem, history_actions, fb_text, current_step=step_idx, synthesis_only=False
            )
            prompt_tok_lens.append(len(prompt_ids))

            req_params = dict(sampling_params)
            req_params["max_tokens"] = self.response_length
            req_params["logprobs"] = True

            t0 = time.monotonic()
            gen_out = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=req_params,
            )
            gen_time += time.monotonic() - t0

            for k, v in (getattr(gen_out, "extra_fields", None) or {}).items():
                if k == "min_global_steps" and k in version_extra:
                    continue
                version_extra[k] = v

            resp_ids = list(gen_out.token_ids[: self.response_length])
            resp_logp = list(gen_out.log_probs[: self.response_length]) if gen_out.log_probs is not None else None
            if not resp_ids or (not is_validate and (resp_logp is None or len(resp_logp) != len(resp_ids))):
                raise ValueError("Missing generated tokens or their actual sampling probabilities")

            _, parsed_calls = await self.tool_parser.extract_tool_calls(resp_ids)
            resp_text = self.tokenizer.decode(resp_ids, skip_special_tokens=True)

            queries: list[str] = []
            if parsed_calls:
                for tc in parsed_calls[: self.max_parallel_calls]:
                    if getattr(tc, "name", "") not in _VALID_SEARCH_NAMES:
                        continue
                    q_list = salvage_tool_queries(
                        f'<tool_call>{{"name": "search", "arguments": {getattr(tc, "arguments", "{}")}}}</tool_call>'
                    )
                    queries.extend(q_list)
            if not queries:
                queries = salvage_tool_queries(resp_text)[: self.max_parallel_calls]

            broken_tool_tag = (not queries) and ("<tool_call>" in resp_text)

            # A. Malformed tool call -> recoverable feedback step in recovery_fsm
            if broken_tool_tag and self.protocol_mode == "recovery_fsm" and step_idx < self.max_steps:
                feedback_lines.append(
                    'Malformed <tool_call> JSON. Emit strict JSON: {"name": "search", "arguments": {"query": "..."}} '
                    "or put your final answer inside <answer></answer>."
                )
                parse_repairs += 1
                step_rew = -self.eta_parse_err if self.shaping_mode == "all" else 0.0
                outputs.append(
                    AgentLoopOutput(
                        prompt_ids=prompt_ids,
                        response_ids=resp_ids,
                        response_mask=[1] * len(resp_ids),
                        response_logprobs=resp_logp,
                        reward_score=float(step_rew),
                        num_turns=2,
                        metrics=AgentLoopMetrics(),
                        extra_fields={
                            **version_extra,
                            "evi_doc_ids": evi_doc_ids,
                            "turn_scores": [],
                            "tool_rewards": [],
                        },
                    )
                )
                continue

            # B. Terminal answer step (no tool calls)
            if not queries:
                final_response_text = resp_text
                terminated_with_answer = True
                outputs.append(
                    AgentLoopOutput(
                        prompt_ids=prompt_ids,
                        response_ids=resp_ids,
                        response_mask=[1] * len(resp_ids),
                        response_logprobs=resp_logp,
                        reward_score=0.0,  # overwritten below with terminal score
                        num_turns=2,
                        metrics=AgentLoopMetrics(),
                        extra_fields={
                            **version_extra,
                            "evi_doc_ids": evi_doc_ids,
                            "turn_scores": [],
                            "tool_rewards": [],
                        },
                    )
                )
                break

            # C. Execute dense search & measure marginal evidence gain
            t0 = time.monotonic()
            hits_batch = await asyncio.to_thread(self.retriever.batch_search, queries)
            tool_time += time.monotonic() - t0

            step_gain = 0.0
            step_novel = 0
            step_dup = False
            for q, hits in zip(queries, hits_batch, strict=False):
                stat = mem.ingest(question, q, hits, step_idx=step_idx)
                history_actions.append(q)
                step_novel += int(stat["novel_docs"])
                step_gain += float(stat["marginal_gain"])
                if stat["duplicate_query"]:
                    dup_queries += 1
                    step_dup = True

            if step_novel == 0:
                zero_gain_steps += 1

            step_rew = search_reward(
                self.shaping_mode, step_dup, step_novel, step_gain, self.eta_dup, self.eta_gain
            )

            outputs.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=resp_ids,
                    response_mask=[1] * len(resp_ids),
                    response_logprobs=resp_logp,
                    reward_score=float(step_rew),
                    num_turns=2,
                    metrics=AgentLoopMetrics(),
                    extra_fields={
                        **version_extra,
                        "evi_doc_ids": evi_doc_ids,
                        "turn_scores": [],
                        "tool_rewards": [],
                    },
                )
            )

        # Bounded-Horizon Synthesis Guard when step budget was exhausted retrieving final-hop evidence
        if (not terminated_with_answer) and self.protocol_mode == "recovery_fsm":
            budget_synthesized = 1
            synth_idx = step_idx + 1
            prompt_ids, evi_doc_ids = await self._build_step_prompt(
                question, mem, history_actions, "", current_step=synth_idx, synthesis_only=True
            )
            prompt_tok_lens.append(len(prompt_ids))

            req_params = dict(sampling_params)
            req_params["max_tokens"] = self.response_length
            req_params["logprobs"] = True

            t0 = time.monotonic()
            gen_out = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=req_params,
            )
            gen_time += time.monotonic() - t0
            for k, v in (getattr(gen_out, "extra_fields", None) or {}).items():
                if k == "min_global_steps" and k in version_extra:
                    continue
                version_extra[k] = v

            resp_ids = list(gen_out.token_ids[: self.response_length])
            resp_logp = list(gen_out.log_probs[: self.response_length]) if gen_out.log_probs is not None else None
            if not resp_ids or (not is_validate and (resp_logp is None or len(resp_logp) != len(resp_ids))):
                raise ValueError("Mismatched synthesis tokens and probabilities")
            final_response_text = self.tokenizer.decode(resp_ids, skip_special_tokens=True)

            outputs.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=resp_ids,
                    response_mask=[1] * len(resp_ids),
                    response_logprobs=resp_logp,
                    reward_score=0.0,
                    num_turns=2,
                    metrics=AgentLoopMetrics(),
                    extra_fields={
                        **version_extra,
                        "evi_doc_ids": evi_doc_ids,
                        "turn_scores": [],
                        "tool_rewards": [],
                    },
                )
            )

        # Score final answer directly so reward_score is populated without extra RPC overhead
        t0 = time.monotonic()
        sc = compute_score(
            data_source=data_source,
            solution_str=final_response_text,
            ground_truth=ground_truth,
            extra_info=extra_info,
            validate=is_validate,
            reward_mode=self.reward_mode,
        )
        score_time = time.monotonic() - t0
        assert isinstance(sc, dict)

        outputs[-1].reward_score = float(outputs[-1].reward_score or 0.0) + float(sc["score"])
        outputs[-1].metrics = AgentLoopMetrics(
            generate_sequences=gen_time,
            tool_calls=tool_time,
            compute_score=score_time,
        )

        mean_ptoks = sum(prompt_tok_lens) / float(max(1, len(prompt_tok_lens)))
        ep_info = {
            "acc": float(sc["acc"]),
            "f1": float(sc["f1"]),
            "has_answer_tag": float(sc["has_answer_tag"]),
            "num_tool_steps": float(len(history_actions)),
            "num_agent_steps": float(len(outputs)),
            "duplicate_queries": float(dup_queries),
            "zero_gain_steps": float(zero_gain_steps),
            "mean_prompt_tokens": float(mean_ptoks),
            "parse_repaired": float(parse_repairs),
            "budget_synthesized": float(budget_synthesized),
        }
        for o in outputs:
            o.extra_fields.update(version_extra)
            o.extra_fields["reward_extra_info"] = dict(ep_info)

        return outputs

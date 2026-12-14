"""Official Exact Match (EM) and Token-level F1 metrics & verifiable rewards
for multi-hop QA benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue).
"""

from __future__ import annotations

import os
import re
import string
from collections import Counter
from typing import Any

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)


def normalize_qa_answer(text: str) -> str:
    """Official HotpotQA / SQuAD answer normalization."""
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_articles.split())


def extract_answer_tag(solution_str: str, require_tag: bool = False) -> tuple[str, bool]:
    """Extract final answer inside `<answer>...</answer>`. Returns `(answer_text, has_valid_tag)`."""
    matches = list(_ANSWER_TAG_RE.finditer(solution_str or ""))
    if not matches:
        return ("" if require_tag else (solution_str or "").strip()), False
    return matches[-1].group(1).strip(), True


def collect_ground_truths(ground_truth: Any, extra_info: dict | None = None) -> list[str]:
    def _unpack(val: Any) -> list[str]:
        if val is None:
            return []
        if isinstance(val, str):
            s = val.strip()
            return [s] if s else []
        if isinstance(val, (list, tuple, set)):
            return [str(x).strip() for x in val if str(x).strip()]
        s = str(val).strip()
        return [s] if s else []

    cands = _unpack(ground_truth)
    if isinstance(extra_info, dict):
        cands.extend(_unpack(extra_info.get("answers")))
    dedup: list[str] = []
    seen: set[str] = set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            dedup.append(c)
    return dedup


def token_f1_single(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_qa_answer(prediction)
    norm_gt = normalize_qa_answer(ground_truth)
    if norm_pred in {"yes", "no", "noanswer"} and norm_pred != norm_gt:
        return 0.0
    if norm_gt in {"yes", "no", "noanswer"} and norm_pred != norm_gt:
        return 0.0
    pred_toks = norm_pred.split()
    gt_toks = norm_gt.split()
    if not pred_toks or not gt_toks:
        return float(pred_toks == gt_toks)
    common = Counter(pred_toks) & Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def evaluate_prediction(solution_str: str, ground_truth: Any, extra_info: dict | None = None) -> dict[str, Any]:
    """Compute official Exact Match (EM), Token-F1, and format compliance."""
    gts = collect_ground_truths(ground_truth, extra_info)
    pred, has_tag = extract_answer_tag(solution_str, require_tag=False)
    if not gts or not pred:
        return {"em": 0.0, "f1": 0.0, "has_tag": float(has_tag), "pred": pred}

    norm_pred = normalize_qa_answer(pred)
    em = float(any(norm_pred == normalize_qa_answer(gt) for gt in gts))
    f1 = max(token_f1_single(pred, gt) for gt in gts)
    return {"em": em, "f1": float(f1), "has_tag": float(has_tag), "pred": pred}


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict | None = None,
    **kwargs: Any,
) -> float | dict[str, Any]:
    """Verl-compatible custom reward function."""
    metrics = evaluate_prediction(solution_str, ground_truth, extra_info)
    em = metrics["em"]
    f1 = metrics["f1"]
    has_tag = metrics["has_tag"]

    mode = str(kwargs.get("reward_mode") or os.environ.get("EVISTEP_REWARD_MODE", "em_only")).strip().lower()
    is_val = bool(kwargs.get("validate", False))
    if mode == "hybrid_f1" and not is_val:
        score = (0.80 * em + 0.20 * f1) if has_tag > 0.5 else (0.50 * em)
    else:
        score = em

    return {
        "score": float(score),
        "acc": float(em),
        "f1": float(f1),
        "has_answer_tag": float(has_tag),
    }

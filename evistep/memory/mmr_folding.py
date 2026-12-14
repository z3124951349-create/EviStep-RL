"""Multi-Hop Maximal Marginal Relevance (MMR) Evidence Working-Memory Folding.

Replaces unbounded multi-turn history concatenation and naive FIFO tail-truncation
with a bounded-budget structured working memory M_t that jointly preserves:
  1. First-hop question-anchor evidence (anchoring entities in original query q_0),
  2. Multi-hop recency-weighted bridge evidence (newly retrieved passages at step t),
  3. Cross-step deduplication via Jaccard MMR redundancy penalty.

All scoring is pure lexical/IDF set arithmetic (< 1 ms per step, zero extra LLM calls).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "of",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "can",
        "will",
        "just",
        "should",
        "now",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "or",
        "and",
        "but",
        "if",
        "as",
        "until",
        "while",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
        "he",
        "she",
        "it",
        "they",
        "them",
        "his",
        "her",
        "its",
        "their",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_content(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric tokens."""
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1 and tok not in _STOPWORDS}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def query_overlap_score(
    doc_tokens: set[str], query_tokens: set[str], idf_map: dict[str, float] | None = None
) -> float:
    """Compute IDF-weighted query token coverage in [0, 1]."""
    if not doc_tokens or not query_tokens:
        return 0.0
    if not idf_map:
        return len(doc_tokens & query_tokens) / float(len(query_tokens))
    denom = sum(idf_map.get(t, 1.0) for t in query_tokens)
    if denom <= 1e-8:
        return 0.0
    numer = sum(idf_map.get(t, 1.0) for t in (doc_tokens & query_tokens))
    return numer / denom


@dataclass
class EvidenceDoc:
    """Single retrieved passage stored in the episode pool."""

    corpus_id: int
    text: str
    query: str
    step_added: int
    rank_in_query: int = 0
    tokens: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = tokenize_content(self.text[:1600])


class EvidenceWorkingMemory:
    """Episode-level evidence pool supporting FIFO, Sliding-Window, and Multi-Hop MMR folding."""

    def __init__(
        self,
        mode: str = "mmr_fold",
        max_chars: int = 4200,
        chunk_chars: int = 900,
        alpha_anchor: float = 0.45,
        beta_bridge: float = 0.55,
        gamma_recency: float = 0.82,
        lambda_redundancy: float = 0.40,
        protect_latest_k: int = 2,
    ) -> None:
        if mode not in {"fifo_truncate", "sliding_window", "mmr_fold"}:
            raise ValueError(f"Unsupported memory mode: {mode!r}")
        self.mode = mode
        self.max_chars = max_chars
        self.chunk_chars = chunk_chars
        self.alpha_anchor = alpha_anchor
        self.beta_bridge = beta_bridge
        self.gamma_recency = gamma_recency
        self.lambda_redundancy = lambda_redundancy
        self.protect_latest_k = protect_latest_k

        self.docs: list[EvidenceDoc] = []
        self._seen_corpus_ids: set[int] = set()
        self._seen_texts: set[str] = set()
        self.queries_by_step: list[tuple[int, str, set[str]]] = []
        self._best_relevance_so_far: float = 0.0

    def is_duplicate_query(self, query: str, threshold: float = 0.82) -> bool:
        q_norm = " ".join(query.lower().split())
        q_toks = tokenize_content(query)
        for _, prev_q, prev_toks in self.queries_by_step:
            if q_norm == " ".join(prev_q.lower().split()):
                return True
            if q_toks and prev_toks and jaccard_similarity(q_toks, prev_toks) >= threshold:
                return True
        return False

    def ingest(
        self,
        question: str,
        query: str,
        hits: Iterable[tuple[int, str]],
        step_idx: int,
    ) -> dict[str, float | int | bool]:
        """Ingest search hits for `query` at `step_idx` and return marginal information-gain stats."""
        dup_query = self.is_duplicate_query(query)
        q_toks = tokenize_content(query)
        self.queries_by_step.append((step_idx, query, q_toks))

        novel_count = 0
        for rank, (cid, text) in enumerate(hits):
            clean = text.strip()
            if not clean:
                continue
            if (cid >= 0 and cid in self._seen_corpus_ids) or clean in self._seen_texts:
                continue
            if cid >= 0:
                self._seen_corpus_ids.add(cid)
            self._seen_texts.add(clean)
            self.docs.append(
                EvidenceDoc(
                    corpus_id=cid,
                    text=clean,
                    query=query,
                    step_added=step_idx,
                    rank_in_query=rank,
                )
            )
            novel_count += 1

        # Measure marginal information gain over the episode pool
        q0_toks = tokenize_content(question)
        idf_map = self._build_local_idf()
        current_best = 0.0
        for d in self.docs:
            rel = 0.5 * query_overlap_score(d.tokens, q0_toks, idf_map) + 0.5 * query_overlap_score(
                d.tokens, q_toks, idf_map
            )
            if rel > current_best:
                current_best = rel

        marginal_gain = max(0.0, current_best - self._best_relevance_so_far)
        if current_best > self._best_relevance_so_far:
            self._best_relevance_so_far = current_best

        return {
            "novel_docs": novel_count,
            "duplicate_query": dup_query,
            "marginal_gain": marginal_gain,
        }

    def _build_local_idf(self) -> dict[str, float]:
        n_docs = len(self.docs)
        if n_docs <= 1:
            return {}
        df: dict[str, int] = {}
        for d in self.docs:
            for tok in d.tokens:
                df[tok] = df.get(tok, 0) + 1
        return {tok: math.log((n_docs + 1.0) / (cnt + 0.5)) + 1.0 for tok, cnt in df.items()}

    def select_active_docs(
        self, question: str, current_step: int, max_chars: int | None = None
    ) -> list[EvidenceDoc]:
        """Select ordered active working-memory passages within `budget` characters."""
        budget = self.max_chars if max_chars is None else max_chars
        if not self.docs:
            return []

        if self.mode == "fifo_truncate":
            selected: list[EvidenceDoc] = []
            used = 0
            for idx, d in enumerate(self.docs, start=1):
                line_len = min(len(d.text), 1200) + len(d.query) + 20
                if budget > 0 and used + line_len > budget and selected:
                    break
                selected.append(d)
                used += line_len
            return selected

        if self.mode == "sliding_window":
            selected_rev: list[EvidenceDoc] = []
            used = 0
            for d in reversed(self.docs):
                line_len = min(len(d.text), self.chunk_chars) + len(d.query) + 20
                if budget > 0 and used + line_len > budget and selected_rev:
                    break
                selected_rev.append(d)
                used += line_len
            return list(reversed(selected_rev))

        # mode == "mmr_fold": Multi-Hop Maximal Marginal Relevance Working-Memory Folding
        q0_toks = tokenize_content(question)
        idf_map = self._build_local_idf()

        base_rel: list[float] = []
        for d in self.docs:
            anchor_rel = query_overlap_score(d.tokens, q0_toks, idf_map)
            bridge_rel = 0.0
            for step_tau, _, q_toks in self.queries_by_step:
                decay = self.gamma_recency ** max(0, current_step - step_tau)
                score = decay * query_overlap_score(d.tokens, q_toks, idf_map)
                if score > bridge_rel:
                    bridge_rel = score
            rank_bonus = 0.04 / (1.0 + d.rank_in_query)
            base_rel.append(self.alpha_anchor * anchor_rel + self.beta_bridge * bridge_rel + rank_bonus)

        selected_indices: list[int] = []
        used = 0

        # Step A: Protect top-k newest hop evidence so fresh multi-hop bridge hits are never dropped
        latest_step = max(d.step_added for d in self.docs)
        latest_candidates = [i for i, d in enumerate(self.docs) if d.step_added == latest_step]
        latest_candidates.sort(key=lambda i: base_rel[i], reverse=True)
        for idx in latest_candidates[: self.protect_latest_k]:
            d = self.docs[idx]
            line_len = min(len(d.text), self.chunk_chars) + len(d.query) + 20
            if budget > 0 and used + line_len > budget and selected_indices:
                break
            selected_indices.append(idx)
            used += line_len

        # Step B: Greedy submodular MMR selection until budget is filled
        remaining = [i for i in range(len(self.docs)) if i not in selected_indices]
        while remaining:
            best_i = -1
            best_mmr = -1e9
            for i in remaining:
                max_sim = 0.0
                for j in selected_indices:
                    sim = jaccard_similarity(self.docs[i].tokens, self.docs[j].tokens)
                    if sim > max_sim:
                        max_sim = sim
                mmr_score = base_rel[i] - self.lambda_redundancy * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_i = i
            if best_i < 0:
                break
            d = self.docs[best_i]
            line_len = min(len(d.text), self.chunk_chars) + len(d.query) + 20
            if budget > 0 and used + line_len > budget and selected_indices:
                remaining.remove(best_i)
                continue
            selected_indices.append(best_i)
            used += line_len
            remaining.remove(best_i)

        # Preserve chronological step order for natural reading by the LLM
        selected_indices.sort()
        return [self.docs[i] for i in selected_indices]

    def format_memory(
        self, question: str, current_step: int, max_chars: int | None = None
    ) -> tuple[str, list[int]]:
        """Return formatted passage block and canonical sorted list of active corpus_ids."""
        active = self.select_active_docs(question, current_step, max_chars=max_chars)
        if not active:
            return "None", []
        chunk_limit = 1200 if self.mode == "fifo_truncate" else self.chunk_chars
        lines: list[str] = []
        active_ids: list[int] = []
        for idx, d in enumerate(active, start=1):
            snippet = d.text[:chunk_limit].replace("\n", " ")
            lines.append(f"[{idx}] (query: {d.query}) {snippet}")
            if d.corpus_id >= 0:
                active_ids.append(d.corpus_id)
        if len(active) < len(self.docs) and self.mode == "fifo_truncate":
            lines.append(f"... ({len(self.docs) - len(active)} more passages truncated)")
        canonical_ids = sorted(set(active_ids))
        return "\n".join(lines), canonical_ids

    def canonical_signature(self, question: str, current_step: int, top_m: int = 6) -> str:
        """Return canonical evidence-set signature for state-equivalence grouping in IG-GRPO."""
        active = self.select_active_docs(question, current_step)
        if not active:
            return "evi:empty"
        # Rank active docs by relevance to q_0 + bridge queries and take canonical top-M corpus IDs
        q0_toks = tokenize_content(question)
        scored = sorted(
            active,
            key=lambda d: (query_overlap_score(d.tokens, q0_toks), -d.rank_in_query, -d.corpus_id),
            reverse=True,
        )
        ids = sorted({d.corpus_id for d in scored[:top_m] if d.corpus_id >= 0})
        if not ids:
            # Fallback to hash of normalized snippets if corpus_ids unavailable
            ids_str = ",".join(str(abs(hash(d.text[:120])) % 10_000_000) for d in scored[:top_m])
            return f"evi:{ids_str}"
        return "evi:" + ",".join(str(cid) for cid in ids)

"""High-concurrency local FAISS + BGE-large-en-v1.5 dense retriever.

Uses native `transformers.AutoModel` + CLS pooling + L2 normalization (exact match to
FlagEmbedding's BGE query encoder, cosine = 1.000000) to avoid `FlagEmbedding` version
pins conflicting with `transformers >= 5.0` required by Qwen3.

Also returns integer `corpus_id` alongside passage text so working-memory state folding
and canonical evidence-set grouping operate on deterministic document IDs.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def resolve_device(requested: str | None) -> str:
    dev = (requested or os.environ.get("EVISTEP_EMBEDDING_DEVICE", "cpu")).strip() or "cpu"
    if dev.lower() == "cpu":
        return "cpu"
    if dev.lower().startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"
        if ":" in dev:
            try:
                idx = int(dev.split(":")[-1])
                if idx < 0 or idx >= torch.cuda.device_count():
                    return "cpu"
            except ValueError:
                pass
        return dev
    return dev


class LocalFAISSRetriever:
    """Process-wide shared FAISS + BGE retriever returning both corpus IDs and passage text."""

    _lock = threading.RLock()
    _cache_key: str | None = None
    _index: faiss.Index | None = None
    _corpus: list[str] | None = None
    _tokenizer: Any = None
    _model: Any = None
    _device: str = "cpu"

    def __init__(
        self,
        corpus_dir: str | Path,
        model_path: str | Path,
        device: str | None = None,
        top_k: int = 5,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
    ) -> None:
        self.corpus_dir = Path(corpus_dir).expanduser().resolve()
        self.index_path = self.corpus_dir / "index.bin"
        self.corpus_path = self.corpus_dir / "hpqa_corpus.jsonl"
        self.model_path = (
            str(Path(model_path).expanduser().resolve()) if Path(model_path).exists() else str(model_path)
        )
        self.device = resolve_device(device)
        self.top_k = int(top_k)
        self.query_instruction = query_instruction
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        key = f"{self.corpus_dir}|{self.model_path}|{self.device}"
        with self.__class__._lock:
            if (
                self.__class__._cache_key != key
                or self.__class__._index is None
                or self.__class__._corpus is None
                or self.__class__._model is None
            ):
                if not self.index_path.exists():
                    raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
                if not self.corpus_path.exists():
                    raise FileNotFoundError(f"Missing corpus jsonl: {self.corpus_path}")

                index = faiss.read_index(str(self.index_path))
                corpus: list[str] = []
                with self.corpus_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        rec = json.loads(s)
                        title = str(rec.get("title", ""))
                        text = str(rec.get("text", ""))
                        corpus.append(f"{title} {text}".strip())

                tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
                model = AutoModel.from_pretrained(self.model_path, torch_dtype=dtype)
                model.to(self.device)
                model.eval()

                self.__class__._cache_key = key
                self.__class__._index = index
                self.__class__._corpus = corpus
                self.__class__._tokenizer = tokenizer
                self.__class__._model = model
                self.__class__._device = self.device

    @torch.inference_mode()
    def encode_queries(self, queries: list[str]) -> np.ndarray:
        self._ensure_loaded()
        prefixed = [self.query_instruction + q for q in queries]
        with self.__class__._lock:
            tok = self.__class__._tokenizer
            mdl = self.__class__._model
            dev = self.__class__._device
            encoded = tok(
                prefixed,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(dev)
            outputs = mdl(**encoded)
            cls_emb = outputs[0][:, 0].float()
            normed = F.normalize(cls_emb, p=2, dim=-1)
            arr = normed.cpu().numpy().astype(np.float32, copy=False)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return arr

    def batch_search(self, queries: list[str], top_k: int | None = None) -> list[list[tuple[int, str]]]:
        """Return list of `[(corpus_id, passage_text), ...]` for each query."""
        if not queries:
            return []
        k = self.top_k if top_k is None else int(top_k)
        emb = self.encode_queries(queries)
        with self.__class__._lock:
            assert self.__class__._index is not None
            assert self.__class__._corpus is not None
            _, id_mat = self.__class__._index.search(emb, k)
            corpus = self.__class__._corpus

        n_corpus = len(corpus)
        all_hits: list[list[tuple[int, str]]] = []
        for row in id_mat:
            hits: list[tuple[int, str]] = []
            for raw_id in row:
                cid = int(raw_id)
                if 0 <= cid < n_corpus:
                    hits.append((cid, corpus[cid]))
            all_hits.append(hits)
        return all_hits

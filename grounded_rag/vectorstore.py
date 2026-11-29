"""In-memory vector store with a pluggable embedder.

The default embedder is a TF-IDF model (unigrams + bigrams, sublinear tf, L2-normalised)
implemented in numpy so the service runs fully offline and deterministically. It is good
at the exact clinical vocabulary this corpus uses (codes, "stage 3a", "audio-only").
`Embedder` is a protocol: a dense model (e.g. a hosted embedding API or a local
sentence-transformer) can be dropped in without touching retrieval or the agent - see
docs/ARCHITECTURE_NOTE.md, "Productionizing".
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .chunking import Chunk
from .text import estimate_tokens, tokenize


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


def _features(text: str) -> list[str]:
    toks = tokenize(text)
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(_features(t)))
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)], dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        assert self.idf is not None, "fit() must be called first"
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, t in enumerate(texts):
            for term, count in Counter(_features(t)).items():
                j = self.vocab.get(term)
                if j is not None:
                    mat[row, j] = (1.0 + math.log(count)) * self.idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


# Lightweight domain query expansion (keys are stems produced by text.tokenize).
# Clinical notes put diagnoses under "Assessment" and rarely use the words "diagnosis" or
# "code", so a purely lexical retriever misses the most important chunk for coding questions.
# A dense / hybrid retriever closes most of this gap in production; this keeps the offline
# default honest and is easy to audit.
QUERY_EXPANSIONS = {
    "diagnos": "assessment diagnosis",
    "diagnosi": "assessment diagnosis",
    "code": "assessment diagnosis",
    "coded": "assessment diagnosis",
    "icd-10": "assessment diagnosis",
    "eligibl": "eligibility coverage",
    "bmi": "weight height bmi obesity",
    "hcc": "risk adjustment category",
}


def expand_query(query: str) -> str:
    extra = {QUERY_EXPANSIONS[t] for t in tokenize(query) if t in QUERY_EXPANSIONS}
    return query if not extra else f"{query} {' '.join(sorted(extra))}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or TfidfEmbedder()
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a vector store from zero chunks")
        self.chunks = list(chunks)
        texts = [c.embedding_text for c in self.chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.embed(texts)

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.chunk_id == chunk_id), None)

    def search(
        self,
        query: str,
        k: int = 6,
        min_score: float = 0.0,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[SearchResult]:
        assert self.matrix is not None, "build() must be called first"
        q = self.embedder.embed([expand_query(query)])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        out: list[SearchResult] = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            score = float(scores[idx])
            if score < min_score:
                break
            if where is not None and not where(chunk):
                continue
            out.append(SearchResult(chunk, round(score, 4)))
            if len(out) >= k:
                break
        return out


def patient_scope_filter(patient_id: str | None) -> Callable[[Chunk], bool] | None:
    """Clinical notes are only retrievable for the patient in scope; reference documents
    (guidelines, policies, memos) have no patient_id and are always retrievable.
    Prevents cross-patient leakage - a real PHI and correctness risk in chart review."""
    if not patient_id:
        return None

    def _where(c: Chunk) -> bool:
        return c.patient_id is None or c.patient_id == patient_id

    return _where


def pack_to_budget(results: list[SearchResult], token_budget: int) -> tuple[list[SearchResult], list[SearchResult]]:
    """Greedy packing by score under a token budget. Returns (kept, dropped).
    This is the guard for 'retrieved context exceeds the window': we never truncate a chunk
    mid-sentence; we drop whole low-ranked chunks and report them."""
    kept, dropped, used = [], [], 0
    for r in results:
        cost = estimate_tokens(r.chunk.embedding_text) + 20  # + tag overhead
        if used + cost <= token_budget:
            kept.append(r)
            used += cost
        else:
            dropped.append(r)
    return kept, dropped

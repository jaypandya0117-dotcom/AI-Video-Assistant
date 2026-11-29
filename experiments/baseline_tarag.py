"""Approximation of baseline paper #1's retrieval (Shafiq et al., CMC 2026,
"Intra-Video Temporal-Aware RAG"), text-only.

What follows the paper (Section 4):
- BGE-base embeddings (768-d, L2-normalised), cosine top-K          (4.3, Eq. 21)
- temporal filter: keep top-K chunks overlapping [t_q - dt, t_q + dt] (4.4.2, Eq. 22)
- cross-encoder re-ranking of the top-M                             (4.4.3, Eqs. 24-25)
- top-L chunks, given to the LLM in temporal order with timestamps  (4.4.4, Eqs. 26-27)

Deviations (the paper's values are in table images we could not read, or are unnamed):
- K, M, L, dt are our choices (below); the cross-encoder is ms-marco-MiniLM-L6-v2.
- Chunks are our timed chunks (500 chars, 50 overlap), not their semantic chunks.
- No visual captions (out of scope for this project), so no audio/visual fusion.
- The paper never says where the query window t_q comes from. We run it twice:
  without a window (nothing in the question gives one), and with an ORACLE window
  taken from the gold answer span, as a generous upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from core.chunking import TimedChunk, chunk_transcript
from core.transcript import Transcript

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOP_K = 10
RERANK_M = 8
FINAL_L = 4
WINDOW_TOLERANCE_S = 30.0


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _cross_encoder() -> CrossEncoder:
    return CrossEncoder(CROSS_ENCODER_MODEL)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: TimedChunk
    similarity: float
    rerank_score: float


class TemporalAwareRAGBaseline:
    def __init__(
        self,
        transcript: Transcript,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = TOP_K,
        rerank_m: int = RERANK_M,
        final_l: int = FINAL_L,
        window_tolerance: float = WINDOW_TOLERANCE_S,
    ) -> None:
        self.chunks = chunk_transcript(transcript, chunk_size, chunk_overlap)
        self.top_k, self.rerank_m, self.final_l = top_k, rerank_m, final_l
        self.window_tolerance = window_tolerance
        self.vectors = _embedder().encode([c.text for c in self.chunks], normalize_embeddings=True)

    def retrieve(self, question: str, window: tuple[float, float] | None = None) -> list[RetrievedChunk]:
        q = _embedder().encode([question], normalize_embeddings=True)[0]
        sims = self.vectors @ q
        top = [int(i) for i in np.argsort(-sims)[: self.top_k]]
        if window is not None:  # Eq. 22, applied to the top-K as in the paper
            lo, hi = window[0] - self.window_tolerance, window[1] + self.window_tolerance
            top = [i for i in top if self.chunks[i].start <= hi and self.chunks[i].end >= lo]
        candidates = top[: self.rerank_m]
        if not candidates:
            return []
        scores = _cross_encoder().predict([(question, self.chunks[i].text) for i in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[: self.final_l]
        chosen = [RetrievedChunk(self.chunks[i], float(sims[i]), float(s)) for i, s in ranked]
        return sorted(chosen, key=lambda r: r.chunk.start)  # temporal order (Eq. 27)

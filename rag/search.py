"""Keyword (BM25), semantic (embeddings) and hybrid (RRF) retrieval over chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunking import Chunk

# An embedder turns N texts into an (N, dim) float array. Injected so tests can use a fake one.
Embedder = Callable[[list[str]], np.ndarray]

MODES = ("keyword", "semantic", "hybrid")
RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009)
DEFAULT_EMBEDDING_MODEL = "minishlab/potion-base-8M"  # ~30 MB, CPU-only, no PyTorch


# Filler words that would otherwise make every chunk a weak keyword match.
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in into is it its "
    "me my no not of on or our so than that the their then there these they this to was we "
    "what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens without stopwords, so 'E1042' and 'e1042' match."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked lists of ids: score(id) = sum over lists of 1 / (k + rank), rank starting at 1.

    Uses only ranks, never raw scores, so BM25 scores and cosine similarities need no normalising.
    Ties are broken by id, so the result is deterministic.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    # Where each retriever ranked this chunk (1 = best), or None if it did not return it.
    ranks: dict[str, int | None] = field(default_factory=dict)


class HybridIndex:
    """Holds a BM25 index and an embedding matrix over the same chunks."""

    def __init__(self, chunks: list[Chunk], embed: Embedder):
        if not chunks:
            raise ValueError("Cannot build an index with no chunks")
        self.chunks = chunks
        self._embed = embed
        tokenized = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._token_sets = [set(tokens) for tokens in tokenized]
        self._vectors = _normalize(np.asarray(embed([c.text for c in chunks]), dtype=np.float32))

    def keyword_ranking(self, query: str, depth: int) -> list[tuple[int, float]]:
        """Top chunks by BM25. Chunks sharing no word with the query are left out."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        query_tokens = set(tokens)
        matched = [i for i, chunk_tokens in enumerate(self._token_sets) if query_tokens & chunk_tokens]
        order = sorted(matched, key=lambda i: (-scores[i], i))
        return [(i, float(scores[i])) for i in order[:depth]]

    def semantic_ranking(self, query: str, depth: int) -> list[tuple[int, float]]:
        """Top chunks by cosine similarity between query and chunk embeddings."""
        if not query.strip():
            return []
        query_vec = _normalize(np.asarray(self._embed([query]), dtype=np.float32))[0]
        sims = self._vectors @ query_vec
        order = sorted(range(len(self.chunks)), key=lambda i: (-sims[i], i))
        return [(i, float(sims[i])) for i in order[:depth]]

    def search(self, query: str, mode: str = "hybrid", k: int = 5) -> list[Hit]:
        """Return the top `k` hits for `query` using one of MODES."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got '{mode}'")
        if k <= 0 or not query.strip():
            return []

        # Hybrid fuses each retriever's own top-k. Fusing deeper lists lets weak matches that
        # appear low in *both* lists outrank a chunk one retriever put at #1; measured on the
        # sample docs, depth k beat depth 20 (see tests/test_retrieval_quality.py).
        keyword = self.keyword_ranking(query, k)
        semantic = self.semantic_ranking(query, k)
        ranks = {
            "keyword": {i: r for r, (i, _) in enumerate(keyword, start=1)},
            "semantic": {i: r for r, (i, _) in enumerate(semantic, start=1)},
        }

        if mode == "keyword":
            scored = keyword
        elif mode == "semantic":
            scored = semantic
        else:
            scored = reciprocal_rank_fusion([[i for i, _ in keyword], [i for i, _ in semantic]])

        return [
            Hit(
                chunk=self.chunks[i],
                score=score,
                ranks={name: ranks[name].get(i) for name in ("keyword", "semantic")},
            )
            for i, score in scored[:k]
        ]


def load_default_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embedder:
    """Load a small static embedding model (downloaded once, then cached by Hugging Face)."""
    from model2vec import StaticModel  # imported lazily: tests use a fake embedder

    model = StaticModel.from_pretrained(model_name)
    return lambda texts: model.encode(texts)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length so a dot product is cosine similarity. All-zero rows stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)

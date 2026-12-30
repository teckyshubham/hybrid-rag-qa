"""Retrieval quality with the real embedding model on the sample docs: a small evaluation.

Each question is paired with a phrase that only the correct passage contains. We measure
Recall@3: how often that passage is in the top 3. Skipped when the model cannot be loaded
(for example offline on a first run).
"""

from pathlib import Path

import pytest

from rag.chunking import chunk_documents
from rag.search import HybridIndex, load_default_embedder

pytestmark = pytest.mark.integration

SAMPLE_DIR = Path(__file__).parent.parent / "sample_docs"

# question -> phrase found only in the passage that answers it
EVAL_SET = {
    "What does E1042 mean?": "E1042",
    "Which code means the WAN cable is unplugged?": "E1042",
    "I forgot my login, how do I get back in?": "Reset password",
    "I can't sign in anymore": "Reset password",
    "How long until my money comes back after returning the router?": "Card refunds",
    "How long do refunds take?": "Card refunds",
    "Is dropping my router in water covered?": "water damage",
    "My internet is super slow": "Slow Wi-Fi",
    "Why is the light flashing red?": "overheated",
    "What happens if the firmware update breaks?": "E3307",
    "How many phones can connect at once?": "64 devices",
    "Can my kids change the wifi password?": "Household",
}


@pytest.fixture(scope="module")
def index() -> HybridIndex:
    try:
        embed = load_default_embedder()
    except Exception as error:  # no network / model not cached
        pytest.skip(f"embedding model unavailable: {error}")
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted(SAMPLE_DIR.glob("*.md"))}
    return HybridIndex(chunk_documents(docs), embed)


def rank_of_answer(index: HybridIndex, question: str, phrase: str, mode: str, k: int = 10) -> int | None:
    for rank, hit in enumerate(index.search(question, mode, k), start=1):
        if phrase in hit.chunk.text:
            return rank
    return None


def recall_at(index: HybridIndex, mode: str, cutoff: int = 3) -> float:
    found = sum(
        (r := rank_of_answer(index, q, phrase, mode, k=cutoff)) is not None and r <= cutoff
        for q, phrase in EVAL_SET.items()
    )
    return found / len(EVAL_SET)


def test_every_eval_phrase_is_in_exactly_one_document():
    docs = [p.read_text(encoding="utf-8") for p in SAMPLE_DIR.glob("*.md")]
    for phrase in set(EVAL_SET.values()):
        assert sum(phrase in d for d in docs) == 1, phrase


def test_hybrid_recall_at_3_is_perfect(index):
    assert recall_at(index, "hybrid") == 1.0


@pytest.mark.parametrize("mode", ["keyword", "semantic"])
def test_hybrid_is_at_least_as_good_as_each_single_mode(index, mode):
    assert recall_at(index, "hybrid") >= recall_at(index, mode)


def test_keyword_search_misses_a_pure_paraphrase(index):
    """The demo's point: no shared words, so BM25 cannot find it, but embeddings can."""
    question = "I forgot my login, how do I get back in?"
    assert rank_of_answer(index, question, "Reset password", "keyword", k=4) is None
    assert rank_of_answer(index, question, "Reset password", "semantic", k=4) == 1
    assert rank_of_answer(index, question, "Reset password", "hybrid", k=4) == 1


def test_exact_code_is_found_first_by_keyword_and_hybrid(index):
    for mode in ("keyword", "hybrid"):
        assert rank_of_answer(index, "What does E1042 mean?", "E1042", mode) == 1

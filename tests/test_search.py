import numpy as np
import pytest

from conftest import fake_embed
from rag.chunking import Chunk
from rag.search import MODES, HybridIndex, reciprocal_rank_fusion, tokenize


class TestTokenize:
    def test_lowercases_and_drops_punctuation(self):
        assert tokenize("Router, OVERHEATED!") == ["router", "overheated"]

    def test_keeps_codes_and_numbers(self):
        assert tokenize("Error E1042 after 5 days") == ["error", "e1042", "after", "5", "days"]

    def test_removes_stopwords(self):
        assert tokenize("How do I reset my password?") == ["reset", "password"]


class TestReciprocalRankFusion:
    def test_scores_follow_the_formula(self):
        fused = dict(reciprocal_rank_fusion([[1, 2], [2, 3]], k=60))
        assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
        assert fused[1] == pytest.approx(1 / 61)
        assert fused[3] == pytest.approx(1 / 62)

    def test_item_found_by_both_lists_wins(self):
        assert [i for i, _ in reciprocal_rank_fusion([[1, 2], [2, 3]])] == [2, 1, 3]

    def test_ties_are_broken_by_id_deterministically(self):
        assert [i for i, _ in reciprocal_rank_fusion([[7], [5]])] == [5, 7]

    def test_empty_inputs(self):
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []


class TestKeywordSearch:
    def test_finds_exact_code(self, index):
        hits = index.search("What is E1042?", "keyword", k=4)
        assert [h.chunk.id for h in hits] == [0]  # only the chunk containing the code

    def test_is_case_insensitive(self, index):
        assert index.search("e1042", "keyword", k=1)[0].chunk.id == 0

    def test_misses_paraphrase_with_no_shared_words(self, index):
        assert index.search("I forgot my login", "keyword", k=4) == []

    def test_stopword_only_query_finds_nothing(self, index):
        assert index.search("how do I", "keyword", k=4) == []


class TestSemanticSearch:
    def test_finds_paraphrase(self, index):
        assert index.search("I forgot my login", "semantic", k=4)[0].chunk.id == 1

    def test_scores_are_cosine_similarities_in_descending_order(self, index):
        scores = [h.score for h in index.search("refund to my card", "semantic", k=4)]
        assert scores == sorted(scores, reverse=True)
        assert all(-1.0 - 1e-6 <= s <= 1.0 + 1e-6 for s in scores)

    def test_zero_vectors_do_not_produce_nan(self):
        index = HybridIndex([Chunk(0, "a.md", "zzz qqq")], lambda texts: np.zeros((len(texts), 4)))
        assert not np.isnan(index.search("anything", "semantic", k=1)[0].score)


class TestHybridSearch:
    def test_combines_strengths_of_both(self, index):
        # The code is only findable by keyword, the paraphrase only by meaning.
        hits = index.search("E1042 or forgot login", "hybrid", k=2)
        assert {h.chunk.id for h in hits} == {0, 1}

    def test_reports_where_each_retriever_ranked_a_hit(self, index):
        top = index.search("E1042 unplugged cable", "hybrid", k=4)[0]
        assert top.chunk.id == 0
        assert top.ranks == {"keyword": 1, "semantic": 1}

    def test_rank_is_none_when_a_retriever_missed_the_chunk(self, index):
        hit = index.search("forgot login", "hybrid", k=4)[0]
        assert hit.chunk.id == 1
        assert hit.ranks["keyword"] is None and hit.ranks["semantic"] == 1

    def test_scores_are_rrf_scores_in_descending_order(self, index):
        scores = [h.score for h in index.search("red light card refund", "hybrid", k=4)]
        assert scores == sorted(scores, reverse=True)
        assert all(0 < s <= 2 / 61 for s in scores)  # at most rank 1 in both lists


class TestSearchContract:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_returns_at_most_k_hits(self, index, mode, k):
        assert len(index.search("red light card refund password cable", mode, k=k)) <= k

    @pytest.mark.parametrize("mode", MODES)
    def test_k_larger_than_corpus_is_fine(self, index, mode):
        hits = index.search("red light card refund password cable", mode, k=100)
        assert 0 < len(hits) <= 4
        assert len({h.chunk.id for h in hits}) == len(hits)  # no duplicates

    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("query", ["", "   "])
    def test_blank_query_returns_nothing(self, index, mode, query):
        assert index.search(query, mode) == []

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_returns_nothing(self, index, k):
        assert index.search("cable", "hybrid", k=k) == []

    def test_unknown_mode_raises(self, index):
        with pytest.raises(ValueError, match="mode must be one of"):
            index.search("cable", "fuzzy")

    def test_empty_corpus_raises(self):
        with pytest.raises(ValueError, match="no chunks"):
            HybridIndex([], fake_embed)

    def test_corpus_is_embedded_in_one_batch(self, chunks):
        calls = []

        def counting_embed(texts):
            calls.append(len(texts))
            return fake_embed(texts)

        index = HybridIndex(chunks, counting_embed)
        assert calls == [len(chunks)]
        index.search("cable", "semantic")
        assert calls == [len(chunks), 1]  # one more call, for the query only

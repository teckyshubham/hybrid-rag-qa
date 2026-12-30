import pytest

from rag.chunking import Chunk
from rag.search import Hit
from rag.ui import highlight, result_card


class TestHighlight:
    def test_marks_query_words_case_insensitively(self):
        assert highlight("The Red light", "red") == "The <mark>Red</mark> light"

    def test_marks_whole_words_only(self):
        assert highlight("bred red", "red") == "bred <mark>red</mark>"

    def test_ignores_stopwords_in_query(self):
        assert highlight("the cable", "the cable") == "the <mark>cable</mark>"

    def test_no_query_terms_returns_escaped_text(self):
        assert highlight("<b>hi</b>", "") == "&lt;b&gt;hi&lt;/b&gt;"

    def test_escapes_html_in_documents(self):
        out = highlight('<script>alert("x")</script> router', "router")
        assert "<script>" not in out
        assert out.endswith("<mark>router</mark>")

    @pytest.mark.parametrize("query", ["lt", "gt", "amp", "quot"])
    def test_never_breaks_html_entities(self, query):
        # Matching happens before escaping, so "lt" cannot match inside "&lt;".
        assert highlight('a < b & "c" > d', query) == "a &lt; b &amp; &quot;c&quot; &gt; d"

    def test_regex_characters_in_query_are_safe(self):
        assert highlight("c (test) [x]", "c++ (test) [x") == "<mark>c</mark> (<mark>test</mark>) [<mark>x</mark>]"


class TestResultCard:
    def make(self, ranks):
        return result_card(2, Hit(Chunk(0, "<evil>.md", "Red light"), 0.0328, ranks), "red")

    def test_shows_rank_source_score_and_highlight(self):
        card = self.make({"keyword": 1, "semantic": 3})
        assert '<span class="rank">2</span>' in card
        assert "&lt;evil&gt;.md" in card and "<evil>" not in card
        assert "score 0.033" in card
        assert "<mark>Red</mark> light" in card

    def test_badges_show_each_retrievers_rank(self):
        card = self.make({"keyword": 1, "semantic": 3})
        assert "Keyword #1" in card and "Semantic #3" in card

    def test_missing_rank_shows_dash(self):
        card = self.make({"keyword": None, "semantic": 2})
        assert 'class="badge missing">🔤 Keyword —' in card

"""HTML and CSS for the Streamlit page. Kept apart from app.py so it can be unit-tested."""

from __future__ import annotations

import html
import re

from rag.search import Hit, tokenize

MODE_LABELS = {"keyword": "🔤 Keyword", "semantic": "🧠 Semantic", "hybrid": "⚡ Hybrid"}
MODE_HELP = {
    "keyword": "BM25: matches exact words. Great for codes, names and rare terms.",
    "semantic": "Embeddings: matches meaning. Finds paraphrases with no shared words.",
    "hybrid": "Both, fused with Reciprocal Rank Fusion. Usually the best of each.",
}


def highlight(text: str, query: str) -> str:
    """Wrap words of `text` that appear in the query in <mark>, HTML-escaping everything.

    Matching runs on the raw text and each piece is escaped afterwards, so a query word such
    as "lt" can never match inside an escape sequence like "&lt;". Document text is untrusted.
    """
    terms = sorted(set(tokenize(query)), key=len, reverse=True)
    if not terms:
        return html.escape(text)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)
    parts = pattern.split(text)  # with one capture group, odd positions are the matches
    return "".join(
        f"<mark>{html.escape(part)}</mark>" if i % 2 else html.escape(part) for i, part in enumerate(parts)
    )


def result_card(rank: int, hit: Hit, query: str) -> str:
    """One search result as an HTML card, showing where each retriever ranked it."""
    badges = "".join(
        f'<span class="badge {name}">{MODE_LABELS[name]} #{r}</span>'
        if (r := hit.ranks.get(name))
        else f'<span class="badge missing">{MODE_LABELS[name]} —</span>'
        for name in ("keyword", "semantic")
    )
    return f"""
<div class="card">
  <div class="card-head">
    <span class="rank">{rank}</span>
    <span class="source">📄 {html.escape(hit.chunk.source)}</span>
    <span class="score">score {hit.score:.3f}</span>
  </div>
  <div class="card-body">{highlight(hit.chunk.text, query)}</div>
  <div class="badges">{badges}</div>
</div>"""


CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
  border-radius: 18px; padding: 1.6rem 2rem; color: white; margin-bottom: 1.4rem;
  box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
}
.hero h1 { color: white; font-size: 2rem; margin: 0 0 .3rem 0; padding: 0; }
.hero p { margin: 0; opacity: .92; font-size: 1.02rem; }
.card {
  border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: .9rem 1.1rem;
  margin-bottom: .8rem; background: rgba(128,128,128,.04);
  transition: transform .12s ease, box-shadow .12s ease;
}
.card:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(0,0,0,.08); }
.card-head { display: flex; align-items: center; gap: .6rem; margin-bottom: .45rem; }
.rank {
  background: #4f46e5; color: white; border-radius: 50%; width: 1.6rem; height: 1.6rem;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem;
}
.source { font-weight: 600; }
.score { margin-left: auto; font-family: monospace; font-size: .8rem; opacity: .65; }
.card-body { font-size: .93rem; line-height: 1.55; }
.card-body mark { background: #fde68a; color: #111; padding: 0 .15rem; border-radius: 3px; }
.badges { margin-top: .55rem; display: flex; gap: .4rem; flex-wrap: wrap; }
.badge { font-size: .74rem; padding: .12rem .55rem; border-radius: 999px; font-weight: 600; }
.badge.keyword { background: #dbeafe; color: #1e40af; }
.badge.semantic { background: #ede9fe; color: #5b21b6; }
.badge.missing { background: rgba(128,128,128,.12); color: #888; }
.col-title { font-weight: 700; font-size: 1.05rem; margin-bottom: .1rem; }
.col-help { font-size: .8rem; opacity: .7; margin-bottom: .7rem; min-height: 2.2rem; }
</style>
"""

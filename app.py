"""Hybrid Search Q&A: ask questions about your documents and compare retrieval modes.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag import llm, search
from rag.chunking import SUPPORTED_EXTENSIONS, chunk_documents, read_file
from rag.ui import CSS, MODE_HELP, MODE_LABELS, result_card

SAMPLE_DIR = Path(__file__).parent / "sample_docs"
EXAMPLE_QUESTIONS = [
    "What does error E1042 mean?",  # exact code: keyword search shines
    "I forgot my login, how do I get back in?",  # paraphrase: semantic search shines
    "How long until my money comes back after returning the router?",  # keyword ranks it low
]
COMPARE = "compare"


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads ~30 MB)…")
def get_embedder() -> search.Embedder:
    return search.load_default_embedder()


@st.cache_resource(show_spinner="Indexing documents…", max_entries=8)
def build_index(docs: tuple[tuple[str, str], ...], chunk_size: int, overlap: int) -> search.HybridIndex:
    return search.HybridIndex(chunk_documents(dict(docs), chunk_size, overlap), get_embedder())


def load_documents(uploads, include_samples: bool) -> dict[str, str]:
    docs: dict[str, str] = {}
    if include_samples:
        for path in sorted(SAMPLE_DIR.glob("*.md")):
            docs[path.name] = path.read_text(encoding="utf-8")
    for upload in uploads or []:
        try:
            text = read_file(upload.name, upload.getvalue())
        except Exception as error:  # a broken file must not take the whole app down
            st.sidebar.error(f"Could not read {upload.name}: {error}")
            continue
        if text.strip():
            docs[upload.name] = text
        else:
            st.sidebar.warning(f"{upload.name} has no extractable text (is it a scanned PDF?).")
    return docs


def render_answer(query: str, hits: list[search.Hit]) -> None:
    """Stream Claude's answer once per (question, passages); reruns reuse the saved text."""
    cache: dict = st.session_state.setdefault("answers", {})
    key = (query, tuple(hit.chunk.id for hit in hits))
    with st.container(border=True):
        st.markdown("#### ✨ Answer")
        if key in cache:
            st.markdown(cache[key])
            return
        try:
            cache[key] = st.write_stream(llm.stream_answer(query, hits))
        except Exception as error:
            st.warning(llm.explain_error(error), icon="🔑")


def render_results(hits: list[search.Hit], query: str) -> None:
    if not hits:
        st.caption("No passages found.")
    for rank, hit in enumerate(hits, start=1):
        st.markdown(result_card(rank, hit, query), unsafe_allow_html=True)


def set_query(question: str) -> None:
    st.session_state.query = question


# ---------- Page ----------
st.set_page_config(page_title="Hybrid Search Q&A", page_icon="⚡", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """<div class="hero"><h1>⚡ Hybrid Search Q&A</h1>
    <p>Ask questions about your documents. Compare keyword, semantic and hybrid retrieval side by side.</p></div>""",
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("📚 Documents")
    uploads = st.file_uploader(
        "Upload files", type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS], accept_multiple_files=True
    )
    include_samples = st.toggle(
        "Include sample docs", value=True, key="include_samples", help="Three short docs about a fictional router.")

    st.header("⚙️ Settings")
    top_k = st.slider("Results to show", 1, 10, 4, key="top_k")
    use_llm = st.toggle(
        "Generate AI answer", value=True, key="use_llm", help="Uses Claude to answer from the retrieved passages.")
    with st.expander("Chunking"):
        chunk_size = st.slider("Chunk size (words)", 20, 300, 60, step=10)
        overlap = st.slider("Overlap (words)", 0, chunk_size // 2, min(15, chunk_size // 2), step=5)

docs = load_documents(uploads, include_samples)
if not docs:
    st.info("👈 Upload a .txt, .md or .pdf file, or turn on the sample docs to get started.")
    st.stop()

index = build_index(tuple(sorted(docs.items())), chunk_size, overlap)
with st.sidebar:
    left, right = st.columns(2)
    left.metric("Documents", len(docs))
    right.metric("Chunks", len(index.chunks))

# ---------- Search ----------
mode = st.segmented_control(
    "Search mode",
    options=[*search.MODES, COMPARE],
    format_func=lambda m: "🆚 Compare all" if m == COMPARE else MODE_LABELS[m],
    default="hybrid",
)
mode = mode or "hybrid"  # clicking the selected option again clears it
st.caption("Runs all three side by side." if mode == COMPARE else MODE_HELP[mode])

query = st.text_input(
    "Ask a question", key="query", placeholder="e.g. What does the blinking red light mean?"
).strip()

if include_samples:
    st.caption("Try an example:")
    for column, question in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        column.button(question, on_click=set_query, args=(question,), use_container_width=True)

if not query:
    st.stop()

if mode == COMPARE:
    results = {m: index.search(query, m, top_k) for m in search.MODES}
    if use_llm:
        render_answer(query, results["hybrid"])
    for column, m in zip(st.columns(3), search.MODES):
        with column:
            st.markdown(f'<div class="col-title">{MODE_LABELS[m]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="col-help">{MODE_HELP[m]}</div>', unsafe_allow_html=True)
            render_results(results[m], query)
else:
    hits = index.search(query, mode, top_k)
    if use_llm:
        render_answer(query, hits)
    st.markdown("#### 🔎 Retrieved passages")
    render_results(hits, query)

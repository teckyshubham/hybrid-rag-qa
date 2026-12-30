"""End-to-end tests of the Streamlit page, run headless with Streamlit's AppTest.

The embedding model is replaced by the fake embedder and Claude by a fake answer stream,
so these tests are fast and need no network or credentials.
"""

from pathlib import Path

import anthropic
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import fake_embed
from rag import llm, search

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def answers(monkeypatch):
    """Replace Claude with a fake; returns the list of questions it was asked."""
    asked = []

    def fake_stream_answer(question, hits, client=None):
        asked.append(question)
        yield f"Fake answer from {len(hits)} passages [1]"

    monkeypatch.setattr(llm, "stream_answer", fake_stream_answer)
    return asked


@pytest.fixture
def app(monkeypatch, answers) -> AppTest:
    monkeypatch.setattr(search, "load_default_embedder", lambda: fake_embed)
    st.cache_resource.clear()  # never reuse an index or embedder from another test
    # Generous timeout: the first run on a cold machine spends a while compiling Streamlit.
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def page_html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def card_count(at: AppTest) -> int:
    return page_html(at).count('<div class="card">')


def ask(at: AppTest, question: str) -> AppTest:
    at.text_input(key="query").set_value(question).run()
    assert not at.exception
    return at


def test_first_load_shows_sample_docs_and_no_results(app):
    assert "Hybrid Search Q&A" in page_html(app)
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Documents"] == "3"
    assert int(metrics["Chunks"]) > 3
    assert card_count(app) == 0
    assert app.segmented_control[0].value == "hybrid"


def test_question_shows_answer_and_top_k_results(app, answers):
    ask(app, "What does error E1042 mean?")
    assert card_count(app) == 4  # default "Results to show"
    assert "E1042" in page_html(app)
    assert answers == ["What does error E1042 mean?"]
    assert any("Fake answer from 4 passages" in m.value for m in app.markdown)


def test_example_button_fills_in_the_question(app):
    app.button[0].click().run()
    assert app.text_input(key="query").value == "What does error E1042 mean?"
    assert card_count(app) == 4


def test_results_slider_changes_number_of_cards(app):
    ask(app, "router light")
    app.slider(key="top_k").set_value(2).run()
    assert card_count(app) == 2


@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_each_mode_renders(app, mode):
    app.segmented_control[0].set_value(mode).run()
    ask(app, "refund card")
    assert not app.exception
    assert card_count(app) >= 1


def test_compare_mode_shows_three_columns(app, answers):
    app.segmented_control[0].set_value("compare").run()
    ask(app, "refund card password cable")
    html = page_html(app)
    for title in ("🔤 Keyword", "🧠 Semantic", "⚡ Hybrid"):
        assert f'<div class="col-title">{title}</div>' in html
    assert answers == ["refund card password cable"]  # one answer, not three


def test_answer_is_not_regenerated_on_rerun(app, answers):
    ask(app, "What does error E1042 mean?")
    app.run()  # reruns happen on every widget change
    app.run()
    assert answers == ["What does error E1042 mean?"]
    assert any("Fake answer" in m.value for m in app.markdown)  # shown from the saved copy


def test_ai_answer_can_be_turned_off(app, answers):
    app.toggle(key="use_llm").set_value(False).run()
    ask(app, "cable")
    assert answers == []
    assert card_count(app) > 0


def test_claude_error_shows_friendly_warning(app, monkeypatch):
    def failing(question, hits, client=None):
        raise anthropic.CredentialsError("no config")
        yield  # makes this a generator, like the real function

    monkeypatch.setattr(llm, "stream_answer", failing)
    ask(app, "cable")
    assert not app.exception
    assert any("ant auth login" in w.value for w in app.warning)
    assert card_count(app) > 0  # search results still shown


def test_no_documents_shows_getting_started_message(app):
    app.toggle(key="include_samples").set_value(False).run()  # "Include sample docs" off, nothing uploaded
    assert any("Upload a .txt, .md or .pdf" in i.value for i in app.info)
    assert card_count(app) == 0


def test_uploaded_file_is_searchable(app):
    app.toggle(key="include_samples").set_value(False).run()
    app.file_uploader[0].upload("menu.txt", b"Our pizza oven reaches 450 degrees.", "text/plain").run()
    assert {m.label: m.value for m in app.metric}["Documents"] == "1"
    ask(app, "pizza oven")
    assert "menu.txt" in page_html(app)


def test_unreadable_upload_shows_error_and_app_keeps_working(app):
    app.file_uploader[0].upload("broken.pdf", b"not really a pdf", "application/pdf").run()
    assert not app.exception
    assert any("Could not read broken.pdf" in e.value for e in app.sidebar.error)
    assert {m.label: m.value for m in app.metric}["Documents"] == "3"  # samples still loaded

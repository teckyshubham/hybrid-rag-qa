from types import SimpleNamespace
from unittest.mock import Mock

import anthropic
import httpx2
import pytest

from rag import llm
from rag.chunking import Chunk
from rag.search import Hit

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def hits() -> list[Hit]:
    return [
        Hit(Chunk(0, "a.md", "Error E1042 means the cable is unplugged."), 0.03),
        Hit(Chunk(5, "b.md", "Refunds take 5 to 7 days."), 0.02),
    ]


class FakeStream:
    def __init__(self, pieces, stop_reason):
        self.text_stream = iter(pieces)
        self._stop_reason = stop_reason

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return SimpleNamespace(stop_reason=self._stop_reason)


class FakeClient:
    """Stands in for anthropic.Anthropic and records what was sent."""

    def __init__(self, pieces=("Hello", " world"), stop_reason="end_turn"):
        self.calls = []
        stream = lambda **kwargs: self.calls.append(kwargs) or FakeStream(pieces, stop_reason)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=stream))


class TestBuildPrompt:
    def test_numbers_sources_in_order_with_file_names(self):
        prompt = llm.build_prompt("What is E1042?", hits())
        assert "[1] (from a.md)\nError E1042" in prompt
        assert "[2] (from b.md)\nRefunds" in prompt
        assert prompt.index("[1]") < prompt.index("[2]")

    def test_question_comes_after_sources(self):
        prompt = llm.build_prompt("What is E1042?", hits())
        assert prompt.endswith("Question: What is E1042?")
        assert prompt.index("</sources>") < prompt.index("Question:")


class TestStreamAnswer:
    def test_yields_text_as_it_streams(self):
        assert list(llm.stream_answer("q", hits(), client=FakeClient())) == ["Hello", " world"]

    def test_sends_expected_request(self):
        client = FakeClient()
        list(llm.stream_answer("What is E1042?", hits(), client=client))
        (call,) = client.calls
        assert call["model"] == "claude-opus-5-5"
        assert call["system"] == llm.SYSTEM_PROMPT
        assert call["messages"] == [{"role": "user", "content": llm.build_prompt("What is E1042?", hits())}]
        assert call["betas"] == [llm.FALLBACK_BETA] and call["fallbacks"] == "default"
        assert call["max_tokens"] >= 1024

    def test_no_hits_skips_the_api_call(self):
        client = Mock()
        answer = "".join(llm.stream_answer("q", [], client=client))
        assert "No matching passages" in answer
        client.assert_not_called()
        assert client.method_calls == []

    @pytest.mark.parametrize(
        ("stop_reason", "note"), [("refusal", "declined"), ("max_tokens", "cut off"), ("end_turn", None)]
    )
    def test_reports_why_an_answer_stopped_early(self, stop_reason, note):
        answer = "".join(llm.stream_answer("q", hits(), client=FakeClient(stop_reason=stop_reason)))
        if note:
            assert answer.startswith("Hello world") and note in answer
        else:
            assert answer == "Hello world"


def status_error(cls, code):
    return cls("boom", response=httpx2.Response(code, request=REQUEST), body=None)


class TestExplainError:
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (anthropic.CredentialsError("no config"), "No Claude credentials"),
            (status_error(anthropic.AuthenticationError, 401), "rejected the credentials"),
            (status_error(anthropic.PermissionDeniedError, 403), "not allowed"),
            (status_error(anthropic.RateLimitError, 429), "Rate limited"),
            (status_error(anthropic.InternalServerError, 500), "(500)"),
            (anthropic.APIConnectionError(request=REQUEST), "Could not reach"),
            (anthropic.APITimeoutError(request=REQUEST), "Could not reach"),
            (ValueError("weird"), "Unexpected error: weird"),
        ],
    )
    def test_maps_errors_to_actionable_messages(self, error, expected):
        assert expected in llm.explain_error(error)

    def test_credential_messages_say_how_to_sign_in(self):
        message = llm.explain_error(anthropic.CredentialsError("x"))
        assert "ant auth login" in message and "ANTHROPIC_API_KEY" in message

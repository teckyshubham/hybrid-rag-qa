"""Generate a grounded, cited answer from retrieved chunks with Claude."""

from __future__ import annotations

from typing import Iterator

import anthropic

from rag.search import Hit

MODEL = "claude-opus-5-5"
# Re-runs the request on a fallback model if a safety classifier declines it.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
Cite every claim with its source number in square brackets, like [1] or [2][3].
If the sources do not contain the answer, say so plainly instead of guessing.
Be concise: a few sentences or a short list."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[{n}] (from {hit.chunk.source})\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1)
    )
    return f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}"


def stream_answer(question: str, hits: list[Hit], client: anthropic.Anthropic | None = None) -> Iterator[str]:
    """Yield the answer text piece by piece as Claude writes it."""
    if not hits:
        yield "No matching passages were found, so there is nothing to answer from."
        return

    client = client or anthropic.Anthropic()
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
        output_config={"effort": "low"},  # short answers over given text need little reasoning
        betas=[FALLBACK_BETA],
        fallbacks="default",
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()

    if final.stop_reason == "refusal":
        yield "\n\n_The model declined to answer this question._"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_The answer was cut off because it reached the length limit._"


def explain_error(error: Exception) -> str:
    """Turn an SDK error into a short message a user can act on."""
    sign_in = "Run `ant auth login` in a terminal, or set the `ANTHROPIC_API_KEY` environment variable."
    if isinstance(error, anthropic.CredentialsError):
        return f"No Claude credentials were found. {sign_in}"
    if isinstance(error, anthropic.AuthenticationError):
        return f"Claude rejected the credentials. {sign_in}"
    if isinstance(error, anthropic.PermissionDeniedError):
        return "These credentials are not allowed to use this model."
    if isinstance(error, anthropic.RateLimitError):
        return "Rate limited by the Claude API. Wait a moment and try again."
    if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
        return "Could not reach the Claude API. Check your internet connection."
    if isinstance(error, anthropic.APIStatusError):
        return f"The Claude API returned an error ({error.status_code}): {error.message}"
    if isinstance(error, anthropic.AnthropicError):
        return f"Claude API error: {error}"
    return f"Unexpected error: {error}"

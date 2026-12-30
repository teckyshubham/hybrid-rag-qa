"""Shared fixtures. Unit tests use a tiny, deterministic fake embedder: no model download, no network."""

import numpy as np
import pytest

from rag.chunking import Chunk
from rag.search import HybridIndex, tokenize

# Each set is one "meaning". A text's fake embedding counts its words in each set, so texts that
# use *different* words for the same idea (login / password) land close together, as with a real model.
CONCEPTS = [
    {"password", "login", "forgot", "sign", "credentials"},
    {"refund", "refunds", "money", "card", "payment"},
    {"cable", "wan", "unplugged", "wire", "error"},
    {"red", "overheated", "hot", "light", "blinking"},
]


def fake_embed(texts: list[str]) -> np.ndarray:
    return np.array(
        [[sum(token in concept for token in tokenize(text)) for concept in CONCEPTS] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(0, "troubleshooting.md", "Error E1042 means the WAN cable is unplugged."),
        Chunk(1, "account.md", "To reset your password open the app and tap Reset password."),
        Chunk(2, "returns.md", "Refunds reach your card within 5 to 7 business days."),
        Chunk(3, "troubleshooting.md", "A blinking red light means the router overheated."),
    ]


@pytest.fixture
def index(chunks) -> HybridIndex:
    return HybridIndex(chunks, fake_embed)

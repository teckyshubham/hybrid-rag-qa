"""Turn uploaded files into small, overlapping text chunks."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf")


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str  # file name the chunk came from
    text: str


def read_file(name: str, data: bytes) -> str:
    """Extract plain text from a .txt, .md or .pdf file's bytes."""
    ext = Path(name).suffix.lower()
    if ext in (".txt", ".md"):
        return data.decode("utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader  # imported lazily: only needed for PDFs

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Unsupported file type '{ext}'. Use one of: {', '.join(SUPPORTED_EXTENSIONS)}")


def split_text(text: str, chunk_size: int = 60, overlap: int = 15) -> list[str]:
    """Split text into windows of `chunk_size` words, each sharing `overlap` words with the previous one.

    Overlap keeps a sentence that straddles a boundary findable from either side.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):  # this window reached the end
            break
    return chunks


def chunk_documents(docs: dict[str, str], chunk_size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Chunk every document; chunk ids are unique across all documents."""
    chunks: list[Chunk] = []
    for source, text in docs.items():
        for piece in split_text(text, chunk_size, overlap):
            chunks.append(Chunk(id=len(chunks), source=source, text=piece))
    return chunks

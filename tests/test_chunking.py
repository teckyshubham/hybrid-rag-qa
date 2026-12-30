import pytest

from rag.chunking import chunk_documents, read_file, split_text


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


class TestSplitText:
    def test_windows_step_by_size_minus_overlap(self):
        assert split_text(words(10), chunk_size=4, overlap=1) == [
            "w0 w1 w2 w3",
            "w3 w4 w5 w6",
            "w6 w7 w8 w9",
        ]

    def test_consecutive_chunks_share_exactly_overlap_words(self):
        pieces = [p.split() for p in split_text(words(50), chunk_size=10, overlap=3)]
        for previous, current in zip(pieces, pieces[1:]):
            assert previous[-3:] == current[:3]

    def test_every_word_is_covered_and_last_word_ends_last_chunk(self):
        pieces = split_text(words(53), chunk_size=10, overlap=3)
        covered = {w for p in pieces for w in p.split()}
        assert covered == set(words(53).split())
        assert pieces[-1].split()[-1] == "w52"

    def test_no_redundant_tail_chunk(self):
        # 8 words, size 4, overlap 2: windows at 0, 2, 4 -> the window at 4 already reaches the end.
        assert len(split_text(words(8), chunk_size=4, overlap=2)) == 3

    def test_zero_overlap_gives_disjoint_chunks(self):
        assert split_text(words(6), chunk_size=3, overlap=0) == ["w0 w1 w2", "w3 w4 w5"]

    def test_short_text_is_one_chunk(self):
        assert split_text("just three words", chunk_size=60, overlap=15) == ["just three words"]

    def test_whitespace_is_normalised(self):
        assert split_text("a\n\n  b\tc", chunk_size=60, overlap=0) == ["a b c"]

    @pytest.mark.parametrize("text", ["", "   ", "\n\t"])
    def test_empty_text_gives_no_chunks(self, text):
        assert split_text(text) == []

    @pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (5, 5), (5, 6), (5, -1)])
    def test_invalid_parameters_raise(self, size, overlap):
        with pytest.raises(ValueError):
            split_text("some text", chunk_size=size, overlap=overlap)


class TestChunkDocuments:
    def test_ids_are_unique_and_sequential_across_documents(self):
        chunks = chunk_documents({"a.md": words(10), "b.md": words(10)}, chunk_size=4, overlap=1)
        assert [c.id for c in chunks] == list(range(len(chunks)))

    def test_each_chunk_keeps_its_source(self):
        chunks = chunk_documents({"a.md": "alpha text", "b.md": "beta text"})
        assert [(c.source, c.text) for c in chunks] == [("a.md", "alpha text"), ("b.md", "beta text")]

    def test_empty_document_is_skipped(self):
        assert chunk_documents({"empty.md": "", "a.md": "hello"})[0].source == "a.md"


def make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF containing `text` (no PDF-writing library needed)."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref_at)
    return out


class TestReadFile:
    @pytest.mark.parametrize("name", ["notes.txt", "notes.md", "NOTES.MD"])
    def test_reads_text_files(self, name):
        assert read_file(name, "héllo wörld".encode()) == "héllo wörld"

    def test_invalid_utf8_is_replaced_not_fatal(self):
        assert read_file("bad.txt", b"ok \xff ok") == "ok \ufffd ok"

    def test_reads_pdf_text(self):
        assert "Router manual page one" in read_file("manual.pdf", make_pdf("Router manual page one"))

    @pytest.mark.parametrize("name", ["image.png", "data.docx", "no_extension"])
    def test_unsupported_type_raises(self, name):
        with pytest.raises(ValueError, match="Unsupported file type"):
            read_file(name, b"data")

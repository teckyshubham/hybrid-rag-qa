# ⚡ Hybrid Search Q&A

A small RAG (retrieval-augmented generation) app. Upload documents, ask a question, and see how
**keyword search**, **semantic search**, and **hybrid search** retrieve different passages.
Claude then writes a cited answer from the passages that were retrieved.

## How it works

```
documents ─► chunks (60-word windows, 15-word overlap)
                 │
     ┌───────────┴────────────┐
  BM25 keyword index     embedding vectors (model2vec, CPU-only)
     │  exact words           │  meaning
     └───────────┬────────────┘
        Reciprocal Rank Fusion: score = Σ 1 / (60 + rank)
                 │
        top-k passages ─► Claude ─► answer with [1] [2] citations
```

| Mode | Good at | Misses |
|---|---|---|
| 🔤 Keyword (BM25) | exact codes, names, rare terms (`E1042`) | paraphrases ("forgot my login") |
| 🧠 Semantic | paraphrases, meaning | exact identifiers it has never seen |
| ⚡ Hybrid (RRF) | both: fuses the two ranked lists | — |

Each result card shows where *each* retriever ranked that passage, so you can see why hybrid search chose it.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...   (optional: only needed for AI answers)
streamlit run app.py
```

Search works without Claude credentials. The AI answer shows a hint if none are set.

## Project layout

```
app.py              Streamlit page (UI only)
rag/chunking.py     read .txt/.md/.pdf and split into overlapping chunks
rag/search.py       BM25, embeddings, RRF fusion, HybridIndex
rag/llm.py          streams a cited answer from Claude
rag/ui.py           result-card HTML, highlighting, CSS
sample_docs/        three short docs about a fictional router
tests/              unit, UI (Streamlit AppTest) and retrieval-quality tests
```

## Tests

```bash
pytest                      # everything
pytest -m "not integration" # fast: no model download
```

- **Unit tests** use a deterministic fake embedder, so they need no network.
- **UI tests** run the real Streamlit page headlessly (with fake embeddings and a fake Claude) and cover
  each search mode, compare mode, uploads, broken files, error messages, and answer caching.
- **Retrieval-quality tests** run the real embedding model on 12 labelled questions and check Recall@3.

## Measured result (sample docs, 12 questions, Recall@3)

| Keyword | Semantic | Hybrid |
|---|---|---|
| 10 / 12 | 11 / 12 | **12 / 12** |

A design decision came out of this measurement. Fusing each retriever's top-**k** list worked better than
fusing deep lists (top-20). With deep lists, weak keyword matches that appear low in *both* lists outrank
a passage that semantic search placed at #1.

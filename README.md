# RAG Pipeline Visualizer

An interactive Streamlit app for learning and inspecting the complete RAG pipeline. It exposes four connected modes: **Index & retrieve**, **Augment**, **Generate**, and **Chat**.

🚀 **Live demo:** [Streamlit Cloud](https://rag-pipeline-visualizer-ujyfguk32cje8k6hmf6xsy.streamlit.app/)

## Features

- **Four inspectable modes** — index/retrieve, prompt construction, generation, and cited chat.
- **Dense + hybrid retrieval** — Chroma similarity search plus BM25 keyword search, fused with Reciprocal Rank Fusion.
- **Optional reranking** — FlashRank ONNX cross-encoder (`ms-marco-TinyBERT-L-2-v2`); no torch, no extra service.
- **Rank comparison** — see dense rank, keyword rank, RRF score, and rerank score for every retrieved chunk.
- **Three embedding views** — 3D map, semantic network, and 2D connections, with retrieved chunks and the query projected into the same space.
- **GPT-6 Luna generation** — reasoning effort None / Low / Medium / High; no sampling temperature.
- **Cited chat** — follow-up questions are rewritten into standalone queries, then answered with the same retrieval and sources.
- **Local or cloud embeddings** — `all-MiniLM-L6-v2` by default, or OpenAI `text-embedding-3-large`.
- **Native theming** — Cobalt & Parchment light and dark themes, no custom CSS.
- **Streamlit Cloud ready** — session-only Chroma, secrets fallback, and a lightweight ONNX reranker.

## Quick start

### 1. Install

```bash
git clone https://github.com/mcikalmerdeka/rag-pipeline-visualizer.git
cd rag-pipeline-visualizer
uv sync
```

Python 3.14 is required.

### 2. Configure credentials

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-proj-...
# Optional: default embedding model
# RAGVIZ_EMBEDDING=openai:text-embedding-3-large
```

Get a key from [OpenAI Platform](https://platform.openai.com/api-keys).

### 3. Run

```bash
uv run streamlit run app.py
```

Open `http://localhost:8501`.

## Models and retrieval

### Language model

| Model      | Provider | Model ID     | Effort levels           | Default |
| ---------- | -------- | ------------ | ----------------------- | ------- |
| GPT-6 Luna | OpenAI   | `gpt-6-luna` | None, Low, Medium, High | Low     |

The app sends `reasoning_effort` and does not send `temperature`. Higher effort levels are slower and cost more.

### Embeddings

| Key                             | Label                   | Provider | Model                    | Dimensions |
| ------------------------------- | ----------------------- | -------- | ------------------------ | ---------- |
| `local:all-MiniLM-L6-v2`        | MiniLM-L6 (local, fast) | local    | `all-MiniLM-L6-v2`       | 384        |
| `openai:text-embedding-3-large` | OpenAI 3-large (cloud)  | OpenAI   | `text-embedding-3-large` | 3072       |

Local MiniLM is the default and works without an API key. Set `RAGVIZ_EMBEDDING=openai:text-embedding-3-large` to start with cloud embeddings.

### Retrieval

- **Dense** — Chroma cosine similarity only.
- **Hybrid** — dense + BM25, fused with Reciprocal Rank Fusion (`k=60`).
- **Rerank** — FlashRank cross-encoder reorders the top candidates; failures fall back to the fused order with a visible note.

The sidebar controls the mode and rerank toggle. Stage 1 and Chat use the same settings.

## How to use

1. **Index & retrieve** — paste text, upload a file, or load a sample; press **Build index**.
2. **Query** — ask a question, choose top-k, and inspect the rank comparison and source chunks.
3. **Visualize** — switch between the 3D map, semantic network, and 2D connections.
4. **Augment** — edit the system prompt and inspect the exact assembled prompt.
5. **Generate** — call GPT-6 Luna and review the answer, token usage, and raw call.
6. **Chat** — ask follow-ups; each answer carries its sources and the rewritten standalone query.

Changing the embedding model, chunk settings, or source marks the index stale. Rebuild before retrieving or chatting.

## Supported formats

| Format | Extensions                                                | Notes                                                   |
| ------ | --------------------------------------------------------- | ------------------------------------------------------- |
| PDF    | `.pdf`                                                    | Page-aware citations                                    |
| Word   | `.docx`                                                   | Paragraphs, tables, and sections                        |
| Text   | `.txt`                                                    | UTF-8, including BOM                                    |
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.tiff`, `.webp` | Indexed as descriptive placeholders; no vision analysis |

Legacy `.doc` files are not supported; save them as `.docx` first.

## Project structure

```
app.py                     # composition root and stage dispatch
ragviz/
  config.py                # paths, constants, samples, secrets
  logging_config.py        # console + best-effort file logging
  prompts.py               # system, RAG, condense prompts
  models.py                # embedding + LLM registries and builders
  runtime.py               # cached Streamlit resources
  documents.py             # loaders, metadata, chunking
  store.py                 # session-scoped Chroma dense store
  retrieval.py             # BM25, RRF, FlashRank reranker
  pipeline.py              # index, retrieve, prompt, generate
  chat.py                  # history conversion and condensation
  visuals.py               # reduction + scatter figures
  network.py               # semantic neighbors + network graph
  session.py               # state defaults and resets
  ui.py                    # shared presentation helpers
  views/
    index.py               # stage 1
    augment.py             # stage 2
    generate.py            # stage 3
    chat.py                # stage 4
    about.py               # sidebar model card
tests/                     # pytest suite
.streamlit/config.toml     # Cobalt & Parchment theme
```

## Streamlit Cloud deployment

1. Push the repository to GitHub.
2. Create a Streamlit Cloud app with `app.py` as the entry point.
3. Add Secrets:

```toml
OPENAI_API_KEY = "sk-proj-..."
RAGVIZ_EMBEDDING = "openai:text-embedding-3-large"
```

4. Reboot the app.

Notes:

- The Chroma index is **session-only**; each browser session gets its own collection and rebuilds on reload.
- Setting `RAGVIZ_EMBEDDING` to the OpenAI model avoids loading torch on Cloud.
- FlashRank downloads a ~4 MB ONNX model to `data/rerank_cache/` on first rerank; the cache is ephemeral.
- Uploaded files are processed in memory and are not written to disk.

## Testing and linting

```bash
uv run pytest
uv run ruff check .
```

The test suite covers document loading, chunking, embeddings, the Chroma store, BM25/RRF/reranking, prompt construction, generation usage extraction, chat condensation, visualization guards, session resets, and Streamlit smoke tests.

## Limitations

- The index lasts for the current browser session only.
- No external web search fallback.
- No vision-model image analysis.
- No streaming responses.
- Retrieval quality depends on document structure, chunking, and the embedding model.
- Answers can be wrong; citations show the evidence to verify.
- FlashRank reranking is local and optional; disabling it falls back to dense or fused ranking.

## Author

Developed by **Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)

## License

MIT — see [LICENCE](LICENCE).

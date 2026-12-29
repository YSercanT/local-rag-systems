# Local RAG Systems

A local, multi-strategy Retrieval-Augmented Generation (RAG) playground. Upload your documents, pick a retrieval strategy, and ask questions — everything runs on your own machine with [Ollama](https://ollama.com), no cloud API required.

The goal of the project is to compare RAG architectures side by side and make it visible *how* each one finds its answer.

## Strategies

| Strategy | How it works |
|---|---|
| **Naive RAG** | Embeds the question, retrieves the top-k most similar chunks from the vector store, and passes them to the LLM. |
| **Advanced RAG** | Retrieves a wide candidate set (k=50), then re-ranks it with a cross-encoder and keeps only the best chunks. |
| **Agentic RAG** | Advanced RAG plus an LLM "grader" that judges each chunk's relevance and drops the irrelevant ones before answering. |
| **Graph RAG** | Uses the LLM to extract `(entity, relation, entity)` triplets into a knowledge graph, then enriches vector results with facts from the graph neighbours of the entities in the question. |

All strategies share one interface (`BaseRAG`: `retrieve` → `generate` → `run`), so new ones can be added by subclassing.

## Tech stack

- **LLMs (selectable in the UI):**
  - Local via Ollama: Llama 3 8B, Qwen3 8B
  - Cloud (optional, shown only when an API key is set): Groq, OpenRouter
- **Embeddings (selectable):** BGE-M3 (1024-d, default) or `paraphrase-multilingual-MiniLM-L12-v2` (384-d); runs on GPU when available. Each embedding model gets its own Chroma collection.
- **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Vector store:** Chroma
- **Knowledge graph:** NetworkX
- **UI:** Streamlit
- **Document formats:** PDF, DOCX, TXT, Markdown (split by headings), CSV, XLSX

## Project structure

```
app.py                     # Streamlit UI
config.py                  # models, chunking and retrieval settings
.env.example               # template for API keys
src/
  llm.py                   # provider-independent LLM / embedding factory
  data_ingestion.py        # loading, chunking, saving to Chroma
  strategies/
    base_rag.py            # abstract base class
    NaiveRAG.py
    AdvancedRAG.py
    AgenticRAG.py
    GraphRAG.py
    graph_utils.py         # LLM-based triplet extraction
```

## Getting started

Requirements: Python 3.10+, [Ollama](https://ollama.com) installed and running.

```bash
ollama pull qwen3:8b        # and/or: ollama pull llama3

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # optional: add Groq / OpenRouter API keys

streamlit run app.py
```

Put documents in `data/` or upload them from the sidebar, select them, click **load**, then ask questions in the chat.

## Known limitations

- The current re-ranker is English-only, so re-ranking on non-English text is weak.
- Graph RAG builds its graph on the first question (one LLM call per chunk), which is slow for large documents.

## Roadmap

- [x] Fix ingestion bugs (missing dependencies, empty / unsupported files, duplicate chunks)
- [x] Pluggable LLM backends: Ollama (Llama 3, Qwen3 8B), Groq, OpenRouter
- [x] Multilingual embeddings (BGE-M3)
- [ ] Multilingual re-ranker (bge-reranker-v2-m3)
- [ ] Pipeline tracing: record every step, its timing and scores
- [ ] Hybrid search (BM25 + vector, Reciprocal Rank Fusion)
- [ ] HyDE (Hypothetical Document Embeddings)
- [ ] LightRAG-style Graph RAG (persistent, normalized entities)
- [ ] Gradio UI with live pipeline view and side-by-side strategy comparison
- [ ] Model internals panel: embedding space map, re-ranking visualization
- [ ] Unit tests and an evaluation module (Hit@k, MRR, answer correctness, latency)
- [ ] Hugging Face Spaces demo
- [ ] Corrective RAG (CRAG)

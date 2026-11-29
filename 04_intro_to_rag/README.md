# 04 · Intro to RAG

The retrieval half of a RAG pipeline over a single Medium post
(`mediumblog1.txt`).

- `ingestion.py`: load, split into ~1000-character chunks, embed with Ollama
  `nomic-embed-text` (768 dimensions), upsert into Pinecone
- `create_index.py`: creates the Pinecone index, with the dimension read from
  the embedding model. Re-running it is safe (it only verifies); `--recreate`
  wipes and rebuilds the index
- `sanity_check.py`: similarity search against the index to confirm retrieval
  returns the right section
- `main.py`: the generation step. The same question answered three ways (raw
  LLM with no retrieval, a manual retrieve-then-generate function, and an LCEL
  chain), followed by refusal tests that check the model returns the exact
  "The document does not cover this." string for off-topic questions

Both scripts get their embedding model from `llm_factory.get_embeddings()`
(the `EMBEDDINGS` variable in `.env`), so the index and the queries always use
the same model. If you change `EMBEDDINGS`, the index must be rebuilt: create a
new Pinecone index with the new model's dimension and re-run `ingestion.py`.

| Course used | Used here | Why |
|---|---|---|
| `OpenAIEmbeddings` | `OllamaEmbeddings` (`nomic-embed-text`) | Free, runs locally |
| `UnstructuredLoader` | `TextLoader` | Plain `.txt` input; `unstructured` is heavy |
| Pinecone | Pinecone (free Starter tier) | Index must be created with dimension 768, metric cosine |

Requires `ollama pull nomic-embed-text` and `PINECONE_API_KEY` / `INDEX_NAME`
in `.env`.

Order of operations: `create_index.py` (add `--recreate` to start clean), then
`ingestion.py`, then `sanity_check.py`, then `main.py`. Re-running
`ingestion.py` on its own adds duplicate vectors, because every run generates
new IDs; use `create_index.py --recreate` first when you want a clean re-ingest.

Run from the repo root: `.venv\Scripts\python 04_intro_to_rag\main.py`

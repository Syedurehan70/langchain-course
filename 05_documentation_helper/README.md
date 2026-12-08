# 05 · Documentation helper

Ingest LangChain's Python docs into Pinecone, then answer questions over them.

## How ingestion works

1. **Discover:** read `https://docs.langchain.com/llms.txt`, follow its
   "Build / Python" index, and keep only the LangChain and LangGraph guides
   (about 80 of 194 pages; the JavaScript-side `frontend/` guides are
   skipped). Embedding runs on the CPU at about 4 s per chunk, so scope is
   the main lever on run time. Change `INCLUDE_PREFIXES` /
   `EXCLUDE_PREFIXES` in `ingestion.py` to widen it.
2. **Download:** fetch each page's raw markdown directly, 8 at a time, with
   retries. No Tavily: the URLs already point at `.md` files.
3. **Split:** markdown-aware splitting, 4000 characters with 200 overlap.
   Each chunk gets a stable ID (hash of page URL + position), so reruns
   overwrite instead of duplicating.
4. **Store:** embed with Ollama `nomic-embed-text` (768 dims) and upsert to
   Pinecone. The index is created if missing; a wrong-dimension index stops
   the run.

The course's version (Tavily Extract, OpenAI embeddings) is explained line by
line in `../ingestion_explained.html`.

## Setup

`05_documentation_helper\.env` needs:

```
PINECONE_API_KEY=...
INDEX_NAME=langchain-docs-768
```

`INDEX_NAME` must be a new index, not the one used by `04_intro_to_rag`.
The free Starter plan allows 5 indexes and archives an index after 7 days
without use.

## Run (from the repo root, with Ollama running)

```powershell
uv sync --all-packages
.venv\Scripts\python 05_documentation_helper\ingestion.py --dry-run   # chunk count + time estimate, stores nothing
.venv\Scripts\python 05_documentation_helper\ingestion.py --reset     # wipe the index, then ingest everything in scope
.venv\Scripts\python 05_documentation_helper\ingestion.py --limit 5   # quick test
.venv\Scripts\python 05_documentation_helper\sanity_check.py
```

A run can be stopped with Ctrl+C and restarted: chunk IDs are stable, so
already-stored chunks are overwritten, not duplicated.

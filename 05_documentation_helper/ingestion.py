"""Ingest LangChain's Python docs into Pinecone.

Pipeline:
    llms.txt -> list of page URLs -> download each page's markdown
    -> split into chunks -> embed (Ollama nomic-embed-text) -> Pinecone

Differences from the course version (Option B):
  * Pages are downloaded directly. The URLs in llms.txt point at raw .md
    files, so no Tavily call (and no credits) is needed.
  * Every chunk gets a stable ID derived from its page and position, so a
    rerun overwrites chunks instead of storing them twice.
  * The Pinecone index is created if missing, and the run stops if an
    existing index has the wrong dimension for the embedding model.
  * Failures stop the run instead of being logged and ignored.

Known limitation: if a page gets shorter between runs, its old trailing
chunks stay in the index. Rebuild the index from scratch if that matters.

Run from the repo root (Ollama must be running):
    .venv\\Scripts\\python 05_documentation_helper\\ingestion.py --limit 5
    .venv\\Scripts\\python 05_documentation_helper\\ingestion.py
"""

import argparse
import asyncio
import hashlib
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

# This project's own .env, wherever the script is run from.
load_dotenv(Path(__file__).parent / ".env")

import httpx
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from llm_factory import get_embeddings
from logger import Colors, log_error, log_header, log_info, log_success, log_warning

LLMS_TXT = "https://docs.langchain.com/llms.txt"
SECTION_MARKER = "Build / Python"   # the line in llms.txt that links the Python index
URL_FILTER = "/oss/python/"         # keep only open-source Python docs pages

MAX_CONCURRENT_DOWNLOADS = 8        # be polite to the docs server
MAX_FAILED_SHARE = 0.10             # stop if more than 10% of pages fail to download
CHUNK_SIZE = 4000                   # characters
CHUNK_OVERLAP = 200
INDEX_BATCH_SIZE = 20               # chunks embedded and upserted per call (small = frequent progress)


class IngestionError(RuntimeError):
    """A failure that should stop the run with a clear message."""


# --------------------------------------------------------------------------
# Phase 1: discover the page URLs
# --------------------------------------------------------------------------
async def get_documentation_urls(client: httpx.AsyncClient) -> list[str]:
    """Read llms.txt, follow its Python index, return the docs page URLs."""
    top = (await client.get(LLMS_TXT)).raise_for_status().text
    line = next((l for l in top.splitlines() if SECTION_MARKER in l), None)
    if line is None:
        raise IngestionError(
            f"No line containing {SECTION_MARKER!r} in {LLMS_TXT}. "
            "LangChain has probably renamed the section; open the file and update SECTION_MARKER."
        )
    match = re.search(r"\((https://\S+?\.txt)\)", line)
    if match is None:
        raise IngestionError(f"Found the section line but no .txt link in it:\n{line}")

    index = (await client.get(match.group(1))).raise_for_status().text
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)
    urls = [u for u in urls if URL_FILTER in u]
    return list(dict.fromkeys(urls))  # drop duplicates, keep order


# --------------------------------------------------------------------------
# Phase 2: download the pages
# --------------------------------------------------------------------------
def clean_markdown(text: str) -> str:
    """Remove the 'Documentation Index' notice that every page starts with."""
    lines = text.splitlines()
    if lines and lines[0].startswith(">") and "Documentation Index" in lines[0]:
        i = 0
        while i < len(lines) and (lines[i].startswith(">") or not lines[i].strip()):
            i += 1
        lines = lines[i:]
    return "\n".join(lines).strip()


def page_title(markdown: str, url: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return url.rsplit("/", 1)[-1].removesuffix(".md")


async def fetch_page(client: httpx.AsyncClient, limit: asyncio.Semaphore, url: str) -> Document:
    """Download one page, retrying twice on network errors and 429/5xx."""
    async with limit:
        for attempt in range(3):
            try:
                response = (await client.get(url)).raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                retryable = (
                    isinstance(exc, httpx.TransportError)
                    or exc.response.status_code == 429
                    or exc.response.status_code >= 500
                )
                if attempt == 2 or not retryable:
                    raise
                await asyncio.sleep(2 ** attempt)

    content = clean_markdown(response.text)
    if not content:
        raise IngestionError("page is empty")
    return Document(
        page_content=content,
        metadata={
            "source": url.removesuffix(".md"),  # the human-readable page, for citations
            "title": page_title(content, url),
        },
    )


async def download_pages(client: httpx.AsyncClient, urls: list[str]) -> tuple[list[Document], list[str]]:
    """Download all pages concurrently. Returns (documents, failed URLs)."""
    limit = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)
    results = await asyncio.gather(*(fetch_page(client, limit, u) for u in urls), return_exceptions=True)

    docs, failed = [], []
    for url, result in zip(urls, results):
        if isinstance(result, Exception):
            log_warning(f"Download failed: {url} ({result})")
            failed.append(url)
        else:
            docs.append(result)
    return docs, failed


# --------------------------------------------------------------------------
# Phase 3: split into chunks with stable IDs
# --------------------------------------------------------------------------
def chunk_id(source: str, position: int) -> str:
    return hashlib.sha1(f"{source}#{position}".encode()).hexdigest()


def split_documents(docs: list[Document]) -> tuple[list[Document], list[str]]:
    """Split each page on markdown structure. Returns (chunks, ids)."""
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks, ids = [], []
    for doc in docs:
        for position, chunk in enumerate(splitter.split_documents([doc])):
            chunk.metadata["chunk"] = position
            chunks.append(chunk)
            ids.append(chunk_id(doc.metadata["source"], position))
    return chunks, ids


# --------------------------------------------------------------------------
# Phase 4: embed and store
# --------------------------------------------------------------------------
def ensure_index(pc: Pinecone, name: str, dimension: int) -> None:
    """Create the index if missing; refuse to continue if its dimension is wrong."""
    if pc.has_index(name):
        existing = pc.describe_index(name).to_dict().get("dimension")
        if existing != dimension:
            raise IngestionError(
                f"Index {name!r} has dimension {existing}, but the embedding model produces {dimension}. "
                "Use a different INDEX_NAME or delete the index in the Pinecone console."
            )
        log_info(f"Using existing index {name!r} (dimension {dimension})")
        return
    log_info(f"Creating index {name!r} (dimension {dimension}, cosine, aws us-east-1)...")
    pc.create_index(
        name=name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # the only region on the free plan
    )
    log_success(f"Index {name!r} created")


def index_chunks(vectorstore, chunks: list[Document], ids: list[str]) -> None:
    """Embed and upsert in batches. Any error stops the run."""
    started = time.perf_counter()
    log_info(f"Embedding locally with Ollama, {INDEX_BATCH_SIZE} chunks per batch. "
             "The first batch is the slowest while the model loads.")
    for start in range(0, len(chunks), INDEX_BATCH_SIZE):
        end = min(start + INDEX_BATCH_SIZE, len(chunks))
        vectorstore.add_documents(chunks[start:end], ids=ids[start:end])
        elapsed = time.perf_counter() - started
        rate = end / elapsed if elapsed else 0
        remaining = (len(chunks) - end) / rate if rate else 0
        log_info(f"Indexed {end}/{len(chunks)} chunks ({elapsed:.0f}s, ~{remaining:.0f}s left)")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
async def run(limit: int | None) -> None:
    log_header("DOCUMENTATION INGESTION PIPELINE")
    index_name = os.environ.get("INDEX_NAME")
    if not index_name or not os.environ.get("PINECONE_API_KEY"):
        raise IngestionError("Set INDEX_NAME and PINECONE_API_KEY in 05_documentation_helper/.env")

    # Check the embedding model first: if Ollama isn't running, fail now,
    # not after downloading everything.
    embeddings = get_embeddings()
    dimension = len(embeddings.embed_query("dimension check"))
    log_success(f"Embedding model ready ({dimension} dimensions)")

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        log_header("PHASE 1: DISCOVER")
        urls = await get_documentation_urls(client)
        log_success(f"Found {len(urls)} Python docs pages")
        if limit:
            urls = urls[:limit]
            log_warning(f"--limit {limit}: ingesting only the first {len(urls)} pages")

        log_header("PHASE 2: DOWNLOAD")
        docs, failed = await download_pages(client, urls)
        log_success(f"Downloaded {len(docs)}/{len(urls)} pages")
        if len(failed) > MAX_FAILED_SHARE * len(urls):
            raise IngestionError(
                f"{len(failed)} of {len(urls)} downloads failed, more than {MAX_FAILED_SHARE:.0%}. "
                "Not indexing a partial copy of the docs; check your connection and rerun."
            )

    log_header("PHASE 3: SPLIT")
    chunks, ids = split_documents(docs)
    log_success(f"{len(chunks)} chunks from {len(docs)} pages "
                f"({CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap)")

    log_header("PHASE 4: EMBED AND STORE")
    pc = Pinecone()
    ensure_index(pc, index_name, dimension)
    vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)
    index_chunks(vectorstore, chunks, ids)

    log_header("DONE")
    log_success(f"Pages: {len(docs)} downloaded, {len(failed)} failed")
    log_success(f"Chunks upserted: {len(chunks)} into {index_name!r}")
    log_info("Next: run sanity_check.py", Colors.CYAN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only ingest the first N pages (for a quick test)")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.limit))
    except IngestionError as exc:
        log_error(str(exc))
        raise SystemExit(1)


if __name__ == "__main__":
    main()

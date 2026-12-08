"""Check that ingestion worked: the index exists, has vectors, and retrieval
returns relevant LangChain pages for on-topic questions.

Run from the repo root (Ollama must be running):
    .venv\\Scripts\\python 05_documentation_helper\\sanity_check.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from llm_factory import get_embeddings
from logger import log_error, log_header, log_info, log_success, log_warning

# On-topic questions the LangChain docs clearly answer.
ON_TOPIC = [
    "How do I create an agent with create_agent?",
    "How do I add short-term memory to an agent?",
    "How do I get structured output from a model?",
]
# A question the docs can't answer: its best match should score lower.
OFF_TOPIC = "Who won the 2022 FIFA World Cup?"
TOP_K = 3


def main() -> int:
    problems = 0
    index_name = os.environ["INDEX_NAME"]
    embeddings = get_embeddings()
    dimension = len(embeddings.embed_query("dimension check"))

    log_header("1. INDEX")
    pc = Pinecone()
    if not pc.has_index(index_name):
        log_error(f"Index {index_name!r} does not exist. Run ingestion.py first.")
        return 1
    stats = pc.Index(index_name).describe_index_stats().to_dict()
    count, index_dim = stats.get("total_vector_count", 0), stats.get("dimension")
    log_info(f"{index_name!r}: {count} vectors, dimension {index_dim}")
    if index_dim != dimension:
        log_error(f"Dimension mismatch: index {index_dim}, embedding model {dimension}")
        problems += 1
    if count == 0:
        log_error("Index is empty (Pinecone can take a few seconds to update counts; rerun once)")
        problems += 1
    else:
        log_success("Index exists and contains vectors")

    store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    log_header("2. ON-TOPIC RETRIEVAL")
    best_on_topic = []
    for question in ON_TOPIC:
        results = store.similarity_search_with_score(question, k=TOP_K)
        print(f"\nQ: {question}")
        if not results:
            log_error("no results")
            problems += 1
            continue
        for doc, score in results:
            print(f"   {score:.3f}  {doc.metadata.get('title', '?')}  <{doc.metadata.get('source')}>")
        best_on_topic.append(results[0][1])
        if not all("/oss/python/" in doc.metadata.get("source", "") for doc, _ in results):
            log_warning("a result is not from the Python docs")

    log_header("3. OFF-TOPIC CONTRAST")
    off = store.similarity_search_with_score(OFF_TOPIC, k=1)
    off_score = off[0][1] if off else 0.0
    print(f"Q: {OFF_TOPIC}\n   best match {off_score:.3f}  {off[0][0].metadata.get('title', '?') if off else '-'}")
    if best_on_topic:
        lowest_on = min(best_on_topic)
        print(f"   lowest on-topic best match: {lowest_on:.3f}")
        if off_score >= lowest_on:
            log_warning("Off-topic question scored as high as an on-topic one: retrieval can't tell them apart")
        else:
            log_success("On-topic questions score higher than the off-topic one")

    log_header("RESULT")
    if problems:
        log_error(f"{problems} problem(s) found")
        return 1
    log_success("Sanity check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create (or verify) the Pinecone index that ingestion.py writes into.

Usage, from the repo root:

    python 04_intro_to_rag/create_index.py              # create if missing, verify if present
    python 04_intro_to_rag/create_index.py --recreate   # delete and rebuild (wipes all vectors)

The index dimension is read from the configured embedding model (EMBEDDINGS
in .env) instead of being hardcoded, so the index can't disagree with the
vectors that ingestion.py produces. Requires Ollama to be running when the
embedding model is an Ollama one.
"""

import argparse
import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from llm_factory import get_embeddings

load_dotenv()


def main(recreate: bool) -> None:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]

    # Ask the model itself how many dimensions it produces.
    dimension = len(get_embeddings().embed_query("dimension probe"))

    if pc.has_index(index_name):
        existing = pc.describe_index(index_name).dimension
        if recreate:
            print(f"Index '{index_name}' found, deleting (--recreate)...")
            pc.delete_index(index_name)
        elif existing == dimension:
            print(f"Index '{index_name}' already exists with {existing} dimensions. Nothing to do.")
            return
        else:
            raise SystemExit(
                f"Index '{index_name}' has {existing} dimensions but the embedding model "
                f"produces {dimension}. Re-run with --recreate to rebuild it "
                "(this deletes every vector in it), then run ingestion.py."
            )

    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created ({dimension} dimensions, cosine).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete the index if it exists and build a fresh one",
    )
    main(parser.parse_args().recreate)

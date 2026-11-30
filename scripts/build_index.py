"""Rebuild data/index.json from knowledge/ using the Gemini embedding API.

Usage:  uv run python -m scripts.build_index [--dry-run]
Needs GEMINI_API_KEY in the environment or .env (never printed).
"""

import argparse
import sys

from app.config import get_settings
from app.embeddings import GeminiEmbedder
from app.retriever import INDEX_PATH, build_chunks, build_index, chunks_hash


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print chunks, call no API")
    args = parser.parse_args()

    chunks = build_chunks()
    print(f"{len(chunks)} chunks, sha256 {chunks_hash(chunks)[:12]}…")
    if args.dry_run:
        for chunk in chunks:
            print(f"\n[{chunk.id}] ({len(chunk.text)} chars)\n{chunk.text}")
        return 0

    settings = get_settings()
    if settings.gemini_api_key is None:
        print("GEMINI_API_KEY is not set (.env or environment).", file=sys.stderr)
        return 1
    embedder = GeminiEmbedder(
        settings.gemini_api_key.get_secret_value(), settings.gemini_embed_model
    )
    index = build_index(chunks, embedder)
    index.save()
    print(f"Wrote {INDEX_PATH} ({index.embed_model}, {index.dimensions}d)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

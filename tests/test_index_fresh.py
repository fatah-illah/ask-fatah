"""The committed data/index.json must match knowledge/ and the configured model.

No API key needed: we compare the hash of freshly computed chunks with the one stored
in the index. If this fails, run: uv run python -m scripts.build_index
"""

from app.config import Settings
from app.embeddings import EMBED_DIMENSIONS
from app.retriever import INDEX_PATH, Index, build_chunks, chunks_hash

REBUILD = "data/index.json is stale: run `uv run python -m scripts.build_index`"


def test_index_exists() -> None:
    assert INDEX_PATH.is_file(), REBUILD


def test_index_matches_current_knowledge() -> None:
    index = Index.load()
    chunks = build_chunks()
    assert index.chunks_sha256 == chunks_hash(chunks), REBUILD
    assert index.chunks == chunks, REBUILD


def test_index_matches_configured_embedding_model() -> None:
    index = Index.load()
    assert index.embed_model == Settings().gemini_embed_model, REBUILD
    assert index.dimensions == EMBED_DIMENSIONS, REBUILD
    assert index.vectors.shape == (len(index.chunks), EMBED_DIMENSIONS)

from pathlib import Path

import numpy as np
import pytest

from app.embeddings import normalize
from app.retriever import Chunk, Index, Retriever, build_chunks, build_index, chunks_hash
from tests.fakes import FakeEmbedder


def test_chunks_cover_every_role_and_section() -> None:
    ids = {c.id for c in build_chunks()}
    assert sum(i.startswith("experience:") for i in ids) == 8
    assert sum(i.startswith("skills:") for i in ids) == 6
    assert {"contact", "profile:headline", "about:about-fatahillah", "about:focus"} <= ids


def test_chunks_are_small_and_non_empty() -> None:
    for chunk in build_chunks():
        assert chunk.text.strip()
        assert len(chunk.text) < 2000, chunk.id


def test_current_roles_are_marked_in_chunk_text() -> None:
    current = [c for c in build_chunks() if "(current role)" in c.text]
    assert len(current) == 2


def test_hash_changes_when_content_changes() -> None:
    chunks = build_chunks()
    edited = [*chunks[:-1], Chunk(chunks[-1].id, chunks[-1].source, chunks[-1].text + "!")]
    assert chunks_hash(chunks) != chunks_hash(edited)


def test_normalize_handles_zero_vectors() -> None:
    result = normalize([[3.0, 4.0], [0.0, 0.0]])
    assert np.allclose(result[0], [0.6, 0.8])
    assert np.allclose(result[1], [0.0, 0.0])


def test_index_round_trip(tmp_path: Path) -> None:
    index = build_index(build_chunks(), FakeEmbedder())
    path = tmp_path / "index.json"
    index.save(path)
    loaded = Index.load(path)
    assert loaded.chunks == index.chunks
    assert loaded.chunks_sha256 == index.chunks_sha256
    assert np.allclose(loaded.vectors, index.vectors, atol=1e-5)


def test_search_ranks_relevant_chunk_first() -> None:
    embedder = FakeEmbedder()
    retriever = Retriever(build_index(build_chunks(), embedder), embedder)
    hits = retriever.search("Which databases does he know? PostgreSQL SQL Server Oracle", k=3)
    assert hits[0].chunk.id == "skills:databases"
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_search_embeds_query_once_and_respects_k() -> None:
    embedder = FakeEmbedder()
    retriever = Retriever(build_index(build_chunks(), embedder), embedder)
    embedder.calls.clear()
    assert len(retriever.search("EDI", k=2)) == 2
    assert embedder.calls == [("query", 1)]


def test_retriever_rejects_mismatched_embedder() -> None:
    index = build_index(build_chunks(), FakeEmbedder(model="a"))
    with pytest.raises(ValueError, match="rebuild the index"):
        Retriever(index, FakeEmbedder(model="b"))

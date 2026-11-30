"""Chunking, the committed embedding index (data/index.json), and cosine search.

The index is built offline by scripts/build_index.py. Every chunk is derived from
knowledge/ by `build_chunks()`, and the index stores a hash of those chunks so a
test can detect a stale index without calling the API.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.embeddings import Embedder, Matrix, normalize
from app.knowledge import KNOWLEDGE_DIR, Profile, load_profile
from app.tools import get_experience

INDEX_PATH = KNOWLEDGE_DIR.parent / "data" / "index.json"
INDEX_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Chunk:
    id: str  # stable, e.g. "experience:merkle", "skills:Databases", "about:focus"
    source: str  # human-readable label used for citations
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


# --- chunking ----------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _markdown_sections(path: Path) -> list[Chunk]:
    """One chunk per heading section; the document's H1 is prefixed for context."""
    title = ""
    sections: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            sections.append((title, []))
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
    chunks = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        label = heading if heading == title else f"{title}: {heading}"
        chunks.append(Chunk(f"{path.stem}:{_slug(heading)}", label, f"{label}\n{body}"))
    return chunks


def build_chunks(
    profile: Profile | None = None, knowledge_dir: Path = KNOWLEDGE_DIR
) -> list[Chunk]:
    profile = profile or load_profile(knowledge_dir / "profile.yaml")
    chunks: list[Chunk] = []

    for role in get_experience(profile=profile)["roles"]:
        lines = [
            f"Fatahillah's role: {role['title']} at {role['organization']}",
            f"Period: {role['period']}" + (" (current role)" if role["current"] else ""),
            f"Location: {role['location']}"
            + (f", {role['employment_type']}" if role["employment_type"] else ""),
            *(f"- {h}" for h in role["highlights"]),
        ]
        if role["tags"]:
            lines.append("Technologies: " + ", ".join(role["tags"]))
        chunks.append(
            Chunk(f"experience:{role['id']}", f"Experience: {role['title']}", "\n".join(lines))
        )

    for project in profile.projects:
        lines = [
            f"Fatahillah's project: {project.name}",
            project.description,
            *(f"- {fact}" for fact in project.facts),
        ]
        if project.tags:
            lines.append("Technologies: " + ", ".join(project.tags))
        lines.append(f"GitHub: {project.url}")
        chunks.append(Chunk(f"project:{project.id}", f"Project: {project.name}", "\n".join(lines)))

    for category, items in profile.skills.items():
        chunks.append(
            Chunk(
                f"skills:{_slug(category)}",
                f"Skills: {category}",
                f"Fatahillah's skills, {category}: " + ", ".join(items),
            )
        )

    for edu in profile.education:
        chunks.append(
            Chunk(
                f"education:{_slug(edu.institution)}",
                "Education",
                f"Fatahillah's education: {edu.degree}, {edu.institution}, "
                f"{edu.location}, graduated {edu.year}.",
            )
        )

    contact = profile.contact
    chunks.append(
        Chunk(
            "contact",
            "Contact",
            f"How to contact Fatahillah: {contact.note} Email: {contact.email}. "
            f"LinkedIn: {contact.linkedin}. GitHub: {contact.github}. "
            f"Location: {contact.location}.",
        )
    )
    chunks.append(
        Chunk(
            "profile:headline",
            "Profile",
            f"{profile.name}, {profile.title}, {profile.location}. {profile.headline}",
        )
    )

    for md in sorted(knowledge_dir.glob("*.md")):
        chunks.extend(_markdown_sections(md))

    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids")
    return chunks


def chunks_hash(chunks: list[Chunk]) -> str:
    payload = json.dumps([[c.id, c.source, c.text] for c in chunks], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- index file --------------------------------------------------------------


@dataclass(frozen=True)
class Index:
    embed_model: str
    dimensions: int
    chunks_sha256: str
    chunks: list[Chunk]
    vectors: Matrix  # shape (n_chunks, dimensions), rows L2-normalised

    def to_json(self) -> dict[str, Any]:
        return {
            "format_version": INDEX_FORMAT_VERSION,
            "embed_model": self.embed_model,
            "dimensions": self.dimensions,
            "chunks_sha256": self.chunks_sha256,
            "chunks": [
                {
                    "id": c.id,
                    "source": c.source,
                    "text": c.text,
                    "vector": [round(float(x), 6) for x in vec],
                }
                for c, vec in zip(self.chunks, self.vectors, strict=True)
            ],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Index":
        if data.get("format_version") != INDEX_FORMAT_VERSION:
            raise ValueError("unsupported index format; rebuild with scripts/build_index.py")
        chunks = [Chunk(c["id"], c["source"], c["text"]) for c in data["chunks"]]
        vectors = normalize([c["vector"] for c in data["chunks"]])
        if vectors.shape != (len(chunks), data["dimensions"]):
            raise ValueError(f"vector shape {vectors.shape} does not match index metadata")
        return cls(data["embed_model"], data["dimensions"], data["chunks_sha256"], chunks, vectors)

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_json(), ensure_ascii=False, indent=1)
        path.write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "Index":
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def build_index(chunks: list[Chunk], embedder: Embedder) -> Index:
    vectors = embedder.embed_documents([c.text for c in chunks])
    return Index(embedder.model, embedder.dimensions, chunks_hash(chunks), chunks, vectors)


@lru_cache
def load_default_index() -> Index:
    return Index.load()


# --- search ------------------------------------------------------------------


class Retriever:
    def __init__(self, index: Index, embedder: Embedder) -> None:
        if embedder.model != index.embed_model or embedder.dimensions != index.dimensions:
            raise ValueError(
                f"embedder ({embedder.model}, {embedder.dimensions}d) does not match index "
                f"({index.embed_model}, {index.dimensions}d); rebuild the index"
            )
        self._index = index
        self._embedder = embedder

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        query_vector = normalize(self._embedder.embed_query(query))[0]
        scores = self._index.vectors @ query_vector
        top = np.argsort(-scores)[: max(k, 0)]
        return [SearchHit(self._index.chunks[i], float(scores[i])) for i in top]

"""Load and validate the curated knowledge base (knowledge/profile.yaml + knowledge/*.md)."""

import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
_YEAR_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Experience(_Strict):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    title: str
    organization: str
    location: str
    employment_type: str | None = None
    start: str
    end: str | None = None  # None means "Present"
    highlights: list[str] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    @field_validator("start", "end")
    @classmethod
    def _year_month(cls, value: str | None) -> str | None:
        if value is not None and not _YEAR_MONTH.match(value):
            raise ValueError("expected YYYY-MM")
        return value

    @property
    def is_current(self) -> bool:
        return self.end is None


class Project(_Strict):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    description: str
    facts: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    url: HttpUrl


class Education(_Strict):
    degree: str
    year: int
    institution: str
    location: str


class Contact(_Strict):
    note: str
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    linkedin: HttpUrl
    github: HttpUrl
    location: str


class Profile(_Strict):
    source_url: HttpUrl
    name: str
    title: str
    location: str
    headline: str
    stats: list[str]
    experience: list[Experience] = Field(min_length=1)
    projects: list[Project] = Field(default_factory=list)
    skills: dict[str, list[str]]
    education: list[Education]
    contact: Contact

    @field_validator("experience")
    @classmethod
    def _unique_ids_and_ordered_dates(cls, roles: list[Experience]) -> list[Experience]:
        ids = [role.id for role in roles]
        if len(ids) != len(set(ids)):
            raise ValueError("experience ids must be unique")
        for role in roles:
            if role.end is not None and role.end < role.start:
                raise ValueError(f"{role.id}: end is before start")
        return roles

    @field_validator("projects")
    @classmethod
    def _unique_project_ids(cls, projects: list[Project]) -> list[Project]:
        ids = [project.id for project in projects]
        if len(ids) != len(set(ids)):
            raise ValueError("project ids must be unique")
        return projects


def load_profile(path: Path = KNOWLEDGE_DIR / "profile.yaml") -> Profile:
    with path.open(encoding="utf-8") as fh:
        return Profile.model_validate(yaml.safe_load(fh))


def knowledge_files(directory: Path = KNOWLEDGE_DIR) -> list[Path]:
    """All files that feed the knowledge base, in a stable order."""
    return sorted(p for p in directory.iterdir() if p.suffix in {".yaml", ".md"})


@lru_cache
def get_profile() -> Profile:
    return load_profile()

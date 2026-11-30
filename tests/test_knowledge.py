from pathlib import Path

import pytest
from pydantic import ValidationError

from app.knowledge import KNOWLEDGE_DIR, Profile, knowledge_files, load_profile


def test_profile_loads_and_validates() -> None:
    profile = load_profile()
    assert profile.name == "Fatahillah"
    assert len(profile.experience) == 8
    assert {"Languages", "Frameworks", "Databases"} <= profile.skills.keys()


def test_exactly_two_current_roles() -> None:
    current = [role for role in load_profile().experience if role.is_current]
    assert len(current) == 2


def test_experience_is_newest_first() -> None:
    starts = [role.start for role in load_profile().experience]
    assert starts == sorted(starts, reverse=True)


def test_projects_load() -> None:
    projects = load_profile().projects
    assert [p.id for p in projects] == ["ask-fatah"]
    assert str(projects[0].url) == "https://github.com/fatah-illah/ask-fatah"


def test_duplicate_project_ids_are_rejected() -> None:
    data = load_profile().model_dump(mode="json")
    data["projects"].append(data["projects"][0])
    with pytest.raises(ValidationError, match="project ids must be unique"):
        Profile.model_validate(data)


def test_contact_has_only_public_fields() -> None:
    contact = load_profile().contact.model_dump()
    assert set(contact) == {"note", "email", "linkedin", "github", "location"}


def test_knowledge_files_found() -> None:
    names = [p.name for p in knowledge_files()]
    assert "profile.yaml" in names
    assert "about.md" in names


def test_unknown_fields_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "profile.yaml"
    original = (KNOWLEDGE_DIR / "profile.yaml").read_text(encoding="utf-8")
    bad.write_text(original + "\nphone: '000'\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_profile(bad)

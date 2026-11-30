import json

import pytest

from app.tools import (
    TOOL_DECLARATIONS,
    call_tool,
    get_contact,
    get_experience,
    get_skills,
)


class TestGetExperience:
    def test_no_keyword_returns_all_roles_newest_first(self) -> None:
        roles = get_experience()["roles"]
        assert len(roles) == 8
        assert roles[0]["period"].endswith("Present")

    def test_current_roles_are_flagged(self) -> None:
        current = [r for r in get_experience()["roles"] if r["current"]]
        assert len(current) == 2
        assert all(r["period"] == "Oct 2025 – Present" for r in current)

    def test_period_formatting(self) -> None:
        role = next(r for r in get_experience()["roles"] if r["id"] == "lg-sinarmas")
        assert role["period"] == "Aug 2024 – Jul 2025"

    @pytest.mark.parametrize(
        ("keyword", "expected_ids"),
        [
            ("EDI", {"edi-consultant-canada"}),
            ("fastapi", {"remote-developer-telecom", "stellar-data"}),
            ("Go", {"code-academy"}),  # whole word: must not match "Golang"-only text elsewhere
            ("Spring Boot", {"lg-sinarmas"}),
            ("Merkle", {"merkle"}),
        ],
    )
    def test_keyword_filter(self, keyword: str, expected_ids: set[str]) -> None:
        ids = {r["id"] for r in get_experience(keyword)["roles"]}
        assert ids == expected_ids

    def test_no_match_says_so(self) -> None:
        result = get_experience("Haskell")
        assert result["roles"] == []
        assert "Haskell" in result["note"]

    def test_blank_keyword_means_no_filter(self) -> None:
        assert len(get_experience("   ")["roles"]) == 8


class TestGetSkills:
    def test_all_categories(self) -> None:
        skills = get_skills()["skills"]
        assert "Python" in skills["Languages"]
        assert len(skills) == 6

    @pytest.mark.parametrize("category", ["Databases", "database", "DATABASE"])
    def test_category_is_case_and_plural_insensitive(self, category: str) -> None:
        skills = get_skills(category)["skills"]
        assert list(skills) == ["Databases"]
        assert "PostgreSQL" in skills["Databases"]

    def test_unknown_category_lists_available(self) -> None:
        result = get_skills("Cooking")
        assert result["skills"] == {}
        assert "Languages" in result["available_categories"]


def test_get_contact_is_public_fields_only() -> None:
    contact = get_contact()
    assert set(contact) == {"note", "email", "linkedin", "github", "location"}
    assert contact["github"] == "https://github.com/fatah-illah"


class TestCallTool:
    def test_dispatches_with_args(self) -> None:
        assert call_tool("get_skills", {"category": "Frameworks"})["skills"]

    def test_dispatches_without_args(self) -> None:
        assert call_tool("get_contact")["email"]

    def test_unknown_tool(self) -> None:
        assert "error" in call_tool("delete_everything")

    def test_unexpected_argument(self) -> None:
        assert "error" in call_tool("get_contact", {"phone": "x"})

    def test_non_string_argument(self) -> None:
        assert "error" in call_tool("get_experience", {"keyword": 42})

    def test_long_argument_is_truncated_not_crashing(self) -> None:
        assert call_tool("get_experience", {"keyword": "x" * 10_000})["roles"] == []


def test_all_results_are_json_serialisable() -> None:
    for result in (get_experience(), get_skills(), get_contact(), get_experience("nope")):
        json.dumps(result)


def test_declarations_match_registry() -> None:
    names = {d["name"] for d in TOOL_DECLARATIONS}
    assert names == {"get_experience", "get_skills", "get_contact"}
    for declaration in TOOL_DECLARATIONS:
        assert declaration["parameters"]["type"] == "object"
        assert declaration["description"]

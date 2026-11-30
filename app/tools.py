"""Read-only tools the LLM can call. All data comes from knowledge/profile.yaml.

Each tool returns a JSON-serialisable dict. When nothing matches, tools say so
explicitly (and list what *is* available) so the model has no gap to fill by guessing.
"""

import re
from collections.abc import Callable
from datetime import date
from typing import Any

from app.knowledge import Experience, Profile, get_profile

JSONDict = dict[str, Any]
MAX_ARG_LENGTH = 50


def _format_month(value: str) -> str:
    year, month = value.split("-")
    return date(int(year), int(month), 1).strftime("%b %Y")


def _period(role: Experience) -> str:
    end = "Present" if role.end is None else _format_month(role.end)
    return f"{_format_month(role.start)} – {end}"


def _role_to_dict(role: Experience) -> JSONDict:
    return {
        "id": role.id,
        "title": role.title,
        "organization": role.organization,
        "location": role.location,
        "employment_type": role.employment_type,
        "period": _period(role),
        "current": role.is_current,
        "highlights": list(role.highlights),
        "tags": list(role.tags),
    }


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Short keywords ("Go", "C#") need whole-word matching; longer ones may be substrings."""
    escaped = re.escape(keyword)
    if len(keyword) <= 3:
        return re.compile(rf"(?<![\w]){escaped}(?![\w])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()[:MAX_ARG_LENGTH]
    return value or None


def get_experience(keyword: str | None = None, *, profile: Profile | None = None) -> JSONDict:
    profile = profile or get_profile()
    keyword = _clean(keyword)
    roles = profile.experience
    if keyword is not None:
        pattern = _keyword_pattern(keyword)
        roles = [
            role
            for role in roles
            if any(
                pattern.search(text)
                for text in (role.title, role.organization, *role.highlights, *role.tags)
            )
        ]
    result: JSONDict = {"keyword": keyword, "roles": [_role_to_dict(r) for r in roles]}
    if keyword is not None and not roles:
        result["note"] = f"No role in the portfolio mentions '{keyword}'."
    return result


def get_skills(category: str | None = None, *, profile: Profile | None = None) -> JSONDict:
    profile = profile or get_profile()
    category = _clean(category)
    available = list(profile.skills)
    if category is None:
        return {"category": None, "skills": dict(profile.skills)}
    wanted = category.lower().rstrip("s")
    selected = {name: items for name, items in profile.skills.items() if wanted in name.lower()}
    result: JSONDict = {"category": category, "skills": selected}
    if not selected:
        result["note"] = f"No skill category matches '{category}'."
        result["available_categories"] = available
    return result


def get_contact(*, profile: Profile | None = None) -> JSONDict:
    contact = (profile or get_profile()).contact
    return {
        "note": contact.note,
        "email": contact.email,
        "linkedin": str(contact.linkedin),
        "github": str(contact.github),
        "location": contact.location,
    }


# --- registry used by the LLM layer ------------------------------------------

_OPTIONAL_STRING: JSONDict = {"type": "string", "maxLength": MAX_ARG_LENGTH}

TOOL_DECLARATIONS: list[JSONDict] = [
    {
        "name": "get_experience",
        "description": (
            "List Fatahillah's work experience (roles, organizations, periods, highlights, "
            "technologies). Optionally filter by a keyword such as a technology, domain, "
            "or organization, e.g. 'EDI', 'FastAPI', 'RAG'. Current roles have period ending "
            "in 'Present'."
        ),
        "parameters": {
            "type": "object",
            "properties": {"keyword": {**_OPTIONAL_STRING, "description": "Optional filter."}},
        },
    },
    {
        "name": "get_skills",
        "description": (
            "List Fatahillah's skills grouped by category (Languages, Frameworks, "
            "AI / Data & Integration, Databases, Tools & Testing, Spoken Languages). "
            "Optionally pass one category."
        ),
        "parameters": {
            "type": "object",
            "properties": {"category": {**_OPTIONAL_STRING, "description": "Optional category."}},
        },
    },
    {
        "name": "get_contact",
        "description": (
            "Get Fatahillah's public contact details: email, LinkedIn, GitHub, location."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
]

_TOOLS: dict[str, Callable[..., JSONDict]] = {
    "get_experience": get_experience,
    "get_skills": get_skills,
    "get_contact": get_contact,
}
_ALLOWED_ARGS: dict[str, set[str]] = {
    "get_experience": {"keyword"},
    "get_skills": {"category"},
    "get_contact": set(),
}


def call_tool(name: str, args: JSONDict | None = None) -> JSONDict:
    """Dispatch a model-requested tool call. Never raises: errors come back as data."""
    if name not in _TOOLS:
        return {"error": f"Unknown tool '{name}'."}
    args = args or {}
    unexpected = set(args) - _ALLOWED_ARGS[name]
    if unexpected:
        return {"error": f"Unexpected arguments for {name}: {sorted(unexpected)}."}
    if any(value is not None and not isinstance(value, str) for value in args.values()):
        return {"error": "Arguments must be strings."}
    return _TOOLS[name](**args)

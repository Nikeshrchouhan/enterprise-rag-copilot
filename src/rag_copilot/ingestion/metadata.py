"""Deterministic domain, document type, and RBAC allowed_roles resolution."""

from __future__ import annotations

from pathlib import PurePosixPath
import re
from typing import Any

import yaml

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)

_DEFAULT_ALL_ROLES = ["analyst", "data_engineer", "admin"]
_ENGINEER_AND_ADMIN = ["data_engineer", "admin"]
_ADMIN_ONLY = ["admin"]

_FOLDER_DOMAIN_MAP = {
    "catalog": "catalog",
    "runbooks": "runbook",
    "runbook": "runbook",
    "incidents": "incident",
    "incident": "incident",
    "policies": "policy",
    "policy": "policy",
}


def _parse_frontmatter(text: str) -> dict[str, Any]:
    """Extract leading YAML frontmatter mapping if present and valid."""
    if not text:
        return {}
    match = _FRONTMATTER_RE.match(text.lstrip())
    if not match:
        return {}
    try:
        loaded = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _infer_domain(norm_path: str, filename: str, frontmatter: dict[str, Any]) -> str:
    explicit = frontmatter.get("domain")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()

    parts = PurePosixPath(norm_path).parts
    if len(parts) > 1 and parts[0] in _FOLDER_DOMAIN_MAP:
        return _FOLDER_DOMAIN_MAP[parts[0]]

    if filename.startswith("policy_"):
        return "policy"
    if filename.startswith("runbook_"):
        return "runbook"
    if filename.startswith("inc-"):
        return "incident"
    return "general"


def _infer_allowed_roles(norm_path: str, filename: str, frontmatter: dict[str, Any]) -> list[str]:
    fm_roles = frontmatter.get("allowed_roles")
    if isinstance(fm_roles, list) and fm_roles:
        return [str(role).strip() for role in fm_roles if str(role).strip()]

    if norm_path.startswith("policies/policy_executive_") or filename.startswith("policy_executive_"):
        return list(_ADMIN_ONLY)
    if (
        norm_path.startswith("policies/policy_pii_")
        or norm_path.startswith("policies/policy_incident_")
        or filename.startswith("policy_pii_")
        or filename.startswith("policy_incident_")
    ):
        return list(_ENGINEER_AND_ADMIN)
    return list(_DEFAULT_ALL_ROLES)


def resolve_metadata(doc_id: str, text: str) -> dict[str, Any]:
    """Resolve ``domain``, ``doc_type``, and ``allowed_roles`` for a document."""
    norm_path = doc_id.replace("\\", "/").lstrip("./").lower()
    pure_path = PurePosixPath(norm_path)
    filename = pure_path.name
    doc_type = pure_path.suffix.lstrip(".") or "txt"
    frontmatter = _parse_frontmatter(text)

    return {
        "domain": _infer_domain(norm_path, filename, frontmatter),
        "doc_type": doc_type,
        "allowed_roles": _infer_allowed_roles(norm_path, filename, frontmatter),
    }

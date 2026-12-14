"""Apply v2 CDC demo updates and tombstone deletions to an ObjectStorePort."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_copilot.storage.base import ObjectStorePort

_V2_KEY_MAPPING: dict[str, str] = {
    "policy_data_retention_2026.md": "policies/policy_data_retention_2026.md",
    "runbook_composer_scheduler_heartbeat.md": "runbooks/runbook_composer_scheduler_heartbeat.md",
}


def apply_cdc_demo_changes(
    store: ObjectStorePort,
    corpus_dir: Path,
) -> dict[str, list[str]]:
    """Upload v2_changes documents and delete keys listed in DELETE_LIST.txt."""
    v2_dir = Path(corpus_dir) / "v2_changes"
    if not v2_dir.is_dir():
        raise FileNotFoundError(f"v2_changes directory not found: {v2_dir}")

    upserted: list[str] = []
    for filename, object_key in _V2_KEY_MAPPING.items():
        file_path = v2_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected v2 change file not found: {file_path}")
        store.put_object_bytes(
            object_key,
            file_path.read_bytes(),
            "text/markdown",
        )
        upserted.append(object_key)

    deleted: list[str] = []
    delete_list_path = v2_dir / "DELETE_LIST.txt"
    if delete_list_path.is_file():
        for raw_line in delete_list_path.read_text(encoding="utf-8").splitlines():
            key = raw_line.strip()
            if not key or key.startswith("#"):
                continue
            store.delete_object(key)
            deleted.append(key)

    return {"upserted": upserted, "deleted": deleted}

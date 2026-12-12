"""Object storage port abstraction and in-memory test implementation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ObjectMeta:
    """Metadata describing an object stored in an object store."""

    key: str
    size: int
    etag: str | None = None


@runtime_checkable
class ObjectStorePort(Protocol):
    """Port interface for blob/object storage backends."""

    def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
        """Return metadata for objects matching ``prefix``."""
        ...

    def get_object_bytes(self, key: str) -> bytes:
        """Fetch raw bytes for ``key``."""
        ...

    def put_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Store ``data`` at ``key`` with ``content_type``."""
        ...

    def delete_object(self, key: str) -> None:
        """Delete object at ``key`` (idempotent if absent)."""
        ...


@dataclass(slots=True)
class _StoredObject:
    data: bytes
    content_type: str
    etag: str


class InMemoryObjectStore:
    """In-memory ``ObjectStorePort`` implementation for fast unit tests."""

    def __init__(self) -> None:
        self._objects: dict[str, _StoredObject] = {}

    def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
        """Return sorted metadata entries whose keys start with ``prefix``."""
        return [
            ObjectMeta(key=key, size=len(obj.data), etag=obj.etag)
            for key, obj in sorted(self._objects.items())
            if key.startswith(prefix)
        ]

    def get_object_bytes(self, key: str) -> bytes:
        """Return stored bytes for ``key`` or raise ``KeyError`` if missing."""
        if key not in self._objects:
            raise KeyError(f"Object not found: {key}")
        return self._objects[key].data

    def put_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Store ``data`` at ``key`` and compute an MD5 ETag."""
        payload = bytes(data)
        etag = hashlib.md5(payload).hexdigest()
        self._objects[key] = _StoredObject(
            data=payload,
            content_type=content_type,
            etag=etag,
        )

    def delete_object(self, key: str) -> None:
        """Remove ``key`` if present."""
        self._objects.pop(key, None)

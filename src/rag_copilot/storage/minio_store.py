"""MinIO implementation of the ObjectStorePort interface."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

try:
    from minio import Minio
except (ImportError, OSError) as exc:  # pragma: no cover - host OS policy may block pycryptodome native .pyd
    _MINIO_IMPORT_ERROR: Exception | None = exc
    Minio = None  # type: ignore[assignment,misc]
else:
    _MINIO_IMPORT_ERROR = None

from rag_copilot.storage.base import ObjectMeta

if TYPE_CHECKING:
    from rag_copilot.config import Settings


class MinIOStore:
    """S3-compatible MinIO adapter implementing ``ObjectStorePort``."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool = False,
        client: Any | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.access_key = access_key
        self.secret_key = secret_key
        self.bucket = bucket
        self.secure = secure
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings, client: Any | None = None) -> MinIOStore:
        """Construct a ``MinIOStore`` from application ``Settings``."""
        return cls(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            bucket=settings.minio_bucket,
            secure=settings.minio_secure,
            client=client,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            if Minio is None:
                raise ImportError(
                    "minio client is unavailable in this environment"
                ) from _MINIO_IMPORT_ERROR
            self._client = Minio(
                endpoint=self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure,
            )
        return self._client

    def ensure_bucket(self) -> None:
        """Create the target bucket if it does not already exist."""
        client = self._get_client()
        if not client.bucket_exists(self.bucket):
            client.make_bucket(self.bucket)

    def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
        """List objects in ``self.bucket`` matching ``prefix`` recursively."""
        objects = self._get_client().list_objects(
            self.bucket,
            prefix=prefix,
            recursive=True,
        )
        return [
            ObjectMeta(
                key=obj.object_name,
                size=obj.size or 0,
                etag=obj.etag,
            )
            for obj in objects
            if obj.object_name is not None and not getattr(obj, "is_dir", False)
        ]

    def get_object_bytes(self, key: str) -> bytes:
        """Download raw bytes for ``key`` and always release HTTP resources."""
        response = self._get_client().get_object(self.bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def put_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Upload ``data`` bytes to ``key`` in ``self.bucket``."""
        payload = io.BytesIO(data)
        self._get_client().put_object(
            self.bucket,
            key,
            payload,
            length=len(data),
            content_type=content_type,
        )

    def delete_object(self, key: str) -> None:
        """Remove object ``key`` from ``self.bucket``."""
        self._get_client().remove_object(self.bucket, key)

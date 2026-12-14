"""Cloud portability stub adapters for GCP Cloud Storage and Azure ADLS Gen2."""

from __future__ import annotations

from rag_copilot.storage.base import ObjectMeta


class GCSStore:
    """Google Cloud Storage (GCS) adapter blueprint implementing ``ObjectStorePort``.

    Migration guide (GCP Cloud Run / Cloud Composer):
    1. Install ``google-cloud-storage`` and authenticate via Workload Identity or ADC.
    2. Initialize ``google.cloud.storage.Client(project=self.project)`` and resolve
       ``bucket = client.bucket(self.bucket_name)``.
    3. Map ``list_objects`` -> ``client.list_blobs(bucket, prefix=prefix)``,
       ``get_object_bytes`` -> ``bucket.blob(key).download_as_bytes()``,
       ``put_object_bytes`` -> ``bucket.blob(key).upload_from_string(data, content_type=content_type)``,
       and ``delete_object`` -> ``bucket.blob(key).delete()``.
    """

    def __init__(self, bucket_name: str = "", project: str | None = None) -> None:
        self.bucket_name = bucket_name
        self.project = project

    def _not_implemented(self) -> NotImplementedError:
        return NotImplementedError(
            "GCSStore is a cloud-portability stub. Install `google-cloud-storage` "
            "and implement using `google.cloud.storage.Client`."
        )

    def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
        raise self._not_implemented()

    def get_object_bytes(self, key: str) -> bytes:
        raise self._not_implemented()

    def put_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        raise self._not_implemented()

    def delete_object(self, key: str) -> None:
        raise self._not_implemented()


class ADLSStore:
    """Azure Data Lake Storage Gen2 (ADLS) adapter blueprint implementing ``ObjectStorePort``.

    Migration guide (Azure Container Apps / Azure Data Factory):
    1. Install ``azure-storage-file-datalake`` and ``azure-identity``.
    2. Initialize ``DataLakeServiceClient(account_url=self.account_url, credential=DefaultAzureCredential())``
       and resolve ``fs = service.get_file_system_client(self.file_system)``.
    3. Map ``list_objects`` -> ``fs.get_paths(path=prefix, recursive=True)``,
       ``get_object_bytes`` -> ``fs.get_file_client(key).download_file().readall()``,
       ``put_object_bytes`` -> ``fs.get_file_client(key).upload_data(data, overwrite=True, content_settings=...)``,
       and ``delete_object`` -> ``fs.get_file_client(key).delete_file()``.
    """

    def __init__(self, account_url: str = "", file_system: str = "") -> None:
        self.account_url = account_url
        self.file_system = file_system

    def _not_implemented(self) -> NotImplementedError:
        return NotImplementedError(
            "ADLSStore is a cloud-portability stub. Install `azure-storage-file-datalake` "
            "and implement using `DataLakeServiceClient`."
        )

    def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
        raise self._not_implemented()

    def get_object_bytes(self, key: str) -> bytes:
        raise self._not_implemented()

    def put_object_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        raise self._not_implemented()

    def delete_object(self, key: str) -> None:
        raise self._not_implemented()

from __future__ import annotations

import boto3
from botocore.exceptions import ClientError

from rag.core.interfaces import ObjectStore
from rag.core.settings import Settings


class S3ObjectStore(ObjectStore):
    def __init__(self, bucket: str, region: str | None = None):
        self.bucket = bucket
        self._s3 = boto3.client("s3", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "S3ObjectStore":
        return cls(settings.require("DOCS_BUCKET"), settings.get("AWS_REGION"))

    def get(self, key: str) -> bytes:
        return self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=key)

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def list_keys(self, prefix: str, start_after: str = "", limit: int = 1000) -> list[str]:
        resp = self._s3.list_objects_v2(
            Bucket=self.bucket, Prefix=prefix, StartAfter=start_after, MaxKeys=min(limit, 1000)
        )
        return [o["Key"] for o in resp.get("Contents", [])]

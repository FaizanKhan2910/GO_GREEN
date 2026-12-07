"""S3-compatible storage implementation."""

import os

import boto3

from .base import Storage


class S3Storage(Storage):
    """Store analysis files in an S3-compatible bucket."""

    def __init__(self) -> None:
        """Initialize S3 from environment variables."""
        self.bucket = os.getenv("S3_BUCKET", "")
        kwargs: dict[str, object] = {"service_name": "s3"}
        endpoint = os.getenv("S3_ENDPOINT")
        if endpoint:
            kwargs["endpoint_url"] = endpoint
        access = os.getenv("S3_ACCESS_KEY")
        secret = os.getenv("S3_SECRET_KEY")
        if access and secret:
            kwargs["aws_access_key_id"] = access
            kwargs["aws_secret_access_key"] = secret
        self.client = boto3.client(**kwargs)

    def save(self, analysis_id: str, filename: str, data: bytes) -> None:
        """Save bytes under an analysis id."""
        self.client.put_object(Bucket=self.bucket, Key=f"{analysis_id}/{filename}", Body=data)

    def read(self, analysis_id: str, filename: str) -> bytes:
        """Read bytes for an analysis id."""
        response = self.client.get_object(Bucket=self.bucket, Key=f"{analysis_id}/{filename}")
        return response["Body"].read()

    def exists(self, analysis_id: str, filename: str) -> bool:
        """Check whether a file exists."""
        try:
            self.client.head_object(Bucket=self.bucket, Key=f"{analysis_id}/{filename}")
            return True
        except Exception:
            return False

    def list_ids(self) -> list[str]:
        """List stored analysis ids."""
        response = self.client.list_objects_v2(Bucket=self.bucket, Delimiter="/")
        prefixes = response.get("CommonPrefixes", [])
        return sorted(str(prefix["Prefix"]).rstrip("/") for prefix in prefixes)

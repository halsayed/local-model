from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from datetime import datetime

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

_REQUIRED = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ENDPOINT_URL",
    "S3_BUCKET_NAME",
)

_client = None
_client_lock = threading.Lock()


@dataclass
class StoredFile:
    path: str
    size: int
    key: str


@dataclass
class StoredModel:
    org: str
    name: str
    repo_id: str
    total_size: int = 0
    file_count: int = 0
    updated: datetime | None = None
    files: list[StoredFile] = field(default_factory=list)


def bucket() -> str:
    return os.environ["S3_BUCKET_NAME"]


def endpoint() -> str:
    return os.environ["AWS_ENDPOINT_URL"].rstrip("/")


def model_url(org: str, name: str) -> str:
    return f"{endpoint()}/{bucket()}/{org}/{name}"


def s3():
    global _client
    with _client_lock:
        if _client is None:
            missing = [name for name in _REQUIRED if not os.environ.get(name, "").strip()]
            if missing:
                names = ", ".join(missing)
                raise RuntimeError(f"Missing storage settings: {names}")
            _client = boto3.client(
                "s3",
                endpoint_url=os.environ["AWS_ENDPOINT_URL"],
                aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                config=Config(
                    s3={"addressing_style": "path"},
                    retries={"max_attempts": 5, "mode": "standard"},
                ),
            )
        return _client


def _missing(exc: ClientError) -> bool:
    code = exc.response.get("Error", {}).get("Code", "")
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


def list_models() -> list[StoredModel]:
    groups: dict[str, StoredModel] = {}
    token = None
    client = s3()
    name = bucket()
    while True:
        kwargs = {"Bucket": name}
        if token:
            kwargs["ContinuationToken"] = token
        response = client.list_objects_v2(**kwargs)
        for obj in response.get("Contents") or []:
            key = obj["Key"]
            parts = key.split("/")
            if len(parts) < 3 or any(part in {"", ".", ".."} for part in parts):
                continue
            rel = "/".join(parts[2:])
            if not rel:
                continue
            repo_id = f"{parts[0]}/{parts[1]}"
            model = groups.get(repo_id)
            if model is None:
                model = StoredModel(org=parts[0], name=parts[1], repo_id=repo_id)
                groups[repo_id] = model
            size = int(obj.get("Size") or 0)
            model.files.append(StoredFile(path=rel, size=size, key=key))
            model.total_size += size
            model.file_count += 1
            modified = obj.get("LastModified")
            if modified is not None and (model.updated is None or modified > model.updated):
                model.updated = modified
        if not response.get("IsTruncated"):
            break
        token = response.get("NextContinuationToken")

    models = list(groups.values())
    for model in models:
        model.files.sort(key=lambda item: item.path)
    models.sort(key=lambda item: (item.org.lower(), item.name.lower()))
    return models


def get_bytes(key: str) -> bytes | None:
    try:
        obj = s3().get_object(Bucket=bucket(), Key=key)
    except ClientError as exc:
        if _missing(exc):
            return None
        raise
    return obj["Body"].read()


def get_text(key: str, limit: int = 2_000_000) -> str | None:
    data = get_bytes(key)
    if data is None:
        return None
    if len(data) > limit:
        data = data[:limit]
    return data.decode("utf-8", errors="replace")


def head(key: str) -> dict | None:
    try:
        return s3().head_object(Bucket=bucket(), Key=key)
    except ClientError as exc:
        if _missing(exc):
            return None
        raise


def presign(key: str, expires: int = 3600) -> str:
    return s3().generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket(), "Key": key},
        ExpiresIn=expires,
    )


def upload_file(local_path: str, key: str) -> None:
    s3().upload_file(local_path, bucket(), key)

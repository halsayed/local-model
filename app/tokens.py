from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def token_path() -> Path:
    return data_dir() / "hf_token"


def token_source() -> str:
    """Where the active token comes from: file, env, or none."""
    path = token_path()
    if path.exists():
        if path.read_text(encoding="utf-8").strip():
            return "file"
        return "none"
    if os.environ.get("HF_TOKEN", "").strip():
        return "env"
    return "none"


def get_token() -> str | None:
    path = token_path()
    if path.exists():
        value = path.read_text(encoding="utf-8").strip()
        return value or None
    value = os.environ.get("HF_TOKEN", "").strip()
    return value or None


def clean_token(value: str) -> str:
    token = (value or "").strip()
    if not token:
        return ""
    if any(char in token for char in "\r\n\t "):
        raise ValueError("Token must be a single value with no spaces.")
    if len(token) > 256:
        raise ValueError("Token is too long.")
    return token


def save_token(value: str) -> None:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.strip() + "\n", encoding="utf-8")
    path.chmod(0o600)


def clear_token() -> None:
    """Forget a saved token and use HF_TOKEN from the environment again."""
    path = token_path()
    if path.exists():
        path.unlink()

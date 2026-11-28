from __future__ import annotations

import re
from datetime import datetime

_SECRET = re.compile(
    r"hf_[A-Za-z0-9]+|Bearer\s+\S+|(?:secret|token|password|authorization)\s*[=:]\s*\S+",
    re.IGNORECASE,
)


def human_size(num: int | None) -> str:
    if num is None:
        return "0 B"
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{int(num)} B"


def format_date(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.strftime("%Y-%m-%d")


def scrub(text: str, limit: int = 400) -> str:
    cleaned = _SECRET.sub("…", text or "")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass

from app.cards import Features, parse_features, render_readme
from app.storage import StoredModel, list_models
from app import storage

log = logging.getLogger(__name__)

TTL_SECONDS = 60

_lock = threading.Lock()
_cache: tuple[float, list[CatalogEntry]] | None = None


@dataclass
class CatalogEntry:
    model: StoredModel
    features: Features
    readme_html: str


def _load(model: StoredModel) -> CatalogEntry:
    try:
        readme = storage.get_text(f"{model.repo_id}/README.md") or ""
        config_text = storage.get_text(f"{model.repo_id}/config.json")
        config = None
        if config_text:
            try:
                parsed = json.loads(config_text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                config = parsed
        features = parse_features(readme, config)
        html = render_readme(readme, model.org, model.name) if readme else ""
        return CatalogEntry(model=model, features=features, readme_html=html)
    except Exception:
        log.exception("Could not read the model card for %s", model.repo_id)
        return CatalogEntry(model=model, features=Features(), readme_html="")


def _build() -> list[CatalogEntry]:
    models = list_models()
    from concurrent.futures import ThreadPoolExecutor

    if not models:
        return []
    workers = min(8, len(models))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_load, models))


def get_catalog() -> list[CatalogEntry]:
    global _cache
    now = time.monotonic()
    with _lock:
        if _cache is not None and now - _cache[0] < TTL_SECONDS:
            return _cache[1]
        entries = _build()
        _cache = (time.monotonic(), entries)
        return entries


def get_entry(org: str, name: str) -> CatalogEntry | None:
    for entry in get_catalog():
        if entry.model.org == org and entry.model.name == name:
            return entry
    return None


def invalidate() -> None:
    global _cache
    with _lock:
        _cache = None


def grouped(entries: list[CatalogEntry]) -> list[tuple[str, list[CatalogEntry]]]:
    groups: list[tuple[str, list[CatalogEntry]]] = []
    current_org = None
    current: list[CatalogEntry] = []
    for entry in entries:
        if entry.model.org != current_org:
            if current_org is not None:
                groups.append((current_org, current))
            current_org = entry.model.org
            current = [entry]
        else:
            current.append(entry)
    if current_org is not None:
        groups.append((current_org, current))
    return groups

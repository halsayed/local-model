from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from app import catalog, storage
from app.format import scrub
from app.tokens import get_token

log = logging.getLogger(__name__)

_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REV = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

try:
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )
except ImportError:  # huggingface_hub < 0.26
    from huggingface_hub.utils import (  # type: ignore
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )


@dataclass
class Job:
    state: str
    repo_id: str
    revision: str | None
    files_done: int = 0
    files_total: int = 0
    current_file: str | None = None
    message: str | None = None
    error_kind: str | None = None
    started: str = ""
    finished: str | None = None


def parse_repo_id(value: str) -> str:
    repo_id = (value or "").strip()
    if not _REPO.fullmatch(repo_id):
        raise ValueError("Enter a repo id like meta-llama/Llama-Guard-3-1B-INT4.")
    return repo_id


def parse_revision(value: str | None) -> str | None:
    revision = (value or "").strip()
    if not revision:
        return None
    if not _REV.fullmatch(revision):
        raise ValueError("Revision must be a branch, tag, or commit without slashes.")
    return revision


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _wanted(path: str) -> bool:
    parts = path.split("/")
    return bool(path) and not any(part in {".git", ".cache", ".", ".."} for part in parts)


def _gated_message(exc: Exception) -> str | None:
    if isinstance(exc, GatedRepoError):
        return (
            "This repository is gated. Add a Hugging Face token that has been "
            "granted access, then try the download again."
        )
    status = getattr(exc, "response", None)
    code = getattr(status, "status_code", None)
    if code in {401, 403} or isinstance(exc, HfHubHTTPError) and code in {401, 403}:
        return (
            "Hugging Face refused this download. Check the token on the Token page "
            "and confirm it has access to the repository."
        )
    return None


class Runner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.job: Job | None = None

    def snapshot(self) -> dict:
        with self._lock:
            if self.job is None:
                return {"state": "idle"}
            data = asdict(self.job)
        total = data["files_total"] or 0
        data["percent"] = int(data["files_done"] * 100 / total) if total else 0
        return data

    def start(self, repo_id: str, revision: str | None, token: str | None) -> None:
        with self._lock:
            if self.job is not None and self.job.state == "running":
                raise RuntimeError("A download is already running.")
            self.job = Job(
                state="running",
                repo_id=repo_id,
                revision=revision,
                started=_now(),
                message="Listing files",
            )
            self._cancel.clear()
        threading.Thread(
            target=self._run,
            args=(repo_id, revision, token),
            daemon=True,
            name="hf-download",
        ).start()

    def cancel(self) -> None:
        self._cancel.set()

    def _update(self, **kwargs) -> None:
        with self._lock:
            if self.job is None:
                return
            for key, value in kwargs.items():
                setattr(self.job, key, value)

    def _finish(self, state: str, message: str, error_kind: str | None = None) -> None:
        self._update(
            state=state,
            message=message,
            error_kind=error_kind,
            current_file=None,
            finished=_now(),
        )

    def _run(self, repo_id: str, revision: str | None, token: str | None) -> None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub import HfApi

        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass

        try:
            api = HfApi(token=token)
            files = [
                path.lstrip("/")
                for path in api.list_repo_files(repo_id, revision=revision)
                if _wanted(path.lstrip("/"))
            ]
        except RepositoryNotFoundError:
            self._finish("error", "That repository was not found on Hugging Face.", "missing")
            return
        except Exception as exc:
            gated = _gated_message(exc)
            if gated:
                self._finish("error", gated, "gated")
                return
            log.exception("Could not list %s", repo_id)
            self._finish("error", scrub(str(exc)) or "Could not list repository files.")
            return

        self._update(files_total=len(files), message="Downloading")
        if not files:
            self._finish("done", "The repository has no files to store.")
            catalog.invalidate()
            return

        try:
            with tempfile.TemporaryDirectory(prefix="hf-download-") as tmp:
                cache = os.path.join(tmp, "cache")
                os.makedirs(cache, exist_ok=True)
                os.environ["HF_HOME"] = tmp
                os.environ["HF_HUB_CACHE"] = cache
                os.environ["HUGGINGFACE_HUB_CACHE"] = cache
                for index, path in enumerate(files, start=1):
                    if self._cancel.is_set():
                        self._finish(
                            "cancelled",
                            "Download cancelled. Files already uploaded are in storage.",
                        )
                        catalog.invalidate()
                        return
                    self._update(current_file=path, files_done=index - 1)
                    local = hf_hub_download(
                        repo_id=repo_id,
                        filename=path,
                        revision=revision,
                        token=token,
                        local_dir=tmp,
                        cache_dir=cache,
                    )
                    storage.upload_file(local, f"{repo_id}/{path}")
                    try:
                        os.unlink(local)
                    except OSError:
                        pass
                    shutil.rmtree(cache, ignore_errors=True)
                    shutil.rmtree(os.path.join(tmp, ".cache"), ignore_errors=True)
                    os.makedirs(cache, exist_ok=True)
                    self._update(files_done=index)
        except Exception as exc:
            gated = _gated_message(exc)
            if gated:
                self._finish("error", gated, "gated")
            else:
                log.exception("Download failed for %s", repo_id)
                self._finish("error", scrub(str(exc)) or "Download failed.")
            catalog.invalidate()
            return

        catalog.invalidate()
        self._finish("done", f"Stored {len(files)} files.")


runner = Runner()


def active_token(override: str | None) -> str | None:
    if override:
        return override
    return get_token()

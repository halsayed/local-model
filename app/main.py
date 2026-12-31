from __future__ import annotations

import logging
import mimetypes
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import catalog, storage
from app.cards import detail_rows
from app.download import active_token, parse_repo_id, parse_revision, runner
from app.format import format_date, human_size, scrub
from app.tokens import clean_token, clear_token, get_token, save_token, token_source

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(ROOT / "templates"))
templates.env.filters["human_size"] = human_size
templates.env.filters["format_date"] = format_date

app = FastAPI(title="Local models")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

RAW_LIMIT = 20 * 1024 * 1024


def render(request: Request, name: str, status_code: int = 200, **context):
    path = request.url.path
    if path.startswith("/download"):
        active = "download"
    elif path.startswith("/settings"):
        active = "token"
    else:
        active = "catalog"
    context["active"] = active
    return templates.TemplateResponse(request, name, context, status_code=status_code)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index(request: Request):
    try:
        groups = catalog.grouped(catalog.get_catalog())
    except Exception as exc:
        log.exception("Could not list models")
        return render(
            request,
            "index.html",
            status_code=502,
            groups=[],
            error=scrub(str(exc)) or "Could not list models from storage.",
        )
    return render(request, "index.html", groups=groups, error=None)


@app.get("/models/{org}/{name}")
def model_page(request: Request, org: str, name: str):
    try:
        entry = catalog.get_entry(org, name)
    except Exception as exc:
        log.exception("Could not open %s/%s", org, name)
        return render(
            request,
            "error.html",
            status_code=502,
            message=scrub(str(exc)) or "Could not open that model.",
        )
    if entry is None:
        raise HTTPException(status_code=404, detail="That model is not in the catalog.")
    files = [
        {"path": item.path, "size": item.size, "url": storage.presign(item.key)}
        for item in entry.model.files
    ]
    return render(
        request,
        "model.html",
        entry=entry,
        rows=detail_rows(entry.features),
        files=files,
        s3_url=storage.model_url(entry.model.org, entry.model.name),
    )


@app.get("/models/{org}/{name}/raw/{path:path}")
def raw_file(org: str, name: str, path: str):
    parts = path.split("/")
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise HTTPException(status_code=400, detail="That file path is not allowed.")
    key = f"{org}/{name}/{path}"
    info = storage.head(key)
    if info is None:
        raise HTTPException(status_code=404, detail="That file is not stored.")
    size = int(info.get("ContentLength") or 0)
    if size > RAW_LIMIT:
        return RedirectResponse(storage.presign(key))
    data = storage.get_bytes(key)
    if data is None:
        raise HTTPException(status_code=404, detail="That file is not stored.")
    media = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return Response(content=data, media_type=media)


@app.get("/download")
def download_page(request: Request):
    return render(request, "download.html", job=runner.snapshot(), form_error=None)


@app.post("/download")
def start_download(
    request: Request,
    repo_id: str = Form(""),
    revision: str = Form(""),
    token: str = Form(""),
):
    try:
        parsed_repo = parse_repo_id(repo_id)
        parsed_revision = parse_revision(revision)
        override = clean_token(token)
    except ValueError as exc:
        return render(
            request,
            "download.html",
            status_code=400,
            job=runner.snapshot(),
            form_error=str(exc),
            repo_id=repo_id,
            revision=revision,
        )
    if runner.snapshot().get("state") == "running":
        return render(
            request,
            "download.html",
            status_code=409,
            job=runner.snapshot(),
            form_error="A download is already running.",
            repo_id=repo_id,
            revision=revision,
        )
    try:
        runner.start(parsed_repo, parsed_revision, active_token(override))
    except RuntimeError as exc:
        return render(
            request,
            "download.html",
            status_code=409,
            job=runner.snapshot(),
            form_error=str(exc),
            repo_id=repo_id,
            revision=revision,
        )
    return RedirectResponse("/download", status_code=303)


@app.post("/download/cancel")
def cancel_download():
    runner.cancel()
    return RedirectResponse("/download", status_code=303)


@app.get("/api/jobs/current")
def current_job():
    return runner.snapshot()


@app.get("/settings")
def settings_page(request: Request, saved: int = 0, cleared: int = 0):
    return render(
        request,
        "settings.html",
        source=token_source(),
        has_token=bool(get_token()),
        saved=bool(saved),
        cleared=bool(cleared),
        form_error=None,
    )


@app.post("/settings")
def update_settings(
    request: Request,
    token: str = Form(""),
    clear: str = Form(""),
):
    if clear == "1":
        clear_token()
        return RedirectResponse("/settings?cleared=1", status_code=303)
    try:
        cleaned = clean_token(token)
    except ValueError as exc:
        return render(
            request,
            "settings.html",
            status_code=400,
            source=token_source(),
            has_token=bool(get_token()),
            saved=False,
            cleared=False,
            form_error=str(exc),
        )
    if not cleaned:
        return render(
            request,
            "settings.html",
            status_code=400,
            source=token_source(),
            has_token=bool(get_token()),
            saved=False,
            cleared=False,
            form_error="Enter a token to save, or remove the saved token.",
        )
    save_token(cleaned)
    return RedirectResponse("/settings?saved=1", status_code=303)


@app.exception_handler(404)
def not_found(request: Request, exc: HTTPException):
    detail = getattr(exc, "detail", None)
    message = detail if isinstance(detail, str) else "That page was not found."
    return render(request, "error.html", status_code=404, message=message)

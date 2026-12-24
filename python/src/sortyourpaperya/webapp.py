"""The library in the browser: `pick`, as a page that is always there.

`sypy web --serve` is what the background service runs. It holds nothing open:
each request opens the library the way a command does (`client`), so a page left
in a tab keeps neither the watcher from filing nor a command from writing, and
changes are made by the watcher when there is one. Asking the model happens
there too, because the stored key is the watcher's to read.

A document is read in the page `sypy reader` serves, on a route of its own.

The port is fixed and the token outlives a restart, so the page can be
bookmarked. `sypy web` lets a browser in: it asks the running server, with the
token only this user can read, for an address that works once.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import secrets
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import duckdb
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import client, protocol, recategorize
from .config import resolve_settings, state_dir
from .db import Paper
from .library import DB_FILE, Library, LibraryError
from .naming import split_category
from .reader import WEB, Guard, Reader, content_security_policy, refuse

log = logging.getLogger(__name__)

# Fixed, so that the address can be kept. `SYPY` on a telephone.
DEFAULT_PORT = 7979

# How long an address handed out by `sypy web` can be used, once.
TICKET_SECONDS = 600.0

# A document left alone this long and then selected in again starts a new note.
# Long, because a browser slows a background tab's requests to one a minute.
SITTING_SECONDS = 30 * 60.0

# The most of one note that is sent to the page.
MAX_NOTE_CHARS = 200_000

# What an action on a document may fail with, and the page should be told.
FAILURES = (RuntimeError, OSError, duckdb.Error)


# ---- the running server, as another process finds it -----------------------


def _record_path() -> Path:
    return state_dir() / "web.json"


def _record() -> dict[str, Any]:
    try:
        kept = json.loads(_record_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def remember(port: int, library_root: Path) -> str:
    """Write down where this server is, and return the token it answers to.

    The token is kept from one run to the next. Browsers hold on to it, and a
    restart would otherwise lock every one of them out.
    """
    token = _record().get("token")
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_urlsafe(32)
    path = _record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f"{path.name}.{os.getpid()}")
    handle = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        json.dump({"token": token, "port": port, "library": str(library_root)}, file)
    os.replace(fresh, path)
    return token


def _ask(method: str, path: str) -> dict[str, Any] | None:
    """One request to the running server, or None when there is none."""
    kept = _record()
    if not isinstance(kept.get("port"), int) or not isinstance(kept.get("token"), str):
        return None
    # Not urllib: a proxy in the environment would be asked for 127.0.0.1.
    connection = http.client.HTTPConnection("127.0.0.1", kept["port"], timeout=5)
    try:
        connection.request(method, path, headers={"x-sypy-token": kept["token"]})
        response = connection.getresponse()
        said = json.loads(response.read())
        return {**said, "port": kept["port"]} if response.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        connection.close()


def serving() -> Path | None:
    """The library the running page shows, or None when none is running."""
    said = _ask("GET", "/api/ping")
    return Path(said["library"]) if said else None


def address(library_root: Path, file_id: str | None = None) -> str | None:
    """An address that lets one browser in, once, if this library has a page."""
    shown = serving()
    if shown is None or shown.resolve() != library_root.resolve():
        return None
    said = _ask("POST", "/api/ticket")
    if said is None:
        return None
    paper = f"&paper={file_id}" if file_id else ""
    return f"http://127.0.0.1:{said['port']}/#once={said['ticket']}{paper}"


def open_browser(url: str) -> None:
    """Open an address, without waiting for a browser that is waited for."""
    import webbrowser

    opening = threading.Thread(target=webbrowser.open, args=(url,), daemon=True)
    opening.start()
    opening.join(3)  # long enough to have started it


# ---- the server ------------------------------------------------------------


@dataclass
class _Sitting:
    """A document being read, and when the page last asked about it."""

    reader: Reader
    used: float


class WebApp:
    def __init__(self, library_root: Path, token: str) -> None:
        self.root = library_root
        self.token = token
        self._tickets: dict[str, float] = {}
        self._sittings: dict[str, _Sitting] = {}
        self._papers: dict[str, Paper] = {}
        self._version = ""
        # One visit to the library at a time. DuckDB refuses a reading and a
        # writing connection to one file from the same process.
        self._visiting = threading.Lock()

    # ---- who may ask

    def _admits(self, path: str, given: bytes) -> bool:
        if path == "/api/enter":
            now = time.monotonic()
            self._tickets = {t: end for t, end in self._tickets.items() if end > now}
            return any(secrets.compare_digest(given, t.encode()) for t in self._tickets)
        return secrets.compare_digest(given, self.token.encode())

    async def ticket(self, _request: Request) -> JSONResponse:
        ticket = secrets.token_urlsafe(24)
        self._tickets[ticket] = time.monotonic() + TICKET_SECONDS
        return JSONResponse({"ticket": ticket})

    async def enter(self, request: Request) -> JSONResponse:
        """Trade a ticket for the token. `Guard` has checked it."""
        self._tickets.pop(request.headers["x-sypy-token"], None)
        return JSONResponse({"token": self.token})

    async def ping(self, _request: Request) -> JSONResponse:
        return JSONResponse({"library": str(self.root)})

    # ---- the list

    def _stamp(self) -> str:
        """Changes when the library does, and costs no visit to it."""
        stamps = []
        for name in (DB_FILE, f"{DB_FILE}.wal"):
            try:
                stat = (self.root / name).stat()
                stamps.append(f"{stat.st_mtime_ns}-{stat.st_size}")
            except OSError:
                stamps.append("")
        return ".".join(stamps)

    def _load(self) -> None:
        with self._visiting:
            # Taken before reading: a change made meanwhile is then seen as one.
            version = self._stamp()
            if version == self._version:
                return
            with client.to_read(self.root) as library:
                papers = library.db.all_papers()
            self._papers = {paper.file_id: paper for paper in papers}
            self._version = version

    def _paper(self, file_id: str) -> Paper:
        self._load()
        try:
            return self._papers[file_id]
        except KeyError:
            raise LibraryError("that document is no longer in the library") from None

    def papers(self, request: Request) -> Response:
        """Every document, or only the version when the page has this one."""
        self._load()
        answer: dict[str, Any] = {"version": self._version}
        if request.query_params.get("known") != self._version:
            answer["papers"] = [_listed(paper) for paper in self._papers.values()]
        return JSONResponse(answer)

    # ---- one document

    def _path(self, paper: Paper) -> Path:
        # Arithmetic: this opens no connection.
        path = Library(self.root, read_only=True).store_path(paper)
        if not path.is_file():
            raise LibraryError(f"no file at {path}")
        return path

    def _reader(self, file_id: str) -> Reader:
        now = time.monotonic()
        self._sittings = {
            key: sitting
            for key, sitting in self._sittings.items()
            if now - sitting.used < SITTING_SECONDS
        }
        sitting = self._sittings.get(file_id)
        if sitting is None:
            paper = self._paper(file_id)
            sitting = _Sitting(Reader(paper, self._path(paper)), now)
            self._sittings[file_id] = sitting
        sitting.used = now
        return sitting.reader

    async def state(self, request: Request) -> Response:
        reader = await run_in_threadpool(self._reader, request.path_params["id"])
        return await reader.state(request)

    async def pdf(self, request: Request) -> Response:
        reader = await run_in_threadpool(self._reader, request.path_params["id"])
        return await reader.pdf(request)

    async def select(self, request: Request) -> Response:
        reader = await run_in_threadpool(self._reader, request.path_params["id"])
        return await reader.select(request)

    def notes(self, request: Request) -> Response:
        paper = self._paper(request.path_params["id"])
        found = Library(self.root, read_only=True).notes(paper)
        return JSONResponse(
            {
                "notes": [
                    {
                        "name": path.name,
                        "text": path.read_text(encoding="utf-8", errors="replace")[
                            :MAX_NOTE_CHARS
                        ],
                    }
                    for path in found
                ]
            }
        )

    def open(self, request: Request) -> Response:
        """Hand the document to the desktop, as `o` in `pick` does."""
        from .pick import spawn, viewer

        path = self._path(self._paper(request.path_params["id"]))
        command = [viewer(), str(path)]
        if os.environ.get("INVOCATION_ID") and shutil.which("systemd-run"):
            # Under the service: this process may have started before there was
            # a desktop, and what it starts would be stopped along with it.
            command = ["systemd-run", "--user", "--quiet", "--collect", *command]
        spawn(command)
        return JSONResponse({})

    async def retag(self, request: Request) -> Response:
        """Move a document to a category, or to where the model says it goes."""
        try:
            body = await request.json()
            category, ask = body["category"], body["ask"]
            if not isinstance(category, str) or type(ask) is not bool:
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return refuse(400, "that is not a category")
        return await run_in_threadpool(
            self._retag, request.path_params["id"], category.strip(), ask
        )

    def _retag(self, file_id: str, category: str, ask: bool) -> Response:
        if ask:
            category = self._suggest(file_id, category)
        tags = split_category(category)
        if not tags:
            raise LibraryError(f"no usable category in {category!r}")
        self._change(lambda library: library.retag(file_id, tags))
        return JSONResponse({"category": tags})

    def _suggest(self, file_id: str, proposed: str) -> str:
        if client.serving(self.root):
            try:
                return client.call(self.root, "suggest", {"id": file_id, "proposed": proposed})
            except protocol.ProtocolError as err:
                if "unknown op" not in str(err):
                    raise
                raise RuntimeError(
                    "the watcher is running an older version; restart it to ask the model"
                ) from err
        from .llm import LazyOpenAiClient

        settings = resolve_settings(None, self.root)
        with self._visiting, client.to_read(self.root) as library:
            asked = recategorize.gather(library, file_id)
        return asyncio.run(
            recategorize.suggest(
                LazyOpenAiClient(settings.model),
                asked.paper,
                asked.path,
                page_cutoff=settings.page_cutoff,
                existing_categories=asked.categories,
                suggested=proposed,
            )
        ).category

    def remove(self, request: Request) -> Response:
        file_id = request.path_params["id"]
        self._change(lambda library: library.remove(file_id))
        self._sittings.pop(file_id, None)
        return JSONResponse({})

    def _change(self, change: Callable[[Library], Any]) -> None:
        with self._visiting, client.to_write(self.root) as library:
            change(library)

    # ---- the app

    def app(self) -> Starlette:
        page = "/api/paper/{id}"
        return Starlette(
            routes=[
                Route("/", lambda _request: FileResponse(WEB / "library.html")),
                Route("/read/{id}", lambda _request: FileResponse(WEB / "index.html")),
                Route("/api/enter", self.enter, methods=["POST"]),
                Route("/api/ticket", self.ticket, methods=["POST"]),
                Route("/api/ping", self.ping),
                Route("/api/papers", self.papers),
                Route(f"{page}/state", self.state),
                Route(f"{page}/pdf", self.pdf),
                Route(f"{page}/selection", self.select, methods=["POST"]),
                Route(f"{page}/notes", self.notes),
                Route(f"{page}/open", self.open, methods=["POST"]),
                Route(f"{page}/retag", self.retag, methods=["POST"]),
                Route(f"{page}/remove", self.remove, methods=["POST"]),
                Mount("/web", StaticFiles(directory=WEB)),
            ],
            middleware=[
                Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"]),
                Middleware(
                    Guard,
                    admits=self._admits,
                    refusal="run `sypy web` to open the library in this browser",
                    # The list shows a document in a frame, from here only.
                    policy=content_security_policy(framed=True),
                ),
            ],
            exception_handlers={kind: _failed for kind in FAILURES},
        )


async def _failed(_request: Request, error: Exception) -> JSONResponse:
    said = " ".join(str(error).split()) or type(error).__name__
    if isinstance(error, duckdb.IOException) and "lock" in said.lower():
        said = "another process is writing to the library; try again when it is done"
    log.info("refused: %s", said)
    return refuse(409, said)


def _listed(paper: Paper) -> dict[str, Any]:
    """A document as the list needs it. Short, because all of them are sent."""
    return {
        "id": paper.file_id,
        "title": paper.title or paper.original_name or paper.store_name,
        "authors": paper.authors,
        "year": paper.year,
        "tags": paper.tags,
        "keywords": paper.keywords,
        "file": paper.original_name,
        "size": paper.size_bytes,
        "added": paper.created_at_ms,
        "changed": paper.updated_at_ms,
    }

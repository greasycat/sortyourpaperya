"""The library in the browser: `pick`, as a page that is always there.

`sypy web --serve` is what the background service runs. It holds nothing open:
each request opens the library the way a command does (`client`), so a page left
in a tab keeps neither the watcher from filing nor a command from writing, and
changes are made by the watcher when there is one. Asking the model happens
there too, because the stored key is the watcher's to read.

A document is read in the page `sypy reader` serves, on a route of its own.

The port is fixed and the token outlives a restart, so the page can be
bookmarked. `sypy web` lets a browser in: it asks the running server, with the
token only this user can read, for an address that works once, and only for a
program of this user's. Other devices can be let in as well (`sharing`), with an
address of their own kind.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import http.client
import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import duckdb
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import client, protocol, recategorize
from . import selection as selections
from .config import resolve_settings, state_dir
from .db import Paper
from .library import DB_FILE, Library, LibraryError
from .naming import split_category
from .reader import WEB, Guard, Reader, content_security_policy, refuse
from .sharing import Door, Network, is_away, own_address

log = logging.getLogger(__name__)

# Fixed, so that the address can be kept. `SYPY` on a telephone.
DEFAULT_PORT = 7979

NO_BROWSER = "no browser could be started. This address works once:"

# How long an address handed out by `sypy web` can be used, once.
TICKET_SECONDS = 600.0

# A document left alone this long and then selected in again starts a new note.
# Long, because a browser slows a background tab's requests to one a minute.
SITTING_SECONDS = 30 * 60.0

# The most of one note that is sent to the page.
MAX_NOTE_CHARS = 200_000

# A keyword is a few words. Someone may paste a paragraph.
MAX_KEYWORD_CHARS = 120

# What an action on a document may fail with, and the page should be told.
FAILURES = (RuntimeError, OSError, duckdb.Error)


class NoLibrary(LibraryError):
    """The library's folder or its database is not there."""


# ---- the running servers, as another process finds them --------------------
#
# The token is this user's and the same for every server. Each writes down its
# own port and library, so that one run in a terminal for a while does not hide
# the one that is always there.


def _token_path() -> Path:
    return state_dir() / "web.json"


def _place_path(port: int) -> Path:
    return state_dir() / "web" / f"{port}.json"


def _kept(path: Path) -> dict[str, Any]:
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) else {}


def _keep(path: Path, kept: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f"{path.name}.{os.getpid()}")
    handle = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        json.dump(kept, file)
    os.replace(fresh, path)


def remember(port: int, library_root: Path, networks: tuple[Network, ...] = ()) -> str:
    """Write down where this server is, and return the token it answers to.

    The token is kept from one run to the next. Browsers hold on to it, and a
    restart would otherwise lock every one of them out.
    """
    token = _kept(_token_path()).get("token")
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_urlsafe(32)
        _keep(_token_path(), {"token": token})
    _keep(
        _place_path(port),
        {"library": str(library_root.resolve()), "networks": [one.value for one in networks]},
    )
    return token


def forget(port: int) -> None:
    """Take back what `remember` wrote about the server on this port."""
    _place_path(port).unlink(missing_ok=True)


def _places() -> dict[int, Path]:
    """Where a server has been, by port. One that was killed is still in here."""
    places = {}
    for path in sorted(_place_path(0).parent.glob("*.json")):
        library = _kept(path).get("library")
        if path.stem.isdecimal() and isinstance(library, str):
            places[int(path.stem)] = Path(library)
    return places


def _proof(token: str, port: int, nonce: str) -> str:
    return hmac.new(token.encode(), f"{port} {nonce}".encode(), "sha256").hexdigest()


@contextlib.contextmanager
def _reached(port: int) -> Iterator[Callable[..., str | None] | None]:
    """A way to get a ticket from our server on this port, or None if it is not there.

    Any user may listen on a port ours has left, and would be handed the token.
    So the server first shows that it knows it, and what follows goes down that
    same connection and no other.
    """
    token = _kept(_token_path()).get("token")
    # Not urllib: a proxy in the environment would be asked for 127.0.0.1.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

    def ask(method: str, path: str, **headers: str) -> dict[str, Any]:
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        said = json.loads(response.read())
        return said if response.status == 200 and isinstance(said, dict) else {}

    def ticket(*, away: bool = False) -> str | None:
        path = "/api/ticket?away=1" if away else "/api/ticket"
        try:
            return ask("POST", path, **{"x-sypy-token": token}).get("ticket")
        except (OSError, ValueError, http.client.HTTPException):
            return None

    try:
        ours = False
        if isinstance(token, str):
            with contextlib.suppress(OSError, ValueError, http.client.HTTPException):
                connection.connect()
                connection.auto_open = 0  # never a second one, to who knows whom
                nonce = secrets.token_hex(16)
                proof = ask("GET", f"/api/ping?nonce={nonce}").get("proof")
                ours = isinstance(proof, str) and hmac.compare_digest(
                    proof.encode(), _proof(token, port, nonce).encode()
                )
        yield ticket if ours else None
    finally:
        connection.close()


def serving() -> list[Path]:
    """The libraries that have a page running."""
    found = []
    for port, library in _places().items():
        with _reached(port) as ticket:
            if ticket:
                found.append(library)
    return found


def address(library_root: Path, file_id: str | None = None) -> str | None:
    """An address that lets one browser in, once, if this library has a page."""
    for port, library in _places().items():
        if library != library_root.resolve():
            continue
        with _reached(port) as ticket:
            if ticket and (once := ticket()):
                paper = f"&paper={file_id}" if file_id else ""
                return f"http://127.0.0.1:{port}/#once={once}{paper}"
    return None


def links(library_root: Path) -> dict[Network, str | None] | None:
    """An address for another device on each network this library is shared with.

    Each lets one browser in, once. None for a network this machine is not on;
    and None altogether if the library has no page.
    """
    for port, library in _places().items():
        if library != library_root.resolve():
            continue
        with _reached(port) as ticket:
            if not ticket:
                continue
            shared = _kept(_place_path(port)).get("networks", [])
            found: dict[Network, str | None] = {}
            for network in Network:
                if network.value not in shared:
                    continue
                host = own_address(network)
                once = ticket(away=True) if host else None
                found[network] = f"http://{host}:{port}/#once={once}" if once else None
            return found
    return None


def open_browser(url: str) -> bool:
    """Open an address, without waiting for a browser that is waited for.

    False when there is no browser that could be started.
    """
    import webbrowser

    opened: list[bool] = []
    opening = threading.Thread(target=lambda: opened.append(webbrowser.open(url)), daemon=True)
    opening.start()
    opening.join(3)  # long enough to have started it
    return opening.is_alive() or any(opened)


def _by_this_user(request: Request) -> bool:
    """Whether the other end of the connection belongs to whoever runs this.

    A browser is started with the ticket on its command line, which on Linux
    every user of the machine can read, and so could use it first. Elsewhere
    the kernel does not say, and this is not known to be false.
    """
    if not sys.platform.startswith("linux"):
        return True
    here, there = request.scope["server"][1], request.scope["client"][1]
    owners = set()
    # The second for a program that reaches 127.0.0.1 through an IPv6 socket.
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            ports = [int(end.rpartition(":")[2], 16) for end in fields[1:3]]
            if ports == [there, here]:
                owners.add(int(fields[7]))
    return owners == {os.getuid()}


# ---- the server ------------------------------------------------------------


@dataclass
class _Sitting:
    """A document being read, and when the page last asked about it."""

    reader: Reader
    used: float


class WebApp:
    def __init__(
        self, library_root: Path, token: str, networks: tuple[Network, ...] = ()
    ) -> None:
        self.root = library_root
        self.token = token
        self.networks = networks
        # When each ends, and whether it is for another device. One for this
        # machine has been on a command line, so it is no use from elsewhere.
        self._tickets: dict[str, tuple[float, bool]] = {}
        self._sittings: dict[str, _Sitting] = {}
        # The documents, and the version of the library they are from. Replaced
        # whole, since it is read without the lock.
        self._list: tuple[str, dict[str, Paper]] = ("", {})
        # One visit to the library at a time. DuckDB refuses a reading and a
        # writing connection to one file from the same process. Not held while
        # the watcher makes a change: it may be minutes into a pass.
        self._visiting = threading.Lock()

    # ---- who may ask

    def _admits(self, path: str, given: bytes) -> bool:
        if path == "/api/ping":
            return True  # which is asked before the token is sent
        if path == "/api/enter":
            now = time.monotonic()
            self._tickets = {t: end for t, end in self._tickets.items() if end[0] > now}
            return any(secrets.compare_digest(given, t.encode()) for t in self._tickets)
        return secrets.compare_digest(given, self.token.encode())

    async def ticket(self, request: Request) -> JSONResponse:
        ticket = secrets.token_urlsafe(24)
        away = "away" in request.query_params
        self._tickets[ticket] = time.monotonic() + TICKET_SECONDS, away
        return JSONResponse({"ticket": ticket})

    async def enter(self, request: Request) -> JSONResponse:
        """Trade a ticket for the token. `Guard` has checked it."""
        ticket = request.headers["x-sypy-token"]
        if self._tickets[ticket][1] != is_away(request):
            return refuse(403, "that address is for another device")
        if not is_away(request) and not _by_this_user(request):
            return refuse(403, "that address is for another user of this machine")
        self._tickets.pop(ticket, None)
        return JSONResponse({"token": self.token})

    async def ping(self, request: Request) -> JSONResponse:
        """Show that this server knows the token, without saying it.

        The port is the one asked on, so that an answer got here cannot be
        passed off as another port's.
        """
        port, nonce = request.scope["server"][1], request.query_params.get("nonce", "")
        return JSONResponse({"proof": _proof(self.token, port, nonce)})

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

    def _present(self) -> bool:
        """Whether there is a library to visit.

        Asked first, because opening one that is not there creates it: an empty
        one, where a folder was moved from or a drive is not mounted.
        """
        return (self.root / DB_FILE).is_file()

    def _load(self) -> tuple[str, dict[str, Paper]]:
        if self._list[0] == self._stamp():
            return self._list  # without waiting for whoever is visiting
        with self._visiting:
            # Taken before reading: a change made meanwhile is then seen as one.
            version = self._stamp()
            if version == self._list[0]:
                return self._list
            papers: list[Paper] = []
            if self._present():
                with client.to_read(self.root) as library:
                    papers = library.db.all_papers()
            elif self._list[1] or not self.root.is_dir():
                raise NoLibrary(f"no library at {self.root}")
            self._list = version, {paper.file_id: paper for paper in papers}
            return self._list

    def _paper(self, file_id: str) -> Paper:
        try:
            return self._load()[1][file_id]
        except KeyError:
            raise LibraryError("that document is no longer in the library") from None

    def papers(self, request: Request) -> Response:
        """Every document, or only the version when the page has this one."""
        version, papers = self._load()
        answer: dict[str, Any] = {"version": version}
        if request.query_params.get("known") != version:
            answer["papers"] = [_listed(paper) for paper in papers.values()]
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
        """Take a selection down, along with the documents open in other tabs."""
        return await self._with_beside(request, Reader.select)

    async def book(self, request: Request) -> Response:
        return await self._with_beside(request, Reader.book)

    async def page(self, request: Request) -> Response:
        reader = await run_in_threadpool(self._reader, request.path_params["id"])
        return await reader.page(request)

    async def _with_beside(self, request: Request, act: Callable[..., Any]) -> Response:
        file_id = request.path_params["id"]
        try:
            opened = _ids(await request.json(), "beside")
        except (ValueError, TypeError):
            return refuse(400, "that is not a list of documents")
        reader = await run_in_threadpool(self._reader, file_id)
        beside = await run_in_threadpool(self._opened, [one for one in opened if one != file_id])
        return await act(reader, request, tuple(beside))

    async def tabs(self, request: Request) -> Response:
        """The documents a page has open now, which go with what is selected in it."""
        try:
            opened = _ids(await request.json(), "papers")
        except (ValueError, TypeError):
            return refuse(400, "that is not a list of documents")
        selections.set_beside(await run_in_threadpool(self._opened, opened))
        return JSONResponse({})

    def _opened(self, file_ids: list[str]) -> list[selections.Beside]:
        found = []
        for file_id in file_ids:
            with contextlib.suppress(LibraryError):  # removed since
                reader = self._reader(file_id)
                found.append(selections.Beside(file_id, reader.title, str(reader.document)))
        return found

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

        if is_away(request):
            return refuse(403, "that would open it on the machine the library is on")
        path = self._path(self._paper(request.path_params["id"]))
        command = [viewer(), str(path)]
        if os.environ.get("INVOCATION_ID") and shutil.which("systemd-run"):
            # Under the service: this process may have started before there was
            # a desktop, and what it starts would be stopped along with it. Only
            # the opener is waited for, which may be done once the viewer is up.
            apart = ["--quiet", "--collect", "--property=KillMode=process"]
            command = ["systemd-run", "--user", *apart, *command]
        spawn(command)
        return JSONResponse({})

    async def retag(self, request: Request) -> Response:
        """Move a document to a category, or to where the model says it goes.

        With `keywords`, those replace the ones it has.
        """
        try:
            body = await request.json()
            category, ask = body["category"], body["ask"]
            keywords = _keywords(body["keywords"]) if "keywords" in body else None
            if not isinstance(category, str) or type(ask) is not bool:
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return refuse(400, "that is not a category, or those are not keywords")
        return await run_in_threadpool(
            self._retag, request.path_params["id"], category.strip(), ask, keywords
        )

    def _retag(
        self, file_id: str, category: str, ask: bool, keywords: list[str] | None
    ) -> Response:
        if ask:
            category = self._suggest(file_id, category)
        tags = split_category(category)
        if not tags:
            raise LibraryError(f"no usable category in {category!r}")
        self._change(lambda library: library.retag(file_id, tags, keywords))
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
        if not self._present():
            raise NoLibrary(f"no library at {self.root}")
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
        if not self._present():
            raise NoLibrary(f"no library at {self.root}")
        with client.writing(self.root) as library:
            if library is not None:
                change(library)
                return
        with self._visiting, Library(self.root) as library:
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
                Route("/api/tabs", self.tabs, methods=["POST"]),
                Route(f"{page}/state", self.state),
                Route(f"{page}/pdf", self.pdf),
                Route(f"{page}/selection", self.select, methods=["POST"]),
                Route(f"{page}/book", self.book, methods=["POST"]),
                Route(f"{page}/page", self.page, methods=["GET", "POST"]),
                Route(f"{page}/notes", self.notes),
                Route(f"{page}/open", self.open, methods=["POST"]),
                Route(f"{page}/retag", self.retag, methods=["POST"]),
                Route(f"{page}/remove", self.remove, methods=["POST"]),
                Mount("/web", StaticFiles(directory=WEB)),
            ],
            middleware=[
                Middleware(Door, networks=self.networks),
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


def _keywords(given: Any) -> list[str]:
    """Keywords as they are kept: on one line, each once however it is written.

    Raises:
        TypeError: if they are something else.
    """
    if not isinstance(given, list) or not all(isinstance(one, str) for one in given):
        raise TypeError("keywords")
    kept: dict[str, str] = {}
    for one in given:
        # Half a character, as pasted from a maths font, is nothing that can be kept.
        one = one.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if keyword := " ".join(one.split())[:MAX_KEYWORD_CHARS].strip():
            kept.setdefault(keyword.casefold(), keyword)
    return list(kept.values())


def _ids(body: Any, name: str) -> list[str]:
    """A list of document ids in what a page sent, each once.

    Raises:
        TypeError: if it is something else.
    """
    given = body.get(name, []) if isinstance(body, dict) else None
    if not isinstance(given, list) or not all(isinstance(one, str) for one in given):
        raise TypeError(name)
    return list(dict.fromkeys(given))


async def _failed(_request: Request, error: Exception) -> JSONResponse:
    said = " ".join(str(error).split()) or type(error).__name__
    if isinstance(error, duckdb.IOException) and "lock" in said.lower():
        said = "another process is writing to the library; try again when it is done"
    log.info("refused: %s", said)
    return refuse(410 if isinstance(error, NoLibrary) else 409, said)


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

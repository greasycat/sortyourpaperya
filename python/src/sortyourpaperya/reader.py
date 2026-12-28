"""A document open in the browser, for selecting passages in.

`sypy reader` serves one document on this machine. The page shows the PDF and
nothing else to do but select: what is selected is written down where an agent
can read it (`selection`), and the asking happens wherever that agent is.

The library is not held open. The document is looked up before the server
starts, and from then on this touches only its file, so a reader left open all
afternoon does not keep the watcher from filing.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Callable

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import selection as selections
from .db import Paper

WEB = Path(__file__).parent / "web"

# How long one started in the background may take to serve.
START_SECONDS = 60.0

# How long a reader started in the background goes on with no page open: first
# until the browser has loaded one, then long enough to survive a reload.
OPENING_SECONDS = 120.0
CLOSED_SECONDS = 15.0

# A PDF is a stranger's file. Nothing on the page may load from, or send to,
# anywhere but here.
def content_security_policy(*, framed: bool = False) -> str:
    """The policy for a page, which may be shown in a frame of our own or in none."""
    ours = "'self'" if framed else "'none'"
    return "; ".join(
        (
            "default-src 'none'",
            "script-src 'self' 'wasm-unsafe-eval'",
            "worker-src 'self'",
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:",
            "font-src 'self' data:",
            "connect-src 'self'",
            f"frame-src {ours}",
            "base-uri 'none'",
            "form-action 'none'",
            f"frame-ancestors {ours}",
        )
    )


def start_in_background(file_id: str, library_root: Path, *options: str) -> str:
    """Start `sypy reader` in a process of its own, and return what it printed.

    If the library has its page running (`webapp`), the document is opened there
    instead, unless `options` ask for something of this one.

    Returns once it is serving. Nobody watches what it prints after that, so one
    that could not start would otherwise be a page that never appears.

    Raises:
        RuntimeError: saying why, if it quits or does not serve in time.
    """
    from . import webapp

    if not options and (page := webapp.address(library_root, file_id)):
        if webapp.open_browser(page):
            return f"opened in the library at {page.partition('#')[0]}"
        return f"{webapp.NO_BROWSER}\n{page}"
    command = [
        # -P: `-m` would otherwise import from whatever folder this was run in.
        sys.executable, "-P", "-m", "sortyourpaperya.cli", "reader", file_id,
        "--library", str(library_root), "--foreground", "--until-closed", *options,
    ]  # fmt: skip
    # A file and not a pipe: it goes on writing after we stop reading.
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + START_SECONDS
        try:
            while True:
                status = process.poll()
                said = os.pread(output.fileno(), 65536, 0).decode("utf-8", "replace").strip()
                if "http://127.0.0.1:" in said:
                    return said
                if status is not None:
                    raise RuntimeError(_why(said) or f"exited with status {status}")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"the reader had not started after {START_SECONDS:.0f}s")
                time.sleep(0.05)
        except BaseException:  # ctrl-c while waiting: do not leave it behind
            process.kill()
            raise


def _why(said: str) -> str:
    """The reason in what a command printed: its error, or else its last line."""
    _, marked, reason = f"\n{said}".rpartition("\nerror: ")
    return reason if marked else said.rpartition("\n")[2]


class Reader:
    """One document being read: what the page asks of the server."""

    def __init__(
        self,
        paper: Paper,
        document: Path,
        *,
        on_closed: Callable[[], None] | None = None,
    ) -> None:
        self.paper = paper
        self._document = document
        self.title = paper.title or paper.original_name or paper.store_name
        # Answers about what is selected in this run go to one note.
        self.note = selections.note_name(datetime.now())
        self.token = secrets.token_urlsafe(24)
        # What the browser is started with, and trades for the token. A command
        # line can be read by every user of the machine; this works only once.
        self.ticket: str | None = secrets.token_urlsafe(24)
        # Whether the server is on its way down, so open pages are let go of.
        self.stopping: Callable[[], bool] = lambda: False
        # Called once nobody has the page open any more, if given.
        self.on_closed = on_closed
        self._open_pages = 0
        self._ever_open = False

    @property
    def document(self) -> Path:
        """Where the document is now: a re-tag moves it under an open reader."""
        self._document = selections.locate(self._document, self.paper.file_id)
        return self._document

    def _admits(self, path: str, given: bytes) -> bool:
        wanted = self.ticket if path == "/api/enter" else self.token
        return wanted is not None and secrets.compare_digest(given, wanted.encode())

    async def enter(self, _request: Request) -> JSONResponse:
        """Trade the ticket for the token. `Guard` has checked it."""
        self.ticket = None
        return JSONResponse({"token": self.token})

    async def state(self, _request: Request) -> JSONResponse:
        chosen = selections.current()
        mine = chosen is not None and chosen.document == str(self.document)
        return JSONResponse(
            {"title": self.title, "selection": _shown(chosen) if mine else None}
        )

    async def pdf(self, _request: Request) -> FileResponse | JSONResponse:
        if not self.document.is_file():
            return refuse(404, "the document is no longer in the library")
        return FileResponse(self.document, media_type="application/pdf")

    async def select(
        self, request: Request, beside: tuple[selections.Beside, ...] = ()
    ) -> JSONResponse:
        """Make a passage the current selection, or `clear` one by its id."""
        try:
            body = await request.json()
            if "clear" in body:
                # Only that one: another reader may have made a later selection,
                # and this page's × is not about it.
                chosen = selections.current()
                if chosen is not None and chosen.id == body["clear"]:
                    selections.clear()
                return await self.state(request)
            quote = body["quote"]
            if not isinstance(quote, str) or not quote.strip():
                raise TypeError
            first, last = body["first"], body["last"]
            if not (type(first) is int and type(last) is int and 1 <= first <= last):
                raise TypeError
            # A maths font can leave half a character, which no file can hold.
            quote = quote.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        except (ValueError, KeyError, TypeError):
            return refuse(400, "that is not a selection")
        try:
            chosen = selections.select(
                file_id=self.paper.file_id,
                title=self.title,
                document=self.document,
                first=first,
                last=last,
                quote=quote.strip(),
                note=self.note,
                beside=beside,
            )
        except OSError as err:
            return refuse(500, f"could not write the selection down: {err}")
        return JSONResponse({"selection": _shown(chosen)})

    async def book(
        self, request: Request, beside: tuple[selections.Beside, ...] = ()
    ) -> JSONResponse:
        """Have the document open as a textbook at a page.

        With none, it is not one. It is what is being read all the same, so no
        other is open as one either.
        """
        try:
            page = (await request.json())["page"]
            if page is not None and not (type(page) is int and page >= 1):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return refuse(400, "that is not a page")
        try:
            if page is None:
                selections.close_book()
            else:
                selections.open_book(
                    file_id=self.paper.file_id,
                    title=self.title,
                    document=self.document,
                    page=page,
                    note=self.note,
                    beside=beside,
                )
        except OSError as err:
            return refuse(500, f"could not write down what is open: {err}")
        return JSONResponse({})

    async def page(self, request: Request) -> JSONResponse:
        """The page the document was last read at; or, posted, the one it is at now."""
        if request.method != "POST":
            return JSONResponse({"page": selections.last_page(self.paper.file_id)})
        try:
            page = (await request.json())["page"]
            if not (type(page) is int and page >= 1):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return refuse(400, "that is not a page")
        try:
            selections.keep_page(self.paper.file_id, page)
        except OSError as err:
            return refuse(500, f"could not write the page down: {err}")
        return JSONResponse({})

    async def presence(self, request: Request) -> StreamingResponse:
        """A response that lasts as long as the page does.

        A connection rather than a heartbeat: browsers slow the timers of a tab
        in the background, and a paper left there is still being read.
        """

        async def held() -> AsyncIterator[str]:
            self._open_pages += 1
            self._ever_open = True
            try:
                yield "\n"
                while not self.stopping() and not await request.is_disconnected():
                    await asyncio.sleep(0.2)
            finally:
                self._open_pages -= 1

        return StreamingResponse(held(), media_type="text/plain")

    async def _watch_for_closing(self) -> None:
        since = time.monotonic()
        while True:
            await asyncio.sleep(0.2)
            if self._open_pages:
                since = time.monotonic()
            patience = CLOSED_SECONDS if self._ever_open else OPENING_SECONDS
            if time.monotonic() - since > patience:
                self.on_closed()
                return

    @contextlib.asynccontextmanager
    async def _running(self, _app: Starlette):
        watching = asyncio.create_task(self._watch_for_closing()) if self.on_closed else None
        yield
        if watching:
            watching.cancel()

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/", lambda _request: FileResponse(WEB / "index.html")),
                Route("/api/enter", self.enter, methods=["POST"]),
                Route("/api/state", self.state),
                Route("/api/pdf", self.pdf),
                Route("/api/presence", self.presence),
                Route("/api/selection", self.select, methods=["POST"]),
                Route("/api/book", self.book, methods=["POST"]),
                Route("/api/page", self.page, methods=["GET", "POST"]),
                Mount("/web", StaticFiles(directory=WEB)),
            ],
            middleware=[
                # A page elsewhere can point a name of its own at 127.0.0.1.
                Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"]),
                Middleware(
                    Guard,
                    admits=self._admits,
                    refusal="open the address `sypy reader` printed",
                    policy=content_security_policy(),
                ),
            ],
            lifespan=self._running,
        )


def _shown(chosen: selections.Selection) -> dict:
    return {
        "id": chosen.id,
        "label": selections.page_label(chosen.first, chosen.last),
        "first": chosen.first,
        "quote": chosen.quote,
        "beside": [one.title for one in chosen.beside],
    }


class Guard:
    """The token on everything under `/api`, and the headers on everything.

    Any page open in the browser can send a request to a local port, and so can
    any other user of the machine. The token is in the address `sypy reader`
    prints, after the `#`, and the page sends it back as a header. The page the
    browser is started on has the ticket there instead.
    """

    def __init__(
        self, app, *, admits: Callable[[str, bytes], bool], refusal: str, policy: str
    ) -> None:
        self.app = app
        self.admits = admits
        self.refusal = refusal
        self.policy = policy.encode()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_guarded(message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", []),
                    (b"content-security-policy", self.policy),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store"),
                ]
            await send(message)

        given = dict(scope["headers"]).get(b"x-sypy-token", b"")
        if scope["path"].startswith("/api/") and not self.admits(scope["path"], given):
            await refuse(403, self.refusal)(scope, receive, send_guarded)
            return
        await self.app(scope, receive, send_guarded)


def refuse(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)

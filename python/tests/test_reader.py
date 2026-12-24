"""The reader: the page, who may use it, and when it quits."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from conftest import write_pdf
from sortyourpaperya import reader as reading
from sortyourpaperya import selection as selections
from sortyourpaperya.db import Paper
from sortyourpaperya.reader import Reader

PAPER = Paper(
    file_id="abc123",
    content_hash="hash",
    store_name="abc123__AI",
    document_name="paper.pdf",
    original_name="paper.pdf",
    title="On Rewards",
    authors=["Jane Doe"],
    year=2024,
)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "store" / "abc123__AI"
    folder.mkdir(parents=True)
    write_pdf(folder / "paper.pdf", "The rate is 0.42")
    return folder


@pytest.fixture
def reader(folder: Path) -> Reader:
    return Reader(PAPER, folder / "paper.pdf")


@pytest.fixture
def page(reader: Reader):
    with TestClient(reader.app(), base_url="http://127.0.0.1") as client:
        client.headers["x-sypy-token"] = reader.token
        yield client


# ---- selecting


def test_a_selection_is_what_an_agent_will_be_told(page, folder) -> None:
    response = page.post("/api/selection", json={"first": 3, "last": 4, "quote": " The rate "})

    chosen = selections.current()
    assert response.json()["selection"] == {
        "id": chosen.id, "label": "pp. 3-4", "first": 3, "quote": "The rate", "beside": [],
    }  # fmt: skip
    assert (chosen.file_id, chosen.first, chosen.last) == ("abc123", 3, 4)
    assert chosen.quote == "The rate"
    assert chosen.document == str(folder / "paper.pdf")
    # A reloaded page shows it again; one for another document does not.
    assert page.get("/api/state").json()["selection"]["quote"] == "The rate"


def test_a_reader_does_not_show_another_papers_selection(page, tmp_path) -> None:
    selections.select(
        file_id="x", title="Other", document=tmp_path / "o.pdf", first=1, last=1, quote="q", note="n.md"
    )
    assert page.get("/api/state").json()["selection"] is None
    assert selections.current().title == "Other"


def test_clearing_leaves_nothing_selected(page) -> None:
    made = page.post("/api/selection", json={"first": 1, "last": 1, "quote": "x"}).json()
    cleared = page.post("/api/selection", json={"clear": made["selection"]["id"]})
    assert cleared.json()["selection"] is None
    assert selections.current() is None


def test_clearing_one_leaves_a_later_one_made_in_another_reader(page, tmp_path) -> None:
    made = page.post("/api/selection", json={"first": 1, "last": 1, "quote": "x"}).json()
    later = selections.select(
        file_id="x", title="Other", document=tmp_path / "o.pdf", first=1, last=1, quote="q", note="n.md"
    )
    page.post("/api/selection", json={"clear": made["selection"]["id"]})
    assert selections.current().id == later.id


def test_a_retag_under_an_open_reader_is_followed(library, tmp_path) -> None:
    """It renames the folder the document, and the note, are in."""
    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "The rate is 0.42"))
    open_reader = Reader(PAPER, library.store_path(PAPER))
    with TestClient(open_reader.app(), base_url="http://127.0.0.1") as client:
        client.headers["x-sypy-token"] = open_reader.token
        client.post("/api/selection", json={"first": 1, "last": 1, "quote": "before"})
        before = selections.current()

        moved = library.document_dir(library.retag("abc123", ["Math", "Stats"]))

        assert client.get("/api/pdf").status_code == 200
        assert client.get("/api/state").json()["selection"]["quote"] == "before"
        assert selections.current().document == str(moved / "paper.pdf")
        assert "0.42" in selections.pages_around(selections.current())
        note = selections.save_answer(selections.find(before.id), "Q", "A")
        assert note.parent == moved
        client.post("/api/selection", json={"first": 1, "last": 1, "quote": "after"})
        assert selections.current().document == str(moved / "paper.pdf")

        library.remove("abc123")
        assert client.get("/api/pdf").status_code == 404


def test_reading_and_selecting_leave_nothing_beside_the_document(page, folder) -> None:
    assert page.get("/api/pdf").content.startswith(b"%PDF")
    page.post("/api/selection", json={"first": 1, "last": 1, "quote": "x"})

    assert [path.name for path in folder.iterdir()] == ["paper.pdf"]


def test_half_a_character_does_not_stop_a_selection(page) -> None:
    body = '{"first": 1, "last": 1, "quote": "x \\ud835 y"}'
    assert page.post("/api/selection", content=body).status_code == 200
    assert selections.current().quote == "x \ufffd y"


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"quote": 5},
        {"quote": " ", "first": 1, "last": 1},
        {"quote": "x"},
        {"quote": "x", "first": 0, "last": 1},
        {"quote": "x", "first": 2, "last": 1},
        {"quote": "x", "first": "1", "last": 1},
    ],
)
def test_a_malformed_selection_is_refused(page, body) -> None:
    assert page.post("/api/selection", json=body).status_code == 400


# ---- who may use it


def test_the_api_wants_the_token(reader, page) -> None:
    del page.headers["x-sypy-token"]
    for path in ("/api/state", "/api/pdf"):
        assert page.get(path).status_code == 403
    assert page.post("/api/selection", json={"quote": ""}).status_code == 403
    page.headers["x-sypy-token"] = "wrong"
    assert page.get("/api/state").status_code == 403


def test_the_address_a_browser_is_started_with_works_once(reader, page) -> None:
    """It is on a command line, which every user of the machine can read."""
    page.headers["x-sypy-token"] = ticket = reader.ticket
    assert page.get("/api/state").status_code == 403
    assert page.post("/api/enter").json() == {"token": reader.token}
    assert page.post("/api/enter").status_code == 403
    assert ticket != reader.token


def test_another_name_for_this_machine_is_refused(page) -> None:
    assert page.get("/", headers={"host": "evil.example"}).status_code == 400


def test_the_page_may_load_nothing_from_elsewhere(page) -> None:
    response = page.get("/")

    policy = response.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "http" not in policy
    assert "https://" not in response.text


def test_every_file_the_page_names_is_shipped(page) -> None:
    import re

    names = set()
    for source in ("index.html", "reader.js", "library.html", "library.js"):
        text = (reading.WEB / source).read_text(encoding="utf-8")
        text = text.replace("${VENDOR}", "/web/vendor/pdfjs")
        names |= set(re.findall(r"/web/[\w./-]+\.(?:m?js|css)", text))
    assert len(names) >= 12
    for sheet in [name for name in names if name.endswith(".css")]:
        text = (reading.WEB / sheet.removeprefix("/web/")).read_text(encoding="utf-8")
        used = re.findall(r"""url\(["']?(?!data:|#)([^"')]+\.(?:woff2|svg|gif))""", text)
        names |= {f"{sheet.rpartition('/')[0]}/{name}" for name in used}
    for name in names:
        assert page.get(name).status_code == 200, name


# ---- closing by itself


async def _closing(reader, monkeypatch, *, opening: float, closed: float):
    """Run the watch for a closed page on a short clock; the event it sets."""
    import asyncio

    monkeypatch.setattr(reading, "OPENING_SECONDS", opening)
    monkeypatch.setattr(reading, "CLOSED_SECONDS", closed)
    gone = asyncio.Event()
    reader.on_closed = gone.set
    return gone, asyncio.create_task(reader._watch_for_closing())


async def test_a_reader_nobody_opened_quits(reader, monkeypatch) -> None:
    import asyncio

    gone, _task = await _closing(reader, monkeypatch, opening=0.1, closed=50)
    await asyncio.wait_for(gone.wait(), 5)


async def test_a_reader_stays_for_as_long_as_its_page_is_open(reader, monkeypatch) -> None:
    import asyncio

    reader._open_pages, reader._ever_open = 1, True
    gone, _task = await _closing(reader, monkeypatch, opening=0.1, closed=0.1)
    await asyncio.sleep(0.6)
    assert not gone.is_set()

    reader._open_pages = 0
    await asyncio.wait_for(gone.wait(), 5)


def test_the_command_serves_an_open_page_and_quits_after_it_closes(
    library, tmp_path, monkeypatch
) -> None:
    """The whole chain: the page's connection, the app's lifespan, the command."""
    import threading
    import time

    import httpx
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    root = library.root
    library.close()
    monkeypatch.setattr(reading, "OPENING_SECONDS", 1.0)
    monkeypatch.setattr(reading, "CLOSED_SECONDS", 0.5)
    made: list[Reader] = []
    ports: list[int] = []
    start = Reader.app
    monkeypatch.setattr(Reader, "app", lambda self: made.append(self) or start(self))
    import socket

    listen = socket.socket.listen

    def listening(self, *args):
        listen(self, *args)
        ports.append(self.getsockname()[1])

    monkeypatch.setattr(socket.socket, "listen", listening)
    seen: dict[str, float | int] = {}

    def visit() -> None:
        while not made:
            time.sleep(0.02)
        address = f"http://127.0.0.1:{ports[0]}/api"
        headers = {"x-sypy-token": made[0].token}
        with httpx.stream("GET", f"{address}/presence", headers=headers, timeout=20) as held:
            # Kept: httpx hangs up when the iterator is let go of.
            arriving = held.iter_raw()
            next(arriving)
            time.sleep(2)  # well past both limits
            seen["status"] = httpx.get(f"{address}/state", headers=headers).status_code
        seen["closed"] = time.monotonic()

    visitor = threading.Thread(target=visit, daemon=True)
    visitor.start()
    result = CliRunner().invoke(
        app,
        ["reader", "abc123", "--foreground", "--until-closed", "--no-browser", "--library", str(root)],
    )
    quit_at = time.monotonic()
    visitor.join(5)

    assert result.exit_code == 0, result.output
    assert seen["status"] == 200
    assert 0.3 < quit_at - seen["closed"] < 10


# ---- the commands


def test_the_command_serves_the_document_it_was_named(library, tmp_path, monkeypatch) -> None:
    import uvicorn
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    pdf = write_pdf(tmp_path / "in.pdf", "The rate is 0.42")
    library.file_paper(PAPER, pdf)
    root = library.root
    library.close()
    served = {}

    def run(self, sockets):
        client = TestClient(self.config.app, base_url="http://127.0.0.1")
        served["port"] = sockets[0].getsockname()[1]
        served["page"] = client.get("/").status_code
        served["state"] = client.get("/api/state").status_code

    monkeypatch.setattr(uvicorn.Server, "run", run)
    result = CliRunner().invoke(
        app, ["reader", "abc123", "--foreground", "--no-browser", "--library", str(root)]
    )

    assert result.exit_code == 0, result.output
    assert f"http://127.0.0.1:{served['port']}/#" in result.output
    assert served == {"port": served["port"], "page": 200, "state": 403}


@pytest.mark.parametrize("words, code", [("rewards", 0), ("nothing-like-it", 1)])
def test_find_opens_what_it_found_in_the_reader(
    library, tmp_path, monkeypatch, words, code
) -> None:
    from typer.testing import CliRunner

    from sortyourpaperya import cli

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    root = library.root
    library.close()
    opened = []
    monkeypatch.setattr(cli, "reader", lambda file_id, **kwargs: opened.append(file_id))

    result = CliRunner().invoke(cli.app, ["find", words, "--reader", "--library", str(root)])

    assert result.exit_code == code, result.output
    assert opened == (["abc123"] if code == 0 else [])


def test_find_does_not_open_a_page_for_a_program(library) -> None:
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    root = library.root
    library.close()
    result = CliRunner().invoke(app, ["find", "x", "--reader", "--json", "--library", str(root)])

    assert result.exit_code == 2


def test_a_browser_that_is_waited_for_does_not_hold_up_the_server(
    library, tmp_path, monkeypatch
) -> None:
    """`webbrowser` waits on `$BROWSER`, which is waiting for the page."""
    import threading
    import webbrowser

    import uvicorn
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    root = library.root
    library.close()
    served = threading.Event()
    waited: list[bool] = []
    monkeypatch.setattr(webbrowser, "open", lambda _url: waited.append(served.wait(5)))
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: served.set())

    result = CliRunner().invoke(app, ["reader", "abc123", "--foreground", "--library", str(root)])

    assert result.exit_code == 0, result.output
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(1)
    assert waited == [True]


def test_the_reader_runs_in_the_background_unless_told_not_to(
    library, tmp_path, monkeypatch
) -> None:
    """A real one: it serves after the command has returned."""
    import re
    import os
    import signal
    import subprocess

    import httpx
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    root = library.root
    library.close()
    started = []
    popen = subprocess.Popen

    def record(command, **kwargs):
        started.append(popen(command, **kwargs))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", record)
    try:
        result = CliRunner().invoke(
            app, ["reader", "rewards", "--no-browser", "--library", str(root)]
        )
        assert result.exit_code == 0, result.output
        assert "quits when the page is closed" in result.output
        address, token = re.search(r"(http://\S+)/#(\S+)", result.output).groups()
        state = httpx.get(f"{address}/api/state", headers={"x-sypy-token": token}).json()
        assert state["title"] == "On Rewards"
        assert started[0].poll() is None
        # A second on the same port cannot start, and says so here.
        port = address.rpartition(":")[2]
        result = CliRunner().invoke(
            app, ["reader", "abc123", "--no-browser", "--port", port, "--library", str(root)]
        )
        assert result.exit_code == 1
        assert "cannot serve on port" in result.output
    finally:
        for process in started:
            if process.poll() is None:
                os.kill(process.pid, signal.SIGKILL)
            process.wait()


def _filed(library, tmp_path) -> Path:
    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    library.close()
    return library.root


def test_the_folder_it_is_run_from_is_not_imported_from(library, tmp_path, monkeypatch) -> None:
    root = _filed(library, tmp_path)
    here = tmp_path / "here"
    here.mkdir()
    (here / "random.py").write_text("raise SystemExit('imported a stray random.py')")
    monkeypatch.chdir(here)
    # Its own quick exit: a port it cannot have, which it gets as far as saying.
    with pytest.raises(RuntimeError, match="cannot serve on port"):
        reading.start_in_background("abc123", root, "--no-browser", "--port", "99999")


def test_a_locked_library_is_said_to_be_locked(library, tmp_path, monkeypatch) -> None:
    import subprocess
    import sys

    from typer.testing import CliRunner

    from sortyourpaperya import db
    from sortyourpaperya.cli import app

    root = _filed(library, tmp_path)
    monkeypatch.setattr(db, "LOCK_WAIT_SECONDS", 0.2)
    hold = "import duckdb, sys; c = duckdb.connect(sys.argv[1]); print('held', flush=True); sys.stdin.read()"
    from sortyourpaperya.library import DB_FILE

    holder = subprocess.Popen(
        [sys.executable, "-c", hold, str(root / DB_FILE)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline() == "held\n"
        result = CliRunner().invoke(app, ["reader", "abc123", "--library", str(root)])
    finally:
        holder.communicate()
    assert result.exit_code == 1
    assert "another process is writing to the library" in result.output


def test_the_reason_given_is_the_error_and_not_its_last_line() -> None:
    assert reading._why("noise\nerror: two\nlines") == "two\nlines"
    assert reading._why("Traceback\nKeyError: 'x'") == "KeyError: 'x'"
    assert reading._why("") == ""


def test_stopping_lets_go_of_an_open_page(reader, page) -> None:
    """Or ctrl-c waits out the grace period and prints a traceback."""
    reader.stopping = lambda: True
    assert page.get("/api/presence").text == "\n"

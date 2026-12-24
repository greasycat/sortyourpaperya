"""The reader: what the agent is told, what is kept, and who may ask."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from conftest import write_pdf
from sortyourpaperya import reader as reading
from sortyourpaperya.agents import AGENTS
from sortyourpaperya.db import Paper
from sortyourpaperya.reader import Reader, Session, build_message, format_entry, window
from test_agents import claude_says, install, lines

AT = datetime(2026, 12, 23, 17, 30)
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
    folder = tmp_path / "store" / "abc123__paper"
    folder.mkdir(parents=True)
    write_pdf(folder / "paper.pdf", "The rate is 0.42")
    return folder


@pytest.fixture
def reader(folder: Path) -> Reader:
    return Reader(PAPER, folder / "paper.pdf", ["The rate is 0.42", "And then"], AGENTS["claude"])


@pytest.fixture
def page(reader: Reader):
    with TestClient(reader.app(), base_url="http://127.0.0.1") as client:
        client.headers["x-sypy-token"] = reader.token
        yield client


def ask(page, **changes) -> list[dict]:
    body = {"first": 1, "last": 1, "quote": "The rate", "question": "Which rate?", **changes}
    response = page.post("/api/ask", json=body)
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


# ---- what is kept


def test_an_answer_is_streamed_and_kept_beside_the_document(
    page, folder, tmp_path, monkeypatch
) -> None:
    install(tmp_path / "bin", monkeypatch, "claude", claude_says("The reward rate [p. 1]."))

    events = ask(page)

    assert [event["type"] for event in events] == ["text", "answer", "saved"]
    note = folder / events[-1]["session"]
    text = note.read_text(encoding="utf-8")
    assert text.startswith("# Reading: On Rewards\n")
    assert "## p. 1 (" in text
    assert "> The rate\n" in text
    assert "**Question:** Which rate?" in text
    assert "**claude:**\n\nThe reward rate [p. 1]." in text
    assert page.get("/api/state").json()["history"] == text


def test_the_next_question_carries_the_last_answer(page, folder, tmp_path, monkeypatch) -> None:
    heard = tmp_path / "heard"
    install(tmp_path / "bin", monkeypatch, "claude", claude_says("Unmistakable."))
    ask(page)
    install(
        tmp_path / "bin2",
        monkeypatch,
        "claude",
        f"open({str(heard)!r}, 'w').write(sys.stdin.read())\n" + claude_says("Yes."),
    )
    ask(page, question="Are you sure?", quote="")

    assert "Unmistakable." in heard.read_text(encoding="utf-8")
    assert len(list(folder.glob("reading-*.md"))) == 1


def test_opening_a_document_only_to_read_it_leaves_nothing(page, folder) -> None:
    assert page.get("/api/pdf").content.startswith(b"%PDF")
    page.get("/api/state")

    assert [path.name for path in folder.iterdir()] == ["paper.pdf"]


def test_a_failed_question_is_reported_and_not_kept(page, folder, tmp_path, monkeypatch) -> None:
    install(tmp_path / "bin", monkeypatch, "claude", "sys.exit('not logged in')")

    [event] = ask(page)

    assert event["type"] == "error" and "not logged in" in event["message"]
    assert not list(folder.glob("reading-*"))


def test_an_answer_that_cannot_be_saved_is_still_shown(
    page, folder, tmp_path, monkeypatch
) -> None:
    """The document was removed while the agent was thinking."""
    install(tmp_path / "bin", monkeypatch, "claude", claude_says("Here."))
    (folder / "paper.pdf").unlink()
    folder.rmdir()

    events = ask(page)

    assert "Here." in next(e for e in events if e["type"] == "answer")["entry"]
    assert events[-1]["type"] == "error"
    assert not folder.exists()


def test_two_readers_opened_in_one_minute_keep_two_notes(folder) -> None:
    first, second = Session(folder, "T", AT), Session(folder, "T", AT)
    first.append("one")
    second.append("two")

    assert first.path.name == "reading-2026-12-23-1730.md"
    assert second.path.name == "reading-2026-12-23-1730-2.md"
    assert first.earlier() == [second.path.name]


def test_an_earlier_session_can_be_read_and_nothing_else_can(page, folder) -> None:
    (folder / "reading-2025-01-02-0304.md").write_text("then", encoding="utf-8")
    (folder / "notes.md").write_text("private", encoding="utf-8")

    assert page.get("/api/state").json()["earlier"] == ["reading-2025-01-02-0304.md"]
    assert page.get("/api/earlier/reading-2025-01-02-0304.md").json() == {"history": "then"}
    for name in ("notes.md", "paper.pdf", "..%2Fpaper.pdf"):
        assert page.get(f"/api/earlier/{name}").status_code == 404


def test_a_passage_is_kept_as_the_characters_it_is() -> None:
    entry = format_entry(
        first=3, last=4, quote="a*b_c $5 <d> [1]", question="Q", answer="A", agent="pi", at=AT
    )

    assert "## pp. 3-4 (17:30)" in entry
    assert r"> a\*b\_c \$5 \<d> \[1]" in entry


# ---- stopping


def _slow(tmp_path, monkeypatch, seconds: float) -> None:
    install(tmp_path / "bin", monkeypatch, "claude", f"time.sleep({seconds})\n" + claude_says("Late."))


def test_a_second_question_waits_and_stop_ends_the_first(
    reader, page, folder, tmp_path, monkeypatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    _slow(tmp_path, monkeypatch, 50)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(ask, page)
        while not reader.busy:
            time.sleep(0.01)
        refused = page.post("/api/ask", json={"first": 1, "last": 1, "question": "And?"})
        assert refused.status_code == 409
        page.post("/api/stop", json={})
        assert first.result(timeout=10) == []

    assert not reader.busy
    assert not list(folder.glob("reading-*"))


# ---- who may ask


def test_the_api_wants_the_token(reader, page) -> None:
    del page.headers["x-sypy-token"]
    for path in ("/api/state", "/api/pdf"):
        assert page.get(path).status_code == 403
    assert page.post("/api/ask", json={}).status_code == 403
    page.headers["x-sypy-token"] = "wrong"
    assert page.get("/api/state").status_code == 403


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
    for source in ("index.html", "reader.js"):
        text = (reading.WEB / source).read_text(encoding="utf-8")
        text = text.replace("${VENDOR}", "/web/vendor/pdfjs")
        names |= set(re.findall(r"/web/[\w./-]+\.(?:m?js|css)", text))
    assert len(names) >= 9
    for sheet in [name for name in names if name.endswith(".css")]:
        text = (reading.WEB / sheet.removeprefix("/web/")).read_text(encoding="utf-8")
        used = re.findall(r"""url\(["']?(?!data:|#)([^"')]+\.(?:woff2|svg|gif))""", text)
        names |= {f"{sheet.rpartition('/')[0]}/{name}" for name in used}
    for name in names:
        assert page.get(name).status_code == 200, name


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"first": 1, "last": 1, "question": "  "},
        {"first": 0, "last": 1, "question": "Q"},
        {"first": 1, "last": 3, "question": "Q"},
        {"first": "1", "last": 1, "question": "Q"},
        {"first": 1, "last": 1, "question": "Q", "quote": 5},
    ],
)
def test_a_malformed_question_is_refused(page, body) -> None:
    assert page.post("/api/ask", json=body).status_code == 400


# ---- what the agent is told


def test_a_paper_goes_whole_and_a_book_goes_around_the_passage() -> None:
    assert window(["x" * 10] * 5, 2, 2, limit=1000) == (1, 5)
    assert window(["x" * 10] * 100, 50, 50, limit=50) == (48, 52)
    assert window(["x" * 10] * 100, 1, 1, limit=30) == (1, 3)
    assert window(["x" * 10] * 100, 100, 100, limit=30) == (98, 100)
    # The page asked about goes even when it alone is over the limit.
    assert window(["x" * 99] * 3, 2, 2, limit=10) == (2, 2)


def test_the_message_marks_the_pages_and_the_passage() -> None:
    message = build_message(
        PAPER, ["one", "two"], first=2, last=2, quote="two", question="Why two?"
    )

    assert "Pages below: 1-2 of 2" in message
    assert "===== page 2 =====\ntwo" in message
    assert "<<<PASSAGE>>>\ntwo\n<<<END PASSAGE>>>" in message
    assert message.endswith("Question: Why two?\n")


def test_a_scan_is_said_to_be_one() -> None:
    known = build_message(
        PAPER, [""], first=1, last=1, quote="", question="Q", scanned_reading="A bill"
    )
    unknown = build_message(PAPER, [""], first=1, last=1, quote="", question="Q")

    assert "a model's reading" in known and "A bill" in known
    assert "not available" in unknown


# ---- the command


def test_the_command_serves_the_document_it_was_named(library, tmp_path, monkeypatch) -> None:
    import uvicorn
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    pdf = write_pdf(tmp_path / "in.pdf", "The rate is 0.42")
    library.file_paper(PAPER, pdf)
    root = library.root
    library.close()
    install(tmp_path / "bin", monkeypatch, "claude", "")
    monkeypatch.setenv("SYP_READER_MODEL", "haiku")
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


def test_an_agent_that_is_not_there_is_refused_before_anything_opens(
    library, tmp_path, monkeypatch
) -> None:
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    root = library.root
    library.close()
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(app, ["reader", "abc123", "--library", str(root)])

    assert result.exit_code == 2
    assert "claude is not on PATH" in result.output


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


async def test_a_reader_stays_for_an_open_page_and_for_an_answer(reader, monkeypatch) -> None:
    import asyncio

    reader._open_pages, reader._ever_open = 1, True
    gone, _task = await _closing(reader, monkeypatch, opening=0.1, closed=0.1)
    await asyncio.sleep(0.6)
    assert not gone.is_set()

    reader._answering = asyncio.create_task(asyncio.sleep(0.6))
    reader._open_pages = 0
    await asyncio.sleep(0.4)
    assert not gone.is_set()
    await asyncio.wait_for(gone.wait(), 5)


# ---- from `find`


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
    install(tmp_path / "bin", monkeypatch, "claude", "")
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
    install(tmp_path / "bin", monkeypatch, "claude", "")
    started = []
    popen = subprocess.Popen

    def record(command, **kwargs):
        started.append(popen(command, **kwargs))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", record)
    try:
        result = CliRunner().invoke(
            app, ["reader", "rewards", "--no-browser", "--model", "haiku", "--library", str(root)]
        )
        assert result.exit_code == 0, result.output
        assert "quits when the page is closed" in result.output
        address, token = re.search(r"(http://\S+)/#(\S+)", result.output).groups()
        state = httpx.get(f"{address}/api/state", headers={"x-sypy-token": token}).json()
        assert state["agent"] == "claude (haiku)"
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

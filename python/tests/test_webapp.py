"""The library page: who is let in, and what it does to the library."""

from __future__ import annotations

import contextlib
import json
import stat
import threading
from dataclasses import replace

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from conftest import write_pdf
from sortyourpaperya import client as watcher
from sortyourpaperya import pick, webapp
from sortyourpaperya import reader as reading
from sortyourpaperya import selection as selections
from sortyourpaperya.cli import app as cli
from sortyourpaperya.cli import web
from sortyourpaperya.library import Library
from sortyourpaperya.webapp import WebApp
from test_reader import PAPER

OTHER = replace(
    PAPER, file_id="def456", content_hash="other", store_name="def456__AI", title="On Traces"
)


@pytest.fixture
def root(library, tmp_path):
    for paper in (PAPER, OTHER):
        library.file_paper(paper, write_pdf(tmp_path / f"{paper.file_id}.pdf", "The rate is 0.42"))
    library.close()
    return library.root


@pytest.fixture
def serving(root) -> WebApp:
    return WebApp(root, "t" * 40)


@pytest.fixture
def page(serving):
    with TestClient(serving.app(), base_url="http://127.0.0.1") as client:
        client.headers["x-sypy-token"] = serving.token
        yield client


# ---- the list


def test_the_list_is_sent_again_only_when_the_library_has_changed(page, root) -> None:
    first = page.get("/api/papers").json()
    assert {paper["title"] for paper in first["papers"]} == {"On Rewards", "On Traces"}
    assert "papers" not in page.get("/api/papers", params={"known": first["version"]}).json()

    with Library(root) as library:  # as a command or the watcher would
        library.retag("abc123", ["Maths"])

    again = page.get("/api/papers", params={"known": first["version"]}).json()
    assert {tuple(paper["tags"]) for paper in again["papers"]} >= {("Maths",)}


def test_the_library_is_not_held_between_requests(page, root) -> None:
    page.get("/api/papers")
    page.get("/api/paper/abc123/state")
    with Library(root) as library:  # would wait, and then fail
        library.db.count()
        library.remove("def456")


# ---- acting


def test_a_document_is_moved_to_the_category_typed(page, root) -> None:
    said = page.post("/api/paper/abc123/retag", json={"category": "Math/Stats", "ask": False})
    assert said.json() == {"category": ["Math", "Stats"]}
    assert (root / "store" / "abc123__Math__Stats" / "paper.pdf").is_file()


@pytest.mark.parametrize("body", [{}, {"category": "A"}, {"category": 3, "ask": False}, [], 1])
def test_what_is_not_a_category_is_refused(page, body) -> None:
    assert page.post("/api/paper/abc123/retag", json=body).status_code == 400


def test_a_refusal_says_why(page) -> None:
    said = page.post("/api/paper/abc123/retag", json={"category": "//", "ask": False})
    assert (said.status_code, "no usable category" in said.json()["error"]) == (409, True)
    said = page.post("/api/paper/nope/remove")
    assert said.status_code == 409 and "nope" in said.json()["error"]


def test_a_document_is_removed(page, root) -> None:
    assert page.post("/api/paper/abc123/remove").status_code == 200
    assert not (root / "store" / "abc123__AI").exists()
    assert [paper["id"] for paper in page.get("/api/papers").json()["papers"]] == ["def456"]


def test_the_model_is_asked_by_the_watcher_when_there_is_one(page, root, monkeypatch) -> None:
    """The stored key is the watcher's to read, and this process has none."""
    asked = []

    def call(library_root, op, args):
        asked.append((library_root, op, args))
        return "Maths/Bandits"

    monkeypatch.setattr(webapp.client, "serving", lambda _root: True)
    monkeypatch.setattr(webapp.client, "call", call)
    # Only the question goes to it here; the move takes the ordinary way.
    monkeypatch.setattr(webapp.client, "to_write", lambda root: Library(root))

    said = page.post("/api/paper/abc123/retag", json={"category": "Maths", "ask": True})
    assert said.json() == {"category": ["Maths", "Bandits"]}
    assert asked == [(root, "suggest", {"id": "abc123", "proposed": "Maths"})]


def test_a_watcher_too_old_to_ask_is_said_to_be(page, monkeypatch) -> None:
    from sortyourpaperya.protocol import ProtocolError

    def call(*_args):
        raise ProtocolError("unknown op: 'suggest'")

    monkeypatch.setattr(webapp.client, "serving", lambda _root: True)
    monkeypatch.setattr(webapp.client, "call", call)
    said = page.post("/api/paper/abc123/retag", json={"category": "", "ask": True})
    assert "restart it" in said.json()["error"]


def test_the_model_is_asked_here_when_there_is_no_watcher(page, root, monkeypatch) -> None:
    from conftest import FakeLlmClient
    from sortyourpaperya import llm

    fake = FakeLlmClient()
    monkeypatch.setattr(llm, "LazyOpenAiClient", lambda _model: fake)
    said = page.post("/api/paper/abc123/retag", json={"category": "", "ask": True})
    assert said.status_code == 200 and said.json()["category"], said.text


def test_open_hands_the_file_to_the_desktop(page, root, monkeypatch) -> None:
    started = []
    monkeypatch.setattr(pick, "spawn", started.append)
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    page.post("/api/paper/abc123/open")
    document = str(root / "store" / "abc123__AI" / "paper.pdf")
    assert started == [[pick.viewer(), document]]

    # Under systemd what is started must not end with the service.
    monkeypatch.setenv("INVOCATION_ID", "x")
    monkeypatch.setattr(webapp.shutil, "which", lambda name: f"/usr/bin/{name}")
    page.post("/api/paper/abc123/open")
    assert started[1][0] == "systemd-run" and started[1][-1] == document


# ---- reading


def test_a_selection_made_in_the_library_is_the_current_one(page, root) -> None:
    assert page.get("/api/paper/abc123/pdf").content.startswith(b"%PDF")
    page.post("/api/paper/abc123/selection", json={"first": 1, "last": 1, "quote": "rate"})
    chosen = selections.current()
    assert (chosen.file_id, chosen.quote) == ("abc123", "rate")
    note = selections.save_answer(chosen, "Q", "An answer")
    (listed,) = page.get("/api/paper/abc123/notes").json()["notes"]
    assert listed["name"] == note.name and "An answer" in listed["text"]


def test_one_sitting_keeps_one_note_and_a_later_one_starts_another(serving, monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(webapp.time, "monotonic", lambda: now[0])
    first = serving._reader("abc123")
    now[0] += webapp.SITTING_SECONDS - 1
    assert serving._reader("abc123") is first
    now[0] += webapp.SITTING_SECONDS + 1
    assert serving._reader("abc123") is not first


# ---- who is let in


def test_nothing_is_answered_without_the_token(serving) -> None:
    with TestClient(serving.app(), base_url="http://127.0.0.1") as stranger:
        for method, path in (
            ("GET", "/api/papers"),
            ("GET", "/api/ping"),
            ("POST", "/api/ticket"),
            ("POST", "/api/enter"),
            ("GET", "/api/paper/abc123/pdf"),
            ("GET", "/api/paper/abc123/notes"),
            ("POST", "/api/paper/abc123/open"),
            ("POST", "/api/paper/abc123/retag"),
            ("POST", "/api/paper/abc123/remove"),
        ):
            assert stranger.request(method, path).status_code == 403, path
        assert stranger.get("/").status_code == 200  # which says what to run


def test_a_ticket_lets_one_browser_in_once(page, serving, monkeypatch) -> None:
    ticket = page.post("/api/ticket").json()["ticket"]
    page.headers["x-sypy-token"] = ticket
    assert page.get("/api/papers").status_code == 403  # good for that alone
    assert page.post("/api/enter").json() == {"token": serving.token}
    assert page.post("/api/enter").status_code == 403

    page.headers["x-sypy-token"] = serving.token
    ticket = page.post("/api/ticket").json()["ticket"]
    later = webapp.time.monotonic() + webapp.TICKET_SECONDS + 1
    monkeypatch.setattr(webapp.time, "monotonic", lambda: later)
    page.headers["x-sypy-token"] = ticket
    assert page.post("/api/enter").status_code == 403


def test_only_this_site_may_frame_the_pages(page) -> None:
    for path in ("/", "/read/abc123"):
        assert "frame-ancestors 'self'" in page.get(path).headers["content-security-policy"]
    assert "frame-ancestors 'none'" in reading.content_security_policy()


def test_another_name_for_this_machine_is_refused(serving) -> None:
    with TestClient(serving.app(), base_url="http://evil.example") as client:
        assert client.get("/").status_code == 400


def test_the_token_outlives_a_restart_and_is_nobody_elses(tmp_path) -> None:
    token = webapp.remember(1234, tmp_path)
    assert webapp.remember(5678, tmp_path) == token
    record = webapp._record_path()
    assert json.loads(record.read_text())["port"] == 5678
    assert stat.S_IMODE(record.stat().st_mode) == 0o600


# ---- the commands


@pytest.fixture
def running(root, monkeypatch):
    """The page really served, on a free port, the way `sypy web --serve` does."""
    import uvicorn

    servers = []
    run = uvicorn.Server.run

    def noted(self, sockets=None):
        servers.append(self)
        run(self, sockets)

    monkeypatch.setattr(uvicorn.Server, "run", noted)
    monkeypatch.setattr(uvicorn.Server, "capture_signals", contextlib.nullcontext)
    # Not through CliRunner, which swaps the output of the whole process and is
    # wanted by the tests meanwhile.
    thread = threading.Thread(
        target=web, kwargs={"serve": True, "port": 0, "no_browser": True, "library_dir": root}
    )
    thread.start()
    for _ in range(200):
        if servers and servers[0].started:
            break
        threading.Event().wait(0.05)
    yield root
    servers[0].should_exit = True
    thread.join(10)
    assert not thread.is_alive()


def test_an_address_from_the_command_lets_a_browser_in(running, tmp_path) -> None:
    import httpx

    result = CliRunner().invoke(cli, ["web", "--no-browser", "--library", str(running)])
    assert result.exit_code == 0, result.output
    page, _, ticket = result.output.strip().partition("#once=")
    entered = httpx.post(f"{page}api/enter", headers={"x-sypy-token": ticket})
    listed = httpx.get(f"{page}api/papers", headers={"x-sypy-token": entered.json()["token"]})
    assert len(listed.json()["papers"]) == 2

    elsewhere = CliRunner().invoke(cli, ["web", "--library", str(tmp_path / "another")])
    assert elsewhere.exit_code == 1 and "another library" in elsewhere.output


def test_a_document_opens_in_the_page_when_it_is_running(running, monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(webapp, "open_browser", opened.append)
    assert "opened in the library" in reading.start_in_background("abc123", running)
    assert opened[0].endswith("&paper=abc123")


def test_with_no_page_running_the_command_says_how_to_have_one(root) -> None:
    result = CliRunner().invoke(cli, ["web", "--library", str(root)])
    assert result.exit_code == 1
    assert "sortyourpaperya-service web install" in result.output


# ---- the watcher's half


async def test_the_watcher_answers_where_a_document_belongs(library, tmp_path, monkeypatch) -> None:
    from conftest import FakeLlmClient
    from sortyourpaperya import daemon, llm

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    monkeypatch.setattr(llm, "LazyOpenAiClient", lambda _model: FakeLlmClient())
    server = daemon.Server(library)
    await server.start()
    try:
        said = await watcher.call_async(library.root, "suggest", {"id": "abc123", "proposed": ""})
        assert isinstance(said, str) and said
        with pytest.raises(RuntimeError, match="no document with id nope"):
            await watcher.call_async(library.root, "suggest", {"id": "nope"})
    finally:
        await server.stop()

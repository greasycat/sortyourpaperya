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
from sortyourpaperya import pick, sharing, webapp
from sortyourpaperya import reader as reading
from sortyourpaperya import selection as selections
from sortyourpaperya.cli import app as cli
from sortyourpaperya.cli import web
from sortyourpaperya.library import Library
from sortyourpaperya.sharing import Network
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
def page(serving, monkeypatch):
    # There is no connection here for the kernel to know the owner of.
    monkeypatch.setattr(webapp, "_by_this_user", lambda _request: True)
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


def test_a_library_that_is_moved_away_is_not_made_again(page, root) -> None:
    page.get("/api/papers")
    away = root.with_name("away")
    root.rename(away)
    for method, path, body in (
        ("GET", "/api/papers", None),
        ("POST", "/api/paper/abc123/retag", {"category": "A", "ask": False}),
        ("POST", "/api/paper/abc123/retag", {"category": "A", "ask": True}),
        ("POST", "/api/paper/abc123/remove", None),
    ):
        said = page.request(method, path, json=body)
        assert said.status_code == 410 and "no library" in said.json()["error"], path
    root.mkdir()  # as the place a drive is mounted on is still there
    assert page.get("/api/papers").status_code == 410
    assert not list(root.iterdir())
    root.rmdir()
    away.rename(root)
    assert len(page.get("/api/papers").json()["papers"]) == 2


def test_a_folder_with_no_library_yet_is_an_empty_one(tmp_path) -> None:
    app = WebApp(tmp_path, "t" * 40)
    with TestClient(app.app(), base_url="http://127.0.0.1") as client:
        client.headers["x-sypy-token"] = app.token
        assert client.get("/api/papers").json()["papers"] == []
    assert not list(tmp_path.iterdir())


def test_a_change_the_watcher_is_slow_to_make_holds_nothing_up(page, root, monkeypatch) -> None:
    asked, answer = threading.Event(), threading.Event()

    class Busy:
        def remove(self, _file_id):
            asked.set()
            assert answer.wait(20)

    monkeypatch.setattr(webapp.client, "writing", lambda _root: contextlib.nullcontext(Busy()))
    removing = threading.Thread(target=page.post, args=("/api/paper/def456/remove",))
    removing.start()
    try:
        assert asked.wait(10)
        with Library(root) as library:  # so that the list has to be read again
            library.retag("abc123", ["Maths"])
        reading_list = threading.Thread(target=page.get, args=("/api/papers",), daemon=True)
        reading_list.start()
        reading_list.join(10)
        assert not reading_list.is_alive()
    finally:
        answer.set()
        removing.join(10)


# ---- acting


def test_a_document_is_moved_to_the_category_typed(page, root) -> None:
    said = page.post("/api/paper/abc123/retag", json={"category": "Math/Stats", "ask": False})
    assert said.json() == {"category": ["Math", "Stats"]}
    assert (root / "store" / "abc123__Math__Stats" / "paper.pdf").is_file()


@pytest.mark.parametrize("body", [
        {}, {"category": "A"}, {"category": 3, "ask": False}, [], 1,
        {"category": "A", "ask": False, "keywords": "x"},
        {"category": "A", "ask": False, "keywords": [1]},
    ])
def test_what_is_not_a_category_is_refused(page, body) -> None:
    assert page.post("/api/paper/abc123/retag", json=body).status_code == 400


def test_keywords_are_changed_along_with_the_category(page, root) -> None:
    def retag(**body):
        said = page.post("/api/paper/abc123/retag", content=json.dumps({"ask": False, **body}))
        assert said.status_code == 200, said.text
        listed = {one["id"]: one for one in page.get("/api/papers").json()["papers"]}["abc123"]
        return listed["tags"], listed["keywords"]

    given = ["  drift\ndiffusion ", "Drift Diffusion", "", "Bayes, naive", "x" * 500, "half \ud835"]
    tags, keywords = retag(category="Math", keywords=given)
    assert tags == ["Math"]
    assert keywords == ["Bayes, naive", "drift diffusion", "half \ufffd", "x" * webapp.MAX_KEYWORD_CHARS]
    # Not named, they are left alone; named as none, they go.
    assert retag(category="Stats") == (["Stats"], keywords)
    assert retag(category="Stats", keywords=[]) == (["Stats"], [])


def test_the_watcher_is_given_the_keywords_when_there_is_one(page, monkeypatch) -> None:
    asked = []

    class Remote:
        def retag(self, *args):
            asked.append(args)

    monkeypatch.setattr(
        webapp.client, "writing", lambda _root: contextlib.nullcontext(Remote())
    )
    body = {"category": "A/B", "ask": False, "keywords": ["one"]}
    assert page.post("/api/paper/abc123/retag", json=body).status_code == 200
    assert asked == [("abc123", ["A", "B"], ["one"])]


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
    monkeypatch.setattr(webapp.client, "writing", Library)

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
    # `gio open` is done at once, and would take the viewer with it.
    assert "--property=KillMode=process" in started[1]


# ---- reading


def test_a_selection_made_in_the_library_is_the_current_one(page, root) -> None:
    assert page.get("/api/paper/abc123/pdf").content.startswith(b"%PDF")
    page.post("/api/paper/abc123/selection", json={"first": 1, "last": 1, "quote": "rate"})
    chosen = selections.current()
    assert (chosen.file_id, chosen.quote) == ("abc123", "rate")
    note = selections.save_answer(chosen, "Q", "An answer")
    (listed,) = page.get("/api/paper/abc123/notes").json()["notes"]
    assert listed["name"] == note.name and "An answer" in listed["text"]


def test_the_documents_in_other_tabs_go_with_a_selection(page) -> None:
    passage = {"first": 1, "last": 1, "quote": "rate"}
    beside = ["abc123", "def456", "def456", "removed"]
    said = page.post("/api/paper/abc123/selection", json={**passage, "beside": beside}).json()
    assert said["selection"]["beside"] == ["On Traces"]
    (other,) = selections.current().beside
    assert other.file_id == "def456" and other.document.endswith(".pdf")

    page.post("/api/tabs", json={"papers": ["abc123"]})
    state = page.get("/api/paper/abc123/state").json()
    assert state["selection"]["beside"] == []
    page.post("/api/tabs", json={"papers": ["def456", "abc123"]})
    assert [one.file_id for one in selections.current().beside] == ["def456"]


@pytest.mark.parametrize("body", [[], {"papers": "abc123"}, {"papers": [1]}])
def test_what_is_not_a_list_of_documents_is_refused(page, body) -> None:
    assert page.post("/api/tabs", json=body).status_code == 400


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
        assert client.get("/").status_code in (400, 403)
    with TestClient(serving.app(), base_url="http://127.0.0.1") as client:
        assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_the_token_outlives_a_restart_and_is_nobody_elses(tmp_path) -> None:
    token = webapp.remember(1234, tmp_path)
    assert webapp.remember(5678, tmp_path) == token
    record = webapp._token_path()
    assert json.loads(record.read_text()) == {"token": token}
    assert stat.S_IMODE(record.stat().st_mode) == 0o600
    assert set(webapp._places()) == {1234, 5678}
    webapp.forget(5678)
    assert webapp._places() == {1234: tmp_path.resolve()}


# ---- other devices

LAN, TAILNET = ("192.168.1.5", "192.168.1.9"), ("100.64.0.5", "100.99.0.9")


def _from(serving, ends, **headers):
    """A browser at the second address, asking for the first."""
    here, there = ends
    return TestClient(
        serving.app(), base_url=f"http://{here}:7979", client=(there, 5000), headers=headers
    )


@pytest.mark.parametrize(
    "networks, ends, let",
    [
        ((), LAN, False),
        ((), TAILNET, False),
        ((Network.LAN,), LAN, True),
        ((Network.LAN,), TAILNET, False),
        ((Network.TAILSCALE,), TAILNET, True),
        ((Network.TAILSCALE,), LAN, False),
        # From the one network to this machine's address on the other.
        ((Network.TAILSCALE,), (TAILNET[0], LAN[1]), False),
        (tuple(Network), ("203.0.113.5", "203.0.113.9"), False),
    ],
)
def test_only_the_networks_named_reach_the_page(root, networks, ends, let) -> None:
    serving = WebApp(root, "t" * 40, networks)
    client = _from(serving, ends, **{"x-sypy-token": serving.token})
    for path in ("/", "/api/papers", "/web/library.js"):
        assert client.get(path).status_code == (200 if let else 403), path
    assert _from(serving, ends).get("/api/papers").status_code == 403


def test_a_shared_page_answers_to_its_own_names_only(root, monkeypatch) -> None:
    monkeypatch.setattr(sharing.socket, "gethostname", lambda: "Desk")
    client = _from(WebApp(root, "t" * 40, (Network.TAILSCALE,)), TAILNET)
    for name, status in {
        "desk": 200, "desk.local": 200, "desk.my-net.ts.net": 200, "100.64.0.5": 200,
        "evil.example": 400, "desk.evil.example": 400, "evil.ts.net": 400, "127.0.0.1": 400,
    }.items():  # fmt: skip
        assert client.get("/", headers={"host": f"{name}:7979"}).status_code == status, name


def test_a_ticket_is_for_this_machine_or_for_another_device(root, monkeypatch) -> None:
    monkeypatch.setattr(webapp, "_by_this_user", lambda _request: True)
    serving = WebApp(root, "t" * 40, (Network.LAN,))
    here = TestClient(serving.app(), base_url="http://127.0.0.1")
    there = _from(serving, LAN)
    for path, good, bad in (("/api/ticket", here, there), ("/api/ticket?away=1", there, here)):
        ticket = here.post(path, headers={"x-sypy-token": serving.token}).json()["ticket"]
        assert bad.post("/api/enter", headers={"x-sypy-token": ticket}).status_code == 403
        entered = good.post("/api/enter", headers={"x-sypy-token": ticket})
        assert entered.json() == {"token": serving.token}
        assert good.post("/api/enter", headers={"x-sypy-token": ticket}).status_code == 403


def test_another_device_does_not_open_windows_here(root, monkeypatch) -> None:
    monkeypatch.setattr(pick, "spawn", lambda _command: pytest.fail("it did"))
    serving = WebApp(root, "t" * 40, (Network.LAN,))
    client = _from(serving, LAN, **{"x-sypy-token": serving.token})
    assert client.post("/api/paper/abc123/open").status_code == 403


# ---- the commands


@pytest.fixture
def running(root, monkeypatch, request):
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
        target=web,
        kwargs={
            "serve": True, "port": 0, "no_browser": True, "library_dir": root,
            "share": getattr(request, "param", []),
        },
    )  # fmt: skip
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


def _link(root):
    return CliRunner().invoke(cli, ["web", "--link", "--library", str(root)])


@pytest.mark.parametrize("running", [[Network.LAN, Network.TAILSCALE]], indirect=True)
def test_a_link_is_given_for_each_network_shared_with(running, monkeypatch) -> None:
    on = {Network.LAN: "192.168.1.5", Network.TAILSCALE: None}
    monkeypatch.setattr(webapp, "own_address", on.get)
    result = _link(running)
    assert result.exit_code == 0, result.output
    assert "http://192.168.1.5:" in result.output and "#once=" in result.output
    assert "Tailscale: this machine is not on it now" in result.output
    assert webapp.address(running).startswith("http://127.0.0.1:")  # as ever, for this one
    on[Network.LAN] = None
    assert _link(running).exit_code == 1


def test_a_page_not_shared_has_no_link_and_listens_here_only(running) -> None:
    result = _link(running)
    assert result.exit_code == 1 and "--share tailscale" in result.output
    (port,) = webapp._places()
    for network in Network:
        if own := sharing.own_address(network):
            with pytest.raises(OSError):
                webapp.http.client.HTTPConnection(own, port, timeout=2).connect()


def test_sharing_is_for_the_one_that_serves(root) -> None:
    result = CliRunner().invoke(cli, ["web", "--share", "lan", "--library", str(root)])
    assert result.exit_code == 1 and "web install --share lan" in result.output


def test_a_document_opens_in_the_page_when_it_is_running(running, monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(webapp, "open_browser", lambda url: opened.append(url) or True)
    assert "opened in the library" in reading.start_in_background("abc123", running)
    assert opened[0].endswith("&paper=abc123")


def test_with_no_browser_the_address_is_printed_whole(running, monkeypatch) -> None:
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda _url: False)
    assert "#once=" in reading.start_in_background("abc123", running)
    result = CliRunner().invoke(cli, ["web", "--library", str(running)])
    assert "#once=" in result.output and "opened" not in result.output


def test_a_second_server_does_not_hide_the_first(running, tmp_path) -> None:
    webapp.remember(1, running)  # on the same library, and since killed
    webapp.remember(2, tmp_path)
    assert webapp.address(running)
    assert webapp.serving() == [running.resolve()]


def test_the_token_is_not_sent_to_whoever_took_the_port(root) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer

    heard = []

    class Stranger(BaseHTTPRequestHandler):
        answers = iter([b'{"status": "ok"}', b"[]", b"no", b'{"proof": "abc"}'])

        def do_GET(self):
            heard.append(str(self.headers) + self.path)
            said = next(self.answers)
            self.send_response(200)
            self.send_header("content-length", str(len(said)))
            self.end_headers()
            self.wfile.write(said)

        do_POST = do_GET

        def log_message(self, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), Stranger) as stranger:
        threading.Thread(target=stranger.serve_forever).start()
        try:
            token = webapp.remember(stranger.server_port, root)
            for _ in range(4):
                assert webapp.address(root) is None
        finally:
            stranger.shutdown()
    assert len(heard) == 4 and not any(token in said for said in heard)


def test_a_connection_is_known_to_be_ours(monkeypatch) -> None:
    import os
    import socket
    import sys
    from types import SimpleNamespace

    if not sys.platform.startswith("linux"):
        pytest.skip("only Linux says")
    with socket.create_server(("127.0.0.1", 0)) as listener:
        with socket.create_connection(listener.getsockname()) as made:
            request = SimpleNamespace(
                scope={"server": listener.getsockname(), "client": made.getsockname()}
            )
            assert webapp._by_this_user(request)
            mine = os.getuid()
            monkeypatch.setattr(os, "getuid", lambda: mine + 1)
            assert not webapp._by_this_user(request)


def test_as_a_service_the_address_goes_to_the_log(root, monkeypatch, tmp_path, capsys, caplog):
    import uvicorn

    monkeypatch.setenv("SORTYOURPAPERYA_LOG_FILE", str(tmp_path / "log"))
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: sockets[0].close())
    with caplog.at_level("INFO", logger="sortyourpaperya"):
        web(serve=True, port=0, no_browser=True, library_dir=root, share=[])
    assert capsys.readouterr().out == "" and "http://127.0.0.1:" in caplog.text
    assert webapp._places() == {}  # and it is no longer said to be there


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


async def test_the_watcher_lets_go_of_the_library_after_answering(library, tmp_path) -> None:
    """What does not fit in an answer can then be read from the file."""
    from sortyourpaperya import daemon, protocol

    library.file_paper(PAPER, write_pdf(tmp_path / "in.pdf", "x"))
    server = daemon.Server(library)
    await server.start()
    try:
        for op, method, args in (("write", "retag", ["abc123", ["B"], ["new"]]), ("db", "count", [])):
            await watcher.call_async(
                library.root, op, {"method": method, "args": protocol.dump(args), "kwargs": {}}
            )
            assert library.db._connection is None, op
    finally:
        await server.stop()


async def test_an_answer_too_long_is_said_to_be(monkeypatch) -> None:
    import asyncio

    from sortyourpaperya.protocol import ProtocolError

    stream = asyncio.StreamReader(limit=10)
    stream.feed_data(b"x" * 100 + b"\n")
    with pytest.raises(ProtocolError, match="too long"):
        await watcher._read_line(stream)

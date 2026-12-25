"""What an agent is given of a selection, and what it may keep about one."""

from __future__ import annotations

import json
import stat
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import write_pdf
from sortyourpaperya import selection as selections
from sortyourpaperya.cli import app


@pytest.fixture
def document(tmp_path: Path) -> Path:
    folder = tmp_path / "lib" / "store" / "abc123__AI"
    folder.mkdir(parents=True)
    return write_pdf(folder / "paper.pdf", "The rate is 0.42")


def pick(document: Path, quote: str = "The rate", **changes) -> selections.Selection:
    given = {"file_id": "abc123", "title": "On Rewards", "first": 1, "last": 1, "note": "reading-1.md"}
    return selections.select(document=document, quote=quote, **{**given, **changes})


def run(*args: str, **kwargs):
    return CliRunner().invoke(app, ["selection", *args], **kwargs)


def test_nothing_selected_is_said_and_is_not_success() -> None:
    result = run()
    assert result.exit_code == 1
    assert "Nothing is selected" in result.output


def test_the_latest_selection_is_printed_with_where_it_is_from(document, tmp_path) -> None:
    pick(document, "the first")
    chosen = pick(document, "the second")

    result = run()

    assert result.exit_code == 0
    assert "the second" in result.output and "the first" not in result.output
    for line in (
        f"selection: {chosen.id}",
        "document: On Rewards",
        "id: abc123",
        "page: p. 1",
        f"library: {tmp_path / 'lib'}",
        f"file: {document}",
    ):
        assert line in result.output
    assert json.loads(run("--json").output)["quote"] == "the second"


def test_only_their_owner_can_read_what_was_selected(document) -> None:
    pick(document)
    assert stat.S_IMODE(selections.selections_path().stat().st_mode) == 0o600


def test_an_answer_is_kept_beside_the_document_with_its_own_passage(document) -> None:
    """Something else was selected while the agent was writing."""
    asked = pick(document, "a*b costs $5")
    pick(document, "something else", first=2, last=3)

    result = run("--save", asked.id, "--question", "Why?", input="Because $x$.\n")

    note = document.parent / "reading-1.md"
    assert result.exit_code == 0 and str(note) in result.output.replace("\n", "")
    text = note.read_text(encoding="utf-8")
    assert text.startswith("# Reading: On Rewards\n\n## p. 1 (")
    assert "> a\\*b costs \\$5\n" in text
    assert "**Question:** Why?\n\n**Answer:**\n\nBecause $x$.\n" in text
    assert "something else" not in text

    run("--save", asked.id, "--question", "And?", input="So.")
    text = note.read_text(encoding="utf-8")
    assert text.count("# Reading:") == 1 and text.count("\n## ") == 2


def test_an_answer_that_cannot_be_kept_says_so(document) -> None:
    chosen = pick(document)
    assert run("--save", "nope", "-q", "Q", input="A").exit_code == 1
    assert run("--save", chosen.id, input="A").exit_code == 2
    assert run("--save", chosen.id, "-q", "Q", input="  ").exit_code == 1

    document.unlink()
    document.parent.rmdir()
    assert run("--save", chosen.id, "-q", "Q", input="A").exit_code == 1
    assert not document.parent.exists()


def test_an_old_selection_says_it_is_old() -> None:
    now = datetime(2026, 12, 23, 18, 0, 0)
    assert selections.ago("2026-12-23T17:59:40", now) == "just now"
    assert selections.ago("2026-12-23T17:45:00", now) == "15 min ago"
    assert selections.ago("2026-12-23T13:00:00", now) == "5 h ago"
    assert selections.ago("2026-12-20T13:00:00", now) == "3 d ago"


def test_only_recent_selections_are_remembered(document, monkeypatch) -> None:
    monkeypatch.setattr(selections, "KEPT", 2)
    first, second, third = (pick(document, quote) for quote in "abc")
    assert selections.find(second.id) == second and selections.current() == third
    with pytest.raises(selections.SelectionError):
        selections.find(first.id)


def test_a_file_nobody_can_read_is_no_selection(document) -> None:
    path = selections.selections_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert selections.current() is None
    assert selections.current() != pick(document)
    assert selections.current().quote == "The rate"


async def test_an_agent_gets_the_same_over_mcp(document) -> None:
    """Through a real client and a real `sypy mcp`, since stdout is the protocol."""
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    chosen = pick(document)
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "sortyourpaperya.cli", "mcp"], env=dict(os.environ)
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()

        async def call(name: str, **arguments) -> str:
            return (await session.call_tool(name, arguments)).content[0].text

        assert {tool.name for tool in (await session.list_tools()).tools} == {
            "get_selection", "read_pages", "search_paper", "read_bookmarks", "save_answer",
        }  # fmt: skip
        assert await call("get_selection") == selections.describe(chosen)
        assert "The rate is 0.42" in await call("read_pages", selection_id=chosen.id)
        assert "no page 9" in await call("read_pages", selection_id=chosen.id, first_page=9)
        assert "is before page 1" in await call(
            "read_pages", selection_id=chosen.id, last_page=0
        )
        said = await call("save_answer", selection_id=chosen.id, question="Q", answer="A")
        assert said.startswith("saved to ")
        assert (await call("read_pages", selection_id="nope")).startswith("error:")
    assert "**Question:** Q" in (document.parent / "reading-1.md").read_text(encoding="utf-8")


# ---- what is open beside it


@pytest.fixture
def other(document) -> selections.Beside:
    folder = document.parent.parent / "def456__AI"
    folder.mkdir()
    return selections.Beside("def456", "On Regret", str(write_pdf(folder / "b.pdf", "Regret is 7")))


def test_what_is_open_beside_a_selection_is_told_with_it(document, other) -> None:
    pick(document, beside=(other,))
    said = run().output
    assert "On Regret" in said and "id: def456" in said and other.document in said.replace("\n", "")
    assert said.index("def456") < said.index("<<<PASSAGE")
    assert json.loads(run("--json").output)["beside"][0]["file_id"] == "def456"


def test_tabs_opened_and_closed_later_change_what_is_beside_it(document, other) -> None:
    pick(document)
    mine = selections.Beside("abc123", "On Rewards", str(document))
    selections.set_beside([mine, other])
    assert [one.file_id for one in selections.current().beside] == ["def456"]
    # Another window, or the document's own tab closed: neither is about it.
    selections.set_beside([other])
    assert [one.file_id for one in selections.current().beside] == ["def456"]
    selections.set_beside([mine])
    assert selections.current().beside == ()


def test_the_pages_of_a_paper_beside_it_can_be_read(document, other) -> None:
    chosen = pick(document, beside=(other,))
    assert "Regret is 7" in selections.pages_around(chosen, file_id="def456")
    assert "The rate" in selections.pages_around(chosen, file_id="abc123")
    with pytest.raises(selections.SelectionError, match="no document 'zzz'"):
        selections.pages_around(chosen, file_id="zzz")


def test_a_paper_beside_it_is_followed_through_a_retag(document, other) -> None:
    pick(document, beside=(other,))
    folder = Path(other.document).parent
    folder.rename(folder.with_name("def456__Economics"))
    assert "def456__Economics" in selections.current().beside[0].document


def test_a_selection_from_before_there_were_tabs_is_still_read(document) -> None:
    pick(document)
    path = selections.selections_path()
    kept = json.loads(path.read_text())
    del kept["selections"][0]["beside"]
    path.write_text(json.dumps(kept))
    assert selections.current().beside == ()


# ---- what is around it


def _paged(monkeypatch, pages: list[str]) -> list[tuple[int, int]]:
    """A document with these pages; the spans of it that are read."""
    from sortyourpaperya.extract import DocumentText

    asked = []

    def read(_path, first=1, last=None):
        asked.append((first, last))
        return DocumentText(pages=pages[first - 1 : last], first_page=first, total_pages=len(pages))

    monkeypatch.setattr(selections, "read_document", read)
    return asked


def test_the_page_a_passage_is_on_comes_with_it(document) -> None:
    said = selections.describe(pick(document, "rate"))
    _, _, around = said.partition("<<<END PASSAGE>>>")
    assert "===== page 1 =====\nThe rate is 0.42" in around
    assert "OUTLINE" not in said  # there is none


@pytest.mark.parametrize(
    "first, last, spans", [(2, 2, [(2, 2)]), (1, 3, [(1, 3)]), (1, 5, [(1, 1), (5, 5)])]
)
def test_of_a_long_passage_only_the_ends_are_read_around(
    document, monkeypatch, first, last, spans
) -> None:
    asked = _paged(monkeypatch, [f"text {n}" for n in range(1, 7)])
    said = selections.describe(pick(document, first=first, last=last))
    assert asked == spans
    assert f"page {first} =====\ntext {first}" in said and f"text {last}" in said


def test_a_very_long_page_is_cut_and_said_to_be(document, monkeypatch) -> None:
    _paged(monkeypatch, ["word " * 10_000])
    said = selections.describe(pick(document))
    assert len(said) < selections.MAX_AROUND_CHARS + 2_000 and "[... cut here]" in said


def test_the_outline_comes_without_what_it_cites(document) -> None:
    (document.parent / "outline.md").write_text(
        "# Outline\n\n- 2 Methods: the rule\n\n## Bibliography (by understanding)\n\n- Smith 1999\n"
    )
    said = selections.describe(pick(document))
    assert "- 2 Methods: the rule\n<<<END OUTLINE>>>" in said and "Smith" not in said


def test_a_page_that_cannot_be_read_does_not_hide_the_passage(document) -> None:
    pick(document, "the words")
    document.write_bytes(b"not a pdf")
    result = run()
    assert result.exit_code == 0
    assert "the words" in result.output and "could not be read" in result.output

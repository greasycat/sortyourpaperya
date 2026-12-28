"""A document open as a textbook: what an agent is told of it, and finding a place in it."""

from __future__ import annotations

import json
import stat
from dataclasses import replace
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from starlette.testclient import TestClient
from typer.testing import CliRunner

from conftest import write_pdf
from sortyourpaperya import inside
from sortyourpaperya import selection as selections
from sortyourpaperya.cli import app
from sortyourpaperya.extract import ExtractionError
from sortyourpaperya.inside import Bookmark
from sortyourpaperya.webapp import WebApp
from test_reader import PAPER, Reader

PAGES = ["Preface", "Priors are beliefs", "The likelihood", "Priors again and prior odds", "Index"]


def write_book(path: Path, pages: list[str] = PAGES, *, bookmarks: bool = True) -> Path:
    writer = PdfWriter()
    for number, text in enumerate(pages):
        one = write_pdf(path.with_name(f"page{number}.pdf"), text)
        writer.add_page(PdfReader(str(one)).pages[0])
        one.unlink()
    if bookmarks:
        chapter = writer.add_outline_item("1 Bayes", 1)
        writer.add_outline_item("1.1 Priors", 1, parent=chapter)
        writer.add_outline_item("1.2 Likelihood", 2, parent=chapter)
        writer.add_outline_item("2 Odds", 3)
    writer.write(str(path))
    return path


@pytest.fixture
def book(tmp_path: Path) -> Path:
    folder = tmp_path / "lib" / "store" / "abc123__Maths"
    folder.mkdir(parents=True)
    return write_book(folder / "paper.pdf")


def at(document: Path, page: int, **changes) -> None:
    given = {"file_id": "abc123", "title": "On Bayes", "note": "reading-1.md"}
    selections.open_book(document=document, page=page, **{**given, **changes})


# ---- finding a place


def test_bookmarks_are_read_with_their_pages(book) -> None:
    marks = inside.bookmarks(book)
    assert [(m.level, m.title, m.page) for m in marks] == [
        (0, "1 Bayes", 2), (1, "1.1 Priors", 2), (1, "1.2 Likelihood", 3), (0, "2 Odds", 4),
    ]  # fmt: skip
    assert [mark.title for mark in inside.section(marks, 3)] == ["1 Bayes", "1.2 Likelihood"]
    assert [mark.title for mark in inside.section(marks, 5)] == ["2 Odds"]
    assert inside.section(marks, 1) == []


@pytest.mark.parametrize("rooted", [False, True])
def test_of_too_many_bookmarks_the_ones_around_the_page_are_kept(rooted) -> None:
    marks = [Bookmark(0, "The Book", 1)] if rooted else []
    for chapter in range(1, 21):
        marks.append(Bookmark(rooted, f"Chapter {chapter}", chapter * 10))
        marks += [Bookmark(rooted + 1, f"Section {chapter}.{n}", chapter * 10 + n) for n in range(9)]
    said = inside.outline(marks, most=1200, page=75)
    assert len(said) < 1300 and "deeper sections are left out" in said
    assert "Section 7.5" in said and "Section 8.1" not in said
    assert "Chapter 1 " in said and "Chapter 20" in said
    assert "Section 8.1" in inside.outline(marks)
    assert len(inside.outline(marks, most=60, page=75)) < 120


def test_a_search_says_every_page_and_where_that_is(book) -> None:
    said = inside.search(book, "PRIOR").splitlines()
    assert said[0] == '"PRIOR": on 2 of 5 pages'
    assert said[1].startswith("p. 2 [1 Bayes > 1.1 Priors]: ")
    assert said[2].startswith("p. 4 (2 times) [2 Odds]: ")
    assert "on none of 5" in inside.search(book, "rior")  # words, from their start
    assert "all of its words: on 1 of 5" in inside.search(book, "beliefs priors")


def test_words_are_found_as_a_page_breaks_them(monkeypatch, book) -> None:
    pages = ["the like-\nlihood of an eﬀect\nsize", "x"]
    monkeypatch.setattr(inside, "pages", lambda _path: pages)
    for words in ("likelihood", "effect size", "eﬀect"):
        assert "on 1 of 2" in inside.search(book, words), words


@pytest.mark.parametrize(
    "page, words",
    [
        ("the Kullback\u2013Leibler divergence", "Kullback-Leibler"),
        ("the Kullback\u2013\nLeibler divergence", "Kullback-Leibler"),
        ("by Bayes\u2019 theorem", "Bayes' theorem"),
        ("the log-\nlikelihood is", "log-likelihood"),
        ("our prior\u2014\nthe usual one", "prior"),
        ("\u6211\u4eec\u4f7f\u7528\u5148\u9a8c\u5206\u5e03", "\u5148\u9a8c"),
        ("\u4f7f\u7528MCMC\u65b9\u6cd5", "mcmc"),
    ],
)
def test_words_are_found_as_they_are_typed(monkeypatch, book, page, words) -> None:
    monkeypatch.setattr(inside, "pages", lambda _path: [page])
    assert "on 1 of 1" in inside.search(book, words)
    assert "none" in inside.search(book, "rate"), "and what is not there is not"


def test_a_page_that_cannot_be_read_does_not_hide_the_others(book, monkeypatch) -> None:
    from pypdf.generic import NameObject

    writer = PdfWriter(clone_from=str(book))
    writer.pages[3]["/Contents"].get_object()[NameObject("/Filter")] = NameObject("/Foo")
    writer.write(str(book))
    said = inside.search(book, "prior")
    assert "on 1 of 5" in said and said.endswith("cannot be read: p. 4")
    monkeypatch.setattr(inside, "read_each_page", None)  # kept, with what is missing
    assert "on none of 5" in (said := inside.search(book, "zzz")) and said.endswith("p. 4")


def test_a_broken_bookmark_does_not_lose_the_others(book) -> None:
    from pypdf.generic import DictionaryObject, NameObject

    writer = PdfWriter(clone_from=str(book))
    chapter = writer._root_object["/Outlines"]["/First"]["/Next"].get_object()
    chapter.pop("/Dest", None)
    chapter[NameObject("/A")] = DictionaryObject()
    writer.write(str(book))
    marks = inside.bookmarks(book)
    assert [(m.title, m.page) for m in marks][2:] == [("1.2 Likelihood", 3), ("2 Odds", None)]


def test_a_chapter_that_leads_nowhere_still_heads_its_sections() -> None:
    marks = [Bookmark(0, "1", 1), Bookmark(1, "1.1", 1), Bookmark(0, "2", None), Bookmark(1, "2.1", 3)]
    assert [mark.title for mark in inside.section(marks, 2)] == ["1", "1.1"]
    assert [mark.title for mark in inside.section(marks, 3)] == ["2", "2.1"]


def test_a_common_word_does_not_print_the_book(monkeypatch, book) -> None:
    monkeypatch.setattr(inside, "pages", lambda _path: ["rate"] * 60 + ["rate rate"])
    said = inside.search(book, "rate").splitlines()
    assert len(said) == inside.MOST_PAGES + 2 and said[-2].startswith("p. 61 (2 times)")
    assert said[-1].startswith("and fewer times on p. ")


def test_what_cannot_be_searched_says_why(tmp_path) -> None:
    with pytest.raises(ExtractionError, match="scan"):
        inside.search(write_book(tmp_path / "scan.pdf", ["", ""], bookmarks=False), "x")
    with pytest.raises(ExtractionError, match="nothing to search for"):
        inside.search(tmp_path / "scan.pdf", "  ")
    with pytest.raises(ExtractionError):
        inside.search(tmp_path / "gone.pdf", "x")


def test_the_text_is_read_once_until_the_file_changes(book, monkeypatch) -> None:
    read = []
    monkeypatch.setattr(
        inside, "read_each_page", lambda path, _r=inside.read_each_page: read.append(path) or _r(path)
    )
    inside.search(book, "prior")
    moved = book.parent.rename(book.parent.with_name("abc123__Statistics")) / book.name
    inside.search(moved, "odds")
    assert len(read) == 1
    (kept,) = inside._texts().iterdir()
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    write_book(moved, ["Something else entirely"], bookmarks=False)
    assert "on 1 of 1" in inside.search(moved, "entirely") and len(read) == 2
    monkeypatch.setattr(inside, "KEPT_TEXTS", 1)
    inside.search(write_book(book.parent.parent / "b.pdf", ["b"]*4), "b")
    assert len(list(inside._texts().iterdir())) == 1


def test_the_command_looks_inside(library, tmp_path) -> None:
    library.file_paper(PAPER, write_book(tmp_path / "in.pdf"))
    plain = replace(PAPER, file_id="def456", content_hash="o", store_name="def456__AI")
    library.file_paper(plain, write_pdf(tmp_path / "b.pdf", "x"))
    library.close()

    def read(*args):
        return CliRunner().invoke(app, ["read", *args, "--library", str(library.root)])

    assert "  1.2 Likelihood (p. 3)" in read("abc123", "--bookmarks").output
    assert "p. 3 [1 Bayes > 1.2 Likelihood]" in read("abc123", "--search", "likelihood").output
    assert read("abc123", "--search", "x", "--pages", "2-3").exit_code == 2
    result = read("def456", "--bookmarks")
    assert result.exit_code == 1 and "no bookmarks" in result.output


# ---- what an agent is told


def told() -> str:
    return CliRunner().invoke(app, ["selection"]).output


def test_with_nothing_selected_the_book_and_the_page_are_told(book) -> None:
    at(book, 3)
    said = told()
    assert "Open as a textbook, with nothing selected" in said and "page: p. 3" in said
    assert "1.1 Priors (p. 2)" in said and "in: 1 Bayes > 1.2 Likelihood" in said
    assert "===== page 3 =====\nThe likelihood" in said and "PASSAGE" not in said
    assert json.loads(CliRunner().invoke(app, ["selection", "--json"]).output)["first"] == 3

    asked = selections.attended().id
    selections.close_book()
    assert selections.find(asked).title == "On Bayes"  # for an answer still being written
    assert "Nothing is selected" in told()


def pick(document: Path, **changes) -> selections.Selection:
    given = {
        "file_id": "abc123", "title": "On Bayes", "first": 2, "last": 2, "quote": "beliefs", "note": "n.md",
    }  # fmt: skip
    return selections.select(document=document, **{**given, **changes})


def test_a_passage_in_the_book_comes_with_its_bookmarks(book) -> None:
    pick(book)
    assert "BOOKMARKS" not in told()  # not open as one
    at(book, 4)
    said = told()
    assert "<<<PASSAGE" in said and "page: p. 2" in said
    assert "1.1 Priors" in said and "now at p. 4, in: 2 Odds" in said


def test_of_two_documents_the_one_last_attended_to_is_told(book, monkeypatch) -> None:
    from datetime import datetime

    now = [datetime(2026, 12, 25, 9, 0)]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]

    monkeypatch.setattr(selections, "datetime", Clock)
    pick(book, file_id="def456", title="A paper")
    now[0] = datetime(2026, 12, 25, 9, 5)
    at(book, 1)
    assert selections.attended().title == "On Bayes"
    now[0] = datetime(2026, 12, 25, 9, 6)
    pick(book, file_id="def456", title="A paper")
    assert selections.attended().title == "A paper"
    assert "BOOKMARKS" not in selections.describe(selections.attended())


def test_an_answer_is_kept_against_the_page_it_was_about(book) -> None:
    at(book, 2)
    asked = selections.attended().id
    at(book, 4)  # turned to while the answer was written
    assert selections.attended().id != asked
    selections.save_answer(selections.find(asked), "Why?", "Because.")
    text = (book.parent / "reading-1.md").read_text()
    assert "## p. 2 (" in text and "\n>" not in text and "**Question:** Why?" in text
    with pytest.raises(selections.SelectionError):
        selections.find("abcdef.2")


def test_a_book_with_no_bookmarks_says_to_search(book) -> None:
    write_book(book, bookmarks=False)
    at(book, 1)
    assert "no bookmarks; search it" in told()


# ---- the page


def test_the_page_says_what_is_open_and_where(library, tmp_path) -> None:
    library.file_paper(PAPER, write_book(tmp_path / "in.pdf"))
    other = replace(PAPER, file_id="def456", content_hash="o", store_name="def456__AI", title="B")
    library.file_paper(other, write_pdf(tmp_path / "b.pdf", "x"))
    library.close()
    serving = WebApp(library.root, "t" * 40)
    with TestClient(serving.app(), base_url="http://127.0.0.1") as page:
        page.headers["x-sypy-token"] = serving.token
        say = lambda body: page.post("/api/paper/abc123/book", json=body).status_code  # noqa: E731
        assert say({"page": 3, "beside": ["def456"]}) == 200
        opened = selections.book()
        assert (opened.first, [one.title for one in opened.beside]) == (3, ["B"])
        page.post("/api/tabs", json={"papers": ["abc123"]})
        assert selections.book().beside == ()
        for wrong in ({}, {"page": 0}, {"page": "3"}, {"page": True}, []):
            assert say(wrong) == 400, wrong
        # Another in front that is not one is what is being read.
        assert page.post("/api/paper/def456/book", json={"page": None}).status_code == 200
        assert selections.book() is None


def test_a_reader_of_one_document_does_too(book) -> None:
    reader = Reader(PAPER, book)
    with TestClient(reader.app(), base_url="http://127.0.0.1") as page:
        page.headers["x-sypy-token"] = reader.token
        assert page.post("/api/book", json={"page": 2}).status_code == 200
    assert selections.attended().first == 2


def test_the_page_last_read_is_kept_for_every_reader(book) -> None:
    def opened(act):
        reader = Reader(PAPER, book)
        with TestClient(reader.app(), base_url="http://127.0.0.1") as page:
            assert page.get("/api/page").status_code == 403
            page.headers["x-sypy-token"] = reader.token
            return act(page)

    last = lambda page: page.get("/api/page").json()["page"]  # noqa: E731
    assert opened(last) is None
    for number in (4, 3):
        assert opened(lambda page: page.post("/api/page", json={"page": number})).status_code == 200
        assert opened(last) == number
    for wrong in ({"page": 0}, {"page": True}, {"page": "2"}, {}, []):
        assert opened(lambda page: page.post("/api/page", json=wrong)).status_code == 400
    assert opened(last) == 3 and selections.last_page("def456") is None
    assert selections.attended() is None, "which says nothing to an agent"
    assert selections.pages_path().stat().st_mode & 0o777 == 0o600


def test_only_the_latest_pages_are_kept_and_a_broken_file_is_none(monkeypatch) -> None:
    monkeypatch.setattr(selections, "KEPT_PAGES", 2)
    for file_id in ("a", "b", "a", "c"):
        selections.keep_page(file_id, 7)
    assert [selections.last_page(one) for one in "abc"] == [7, None, 7]
    for text in ("{", "[]", '{"a": "x"}'):
        selections.pages_path().write_text(text)
        assert selections.last_page("a") is None
    selections.keep_page("a", 2)
    assert selections.last_page("a") == 2


async def test_an_agent_without_a_shell_can_look_inside(book) -> None:
    import sortyourpaperya.mcp_server as tools

    at(book, 3)
    where = selections.attended().id
    assert "BOOKMARKS" in tools.get_selection()
    assert "on 2 of 5 pages" in tools.search_paper(where, "prior")
    assert "2 Odds (p. 4)" in tools.read_bookmarks(where)
    assert "Priors again" in tools.read_pages(where, 4)
    assert tools.search_paper(where, "x", "zzz").startswith("error:")
    assert tools.search_paper("nope", "x").startswith("error:")

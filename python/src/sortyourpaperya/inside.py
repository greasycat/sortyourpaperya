"""Finding a place in one long document: its bookmarks, and its words.

A book is too long to hand to an agent, or to read through for one definition.
Its bookmarks say what is where, and a search says where a thing is said.

The search is for words and not for meaning (`semantic` is that, over the whole
library): a symbol or a term has to be found where it stands, on every page it
does. The text is read off the PDF the first time and kept, because reading 700
pages takes ten seconds and one question is several searches.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

from .config import state_dir
from .extract import ExtractionError, read_each_page

# The books whose text is kept. Each is a megabyte or two.
KEPT_TEXTS = 20

# Pages shown for one search, and what is shown of each.
MOST_PAGES = 25
SNIPPET_CHARS = 110


@dataclass(frozen=True)
class Bookmark:
    level: int  # 0 for a chapter
    title: str
    page: int | None  # counted from 1 in the file; None when it leads nowhere


def quiet() -> None:
    # What pypdf has to say about a PDF would be taken for part of the answer.
    logging.getLogger("pypdf").setLevel(logging.ERROR)


class _Forgiving(PdfReader):
    """Reads a bookmark it cannot make out as one that leads nowhere."""

    def _build_outline_item(self, node):
        try:
            return super()._build_outline_item(node)
        except Exception:
            return self._build_destination(str(node.get("/Title", "")), None)


def bookmarks(path: Path) -> list[Bookmark]:
    """The table of contents a PDF carries, in order. Empty when it has none.

    Raises:
        ExtractionError: if the PDF cannot be opened.
    """
    quiet()
    try:
        reader = _Forgiving(str(path))

        def flat(entries: list, level: int) -> Iterator[Bookmark]:
            for entry in entries:
                if isinstance(entry, list):
                    yield from flat(entry, level + 1)
                    continue
                page = None
                with contextlib.suppress(Exception):  # a broken one is still a title
                    page = reader.get_destination_page_number(entry)
                title = " ".join(str(entry.title or "").split())
                title = title.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
                yield Bookmark(level, title, page + 1 if page is not None and page >= 0 else None)

        return list(flat(reader.outline, 0))
    except Exception as err:  # pypdf raises a wide range of parse errors
        raise ExtractionError(f"could not read the bookmarks of {path.name}: {err}") from err


def section(marks: list[Bookmark], page: int) -> list[Bookmark]:
    """Where a page is: its chapter, the section in that, and so on down."""
    inside: list[Bookmark] = []
    above: list[Bookmark] = []  # with those that lead nowhere, which still head what is in them
    for mark in marks:
        above = [one for one in above if one.level < mark.level] + [mark]
        if mark.page is not None and mark.page <= page:
            inside = above
    return inside


def outline(marks: list[Bookmark], *, most: int | None = None, page: int | None = None) -> str:
    """Bookmarks as lines of text, one each, indented.

    With `most`, no longer than that: the deepest levels go first, except in as
    much as fits of what `page` is in, which is the part being asked about.
    """

    def lines(kept: list[Bookmark]) -> str:
        return "\n".join(
            f"{'  ' * mark.level}{mark.title}" + (f" (p. {mark.page})" if mark.page else "")
            for mark in kept
        )

    text = lines(marks)
    if most is None or len(text) <= most:
        return text
    parts: list[set[int]] = []  # what is in its chapter, then in its section, ...
    for above in section(marks, page or 0):
        start = marks.index(above)
        end = start + 1
        while end < len(marks) and marks[end].level > above.level:
            end += 1
        parts.append(set(range(start, end)))
    for depth in range(max(mark.level for mark in marks), -1, -1):
        for around in (*parts, set()):
            text = lines([m for i, m in enumerate(marks) if m.level < depth or i in around])
            if text and len(text) <= most:
                return f"{text}\n[deeper sections are left out]"
    return f"{lines(marks)[:most].rstrip()}\n[... cut here]"


# ---- the text of all of it -------------------------------------------------


def _texts() -> Path:
    return state_dir() / "texts"


def pages(path: Path) -> list[str | None]:
    """The text of every page, kept from one time to the next. None is one that cannot be read."""
    quiet()
    try:
        stat = path.stat()
    except OSError as err:
        raise ExtractionError(f"could not read {path.name}: {err}") from err
    # Not the folder, which a re-tag renames.
    key = hashlib.sha256(f"{path.name} {stat.st_size} {stat.st_mtime_ns}".encode()).hexdigest()
    kept = _texts() / f"{key[:32]}.json"
    with contextlib.suppress(OSError, ValueError):
        text = json.loads(kept.read_text(encoding="utf-8"))
        if isinstance(text, list):
            os.utime(kept)  # the ones used last are the ones kept
            return text
    text = read_each_page(path)
    with contextlib.suppress(OSError):  # only slower without
        _keep(kept, text)
    return text


def _keep(path: Path, text: list[str | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    # Readable by its owner only, as the library may be.
    with open(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as file:
        json.dump(text, file)
    os.replace(staged, path)
    others = sorted(path.parent.glob("*.json"), key=lambda one: one.stat().st_mtime, reverse=True)
    for old in others[KEPT_TEXTS:]:
        old.unlink(missing_ok=True)


# As a typesetter has them, and as they are typed.
_TYPED = str.maketrans(
    {**dict.fromkeys("\u2018\u2019", "'"), **dict.fromkeys("\u201c\u201d", '"')}
    | dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
)

# Scripts that leave no space between words: Thai and Lao, Burmese, Khmer, kana, and Han.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
)


def _plain(text: str) -> str:
    """Text as it is compared: as typed, with ligatures apart and broken words joined."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    # Before the dashes are made hyphens: one at the end of a line breaks no word.
    text = re.sub(r"(?<=\w)[-\u2010]\s*\n\s*(?=[a-z])", "", text)
    return " ".join(text.translate(_TYPED).split())


def _matcher(words: str) -> re.Pattern[str]:
    # From the start of a word, so that "rate" is not found in "strategy" but
    # "prior" is in "priors".
    start = rf"(?<![^\W{_UNSPACED}])" if words[:1].isalnum() else ""
    # A line may have been broken at a word's own hyphen, which joining took out.
    return re.compile(start + re.sub(r"(?<=\w)\\-(?=\w)", "(?:- ?)?", re.escape(words)), re.I)


def search(path: Path, words: str) -> str:
    """Which pages of a document say something, and how.

    Pages with the words as they stand; or, when there are none, pages with all
    of them somewhere.

    Raises:
        ExtractionError: if the PDF cannot be read, or has no text to search.
    """
    wanted = _plain(words)
    if not wanted:
        raise ExtractionError("there is nothing to search for")
    read = pages(path)
    texts = [_plain(page or "") for page in read]
    unread = [str(number) for number, page in enumerate(read, start=1) if page is None]
    missing = f"\nNot searched, as it cannot be read: p. {', '.join(unread)}" if unread else ""
    if not any(texts):
        raise ExtractionError(f"{path.name} is a scan, with no text to search")
    patterns = [_matcher(wanted)]
    counts = _count(texts, patterns)
    how = f'"{wanted}"'
    if not counts and " " in wanted:
        patterns = [_matcher(word) for word in dict.fromkeys(wanted.split())]
        counts = _count(texts, patterns)
        how = f'"{wanted}" is nowhere as it stands; all of its words'
    if not counts:
        return (
            f"{how}: on none of {len(texts)} pages. "
            f"Try fewer words, or another form of them.{missing}"
        )

    marks: list[Bookmark] = []
    with contextlib.suppress(ExtractionError):
        marks = bookmarks(path)
    # The pages that say it most, in the order of the document.
    shown = sorted(number for number, _ in counts.most_common(MOST_PAGES))
    lines = [f"{how}: on {len(counts)} of {len(texts)} pages"]
    for number in shown:
        text = texts[number - 1]
        found = min(match.start() for one in patterns if (match := one.search(text)))
        start, end = max(0, found - SNIPPET_CHARS), found + len(wanted) + SNIPPET_CHARS
        snippet = f"{'…' if start else ''}{text[start:end]}{'…' if end < len(text) else ''}"
        where = " > ".join(mark.title for mark in section(marks, number)[-2:])
        times = f" ({counts[number]} times)" if counts[number] > 1 else ""
        lines.append(f"p. {number}{times}{f' [{where}]' if where else ''}: {snippet}")
    rest = sorted(set(counts) - set(shown))
    if rest:
        lines.append(f"and fewer times on p. {', '.join(map(str, rest))}")
    return "\n".join(lines) + missing


def _count(texts: list[str], patterns: list[re.Pattern[str]]) -> Counter[int]:
    """How often each page has the patterns, for pages that have them all."""
    counts: Counter[int] = Counter()
    for number, text in enumerate(texts, start=1):
        times = [len(pattern.findall(text)) for pattern in patterns]
        if all(times):
            counts[number] = sum(times)
    return counts

"""Finding documents that say the same thing in different files.

The content hash already stops the same *file* being filed twice. It cannot see
the preprint and the journal version, the copy with a download stamp on every
page, or the paper that arrived once from a colleague and once from the
publisher: different bytes, the same words. This looks at the words.

Each document's text is normalised and cut into overlapping runs of
`SHINGLE_WORDS` words, each run is hashed, and a fixed quarter of the hashes is
kept -- those divisible by `SAMPLE`. Choosing by value rather than at random is
what makes the sample comparable: a run two documents share is kept in both or
in neither, so the shared fraction of the samples estimates the shared fraction
of the text. That is Broder's mod-m sampling, and it keeps a library's
fingerprints to a few rows per page instead of one per word.

The fingerprints live in DuckDB beside everything else, keyed by content hash,
and the comparison is a join there -- so finding every overlapping pair in a
library is one query rather than every document read against every other.

Overlap is reported as the share of the *smaller* document found in the larger.
A preprint wholly inside the journal version is a duplicate even though the
journal version has pages the preprint does not.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from . import extract
from .db import Paper
from .extract import ExtractionError

# Words per run. Five is long enough that two unrelated papers rarely share a
# run by chance, and short enough that a reflowed line or a ligature read
# differently costs a handful of runs rather than a sentence.
SHINGLE_WORDS = 5
# Keep the runs whose hash is divisible by this.
SAMPLE = 4
# Bumped when anything above, or the normalising below, changes: every stored
# fingerprint is then out of date and is taken again.
FINGERPRINT_VERSION = 1
# Pages read per document. A fingerprint of a book's first hundred pages still
# finds its other copy; reading the rest buys nothing but time, and reading is
# nearly all of the time -- hashing is a fiftieth of it.
MAX_PAGES = 100
# Fewer documents to read than this are read here rather than in a pool: a
# worker process costs more to start than a short paper costs to read.
POOL_FROM = 8
# Fewer sampled runs than this -- about a hundred words -- is too little text to
# call anything a copy of anything. A cover page would match every other one.
MIN_SHINGLES = 25
# A run that appears in more documents than this is boilerplate -- a licence
# line, a publisher's footer -- and says nothing about which two are copies.
COMMON_IN = 50
# What `dupes` reports and what `ingest` warns about, unless told otherwise.
DEFAULT_MIN_OVERLAP = 0.8

_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_WORD = re.compile(r"\w+")


def shingles(text: str) -> list[int]:
    """The sampled fingerprint of `text`, sorted and without repeats.

    Normalised first, so that what differs between two extractions of the same
    words does not count as a difference: case, compatibility forms (`ﬁ` and
    `fi`), a word broken across a line with a hyphen, and every run of
    whitespace and punctuation.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text).casefold()
    words = _WORD.findall(text)
    kept: set[int] = set()
    for start in range(len(words) - SHINGLE_WORDS + 1):
        run = " ".join(words[start : start + SHINGLE_WORDS])
        digest = hashlib.blake2b(run.encode(), digest_size=8).digest()
        if int.from_bytes(digest, "big") % SAMPLE == 0:
            # Signed, to fit DuckDB's BIGINT.
            kept.add(int.from_bytes(digest, "big", signed=True))
    return sorted(kept)


def fingerprint_file(path: Path) -> list[int] | None:
    """The fingerprint of a PDF with a text layer, or None for a scan.

    A scan has no words of its own to read here; its fingerprint comes from what
    the model read off its pages instead, which the caller holds.

    Raises:
        ExtractionError: if the file cannot be read.
    """
    document = extract.read_document(path, last=MAX_PAGES)
    if not document.has_text_layer:
        return None
    return shingles(document.text)


def overlap(shared: int, a: int, b: int) -> float:
    """The share of the smaller fingerprint found in the larger."""
    smaller = min(a, b)
    return shared / smaller if smaller else 0.0


def comparable(prints: Sequence[int]) -> bool:
    return len(prints) >= MIN_SHINGLES


@dataclass
class Resemblance:
    """A document arriving at ingest that the library seems to hold already."""

    # The file being filed.
    path: Path
    # What it resembles: a document already filed, by id, or another file in
    # the same pass, by path.
    file_id: str | None
    other_path: Path | None
    overlap: float
    title: str | None = None

    def describe(self) -> str:
        what = (
            f"{self.file_id} {self.title or ''}".strip()
            if self.file_id
            else f"{self.other_path.name if self.other_path else '?'} (same pass)"
        )
        return f"{self.path.name} looks like {what} ({self.overlap:.0%} overlap)"


@dataclass
class Pair:
    """Two documents in the library whose text overlaps."""

    a: Paper
    b: Paper
    shared: int
    a_shingles: int
    b_shingles: int
    # Same content hash: the same bytes, filed twice.
    identical: bool = False

    @property
    def overlap(self) -> float:
        return 1.0 if self.identical else overlap(self.shared, self.a_shingles, self.b_shingles)

    @property
    def a_in_b(self) -> float:
        """How much of `a` is also in `b`."""
        return 1.0 if self.identical else (self.shared / self.a_shingles if self.a_shingles else 0.0)

    @property
    def b_in_a(self) -> float:
        return 1.0 if self.identical else (self.shared / self.b_shingles if self.b_shingles else 0.0)


def pairs(
    papers: Iterable[Paper],
    rows: Iterable[tuple[str, str, int, int, int]],
) -> list[Pair]:
    """Turn the database's overlapping content hashes into pairs of documents.

    `rows` are `(hash_a, hash_b, shared, a_total, b_total)`. Documents that share
    a content hash outright are paired too, as identical -- ingest refuses those,
    but a store edited in place and rescanned can still arrive at one.
    """
    by_hash: dict[str, list[Paper]] = {}
    for paper in papers:
        by_hash.setdefault(paper.content_hash, []).append(paper)

    found: list[Pair] = []
    for same in by_hash.values():
        for i, a in enumerate(same):
            for b in same[i + 1 :]:
                found.append(Pair(a, b, 0, 0, 0, identical=True))
    for hash_a, hash_b, shared, a_total, b_total in rows:
        for a in by_hash.get(hash_a, []):
            for b in by_hash.get(hash_b, []):
                found.append(Pair(a, b, shared, a_total, b_total))
    found.sort(key=lambda pair: (-pair.overlap, pair.a.file_id, pair.b.file_id))
    return found


@dataclass
class Backfill:
    """What taking the missing fingerprints found."""

    taken: list[tuple[str, list[int]]] = field(default_factory=list)
    # Read and found to hold no words: recorded as empty so it is not read again.
    empty: int = 0
    # Could not be read just now -- missing from the store, or a scan whose pages
    # were never read. Not recorded, so the next run tries again.
    skipped: list[tuple[str, str]] = field(default_factory=list)


def take_fingerprints(
    papers: Sequence[Paper],
    store_path: Callable[[Paper], Path],
    banked: Callable[[str], str],
    progress: Callable[[int, int, str], None] | None = None,
    save: Callable[[list[tuple[str, list[int]]]], None] | None = None,
    save_every: int = 50,
) -> Backfill:
    """Fingerprint each of `papers`, one per content hash. Reads files; no database.

    `banked` gives what the model read off a scan's pages at ingest, for one
    content hash: a scan's only text. It is asked only for the scans, one at a
    time, so a library of them never asks for all their pages in one reply. `save`, if given, is handed what has been taken
    every `save_every` documents and once more at the end -- also when reading
    is cut short -- so a first run that fails late keeps what it read.
    """
    result = Backfill()
    seen: set[str] = set()
    todo = [p for p in papers if not (p.content_hash in seen or seen.add(p.content_hash))]
    present: list[Paper] = []
    for paper in todo:
        if store_path(paper).is_file():
            present.append(paper)
        else:
            result.skipped.append((paper.file_id, "missing from the store"))

    saved = 0
    save_failed = False

    def flush() -> None:
        # After a failed save, saving again on the way out would only fail the
        # same way and bury the first error under the second.
        nonlocal saved, save_failed
        if save is None or save_failed or len(result.taken) <= saved:
            return
        try:
            save(result.taken[saved:])
        except BaseException:
            save_failed = True
            raise
        saved = len(result.taken)

    try:
        for done, (paper, (outcome, value)) in enumerate(
            _read_all(present, store_path), start=1
        ):
            if progress is not None:
                progress(done, len(present), (paper.title or paper.file_id)[:48])
            if outcome == TRANSIENT:
                result.skipped.append((paper.file_id, value))
                continue
            # A file that will not parse is recorded as having no words: it will
            # not start parsing until its bytes change, which gives it a new
            # content hash and so a new fingerprint.
            prints = [] if outcome == BROKEN else value
            if prints is None:
                text = banked(paper.content_hash) or ""
                if not text.strip():
                    result.skipped.append(
                        (paper.file_id, "a scan whose pages have not been read")
                    )
                    continue
                prints = shingles(text)
            if not prints:
                result.empty += 1
            result.taken.append((paper.content_hash, prints))
            if len(result.taken) - saved >= save_every:
                flush()
    finally:
        flush()
    return result


# What reading one file came to. An exception does not cross a process boundary
# with its cause attached, and the cause is what says whether to try again, so
# the worker decides and says so.
READ, TRANSIENT, BROKEN = "read", "transient", "broken"


def _read_one(path: Path) -> tuple[str, object]:
    """Fingerprint one file, in whichever process is running this."""
    try:
        return READ, fingerprint_file(path)
    except ExtractionError as err:
        if isinstance(err.__cause__, (OSError, MemoryError)):
            return TRANSIENT, str(err)
        return BROKEN, str(err)


def _quiet_pypdf(level: int) -> None:
    logging.getLogger("pypdf").setLevel(level)


def _read_all(papers: Sequence[Paper], store_path: Callable[[Paper], Path]):
    """Yield `(paper, outcome)` as each is read, across cores when it pays.

    Parsing a PDF is Python work, so threads would take turns; processes do not.
    A library's first fingerprinting is minutes of it, and every core is a
    share of those minutes back.
    """
    if len(papers) < POOL_FROM:
        for paper in papers:
            yield paper, _read_one(store_path(paper))
        return
    workers = min(os.cpu_count() or 1, len(papers))
    # A worker starts with logging as Python leaves it, so pypdf's notes about
    # files it recovered from -- quieted in this process -- would print again.
    quiet = logging.getLogger("pypdf").getEffectiveLevel()
    pool = ProcessPoolExecutor(
        max_workers=workers, initializer=_quiet_pypdf, initargs=(quiet,)
    )
    finished = False
    try:
        futures = {pool.submit(_read_one, store_path(p)): p for p in papers}
        for future in as_completed(futures):
            try:
                outcome = future.result()
            except Exception as err:
                # A worker killed mid-read (out of memory on one huge file)
                # breaks the pool, and every file still queued fails with it.
                # None of them is known to be broken, so all are tried again.
                outcome = (TRANSIENT, f"reading stopped: {type(err).__name__}")
            yield futures[future], outcome
        finished = True
    finally:
        # Stopped early -- ctrl-c, or the caller gave up -- the files still
        # queued are dropped rather than read for nobody; only those already
        # being read finish.
        pool.shutdown(wait=finished, cancel_futures=not finished)


def within(
    prints: dict[str, list[int]], threshold: float, common_in: int = COMMON_IN
) -> list[tuple[str, str, float]]:
    """Pairs among `prints` overlapping by `threshold` or more, as `(a, b, overlap)`.

    Through an index from run to the documents holding it, as the database does
    it, so the work follows what is shared rather than every pair: a first pass
    of thousands of documents is otherwise millions of set intersections. A run
    held by more than `common_in` of them is boilerplate and is not counted.
    """
    order = {key: i for i, key in enumerate(prints)}
    holders: dict[int, list[str]] = {}
    for key, found in prints.items():
        for shingle in set(found):
            holders.setdefault(shingle, []).append(key)
    shared: dict[tuple[str, str], int] = {}
    for keys in holders.values():
        if len(keys) < 2 or len(keys) > common_in:
            continue
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                pair = (a, b) if order[a] < order[b] else (b, a)
                shared[pair] = shared.get(pair, 0) + 1
    out = []
    for (a, b), count in shared.items():
        score = overlap(count, len(prints[a]), len(prints[b]))
        if score >= threshold:
            out.append((a, b, score))
    return sorted(out, key=lambda t: (order[t[0]], order[t[1]]))


def batches(
    taken: Sequence[tuple[str, list[int]]], limit: int = 200_000
) -> list[list[tuple[str, list[int]]]]:
    """Split fingerprints into writes of at most `limit` hashes each.

    A routed write crosses the watcher's socket as one frame, and a library of
    books in one frame would pass its ceiling.
    """
    out: list[list[tuple[str, list[int]]]] = []
    current: list[tuple[str, list[int]]] = []
    size = 0
    for entry in taken:
        if current and size + len(entry[1]) > limit:
            out.append(current)
            current, size = [], 0
        current.append(entry)
        size += len(entry[1])
    if current:
        out.append(current)
    return out

"""Finding the same words in different files: fingerprints, pairs, and the commands."""

from __future__ import annotations

import json
import random
from pathlib import Path

from conftest import FakeLlmClient, write_pdf

from sortyourpaperya import dupes
from sortyourpaperya.config import Settings
from sortyourpaperya.db import Paper
from sortyourpaperya.ingest import ingest_folder
from sortyourpaperya.library import FilingMode, Library


def _prose(seed: int, words: int = 600) -> str:
    """Text that shares nothing by accident with text from another seed."""
    rng = random.Random(seed)
    vocabulary = [f"term{seed}x{i}" for i in range(400)] + [
        "the", "of", "and", "model", "learning", "data", "results", "we",
    ]
    return " ".join(rng.choice(vocabulary) for _ in range(words))


def _invoke(root, *args, **kwargs):
    from typer.testing import CliRunner

    from sortyourpaperya.cli import app

    return CliRunner().invoke(app, [*args, "--library", str(root)], **kwargs)


def _filed(library: Library, file_id: str, text: str, title: str) -> Paper:
    """A document in the store with a real text layer, filed by hand."""
    paper = Paper(
        file_id=file_id,
        content_hash=f"sha-{file_id}",
        store_name=f"{file_id}__Papers",
        document_name="doc.pdf",
        title=title,
        tags=["Papers"],
    )
    library.db.upsert(paper)
    write_pdf(library.document_dir(paper) / "doc.pdf", text)
    return paper


# ---- the fingerprint ---------------------------------------------------------


def test_what_extraction_varies_does_not_change_the_fingerprint() -> None:
    """Case, spacing, a hyphen at a line break, a ligature: the same words."""
    words = _prose(1, 300)
    plain = dupes.shingles(words)
    first, rest = words.split(" ", 1)
    messy = f"{first.upper()}\n\n   {rest}".replace(" model ", " mo-\n  del ")
    messy = messy.replace("term1x5 ", "term1x5\t")

    assert dupes.comparable(plain)
    assert dupes.shingles(messy) == plain
    assert dupes.shingles("ﬁnding the ﬁrst ﬁve ﬁgures here") == dupes.shingles(
        "finding the first five figures here"
    )


def test_unrelated_text_does_not_overlap() -> None:
    a, b = dupes.shingles(_prose(1)), dupes.shingles(_prose(2))

    assert dupes.overlap(len(set(a) & set(b)), len(a), len(b)) < 0.05


def test_overlap_is_measured_against_the_smaller_document() -> None:
    """A preprint inside its journal version is a duplicate of it."""
    preprint = _prose(3, 400)
    journal = _prose(4, 400) + " " + preprint + " " + _prose(5, 400)
    a, b = dupes.shingles(preprint), dupes.shingles(journal)

    assert dupes.overlap(len(set(a) & set(b)), len(a), len(b)) > 0.97


# ---- pairs in the database ----------------------------------------------------


def test_the_library_pairs_overlapping_content_and_nothing_else(library: Library) -> None:
    base = _prose(10)
    texts = {"a": base, "b": base + " " + _prose(11, 100), "c": _prose(12)}
    for key in texts:
        library.db.upsert(Paper(file_id=key, content_hash=f"h{key}", store_name=key))
    library.db.replace_fingerprints(
        [(f"h{k}", dupes.shingles(t)) for k, t in texts.items()], dupes.FINGERPRINT_VERSION
    )

    rows = library.db.similar_pairs(0.8, dupes.FINGERPRINT_VERSION, dupes.MIN_SHINGLES, 50)
    found = dupes.pairs(library.db.all_papers(), rows)

    assert [(p.a.file_id, p.b.file_id) for p in found] == [("a", "b")]
    assert found[0].a_in_b > 0.97 and found[0].b_in_a < found[0].a_in_b


def test_a_fingerprint_of_content_no_document_has_is_cleared(library: Library) -> None:
    library.db.upsert(Paper(file_id="a", content_hash="ha", store_name="a"))
    library.db.replace_fingerprints(
        [("ha", [1, 2]), ("gone", [3, 4])], dupes.FINGERPRINT_VERSION
    )

    held = library.db.select("SELECT DISTINCT content_hash FROM content_shingles")[1]
    assert held == [("ha",)]


def test_an_old_version_counts_as_not_fingerprinted(library: Library) -> None:
    library.db.upsert(Paper(file_id="a", content_hash="ha", store_name="a"))
    library.db.replace_fingerprints([("ha", [1])], dupes.FINGERPRINT_VERSION - 1)

    assert library.db.unfingerprinted(dupes.FINGERPRINT_VERSION) == ["ha"]


def test_identical_content_is_paired_without_a_fingerprint() -> None:
    a = Paper(file_id="a", content_hash="same", store_name="a")
    b = Paper(file_id="b", content_hash="same", store_name="b")

    (pair,) = dupes.pairs([a, b], [])

    assert pair.identical and pair.overlap == 1.0


# ---- at ingest ----------------------------------------------------------------


async def test_ingest_says_when_a_new_file_repeats_one_already_filed(
    settings: Settings, library: Library
) -> None:
    text = _prose(20)
    write_pdf(settings.input_dir / "preprint.pdf", text)
    first = await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.MOVE)
    (filed,) = first.filed
    assert first.similar == []

    # Different bytes, same words: a stamp on the page.
    write_pdf(settings.input_dir / "journal.pdf", text + " downloaded from the publisher")
    second = await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.MOVE)

    assert len(second.filed) == 1, "a resemblance is said, not refused"
    (seen,) = second.similar
    assert seen.path.name == "journal.pdf"
    assert seen.file_id == filed.file_id
    assert seen.overlap > 0.95


async def test_ingest_compares_the_files_of_one_pass_with_each_other(
    settings: Settings, library: Library
) -> None:
    text = _prose(21)
    write_pdf(settings.input_dir / "one.pdf", text)
    write_pdf(settings.input_dir / "two.pdf", text + " with a cover page")

    report = await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.PREVIEW)

    (seen,) = report.similar
    assert seen.file_id is None
    assert {seen.path.name, seen.other_path.name} == {"one.pdf", "two.pdf"}


async def test_unrelated_files_are_not_called_alike(
    settings: Settings, library: Library
) -> None:
    write_pdf(settings.input_dir / "one.pdf", _prose(22))
    write_pdf(settings.input_dir / "two.pdf", _prose(23))

    report = await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.MOVE)

    assert report.similar == []


# ---- the commands ---------------------------------------------------------------


def test_dupes_fingerprints_what_it_has_not_seen_and_lists_the_pair(library: Library) -> None:
    text = _prose(30)
    _filed(library, "aaaaaaaaaaaa", text, "Preprint")
    _filed(library, "bbbbbbbbbbbb", text + " journal stamp", "Journal version")
    _filed(library, "cccccccccccc", _prose(31), "Something else")
    root = library.root
    library.close()

    result = _invoke(root, "dupes", "--json")

    assert result.exit_code == 0, result.output
    assert "fingerprinted 3 document(s)" in result.stderr
    (pair,) = json.loads(result.stdout)
    assert {pair["a"]["file_id"], pair["b"]["file_id"]} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert pair["overlap"] > 0.95
    assert pair["a"]["path"].endswith("doc.pdf")

    # Already fingerprinted: nothing is read the second time.
    again = _invoke(root, "dupes")
    assert "fingerprinted" not in again.stderr
    assert "aaaaaaaaaaaa" in again.stdout and "1 pair(s)" in again.stdout


def test_dupes_with_a_stricter_minimum_reports_less(library: Library) -> None:
    text = _prose(32, 400)
    _filed(library, "aaaaaaaaaaaa", text, "Half")
    _filed(library, "bbbbbbbbbbbb", text[: len(text) // 2] + " " + _prose(33, 200), "Other half")
    root = library.root
    library.close()

    loose = json.loads(_invoke(root, "dupes", "--json", "--min", "30").stdout)
    strict = json.loads(_invoke(root, "dupes", "--json", "--min", "95").stdout)

    assert len(loose) == 1 and strict == []


def test_dedupe_needs_a_terminal(library: Library) -> None:
    root = library.root
    library.close()

    result = _invoke(root, "dedupe")

    assert result.exit_code == 2
    assert "dupes --json" in result.stderr


def test_dedupe_removes_the_copy_not_kept_and_keeps_its_notes(
    library: Library, monkeypatch
) -> None:
    from sortyourpaperya import cli

    text = _prose(40)
    keep = _filed(library, "aaaaaaaaaaaa", text, "Keep me")
    drop = _filed(library, "bbbbbbbbbbbb", text + " stamp", "Drop me")
    (library.document_dir(keep) / "notes.md").write_text("mine", encoding="utf-8")
    (library.document_dir(drop) / "notes.md").write_text("theirs", encoding="utf-8")
    (library.document_dir(drop) / "summary.md").write_text("only here", encoding="utf-8")
    root = library.root
    library.close()
    monkeypatch.setattr(cli, "_interactive", lambda: True)

    result = _invoke(root, "dedupe", input="1\n")

    assert result.exit_code == 0, result.output
    assert "removed bbbbbbbbbbbb, kept aaaaaaaaaaaa; moved 2 note(s)" in result.stdout
    with Library(root) as after:
        assert after.db.get("bbbbbbbbbbbb") is None
        kept = after.db.get("aaaaaaaaaaaa")
        folder = after.document_dir(kept)
        assert (folder / "notes.md").read_text() == "mine"
        assert (folder / "notes-from-bbbbbbbbbbbb.md").read_text() == "theirs"
        assert (folder / "summary.md").read_text() == "only here"


def test_dedupe_keeping_both_changes_nothing(library: Library, monkeypatch) -> None:
    from sortyourpaperya import cli

    text = _prose(41)
    _filed(library, "aaaaaaaaaaaa", text, "One")
    _filed(library, "bbbbbbbbbbbb", text + " stamp", "Two")
    root = library.root
    library.close()
    monkeypatch.setattr(cli, "_interactive", lambda: True)

    result = _invoke(root, "dedupe", input="b\n")

    assert result.exit_code == 0, result.output
    assert "removed 0; kept both of 1 pair(s)" in result.stdout
    with Library(root) as after:
        assert after.db.count() == 2


def test_many_documents_are_read_across_processes_with_the_same_result(
    library: Library, monkeypatch
) -> None:
    """The pool is an optimisation; what it reads must match reading in place."""
    papers = [
        _filed(library, f"{i:012d}", _prose(50 + i, 200), f"Paper {i}") for i in range(4)
    ]
    broken = Paper(file_id="b" * 12, content_hash="sha-broken", store_name="broken")
    library.document_dir(broken).mkdir(parents=True)
    (library.document_dir(broken) / "doc.pdf").write_bytes(b"not a pdf at all")
    broken.document_name = "doc.pdf"
    papers.append(broken)

    in_place = dupes.take_fingerprints(papers, library.store_path, lambda h: "")
    monkeypatch.setattr(dupes, "POOL_FROM", 2)
    pooled = dupes.take_fingerprints(papers, library.store_path, lambda h: "")

    assert sorted(pooled.taken) == sorted(in_place.taken)
    assert len(pooled.taken) == 5 and pooled.empty == 1, "a broken file is recorded empty"


def test_moving_notes_never_lands_on_a_note_already_there(library: Library) -> None:
    from sortyourpaperya.cli import _move_notes

    keep = _filed(library, "aaaaaaaaaaaa", _prose(60), "Keep")
    drop = _filed(library, "bbbbbbbbbbbb", _prose(61), "Drop")
    folder = library.document_dir(keep)
    (folder / "notes.md").write_text("mine", encoding="utf-8")
    # Left by an earlier dedupe into the same copy, or one stopped part-way.
    (folder / "notes-from-bbbbbbbbbbbb.md").write_text("earlier", encoding="utf-8")
    (library.document_dir(drop) / "notes.md").write_text("theirs", encoding="utf-8")

    (landing,) = _move_notes(library, drop, keep)

    assert (folder / "notes-from-bbbbbbbbbbbb.md").read_text() == "earlier"
    assert landing.read_text() == "theirs"
    assert landing.name == "notes-from-bbbbbbbbbbbb-2.md"


def test_dedupe_skips_a_pair_whose_copy_was_removed_meanwhile(
    library: Library, monkeypatch
) -> None:
    from sortyourpaperya import cli

    text = _prose(62)
    keep = _filed(library, "aaaaaaaaaaaa", text, "Keep")
    _filed(library, "bbbbbbbbbbbb", text + " stamp", "Drop")
    (library.document_dir(keep) / "notes.md").write_text("mine", encoding="utf-8")
    root = library.root
    library.close()
    monkeypatch.setattr(cli, "_interactive", lambda: True)

    def prompt(*args, **kwargs):
        # Another shell removes the copy while the question is on screen.
        with Library(root) as other:
            other.remove("bbbbbbbbbbbb")
        return "1"

    monkeypatch.setattr(cli.typer, "prompt", prompt)

    result = _invoke(root, "dedupe")

    assert result.exit_code == 0, result.output
    assert "no longer in the library; skipped" in result.stdout
    assert "removed 0" in result.stdout
    with Library(root) as after:
        assert after.db.get("aaaaaaaaaaaa") is not None


def test_a_worker_that_dies_leaves_its_files_to_try_again(library: Library, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    papers = [_filed(library, f"{i:012d}", _prose(70 + i, 200), f"P{i}") for i in range(3)]

    def dies(path):
        raise RuntimeError("worker killed")

    monkeypatch.setattr(dupes, "POOL_FROM", 2)
    monkeypatch.setattr(dupes, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(dupes, "_read_one", dies)

    result = dupes.take_fingerprints(papers, library.store_path, lambda h: "")

    assert result.taken == []
    assert len(result.skipped) == 3 and all("RuntimeError" in why for _, why in result.skipped)


def test_fingerprints_taken_before_an_interruption_are_saved(library: Library, monkeypatch) -> None:
    import pytest

    papers = [_filed(library, f"{i:012d}", _prose(80 + i, 200), f"P{i}") for i in range(5)]
    real = dupes._read_all

    def interrupted(present, store_path):
        for done, item in enumerate(real(present, store_path)):
            if done == 3:
                raise KeyboardInterrupt
            yield item

    monkeypatch.setattr(dupes, "_read_all", interrupted)
    saved: list[list] = []

    with pytest.raises(KeyboardInterrupt):
        dupes.take_fingerprints(
            papers, library.store_path, lambda h: "", save=saved.append, save_every=2
        )

    assert [len(chunk) for chunk in saved] == [2, 1], "every 2, then the rest on the way out"


async def test_ingest_fingerprints_off_the_event_loop(
    settings: Settings, library: Library, monkeypatch
) -> None:
    import threading

    from sortyourpaperya import ingest

    seen: list[int] = []
    real = ingest._fingerprint

    def spy(prepared):
        seen.append(threading.get_ident())
        return real(prepared)

    monkeypatch.setattr(ingest, "_fingerprint", spy)
    write_pdf(settings.input_dir / "one.pdf", _prose(90))

    await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.PREVIEW)

    assert seen and seen[0] != threading.get_ident()


def test_within_finds_the_same_pairs_as_comparing_every_pair() -> None:
    prints = {f"d{i}": dupes.shingles(_prose(100 + i % 3, 400) + f" copy {i}") for i in range(9)}

    fast = {(a, b) for a, b, _ in dupes.within(prints, 0.8)}
    keys = list(prints)
    slow = {
        (a, b)
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
        if dupes.overlap(len(set(prints[a]) & set(prints[b])), len(prints[a]), len(prints[b]))
        >= 0.8
    }

    assert fast == slow and len(fast) == 9, "three groups of three"


async def test_ingest_compares_the_pass_off_the_event_loop(
    settings: Settings, library: Library, monkeypatch
) -> None:
    import threading

    from sortyourpaperya import ingest

    seen: list[int] = []
    real = ingest._within_pass

    def spy(*args):
        seen.append(threading.get_ident())
        return real(*args)

    monkeypatch.setattr(ingest, "_within_pass", spy)
    write_pdf(settings.input_dir / "one.pdf", _prose(110))

    await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.PREVIEW)

    assert seen and seen[0] != threading.get_ident()


def test_stopping_early_drops_the_files_still_queued(library: Library, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    shutdowns: list[dict] = []

    class Pool(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdowns.append({"wait": wait, "cancel_futures": cancel_futures})
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    papers = [_filed(library, f"{i:012d}", _prose(120 + i, 100), f"P{i}") for i in range(4)]
    monkeypatch.setattr(dupes, "POOL_FROM", 2)
    monkeypatch.setattr(dupes, "ProcessPoolExecutor", Pool)

    reading = dupes._read_all(papers, library.store_path)
    next(reading)
    reading.close()
    list(dupes._read_all(papers, library.store_path))

    assert shutdowns == [
        {"wait": False, "cancel_futures": True},
        {"wait": True, "cancel_futures": False},
    ]


def test_a_failed_save_is_not_retried_over_its_own_error(library: Library) -> None:
    import pytest

    papers = [_filed(library, f"{i:012d}", _prose(130 + i, 200), f"P{i}") for i in range(3)]
    calls: list[int] = []

    def save(taken):
        calls.append(len(taken))
        raise TimeoutError(f"lock held (call {len(calls)})")

    with pytest.raises(TimeoutError, match="call 1"):
        dupes.take_fingerprints(papers, library.store_path, lambda h: "", save=save, save_every=1)

    assert calls == [1]


def test_scan_text_is_asked_for_one_scan_at_a_time(library: Library, monkeypatch) -> None:
    text = _prose(140)
    scan = _filed(library, "aaaaaaaaaaaa", text, "Scan")
    _filed(library, "bbbbbbbbbbbb", _prose(141), "Text layer")
    monkeypatch.setattr(dupes, "fingerprint_file", lambda path: None if "aaaa" in str(path) else [1] * 30)
    asked: list[str] = []

    def banked(content_hash: str) -> str:
        asked.append(content_hash)
        return text

    result = dupes.take_fingerprints(
        library.db.all_papers(), library.store_path, banked
    )

    assert asked == [scan.content_hash]
    assert dict(result.taken)[scan.content_hash] == dupes.shingles(text)


async def test_a_failed_fingerprint_write_still_links_what_was_filed(
    settings: Settings, library: Library, monkeypatch
) -> None:
    import duckdb

    def fails(*args, **kwargs):
        raise duckdb.IOException("disk full")

    monkeypatch.setattr(library.db, "replace_fingerprints", fails)
    write_pdf(settings.input_dir / "one.pdf", _prose(150))

    report = await ingest_folder(settings, FakeLlmClient(), library, mode=FilingMode.MOVE)

    (filed,) = report.filed
    assert library.db.get(filed.file_id) is not None
    assert filed.link_path.is_symlink(), "phase 7 ran"


def test_dedupe_points_citations_of_the_dropped_copy_at_the_kept_one(
    library: Library, monkeypatch
) -> None:
    from sortyourpaperya import bib as bibs
    from sortyourpaperya import cli

    text = _prose(160)
    keep = _filed(library, "aaaaaaaaaaaa", text, "Keep")
    drop = _filed(library, "bbbbbbbbbbbb", text + " stamp", "Drop")
    one = bibs.create(library.root, "thesis")
    one.add(bibs.source_from_paper(drop, {}))
    one.save()
    both = bibs.create(library.root, "review")
    both.add(bibs.source_from_paper(keep, {}))
    both.add(bibs.source_from_paper(drop, {}))
    both.save()
    root = library.root
    library.close()
    monkeypatch.setattr(cli, "_interactive", lambda: True)

    result = _invoke(root, "dedupe", input="1\n")

    assert result.exit_code == 0, result.output
    cited = bibs.citations(root)
    assert "bbbbbbbbbbbb" not in cited
    assert {c.bib_slug for c in cited["aaaaaaaaaaaa"]} == {"thesis", "review"}
    review = next(b for b in bibs.all_bibs(root) if b.slug == "review")
    assert len(review.sources) == 2, "the dropped copy's key stays, as a hand entry"

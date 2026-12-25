"""Command line entry points for `sortyourpaperya`."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Sequence

import typer

from . import bib as bibs
from . import notes
from .bib import BibError, Bibliography
from .budget import Budget
from .client import to_read as _reading
from .client import to_write as _writing
from .config import (
    becomes_the_spender,
    KEYRING_SERVICE,
    forget_api_key,
    key_from_keychain,
    store_api_key,
    MAX_STEERING_CATEGORIES,
    DEFAULT_LABEL_CACHE_DAYS,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    ConfigError,
    env_float,
    env_int,
    resolve_api_key,
    resolve_settings,
)
from . import extract
from .db import SORTS, Paper
from .extract import ExtractionError
from .ingest import ingest_folder
import os
import contextlib
import shutil
import sys
import subprocess

from .library import FilingMode, Library, LibraryError
from .llm import LazyOpenAiClient, LlmError, OpenAiClient
from . import dupes, protocol, recategorize, semantic, waiting
from .naming import split_category
from .registry import RegistryError, WatchEntry, load_registry, registry_path
from .sharing import NAMES, Network
from .watch import watch as watch_loop
from .watchlock import WatchConflict

app = typer.Typer(
    help="sortyourpaperya: LLM ingest and folder watcher.",
    # A bare `sortyourpaperya` is someone asking what this does, so answer that rather
    # than an error saying a command is missing without naming one.
    no_args_is_help=True,
)


# Kept small enough that the whole history stays cheap to keep and to read:
# four files of 2MB is roughly a fortnight of a busy watcher.
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 3

_SERVICE_SCRIPT = Path(__file__).parents[2] / "scripts" / "sortyourpaperya-service"


@app.callback()
def _configure(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Set up logging for whichever command follows.

    Lines carry a timestamp because the watcher's log is read long after the
    fact, and an untimed line cannot say whether it is from this run or the one
    that crashed an hour ago — which is exactly the question a restart loop
    raises.

    With `SORTYOURPAPERYA_LOG_FILE` set — which is how the service runs — the log goes to
    that file through a rotating handler instead of to stderr, so a watcher left
    running for months cannot fill the disk. Instead of, not as well as: under
    launchd stderr is itself redirected to a file that nothing rotates, and
    writing every line to both would leave the unbounded copy growing exactly as
    before. What still reaches stderr is what logging never sees — a traceback
    from a crash — which is the one thing worth keeping unrotated.

    Only the service sets it. A rotating handler is safe for a single writer,
    and two processes rotating one file can lose each other's lines.
    """
    log_file = (os.environ.get("SORTYOURPAPERYA_LOG_FILE") or "").strip()
    if log_file:
        path = Path(log_file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers: list[logging.Handler] = [
            RotatingFileHandler(
                path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT
            )
        ]
    else:
        handlers = [logging.StreamHandler()]

    # Everything gets a handler, but only this package's own lines are turned
    # up to INFO. The HTTP client underneath logs a line per request at INFO,
    # which says nothing this tool does not already report and which lands in
    # the middle of `sortyourpaperya retag`'s prompt while it waits for an answer.
    #
    # Quieting the root and raising ours, rather than naming the loggers to
    # silence: the OpenAI SDK vendors its HTTP client, so that logger is called
    # `httpx2` today and whatever the next release vendors tomorrow. A rule
    # about our own name cannot go stale that way. Third-party warnings and
    # errors still come through, which is the half worth reading.
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.getLogger(__package__).setLevel(
        logging.DEBUG if verbose else logging.INFO
    )

    # pypdf logs a line per oddity it *recovered from* -- "Ignoring wrong
    # pointing object 6 0", sixteen of them for one lightly malformed file. Its
    # own documentation says that channel means "an issue was handled by
    # pypdf", so by the time we see one the read has already succeeded; a read
    # that genuinely fails raises, and `extract` reports that with the message.
    # So the line is never the thing to act on, and there are enough of them to
    # scroll a `retag` prompt off the screen and to corrupt the `pick` display
    # mid-draw. Errors still come through, and `-v` brings all of it back.
    logging.getLogger("pypdf").setLevel(
        logging.DEBUG if verbose else logging.ERROR
    )


@app.command()
def ingest(
    input_dir: Path = typer.Option(
        None, "--input", "-i", help="Folder of PDFs, or one PDF."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    recursive: bool = typer.Option(None, "--recursive", "-r"),
    page_cutoff: int = typer.Option(None, "--page-cutoff", "-p"),
    batch_size: int = typer.Option(None, "--batch-size"),
    model: str = typer.Option(None, "--model", "-m"),
    mode: FilingMode = typer.Option(
        FilingMode.PREVIEW.value,
        "--mode",
        help="preview (default), copy to leave the source in place, or move.",
    ),
    max_file_size_mb: int = typer.Option(
        None,
        "--max-file-size-mb",
        min=0,
        help="Skip PDFs larger than this; 0 for no limit. "
        f"Default SYP_MAX_FILE_SIZE_MB, else {DEFAULT_MAX_FILE_SIZE_MB}.",
    ),
) -> None:
    """Read every not-yet-known document and file it into the library.

    `--input` takes a folder or a single PDF, so one document can be filed
    without putting it in a folder of its own first, and without the rest of the
    folder it happens to sit in coming along with it.
    """
    _check_input(input_dir)
    # The watcher owns the stored key and the write connection, so when one is
    # running the filing is its job. That is also what makes `sypy login` mean
    # what it says: the key it stores is spent here, by the service, whoever
    # typed the command.
    from . import client as _client

    root = _resolved_library(library_dir)
    if root is not None and _client.serving(root):
        report = _ingest_via_watcher(
            _client, root, input_dir, mode, model, max_file_size_mb
        )
        _report_ingest(report, mode)
        return

    settings, client = _build(
        input_dir, library_dir, recursive, page_cutoff, batch_size, model,
        max_file_size_mb=max_file_size_mb,
    )
    with Library(settings.output_dir) as library:
        report = asyncio.run(ingest_folder(settings, client, library, mode=mode))
        _report_ingest(report, mode)

    if report.failed:
        raise typer.Exit(code=1)


def _ingest_via_watcher(
    client_mod, root: Path, input_dir: Path | None, mode, model, max_file_size_mb=None
):
    """Have the watcher file the folder, printing what it files as it goes.

    The pass runs there, so its per-document lines arrive as events rather than
    all at once when it finishes -- a folder of fifty takes a while, and silence
    for the whole of it reads as a hang.
    """
    if input_dir is None:
        # Without one, `ingest` files the current directory. That was a local
        # mistake when the key had to be in this shell; handing an unnamed
        # directory to the watcher makes it a spend on the service's key from
        # wherever the command happened to be typed. Say what to file.
        raise typer.BadParameter(
            "name what to file with --input when a watcher is running; "
            "it is the watcher that spends, so the folder is not assumed"
        )
    _check_input(input_dir)
    from . import protocol

    # Decoded like every other result that crosses the socket. Without this the
    # report arrives as the dict `protocol.dump` made of it, and the reporting
    # below dies on `.processed` -- after the pass has already run and been paid
    # for, which is the worst possible moment to fall over.
    return protocol.load(client_mod.call(
        root,
        "ingest",
        {
            "input_dir": str(input_dir),
            "mode": mode.value,
            "model": model,
            "max_file_size_mb": max_file_size_mb,
        },
        on_event=lambda frame: typer.echo(
            f"  {frame.get('event')}: {frame.get('input', '')}".rstrip(": ")
        ),
    ))


def _report_ingest(report, mode) -> None:
    """What a pass did, for a person reading it."""
    verb = "filed" if mode.writes else "would file"
    typer.echo(
        f"{verb} {report.processed} document(s); "
        f"{report.skipped_already_known} already known; "
        f"{len(report.skipped_oversized)} oversized; {len(report.failed)} failed"
    )
    if report.rescan and report.rescan.changed:
        typer.echo(
            f"  ({len(report.rescan.changed)} stored file(s) changed on disk; "
            "hashes refreshed)"
        )
    for filing in report.filed or report.planned:
        typer.echo(f"  {filing.describe()}")
    for path, reason in report.failed:
        typer.echo(f"  ! {path.name}: {reason}", err=True)
    for resemblance in report.similar:
        typer.echo(f"  ~ {resemblance.describe()}")
    if report.similar and mode.writes:
        typer.echo("  `sypy dedupe` walks through what overlaps and removes the copy you do not keep")
    if not mode.writes and report.planned:
        typer.echo("\nnothing was written; re-run with --mode copy or --mode move")


def _check_input(path: Path | None) -> None:
    """Refuse an `--input` that offers no documents, saying which way it is wrong.

    `discover_pdfs` answers a path that is neither a folder nor a PDF with an
    empty list, deliberately: it runs on every pass of a long-lived watcher, and
    a folder deleted underneath one must not take the service down. But the same
    silence answers a typo with "filed 0 document(s)", which reads as "nothing
    new here" — so a path typed by hand is checked here, where it was typed.
    """
    if path is None:
        return
    expanded = path.expanduser()
    if expanded.is_dir():
        return
    if expanded.is_file():
        if expanded.suffix.lower() == ".pdf":
            return
        typer.echo(
            f"error: --input {path} is a {expanded.suffix or 'suffixless'} file; "
            "this files PDFs. Name the folder to file what is in it.",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(f"error: --input {path} is not a folder or a PDF", err=True)
    raise typer.Exit(code=2)


@app.command()
def watch(
    name: str = typer.Argument(
        None, help="A watch declared in the registry. Omit to use the default."
    ),
    input_dir: Path = typer.Option(None, "--input", "-i", help="Folder to watch."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    recursive: bool = typer.Option(None, "--recursive", "-r"),
    page_cutoff: int = typer.Option(None, "--page-cutoff", "-p"),
    batch_size: int = typer.Option(None, "--batch-size"),
    model: str = typer.Option(None, "--model", "-m"),
    mode: FilingMode = typer.Option(
        FilingMode.PREVIEW.value,
        "--mode",
        help="preview (default), copy to leave the source in place, or move.",
    ),
) -> None:
    """File new documents into the library whenever they settle in the input folder."""
    entry = _watch_entry(name) if (name or not input_dir) else None
    if entry is not None:
        input_dir = input_dir or entry.input_dir
        library_dir = library_dir or entry.library_dir
        if mode is FilingMode.PREVIEW:
            mode = entry.mode
    elif name:
        typer.echo(f"error: no watch named {name!r}", err=True)
        raise typer.Exit(code=2)

    # This process is the service, so it is the one `sypy login` stored a key
    # for -- declared before the client is built, which is where the key is
    # resolved. A command run by hand never reaches this line, which is the
    # whole point: the stored key is the watcher's to spend.
    becomes_the_spender()
    # The key is resolved by the first pass that needs it, not here. A watcher
    # that cannot spend can still start, hold the write lock, and serve the
    # socket -- which is what the other commands need from it -- so `sypy login`
    # no longer has to happen before the service starts.
    settings = _build_settings(
        input_dir, library_dir, recursive, page_cutoff, batch_size, model
    )
    client = LazyOpenAiClient(
        settings.model,
        budget=Budget(),
        max_retries=env_int("SYP_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES),
        timeout_seconds=env_float("SYP_LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS),
    )
    try:
        with Library(settings.output_dir) as library:
            asyncio.run(
                watch_loop(
                    settings,
                    client,
                    library,
                    mode=mode,
                    embedder=semantic.LazyOpenAiEmbedder(),
                )
            )
    except WatchConflict as err:
        typer.echo(f"error: {err}", err=True)
        typer.echo(
            "  two watchers sharing a folder file the same document twice; "
            "stop the other one first.",
            err=True,
        )
        raise typer.Exit(code=2) from err
    except KeyboardInterrupt:
        typer.echo("stopped")


@app.command()
def tree(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Rebuild the symlink tree from the database."""
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        linked = library.rebuild_tree()
        typer.echo(f"linked {linked} document(s) under {library.tree_dir}")
        for paper in library.missing_files():
            typer.echo(
                f"  ! {paper.file_id}: {paper.store_name} is missing from the store",
                err=True,
            )
        litter = library.tree_litter()
        if litter:
            typer.echo(
                f"\n  {len(litter)} file(s) live in the tree, which is rebuilt and "
                "is not backed up with the library:",
                err=True,
            )
            for path in litter:
                typer.echo(f"    {path.relative_to(library.tree_dir)}", err=True)
            typer.echo(
                "  move them into the document's folder "
                "(`sortyourpaperya note <id>` opens one) to keep them.",
                err=True,
            )


def _resolve(library: Library, needle: str) -> Paper:
    """The document a command should act on, named by id or by words.

    Nobody remembers `78c64b3b8ef6`. `sortyourpaperya retag kahn` should be enough, and the
    search behind `sortyourpaperya find` already matches ids, titles, authors, keywords,
    tags, and years — so this is that search with a single answer required.

    An exact id wins outright and is never searched for, so a document can
    always be named unambiguously even when its id happens to read like a word
    in another document's title.
    """
    exact = library.db.get(needle)
    if exact is not None:
        return exact

    matches = library.db.search(needle)
    if not matches:
        typer.echo(f"error: nothing in the library matches {needle!r}", err=True)
        raise typer.Exit(code=1)
    if len(matches) == 1:
        found = matches[0]
        # To stderr: `sortyourpaperya note <id> --path` is composed as `$(...)`, and a
        # second line on stdout would land in the path.
        typer.echo(f"{found.file_id}  {_label(found)}", err=True)
        return found
    return _choose(matches, needle)


def _label(paper: Paper) -> str:
    return paper.title or paper.original_name or paper.store_name


def _choose(matches: list[Paper], needle: str) -> Paper:
    """Pick one of several matches, through fzf when it can be used."""
    if _fzf_available():
        chosen = _pick_with_fzf(matches, needle)
        if chosen is None:
            typer.echo("nothing chosen", err=True)
            raise typer.Exit(code=0)  # backing out is a decision, not an error
        return chosen

    typer.echo(f"error: {needle!r} matches {len(matches)} documents:", err=True)
    for paper in matches:
        tags = " / ".join(paper.tags) or "-"
        typer.echo(f"  {paper.file_id}  {tags:<40}  {_label(paper)}", err=True)
    typer.echo("\nadd a word to narrow it, or name one by its id.", err=True)
    raise typer.Exit(code=2)


def _fzf_available() -> bool:
    """Whether a picker can be shown at all.

    Both halves are needed: fzf draws its interface on the terminal, so with no
    terminal to draw on — cron, a pipeline, a test — there is nothing to pick
    with and the caller falls back to printing the matches.
    """
    if shutil.which("fzf") is None:
        return False
    try:
        with open("/dev/tty"):
            return True
    except OSError:
        return False


def _pick_with_fzf(matches: list[Paper], needle: str) -> Paper | None:
    """Show the matches in fzf and return the one chosen, or None.

    The id leads each line so the choice can be read back from it, and
    `--with-nth` keeps it out of what is displayed and searched. Only stdout is
    captured: fzf paints its interface on the terminal it opens itself, and
    capturing stderr as well would swallow it.
    """
    lines = "\n".join(
        f"{paper.file_id}\t{' / '.join(paper.tags) or '-'}\t{_label(paper)}"
        for paper in matches
    )
    try:
        result = subprocess.run(
            [
                "fzf",
                "--prompt", f"{needle}> ",
                "--delimiter", "\t",
                "--with-nth", "2..",
                "--height", "40%",
                "--reverse",
            ],
            input=lines,
            stdout=subprocess.PIPE,
            text=True,
        )
    except OSError as err:  # fzf vanished between the check and the call
        typer.echo(f"error: could not run fzf: {err}", err=True)
        raise typer.Exit(code=1) from err

    # 0 chose something; 130 is an interrupt, 1 no match, and both mean no.
    if result.returncode != 0 or not result.stdout.strip():
        return None
    chosen = result.stdout.split("\t", 1)[0].strip()
    return next((paper for paper in matches if paper.file_id == chosen), None)


@app.command()
def retag(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    category: str = typer.Argument(
        None,
        help="Where you think it goes, e.g. 'AI/Transformers'. The model is "
        "asked, taking this as your suggestion. Omit to let it choose freely.",
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    model: str = typer.Option(None, "--model", "-m"),
    exact: bool = typer.Option(
        False, "--exact", help="Write the category as typed, without asking the model."
    ),
) -> None:
    """Give a document new tags, renaming its folder and moving its link.

    A category you type is a *suggestion*, not the answer: the model is asked
    where the document belongs and told what you proposed, so it can deepen the
    path or return the one the library already uses for that. That is what stops
    a re-tag opening `Systems/Database Systems` beside the `Systems/Databases`
    already there — you know roughly where the document goes, and the model is
    the one that has read every path in use.

    Nothing is written until you accept. Each round you may say what the model
    is missing, and it answers again knowing it.

    `--exact` writes what you typed and asks nothing. It costs no request and
    opens no prompt, so it is the form a script or an agent can use, and the one
    that still works with no key, no network, or a spent budget.
    """
    if exact and category is None:
        typer.echo("error: --exact needs the category to write", err=True)
        raise typer.Exit(code=2)

    if not exact:
        _retag_by_asking(file_id, library_dir, model, suggested=category or "")
        return

    settings = _settings(None, library_dir)
    tags = split_category(category)
    if not tags:
        typer.echo(f"error: {category!r} has no usable tags", err=True)
        raise typer.Exit(code=2)

    with _writing(settings.output_dir) as library:
        _apply_retag(library, _resolve(library, file_id).file_id, tags)


def _apply_retag(
    library: Library, file_id: str, tags: list[str], keywords: list[str] | None = None
) -> None:
    try:
        paper = library.retag(file_id, tags, keywords)
    except Exception as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err
    typer.echo(f"{paper.store_name}  [{' / '.join(paper.tags)}]")


def _retag_by_asking(
    file_id: str,
    library_dir: Path | None,
    model: str | None,
    *,
    suggested: str = "",
) -> None:
    """Ask the model where a document belongs, until the answer is accepted.

    `suggested` is the path the person typed, if they typed one. It rides every
    round rather than only the first: a re-ask that forgot it would wander off
    the thing they asked about by the second answer.

    Every suggestion is one request, so the loop is deliberately hand-driven:
    nothing is asked for, and nothing is spent, without someone saying so.

    The database is let go before the first request. What follows waits on a
    person and can go around any number of times, and holding the write lock
    across that would stop the watcher, which waits 30 seconds and then fails.
    """
    settings, client = _build(None, library_dir, None, None, None, model)

    with _writing(settings.output_dir) as library:
        paper = _resolve(library, file_id)
        store_path = library.store_path(paper)
        steering = library.existing_categories(MAX_STEERING_CATEGORIES)
        library.release()

        label = paper.title or paper.original_name or paper.store_name
        typer.echo(f"{paper.file_id}  {label}")
        typer.echo(f"  now:        {' / '.join(paper.tags) or '-'}")

        rejected: list[str] = []
        # What the person last said about this document. The latest replaces
        # the one before it rather than piling up: someone correcting their own
        # steer — "no, the hardware side" — means the newer sentence, and two
        # contradictory instructions in one prompt are worth less than either.
        guidance = ""
        while True:
            try:
                # Said while it is happening, not after: a request takes
                # seconds, and a terminal that has not moved for seconds is
                # indistinguishable from one that has hung. To stderr, and
                # rubbed out afterwards, so nothing here reaches a caller
                # reading stdout.
                suggestion = waiting.wait_for(
                    lambda: asyncio.run(
                        recategorize.suggest(
                            client,
                            paper,
                            store_path,
                            page_cutoff=settings.page_cutoff,
                            existing_categories=steering,
                            rejected=rejected,
                            guidance=guidance,
                            suggested=suggested,
                        )
                    ),
                    _ticking("asking the model"),
                )
            except LlmError as err:
                _done_ticking()
                typer.echo(f"error: {err}", err=True)
                raise typer.Exit(code=1) from err

            _done_ticking()
            tags = split_category(suggestion.category)
            if not tags:
                typer.echo(
                    f"  the model returned {suggestion.category!r}, which is not a "
                    "usable path; asking again",
                    err=True,
                )
                rejected.append(suggestion.category)
                continue

            typer.echo(
                f"\nsuggestion {len(rejected) + 1}: {' / '.join(tags)}"
            )
            if suggestion.keywords:
                typer.echo(f"  keywords:   {', '.join(suggestion.keywords)}")
            if suggested:
                # Named alongside the answer it produced, so a suggestion that
                # ignored what you proposed is visibly that rather than a
                # mystery -- including when the model deepened it, which is the
                # answer worth reading twice.
                typer.echo(f"  proposed:   {suggested}")
            if guidance:
                typer.echo(f"  asked for:  {guidance}")

            choice, direction = _ask_what_to_do()
            if choice == "accept":
                with _writing(settings.output_dir) as writable:
                    _apply_retag(
                        writable, paper.file_id, tags, suggestion.keywords or None
                    )
                return
            if choice == "cancel":
                typer.echo("nothing changed")
                return
            if direction:
                guidance = direction
            rejected.append(suggestion.category)


def _ticking(what: str):
    """A one-line clock on stderr, rubbed out when the wait ends.

    Only when there is a terminal to draw on. Redrawn in place with a carriage
    return, which is why it must not go to stdout: a caller reading `retag`'s
    output should not have to strip a progress line out of it, and a log file
    should not collect one line per tick.
    """
    if not sys.stderr.isatty():
        return lambda _seconds: None

    width = {"n": 0}

    def tick(seconds: float) -> None:
        text = f"{what}  {waiting.elapsed(seconds)}"
        # Pad to whatever the longest line so far was, so a shorter one does
        # not leave the tail of a longer one behind it.
        width["n"] = max(width["n"], len(text))
        sys.stderr.write("\r" + text.ljust(width["n"]))
        sys.stderr.flush()

    return tick


def _done_ticking() -> None:
    """Clear the clock's line, so what is printed next starts clean."""
    if sys.stderr.isatty():
        sys.stderr.write("\r\033[2K")
        sys.stderr.flush()


def _ask_what_to_do() -> tuple[str, str]:
    """Accept, say what the model is missing, ask again, or cancel.

    Returns the choice and, when one was given, the direction to ask under.
    Steering is read here rather than by the caller because an empty answer is
    not a decision: the menu comes back, and no request has been spent.
    """
    while True:
        answer = _prompt("[a]ccept, [s]teer, [r]egenerate, [c]ancel", default="a")
        first = answer.strip()[:1].lower()
        if first == "a":
            return "accept", ""
        if first == "r":
            return "regenerate", ""
        if first == "c":
            return "cancel", ""
        if first == "s":
            # A steer is a re-ask that carries a sentence, so the caller has
            # nothing extra to handle: it regenerates either way.
            direction = _prompt(
                "  what is it about, or where should it go?", default=""
            ).strip()
            if direction:
                return "regenerate", direction
            continue
        typer.echo("  please answer a, s, r, or c", err=True)


def _prompt(text: str, default: str = "") -> str:
    """Ask a question, treating an end of input as a cancel rather than a crash.

    Running this with no one at the keyboard — from cron, or with stdin closed
    — stops cleanly instead of failing with a traceback.
    """
    try:
        return typer.prompt(text, default=default)
    except (typer.Abort, EOFError):
        # Typer vendors click, so its re-export is the one public name for
        # the exception a closed stdin raises.
        typer.echo("\ncancelled; nothing changed")
        raise typer.Exit(code=0) from None


@app.command("read")
def read_document(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    pages: str = typer.Option(
        None, "--pages", help="Which pages, e.g. '3', '4-9', or '10-'. Default: all of them."
    ),
    search: str = typer.Option(
        None, "--search", metavar="WORDS", help="Print which pages say this, and how, instead."
    ),
    bookmarks: bool = typer.Option(
        False, "--bookmarks", help="Print the PDF's table of contents instead."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Print a filed document's text.

    The text goes to stdout and nothing else does, so `sortyourpaperya read <id>
    | grep` and `$(sortyourpaperya read <id>)` both work. What was read — which
    pages, out of how many — goes to stderr, because a document is long and a
    reader who got pages 1 to 5 of 300 should not have to notice on their own.

    A `--pages` range is how you read a book without reading a book. It is
    clipped to the document rather than refused, so `--pages 10-` is the rest of
    it however long it turns out to be.

    Layout is kept as the page has it. That is the difference between this and
    what ingest reads: a request pays by the character and wants one line, where
    a reader wants the lines the document has.

    In a long one, `--bookmarks` says what is where, and `--search` where a
    thing is said: the words as they are written, on every page that has them.

    A scanned document has no text to extract. Where the model has already read
    its pages — which ingest pays for once and banks — that reading is printed
    instead, and stderr says so: it is the document's own words in the one case
    and a model's reading of a picture in the other, and nothing downstream can
    tell them apart afterwards.
    """
    first, last = _pages(pages)
    if pages and (search is not None or bookmarks):
        typer.echo("error: --search and --bookmarks are of the whole document, not --pages", err=True)
        raise typer.Exit(code=2)
    settings = _settings(None, library_dir)
    with _reading(settings.output_dir) as library:
        paper = _resolve(library, file_id)
        path = library.store_path(paper)
        if not path.is_file():
            typer.echo(
                f"error: {paper.store_name} is missing from the store", err=True
            )
            raise typer.Exit(code=1)
        if search is not None or bookmarks:
            library.close()  # a book can take a while
            _look_inside(path, search)
            return
        try:
            document = extract.read_document(path, first, last)
        except ExtractionError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err

        if document.has_text_layer:
            text = document.text
            notice = f"{_read_range(document)} of {document.total_pages}"
        else:
            banked = library.db.model_answers(
                [paper.content_hash], max_age_ms=None
            ).get(paper.content_hash)
            text = (banked.page_text or "").strip() if banked else ""
            # Deliberately not a page range. The banked text is one answer
            # covering the pages ingest looked at, not a page each, so there is
            # no page 3 of it to hand back and claiming otherwise would invite
            # a quote attributed to a page nobody read.
            covered = paper.pages_read or 0
            notice = (
                "no text layer; a model's reading of its first "
                f"{covered} page(s)" if covered else
                "no text layer; a model's reading of its pages"
            )
            if pages:
                typer.echo(
                    f"  --pages {pages} does not apply to a model's reading", err=True
                )

    if not text:
        typer.echo(
            f"error: {paper.file_id} has no text layer, and nothing has read its "
            "pages. `sortyourpaperya ingest` reads a scan, and costs a request.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(text)
    typer.echo(notice, err=True)


def _look_inside(path: Path, words: str | None) -> None:
    from . import inside

    try:
        if words is not None:
            typer.echo(inside.search(path, words))
            return
        marks = inside.outline(inside.bookmarks(path))
    except ExtractionError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err
    if not marks:
        typer.echo("error: the PDF has no bookmarks; --search finds words in it", err=True)
        raise typer.Exit(code=1)
    typer.echo(marks)


def _read_range(document: "extract.DocumentText") -> str:
    last = document.first_page + len(document.pages) - 1
    if len(document.pages) == 1:
        return f"page {document.first_page}"
    return f"pages {document.first_page}-{last}"


def _pages(text: str | None) -> tuple[int, int | None]:
    """A `--pages` range as first and last, where last may be open.

    Refused at the CLI, where the input arrives, so a typo is a usage error
    naming the option rather than something surfacing from inside pypdf.
    """
    if not text:
        return 1, None
    first, dash, last = text.strip().partition("-")
    try:
        start = int(first)
        end = None if (dash and not last.strip()) else int(last or first)
    except ValueError:
        typer.echo(
            f"error: --pages takes '3', '4-9', or '10-', not {text!r}", err=True
        )
        raise typer.Exit(code=2) from None
    if start < 1 or (end is not None and end < start):
        typer.echo(f"error: --pages {text!r} names no pages", err=True)
        raise typer.Exit(code=2)
    return start, end


@app.command()
def reader(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    port: int = typer.Option(0, "--port", help="Port to serve on. Default: any free one."),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Print the address instead of opening it."
    ),
    foreground: bool = typer.Option(
        False, "--foreground", "-f", help="Serve from this terminal until ctrl-c."
    ),
    until_closed: bool = typer.Option(False, "--until-closed", hidden=True),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Open a document in the browser, to select passages an agent can see.

    What is selected there is what `sypy selection` prints, so an agent working
    anywhere on this machine can be asked about "this passage": through the
    `syp-selection` skill, or the tools `sypy mcp` serves.

    Serves on this machine only, in the background: this returns as soon as the
    page is up, and the server quits a few seconds after the page is closed, or
    after two minutes if it is never opened. `--foreground` holds the terminal
    and serves until ctrl-c instead, whatever happens to the page.
    """
    import threading
    import webbrowser

    import duckdb
    import uvicorn

    from .reader import Reader, start_in_background

    settings = _settings(None, library_dir)
    try:
        with _reading(settings.output_dir) as library:
            paper = _resolve(library, file_id)
            path = library.store_path(paper)
    except duckdb.IOException as err:
        # Said on one line: from the background, only the reason is passed on.
        why = " ".join(str(err).split())
        if "lock" in why.lower():
            why = "another process is writing to the library; try again when it is done"
        typer.echo(f"error: {why}", err=True)
        raise typer.Exit(code=1) from err
    if not path.is_file():
        typer.echo(f"error: {paper.store_name} is missing from the store", err=True)
        raise typer.Exit(code=1)
    if not foreground:
        options = [
            *(["--port", str(port)] if port else []),
            *(["--no-browser"] if no_browser else []),
        ]
        try:
            typer.echo(start_in_background(paper.file_id, settings.output_dir, *options))
        except RuntimeError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err
        return
    serving = Reader(paper, path)
    listener = _listen(port)
    page = f"http://127.0.0.1:{listener.getsockname()[1]}/"
    address = f"{page}#{serving.token}"

    ends = "quits when the page is closed" if until_closed else "ctrl-c to stop"
    typer.echo(f"{_label(paper)}\n{address}\n{ends}")
    if not no_browser:
        # Beside the server, not before it: a browser named by $BROWSER is waited
        # for until it exits, and it would be waiting for this page.
        opened = f"{page}#once={serving.ticket}"
        threading.Thread(target=webbrowser.open, args=(opened,), daemon=True).start()
    server = uvicorn.Server(
        uvicorn.Config(serving.app(), log_level="warning", timeout_graceful_shutdown=1)
    )
    serving.stopping = lambda: server.should_exit
    if until_closed:
        serving.on_closed = lambda: setattr(server, "should_exit", True)
    with contextlib.suppress(KeyboardInterrupt):
        server.run(sockets=[listener])


@app.command()
def selection(
    save: str = typer.Option(
        None, "--save", metavar="ID", help="Keep an answer, read from stdin, about this selection."
    ),
    question: str = typer.Option(None, "--question", "-q", help="With --save, what was asked."),
    as_json: bool = typer.Option(
        False, "--json", help="Print a record instead of text, for a program to read."
    ),
) -> None:
    """Print the passage selected in `reader`, for an agent to be asked about.

    The latest selection in any open reader, with its page, its document, and
    how long ago it was made. With a document open as a textbook, its bookmarks
    and the page the reader is at come too, whether or not anything is selected.
    Exits 1 when there is neither.

    `--save` files a question and its answer beside the document, in a note
    named for when the reader was opened, and prints where. It takes the id
    printed with the selection, so an answer is kept with what it was about even
    if something else has been selected since.
    """
    from . import selection as selections

    try:
        if save is not None:
            if question is None:
                typer.echo("error: --save needs --question, and the answer on stdin", err=True)
                raise typer.Exit(code=2)
            chosen = selections.find(save)
            typer.echo(selections.save_answer(chosen, question, sys.stdin.read()))
            return
    except selections.SelectionError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    chosen = selections.attended()
    if chosen is None:
        typer.echo(selections.NOTHING, err=True)
        raise typer.Exit(code=1)
    typer.echo(
        json.dumps(dataclasses.asdict(chosen), indent=2)
        if as_json
        else selections.describe(chosen)
    )


@app.command()
def web(
    serve: bool = typer.Option(
        False, "--serve", help="Serve the page from here; what the service runs."
    ),
    port: int = typer.Option(None, "--port", help="Port to serve on, with --serve."),
    share: list[Network] = typer.Option(
        [], "--share", help="With --serve: let devices on this network reach the page. Repeatable."
    ),
    link: bool = typer.Option(
        False, "--link", help="Let another device in: an address that works once, as a QR code too."
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Print an address that works once, instead."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Open the library in the browser: `pick`, as a page.

    The page is served in the background by a service, which
    `sortyourpaperya-service web install` sets up. This opens it, and lets the
    browser in; after that the plain address works in that browser too.

    Only this machine can reach the page, unless it is served with `--share lan`
    or `--share tailscale`. Then `--link` lets in a phone, a tablet, or another
    computer. Over Tailscale all of it is encrypted; over a local network
    nothing is, so share it there only if you trust that network.
    """
    import uvicorn

    from . import webapp

    root = _settings(None, library_dir).output_dir
    if serve:
        port = webapp.DEFAULT_PORT if port is None else port
        networks = tuple(dict.fromkeys(share))
        listener = _listen(port, "0.0.0.0" if networks else "127.0.0.1")
        port = listener.getsockname()[1]
        serving = webapp.WebApp(root, webapp.remember(port, root, networks), networks)
        where = f"http://127.0.0.1:{port}/"
        if networks:
            where += f" (shared with {' and '.join(NAMES[one] for one in networks)})"
        if os.environ.get("SORTYOURPAPERYA_LOG_FILE"):
            # As a service, where what is printed is taken for a crash.
            logging.getLogger(__name__).info("serving %s at %s", root, where)
        else:
            typer.echo(f"{where}\n{root}")
        # Its log goes where ours does: under the service, the rotating file.
        config = uvicorn.Config(
            serving.app(), log_level="warning", log_config=None, timeout_graceful_shutdown=1
        )
        try:
            with contextlib.suppress(KeyboardInterrupt):
                uvicorn.Server(config).run(sockets=[listener])
        finally:
            webapp.forget(port)
        return
    if share:
        typer.echo(
            "error: --share is for the one that serves the page:\n"
            f"  {_SERVICE_SCRIPT} web install {' '.join(f'--share {one.value}' for one in share)}\n"
            "or, until ctrl-c, with --serve",
            err=True,
        )
        raise typer.Exit(code=1)
    page = webapp.links(root) if link else webapp.address(root)
    if page is None:
        others = ", ".join(map(str, webapp.serving()))
        typer.echo(
            f"error: the page that is running shows another library, {others}"
            if others
            else "error: the library page is not running. To have it always there:\n"
            f"  {_SERVICE_SCRIPT} web install\n"
            "or, until ctrl-c: sypy web --serve",
            err=True,
        )
        raise typer.Exit(code=1)
    if link:
        _show_links(page)
        return
    if no_browser:
        typer.echo(page)
        return
    if webapp.open_browser(page):
        typer.echo(f"opened {page.partition('#')[0]}")
    else:
        typer.echo(webapp.NO_BROWSER, err=True)
        typer.echo(page)


def _show_links(links: dict[Network, str | None]) -> None:
    import segno

    if not links:
        typer.echo(
            "error: the page is not shared with any network. To share it:\n"
            f"  {_SERVICE_SCRIPT} web install --share tailscale\n"
            "or --share lan, or both",
            err=True,
        )
        raise typer.Exit(code=1)
    for network, address in links.items():
        if address is None:
            typer.echo(f"{NAMES[network]}: this machine is not on it now", err=True)
            continue
        typer.echo(f"On {NAMES[network]}, once, within 10 minutes:\n{address}")
        if sys.stdout.isatty():
            segno.make(address, micro=False).terminal(compact=True)
    if not any(links.values()):
        raise typer.Exit(code=1)


def _listen(port: int, host: str = "127.0.0.1"):
    """A listening socket, on this machine only unless told, or an error and exit 1."""
    import socket

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((host, port))
        # Before a browser is pointed at it, so the page cannot arrive first.
        listener.listen()
    except (OSError, OverflowError) as err:
        listener.close()
        typer.echo(f"error: cannot serve on port {port}: {err}", err=True)
        raise typer.Exit(code=1) from err
    return listener


@app.command("mcp")
def serve_mcp() -> None:
    """Serve the reader's selection as MCP tools, on stdin and stdout.

    For an agent to start, not a person: `claude mcp add sypy -- sypy mcp`.
    """
    from .mcp_server import server

    server.run("stdio")


@app.command()
def note(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    name: str = typer.Argument(
        None,
        help="Which note. A bare word is markdown, so `reading-log` means "
        "`reading-log.md`. Left out: the document's only note, or `notes.md` "
        "when it has none.",
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    path_only: bool = typer.Option(
        False, "--path", help="Print where the notes are instead of opening them."
    ),
) -> None:
    """Open one of a document's notes, creating it if it does not exist yet.

    A document may keep as many notes as its owner likes — any markdown or JSON
    file in its folder is one — so a name says which. Without one, a document
    with a single note opens that note whatever it is called, and a document
    with none gets `notes.md`. A document with several is ambiguous, so they are
    listed instead of one being picked.

    Notes live in the document's folder in the store, so they are backed up with
    it, follow it when it is re-tagged, and are reachable through the tree.

    `--path` prints the file and stops. A caller that means to write the notes
    itself has no use for an editor, and one inheriting an `$EDITOR` it cannot
    drive would be left holding a terminal open forever.
    """
    settings = _settings(None, library_dir)
    with _reading(settings.output_dir) as library:
        paper = _resolve(library, file_id)
        if not library.document_dir(paper).is_dir():
            typer.echo(f"error: {paper.store_name} is missing from the store", err=True)
            raise typer.Exit(code=1)

        if name:
            try:
                path = library.note_path(paper, name)
            except LibraryError as err:
                typer.echo(f"error: {err}", err=True)
                raise typer.Exit(code=1)
        else:
            existing = library.notes(paper)
            if len(existing) > 1:
                # Picking one would be a guess, and the wrong guess is written
                # into by a caller that asked for "the" notes and got another.
                typer.echo(
                    f"error: {paper.file_id} has several notes. Name one:", err=True
                )
                for entry in existing:
                    typer.echo(f"  {entry.name}", err=True)
                raise typer.Exit(code=1)
            path = existing[0] if existing else library.note_path(paper)

        notes.create(path, _label(paper))

    _open_or_print(path, path_only)


bib_app = typer.Typer(
    help="Bibliographies: what you cite, and the .bib LaTeX reads.",
    no_args_is_help=True,
)
app.add_typer(bib_app, name="bib")


@bib_app.command("init")
def bib_init(
    name: str = typer.Argument(..., help="What the bibliography is called, e.g. 'PhD Thesis'."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    link: bool = typer.Option(
        False, "--link", help="Also link the bibliography's folder into this directory."
    ),
) -> None:
    """Start a new bibliography under the library's `bibs/` folder.

    A library holds as many as its owner writes papers: one per manuscript,
    keeping its own citation keys, so a key disambiguated in one does not
    change under another's feet. The folder is named by the slug of `name`, and its
    `bib.toml` records the name as given.
    """
    settings = _settings(None, library_dir)
    try:
        bibliography = bibs.create(settings.output_dir, name)
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    typer.echo(f"{bibliography.slug}  {bibliography.id}  {bibliography.name}")
    typer.echo(f"  record  {bibliography.record_path}")
    typer.echo(f"  bib     {bibliography.bib_path}")
    if link:
        _link_here(bibliography)


@bib_app.command("list")
def bib_list(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Every bibliography in the library, with its slug, id, and size."""
    settings = _settings(None, library_dir)
    found = bibs.all_bibs(settings.output_dir)
    if as_json:
        typer.echo(
            json.dumps(
                [
                    {
                        "id": entry.id,
                        "slug": entry.slug,
                        "name": entry.name,
                        "sources": len(entry.sources),
                        "path": str(entry.path),
                        "bib": str(entry.bib_path),
                        "created_at": _timestamp(entry.created_at_ms),
                    }
                    for entry in found
                ],
                indent=2,
            )
        )
        return
    if not found:
        typer.echo("no bibliographies yet; `sortyourpaperya bib init <name>` starts one")
        return
    for entry in found:
        typer.echo(
            f"{entry.slug:<24}  {entry.id}  {len(entry.sources):>4} source(s)  {entry.name}"
        )


@bib_app.command("add")
def bib_add(
    lib: str = typer.Option(
        None, "--lib", help="Which bibliography, by slug or id. Asked for if left out."
    ),
    cite: str = typer.Option(
        None,
        "--cite",
        help="The document to cite: its id, or words from it. Asked for if left out.",
    ),
    entry_type: str = typer.Option(
        None, "--type", help="BibTeX entry type. Worked out from the fields if left out."
    ),
    key: str = typer.Option(
        None, "--key", help="Citation key. Built from author, year, and title if left out."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    link: bool = typer.Option(
        False, "--link", help="Also link the bibliography's folder into this directory."
    ),
) -> None:
    """Cite one of the library's documents in one of its bibliographies.

    Either half may be left off and is asked for: which bibliography, and which
    document. The document is named the way every other command names one — an
    id, or words from its title, authors, or keywords.

    Title, authors, and year come from the library; a DOI, a journal, a page
    range, and the rest come from the document's attributes, which is where
    `sortyourpaperya attr` puts what the model was never asked for. What the
    library does not know is added by editing `bib.toml` and running
    `sortyourpaperya bib build`.

    A cited book is also linked into the bibliography, under a folder named for
    its author and year. A book is what you write alongside — you go back to
    it, and to a chapter at a time — where a paper is read once and cited, so
    it is the one worth having at hand rather than in the store.

    `--link` puts a link to the whole bibliography folder in the directory this
    was run from, which is how a manuscript reaches the `.bib`, the notes, and
    those books through one name.
    """
    settings = _settings(None, library_dir)

    # Both questions are asked before the database is opened. They wait on a
    # person, and holding the write lock across that would stop the watcher,
    # which waits 30 seconds and then fails.
    bibliography = _pick_bib(settings.output_dir, lib)
    needle = cite or _prompt("which document? (id, or words from it)")

    with _reading(settings.output_dir) as library:
        paper = _resolve(library, needle)

        already = bibliography.source_for(paper.file_id)
        if already is not None:
            # Not an error: the document is cited, which is what was asked for.
            typer.echo(
                f"{paper.file_id} is already in {bibliography.slug} as {already.key}"
            )
            return

        source = bibs.source_from_paper(
            paper,
            library.db.attributes(paper.file_id),
            entry_type=entry_type,
            key=key,
        )
        document_dir = library.document_dir(paper)

    written = bibliography.add(source)
    try:
        shelved = (
            bibs.shelve(bibliography, written, document_dir, paper.document_name)
            if written.entry_type == bibs.SHELVED_TYPE
            else None
        )
        bibliography.save()
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    typer.echo(f"{written.key}  @{written.entry_type}  {_label(paper)}")
    if key and written.key != key:
        typer.echo(f"  {key!r} was taken; cited as {written.key}", err=True)
    typer.echo(f"  {bibliography.bib_path}")
    if shelved is not None:
        typer.echo(f"  shelved {shelved.parent.name}/{shelved.name}")
    if link:
        _link_here(bibliography)


@bib_app.command("build")
def bib_build(
    lib: str = typer.Option(
        None, "--lib", help="Which bibliography, by slug or id. Asked for if left out."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Regenerate a bibliography's `.bib` from its `bib.toml`.

    The TOML is the record and the `.bib` is a projection of it, so this is what
    you run after editing the TOML by hand — to correct a title, to add a
    journal the library never knew. Nothing in the `.bib` survives it.
    """
    settings = _settings(None, library_dir)
    bibliography = _pick_bib(settings.output_dir, lib)
    try:
        bibliography.save()
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err
    typer.echo(
        f"wrote {len(bibliography.sources)} entr"
        f"{'y' if len(bibliography.sources) == 1 else 'ies'} to {bibliography.bib_path}"
    )


@bib_app.command("note")
def bib_note(
    name: str = typer.Argument(
        None,
        help="Which note. A bare word is markdown, so `outline` means `outline.md`.",
    ),
    lib: str = typer.Option(
        None, "--lib", help="Which bibliography, by slug or id. Asked for if left out."
    ),
    cite: str = typer.Option(
        None,
        "--cite",
        help="Take notes on one cited source instead of on the manuscript.",
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    path_only: bool = typer.Option(
        False, "--path", help="Print where the note is instead of opening it."
    ),
) -> None:
    """Open a bibliography's notes, creating them if they do not exist yet.

    Without `--cite`, a note about the manuscript: an outline, an argument, a
    list of what still has to be cited. It sits beside the record, so it is
    reached through the same `--link` and copied by the same backup.

    With `--cite`, a note about one thing the manuscript cites —
    `notes/<key>.md`, named by the citation key. That is deliberately not the
    document's own notes, which describe the document and are shared by every
    bibliography citing it: this is what the document does for *this*
    manuscript, and the two do not belong in one file.

    `--path` prints the file and stops, the way `sortyourpaperya note` does.
    """
    settings = _settings(None, library_dir)
    bibliography = _pick_bib(settings.output_dir, lib)

    try:
        if cite is None:
            path = _one_note(
                bibliography.notes(), name, bibliography.note_path, "the manuscript"
            )
            heading = bibliography.name
        else:
            source = _cited_source(bibliography, settings.output_dir, cite)
            path = _one_note(
                bibliography.source_notes(source),
                name,
                lambda given: bibliography.source_note_path(source, given),
                source.key,
            )
            heading = f"{source.key} in {bibliography.name}"
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    notes.create(path, heading)
    _open_or_print(path, path_only)


@bib_app.command("reading")
def bib_reading(
    lib: str = typer.Option(
        None, "--lib", help="Which bibliography, by slug or id. Asked for if left out."
    ),
    agent: bool = typer.Option(
        False,
        "--agent",
        help="Replace the list with the JSON an agent writes on stdin (or --from).",
    ),
    from_file: Path = typer.Option(
        None, "--from", help="With --agent, read the JSON from this file instead of stdin."
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Print the list as JSON instead of showing it."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """A bibliography's reading list: what to read first, and why.

    An agent writes it with `--agent`, handing over JSON that ranks what the
    bibliography cites, gives each a one-line rationale, and shows the chain of
    thought behind its place as numbered steps:

        {"chain_of_thought": ["how the whole list was ordered", ...],
         "items": [{"cite": "<key or file_id>", "rank": 1,
                    "rationale": "why this one first",
                    "chain_of_thought": ["step", "step", ...]}]}

    The list is replaced whole each time; what has been marked read is kept.

    Without `--agent` it is shown: on a terminal, as a list to walk (enter shows
    the reasoning, o opens the document, x marks it read); otherwise, or with
    `--json`, printed.
    """
    from . import reading as readings

    settings = _settings(None, library_dir)
    if from_file is not None and not agent:
        typer.echo("error: --from is the agent's list, and needs --agent", err=True)
        raise typer.Exit(code=2)

    if agent:
        if from_file is None and sys.stdin.isatty():
            typer.echo(
                "error: --agent reads the list on stdin; pipe it in or pass --from",
                err=True,
            )
            raise typer.Exit(code=2)
        bibliography = _agent_bib(settings.output_dir, lib)
        try:
            raw = from_file.read_text(encoding="utf-8") if from_file else sys.stdin.read()
            payload = json.loads(raw)
        except (OSError, json.JSONDecodeError) as err:
            typer.echo(f"error: could not read the reading list: {err}", err=True)
            raise typer.Exit(code=1) from err
        try:
            previous = readings.load(bibliography)
        except BibError as err:
            # The agent is here to replace the list; a broken one must not stop
            # it. Only what was marked read is lost, and that is said.
            typer.echo(f"  {err}; replacing it without its read marks", err=True)
            previous = None
        try:
            made = readings.from_agent(bibliography, payload, previous)
            path = readings.save(bibliography, made)
        except BibError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err
        typer.echo(f"wrote {len(made.entries)} to read to {path}")
        left = readings.unranked(bibliography, made)
        if left:
            typer.echo(f"  not ranked: {', '.join(left)}", err=True)
        return

    bibliography = _pick_bib(settings.output_dir, lib)
    try:
        current = readings.load(bibliography)
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    if as_json:
        typer.echo(
            json.dumps(_reading_record(settings.output_dir, bibliography, current), indent=2)
        )
        return
    if current is None or not current.entries:
        typer.echo(
            f"{bibliography.slug} has no reading list yet; an agent writes one with "
            f"`sortyourpaperya bib reading --lib {bibliography.slug} --agent < list.json`"
        )
        return
    if not _interactive():
        typer.echo(readings.as_text(bibliography, current))
        return

    def open_entry(entry) -> None:
        from . import pick as picker

        source = next((s for s in bibliography.sources if s.key == entry.key), None)
        if source is None or not source.file_id:
            raise LibraryError(f"{entry.key} is not a document in this library")
        with _reading(settings.output_dir) as library:
            paper = library.db.get(source.file_id)
            if paper is None:
                raise LibraryError(f"{source.file_id} has left the library")
            path = picker._path(library, paper)
        picker._spawn([picker.viewer(), path])

    readings.run(bibliography, current, open_entry)


def _agent_bib(library_root: Path, needle: str | None) -> Bibliography:
    """The bibliography an agent's list is for, never asked for.

    Stdin is the list, so there is nobody to answer a question on it: a library
    with one bibliography needs no `--lib`, and one with several must be told.
    """
    if needle:
        return _pick_bib(library_root, needle)
    found = bibs.all_bibs(library_root)
    if len(found) == 1:
        return found[0]
    typer.echo(
        "error: --agent needs --lib when the library has "
        + ("no bibliography" if not found else "several bibliographies"),
        err=True,
    )
    raise typer.Exit(code=1)


def _reading_record(library_root: Path, bibliography: Bibliography, current) -> dict:
    """The reading list as JSON, with each entry's document and path filled in."""
    from . import reading as readings

    sources = {s.key: s for s in bibliography.sources}
    entries = current.entries if current else []
    paths: dict[str, str] = {}
    wanted = [sources[e.key].file_id for e in entries if e.key in sources]
    wanted = [file_id for file_id in wanted if file_id]
    if wanted:
        with _reading(library_root) as library:
            for file_id in wanted:
                paper = library.db.get(file_id)
                if paper is not None:
                    paths[file_id] = str(library.store_path(paper))

    items = []
    for entry in entries:
        source = sources.get(entry.key)
        file_id = source.file_id if source else None
        items.append(
            {
                "rank": entry.rank,
                "key": entry.key,
                "file_id": file_id,
                "title": source.fields.get("title") if source else None,
                "authors": source.fields.get("author") if source else None,
                "year": source.fields.get("year") if source else None,
                "cited": source is not None,
                "path": paths.get(file_id) if file_id else None,
                "rationale": entry.rationale,
                "chain_of_thought": entry.chain_of_thought,
                "read_at": _timestamp(entry.read_at_ms),
            }
        )
    return {
        "bib": {"id": bibliography.id, "slug": bibliography.slug, "name": bibliography.name},
        "path": str(readings.reading_path(bibliography)),
        "updated_at": _timestamp(current.updated_at_ms or None) if current else None,
        "chain_of_thought": current.chain_of_thought if current else [],
        "items": items,
        "unranked": readings.unranked(bibliography, current),
    }


def _one_note(existing: list[Path], name: str | None, at, subject: str) -> Path:
    """The note a command should open: the named one, or the only one there is.

    Picking one of several would be a guess, and the wrong guess is written
    into by a caller that asked for "the" notes and got another — so several
    are listed and none is chosen, exactly as `sortyourpaperya note` does.
    """
    if name:
        return at(name)
    if len(existing) > 1:
        listed = "\n".join(f"  {path.name}" for path in existing)
        raise BibError(f"{subject} has several notes. Name one:\n{listed}")
    return existing[0] if existing else at("")


def _cited_source(bibliography: Bibliography, library_root: Path, needle: str):
    """The source a `--cite` names: its citation key, or the document it cites.

    The key is tried first and exactly, so a note can always be opened on a
    source whose document has since left the library — the bibliography still
    cites it, and what was written about it is still worth reading.
    """
    exact = next((s for s in bibliography.sources if s.key == needle), None)
    if exact is not None:
        return exact

    with _reading(library_root) as library:
        paper = _resolve(library, needle)
    source = bibliography.source_for(paper.file_id)
    if source is None:
        raise BibError(
            f"{bibliography.slug} does not cite {paper.file_id}; "
            f"`sortyourpaperya bib add --lib {bibliography.slug} "
            f"--cite {paper.file_id}` does"
        )
    return source


def _open_or_print(path: Path, path_only: bool) -> None:
    """Hand the note to $EDITOR, or print where it is.

    A caller that means to write the note itself has no use for an editor, and
    one inheriting an `$EDITOR` it cannot drive would be left holding a
    terminal open forever.
    """
    editor = None if path_only else (os.environ.get("VISUAL") or os.environ.get("EDITOR"))
    if editor:
        # Split so EDITOR="code -w" works, and let the editor own the terminal.
        subprocess.call([*editor.split(), str(path)])
    else:
        typer.echo(path)


def _link_here(bibliography: Bibliography) -> None:
    """Link the bibliography's folder into the directory the command was run in."""
    try:
        link = bibs.link_into(bibliography, Path.cwd())
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err
    typer.echo(f"  linked  {link} -> {bibliography.path}")


def _pick_bib(library_root: Path, needle: str | None) -> Bibliography:
    """The bibliography a command should write to, asking when it was not told.

    Named ones are looked up and never guessed at. Unnamed, the choices are
    printed and one is asked for, with the first offered as the default — so a
    library with a single bibliography takes one keystroke, and a library with
    several cannot have the wrong one picked for it.
    """
    if needle:
        try:
            return bibs.open_bib(library_root, needle)
        except BibError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err

    found = bibs.all_bibs(library_root)
    if not found:
        typer.echo(
            "error: this library has no bibliography yet; "
            "`sortyourpaperya bib init <name>` starts one",
            err=True,
        )
        raise typer.Exit(code=1)

    for entry in found:
        typer.echo(f"  {entry.slug:<24}  {entry.id}  {entry.name}", err=True)
    answer = _prompt("which bibliography? (slug or id)", default=found[0].slug)
    try:
        return bibs.open_bib(library_root, answer)
    except BibError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err


@app.command("migrate-store")
def migrate_store(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Bring the store's layout and filenames in line with the current rules."""
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        moved = library.migrate_store_layout()
        for file_id in moved:
            paper = library.db.get(file_id)
            typer.echo(f"  folder: {file_id} -> {paper.store_name}/{paper.document_name}")

        renamed = library.refresh_document_names()
        for _, old, new in renamed:
            typer.echo(f"  rename: {old}\n       -> {new}")

        if not moved and not renamed:
            typer.echo("nothing to do; the store already matches the current rules")
            return
        typer.echo(
            f"moved {len(moved)} document(s) into folders, renamed {len(renamed)}"
        )
        library.rebuild_tree()
        typer.echo("tree rebuilt")


@app.command()
def fsck(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    adopt: bool = typer.Option(
        False, "--adopt", help="Give orphaned folders a row instead of only listing them."
    ),
) -> None:
    """Check the store and the database against each other.

    Reports documents whose file is gone, and folders the database does not know
    about — which is what an interrupted pass leaves behind, and what nothing
    else can find.
    """
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        missing = library.missing_files()
        orphans = library.orphans()

        for paper in missing:
            typer.echo(
                f"  missing: {paper.file_id} -> {paper.store_name} is not in the store",
                err=True,
            )

        for directory in orphans:
            if not adopt:
                typer.echo(f"  orphan : {directory.name}", err=True)
                continue
            try:
                paper = library.adopt(directory)
            except LibraryError as err:
                typer.echo(f"  orphan : {directory.name} — {err}", err=True)
                continue
            typer.echo(f"  adopted: {paper.file_id}  {paper.document_name}")

        if not missing and not orphans:
            typer.echo(f"{library.db.count()} document(s); store and database agree")
            return

        typer.echo(
            f"\n{library.db.count()} document(s); "
            f"{len(missing)} missing, {len(orphans)} orphaned"
        )
        if orphans and not adopt:
            typer.echo("re-run with --adopt to bring the orphaned folders back in.")
            typer.echo(
                "Their title, authors, and year are not recoverable — those "
                "lived only in the database."
            )
        raise typer.Exit(code=1)


@app.command()
def scan(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Re-check stored files and refresh the hashes of any edited in place."""
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        report = library.rescan()
        typer.echo(
            f"checked {report.checked} document(s); "
            f"{report.rehashed} restatted; {len(report.changed)} changed; "
            f"{len(report.missing)} missing"
        )
        for file_id, old, new in report.changed:
            typer.echo(f"  {file_id}: {old[:12]} -> {new[:12]}")
        for paper in report.missing:
            typer.echo(
                f"  ! {paper.file_id}: {paper.store_name} is missing from the store",
                err=True,
            )


@app.command()
def remove(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords. An exact id with --yes."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Delete a document from the library: its link, its file, and its record.

    Words find a document here as they do elsewhere, and what they found is
    shown before anything is deleted. With `--yes` there is nothing to show, so
    the document must be named by its exact id: which document a word matches
    changes as the library grows, and an unattended delete must not.
    """
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        if yes and library.db.get(file_id) is None:
            typer.echo(
                f"error: --yes needs an exact id, and {file_id!r} is not one.",
                err=True,
            )
            typer.echo(
                "  what a word matches changes as the library grows; "
                "run it without --yes to see what this finds.",
                err=True,
            )
            raise typer.Exit(code=2)

        paper = _resolve(library, file_id)
        if not yes:
            typer.echo(f"{paper.store_name}\n  {_label(paper)}")
            # What cites it, before it goes. The entry survives the document and
            # keeps working — a citation is a claim about a paper, not about a
            # file you hold — but it stops leading anywhere, and that is worth
            # knowing while the choice is still open.
            for citation in bibs.citations_of(library.root, paper.file_id):
                typer.echo(f"  cited by {citation.bib_slug} as {citation.key}")
            # The stored file is the only copy when it arrived by move, so this
            # is not undoable.
            typer.confirm("permanently delete this document?", abort=True)

        library.remove(paper.file_id)
        typer.echo(f"removed {paper.file_id}")


def _overlap_option(default: float = dupes.DEFAULT_MIN_OVERLAP):
    return typer.Option(
        round(default * 100),
        "--min",
        min=1,
        max=100,
        help="Smallest overlap to report, as a percentage of the smaller document.",
    )


def _overlapping_pairs(root: Path, min_percent: float) -> tuple[list[dupes.Pair], dupes.Backfill]:
    """Fingerprint what has not been, then find every pair over `min_percent`.

    Reading the documents is the slow part and holds nothing: the list of what
    needs reading comes from one read, the fingerprints go back in one write --
    through the watcher when it holds the lock -- and the comparison is one more
    read. A library already fingerprinted costs only the last.
    """
    with _reading(root) as library:
        missing = set(library.db.unfingerprinted(dupes.FINGERPRINT_VERSION))
        todo = [p for p in library.db.all_papers() if p.content_hash in missing]
        paths = {p.file_id: library.store_path(p) for p in todo}

    def banked(content_hash: str) -> str:
        # One scan at a time: every scan's pages in one routed reply would pass
        # the socket's frame limit on a library with many of them.
        with _reading(root) as library:
            answer = library.db.model_answers([content_hash], max_age_ms=None).get(
                content_hash
            )
        return (answer.page_text or "") if answer else ""

    def save(taken: list[tuple[str, list[int]]]) -> None:
        with _writing(root) as library:
            for batch in dupes.batches(taken):
                library.db.replace_fingerprints(batch, dupes.FINGERPRINT_VERSION)

    backfill = dupes.Backfill()
    if todo:
        with _index_bar("fingerprinting") as show:
            backfill = dupes.take_fingerprints(
                todo, lambda paper: paths[paper.file_id], banked, show, save=save
            )

    with _reading(root) as library:
        rows = library.db.similar_pairs(
            min_percent / 100,
            dupes.FINGERPRINT_VERSION,
            dupes.MIN_SHINGLES,
            dupes.COMMON_IN,
        )
        papers = library.db.all_papers()
    return dupes.pairs(papers, rows), backfill


def _report_backfill(backfill: dupes.Backfill) -> None:
    """On stderr, so `--json` on stdout stays one document."""
    if backfill.taken:
        typer.echo(f"fingerprinted {len(backfill.taken)} document(s)", err=True)
    if backfill.empty:
        typer.echo(f"  {backfill.empty} had no text to compare", err=True)
    # One line per reason rather than per document: a library's scans with no
    # reading are the same three every run, and a screenful of them buries
    # what the run found.
    by_reason: dict[str, list[str]] = {}
    for file_id, reason in backfill.skipped:
        by_reason.setdefault(reason, []).append(file_id)
    for reason, ids in by_reason.items():
        shown = ", ".join(ids[:5]) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")
        typer.echo(f"  not compared ({reason}): {shown}", err=True)


@app.command("dupes")
def list_dupes(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    min_percent: float = _overlap_option(),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """List documents whose text overlaps: the same paper in different files.

    Identical files are already refused at ingest. This finds the rest -- the
    preprint and the journal version, a copy with a download stamp on each page
    -- by comparing the words. Overlap is the share of the smaller document that
    the larger one also holds, so a preprint inside its journal version scores
    near 100%. The first run reads every document; later runs read only what is
    new. Changes nothing but those fingerprints: `sypy dedupe` removes copies.
    """
    settings = _settings(None, library_dir)
    found, backfill = _overlapping_pairs(settings.output_dir, min_percent)
    _report_backfill(backfill)

    if as_json:
        with _reading(settings.output_dir) as library:
            def side(paper: Paper, covered: float) -> dict:
                return {
                    "file_id": paper.file_id,
                    "title": paper.title,
                    "year": paper.year,
                    "authors": paper.authors,
                    "category": "/".join(paper.tags),
                    "path": str(library.store_path(paper)),
                    "notes": len(library.notes(paper)),
                    # How much of this document the other one also holds.
                    "covered": round(covered, 4),
                }

            records = [
                {
                    "overlap": round(pair.overlap, 4),
                    "identical": pair.identical,
                    "a": side(pair.a, pair.a_in_b),
                    "b": side(pair.b, pair.b_in_a),
                }
                for pair in found
            ]
        typer.echo(json.dumps(records, indent=2))
        return

    if not found:
        typer.echo(f"nothing overlaps by {min_percent:g}% or more")
        return
    for pair in found:
        typer.echo(_describe_pair(pair))
    typer.echo(f"\n{len(found)} pair(s); `sypy dedupe` to choose which to keep")


def _describe_pair(pair: dupes.Pair) -> str:
    how = (
        "identical files"
        if pair.identical
        else f"{pair.a_in_b:.0%} of the first is in the second, {pair.b_in_a:.0%} the other way"
    )
    return (
        f"{pair.overlap:4.0%}  {pair.a.file_id}  {_label(pair.a)}{_year(pair.a)}\n"
        f"      {pair.b.file_id}  {_label(pair.b)}{_year(pair.b)}\n"
        f"      ({how})"
    )


def _year(paper: Paper) -> str:
    return f" ({paper.year})" if paper.year else ""


@app.command()
def dedupe(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    min_percent: float = _overlap_option(),
) -> None:
    """Walk through overlapping documents and keep one of each pair.

    Each pair is shown side by side -- category, size, when it was filed, its
    notes, and what cites it -- and you choose which to keep; the other is
    removed as `sypy remove` would. Notes kept beside the removed copy are moved
    to the kept one first, and bibliographies citing it are pointed at the kept
    one, so choosing a copy never costs what was written about it. Interactive only: which of two copies is the right one is not a call to
    make unattended. A script reads `sypy dupes --json` and runs `sypy remove
    --yes` on what it decides.
    """
    if not _interactive():
        typer.echo(
            "error: `dedupe` asks which copy to keep, and there is no terminal here. "
            "Use `sypy dupes --json` and `sypy remove <id> --yes`.",
            err=True,
        )
        raise typer.Exit(code=2)

    settings = _settings(None, library_dir)
    root = settings.output_dir
    found, backfill = _overlapping_pairs(root, min_percent)
    _report_backfill(backfill)
    if not found:
        typer.echo(f"nothing overlaps by {min_percent:g}% or more")
        return

    gone: set[str] = set()
    removed = kept_pairs = 0
    for number, pair in enumerate(found, start=1):
        if pair.a.file_id in gone or pair.b.file_id in gone:
            continue
        typer.echo(f"\n[{number}/{len(found)}] {pair.overlap:.0%} overlap")
        with _reading(root) as library:
            typer.echo(_describe_side("1", pair.a, pair.a_in_b, library))
            typer.echo(_describe_side("2", pair.b, pair.b_in_a, library))
        answer = typer.prompt(
            "keep [1], keep [2], [b]oth, [q]uit", default="b", show_default=False
        ).strip().lower()
        if answer == "q":
            break
        if answer not in ("1", "2"):
            kept_pairs += 1
            continue
        keep, drop = (pair.a, pair.b) if answer == "1" else (pair.b, pair.a)
        try:
            with _writing(root) as library:
                # The list was read before the first prompt; another shell may
                # have removed either copy since. Check before moving anything.
                if library.db.get(drop.file_id) is None or library.db.get(keep.file_id) is None:
                    typer.echo("one of these is no longer in the library; skipped")
                    gone.update(
                        p.file_id for p in (drop, keep) if library.db.get(p.file_id) is None
                    )
                    continue
                moved = _move_notes(library, drop, keep)
                repointed = bibs.repoint(library.root, drop.file_id, keep.file_id)
                library.remove(drop.file_id)
        except (LibraryError, BibError, OSError) as err:
            typer.echo(f"error: could not remove {drop.file_id}: {err}", err=True)
            continue
        gone.add(drop.file_id)
        removed += 1
        typer.echo(
            f"removed {drop.file_id}, kept {keep.file_id}"
            + (f"; moved {len(moved)} note(s) across" if moved else "")
        )
        for citation, to_keep in repointed:
            typer.echo(
                f"  {citation.bib_slug}: {citation.key} now cites {keep.file_id}"
                if to_keep
                else f"  {citation.bib_slug}: {citation.key} kept as a hand entry "
                "(the kept copy is already cited there)"
            )
    typer.echo(f"\nremoved {removed}; kept both of {kept_pairs} pair(s)")


def _describe_side(number: str, paper: Paper, covered: float, library) -> str:
    when = (
        datetime.fromtimestamp(paper.created_at_ms / 1000).strftime("%Y-%m-%d")
        if paper.created_at_ms
        else "?"
    )
    size = f"{paper.size_bytes / 1_000_000:.1f} MB" if paper.size_bytes else "?"
    lines = [
        f"  [{number}] {paper.file_id}  {_label(paper)}{_year(paper)}",
        f"      {'/'.join(paper.tags) or 'no category'} · {size} · filed {when}"
        f" · {covered:.0%} of it is in the other",
    ]
    note_names = [note.name for note in library.notes(paper)]
    if note_names:
        lines.append(f"      notes: {', '.join(note_names)}")
    for citation in bibs.citations_of(library.root, paper.file_id):
        lines.append(f"      cited by {citation.bib_slug} as {citation.key}")
    return "\n".join(lines)


def _move_notes(library, source: Paper, target: Paper) -> list[Path]:
    """Move `source`'s notes beside `target`, renaming any name already taken.

    Before the removal, which deletes `source`'s whole folder: a note is the one
    thing in it that cannot be filed again from the original.
    """
    moved: list[Path] = []
    destination = library.document_dir(target)
    for note in library.notes(source):
        landing = destination / note.name
        tries = 1
        while landing.exists():
            # Never over another note: a second dedupe into the same copy, or a
            # run stopped part-way, can leave the first fallback name taken.
            extra = f"-{tries}" if tries > 1 else ""
            landing = destination / f"{note.stem}-from-{source.file_id}{extra}{note.suffix}"
            tries += 1
        shutil.move(str(note), str(landing))
        moved.append(landing)
    return moved


@app.command()
def cited(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Say which of the library's bibliographies cite a document, and as what.

    The question `bib add` answers in one direction, asked in the other: not
    "what does this manuscript cite" but "where have I already used this".

    Nothing is stored to answer it. Each bibliography's record already names the
    `file_id` it cites, so this reads them — which is why a `bib.toml` edited by
    hand is answered correctly the moment it is saved, with nothing to rebuild.
    """
    settings = _settings(None, library_dir)
    with _reading(settings.output_dir) as library:
        paper = _resolve(library, file_id)
    found = bibs.citations_of(settings.output_dir, paper.file_id)

    if as_json:
        typer.echo(json.dumps(_cited_by(found), indent=2))
        return
    if not found:
        typer.echo(f"no bibliography cites {paper.file_id}")
        return
    for citation in found:
        typer.echo(f"{citation.bib_slug:<24}  {citation.key}")


def _cited_by(found: Sequence["bibs.Citation"]) -> list[dict]:
    """Citations as records. The slug names the bibliography a caller would use."""
    return [
        {"bib": citation.bib_slug, "bib_id": citation.bib_id, "key": citation.key}
        for citation in found
    ]


@app.command()
def backup(
    destination: Path = typer.Argument(..., help="Empty folder to copy the library into."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Copy the store and the database somewhere safe, together.

    They are only useful as a pair, and the tree is not copied because `sortyourpaperya
    tree` rebuilds it. Run it from cron or a launchd agent for a nightly copy.
    """
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        try:
            report = library.backup(destination)
        except LibraryError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err

    typer.echo(f"backed up {report.documents} document(s) to {report.destination}")
    typer.echo(f"  database  {report.database.name}")
    typer.echo(f"  store     {report.bytes_copied / 1e6:.1f} MB")
    if report.bibliographies:
        plural = "y" if report.bibliographies == 1 else "ies"
        typer.echo(f"  bibs      {report.bibliographies} bibliograph{plural}")
    typer.echo("  the tree is not copied; `sortyourpaperya tree` rebuilds it")


@app.command()
def cache(
    forget: bool = typer.Option(
        False, "--forget", help="Throw the banked answers away."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Show the model answers this library has already paid for.

    An answer is kept against the document's contents, so a pass that dies
    between paying and filing does not buy the same one again when it restarts.
    `--forget` clears them, which costs money rather than losing anything: the
    next pass asks the model again.
    """
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        if forget:
            typer.echo(f"forgot {library.db.forget_model_answers()} banked answer(s)")
            return
        typer.echo(f"{library.db.count_model_answers()} banked answer(s)")

    days = env_int("SYP_LABEL_CACHE_DAYS", DEFAULT_LABEL_CACHE_DAYS)
    if days == 0:
        typer.echo("reuse is off (SYP_LABEL_CACHE_DAYS=0); every pass asks again")
    elif days < 0:
        typer.echo("kept indefinitely (SYP_LABEL_CACHE_DAYS is negative)")
    else:
        typer.echo(
            f"reused for {days} day(s), then asked again — a label is a choice "
            "made against the categories the library had at the time"
        )


@app.command()
def pick(
    query: str = typer.Argument(None, help="Only show what matches these words."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    fzf: bool = typer.Option(
        False, "--fzf", help="Choose in fzf instead; no tree is drawn."
    ),
) -> None:
    """Select documents in the category tree and act on them together.

    j/k or the arrows move, l or Enter opens a category and h closes it, and
    space selects -- on a category, everything beneath it. o opens what is
    selected in whatever the desktop uses for it, v opens it in `sypy reader`
    to select passages for an agent, O opens it with a command you
    type (the path is piped in) or, on a category, opens that branch's folder,
    r asks the model where everything selected belongs, taking what you type as
    a suggestion, R moves it to exactly the category you type, and d deletes
    what is selected, after asking. q leaves without doing anything.

    z swaps the tree for fzf, which is the same operations over a flat list you
    type at rather than walk -- what you want when you know the document's name
    and not its shelf. It comes back to the tree afterwards; `--fzf` starts
    there and stays, drawing no tree at all.
    """
    from . import pick as picker

    if not _interactive():
        typer.echo(
            "error: `pick` draws on a terminal, and there is not one here. "
            "Use `find`, `list`, and `remove` from a script.",
            err=True,
        )
        raise typer.Exit(code=2)

    settings = _settings(None, library_dir)

    def load() -> list:
        with _reading(settings.output_dir) as library:
            papers = library.db.search(query) if query else library.db.all_papers()
            return picker.build_tree(papers)

    # Built on the first keystroke that needs it and not before: most sessions
    # never ask the model anything, and a client built up front would stop
    # `pick` opening at all on a machine with no key.
    asking: dict[str, object] = {}

    def _ask_where(paper, store_path, steering, proposed: str) -> str:
        if "client" not in asking:
            _, asking["client"] = _build(None, library_dir, None, None, None, None)
        return asyncio.run(
            recategorize.suggest(
                asking["client"],
                paper,
                store_path,
                page_cutoff=settings.page_cutoff,
                existing_categories=steering,
                suggested=proposed,
            )
        ).category

    def _proposals(chosen, proposed: str, progress) -> dict[str, tuple[bool, str]]:
        """Where the model would put each document, asked before anything is held.

        Every request happens here, outside the write seam. `pick` takes that
        seam through the watcher, and a selection of twenty would otherwise hold
        it across twenty network round trips -- which is the thing that stops a
        filing pass, and then fails it after thirty seconds.

        A document whose request failed keeps its reason instead of an answer,
        so it is reported as the one line it is rather than taking down the
        nineteen that worked.

        `progress` is called while each request is in flight, counting both the
        documents and the seconds. A request takes seconds and a screen that has
        not moved for seconds reads as one that has hung -- most of all here,
        just after someone agreed to spend this.
        """
        with _reading(settings.output_dir) as library:
            steering = library.existing_categories(MAX_STEERING_CATEGORIES)
            paths = {paper.file_id: library.store_path(paper) for paper in chosen}

        answers: dict[str, tuple[bool, str]] = {}
        for number, paper in enumerate(chosen, start=1):
            where = f"{number}/{len(chosen)}"
            try:
                answers[paper.file_id] = (
                    True,
                    waiting.wait_for(
                        lambda paper=paper: _ask_where(
                            paper, paths[paper.file_id], steering, proposed
                        ),
                        lambda seconds, where=where: progress(
                            f"asking the model  {where}  {waiting.elapsed(seconds)}"
                        ),
                    ),
                )
            except (LlmError, ConfigError, typer.Exit) as err:
                answers[paper.file_id] = (
                    False,
                    str(err) or "no API key; `sypy login` sets one",
                )
        return answers

    def on_apply(operation, chosen, answer, category, progress) -> str:
        # A change goes through the write seam, so the watcher performs it while
        # it holds the lock -- the same route `remove` takes on its own. An
        # operation that only reads takes the reading one instead, so opening a
        # document does not queue behind a filing pass.
        asked = (
            _proposals(chosen, answer, progress)
            if operation.needs_model and category is None
            else {}
        )

        def suggest(paper, _proposed: str) -> str:
            ok, said = asked[paper.file_id]
            if not ok:
                # Crosses as what `apply` catches, so it is one document that
                # did not move rather than the screen coming down.
                raise LibraryError(said)
            return said

        seam = _writing if operation.writes else _reading
        with seam(settings.output_dir) as library:
            outcome = picker.apply(
                operation, library, chosen, answer, category, suggest=suggest
            )
            return outcome.describe(operation)

    if fzf and not picker.fzf_ready():
        typer.echo("error: --fzf needs fzf on PATH", err=True)
        raise typer.Exit(code=2)

    if not load():
        typer.echo("nothing to pick from" if not query else f"nothing matches {query!r}")
        return
    if fzf:
        picker.fzf_round(load, on_apply)
        return
    # Back to the tree when fzf is done with: `z` is a way to find something,
    # not a way out of the picker.
    while picker.run(load, on_apply) == "fzf":
        picker.fzf_round(load, on_apply)


def _interactive() -> bool:
    """Whether there is a terminal to draw on.

    The same question `_fzf_available` asks, and for the same reason: under cron
    or in a pipeline there is nothing to draw on, and the picker would paint
    escape codes into a log rather than say so.
    """
    try:
        with open("/dev/tty"):
            return sys.stdin.isatty() and sys.stdout.isatty()
    except OSError:
        return False


@app.command()
def doctor(
    offline: bool = typer.Option(
        False, "--offline", help="Skip the API call that checks the key actually works."
    ),
) -> None:
    """Check the watcher and the model: what is set up, what is running, what works.

    Exits non-zero when something is wrong, so it can gate a script. The API
    check lists models rather than labelling anything — that call is free, so
    running this never costs money.
    """
    problems: list[str] = []

    def ok(line: str) -> None:
        typer.echo(f"  ok    {line}")

    def bad(line: str, fix: str) -> None:
        typer.echo(f"  FAIL  {line}")
        problems.append(fix)

    def warn(line: str) -> None:
        typer.echo(f"  warn  {line}")

    typer.echo("watcher")
    _doctor_watcher(ok, bad, warn)
    typer.echo("\nmodel")
    _doctor_model(ok, bad, warn, offline=offline)

    if problems:
        typer.echo("\nto fix:")
        for fix in problems:
            typer.echo(f"  {fix}")
        raise typer.Exit(code=1)
    typer.echo("\nnothing to fix")


def _doctor_watcher(ok, bad, warn) -> None:
    """The folders, the registry, and whether anything is actually watching."""
    from .watchlock import live_claims, locks_dir

    if shutil.which("pdftoppm"):
        ok("pdftoppm found, so scanned documents can be read")
    else:
        # Only scans need it, so this is a warning: everything else works.
        warn("pdftoppm not found — documents with no text layer will fail")

    try:
        registry = load_registry()
    except RegistryError as err:
        bad(f"registry unreadable: {err}", "fix the registry file named above")
        return

    if not registry.watches:
        bad(
            f"no watches declared in {registry.path}",
            "declare a watch — see `sypy watches`",
        )
        return

    claimed = {path: pid for path, pid in live_claims(locks_dir()).items()}
    for entry in registry.watches.values():
        name = entry.name
        if entry.input_dir.is_dir():
            ok(f"{name}: watching {entry.input_dir}")
        else:
            bad(
                f"{name}: input folder is missing — {entry.input_dir}",
                f"create {entry.input_dir}, or point the watch somewhere else",
            )
        if (entry.library_dir / "papers.duckdb").exists():
            ok(f"{name}: library at {entry.library_dir}")
        elif entry.library_dir.is_dir():
            warn(f"{name}: library {entry.library_dir} exists but holds nothing yet")
        else:
            warn(f"{name}: library {entry.library_dir} will be created on first run")

        holder = claimed.get(entry.input_dir) or claimed.get(entry.library_dir)
        if holder:
            ok(f"{name}: running, pid {holder}")
        elif _service_file():
            bad(
                f"{name}: a service is installed but nothing is running",
                "start it: `systemctl --user start sortyourpaperya` "
                "(or `launchctl kickstart`), and check `journalctl --user -u sortyourpaperya`",
            )
        else:
            warn(f"{name}: stopped, and no background service is installed")


def _service_file() -> Path | None:
    """The unit or plist a `--service` install writes, if one is there."""
    for path in (
        Path.home() / ".config/systemd/user/sortyourpaperya.service",
        Path.home() / "Library/LaunchAgents/com.sortyourpaperya.watcher.plist",
    ):
        if path.exists():
            return path
    return None


def _via_watcher_or_locally(op: str, args: dict, fallback):
    """Ask the watcher to do it, or do it here when none is running.

    The watcher is preferred for anything touching the keyring, so one process
    holds that access rather than every command asking for it in turn.
    """
    from . import client

    root = _resolved_library(None)
    if root is not None and client.serving(root):
        return client.call(root, op, args)
    return fallback()


def _serving_watcher() -> dict | None:
    """What the watcher for this library says about itself, if one is serving."""
    from . import client

    try:
        root = _resolved_library(None)
        if root is None or not client.serving(root):
            return None
        return client.call(root, "ping")
    except Exception:
        return None


def _doctor_model(ok, bad, warn, *, offline: bool) -> None:
    """The key, the model, and what the day's spend has left."""
    # The watcher is what spends, so it is what gets asked. Reading the keychain
    # from here would prompt for a password and still answer the wrong question.
    watcher = _serving_watcher()
    key = None
    if watcher is not None:
        if watcher.get("has_key"):
            if offline:
                ok("the watcher has a key")
            else:
                # "Has a key" is not "has a key that works", and only the
                # watcher can find out which -- the key is its to read.
                from . import client as _client

                verdict = _client.call(_resolved_library(None), "probe")
                if verdict.get("ok"):
                    ok("the API accepts the watcher's key")
                else:
                    bad(
                        f"the API refused the watcher's key: {verdict.get('detail')}",
                        "run `sypy login` with a working key, then restart the watcher",
                    )
        else:
            bad("the watcher has no API key", "run `sypy login`, then restart the watcher")
    else:
        try:
            key = resolve_api_key()
            ok(f"key set for commands run by hand (…{key[-4:]})")
        except ConfigError:
            warn(
                "no watcher running, and no key set for this shell -- "
                "`sypy login` stores one for the watcher; OPENAI_API_KEY covers a single run"
            )

    model = resolve_settings(None, None).model
    ok(f"model {model}")

    if key and not offline:
        detail = _probe_api(key)
        if detail is None:
            ok("the API accepts the key")
        else:
            bad(f"the API refused: {detail}", "check the key, then `sypy login`")

    ledger = Budget()
    used, limits = ledger.usage(), ledger.limits
    if limits.unlimited:
        # The watcher restarts on failure; with no ceiling a loop can pay forever.
        warn("no spend ceiling set — SYP_MAX_REQUESTS_PER_DAY / SYP_MAX_TOKENS_PER_DAY")
    else:
        # Whichever ceilings are set, rather than requests alone: requests have
        # no default ceiling, and a library that has run out of tokens is one
        # whose every request now fails -- saying nothing about that is the
        # question `doctor` exists to answer going unanswered.
        for amount, ceiling, noun in (
            (used.requests, limits.requests_per_day, "requests"),
            (used.tokens, limits.tokens_per_day, "tokens"),
        ):
            if ceiling <= 0:
                continue
            if amount >= ceiling:
                bad(
                    f"the day's {noun} ceiling is spent ({amount}/{ceiling})",
                    "wait for the window to roll over, or `sypy budget --reset`",
                )
            else:
                ok(f"spend today {amount}/{ceiling} {noun}")

    # Embedding's own ledger: spent, it fails `index` and `search` while the
    # chat ceiling above still reads healthy.
    embedding = semantic.embedding_budget()
    amount, ceiling = embedding.usage().tokens, embedding.limits.tokens_per_day
    if ceiling > 0 and amount >= ceiling:
        bad(
            f"the day's embedding tokens ceiling is spent ({amount}/{ceiling})",
            "wait for the window to roll over, or `sypy budget --reset`",
        )
    elif ceiling > 0:
        ok(f"embedding today {amount}/{ceiling} tokens")


def _probe_api(key: str) -> str | None:
    """None when the key works, else one line saying why not.

    Lists models rather than asking for a completion: it is the cheapest call
    that still proves the key is accepted, and it is free, so `doctor` never
    costs anything to run.
    """
    try:
        from openai import OpenAI

        OpenAI(api_key=key, max_retries=0, timeout=15).models.list()
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    return None


@app.command()
def login(
    key: str = typer.Option(
        None, "--key", help="The key, for a script. Omit it to be prompted."
    ),
) -> None:
    """Store the API key in the system keychain.

    The keychain, rather than a file or a shell profile: it is encrypted at
    rest, it unlocks when you log in, and a service started by launchd or
    systemd can read it — none of which is true of a key exported in .zshrc.
    """
    secret = (key or typer.prompt("API key", hide_input=True)).strip()
    if not secret:
        raise typer.BadParameter("no key given")
    # Through the watcher when one is running: it is the process that reads the
    # key back, and letting it also do the writing means the keyring is touched
    # by one long-lived process instead of by every command. A desktop keyring
    # confirms per process, so storing from here is a dialog each time.
    try:
        _via_watcher_or_locally(
            "login", {"key": secret}, lambda: store_api_key(secret)
        )
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err
    # Never the key itself; enough to tell two keys apart when one stops working.
    typer.echo(f"stored in the keychain as {KEYRING_SERVICE} (…{secret[-4:]})")


@app.command()
def logout() -> None:
    """Remove the stored API key from the system keychain."""
    try:
        result = _via_watcher_or_locally("logout", {}, forget_api_key)
        removed = result["removed"] if isinstance(result, dict) else result
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err
    typer.echo("removed from the keychain" if removed else "nothing stored")
    # An exported key would silently take over from here, which looks like the
    # logout failed. Say so instead.
    for name in ("OPENAI_API_KEY", "SYP_API_KEY", "OEPNAI_API_KEY"):
        if (os.environ.get(name) or "").strip():
            typer.echo(f"note: {name} is still set in this environment and will be used")
            break


@app.command("whoami", hidden=True)
def whoami() -> None:
    """Where the key is coming from, without printing it.

    The stored key is not read here. This is a client, and reading the keychain
    from one is what puts a password dialog in front of whoever is sitting
    there -- the thing the spender rule exists to avoid. The watcher is asked
    instead, since it is the process that would spend it.
    """
    watcher = _serving_watcher()
    if watcher is not None:
        typer.echo(
            "the watcher has a key" if watcher.get("has_key") else "the watcher has no key"
        )
        return
    for name in ("OPENAI_API_KEY", "SYP_API_KEY", "OEPNAI_API_KEY"):
        if (value := (os.environ.get(name) or "").strip()):
            typer.echo(f"{name} (…{value[-4:]})")
            return
    typer.echo("no key set for this shell; `sypy login` stores one for the watcher")


@app.command()
def budget(
    reset: bool = typer.Option(False, "--reset", help="Forget the recorded spend."),
) -> None:
    """Show what the last 24 hours have cost at the API, against the ceiling."""
    ledger = Budget()
    embedding = semantic.embedding_budget()
    if reset:
        ledger.reset()
        embedding.reset()
        typer.echo("spend record cleared")
        return

    used = ledger.usage()
    limits = ledger.limits
    typer.echo(f"last 24 hours, from {ledger.path}")
    typer.echo(f"  requests  {used.requests:>8} / {_ceiling(limits.requests_per_day)}")
    typer.echo(f"  tokens    {used.tokens:>8} / {_ceiling(limits.tokens_per_day)}")
    # Embedding keeps its own ledger -- see `semantic.embedding_budget` -- and a
    # spent one stops `index` and `search` with nothing here to say why.
    embedded = embedding.usage()
    typer.echo(f"embeddings, from {embedding.path}")
    typer.echo(f"  requests  {embedded.requests:>8}")
    typer.echo(
        f"  tokens    {embedded.tokens:>8} / {_ceiling(embedding.limits.tokens_per_day)}"
    )
    if limits.unlimited:
        typer.echo(
            "\nboth chat ceilings are off. The watcher restarts on failure, so "
            "nothing here would stop a loop paying for the same folder."
        )
    else:
        typer.echo(
            "\nraise with SYP_MAX_REQUESTS_PER_DAY / SYP_MAX_TOKENS_PER_DAY; "
            "0 turns a ceiling off."
        )
    typer.echo("embeddings: SYP_MAX_EMBEDDING_TOKENS_PER_DAY, 0 for no ceiling.")


def _ceiling(limit: int) -> str:
    return "unlimited" if limit <= 0 else str(limit)


@app.command("watch-target", hidden=True)
def watch_target(
    name: str = typer.Argument(None, help="Watch name; omit for the default."),
) -> None:
    """Print a watch's input and library, one per line.

    For the service script, so it reads the registry through the same code the
    rest of the tool does instead of parsing TOML in shell.
    """
    entry = _watch_entry(name)
    if entry is None:
        typer.echo(
            "no watch to install: declare one in "
            f"{registry_path()} (see `sortyourpaperya watches`), or pass the folders",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo(entry.input_dir)
    typer.echo(entry.library_dir)


@app.command()
def watches() -> None:
    """Show the declared watches, and which are running."""
    from .watchlock import locks_dir

    try:
        registry = load_registry()
    except RegistryError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err

    if not registry.watches:
        typer.echo(f"no watches declared in {registry.path}\n")
        typer.echo("Declare one:\n")
        typer.echo('  [watch.downloads]')
        typer.echo('  input   = "~/Downloads"')
        typer.echo('  library = "~/Documents/sortyourpaperya-library"')
        typer.echo('  mode    = "copy"')
        return

    claimed = _claimed_folders(locks_dir())
    default = registry.default()
    for entry in registry.watches.values():
        marks = []
        if default is not None and entry.name == default.name:
            marks.append("default")
        holder = claimed.get(entry.input_dir) or claimed.get(entry.library_dir)
        marks.append(f"running pid {holder}" if holder else "stopped")
        typer.echo(f"{entry.name}  [{', '.join(marks)}]")
        typer.echo(f"    input   {entry.input_dir}")
        typer.echo(f"    library {entry.library_dir}")
        typer.echo(f"    mode    {entry.mode.value}")
    typer.echo(f"\n{registry.path}")


def _claimed_folders(directory: Path) -> dict[Path, int]:
    """Folders claimed by a watcher that is still running, by path."""
    from .watchlock import live_claims

    return live_claims(directory)


_SORT_HELP = f"Order of the results: {', '.join(SORTS)}."


@app.command("list")
def list_papers(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    sort: str = typer.Option("id", "--sort", "-s", help=_SORT_HELP),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """List what the library holds."""
    settings = _settings(None, library_dir)
    _check_sort(sort)
    with _reading(settings.output_dir) as library:
        _report(library, library.db.all_papers(sort=sort), as_json=as_json)


def _check_sort(sort: str) -> None:
    """Refuse an unknown sort at the CLI, where the name was typed."""
    if sort not in SORTS:
        typer.echo(
            f"error: unknown sort {sort!r}; one of {', '.join(SORTS)}", err=True
        )
        raise typer.Exit(code=2)


@app.command()
def find(
    query: str = typer.Argument(
        ..., help="Words to match against titles, authors, keywords, tags, and ids."
    ),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    limit: int = typer.Option(
        20, "--limit", "-n", min=0, help="Most to show; 0 for all."
    ),
    sort: str = typer.Option("id", "--sort", "-s", help=_SORT_HELP),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
    in_reader: bool = typer.Option(
        False, "--reader", "-r", help="Open the match in `reader`, choosing one if several."
    ),
) -> None:
    """Find documents by title, author, keyword, tag, year, or id.

    Every word has to match somewhere, so adding one narrows the result. The
    records `--json` prints carry the path to each document, which is how a
    reader gets from a search to the file itself.

    `--reader` goes on to open what was found in `sypy reader`: the one match,
    or the one chosen in fzf when there are several.
    """
    settings = _settings(None, library_dir)
    _check_sort(sort)
    if in_reader:
        if as_json:
            typer.echo("error: --reader opens a page; it has no --json", err=True)
            raise typer.Exit(code=2)
        with _reading(settings.output_dir) as library:
            # All of them: fzf narrows a list better than a cap does.
            papers = library.db.search(query, sort=sort)
        if not papers:
            typer.echo(f"error: nothing in the library matches {query!r}", err=True)
            raise typer.Exit(code=1)
        chosen = papers[0] if len(papers) == 1 else _choose(papers, query)
        reader(
            chosen.file_id,
            port=0,
            no_browser=False,
            foreground=False,
            until_closed=False,
            library_dir=library_dir,
        )
        return
    with _reading(settings.output_dir) as library:
        # One more than will be shown, which is how the cap is noticed. A
        # capped result that says nothing about it reads as the whole answer,
        # and the reader stops looking for the document that was cut off.
        papers = library.db.search(
            query, limit=limit + 1 if limit else None, sort=sort
        )
        capped = bool(limit) and len(papers) > limit
        _report(library, papers[:limit] if capped else papers, as_json=as_json)
        if capped:
            typer.echo(
                f"more than {limit} matched; narrow the search, "
                "or pass --limit 0 for all of them",
                err=True,
            )


@app.command()
def search(
    query: str = typer.Argument(..., help="What you are looking for, in your own words."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    limit: int = typer.Option(10, "--limit", "-n", min=1, help="Most documents to show."),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Find documents by what they and their notes say, matched by meaning.

    Where `find` matches words against titles, authors, and tags, this compares
    the query with the text inside each document and each of its notes, so it
    finds a paper that never uses the query's words. Each document shows the
    passage that came closest, and the page it is on.

    Only what `sypy index` -- or the watcher, after each filing -- has embedded
    is searched. Embedding the query is one small request on the watcher's key,
    or on OPENAI_API_KEY when no watcher is running.
    """
    from . import client as _client

    root = _resolved_library(library_dir)
    unindexed = None
    try:
        if root is not None and _client.serving(root):
            hits = protocol.load(
                _client.call(root, "search", {"query": query, "limit": limit})
            )
        else:
            settings = _settings(None, library_dir)
            embedder = _local_embedder()
            with _reading(settings.output_dir) as library:
                hits = asyncio.run(semantic.search(library, embedder, query, limit))
                try:
                    unindexed = library.db.unindexed_count(embedder.model)
                except Exception:
                    # A library no writer has migrated has no index to count.
                    unindexed = None
    except (ConfigError, RuntimeError) as err:
        # A spent budget, a refused key, a request that would not go: each is
        # its own line rather than a traceback.
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    if as_json:
        typer.echo(json.dumps([dataclasses.asdict(hit) for hit in hits], indent=2))
        return
    for hit in hits:
        typer.echo(f"{hit.score:.3f}  {hit.file_id}  {hit.title or ''}")
        where = hit.source or (f"p. {hit.page}" if hit.page else "text")
        snippet = " ".join(hit.text.split())
        if len(snippet) > 200:
            snippet = snippet[:200] + "…"
        typer.echo(f"       {where}: {snippet}")
    if not hits:
        typer.echo("nothing indexed matched; `sypy index` embeds the library", err=True)
    if unindexed:
        typer.echo(
            f"{unindexed} document(s) are not indexed yet; `sypy index` adds them",
            err=True,
        )


@app.command()
def index(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
) -> None:
    """Embed documents and notes for `sypy search`, where they have changed.

    Only what is new or changed costs anything: a document is embedded once per
    content, a note once per edit. The watcher runs this after every filing, so
    by hand it is for the first time, and for notes edited since.
    """
    from . import client as _client

    root = _resolved_library(library_dir)
    try:
        with _index_bar() as show:

            async def progress(done: int, total: int, what: str) -> None:
                show(done, total, what)

            if root is not None and _client.serving(root):
                report = protocol.load(
                    _client.call(
                        root,
                        "index",
                        {},
                        on_event=lambda frame: (
                            typer.echo(f"waiting for {frame.get('what', '')}", err=True)
                            if frame.get("event") == "waiting"
                            else show(
                                frame.get("done", 0), frame.get("total", 0), frame.get("what", "")
                            )
                        ),
                    )
                )
            else:
                settings = _settings(None, library_dir)
                embedder = _local_embedder()
                with Library(settings.output_dir) as library:
                    report = asyncio.run(
                        semantic.index_library(library, embedder, progress=progress)
                    )
    except (ConfigError, RuntimeError) as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err

    typer.echo(
        f"indexed {len(report.indexed)} source(s) ({report.chunks} chunk(s)); "
        f"{report.unchanged} unchanged, {report.removed} removed, "
        f"{len(report.failed)} failed"
    )
    for label, reason in report.failed:
        typer.echo(f"  could not index {label}: {reason}", err=True)
    if report.stopped:
        typer.echo(
            f"stopped early, {report.left} source(s) not tried: {report.stopped}", err=True
        )
    if report.failed or report.stopped:
        raise typer.Exit(code=1)


@contextlib.contextmanager
def _index_bar(label: str = "indexing"):
    """A progress bar on stderr, and the function that moves it.

    Stderr, so stdout keeps only the summary a script would read. Off a
    terminal rich draws nothing live, so a log gets the summary and no bar.
    The bar is not created until there is a total to show: an unchanged library
    has nothing to embed, and a bar that sits at 0/0 says something is wrong.
    """
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    bar = Progress(
        SpinnerColumn(),
        TextColumn(f"[bold]{label}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
        TextColumn("{task.description}", style="dim"),
        console=Console(stderr=True),
        transient=True,
    )
    task = None

    def show(done: int, total: int, what: str) -> None:
        nonlocal task
        if not total:
            return
        if task is None:
            task = bar.add_task(what, total=total)
        bar.update(task, completed=done, total=total, description=what)

    with bar:
        yield show


def _local_embedder() -> "semantic.OpenAiEmbedder":
    """An embedder for a command run with no watcher, on this shell's key."""
    try:
        return semantic.OpenAiEmbedder(resolve_api_key())
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err


@app.command()
def categories(
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Show every category the library uses, and how many documents are under it.

    What a re-tag should be decided from. The alternative was listing the whole
    library and counting it by hand, which is a lot of reading to answer a
    question the database can group.
    """
    settings = _settings(None, library_dir)
    with _reading(settings.output_dir) as library:
        counted = library.db.category_counts()
    if as_json:
        typer.echo(
            json.dumps(
                [{"category": path, "documents": count} for path, count in counted],
                indent=2,
            )
        )
        return
    for path, count in counted:
        typer.echo(f"{count:>5}  {path}")
    typer.echo(f"\n{len(counted)} categor{'y' if len(counted) == 1 else 'ies'}")


@app.command()
def attr(
    file_id: str = typer.Argument(..., help="Document id, or words from its title, authors, or keywords."),
    key: str = typer.Argument(None, help="Attribute to read or write. Omit for all of them."),
    value: str = typer.Argument(None, help="What to set it to. Omit to read it."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    unset: bool = typer.Option(False, "--unset", help="Forget the attribute instead."),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Read and write a document's own fields: anything the library has no column for.

    A DOI, a venue, a verdict, the day it was read — whatever the reader wants
    kept about a document that the model was never asked for. They live in the
    database beside the document's own labels, so they survive re-tagging and a
    rebuilt tree, are deleted with the document, and are not touched by ingest:
    a document re-read or re-hashed keeps everything written here.

    Keys are the caller's to choose and are not interpreted. Storing a value
    replaces what was there.
    """
    settings = _settings(None, library_dir)
    with _writing(settings.output_dir) as library:
        paper = _resolve(library, file_id)

        if unset:
            if key is None:
                typer.echo("error: --unset needs the attribute to forget", err=True)
                raise typer.Exit(code=2)
            if not library.db.unset_attribute(paper.file_id, key):
                typer.echo(f"error: {paper.file_id} has no {key!r}", err=True)
                raise typer.Exit(code=1)
            return

        if value is not None:
            library.db.set_attribute(paper.file_id, key, value)
            return

        held = library.db.attributes(paper.file_id)
        if key is not None:
            if key not in held:
                typer.echo(f"error: {paper.file_id} has no {key!r}", err=True)
                raise typer.Exit(code=1)
            # Alone on stdout, so `$(sortyourpaperya attr <id> doi)` yields just the value.
            typer.echo(held[key] if held[key] is not None else "")
            return

    if as_json:
        typer.echo(json.dumps(held, indent=2))
        return
    for name, held_value in held.items():
        typer.echo(f"{name}\t{held_value if held_value is not None else ''}")


@app.command()
def sql(
    statement: str = typer.Argument(..., help="One reading statement, e.g. \"SELECT title FROM papers\"."),
    library_dir: Path = typer.Option(None, "--library", "-o", help="Library folder."),
    limit: int = typer.Option(
        200, "--limit", "-n", min=0, help="Most rows to show; 0 for all."
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Print records instead of a table, for a program to read."
    ),
) -> None:
    """Query the library database directly, for what no other command reports.

    The commands above answer the questions worth having a command for. This is
    the rest of the database: when a document was filed, how large it is, how
    many pages were read, and the page text banked in `model_answers`.

    Only a single reading statement is accepted, which is a guard against a
    query meant to count documents deleting them — not a sandbox. The tables
    are `papers`, `paper_tags`, `paper_authors`, `paper_keywords`,
    `paper_attributes`, and `model_answers`; `DESCRIBE <table>` shows the
    columns of any of them.

    Opening the file directly is not an alternative while a watcher is running:
    DuckDB allows one process, and it refuses a second connection even to read.
    """
    settings = _settings(None, library_dir)
    with _reading(settings.output_dir) as library:
        try:
            # One more than will be shown, which is how the cap is noticed.
            columns, rows = library.db.select(
                statement, limit=limit + 1 if limit else None
            )
        except ValueError as err:
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=2) from err
        except Exception as err:  # whatever DuckDB made of the statement
            typer.echo(f"error: {err}", err=True)
            raise typer.Exit(code=1) from err

    capped = bool(limit) and len(rows) > limit
    shown = rows[:limit] if capped else rows

    if as_json:
        typer.echo(
            json.dumps(
                [dict(zip(columns, row)) for row in shown],
                indent=2,
                default=str,
            )
        )
    else:
        typer.echo("\t".join(columns))
        for row in shown:
            typer.echo("\t".join("" if cell is None else str(cell) for cell in row))
        typer.echo(f"\n{len(shown)} row(s)")
    if capped:
        typer.echo(
            f"more than {limit} rows matched; add a LIMIT, "
            "or pass --limit 0 for all of them",
            err=True,
        )


def _report(library: Library, papers: Sequence[Paper], *, as_json: bool) -> None:
    """Show what was found, either to a person or to whatever called this."""
    if as_json:
        # One query for the whole page rather than one per document: `list
        # --json` describes the entire library, and each record already costs
        # three queries to hydrate.
        held = library.db.attributes_for([paper.file_id for paper in papers])
        # And one read of the bibliographies for the whole page, for the same
        # reason: `list --json` describes the entire library, and re-reading
        # every `bib.toml` per document would read each of them once per row.
        citing = bibs.citations(library.root)
        typer.echo(
            json.dumps(
                [
                    _describe(
                        library,
                        paper,
                        held.get(paper.file_id, {}),
                        citing.get(paper.file_id, []),
                    )
                    for paper in papers
                ],
                indent=2,
            )
        )
        return
    for paper in papers:
        tags = " / ".join(paper.tags) or "-"
        typer.echo(f"{paper.file_id}  {tags:<40}  {paper.title or paper.original_name}")
    typer.echo(f"\n{len(papers)} document(s) in {library.root}")


def _describe(
    library: Library,
    paper: Paper,
    attributes: dict[str, str | None] | None = None,
    citing: "Sequence[bibs.Citation] | None" = None,
) -> dict:
    """One document as a record, with the paths that lead to it.

    Paths are absolute because the caller is not standing anywhere in
    particular, and a record whose file cannot be opened from it is only half
    an answer.

    `attributes` and `citing` are passed in when the caller has already gathered
    them for a whole page of results; left out, this gathers the one document's.
    """
    return {
        "id": paper.file_id,
        "title": paper.title,
        "authors": paper.authors,
        "year": paper.year,
        "category": "/".join(paper.tags),
        "tags": paper.tags,
        "keywords": paper.keywords,
        "document": str(library.store_path(paper).resolve()),
        "folder": str(library.document_dir(paper).resolve()),
        "notes": [str(entry.resolve()) for entry in library.notes(paper)],
        "original_name": paper.original_name,
        "from_page_images": paper.from_page_images,
        "filed_at": _timestamp(paper.created_at_ms),
        "updated_at": _timestamp(paper.updated_at_ms),
        "size_bytes": paper.size_bytes,
        "pages_read": paper.pages_read,
        "attributes": (
            library.db.attributes(paper.file_id) if attributes is None else attributes
        ),
        "cited_by": _cited_by(
            bibs.citations_of(library.root, paper.file_id)
            if citing is None
            else citing
        ),
    }


def _timestamp(milliseconds: int | None) -> str | None:
    """A recorded time as UTC ISO 8601, which is the same everywhere it is read."""
    if milliseconds is None:
        return None
    moment = datetime.fromtimestamp(milliseconds / 1000, tz=timezone.utc)
    return moment.replace(microsecond=0).isoformat()


def _watch_entry(name: str | None) -> WatchEntry | None:
    """The declared watch a command should act on, if the registry names one."""
    try:
        registry = load_registry()
    except RegistryError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err
    return registry.get(name) if name else registry.default()


def _resolved_library(library_dir: Path | None, watch_name: str | None = None) -> Path | None:
    """Where a command should look, when it was not told.

    CLI beats the environment beats the registry, which is the order the rest of
    the settings already resolve in.
    """
    if library_dir is not None:
        return library_dir
    if (from_env := os.environ.get("SYP_OUTPUT")):
        # Named, just not on the command line. Returning None here left callers
        # that ask "is a watcher serving this library?" unable to answer, so a
        # command with SYP_OUTPUT set never found the watcher that was serving it.
        return Path(from_env).expanduser()
    try:
        entry = _watch_entry(watch_name)
    except typer.Exit:
        raise
    return entry.library_dir if entry else None


def _settings(input_dir: Path | None, library_dir: Path | None, watch_name: str | None = None):
    try:
        return resolve_settings(input_dir, _resolved_library(library_dir, watch_name))
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err


def _build_settings(
    input_dir: Path | None,
    library_dir: Path | None,
    recursive: bool | None,
    page_cutoff: int | None,
    batch_size: int | None,
    model: str | None,
    max_file_size_mb: int | None = None,
):
    """Settings alone, for a caller that does not want a key resolved yet."""
    try:
        return resolve_settings(
            input_dir,
            _resolved_library(library_dir),
            recursive=recursive,
            page_cutoff=page_cutoff,
            keyword_batch_size=batch_size,
            model=model,
            max_file_size_mb=max_file_size_mb,
        )
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err


def _build(
    input_dir: Path | None,
    library_dir: Path | None,
    recursive: bool | None,
    page_cutoff: int | None,
    batch_size: int | None,
    model: str | None,
    max_file_size_mb: int | None = None,
):
    settings = _build_settings(
        input_dir, library_dir, recursive, page_cutoff, batch_size, model, max_file_size_mb
    )
    try:
        return settings, OpenAiClient(
            resolve_api_key(),
            settings.model,
            budget=Budget(),
            max_retries=env_int("SYP_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES),
            timeout_seconds=env_float(
                "SYP_LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS
            ),
        )
    except ConfigError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=2) from err


def main() -> None:
    app()


if __name__ == "__main__":
    main()

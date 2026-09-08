"""Showing that something slow is still going."""

from __future__ import annotations

import threading
import time

import pytest

from sortyourpaperya.waiting import elapsed, wait_for


def test_the_work_runs_and_its_value_comes_back() -> None:
    assert wait_for(lambda: 6 * 7, lambda _seconds: None) == 42


def test_something_is_always_said_even_about_quick_work() -> None:
    """A flash is a better answer than a pause nobody can read."""
    seen: list[float] = []

    wait_for(lambda: None, seen.append)

    assert seen, "nothing was drawn at all"
    assert seen[0] == 0.0, "the first draw does not wait for the first tick"


def test_a_slow_job_is_drawn_more_than_once_and_the_clock_moves() -> None:
    seen: list[float] = []

    wait_for(lambda: time.sleep(0.6), seen.append, tick=0.1)

    assert len(seen) > 2, f"drawn {len(seen)} time(s): a still screen reads as hung"
    assert seen == sorted(seen) and seen[-1] >= 0.5


def test_a_failure_is_raised_on_the_calling_thread() -> None:
    """So a caller that already handles it keeps handling it."""

    def boom():
        raise ValueError("rate limited")

    with pytest.raises(ValueError, match="rate limited"):
        wait_for(boom, lambda _seconds: None)


def test_the_drawing_stays_on_the_calling_thread() -> None:
    """`rich` allows one live display, so the work is what moves, not the draw."""
    drew_on: set[int] = set()

    wait_for(
        lambda: time.sleep(0.3),
        lambda _seconds: drew_on.add(threading.get_ident()),
        tick=0.05,
    )

    assert drew_on == {threading.get_ident()}


def test_a_duration_reads_the_way_someone_would_say_it() -> None:
    assert elapsed(0) == "0s"
    assert elapsed(3.2) == "3s"
    assert elapsed(59.4) == "59s"
    assert elapsed(75) == "1m15s"
    assert elapsed(605) == "10m05s"

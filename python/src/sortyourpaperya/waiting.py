"""Showing that something slow is still going.

A request to the model takes seconds, and a screen that does not move for
seconds is indistinguishable from one that has hung. The difference matters
most exactly where it is least visible: after a confirmation, where the person
has just agreed to spend something and is now watching nothing happen.

The work goes to a thread and the drawing stays on the one that was already
drawing. That is the whole design, and it is the way round it is for a reason:
`rich` refuses a second live display inside a first, so a picker mid-`Live`
cannot be redrawn from anywhere but its own loop -- and a spinner that has to
own the terminal is no use to a screen that already does.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, TypeVar

T = TypeVar("T")

# Slow enough not to redraw a terminal for no reason, fast enough that a person
# looking at it sees a number move rather than wondering whether it will.
TICK_SECONDS = 0.25


def wait_for(
    work: Callable[[], T],
    render: Callable[[float], None],
    tick: float = TICK_SECONDS,
) -> T:
    """Run `work()`, calling `render(elapsed)` every `tick` until it returns.

    `render` is called at least once before the work can finish, so something is
    always said even about work that turns out to be quick -- a flash is a
    better answer than a pause nobody can read.

    Whatever `work` raises is raised here, from the calling thread, so a caller
    that already handles a failure keeps handling it and this stays invisible in
    every path but the slow one.
    """
    box: dict[str, object] = {}

    def run() -> None:
        try:
            box["value"] = work()
        except BaseException as err:  # re-raised below, on the calling thread
            box["error"] = err

    # A daemon thread so a `ctrl-c` at the picker is not held up by a request
    # nobody is waiting for any more.
    thread = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    thread.start()

    render(0.0)
    while thread.is_alive():
        thread.join(tick)
        render(time.monotonic() - started)

    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["value"]  # type: ignore[return-value]


def elapsed(seconds: float) -> str:
    """A duration as someone reading a progress line would say it."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{int(seconds) // 60}m{int(seconds) % 60:02d}s"

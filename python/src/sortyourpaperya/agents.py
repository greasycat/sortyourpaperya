"""Asking a coding agent's CLI one question, and streaming what it answers.

`claude`, `agy`, and `pi` each run a prompt without a terminal and print JSON
lines as they go. This is the one place that knows how each is started and what
its lines mean; a caller sees text arriving, then the finished answer.

**Every agent runs with no tools.** What it is asked about is a PDF somebody
else wrote, and a PDF can carry instructions. An agent that could read files or
run commands would be carrying them out with this user's permissions, and only
one of the three confines its file tools to a folder. So the text it needs is in
the message, and there is nothing for it to act with.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import tempfile
from dataclasses import dataclass
from typing import AsyncIterator, Callable

# One line can hold a whole answer, and asyncio's default limit is 64 KB.
LINE_LIMIT = 32 * 1024 * 1024

# A question about a page is answered in seconds. This is for one that never is.
TIMEOUT_SECONDS = 600.0


class AgentError(RuntimeError):
    """Raised when an agent cannot be run, or did not answer."""


@dataclass(frozen=True)
class Said:
    """One thing an agent's output said.

    `text` is a piece to append. `answer` is the whole answer so far as the
    agent itself states it, and replaces the pieces: an agent that says
    something, thinks again, and answers has only answered once.
    """

    text: str = ""
    answer: str | None = None


@dataclass(frozen=True)
class Agent:
    """How one CLI is run, and how its output is read."""

    name: str
    argv: tuple[str, ...]
    encode: Callable[[str], str]
    read: Callable[[dict], Said | None]

    @property
    def installed(self) -> bool:
        return shutil.which(self.name) is not None


def _read_claude(event: dict) -> Said | None:
    if event.get("type") == "stream_event":
        delta = (event.get("event") or {}).get("delta") or {}
        if delta.get("type") == "text_delta":
            return Said(text=delta.get("text") or "")
    if event.get("type") == "result":
        if event.get("is_error") or event.get("subtype") != "success":
            raise AgentError(str(event.get("result") or event.get("subtype")))
        return Said(answer=event.get("result") or "")
    return None


def _read_agy(event: dict) -> Said | None:
    if event.get("event") == "step_update":
        step = event.get("step_update") or {}
        if step.get("step_type") == "agent_response" and step.get("text_delta"):
            return Said(text=step["text_delta"])
    if event.get("event") == "result":
        result = event.get("result") or {}
        if result.get("status") != "SUCCESS":
            raise AgentError(str(result.get("error") or result.get("status")))
        return Said(answer=result.get("response") or "")
    return None


def _read_pi(event: dict) -> Said | None:
    if event.get("type") == "message_update":
        update = event.get("assistantMessageEvent") or {}
        if update.get("type") == "text_delta":
            return Said(text=update.get("delta") or "")
    if event.get("type") == "message_end":
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            return None
        # pi exits 0 on a failed response, so this is the only place it shows.
        if message.get("stopReason") in ("error", "aborted"):
            raise AgentError(str(message.get("errorMessage") or message["stopReason"]))
        return Said(
            answer="".join(
                block.get("text") or ""
                for block in message.get("content") or []
                if block.get("type") == "text"
            )
        )
    return None


# `--sandbox` alone does not hold agy: run headless it defaults to a mode that
# reads outside its folder, writes files, and runs commands. A deny rule applies
# in every mode, and `--settings` lasts for the one run.
_AGY_SETTINGS = json.dumps(
    {
        "toolPermission": "strict",
        "permissions": {
            "allow": [],
            "ask": [],
            "deny": [
                f"{action}(*)"
                for action in (
                    "command",
                    "read_file",
                    "write_file",
                    "read_url",
                    "execute_url",
                    "download_url",
                    "mcp",
                    "unsandboxed",
                )
            ],
        },
    }
)

AGENTS = {
    agent.name: agent
    for agent in (
        Agent(
            name="claude",
            argv=(
                "claude", "-p", "--safe-mode", "--tools", "", "--strict-mcp-config",
                "--no-session-persistence", "--output-format", "stream-json",
                "--verbose", "--include-partial-messages",
            ),
            encode=lambda message: message,
            read=_read_claude,
        ),
        Agent(
            name="agy",
            # Not `--mode plan`, which writes a plan and asks for approval
            # instead of answering.
            argv=(
                "agy", "--sandbox", "--disable-slash-commands",
                "--mode", "accept-edits", "--settings", _AGY_SETTINGS,
                "--input-format", "stream-json", "--output-format", "stream-json",
                "-p", "",
            ),
            # On stdin rather than after `-p`: Linux caps one argument at 128 KB.
            encode=lambda message: json.dumps(
                {"event": "user", "message": {"content": message}}
            )
            + "\n",
            read=_read_agy,
        ),
        Agent(
            name="pi",
            argv=(
                "pi", "-p", "--mode", "json", "--no-session", "--no-tools", "--no-mcp",
                "--no-skills", "--no-extensions", "--no-context-files", "--no-approve",
            ),
            encode=lambda message: message,
            read=_read_pi,
        ),
    )
}
DEFAULT_AGENT = "claude"


def resolve_agent(name: str | None = None) -> Agent:
    """The agent to ask: the one named, else `SYP_READER_AGENT`, else claude.

    One that is not installed is refused rather than swapped for one that is:
    they bill different accounts.

    Raises:
        AgentError: if there is no such agent, or it is not on PATH.
    """
    chosen = (name or os.environ.get("SYP_READER_AGENT") or DEFAULT_AGENT).strip()
    if chosen not in AGENTS:
        raise AgentError(f"no agent named {chosen!r}; one of: {', '.join(AGENTS)}")
    agent = AGENTS[chosen]
    if not agent.installed:
        others = [other.name for other in AGENTS.values() if other.installed]
        hint = f" Installed: {', '.join(others)}." if others else ""
        raise AgentError(f"{chosen} is not on PATH.{hint}")
    return agent


async def ask(
    agent: Agent,
    message: str,
    *,
    model: str | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> AsyncIterator[Said]:
    """Ask `agent` one question, yielding text as it comes and the answer last.

    The process is killed, with whatever it started, when the caller stops
    listening: an abandoned question should not go on being paid for.

    Raises:
        AgentError: if it cannot be started, fails, says nothing, or takes
            longer than `timeout` seconds.
    """
    argv = [*agent.argv, *(["--model", model] if model else [])]
    # An empty folder of its own, so no project's instructions are picked up.
    with tempfile.TemporaryDirectory(prefix="sypy-reader-") as folder:
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=folder,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=LINE_LIMIT,
                start_new_session=True,
            )
        except OSError as err:
            raise AgentError(f"could not run {agent.name}: {err}") from err

        # Beside the reading, not before it: a pipe nobody drains fills up, and
        # then neither side moves.
        feeding = asyncio.create_task(_feed(process, agent.encode(message)))
        complaints = asyncio.create_task(process.stderr.read())
        pieces: list[str] = []
        answer: str | None = None
        try:
            async with asyncio.timeout(timeout):
                async for line in process.stdout:
                    said = _parse(agent, line)
                    if said is None:
                        continue
                    if said.answer is not None:
                        answer = said.answer
                    else:
                        pieces.append(said.text)
                        yield said
                status = await process.wait()
                stderr = (await complaints).decode("utf-8", "replace").strip()
        except TimeoutError as err:
            raise AgentError(f"{agent.name} had not answered after {timeout:.0f}s") from err
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            feeding.cancel()
            complaints.cancel()

        if status != 0:
            raise AgentError(f"{agent.name} exited with status {status}: {stderr[-800:]}")
        whole = (answer or "".join(pieces)).strip()
        if not whole:
            raise AgentError(f"{agent.name} answered nothing. {stderr[-800:]}".strip())
        yield Said(answer=whole)


async def _feed(process: asyncio.subprocess.Process, message: str) -> None:
    # One that quit before reading says why in its status and on stderr.
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):
        process.stdin.write(message.encode("utf-8", "replace"))
        await process.stdin.drain()
    process.stdin.close()


def _parse(agent: Agent, line: bytes) -> Said | None:
    try:
        event = json.loads(line)
    except ValueError:
        return None  # a stray notice between events
    if not isinstance(event, dict):
        return None
    try:
        return agent.read(event)
    except AgentError as err:
        raise AgentError(f"{agent.name}: {err}") from err

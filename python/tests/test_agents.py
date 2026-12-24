"""Running an agent's CLI: what each one says, and what none may do."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from sortyourpaperya.agents import AGENTS, AgentError, Said, ask, resolve_agent


def install(folder: Path, monkeypatch, name: str, body: str) -> None:
    """Put an executable called `name` first on PATH, running `body`."""
    folder.mkdir(exist_ok=True)
    script = folder / name
    script.write_text(f"#!{sys.executable}\nimport json, os, sys, time\n{body}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder), prepend=os.pathsep)


def lines(*events: dict) -> str:
    return "\n".join(f"print({json.dumps(json.dumps(event))}, flush=True)" for event in events)


def claude_says(text: str) -> str:
    delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
    return "sys.stdin.read()\n" + lines(
        {"type": "stream_event", "event": delta},
        {"type": "result", "subtype": "success", "is_error": False, "result": text},
    )


# Trimmed from what each CLI printed, or for pi from its docs/json.md.
TRANSCRIPTS = {
    "claude": [
        {"type": "system", "subtype": "init"},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hm"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "for"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ty-two"}}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "forty-two"},
    ],
    "agy": [
        {"event": "init", "init": {}},
        {"event": "step_update", "step_update": {"step_type": "user_input", "state": "DONE"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "for"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "ty-two"}},
        {"event": "result", "result": {"status": "SUCCESS", "response": "forty-two\n"}},
    ],
    "pi": [
        {"type": "session", "version": 3},
        {"type": "message_end", "message": {"role": "user", "content": "the question"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "for"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "ty-two"}},
        {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "forty-two"}]}},
        {"type": "agent_settled", "aborted": False},
    ],
}

FAILURES = {
    "claude": {"type": "result", "subtype": "success", "is_error": True, "result": "out of credit"},
    "agy": {"event": "result", "result": {"status": "ERROR", "error": "out of credit"}},
    "pi": {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "out of credit"}},
}


async def _all(agent: str, message: str = "why?", **kwargs) -> list[Said]:
    return [said async for said in ask(AGENTS[agent], message, **kwargs)]


@pytest.mark.parametrize("name", AGENTS)
async def test_the_answer_streams_and_then_arrives_whole(name, tmp_path, monkeypatch) -> None:
    install(tmp_path / "bin", monkeypatch, name, "sys.stdin.read()\n" + lines(*TRANSCRIPTS[name]))

    said = await _all(name)

    assert [piece.text for piece in said[:-1]] == ["for", "ty-two"]
    assert said[-1].answer == "forty-two"


@pytest.mark.parametrize("name", AGENTS)
async def test_a_failure_the_agent_reports_is_an_error(name, tmp_path, monkeypatch) -> None:
    """Each can exit 0 having answered nothing, so the status is not enough."""
    install(tmp_path / "bin", monkeypatch, name, "sys.stdin.read()\n" + lines(FAILURES[name]))

    with pytest.raises(AgentError, match="out of credit"):
        await _all(name)


async def test_an_agent_that_dies_says_what_it_said(tmp_path, monkeypatch) -> None:
    install(tmp_path / "bin", monkeypatch, "pi", "sys.exit('No API key found')")

    with pytest.raises(AgentError, match="No API key found"):
        await _all("pi", "x" * 1_000_000)  # more than a pipe holds, never read


async def test_a_long_message_and_a_long_line_both_get_through(tmp_path, monkeypatch) -> None:
    echo = (
        "text = json.loads(sys.stdin.readline())['message']['content']\n"
        "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': text}}))"
    )
    install(tmp_path / "bin", monkeypatch, "agy", echo)
    message = "é\n" * 200_000 + "end"

    assert (await _all("agy", message))[-1].answer == message


async def test_a_question_nobody_is_waiting_for_is_killed(tmp_path, monkeypatch) -> None:
    pid_file = tmp_path / "pid"
    install(
        tmp_path / "bin",
        monkeypatch,
        "claude",
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        + lines(TRANSCRIPTS["claude"][2])
        + "\ntime.sleep(50)",
    )
    asking = ask(AGENTS["claude"], "why?")
    await anext(asking)
    await asking.aclose()

    pid = int(pid_file.read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.02)
    pytest.fail("the agent is still running")


async def test_an_agent_that_never_answers_is_given_up_on(tmp_path, monkeypatch) -> None:
    install(tmp_path / "bin", monkeypatch, "claude", "time.sleep(50)")

    with pytest.raises(AgentError, match="had not answered"):
        await _all("claude", timeout=0.3)


async def test_the_model_is_passed_on(tmp_path, monkeypatch) -> None:
    install(
        tmp_path / "bin",
        monkeypatch,
        "claude",
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'result': ' '.join(sys.argv[-2:])}))",
    )

    assert (await _all("claude", model="haiku"))[-1].answer == "--model haiku"


def test_no_agent_is_given_tools() -> None:
    """The document is a stranger's, and may be addressed to the agent.

    Pinned flag by flag: agy's `--sandbox` alone still wrote files and ran
    commands when it was tried, so what looks like enough is not evidence.
    """
    claude, agy, pi = (AGENTS[name].argv for name in ("claude", "agy", "pi"))

    assert claude[claude.index("--tools") + 1] == ""
    assert {"--safe-mode", "--strict-mcp-config"} <= set(claude)
    assert {"--no-tools", "--no-mcp", "--no-extensions", "--no-approve"} <= set(pi)
    permissions = json.loads(agy[agy.index("--settings") + 1])["permissions"]
    assert permissions["allow"] == []
    assert {"command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "mcp(*)"} <= set(
        permissions["deny"]
    )


def test_an_agent_is_chosen_by_name_then_environment_then_default(tmp_path, monkeypatch) -> None:
    for name in AGENTS:
        install(tmp_path / "bin", monkeypatch, name, "")
    monkeypatch.delenv("SYP_READER_AGENT", raising=False)
    assert resolve_agent().name == "claude"
    monkeypatch.setenv("SYP_READER_AGENT", "agy")
    assert resolve_agent().name == "agy"
    assert resolve_agent("pi").name == "pi"
    with pytest.raises(AgentError, match="claude, agy, pi"):
        resolve_agent("gpt")


def test_a_missing_agent_is_not_swapped_for_another(tmp_path, monkeypatch) -> None:
    install(tmp_path / "bin", monkeypatch, "claude", "")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))

    with pytest.raises(AgentError, match="agy is not on PATH. Installed: claude"):
        resolve_agent("agy")

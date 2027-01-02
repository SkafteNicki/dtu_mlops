"""Write three weeks of made-up coding agent history, in the formats opencode and Claude Code use on disk.

Nothing in it is real, so you can show it to any model and use it to test your observer:

    uv run make_history.py

This creates `history/opencode/opencode.db` and `history/claude-code/projects/<folder>/<session>.jsonl`. The random
numbers are seeded, so everyone gets the same history, and `check_observer.py` knows what is in it.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

START = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)  # a Monday
SYSTEM_PROMPT = 8_600  # tokens of system prompt and tool definitions, sent with every call
CACHE_LIFETIME = timedelta(hours=1)
HOME = "/home/student/"
MODELS = {"opencode": "deepseek-v4.1-flash-free", "claude-code": "claude-sonnet-5-5"}


@dataclass
class Tool:
    """One tool call and its result. A call to a subagent carries the subagent's session."""

    name: str
    args: dict
    result: str
    exit_code: int | None = None  # shell commands only
    error: bool = False  # the tool itself failed, for example because a file does not exist
    seconds: float = 0.3
    subagent: Session | None = None

    @property
    def failed(self) -> bool:
        """Return True if the tool failed, or ran a command that failed."""
        return self.error or bool(self.exit_code)


@dataclass
class Call:
    """One call to the model: what it thought and said, the tools it asked for, and the tokens it used."""

    text: str
    tools: list[Tool] = field(default_factory=list)
    thinking: str = ""
    start: datetime = START
    end: datetime = START
    input: int = 0  # new input, not served from the cache
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0  # without reasoning
    reasoning: int = 0


@dataclass
class Turn:
    """One prompt and all the model calls it took to answer it."""

    prompt: str
    calls: list[Call]
    pause: timedelta = timedelta(minutes=2)  # how long the user waited before writing the prompt


@dataclass
class Session:
    """A conversation with an agent, started in one folder."""

    harness: str
    project: str
    title: str
    start: datetime
    turns: list[Turn]
    parent: Session | None = None
    id: str = ""

    @property
    def calls(self) -> list[Call]:
        """Return all model calls of the session, without those of its subagents."""
        return [call for turn in self.turns for call in turn.calls]


# --- what happens in the sessions ------------------------------------------------------------------------------------
def source(rng: random.Random, lines: int) -> str:
    """Return something that looks like the content of a Python file."""
    names = ["load", "transform", "predict", "validate", "collate", "resize", "normalise", "export"]
    return "\n".join(
        f"{i:>4}  def {rng.choice(names)}_{i}(batch): return [x * {rng.random():.3f} for x in batch]"
        for i in range(1, lines + 1)
    )


def server_log(rng: random.Random, lines: int) -> str:
    """Return a long, useless server log."""
    return "\n".join(
        f"2027-01-13T{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z INFO api "
        f"req={rng.getrandbits(40):010x} latency_ms={rng.randrange(5, 300)} status=200 path=/predict"
        for _ in range(lines)
    )


def read(rng: random.Random, path: str, lines: int = 60) -> Tool:
    """Return a call that reads a file."""
    return Tool("read", {"path": path}, source(rng, lines), seconds=0.05)


def shell(command: str, result: str, exit_code: int = 0, seconds: float = 2.0) -> Tool:
    """Return a call that runs a shell command."""
    return Tool("shell", {"command": command}, result, exit_code=exit_code, seconds=seconds)


TASKS = [
    ("Add a {} endpoint to the API", "src/api.py"),
    ("Write tests for the {} function", "tests/test_data.py"),
    ("Explain how {} works in this project", "src/model.py"),
    ("Refactor the {} code into its own module", "src/data.py"),
    ("Fix the type hints of the {} module", "src/train.py"),
]
TOPICS = ["batch prediction", "preprocessing", "drift", "checkpoint loading", "logging", "image resizing"]


def ordinary_session(rng: random.Random, harness: str, project: str, start: datetime) -> Session:
    """Return a session where nothing special happens."""
    topic = rng.choice(TOPICS)
    turns = []
    for _ in range(rng.randint(1, 4)):
        task, path = rng.choice(TASKS)
        calls = [Call(f"I will look at `{path}` first.", [read(rng, path, rng.randint(30, 160)) for _ in range(2)])]
        for _ in range(rng.randint(1, 6)):
            edit = Tool("edit", {"path": path, "old": "return x", "new": source(rng, 3)}, "Edit applied.")
            passed = rng.random() < 0.8
            test = shell("uv run pytest", "12 passed" if passed else "1 failed, 11 passed", 0 if passed else 1, 4.0)
            calls.append(Call("Next step.", [rng.choice([edit, test, read(rng, path)])], "I need to check this."))
        if rng.random() < 0.15:
            missing = Tool("read", {"path": "src/utils.py"}, "File not found: src/utils.py", error=True)
            calls.append(Call("I will check the helpers too.", [missing]))
        calls.append(Call(f"Done. I changed `{path}` and the tests pass."))
        turns.append(Turn(task.format(topic) + ".", calls, timedelta(minutes=rng.randint(1, 20))))
    return Session(harness, project, turns[0].prompt.rstrip("."), start, turns)


def stuck_session(rng: random.Random, harness: str, start: datetime) -> Session:
    """Return a session where the agent runs the same failing command again and again."""
    error = "ModuleNotFoundError: No module named 'evidently'\n1 error during collection"
    attempts = [
        Call("The tests still fail. I will run them again.", [shell("uv run pytest tests/test_drift.py", error, 1, 3)])
        for _ in range(14)
    ]
    calls = [Call("I will read the test first.", [read(rng, "tests/test_drift.py", 80)]), *attempts]
    calls.append(Call("The drift test is written and should pass once the environment is set up."))
    turn = Turn("Write a test for the drift job and make sure that it passes.", calls)
    return Session(harness, "rps_api", "Test for the drift job", start, [turn])


def log_session(rng: random.Random, harness: str, start: datetime) -> Session:
    """Return a session where a large file is read early and stays in the context."""
    log = Tool("read", {"path": "logs/server.log"}, server_log(rng, 1900), seconds=0.1)
    first = [Call("I will read the log.", [log]), Call("The API answered every request with status 200.")]
    turns = [Turn("Are there any errors in logs/server.log?", first)]
    for topic in TOPICS:
        calls = [Call("Let me look.", [read(rng, "src/api.py")], "Where is this?") for _ in range(5)]
        turns.append(Turn(f"Thanks. Now add docstrings to the {topic} functions.", [*calls, Call("Done.")]))
    return Session(harness, "rps_api", "Errors in the server log", start, turns)


def lunch_session(rng: random.Random, harness: str, start: datetime) -> Session:
    """Return a session where the user comes back after the cache has expired."""
    steps = ["download", "clean", "split", "augment", "load"]
    files = ["main", "config", "checks", "io"]
    work = [Call(f"Now the {step} step.", [read(rng, f"src/{step}/{f}.py", 220) for f in files]) for step in steps]
    later = [Call("Updating the docstring.", [read(rng, "src/download/main.py", 20)]), Call("Done.")]
    turns = [
        Turn("Explain the data pipeline to me, step by step.", [*work, Call("The pipeline has five steps.")]),
        Turn("Great, write that down in the README.", [Call("Done.")]),
        Turn("Fix the typo in the docstring of the download step.", later, pause=timedelta(hours=2, minutes=10)),
    ]
    return Session(harness, "mlops_project", "Explain the data pipeline", start, turns)


def delegating_session(rng: random.Random, harness: str, start: datetime) -> Session:
    """Return a session where subagents do almost all of the work."""
    parent = Session(harness, "mlops_project", "Where is the configuration read?", start, [])
    tools = []
    for area in ["training", "deployment", "monitoring"]:
        calls = [Call("Searching.", [read(rng, f"src/{area}_{i}.py", 200)]) for i in range(12)]
        prompt = f"Find every place in the {area} code that reads the configuration."
        turn = Turn(prompt, [*calls, Call("Found 1 place.")], timedelta(0))
        child = Session(harness, "mlops_project", f"Search the {area} code", start, [turn], parent=parent)
        args = {"description": child.title, "prompt": prompt}
        tools.append(Tool("subagent", args, "Found 1 place: src/config.py", subagent=child))
    calls = [Call("I will search the three parts of the code in parallel.", tools), Call("It is `src/config.py`.")]
    parent.turns = [Turn("Where do we read the configuration file?", calls)]
    return parent


# --- time and tokens --------------------------------------------------------------------------------------------------
def n_tokens(text: str) -> int:
    """Estimate the number of tokens in a text (about 4 characters per token)."""
    return len(text) // 4 + 4


def simulate(rng: random.Random, session: Session) -> None:
    """Fill in when each call happened and the tokens it used: every call sends the whole conversation again."""
    now, cached, last_call = session.start, 0, session.start
    new = SYSTEM_PROMPT  # the part of the conversation the model has not seen before
    for turn in session.turns:
        now += turn.pause
        new += n_tokens(turn.prompt)
        for call in turn.calls:
            if now - last_call > CACHE_LIFETIME:
                cached, new = 0, cached + new  # the provider has thrown the cache away
            call.cache_read = cached
            if session.harness == "claude-code":
                call.input, call.cache_write = 3, new
            else:
                call.input = new
            call.reasoning = n_tokens(call.thinking) * rng.randint(2, 12) if call.thinking else 0
            call.output = n_tokens(call.text) + sum(n_tokens(json.dumps(tool.args)) for tool in call.tools)
            call.start, last_call = now, now
            call.end = now + timedelta(seconds=round(1 + (call.output + call.reasoning) / 60 + rng.random() * 3, 3))
            now = call.end
            for tool in call.tools:
                if tool.subagent:
                    tool.subagent.start = now
                    simulate(rng, tool.subagent)
                    tool.seconds = (tool.subagent.calls[-1].end - now).total_seconds()
            now += timedelta(seconds=max((tool.seconds for tool in call.tools), default=0))
            cached += new
            new = call.output + call.reasoning + sum(n_tokens(tool.result) for tool in call.tools)


def build_history() -> list[Session]:
    """Return all sessions, including those of subagents, in the order they started."""
    rng = random.Random(2476)  # noqa: S311
    sessions = []
    for i, harness in enumerate(MODELS):
        morning = START + timedelta(hours=1 + i)
        sessions.append(lunch_session(rng, harness, morning + timedelta(days=8)))
        sessions.append(stuck_session(rng, harness, morning + timedelta(days=9)))
        sessions.append(log_session(rng, harness, morning + timedelta(days=10)))
        sessions.append(delegating_session(rng, harness, morning + timedelta(days=15)))
    for day in range(19):
        if day % 7 > 4:
            continue  # the weekend
        for _ in range(rng.randint(1, 4)):
            harness = rng.choice(["opencode", "opencode", "claude-code"])
            project = rng.choice(["mlops_project", "mlops_project", "rps_api", "practice_project"])
            start = START + timedelta(days=day, minutes=rng.randint(0, 540))
            sessions.append(ordinary_session(rng, harness, project, start))
    for session in sessions:
        simulate(rng, session)
    sessions += [tool.subagent for s in sessions for call in s.calls for tool in call.tools if tool.subagent]
    sessions.sort(key=lambda session: session.start)
    for number, session in enumerate(sessions, start=1):
        session.id = f"ses_{number:04d}"
    return sessions


def totals(sessions: list[Session], harness: str) -> dict[str, int]:
    """Return the numbers an observer should find in the history of one harness."""
    chosen = [session for session in sessions if session.harness == harness]
    calls = [call for session in chosen for call in session.calls]
    tools = [tool for call in calls for tool in call.tools]
    return {
        "sessions": sum(session.parent is None for session in chosen),
        "subagents": sum(session.parent is not None for session in chosen),
        "model_calls": len(calls),
        "input": sum(call.input for call in calls),
        "cache_read": sum(call.cache_read for call in calls),
        "cache_write": sum(call.cache_write for call in calls),
        "output": sum(call.output + call.reasoning for call in calls),
        "tool_calls": len(tools),
        "failed_tool_calls": sum(tool.failed for tool in tools),
    }


# --- writing the two formats ------------------------------------------------------------------------------------------
OPENCODE_SCHEMA = """
create table session_v2 (id text primary key, project_id text, parent_id text, slug text, directory text, title text,
    version text, cost real, tokens_input integer, tokens_output integer, tokens_reasoning integer,
    tokens_cache_read integer, tokens_cache_write integer, agent text, model text, time_created integer,
    time_updated integer);
create table session_message (id text primary key, session_id text, type text, seq integer, time_created integer,
    time_updated integer, data text);
create table session_part (message_id text, session_id text, ordinal integer, type text, call_id text,
    time_created integer, time_updated integer, data text, primary key (message_id, ordinal));
"""


def ms(time: datetime) -> int:
    """Return a time in milliseconds since 1970, as opencode stores it."""
    return round(time.timestamp() * 1000)


def opencode_tool(tool: Tool, call_id: str, start: datetime) -> dict:
    """Return a tool call as opencode stores it: a command that failed still has the status `completed`."""
    state: dict = {"status": "error" if tool.error else "completed", "input": tool.args}
    if tool.error:
        state["error"] = {"type": "tool.execution", "message": tool.result}
    else:
        state["content"] = [{"type": "text", "text": tool.result}]
        state["metadata"] = {"truncated": False}
        if tool.exit_code is not None:
            state["content"].append({"type": "text", "text": f"Exit code: {tool.exit_code}"})
            state["metadata"]["exit"] = tool.exit_code
    time = {"created": ms(start), "ran": ms(start), "completed": ms(start + timedelta(seconds=tool.seconds))}
    return {"type": "tool", "id": call_id, "name": tool.name, "state": state, "time": time}


def write_opencode(sessions: list[Session], path: Path) -> None:
    """Write the sessions to a SQLite database with the tables of opencode 2 that matter here."""
    path.parent.mkdir(parents=True)
    connection = sqlite3.connect(path)
    connection.executescript(OPENCODE_SCHEMA)
    model = {"id": MODELS["opencode"], "providerID": "opencode"}
    for s in sessions:
        sums = [sum(getattr(call, key) for call in s.calls) for key in ("input", "output", "reasoning", "cache_read")]
        row = (s.id, s.project, s.parent.id if s.parent else None, s.id, HOME + s.project, s.title, "2.7.0", 0.0)
        row += (*sums, 0, "build", json.dumps(model), ms(s.start), ms(s.calls[-1].end))
        connection.execute(f"insert into session_v2 values ({','.join('?' * len(row))})", row)  # noqa: S608
        seq = 0
        for turn in s.turns:
            seq += 1
            created = ms(turn.calls[0].start) - 10
            data = json.dumps({"time": {"created": created}, "text": turn.prompt, "files": []})
            message = (f"msg_{s.id[4:]}_{seq:04d}", s.id, "user", seq, created, created, data)
            connection.execute("insert into session_message values (?,?,?,?,?,?,?)", message)
            for call in turn.calls:
                seq += 1
                message_id = f"msg_{s.id[4:]}_{seq:04d}"
                tokens = {"input": call.input, "output": call.output, "reasoning": call.reasoning}
                body = {
                    "time": {"created": ms(call.start), "completed": ms(call.end)},
                    "agent": "build",
                    "model": model,
                    "content": [],
                    "finish": "tool-calls" if call.tools else "stop",
                    "cost": 0,
                    "tokens": {**tokens, "cache": {"read": call.cache_read, "write": call.cache_write}},
                }
                message = (message_id, s.id, "assistant", seq, ms(call.start), ms(call.end), json.dumps(body))
                connection.execute("insert into session_message values (?,?,?,?,?,?,?)", message)
                parts: list[dict] = [{"type": "reasoning", "text": call.thinking}] if call.thinking else []
                parts.append({"type": "text", "text": call.text})
                parts += [opencode_tool(t, f"call_{message_id[4:]}_{i}", call.end) for i, t in enumerate(call.tools)]
                for i, part in enumerate(parts):
                    times = (ms(call.end), ms(call.end))
                    values = (message_id, s.id, i, part["type"], part.get("id"), *times, json.dumps(part))
                    connection.execute("insert into session_part values (?,?,?,?,?,?,?,?)", values)
    connection.commit()
    connection.close()


CLAUDE_TOOLS = {"read": "Read", "shell": "Bash", "edit": "Edit", "subagent": "Agent"}


def claude_lines(session: Session) -> Iterator[dict]:
    """Yield the lines of a transcript: one per block of an answer, each repeating the usage of the whole call."""
    number = 0

    def line(kind: str, time: datetime, message: dict) -> dict:
        nonlocal number
        number += 1
        entry = {
            "type": kind,
            "uuid": f"{session.id}-{number:04d}",
            "timestamp": time.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "sessionId": session.parent.id if session.parent else session.id,
            "cwd": HOME + session.project,
            "gitBranch": "main",
            "isSidechain": session.parent is not None,
            "message": message,
        }
        return entry | ({"agentId": session.id} if session.parent else {})

    for turn in session.turns:
        prompted = turn.calls[0].start - timedelta(milliseconds=10)
        yield line("user", prompted, {"role": "user", "content": turn.prompt})
        for call in turn.calls:
            message_id = f"msg_{session.id[4:]}_{number:04d}"
            blocks: list[dict] = [{"type": "thinking", "thinking": call.thinking}] if call.thinking else []
            blocks.append({"type": "text", "text": call.text})
            for i, tool in enumerate(call.tools):
                block = {"type": "tool_use", "id": f"toolu_{message_id[4:]}_{i}"}
                blocks.append(block | {"name": CLAUDE_TOOLS[tool.name], "input": tool.args})
            usage = {
                "input_tokens": call.input,
                "cache_read_input_tokens": call.cache_read,
                "cache_creation_input_tokens": call.cache_write,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": call.cache_write},
                "output_tokens": call.output + call.reasoning,
            }
            for i, block in enumerate(blocks):
                time = call.end - timedelta(milliseconds=len(blocks) - 1 - i)
                message = {"id": message_id, "role": "assistant", "model": MODELS["claude-code"], "content": [block]}
                yield line("assistant", time, message | {"usage": usage})
            for i, tool in enumerate(call.tools):
                block = {"type": "tool_result", "tool_use_id": f"toolu_{message_id[4:]}_{i}"}
                block |= {"content": tool.result, "is_error": tool.failed}
                time = call.end + timedelta(seconds=tool.seconds)
                yield line("user", time, {"role": "user", "content": [block]})


def write_claude_code(sessions: list[Session], folder: Path) -> None:
    """Write one JSON lines file per session, with subagents in a folder next to the session that started them."""
    for session in sessions:
        project = folder / (HOME + session.project).replace("/", "-").replace("_", "-")
        path = project / f"{session.id}.jsonl"
        if session.parent:
            path = project / session.parent.id / "subagents" / f"agent-{session.id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = list(claude_lines(session))
        if not session.parent:
            lines.append({"type": "ai-title", "aiTitle": session.title, "sessionId": session.id})
        path.write_text("".join(json.dumps(entry) + "\n" for entry in lines), encoding="utf-8")


def main() -> None:
    """Write the history to a folder, replacing an older copy."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("history"), help="folder to write to")
    out = parser.parse_args().out
    for harness in MODELS:
        shutil.rmtree(out / harness, ignore_errors=True)
    sessions = build_history()
    write_opencode([s for s in sessions if s.harness == "opencode"], out / "opencode" / "opencode.db")
    write_claude_code([s for s in sessions if s.harness == "claude-code"], out / "claude-code" / "projects")
    print(f"Wrote {len(sessions)} sessions to {out}/")


if __name__ == "__main__":
    main()

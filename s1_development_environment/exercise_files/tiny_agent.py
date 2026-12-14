# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.0"]
# ///
"""A minimal coding agent: an LLM plus a harness of about 130 lines.

Based on the blog post "The Emperor Has No Clothes" by Mihail Eric. The harness gives the model three tools (list,
read and edit files), runs the agent loop and keeps the conversation (the context) in a plain Python list. Unlike the
blog post, it uses the native tool calling of the model API instead of a text protocol, which free models follow more
reliably.

Run it from the folder you want the agent to work in, with a free OpenRouter API key in `OPENROUTER_API_KEY`:
`uv run tiny_agent.py` (add `--model <id>` to pick another model).
"""

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

# ---------------------------------------------------------------------------------------------------------------------
# Tools: plain Python functions. The model never touches the filesystem itself, it only asks the harness to call these.
# ---------------------------------------------------------------------------------------------------------------------


def list_files(path: str = ".") -> dict[str, Any]:
    """List the files and folders in a directory."""
    entries = sorted(Path(path).iterdir())
    return {"path": path, "files": [{"name": p.name, "type": "dir" if p.is_dir() else "file"} for p in entries]}


def read_file(path: str) -> dict[str, Any]:
    """Read the full content of a text file."""
    return {"path": path, "content": Path(path).read_text()}


def edit_file(path: str, old_str: str, new_str: str) -> dict[str, Any]:
    """Replace the first occurrence of old_str with new_str in a file. If old_str is empty, the file is overwritten."""
    file = Path(path)
    if old_str == "":
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(new_str)
        return {"path": path, "action": "written"}
    content = file.read_text()
    if old_str not in content:
        return {"path": path, "action": "old_str not found"}
    file.write_text(content.replace(old_str, new_str, 1))
    return {"path": path, "action": "edited"}


TOOLS = {"list_files": list_files, "read_file": read_file, "edit_file": edit_file}

# ---------------------------------------------------------------------------------------------------------------------
# Tool schemas: the harness describes every tool to the model as JSON, built from the signature and docstring.
# ---------------------------------------------------------------------------------------------------------------------


def tool_schema(fn: Any) -> dict[str, Any]:
    """Describe a tool function in the JSON format the model API expects."""
    params = inspect.signature(fn).parameters
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": fn.__doc__,
            "parameters": {
                "type": "object",
                "properties": {name: {"type": "string"} for name in params},
                "required": [name for name, p in params.items() if p.default is inspect.Parameter.empty],
            },
        },
    }


SYSTEM_PROMPT = f"You are a coding assistant working in {Path.cwd()}. Use the tools to inspect and edit files."

# ---------------------------------------------------------------------------------------------------------------------
# The harness: run the tools the model asks for.
# ---------------------------------------------------------------------------------------------------------------------


def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a single tool and return its result, or the error if it fails."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name}"}
    try:
        return TOOLS[name](**args)
    except Exception as e:  # noqa: BLE001, the error is sent back to the model so it can recover
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------------------------------------------------
# The agent loop: call the model, run the tools it asks for, append the results, repeat until it stops asking.
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Chat with the agent in the terminal."""
    parser = argparse.ArgumentParser(description="A minimal coding agent")
    parser.add_argument("--model", default="openrouter/free", help="OpenRouter model id")
    args = parser.parse_args()

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    tools = [tool_schema(fn) for fn in TOOLS.values()]
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]  # this list *is* the context window

    while True:
        try:
            user_input = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            break
        conversation.append({"role": "user", "content": user_input})

        while True:  # inner loop: keep going as long as the model asks for tools
            response = client.chat.completions.create(model=args.model, messages=conversation, tools=tools)
            message = response.choices[0].message
            conversation.append(message.model_dump(exclude_none=True))
            if response.usage:
                print(f"[tokens: {response.usage.prompt_tokens} in, {response.usage.completion_tokens} out]")

            if not message.tool_calls:
                print(f"agent> {message.content}")
                break
            for call in message.tool_calls:
                tool_args = json.loads(call.function.arguments or "{}")
                print(f"  running {call.function.name}({tool_args})")
                result = run_tool(call.function.name, tool_args)
                conversation.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})


if __name__ == "__main__":
    main()

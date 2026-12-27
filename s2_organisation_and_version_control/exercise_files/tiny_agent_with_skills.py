# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.0", "pyyaml>=6.0"]
# ///
"""A tiny coding agent that can use skills.

It can do everything `tiny_agent.py` from module A1 can: list, read and edit files. The three skill functions are new.

Run it from a folder that contains `.agents/skills`, with a free OpenRouter API key in `OPENROUTER_API_KEY`:
`uv run tiny_agent_with_skills.py` (add `--model <id>` to pick another model).
"""

import argparse
import inspect
import json
import os
from pathlib import Path

import yaml
from openai import OpenAI

SKILLS_FOLDER = Path(".agents/skills")

# ----------------------------------------- The tools from tiny_agent.py ----------------------------------------------


def list_files(path: str = ".") -> str:
    """List the files and folders in a directory. Folders end with a slash."""
    return "\n".join(
        f"{p.name}/" if p.is_dir() else p.name for p in sorted(Path(path).iterdir())
    )


def read_file(path: str) -> str:
    """Read the full content of a text file."""
    return Path(path).read_text()


def edit_file(path: str, old_str: str, new_str: str) -> str:
    """Replace the first occurrence of old_str with new_str in a file. If old_str is empty, the file is overwritten."""
    file = Path(path)
    if old_str == "":
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(new_str)
        return "File written"
    content = file.read_text()
    if old_str not in content:
        return "Error: old_str was not found in the file"
    file.write_text(content.replace(old_str, new_str, 1))
    return "File edited"


# ----------------------------------------------- New: the skills -----------------------------------------------------


# Stage 1: the harness calls this once at startup.
def load_skill_catalog() -> str:
    """Return one line with the name and description of each skill."""
    catalog = ""
    for file in sorted(SKILLS_FOLDER.glob("*/SKILL.md")):
        metadata = yaml.safe_load(
            file.read_text().split("---")[1]
        )  # the text between the first two ---
        catalog += f"- {metadata['name']}: {metadata['description']}\n"
    return catalog


# Stage 2: the model calls this when a task matches a description in the catalog.
def read_skill_instructions(skill: str) -> str:
    """Read the instructions of a skill. Use this before you start on a task that matches the skill."""
    return (SKILLS_FOLDER / skill / "SKILL.md").read_text()


# Stage 3: the model calls this when the instructions mention another file.
def read_skill_resource(skill: str, path: str) -> str:
    """Read a file that the instructions of a skill refer to, for example references/policy.md."""
    return (SKILLS_FOLDER / skill / path).read_text()


# ------------------------------------------- The harness and the agent loop ------------------------------------------

# The model can only ask for the functions in this dictionary.
TOOLS = {
    "list_files": list_files,
    "read_file": read_file,
    "edit_file": edit_file,
    "read_skill_instructions": read_skill_instructions,
    "read_skill_resource": read_skill_resource,
}


def describe_tool(function) -> dict:
    """Describe a function in the format the model API expects. All arguments are strings."""
    arguments = inspect.signature(function).parameters
    parameters = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in arguments},
        "required": [
            name
            for name, argument in arguments.items()
            if argument.default is argument.empty
        ],
    }
    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": function.__doc__,
            "parameters": parameters,
        },
    }


def run_tool(name: str, arguments: str) -> str:
    """Run the tool the model asked for. Errors are returned as text, so the model can try again."""
    try:
        return TOOLS[name](**json.loads(arguments or "{}"))
    except Exception as error:  # noqa: BLE001
        return f"Error: {error!r}"


def main() -> None:
    """Chat with the agent in the terminal. Stop it with ctrl+c."""
    parser = argparse.ArgumentParser(
        description="A tiny coding agent that can use skills"
    )
    parser.add_argument(
        "--model", default="openrouter/free", help="OpenRouter model id"
    )
    model = parser.parse_args().model

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    tools = [describe_tool(function) for function in TOOLS.values()]
    system_prompt = (
        f"You are a coding assistant working in {Path.cwd()}. Use the tools to inspect and edit files.\n"
        f"You have these skills:\n{load_skill_catalog()}"
        f"If a skill matches the task, call read_skill_instructions before you do anything else."
    )
    messages = [
        {"role": "system", "content": system_prompt}
    ]  # this list is the context window

    while True:
        try:
            user_input = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            break
        messages.append({"role": "user", "content": user_input})

        while True:  # call the model until it stops asking for tools
            print("  waiting for the model...")
            response = client.chat.completions.create(
                model=model, messages=messages, tools=tools
            )
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))
            if response.usage:
                print(
                    f"[tokens: {response.usage.prompt_tokens} in, {response.usage.completion_tokens} out]"
                )
            if not message.tool_calls:
                break
            for call in message.tool_calls:
                print(f"  running {call.function.name}({call.function.arguments})")
                result = run_tool(call.function.name, call.function.arguments)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )

        print(f"agent> {message.content}")


if __name__ == "__main__":
    main()

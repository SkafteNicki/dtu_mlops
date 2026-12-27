# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.0", "pyyaml>=6.0"]
# ///
"""A tiny agent that can use skills.

It is `tiny_agent.py` from module A1, cut down to what is needed for skills. The tools for listing, reading and editing
files are left out, but you can add them to `TOOLS` again.

Run it from a folder that contains `.agents/skills`, with a free OpenRouter API key in `OPENROUTER_API_KEY`:
`uv run tiny_agent_with_skills.py`.
"""

import inspect
import json
import os
from pathlib import Path

import yaml
from openai import OpenAI

MODEL = "openrouter/free"
SKILLS_FOLDER = Path(".agents/skills")


# Stage 1: the harness calls this once at startup.
def load_skill_catalog() -> str:
    """Return one line with the name and description of each skill."""
    catalog = ""
    for file in sorted(SKILLS_FOLDER.glob("*/SKILL.md")):
        metadata = yaml.safe_load(file.read_text().split("---")[1])  # the text between the first two ---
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


# The model can only ask for the functions in this dictionary.
TOOLS = {"read_skill_instructions": read_skill_instructions, "read_skill_resource": read_skill_resource}


def describe_tool(function) -> dict:
    """Describe a function in the format the model API expects. All arguments are strings."""
    arguments = list(inspect.signature(function).parameters)
    parameters = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in arguments},
        "required": arguments,
    }
    return {
        "type": "function",
        "function": {"name": function.__name__, "description": function.__doc__, "parameters": parameters},
    }


def run_tool(name: str, arguments: str) -> str:
    """Run the tool the model asked for. Errors are returned as text, so the model can try again."""
    try:
        return TOOLS[name](**json.loads(arguments))
    except Exception as error:  # noqa: BLE001
        return f"Error: {error!r}"


def main() -> None:
    """Chat with the agent in the terminal. Stop it with ctrl+c."""
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    tools = [describe_tool(function) for function in TOOLS.values()]
    system_prompt = f"You are a helpful assistant. You have these skills:\n{load_skill_catalog()}"
    messages = [{"role": "system", "content": system_prompt}]  # this list is the context window

    while True:
        messages.append({"role": "user", "content": input("\nyou> ")})

        while True:  # call the model until it stops asking for tools
            response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                break
            for call in message.tool_calls:
                print(f"  running {call.function.name}({call.function.arguments})")
                result = run_tool(call.function.name, call.function.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        print(f"agent> {message.content}")


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6.0"]
# ///
"""Check that a skill is put together correctly, without using an agent.

Usage: `uv run check_skill.py <skill folder>`, for example `uv run check_skill.py .agents/skills/function-docstring`.
"""

import re
import sys
from pathlib import Path

import yaml


def find_problems(folder: Path) -> list[str]:
    """Return a list of the problems in a skill folder. The list is empty if the skill is fine."""
    skill_file = folder / "SKILL.md"
    if not skill_file.is_file():
        return [f"{skill_file} does not exist"]

    # The metadata is the text between the first two lines that only contain ---
    match = re.match(r"---\s*\n(.*?)\n---\s*(?:\n|$)(.*)", skill_file.read_text(encoding="utf-8"), re.DOTALL)
    if match is None:
        return ["SKILL.md must start with metadata between two lines of ---"]
    metadata_text, body = match.groups()
    try:
        metadata = yaml.safe_load(metadata_text)
    except yaml.YAMLError as error:
        return [f"the metadata is not valid YAML: {error}"]
    if not isinstance(metadata, dict):
        return ["the metadata must contain a name and a description"]

    problems = []
    if metadata.get("name") != folder.name:
        problems.append(f"the name is {metadata.get('name')!r}, but the folder is called {folder.name!r}")
    if len(folder.name) > 64 or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", folder.name):
        problems.append("the name must be lowercase letters, numbers and single hyphens, at most 64 characters")
    if not str(metadata.get("description") or "").strip():
        problems.append("the description is missing or empty")
    if not body.strip():
        problems.append("there are no instructions after the metadata")

    # Every file the instructions mention in one of the skill's own folders must exist. The path can start with the
    # skill folder, but other paths, such as src/assets/logo.png, belong to the project and are ignored
    body = re.sub(r"https?://\S+", "", body)
    prefix = rf"(?<![\w./~-])(?:\./|[\w./~-]*\b{re.escape(folder.name)}/)?"
    mentioned = {path.rstrip(".") for path in re.findall(prefix + r"((?:scripts|references|assets)/[\w./-]+)", body)}
    problems += [
        f"{path} is mentioned, but does not exist" for path in sorted(mentioned) if not (folder / path).exists()
    ]
    return problems


def main() -> None:
    """Check the skill folder given on the command line."""
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run check_skill.py <skill folder>")
    folder = Path(sys.argv[1]).resolve()
    problems = find_problems(folder)
    for problem in problems:
        print(f"Problem: {problem}")
    if problems:
        sys.exit(1)
    print(f"OK: {folder.name} is put together correctly")


if __name__ == "__main__":
    main()

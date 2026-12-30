"""Move figures that only one session uses from `figures/` into that session's own `figures/` folder.

Run from the root of the repository. Without arguments the script only reports what it would do:

    uv run tools/move_figures.py
    uv run tools/move_figures.py --apply

Figures that are shared, used by `pages/` or the site itself, or not referenced anywhere stay in `figures/`.
Extensions are changed to lowercase `.png`, `.jpg` etc. and all links in the markdown files are updated.
The script can be rerun whenever new figures have been added to `figures/`.
"""

import argparse
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

NOT_MOVED = ("figures/icons/", "figures/diagrams/")
NOT_SEARCHED = (".claude/", "docs/", "figures/", "uv.lock", "tools/move_figures.py")


def read_tracked_text(tracked: list[str]) -> dict[str, str]:
    """Return the content of all tracked text files that can refer to a figure."""
    text = {}
    for name in tracked:
        if name.startswith(NOT_SEARCHED) or not Path(name).is_file():
            continue
        try:
            text[name] = Path(name).read_text(encoding="utf8")
        except UnicodeDecodeError:  # binary file
            continue
    return text


def normalise_extension(name: str) -> str:
    """Make the extension lowercase and use `.jpg` for all JPEG files."""
    path = Path(name)
    suffix = path.suffix.lower()
    return path.with_suffix(".jpg" if suffix == ".jpeg" else suffix).as_posix()


def plan_moves(tracked: list[str], text: dict[str, str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Group the figures by where they are used and map each old path that changes to its new path."""
    groups, moves = defaultdict(list), {}
    for figure in tracked:
        if not figure.startswith("figures/") or figure.startswith(NOT_MOVED):
            continue
        pattern = re.compile(r"(?<!reports/)" + re.escape(figure) + r"(?![\w.])")
        users = {name.split("/")[0] for name, content in text.items() if pattern.search(content)}
        user = next(iter(users)) if len(users) == 1 else ""
        new = normalise_extension(figure)
        if re.match(r"s\d+_", user):
            new = f"{user}/{new}"
            groups[user].append(figure)
        else:
            groups["shared" if users else "unreferenced"].append(figure)
        if new != figure:
            moves[figure] = new
    if len(set(moves.values())) < len(moves) or set(moves.values()) & set(tracked):
        msg = "Two figures would end up with the same path, rename one of them first."
        raise SystemExit(msg)
    return groups, moves


def apply_moves(moves: dict[str, str], text: dict[str, str]) -> None:
    """Move the files with git and update the links in the markdown files."""
    for old, new in moves.items():
        Path(new).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", old, new], check=True)
    for name, content in text.items():
        if not name.endswith(".md"):
            continue
        updated = content
        for old, new in moves.items():
            old_link, new_link = (os.path.relpath(path, Path(name).parent) for path in (old, new))
            updated = re.sub(r"(?<![\w./])" + re.escape(old_link) + r"(?![\w.])", new_link, updated)
        if updated != content:
            Path(name).write_text(updated, encoding="utf8")


def main() -> None:
    """Report, and with `--apply` carry out, the moves."""
    parser = argparse.ArgumentParser(description="Move figures next to the session that uses them.")
    parser.add_argument("--apply", action="store_true", help="move the files instead of only reporting")
    args = parser.parse_args()

    tracked = subprocess.run(["git", "ls-files"], check=True, capture_output=True, text=True).stdout.splitlines()
    text = read_tracked_text(tracked)
    groups, moves = plan_moves(tracked, text)
    for group, figures in sorted(groups.items()):
        print(f"{group}: {len(figures)}")
        if group in ("shared", "unreferenced"):
            print("\n".join(f"  {figure}" for figure in figures))
    print(f"{len(moves)} files to move or rename")
    if args.apply:
        apply_moves(moves, text)


if __name__ == "__main__":
    main()

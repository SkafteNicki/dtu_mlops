"""Check the deck sources for the conventions in slides/README.md.

Runs as a pre-commit hook on the changed files and as part of `pnpm lint` on all decks. Standard library only.

* Colour: no raw palette utilities or hex colours; a line that needs one says why in an `encoding:` comment.
* Notes: a speaker note is the last comment on a slide and has at most three one-line bullets; maintenance comments
  (`src:`, `fig:`, `todo:`) never come last, since Slidev would show them to the presenter.
* Sources: every `[n]` in a footline is listed on the Sources slide, and the other way around.
* Text: written as HTML, because prezzi's visual editor cannot edit markdown. Code blocks stay markdown.
"""

import re
import sys
from pathlib import Path

SLIDES = Path(__file__).resolve().parents[1]
PALETTE = (
    "slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple"
    "|fuchsia|pink|rose|white|black"
)
RAW_COLOUR = re.compile(
    rf"\b(?:text|bg|border|fill|stroke|from|to|via|ring|decoration)-(?:{PALETTE})(?:-\d+)?(?:/\d+)?\b"
    r"|(?<![&\w])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b(?![\w-])"
)
COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
FENCE = re.compile(r"^(`{3,}|~{3,}).*?^\1", re.DOTALL | re.MULTILINE)
STYLE = re.compile(r"<style.*?</style>", re.DOTALL)
MAINTENANCE = re.compile(r"\s*(src|fig|todo):")
MAX_BULLETS = 3
MAX_NOTE_LINE = 140


def split_slides(text: str) -> list[tuple[int, str]]:
    """Split a deck into (first line number, source) pairs, keeping frontmatter with its slide."""
    slides, start, fence = [], 0, None
    lines = text.splitlines()
    in_frontmatter = lines[:1] == ["---"]
    for i, line in enumerate(lines):
        mark = re.match(r"\s*(`{3,}|~{3,})", line)
        if mark and (fence is None or line.strip().startswith(fence)):
            fence = mark[1] if fence is None else None
        if fence or line.strip() != "---" or i == 0:
            continue
        if in_frontmatter:
            in_frontmatter = False
            continue
        slides.append((start + 1, "\n".join(lines[start:i])))
        start = i
        in_frontmatter = bool(re.match(r"\w[\w-]*:", lines[i + 1])) if i + 1 < len(lines) else False
    slides.append((start + 1, "\n".join(lines[start:])))
    return slides


def check_colours(path: Path, text: str) -> list[str]:
    """Find raw colours outside lines marked as an encoding colour."""
    return [
        f"{path}:{n}: raw colour '{found[0]}': use a theme token, or mark the line with an 'encoding:' comment"
        for n, line in enumerate(text.splitlines(), 1)
        if "encoding:" not in line and (found := RAW_COLOUR.search(line))
    ]


def check_notes(path: Path, slides: list[tuple[int, str]]) -> list[str]:
    """Check the last comment of every slide."""
    problems = []
    for start, slide in slides:
        body = slide.rstrip()
        comments = list(COMMENT.finditer(FENCE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), body)))
        if not comments or comments[-1].end() != len(body):
            continue
        note = comments[-1][1]
        where = f"{path}:{start + body[: comments[-1].start()].count(chr(10))}"
        if MAINTENANCE.match(note):
            problems.append(f"{where}: maintenance comment is last on the slide, so it shows up as a speaker note")
            continue
        lines = [line.strip() for line in note.splitlines() if line.strip()]
        if len(lines) > MAX_BULLETS:
            problems.append(f"{where}: speaker note has {len(lines)} lines, at most {MAX_BULLETS} are allowed")
        problems += [
            f"{where}: speaker note line is too long: {line[:50]}..." for line in lines if len(line) > MAX_NOTE_LINE
        ]
    return problems


def check_sources(path: Path, slides: list[tuple[int, str]]) -> list[str]:
    """Compare the numbers in the footlines with the numbers on the Sources slides."""
    cited, listed = set(), set()
    for _, slide in slides:
        numbers = {int(n) for n in re.findall(r"\[(\d+)\](?!\()", FENCE.sub("", slide))}
        if "<h1>Sources</h1>" in slide:
            listed |= numbers
        elif foot := re.findall(r'class="[^"]*\bfootline\b[^"]*".*?</div>', slide, re.DOTALL):
            cited |= {int(n) for block in foot for n in re.findall(r"\[(\d+)\]", block)}
    problems = [f"{path}: [{n}] is cited but not on the Sources slide" for n in sorted(cited - listed)]
    return problems + [f"{path}: [{n}] is on the Sources slide but never cited" for n in sorted(listed - cited)]


def check_text(path: Path, slides: list[tuple[int, str]]) -> list[str]:
    """Find markdown text: a block that does not start with an HTML tag or a slot marker."""
    problems = []
    for start, slide in slides:
        body = re.sub(r"\A---\n.*?^---$", lambda m: re.sub(r"[^\n]", "", m[0]), slide, flags=re.DOTALL | re.MULTILINE)
        for pattern in (FENCE, COMMENT, STYLE):
            body = pattern.sub(lambda m: "<" + re.sub(r"[^\n]", "", m[0]), body)
        lines = ["", *body.splitlines()]
        problems += [
            f"{path}:{start + n - 1}: markdown text, which prezzi cannot edit: write it as HTML: {line[:50]}"
            for n, line in enumerate(lines)
            if n and line.strip() and not lines[n - 1].strip() and not re.match(r"\s*<|::\w+::$|---$", line)
        ]
    return problems


def main() -> int:
    """Check the given files, or every deck."""
    files = [Path(f) for f in sys.argv[1:]] or [
        f for f in sorted(SLIDES.glob("*/**/*")) if f.suffix in {".md", ".vue"} and "node_modules" not in f.parts
    ]
    problems = []
    for file in files:
        parts = file.resolve().relative_to(SLIDES).parts
        if len(parts) < 2 or parts[0] in {"theme", "scripts", "dist"} or any(p.startswith(".") for p in parts):  # noqa: PLR2004
            continue
        text = file.read_text(encoding="utf-8")
        problems += check_colours(file, text)
        if file.name == "slides.md":
            slides = split_slides(text)
            problems += check_notes(file, slides) + check_sources(file, slides) + check_text(file, slides)
    print("\n".join(problems), end="\n" if problems else "")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())

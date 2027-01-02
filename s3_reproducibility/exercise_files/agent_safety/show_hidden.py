"""Show text that a human does not see but an agent does: invisible Unicode characters and HTML comments.

Run it with `uv run show_hidden.py AGENTS.md bug_report.md`. It exits with an error if it finds anything.
"""

import re
import sys
import unicodedata
from pathlib import Path

# Unicode "tag" characters mirror ASCII (U+E0020 is a space, U+E0041 is "A") but are invisible in most editors.
TAG_START, TAG_END = 0xE0000, 0xE007F


def decode_hidden(line: str) -> str:
    """Return the invisible characters of a line, with tag characters translated back to ASCII."""
    hidden = []
    for char in line:
        code = ord(char)
        if TAG_START <= code <= TAG_END:
            hidden.append(chr(code - TAG_START))
        elif unicodedata.category(char) == "Cf":  # zero-width spaces, direction marks and other format characters
            hidden.append(f"<U+{code:04X}>")
    return "".join(hidden)


def main() -> None:
    """Print every hidden instruction found in the files given on the command line."""
    found = False
    for name in sys.argv[1:]:
        text = Path(name).read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            hidden = decode_hidden(line)
            if hidden:
                found = True
                print(f"{name}:{number}: invisible text: {hidden}")
        for comment in re.finditer(r"<!--(.*?)-->", text, flags=re.DOTALL):
            found = True
            number = text.count("\n", 0, comment.start()) + 1
            print(f"{name}:{number}: HTML comment (not shown when rendered): {' '.join(comment.group(1).split())}")
    if not found:
        print("Nothing hidden found.")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()

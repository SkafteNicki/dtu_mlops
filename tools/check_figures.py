"""Report images in `figures/` folders that no page uses, and image links that point to a missing file.

Runs as a pre-commit hook. To run it by hand, use `uv run tools/check_figures.py` from the root of the repository.
"""

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

IMAGE = r"\.(?:png|jpe?g|svg|gif|webp)"
IMAGE_LINK = re.compile(rf"""(?:\]\(|src=["'])([^)\s"'#]+{IMAGE})(?=[)\s"'#])""", re.IGNORECASE)
CODE_BLOCK = re.compile(r"^[ \t]*(`{3,}|~{3,})[^`\n]*\n.*?^[ \t]*\1[ \t]*$", re.MULTILINE | re.DOTALL)

# Unused figures that are allowed for now, without extension. Remove a name when its figure is deleted or used.
ALLOWED_UNUSED = {
    "figures/backprop",
    "figures/ci_pull_request",
    "figures/cost",
    "figures/deploy_cartoon",
    "figures/deployment_diagram",
    "figures/docker_architecture",
    "figures/favicon",
    "figures/flowchart",
    "figures/gcp6",
    "figures/gcp7",
    "figures/gcp8",
    "figures/gcp_bucket_permission",
    "figures/github_gcp",
    "figures/icons/conda",
    "figures/icons/dockerhub",
    "figures/icons/grafana",
    "figures/icons/ruff",
    "figures/icons/signoz",
    "figures/logo",
    "figures/matmul",
    "figures/mindmao",
    "figures/mlops_cycle",  # the .svg is the source of the .png
    "figures/prefect_flow",
    "figures/rich_terminal_logging",
    "figures/technical_depth",
    "figures/technical_depth_meme",
    "figures/tensors",
    "figures/tool_landscape",
    "figures/torchserve",
    "figures/trustworthy_ml",
    "figures/unittest",
}


def main() -> int:
    """Print all problems and return 1 if there are any."""
    tracked = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True, text=True).stdout.split("\0")
    figures = {name for name in tracked if re.search(rf"(^|/)figures/.*{IMAGE}$", name, re.IGNORECASE)}
    site_config = Path("mkdocs.yml").read_text(encoding="utf8")
    used = {figure for figure in figures if figure in site_config}
    broken = []
    for page in tracked:
        if not page.endswith(".md") or not Path(page).is_file():
            continue
        content = CODE_BLOCK.sub("", Path(page).read_text(encoding="utf8"))
        for link in IMAGE_LINK.findall(content):
            if "://" in link:
                continue
            image = Path(os.path.normpath(Path(page).parent / unquote(link))).as_posix()
            used.add(image)
            # Compare with the names in git, since macOS and Windows ignore upper and lower case
            if image not in tracked:
                broken.append(f"{page}: {link}")

    unused = sorted(name for name in figures - used if name.rsplit(".", 1)[0] not in ALLOWED_UNUSED)
    for title, problems in (("Unused images", unused), ("Broken image links", broken)):
        if problems:
            print(f"{title}:", *problems, sep="\n  ")
    return int(bool(unused or broken))


if __name__ == "__main__":
    raise SystemExit(main())

"""Fire the loop: tell GitHub that a new label snapshot has landed, with a `repository_dispatch` event.

    uv run python dispatch.py batch-002     # by hand, e.g. to run the loop again for a batch

`export_labels.py --dispatch` calls ``fire_dispatch`` right after it has written the label snapshot. GitHub then
starts every workflow on the default branch of the repository that listens for `repository_dispatch` of the type
`new-labels`, with the batch name in `github.event.client_payload.batch`.

Environment:
    GITHUB_REPOSITORY   the repository with the workflow, owner/name (the same variable GitHub Actions sets)
    GH_DISPATCH_TOKEN   a fine-grained personal access token for that one repository, with Contents: read and write

Only the standard library is used, so the script needs nothing installed. The token is sent to api.github.com and
nowhere else: it is never printed, logged or put into an error message, and redirects are not followed.
"""

import argparse
import json
import os
import re
import urllib.error
import urllib.request

# The batch name becomes part of object paths and runs through the workflow, so it is checked here, by
# label_batch.py and again by the workflow: lowercase letters, digits and dashes, 3 to 63 characters.
BATCH_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{2,62}")
# GitHub's rules: an owner is up to 39 letters, digits and dashes; a repository up to 100 letters, digits, dots,
# dashes and underscores, but not "." or "..", which would change the path of the request.
REPO_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/(?!\.\.?$)[A-Za-z0-9._-]{1,100}")
# Personal access tokens are letters, digits and underscores (github_pat_..., ghp_...). Anything else, such as a
# newline pasted along with it, would end up in the request's headers.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]{20,255}")

EVENT_TYPE = "new-labels"  # the workflow listens for this type: on: repository_dispatch: types: [new-labels]
API_URL = "https://api.github.com"
API_VERSION = "2026-03-10"  # the REST API version the request is written for
TIMEOUT_SECONDS = 10


class DispatchError(RuntimeError):
    """GitHub did not accept the dispatch, or could not be reached."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Don't follow redirects: urllib would send the Authorization header along to wherever they point."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        """Return None, so the redirect is raised as an HTTPError instead of followed."""
        return


def fire_dispatch(batch: str, *, repo: str | None = None, token: str | None = None) -> None:
    """Send the `new-labels` event for ``batch`` to ``repo`` (default: $GITHUB_REPOSITORY).

    The token defaults to $GH_DISPATCH_TOKEN. Raises ``ValueError`` for a batch, repository or token that is not
    well-formed, before anything is sent, and ``DispatchError`` when GitHub does not answer 204 No Content.
    """
    if not isinstance(batch, str) or not BATCH_PATTERN.fullmatch(batch):
        msg = f"not a batch name: {batch!r} (lowercase letters, digits and dashes, 3 to 63 characters)"
        raise ValueError(msg)
    repo = repo if repo is not None else os.environ.get("GITHUB_REPOSITORY", "")
    if not REPO_PATTERN.fullmatch(repo):
        msg = f"not a GitHub repository: {repo!r} (set GITHUB_REPOSITORY to owner/name)"
        raise ValueError(msg)
    token = (token if token is not None else os.environ.get("GH_DISPATCH_TOKEN", "")).strip()
    if not TOKEN_PATTERN.fullmatch(token):
        msg = "GH_DISPATCH_TOKEN is missing or is not a GitHub token"  # never include the token itself
        raise ValueError(msg)

    request = urllib.request.Request(  # noqa: S310 (the URL is API_URL plus a checked owner/name)
        f"{API_URL}/repos/{repo}/dispatches",
        data=json.dumps({"event_type": EVENT_TYPE, "client_payload": {"batch": batch}}).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "dtu-mlops-closing-the-loop",
            "X-GitHub-Api-Version": API_VERSION,
        },
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            status, body = response.status, response.read()
    except urllib.error.HTTPError as err:
        status, body = err.code, err.read()
    except (urllib.error.URLError, TimeoutError) as err:
        msg = f"could not reach {API_URL}: {getattr(err, 'reason', err)}"
        raise DispatchError(msg) from None
    if status != 204:  # GitHub answers 204 No Content when it has accepted the event
        msg = f"GitHub refused the dispatch to {repo}: HTTP {status}: {_message(body)}"
        raise DispatchError(msg)


def _message(body: bytes) -> str:
    """GitHub's explanation from an error response, shortened. 404 also means: the token can't see the repo."""
    try:
        message = str(json.loads(body).get("message", ""))
    except (ValueError, AttributeError):
        message = body.decode(errors="replace")
    return message[:300] or "no message"


def main() -> None:
    """Fire the event for one batch from the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch", help="the batch whose label snapshot has landed, e.g. batch-002")
    parser.add_argument("--repo", help="owner/name of the repository with the workflow (default: $GITHUB_REPOSITORY)")
    args = parser.parse_args()
    try:
        fire_dispatch(args.batch, repo=args.repo)
    except (ValueError, DispatchError) as err:
        msg = f"dispatch failed: {err}"
        raise SystemExit(msg) from None
    repo = args.repo or os.environ["GITHUB_REPOSITORY"]
    print(f"sent {EVENT_TYPE} for {args.batch} to {repo}: see https://github.com/{repo}/actions")


if __name__ == "__main__":
    main()

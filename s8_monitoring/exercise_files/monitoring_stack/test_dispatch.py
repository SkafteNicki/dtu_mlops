"""Tests for the dispatch that fires the loop: fast and offline, against a fake GitHub API on 127.0.0.1.

    uv run pytest s8_monitoring/exercise_files/monitoring_stack/test_dispatch.py

No token, network or GitHub repository is needed: the requests go to a local HTTP server that records them.
"""

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import dispatch
import pytest
from dispatch import API_VERSION, DispatchError, fire_dispatch

TOKEN = "github_pat_" + "A1b2C3" * 10  # the shape of a fine-grained token, not a real one
REPO = "student/rps-loop"


class FakeGitHub(HTTPServer):
    """Answers every request with ``status`` and ``body``, and keeps what it received."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.status, self.body, self.headers_out = 204, b"", {}
        self.requests: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    """Records the request and sends the server's canned answer."""

    server: FakeGitHub

    def do_POST(self) -> None:
        """Record the request and answer."""
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        self.send_response(self.server.status)
        for name, value in self.server.headers_out.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)

    def log_message(self, *args: object) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGitHub]:
    """A fake GitHub API on a free local port, with dispatch.API_URL pointing at it."""
    server = FakeGitHub()
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    monkeypatch.setattr(dispatch, "API_URL", f"http://127.0.0.1:{server.server_port}")
    for name in ("GITHUB_REPOSITORY", "GH_DISPATCH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name in ("no_proxy", "NO_PROXY"):  # a proxy set on the machine must not see the local requests
        monkeypatch.setenv(name, "127.0.0.1")
    yield server
    server.shutdown()
    server.server_close()


def test_dispatch_sends_the_new_labels_event(github: FakeGitHub) -> None:
    """One POST to the repository's dispatches endpoint, with the batch in the payload and GitHub's headers."""
    fire_dispatch("batch-002", repo=REPO, token=TOKEN)

    (request,) = github.requests
    assert request["path"] == f"/repos/{REPO}/dispatches"
    assert json.loads(request["body"]) == {"event_type": "new-labels", "client_payload": {"batch": "batch-002"}}
    headers = {name.lower(): value for name, value in request["headers"].items()}
    assert headers["accept"] == "application/vnd.github+json"
    assert headers["x-github-api-version"] == API_VERSION
    assert headers["authorization"] == f"Bearer {TOKEN}"
    assert headers["content-type"] == "application/json"


def test_repository_and_token_come_from_the_environment(github: FakeGitHub, monkeypatch: pytest.MonkeyPatch) -> None:
    """GITHUB_REPOSITORY and GH_DISPATCH_TOKEN are the defaults; a newline pasted with the token is dropped."""
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GH_DISPATCH_TOKEN", TOKEN + "\n")

    fire_dispatch("batch-002")

    (request,) = github.requests
    assert request["path"] == f"/repos/{REPO}/dispatches"
    assert request["headers"]["Authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize(
    "batch",
    ["", "ab", "Batch-002", "-batch", "batch_002", "batch 002", "batch-002\n", "../holdout", "a" * 64, "b;rm -rf", 2],
)
def test_hostile_batch_names_are_refused_before_anything_is_sent(github: FakeGitHub, batch: object) -> None:
    """A batch name that isn't 3-63 lowercase letters, digits and dashes never leaves the laptop."""
    with pytest.raises(ValueError, match="not a batch name"):
        fire_dispatch(batch, repo=REPO, token=TOKEN)  # type: ignore[arg-type]
    assert github.requests == []


@pytest.mark.parametrize(
    "repo",
    ["", "student", "student/", "/rps-loop", "student/..", "student/.", "../student/rps-loop", "student/rps/extra",
     "student/rps?x=1", "student/rps#x", "student/rps loop", "evil.example/rps", "-student/rps-loop"],
)  # fmt: skip
def test_hostile_repositories_are_refused(github: FakeGitHub, repo: str) -> None:
    """Only owner/name goes into the URL: nothing that changes its path, query or host."""
    with pytest.raises(ValueError, match="not a GitHub repository"):
        fire_dispatch("batch-002", repo=repo, token=TOKEN)
    assert github.requests == []


@pytest.mark.parametrize("token", ["", "short", TOKEN + "\r\nX-Evil: 1", "Bearer " + TOKEN])
def test_a_bad_token_is_refused_without_showing_it(github: FakeGitHub, token: str) -> None:
    """A missing or malformed token stops the dispatch, and the error message doesn't repeat it."""
    with pytest.raises(ValueError, match="GH_DISPATCH_TOKEN") as err:
        fire_dispatch("batch-002", repo=REPO, token=token)
    assert token.strip() == "" or token.strip() not in str(err.value)
    assert github.requests == []


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (404, b'{"message": "Not Found"}', "HTTP 404: Not Found"),
        (401, b'{"message": "Bad credentials"}', "HTTP 401: Bad credentials"),
        (403, b'{"message": "Resource not accessible by personal access token"}', "not accessible"),
        (200, b"", "HTTP 200"),  # anything but 204 is a failure
        (500, b"<html>oops</html>", "oops"),
    ],
)
def test_a_refused_dispatch_raises_with_githubs_message(
    github: FakeGitHub, status: int, body: bytes, message: str
) -> None:
    """The error says what GitHub said, and never contains the token."""
    github.status, github.body = status, body
    with pytest.raises(DispatchError, match=message) as err:
        fire_dispatch("batch-002", repo=REPO, token=TOKEN)
    assert TOKEN not in str(err.value)


def test_redirects_are_not_followed(github: FakeGitHub) -> None:
    """A redirect would carry the token to another URL; it is reported instead of followed."""
    github.status, github.headers_out = 307, {"Location": f"http://127.0.0.1:{github.server_port}/elsewhere"}
    with pytest.raises(DispatchError, match="HTTP 307"):
        fire_dispatch("batch-002", repo=REPO, token=TOKEN)
    assert [r["path"] for r in github.requests] == [f"/repos/{REPO}/dispatches"]


def test_an_unreachable_api_raises_a_clear_error(github: FakeGitHub, monkeypatch: pytest.MonkeyPatch) -> None:
    """No answer at all is a DispatchError too, not a hanging script."""
    github.shutdown()
    github.server_close()
    monkeypatch.setattr(dispatch, "API_URL", f"http://127.0.0.1:{github.server_port}")
    with pytest.raises(DispatchError, match="could not reach"):
        fire_dispatch("batch-002", repo=REPO, token=TOKEN)


def test_the_command_line_fires_and_never_prints_the_token(
    github: FakeGitHub, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`python dispatch.py batch-002` sends the event and says where to watch the run; a failure exits non-zero."""
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GH_DISPATCH_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", ["dispatch.py", "batch-002"])
    dispatch.main()
    assert f"https://github.com/{REPO}/actions" in capsys.readouterr().out

    github.status, github.body = 404, b'{"message": "Not Found"}'
    with pytest.raises(SystemExit, match="Not Found") as err:
        dispatch.main()
    assert TOKEN not in str(err.value)
    assert TOKEN not in capsys.readouterr().out

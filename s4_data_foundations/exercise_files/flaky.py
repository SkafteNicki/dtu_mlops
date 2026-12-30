"""Run the land flow while the first downloads fail, as if the Hugging Face Hub did not answer.

    uv run src/<project>/flaky.py --fails 2 --download-dir data/rps

It uses a data root and a flow like any other run. Only the download function in ``layers.py`` is replaced.
"""

import itertools

import layers
import typer
from pipeline import land


def main(fails: int = 2, download_dir: str = "data/rps", data_root: str = "data") -> None:
    """Let the first ``fails`` downloads fail, and run the land flow."""
    download = layers.snapshot_download
    attempts = itertools.count(1)

    def flaky_download(*args: object, **kwargs: object) -> str:
        if next(attempts) <= fails:
            msg = "the Hub does not answer (simulated)"
            raise ConnectionError(msg)
        return download(*args, **kwargs)

    layers.snapshot_download = flaky_download
    land(download_dir, data_root)


if __name__ == "__main__":
    app = typer.Typer(pretty_exceptions_enable=False)
    app.command()(main)
    app()

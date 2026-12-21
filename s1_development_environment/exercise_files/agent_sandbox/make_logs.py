"""Generate synthetic server logs that fill up the context window of a coding agent.

Each file is roughly 47k tokens with the default of 900 lines. Run it with `uv run make_logs.py --n-files 3`.
"""

import argparse
import random
from pathlib import Path

SERVICES = ["auth", "billing", "search", "cache", "gateway", "ingest", "scheduler", "mailer"]
LEVELS = ["INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG"]
MESSAGES = [
    "request completed",
    "timeout talking to upstream",
    "retrying job",
    "user session refreshed",
    "queue depth high",
    "checksum mismatch",
    "cache miss",
    "connection pool exhausted",
    "payment authorised",
    "index rebuilt",
]


def make_line(day: int, rng: random.Random) -> str:
    """Return a single random log line for the given day of the month."""
    timestamp = f"2026-03-{day:02d}T{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z"
    return (
        f"{timestamp} {rng.choice(LEVELS)} {rng.choice(SERVICES)} req={rng.getrandbits(40):010x} "
        f"latency_ms={rng.randrange(5, 3000)} user={rng.randrange(10000, 99999)} {rng.choice(MESSAGES)}\n"
    )


def main() -> None:
    """Write the log files to the output folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("logs"), help="folder to write the logs to")
    parser.add_argument("--n-files", type=int, default=1, help="number of log files to write")
    parser.add_argument("--lines", type=int, default=900, help="number of lines per file")
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.n_files):
        path = args.out_dir / f"server_{i + 1:02d}.log"
        path.write_text("".join(make_line(i + 1, rng) for _ in range(args.lines)))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

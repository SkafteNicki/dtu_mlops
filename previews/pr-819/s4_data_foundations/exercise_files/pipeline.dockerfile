# this Python must be a version that requires-python in your pyproject.toml allows
FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

WORKDIR /app
ENV UV_LINK_MODE=copy

# the packages change rarely, so they get a layer of their own
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# the code and the silver rules
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# on a small machine, Prefect's temporary server can need more than the default of 20 seconds to start
ENV PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=60
# Prefect and W&B write temporary files, and /tmp is writable for every user
ENV HOME=/tmp WANDB_DIR=/tmp

ENTRYPOINT ["uv", "run", "--no-sync", "src/<project_name>/pipeline.py"]
CMD ["build", "--data-root", "/data"]

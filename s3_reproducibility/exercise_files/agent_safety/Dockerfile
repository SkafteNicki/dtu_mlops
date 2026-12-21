FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim

WORKDIR /app
COPY pyproject.toml uv.lock* README.md ./
COPY src/ src/
COPY tests/ tests/
RUN uv sync

CMD ["uv", "run", "pytest"]

# Task runner for maintaining the course repository. Run `just --list` to see all recipes.

alias mkdocs := docs

# List all available recipes
default:
    @just --list

# Create the environment for course
install:
    uv sync --all-groups

# Install and run pre-commit checks
precommit:
    uv run pre-commit install
    uv run pre-commit run --all-files

# Build the documentation
docs:
    uv run mkdocs serve --dirty

# Run linters
lint:
    -uv run ruff check . --fix
    -uv run ruff format .
    uv run mypy .

# Check if Docker is running
docker-running:
    @docker info > /dev/null 2>&1 && echo "Docker is running." || { echo "Docker is not running."; exit 1; }

# Check for broken links. Use `just linkcheck offline` to only check local links and anchors
linkcheck mode="online": docker-running
    docker run --rm -v "{{justfile_directory()}}":/input:ro -w /input lycheeverse/lychee:0.24.2 {{ if mode == "offline" { "--offline --include-fragments " } else { "" } }}"./**/*.md"

# Deploy latest version locally (for testing). Pass any other version to deploy as dev
deploy version="latest":
    {{ if version == "latest" { "uv run mike deploy --update-aliases latest stable && uv run mike set-default latest" } else { "uv run mike deploy dev experimental" } }}

# Serve versioned docs locally
serve-versioned:
    uv run mike serve

# List all deployed versions
list-versions:
    uv run mike list

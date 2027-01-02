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

# Render the MLOps canvas PDFs to the images used in the course material
canvas: docker-running
    docker run --rm -v "{{justfile_directory()}}":/app -w /app minidocks/poppler pdftoppm -png -r 200 -singlefile canvas/canvas_en.pdf canvas/canvas_en
    docker run --rm -v "{{justfile_directory()}}":/app -w /app minidocks/poppler pdftoppm -png -r 150 -singlefile -f 3 -l 3 canvas/full_mlops_canvas_en.pdf canvas/full_mlops_canvas_en_p3

# Check for broken links. Use `just linkcheck offline` to only check local links and anchors
linkcheck mode="online": docker-running
    docker run --rm -v "{{justfile_directory()}}":/input:ro -w /input lycheeverse/lychee:0.24.2 {{ if mode == "offline" { "--offline --include-fragments " } else if mode == "online" { "" } else { error("mode must be 'online' or 'offline'") } }}"./**/*.md"

# Deploy docs locally (for testing). Use `just deploy dev` to deploy as dev/experimental
deploy version="latest":
    {{ if version == "latest" { "uv run mike deploy --update-aliases latest stable && uv run mike set-default latest" } else if version == "dev" { "uv run mike deploy dev experimental" } else { error("version must be 'latest' or 'dev'") } }}

# Serve versioned docs locally
serve-versioned:
    uv run mike serve

# List all deployed versions
list-versions:
    uv run mike list

# Install the dependencies of the lecture slides (needs Node and pnpm)
slides-install:
    cd slides && pnpm install

# Serve one deck with live reload, e.g. `just slides-dev cloud`
slides-dev deck:
    cd slides && pnpm dev {{deck}}

# Build one deck, or all of them, into slides/dist
slides-build *decks:
    cd slides && pnpm build {{decks}}

# Render a built deck and report overflow, collisions and tiny text
slides-check deck:
    cd slides && pnpm check {{deck}} && pnpm check {{deck}} --light

# Check formatting and conventions of all decks
slides-lint:
    cd slides && pnpm lint

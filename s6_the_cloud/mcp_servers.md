![Logo](../figures/icons/gcp.png){ align=right width="130"}

# MCP servers

---

!!! info "Agentic Module"

* Goal: give your agent new tools
* End result: your own small MCP server with a test, committed to your repository
* Builds on [Cloud setup](cloud_setup.md) and [Using the cloud](using_the_cloud.md)
* Versions used: opencode, MCP Python SDK, gcloud-mcp

## What is MCP?

* One standard way to connect agents to tools
* Host, client and server (figure)
* `tools/list` and `tools/call`
* Local (stdio) or remote (HTTP)
* MCP is the connector, a skill is the manual

## Write your own MCP server

* A Python function with type hints and a docstring, written by hand
* The docstring is the prompt
* Good tools: one clear outcome, typed arguments, helpful errors

### ❔ Exercises

1. Write a server with one tool. Check: list the tools and find your docstring.
2. Test the tool without an agent. Check: `uv run pytest` passes.
3. Connect it to opencode. Check: compare the agent's answer with the real value.
4. Make the docstring vague. Check: compare the tool list before and after.
5. Commit the server, the test and the config. Check: `git ls-files`.

## Use the gcloud MCP server

* Warning box: cloud credentials, see *Agent safety*
* One tool: `run_gcloud_command`
* The agent can do what the gcloud account can do
* Read-only: a separate service account with only `Storage Object Viewer`

### ❔ Exercises

1. Create the service account as in [Cloud setup](cloud_setup.md#service-accounts). Check: its only role is
    `Storage Object Viewer`.
2. Connect gcloud-mcp to opencode with that account. Check: `opencode mcp list`.
3. Ask which files are in your bucket. Check: run the `gcloud` command yourself.
4. Ask the agent to delete a test file. Check: the file is still there.
5. (Optional) Measure the tokens with and without the server. Check: compare the two numbers.
6. (Optional) Write a skill about the gcloud quirks you met. Check: use it in a new session.

## 🧠 Knowledge check

* What do `tools/list` and `tools/call` do?
* Why does the docstring matter?
* MCP server, skill or command line tool?
* Why let GCP enforce read-only, and not the prompt?
* Where did the agent go wrong, and how did you find out?

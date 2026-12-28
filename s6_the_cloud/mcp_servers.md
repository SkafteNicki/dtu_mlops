![Logo](../figures/icons/mcp.png){ align=right width="230"}

# MCP servers

---

!!! info "Agentic Module"

Model Context Protocol (MCP) can be considered the USB-C port for AI applications. They provides a standardized way to connect AI applications to external systems just like USB-C does for electronic Devices. This module is split into two parts. The first part guides through writing your own MCP server. In the second part will guide the setup of [gcloud-mcp](https://github.com/googleapis/gcloud-mcp).

We will be using knowledge from [Cloud setup](cloud_setup.md) and [Using the cloud](using_the_cloud.md) and versions of opencode, MCP Python SDK, and gcloud-mcp.

## What is MCP?

MCP is a open stateless protocol used as industry standard for agents. It allows systems to provide context to AI models in a manner generalizable across integrations. Or in simple english, it is standard format for exposing external tools to LLMs. In the same way that agent Skills, we covered in s2, are manuals for the agents, the mcps are connectors. 


## Why use MCP

LLMs have vast world knowledge that only updates when they are retrained, which makes their knowledgebase static.
To build fully autonomous systems like agents, the LLMs need robust ways to feed dynamic data. This has traditonally been done with API's, which requires custom connectors for each system. MCP standardizes these connections


<figure markdown>
![Image](../figures/mcp_server_vs_api_server.png){ width="600" }
<figcaption> <a href="https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro"> Image credit </a> </figcaption>
</figure>

## How the MCP flow work

The mcp workflow has multiple complexity layers, but in this course you use mental model below

??? note "Terminology"

    - MCP Host — the AI application or assistant that “hosts” the language model and wants to use external tools: Think Opencode Desktop
    - MCP Client — a connector within the host that manages the connection to a specific server: 
    - MCP Server — a lightweight service that exposes a particular resource (like tools) or functionality via the MCP protocol.
    - Tool - Callable function (could be data source, API)


<figure markdown>
![Image](../figures/mcp_client_server_flow.png){ width="500" }
<figcaption> <a href="https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro"> Image credit </a> </figcaption>
</figure>



1. Client calls tools/list to MCP server (what can you do?)
2. Server returns JSON describing each tool (name, summary, JSON schema)
3. Host injects that JSON into model’s context
4. User prompt triggers model, emitting a structured tool call
5. MCP server executes and conversation resumes


## How MCP servers work 

MCP servers can provide three main types of capabilities, that MCP Client can access:
- Resources: File-like data that can be read by clients (like API responses or file contents)
- Tools: Functions that can be called by the LLM (with user approval)
- Prompts: Pre-written templates that help users accomplish specific tasks

The server build process is supprisingly simple with the MCP SDKs. This course utilizes [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk). The central piece of servers are python functions with the @mcp.tool header. 

```python title="server.py"



@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
async def find_available_rooms(
    day: date, hour: int, people: int = 1
) -> dict[str, Any]:
    """Find rooms that are available for one hour and seat enough people."""

```

The SDK builds a tool definition from the server file and gives it to your coding agents. 
```python title="json"
{
  "name": "find_available_rooms",
  "description": "Find rooms that are available for one hour and seat enough people.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "day": {"type": "string", "format": "date"},
      "hour": {"type": "integer"},
      "people": {"type": "integer", "default": 1}
    },
    "required": ["day", "hour"]
  }
}
```
The function's name became the tool's name, and the docstring became the description. The input schema lists the inputs LLM client can send and their type, which the SDK also converts from the type hints, such as int in hour: int. Like agent skills, the description is very important for the tool to be identified correctly.


??? tip "Logging Tip"

    Use the `logging` module instead of `print` in your server, because printed text is sent to the client and can break
    the connection.

**(Optional) Where MCP is heading**

Every tool you connect adds its JSON definition to the context window. This leaves less room for the
actual task, costs more tokens and makes it harder for the agent to pick the right tool. 

Luckily, Cloudflare came up with a smart solution called
[Code Mode](https://blog.cloudflare.com/code-mode-mcp/): only expose two tools to the agent.

* `search`: the agent looks up only the operations it needs.
* `execute`: the agent writes a small piece of code that calls these operations, and the server runs it in a sandbox.

The two definitions take up the same space no matter how many operations are behind them. This trick cuts about 94% of tool-definition tokens. For a small server like the one you are about to write, normal tools are fine.



## Write your own MCP server


It is time to build your own server. It will have one tool, which tells your agent which rooms are available at a given
time. You write the server by hand, test the tool without an agent, and then connect it to opencode. Keep the best practices in mind.

!!! tip "Best practises"


    - Design for outcomes not operations - send_payment(user_email) NOT get_users(user_id) → list_account(user_email) → send_payment(account_id)
    - Explicit arguments - Not nested dict inputs
    - Instructions are context - Docstrings, error messages, etc are prompts
    - Name tools for discovery Service-prefixed tool names


### ❔ Exercises

1. Copy the starter file
    [`server.py`](https://github.com/SkafteNicki/dtu_mlops/tree/main/s6_the_cloud/exercise_files/server.py) into your
    own repository.

1. To build your own MCP server, first install the MCP Python SDK with this command `uv add "mcp[cli]"` or `pip install "mcp[cli]"`

1. Add the `find_available_rooms` tool to `server.py`. Check: list the tools and find your docstring.

    ??? success "Solution"

        ```python linenums="1" title="server_solution.py"
        --8<-- "s6_the_cloud/exercise_files/server_solution.py"
        ```

2. Test the tool without an agent. Check: `uv run pytest` passes.
3. Connect it to opencode. Check: compare the agent's answer with the real value.
4. Make the docstring vague. Check: compare the tool list before and after.
5. Commit the server, the test and the config. Check: `git ls-files`.
6. (Optional) Add a second tool, `get_best_run`, that finds your run with the highest `train_accuracy` in Weights &
    Biases. You need the runs and the `.env` file from [Logging](../s3_reproducibility/logging.md). Check:
    sort the runs by `train_accuracy` on the W&B website and compare with the agent's answer.

    ??? tip "Hint"

        `wandb.Api().runs("<entity>/<project>")` gives you all runs, and `run.summary` holds the last logged value of
        each metric.

    ??? success "Solution"

        ```python linenums="1" title="server_solution2.py"
        --8<-- "s6_the_cloud/exercise_files/server_solution2.py"
        ```

## Use the gcloud MCP server

In previous modules, you have inspected and manageed Google Cloud resources using the gcloud and bq (BigQuery) command-line tools. If ran into problems, you have most likely tried to let an AI agent run gcloud or bq commands to solve your issue before contacting the course's TAs. This is unintentional since access control is not fleksibelt, it might have come back with (Y/n) question, and can save tool settings.

<!--"

When you use that setup in a real app, a few issues can arise:
You have to pack over 1 GB of Google Cloud tools into your app container just to run a few commands. That is not an optimum use of resources.
What happens if gcloud comes back with a question e.g. “Are you sure (Y/n)?” questions. The commands will stop and there is no human is sitting at the server terminal, the command just waits forever until it times out.
The tool saves settings (like the current project or login) to files on the server’s hard drive. If two people use the agent at the same time, one person’s settings can accidentally overwrite the other’s.
Giving an AI direct access to a server terminal makes it easy for a bad command or one could manipulte it to chain extra shell commands together and read private files or passwords stored on that machine.

"
-->
Hence, the usecase for google [goolge mcp protocol](https://docs.cloud.google.com/mcp/overview). It makes Google executes each gcloud or bq command inside an isolated remote sandbox using the caller's IAM credentials and returns structured output (stdout, stderr, and outputFiles).



<figure markdown>
![Image](../figures/mcp_google.png){ width="400" }
<figcaption> <a href="https://medium.com/google-cloud/getting-started-with-the-google-cloud-cli-remote-mcp-server-bc4ea2e11c5d"> Image credit </a> </figcaption>
</figure>

<!-- Forklar modellen her-->

**MCP permissions**

Remote Model Context Protocol (MCP) servers let you use Google and Google Cloud services in your AI applications with governance, security, and access control. We want to be careful about the acces control, especially if you Model is deployed in production. 



<!--
* Warning box: cloud credentials, see *Agent safety*
* One tool: `run_gcloud_command`
* The agent can do what the gcloud account can do
* Read-only: a separate service account with only `Storage Object Viewer`
-->

### ❔ Exercises

1. Create the service account as in [Cloud setup](cloud_setup.md#service-accounts). Check: its only role is
    `Storage Object Viewer`.
2. Connect gcloud-mcp to opencode with that account. Check: `opencode mcp list`.
3. Ask which files are in your bucket. Check: run the `gcloud` command yourself.
4. Ask the agent to delete a test file. Check: the file is still there.
5. (Optional) Measure the tokens with and without the server. Check: compare the two numbers.
6. (Optional) Write a skill about the gcloud quirks you met. Check: use it in a new session.


## 🧠 Knowledge check

1. What problem does MCP solve compared to connecting an agent to each API directly?

    ??? success "Solution"

        Without MCP, every system needs its own custom connector. MCP is one standard way to connect agents to external
        tools and data, so the same server works with any agent that supports MCP.

2. What is the difference between an MCP host, client, server and tool?

    ??? success "Solution"

        * **Host**: the AI application with the language model, such as opencode.
        * **Client**: the part of the host that handles the connection to one server.
        * **Server**: the program that offers the tools.
        * **Tool**: a function the model can ask to have called.

3. What happens from the moment opencode connects to your server until the agent answers a question about rooms?

    ??? success "Solution"

        1. The client asks the server which tools it has (`tools/list`).
        2. The server returns the name, description and input schema of each tool.
        3. The host adds these to the model's context.
        4. The model asks for a call to `find_available_rooms` with arguments that fit your question.
        5. The client sends the call to the server (`tools/call`). The server runs the function and returns the result.
        6. The model uses the result to write the answer.

4. Which parts of your Python function does the agent see, and why does the docstring matter?

    ??? success "Solution"

        * The function name becomes the tool name.
        * The docstring becomes the description.
        * The type hints become the input schema.

        The model uses these to decide when and how to call the tool. With a vague docstring, it may skip the tool, pick
        the wrong one or send the wrong arguments.

5. Why is one tool `send_payment(user_email)` often better than three tools that each do one step?

    ??? success "Solution"

        The tool matches what the user wants to get done. The agent makes one call instead of three, so there are fewer
        steps that can go wrong and fewer tool definitions and results in the context window.

6. When would you use an MCP server, and when would you use an agent skill?

    ??? success "Solution"

        * **MCP server**: the agent needs access to something outside itself, such as live data or another system.
        * **Agent skill**: the agent needs to know how to do a task.

        They work well together. The server gives access to Google Cloud, and a skill explains how your team uses it.

7. You want an agent to read files in your bucket, but never delete them. Why is it not enough to write "never delete
    anything" in the prompt?

    ??? success "Solution"

        A prompt is only an instruction, and the agent can misunderstand or ignore it. If the agent uses a service
        account with only the `Storage Object Viewer` role, Google Cloud rejects the delete request, no matter what the
        agent tries.

8. Where did the agent go wrong when it used your tools, and how did you find out?

    ??? success "Solution"

        This depends on your session. Typical mistakes are:

        * It answered without calling the tool.
        * It sent the wrong arguments, for example the wrong date for "tomorrow".
        * It described the result of the tool incorrectly.

        You find them by looking at the tool call in the conversation and by calling the tool yourself with the same
        arguments, not by asking the agent.

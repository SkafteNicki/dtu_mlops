![Logo](../figures/icons/opencode.png){ align=right width="130"}

# Setting up a coding agent

---

!!! info "Agentic Module"

Coding agents are programs that can read your code, edit files and run commands on your behalf, driven by a large
language model. In this module, you set up a coding agent and learn the concepts you need to use it well: what an agent
actually is, how to pick a model, how sessions and the context window work, what tokens you are spending, and how to
give the agent standing instructions through an `AGENTS.md` file.

The agent works on a small provided sandbox project, `agent_sandbox`, found in the
[exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s1_development_environment/exercise_files) of this
session. During the module, the agent will add new classification metrics with tests to it and help you write an
`AGENTS.md` for it. You end with your own copy of the sandbox containing the agent's work, an `AGENTS.md`
file and an `opencode.json` config file, and checks you can run yourself that do not depend on the agent. The module
builds on [the command line](command_line.md) and [package managers](package_manager.md) modules, because the agent runs
in a terminal and everything is checked with `uv run`.

This module is long by design. Many of you have already used a coding agent, so feel free to skim the parts you know
and jump to the exercises that are new to you.

## What is an agent?

A good mental model, used by most people building these tools, is

<p style="text-align:center;font-size:1.3em"><b>agent = LLM + harness</b></p>

The **LLM** (large language model) is the neural network, for example a GPT, Claude, Gemini, DeepSeek or Qwen model. On
its own, an LLM can only do one thing: take text in and produce text out, one token at a time. It cannot open a file,
run your tests or look at a web page. In the words of
[this video from IBM](https://www.youtube.com/watch?v=ZELPNFXJ4_o), a model on its own is a *brain in a jar*: clever,
but stuck. Modern LLMs are, however, trained to *ask* for actions in a structured way, called a *tool call*: instead of
answering, the model can output something like "call the tool `read_file` with the argument `metrics.py`".

The **harness** is the program around the LLM that turns those requests into real actions. It consists of roughly
three parts:

* **Tools**: functions the model can call, such as reading and editing files, running shell commands, searching the
    web or calling external services through the Model Context Protocol (MCP).
* **Memory and context**: everything that decides what the model sees. This includes the system prompt, instruction
    files such as `AGENTS.md`, the conversation so far, and tricks like *compaction* (summarizing an old conversation)
    and searching the code instead of reading all of it.
* **The agent loop**: the harness sends the conversation to the model, runs the tools it asks for, appends the results
    to the conversation and calls the model again, until the model answers without asking for more tools. Good
    harnesses also verify along the way, for example by running tests or linters, and ask for your permission before
    risky actions.

<figure markdown>
![Image](../figures/agent_harness.png){ width="800" }
<figcaption> An agent is an LLM plus a harness. You talk to it through an interface. </figcaption>
</figure>

As shown in the figure, there is a third layer, the **interface**: the way you talk to the agent. The same harness can
have several interfaces, for example a terminal user interface (TUI), a desktop app, an editor extension or a GitHub
bot. [This video by Theo](https://www.youtube.com/watch?v=ebILGCoN4UU) explains the difference between interface,
harness and LLM well. You will see this in practice below, where you can choose between the terminal and the desktop
interface of the same agent.

<figure markdown>
![Image](../figures/agent_loop.png){ width="700" }
<figcaption> The agent loop: the LLM plans, the harness acts, the result is observed, repeat. </figcaption>
</figure>

There is an ongoing debate about how much the harness matters. The IBM video argues that most of the recent gains in
real-world performance come from better harnesses, so asking "is AI good at X?" only makes sense if you name both the
model and the harness. Theo argues that the differences between the major harnesses are now down to a few percent,
because the model providers train their models to work well inside harnesses. Both agree on the definition above, and
on the practical point that you should pick a harness you like and learn it well.

If you want to see how little magic there is in a harness, the *where to go from here* section at the end of this
module has an optional exercise where you build your own coding agent in around 130 lines of Python.

## The basics

In this section you pick a harness, install it, give it a first task and choose a model for it.

There are many coding agents to choose from. Here is a list of some of the most popular ones (the number of stars is
updated each time this page is built):

```python exec="1"
# this code is being executed at build time to get the latest number of stars
import requests

def get_github_stars(owner_repo):
    url = f"https://api.github.com/repos/{owner_repo}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return data.get("stargazers_count", 0)
    else:
        return None

table =  "| 🤖 Harness | 🏢 Made by | 🔓 Open source | 🖥️ Main interfaces | 📂 Repository | ⭐ GitHub Stars |\n"
table += "|------------|-----------|----------------|-------------------|---------------|-----------------|\n"

data = [
    ("opencode", "Anomaly", True, "Terminal, desktop app", "anomalyco/opencode"),
    ("Claude Code", "Anthropic", False, "Terminal, desktop app, editor, web", "anthropics/claude-code"),
    ("Codex", "OpenAI", True, "Terminal, desktop app, editor, web", "openai/codex"),
    ("Gemini CLI", "Google", True, "Terminal", "google-gemini/gemini-cli"),
    ("GitHub Copilot CLI", "GitHub", False, "Terminal (Copilot is also in VS Code)", "github/copilot-cli"),
    ("Cursor", "Anysphere", False, "Editor, terminal", "cursor/cursor"),
    ("Cline", "Cline", True, "Editor extension", "cline/cline"),
    ("Kilo Code", "Kilo", True, "Editor extension, terminal", "Kilo-Org/kilocode"),
    ("Aider", "Aider", True, "Terminal", "Aider-AI/aider"),
    ("Pi", "Earendil", True, "Terminal", "earendil-works/pi"),
    ("Mistral Vibe", "Mistral", True, "Terminal", "mistralai/mistral-vibe"),
]

for name, maker, open_source, interfaces, repo in data:
    stars_count = get_github_stars(repo)
    stars = f"{stars_count / 1000:.1f}k" if stars_count is not None else "⭐ N/A"
    oss = "✅" if open_source else "❌"
    table += f"| {name} | {maker} | {oss} | {interfaces} | [🔗 Link](https://github.com/{repo}) | {stars} |\n"

print(table)
```

For the closed-source tools, the repository is used for issues and plugins, not for the source code. Pricing and free
tiers change often, so check the current terms of a tool before you rely on it. Note, for example, that Google moved the
free tier for individuals from Gemini CLI to its newer Antigravity CLI in 2026.

**In this course we use [opencode](https://opencode.ai)**. It is open source, it works with models from almost every
provider, it comes with a set of free models so you can start without paying or even creating an account, and it can
run without a human in the loop (headless), which some of the later agentic modules make use of.

!!! tip "Already used to another harness? Then use it"

    Everything in this module, and in the other agentic modules, is about concepts that every modern harness has:
    tools, models, sessions, context, compaction and instruction files. If you already use Claude Code, Codex, Copilot,
    Gemini/Antigravity or another harness, you can keep using it. The commands differ, but the exercises translate
    directly. The table below maps the opencode commands used in this module to some of the other harnesses. Commands
    change often, so check `/help` in your own tool if something does not work.

    ??? note "Command mapping between harnesses"

        | Concept | opencode | Claude Code | Codex | GitHub Copilot CLI | Gemini CLI |
        |---------|----------|-------------|-------|--------------------|------------|
        | Start in the current folder | `opencode` | `claude` | `codex` | `copilot` | `gemini` |
        | Resume | `opencode -c` | `claude -c` | `codex resume --last` | `copilot --continue` | `gemini --resume` |
        | Start a new session | `/new` | `/clear` | `/new` | `/clear` | `/clear` |
        | Switch model | `/models` | `/model` | `/model` | `/model` | `/model` |
        | Compact the session | `/compact` | `/compact` | `/compact` | `/compact` | `/compress` |
        | Instruction file | `AGENTS.md` | `CLAUDE.md` or `AGENTS.md` | `AGENTS.md` | `AGENTS.md` | `GEMINI.md` |
        | Run headless | `opencode run "…"` | `claude -p "…"` | `codex exec "…"` | `copilot -p "…"` | `gemini -p "…"` |

**Installing opencode.** opencode exists in two major versions. Version 2 is the current one, and version 1 now only
receives a few updates and offers to upgrade itself to version 2. **This module uses opencode v2 and was verified with
version 2.4.5**. You should install the newest version available; small differences in the user interface to what is
described here are expected, since opencode is updated several times a week.

You can choose between two interfaces to the same agent: the **terminal user interface (CLI)**, which runs inside your
terminal, and the **desktop app**, which is a normal application window. If you are unsure, we recommend the CLI, since
it is what the rest of the course uses, and it is what this module was verified with. The desktop app is still labeled
beta.

**Choosing a model.** The harness is only half of the agent. The model matters just as much, and you can switch between
models at any time, even in the middle of a session.

opencode comes with a set of **free models** that you can use without an account. Which models are free changes often,
sometimes from week to week, so we cannot tell you which one to use. Some things to keep in mind:

* **Free is not guaranteed.** A model that is free today may not be tomorrow, and each free model has a daily usage
    limit. When you hit it, switch to another free model.
* **Free models may use your data.** Some free models are offered on the condition that your prompts can be logged and
    used for training. The [opencode Zen page](https://opencode.ai/docs/zen/) lists the data policy of each free model.
    Never paste secrets, passwords or private data into a free model, and see this as a reason to stick to the sandbox.
* **There are more free options.** If you run out, the
    [free-coding-models](https://github.com/vava-nessa/free-coding-models) project keeps track of free models from many
    providers. To use models from another provider, connect it with `/connect` in opencode. Many of you will also have
    access to [GitHub Copilot](https://github.com/education) for free through the GitHub student program, which can be
    connected the same way.

!!! tip "Running out of free usage? Consider a subscription"

    The free models are enough for this module, but if you want to use agents a lot, for example in your project or to
    run several agents at once, you will hit the free limits quickly. In that case we recommend a paid subscription. The
    cheapest plans below are all around 10 to 20 dollars a month, and each comes with a harness of its own:

    | Plan | Price per month | Comes with |
    |------|-----------------|------------|
    | [OpenCode Go](https://opencode.ai/go) | $10 | Open models in opencode |
    | [Mistral Pro](https://mistral.ai/pricing) | $14.99 | Mistral models in Mistral Vibe |
    | [ChatGPT Plus](https://chatgpt.com/pricing) | $20 | OpenAI models in Codex |
    | [Claude Pro](https://claude.com/pricing) | $20 | Claude models in Claude Code |

    Prices are in US dollars without VAT and were checked in December 2026. They change often, so check the pricing
    pages before you buy. All four plans have usage limits, and the more expensive tiers of each mainly give you more
    usage.

### ❔ Exercises

1. Install opencode.

    === "CLI"

        On Linux and macOS, install opencode with the official install script:

        ```bash
        curl -fsSL https://opencode.ai/v2/install | bash
        ```

        If you have `npm` installed, you can alternatively use `npm install -g @opencode/cli`, and on macOS you can use
        Homebrew: `brew install anomalyco/tap/opencode-v2`. Note that the old npm package `opencode-ai` is version 1.

        On Windows, opencode recommends running the CLI inside the
        [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install) and using the
        install script above inside WSL. You can alternatively download the standalone Windows build from the
        [opencode docs](https://opencode.ai/docs/), or use the desktop app instead.

    === "Desktop"

        Download the installer for your operating system from the [desktop download page](https://opencode.ai/desktop)
        (`.dmg` for macOS, `.exe` for Windows, and `.deb`, `.rpm` or AppImage for Linux) and install it like any other
        application. On macOS you can also use Homebrew: `brew install --cask opencode-desktop`.

    Check that the installation worked: in the CLI, `opencode --version` should print a version starting with `2.`. In
    the desktop app, the version is shown in the settings.

2. Get the sandbox project. If you have not done so already, download the
    [course repository](https://github.com/SkafteNicki/dtu_mlops) (the green *Code* button on GitHub has a *Download
    ZIP* option). Copy the `s1_development_environment/exercise_files/agent_sandbox` folder to a new location outside
    the course material, for example your home folder:

    ```bash
    cp -r dtu_mlops/s1_development_environment/exercise_files/agent_sandbox ~/agent_sandbox
    cd ~/agent_sandbox
    ```

    The sandbox is a tiny `uv` project with a single function `accuracy` in `src/agent_sandbox/metrics.py` and tests for
    it in `tests/`. Check that it works before letting any agent near it:

    ```bash
    uv run pytest
    ```

    You should see 4 tests pass. Since you work on a copy, you can always start over: if the agent makes a mess,
    delete the folder and copy the sandbox again.

3. Start opencode inside the sandbox folder.

    === "CLI"

        ```bash
        cd ~/agent_sandbox
        opencode
        ```

        <figure markdown>
        ![Image](../figures/opencode_tui.png){ width="700" }
        <figcaption> opencode in the terminal, started inside the sandbox folder. </figcaption>
        </figure>

    === "Desktop"

        Open the app. Below the prompt box you see the current project (`Default Project` on a fresh install).
        Click it, choose *Add project* (`ctrl+o`) and select your `agent_sandbox` folder.

        <figure markdown>
        ![Image](../figures/opencode_desktop.png){ width="700" }
        <figcaption> The opencode desktop app with the sandbox opened as a project. </figcaption>
        </figure>

    Look around the interface. Under the prompt you should see the current *agent* (`Build`) and the current *model*. In
    the CLI, type `/` to see all available commands, and press `ctrl+p` to open the command palette. Find the commands
    for starting a new session, switching model and exiting.

4. Time to let the agent do some work. Remember the loop from above: you give the agent a task, and it will plan,
    call tools, look at the results and repeat until it thinks it is done. Your job is to give it a clear task, and
    afterwards to check the result yourself. **Never take the agent's word that it worked.** Give the agent the
    following task:

    ```txt
    Add precision, recall and f1_score functions to src/agent_sandbox/metrics.py, following the style of
    accuracy, and add tests for them in tests/test_metrics.py. Run the tests with uv run pytest.
    ```

    Watch what happens. Which tools does the agent call, and in which order? Does it read the existing code before it
    starts writing? Does it run the tests on its own?

    !!! note "Free model limits"

        If you get a message saying that you have used today's free messages, the limit is per model. Use `/models` to
        switch to another free model (see exercise 6) and try again.

5. When the agent says it is done, check its work yourself, without asking the agent. The conversation lists every
    file the agent edited (for example `+ 2 edits`), so open those files in your editor and run the tests yourself:

    ```bash
    uv run pytest
    ```

    Read the new functions. Are they correct? Pay special attention to edge cases: what do `precision` and `recall`
    return when there are no positive predictions or no positive labels? Is that what you would expect? If you are not
    happy, ask the agent to fix it, or fix it yourself.

    Note that in our test, opencode ran `uv run pytest` and `uv run ruff` without asking for permission first. By
    default, the agent can do quite a lot on your machine. This is fine in a throwaway copy of a sandbox, but it is
    worth thinking about before you point an agent at something important. The *Agent safety* module covers
    permissions, sandboxing and secrets in detail. Also note that opencode's `/undo` command takes back your last
    message, but in our tests it did not revert the files the agent had already changed.

    ??? success "Solution"

        There is no single correct answer, since the agent writes different code every time. A good solution has
        `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)` and `f1_score = 2 * P * R / (P + R)`, raises the same
        `ValueError`s as `accuracy` on empty or mismatched input, and has a deliberate, tested answer for the cases
        where a denominator is zero (commonly `0.0`, which is also what scikit-learn returns by default, with a
        warning). In our test run the agent added 13 tests, all passing.

6. Open the model selector with `/models` (or `ctrl+x` followed by `m` in the CLI). Type `free` to search for the free
    models. Which free models are available right now? The selector also shows the size of the context window of the
    selected model, for example `262K`. What does this number mean? (You will learn more about this in the
    *context engineering* section below.)

7. Which of the free models is the *best* one? Find out without asking the agent.

    ??? success "Solution"

        A good place to start is [Artificial Analysis](https://artificialanalysis.ai), which runs the same set of
        benchmarks on most models and combines them into an *Intelligence Index*, with separate rankings for coding,
        speed and price. Look up the free models you found and compare them. Keep in mind that benchmarks are only a
        proxy: the best model for *your* task is the one that does best on your task, which is something you can
        measure yourself, for example as done in the *Simple evaluations* module. Also, speed matters a lot for coding
        agents, because the agent loop calls the model many times for a single task.

8. Switch to the model you chose, and make it the default for the sandbox project by creating an `opencode.json` file in
    the root of the sandbox:

    ```json
    {
      "$schema": "https://opencode.ai/config.json",
      "model": "opencode/<model-id>"
    }
    ```

    where `<model-id>` is the id of the model, for example `flint-40b-free`. The id is shown in the model selector, or
    you can list all models with `opencode models`. Check that opencode picks up the config, without asking the agent:
    run `opencode run "Reply with only: ok"` in the sandbox folder. The first line of the output should name your
    model, for example `> build · flint-40b-free`.

9. Some models can think for longer before answering. In opencode this is called the model *variant* or *effort*, and
    you can change it with `/effort` (or `/variants`). Try it on one of your models. What do you expect a higher effort
    to cost?

10. (Optional, DTU students and staff) Connect opencode to [DTU CampusAI](https://campusai.compute.dtu.dk), DTU's own
    model service. It runs open-weight models on GPUs at DTU, so your prompts are not sent to an outside company. That
    makes it the model to use when you work with material you are not allowed to share with a commercial provider,
    which you will need in the *Agent safety* module. It is not a place for everything, though: CampusAI is a research
    project, and it keeps every prompt and response for 30 days (see its
    [privacy statement](https://campusai.compute.dtu.dk/manual/privacy-statement/)), so work under an NDA or export
    control does not belong there either. CampusAI is only reachable from DTU's network, so do this exercise on campus,
    or try DTU's VPN if you are elsewhere.

    1. Sign in at [api.campusai.compute.dtu.dk](https://api.campusai.compute.dtu.dk) with your DTU account and copy
        your API key.

    2. The key is a secret, so keep it out of your project folder, where you might share it or an agent might read it.
        Save it in a file in your home folder that only you can read:

        ```bash
        mkdir -p ~/.config/campusai
        nano ~/.config/campusai/api-key    # paste the key, save and exit
        chmod 600 ~/.config/campusai/api-key
        ```

    3. CampusAI speaks the same API as OpenAI, so opencode can use it as a *custom provider*. Add the provider to your
        global opencode config, `~/.config/opencode/opencode.json` (create the file if it does not exist), so that it
        is available in every project. The `{file:...}` syntax makes opencode read the key from the file you just made:

        ```json
        {
          "$schema": "https://opencode.ai/config.json",
          "provider": {
            "campusai": {
              "npm": "@ai-sdk/openai-compatible",
              "name": "DTU CampusAI",
              "options": {
                "baseURL": "https://api.campusai.compute.dtu.dk/v1",
                "apiKey": "{file:~/.config/campusai/api-key}"
              },
              "models": {
                "chat": { "limit": { "context": 262144, "output": 65536 } },
                "chat:think": { "limit": { "context": 262144, "output": 65536 } }
              }
            }
          }
        }
        ```

        The `limit` of each model tells opencode how large its context window is, so it knows when to compact (more on
        that in the next section). `chat` and `chat:think` are names for whatever model CampusAI currently serves for
        chat, without and with thinking. The [CampusAI manual](https://campusai.compute.dtu.dk/manual/tools/) has the
        current list and settings for other harnesses.

    4. Check that it works, without asking the agent:

        ```bash
        opencode models | grep campusai
        opencode run -m campusai/chat:think "Reply with only: ok"
        ```

        The first command should list `campusai/chat` and `campusai/chat:think`, and the second should print
        `> build · chat:think` followed by `ok`.

    5. Give the agent the task from exercise 4 again, on a fresh copy of the sandbox, using `campusai/chat:think`. How
        does it compare to the free model you picked? Expect it to be weaker: the models CampusAI can run on its own GPUs
        are much smaller than most of the free models opencode offers. If you change the effort, note that CampusAI
        only accepts `none`, `low`, `medium` and `xhigh`; asking for `high` gives an error.

## Context engineering

The model only knows what is in its context, so most of what makes an agent work well comes down to controlling what
goes into that context. This is called *context engineering*, and it covers three things you will work with in this
section: sessions and the context window, instruction files such as `AGENTS.md`, and the tokens you spend.

**Sessions and the context window.** Every conversation with an agent is a **session**. Everything in the session, your
messages, the agent's answers, every file it read and every command output, is stored in the **context window** of the
model: the text the model sees every time it is called. The context window has a maximum size, which for current models
is somewhere between 128 thousand and a few million tokens (a token is a piece of a word, roughly 3/4 of an English word
on average).

You might think that a bigger context window is always better, but there is a catch. The more tokens the model has to
pay attention to, the worse it gets at using them. Each token has to be related to every other token, so the work grows
quadratically: 5 tokens give 10 pairs, but 10,000 tokens give around 50 million. In practice, models make more mistakes,
hallucinate more and forget instructions as the context fills up. This is often called *context rot*, and the part of
the context window where it becomes noticeable is sometimes called the *dumb zone*.

<figure markdown>
![Image](../figures/dumb_zone.png){ width="700" }
<figcaption> The quality of the output goes down as the context fills up. Where the dumb zone starts depends on the
model and the task, and it moves further out with every model generation. </figcaption>
</figure>

[This short video](https://www.youtube.com/shorts/sOd7svdu_1I) puts the start of the dumb zone at around 150 thousand
tokens for current models, up from around 100 thousand half a year earlier, while Anthropic's article on
[effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
explains the reasons in more detail and what harnesses do about it. The practical lessons are:

* **One task, one session.** Start a new session when you start on something new. Old, unrelated context only costs
    you tokens and quality.
* **Keep tasks small, and check each step.** Split big tasks into smaller ones that each fit comfortably in a fresh
    session, and check the result of each one. The arithmetic is unforgiving: if the agent gets each step of a 20-step
    task right 90% of the time, the whole task succeeds only 0.9^20 ≈ 12% of the time when you check at the end. With a
    check after every step and up to three retries, it succeeds about 98% of the time (from Eno Reyes' guest lecture in
    Stanford's [CS146S](https://themodernsoftware.dev)).
* **Compact or hand off long sessions.** *Compaction* replaces the conversation with a summary of it. The harness does
    this automatically when the context is nearly full, but you can also do it yourself. A summary always loses some
    details. In [one developer's analysis of 2,451 of their own sessions](https://langwatch.ai/blog/context-tax-when-to-compact),
    they had to correct the agent in 41.9% of their messages right after a compaction, against 17.7% otherwise.
* **Write decisions down, then start fresh.** When you have used a session to explore options and picked one, ask the
    agent to write the decision to a file and continue in a new session. Otherwise the rejected options stay in the
    context and can blur what you actually want built.
* **Treat strange behaviour as a signal.** If the agent starts forgetting things you told it, or makes up things that
    are not there, it is time for a new session.

**AGENTS.md: standing instructions.** Every new session starts with an empty context, so the agent has to rediscover
your project each time: which commands to run, which conventions to follow and which mistakes to avoid. Instead of
repeating yourself, you can write these things down in an instruction file, which the harness adds to the context at the
start of every session. The [AGENTS.md](https://agents.md) format is a shared standard supported by most harnesses
(Claude Code reads `CLAUDE.md`, but newer versions also read `AGENTS.md`). opencode reads the `AGENTS.md` file in your
project folder (and its parents), and a global one in `~/.config/opencode/AGENTS.md` for your personal preferences
across all projects.

Since the file is added to the context of every session, it is worth keeping it short and useful. Some guidelines:

* **Keep it short.** Models can only follow so many instructions at once. According to
    [HumanLayer](https://www.hlyr.dev/blog/writing-a-good-claude-md), frontier models follow roughly 150 to 200
    instructions reliably, and the system prompt of a harness like Claude Code already uses about 50 of them. Every
    instruction you add makes the model a little worse at following *all* of them, not just the new one. A common
    target is under 300 lines; HumanLayer keeps their own under 60.

* **Do include** the commands to build, test and lint the project, conventions that differ from the defaults, things
    that are easy to get wrong in your project, and where to find more information.
* **Do not include** things the agent can easily find out on its own (such as a full file tree or a copy of the
    README), generic advice like "write clean code", or anything that is no longer true. Outdated instructions are
    worse than none.
* **Write instructions, not wishes.** Clear, specific rules ("run `uv run pytest` before you say you are done") work
    better than vague ones ("make sure the code works").
* **Treat it like code.** Keep it next to the code, review changes to it, and update it when you notice the agent
    making the same mistake twice.

**Tokens: input, output and cached.** Tokens are the unit that models are priced and limited in, so it is worth
understanding where they go. Every time the harness calls the model, it sends the *whole* conversation so far, and gets
a new piece of output back. A provider counts three kinds of tokens:

* **Input tokens**: the new text sent to the model in this call, which it has not seen before.
* **Cached input tokens**: text that is identical to the beginning of a previous call. Providers cache it, so it is
    much faster and typically around 10 times cheaper than normal input tokens.
* **Output tokens**: the text the model produces, including any hidden reasoning. These are the most expensive, often
    4 to 8 times the price of input tokens.

<figure markdown>
![Image](../figures/context_window.png){ width="800" }
<figcaption> What is sent to the model in every step of the agent loop. </figcaption>
</figure>

Because the agent loop calls the model many times for a single task, and each call contains the whole conversation, the
caching is what makes coding agents affordable. It is also why you should avoid changing things at the beginning of the
conversation, such as the system prompt or `AGENTS.md`, in the middle of a session: everything after the change has to
be sent as new input tokens again.

### ❔ Exercises

1. Look at how full the context window is. In the CLI, the number of tokens in the context and the percentage of the
    context window used are shown in the bottom right corner (for example `13.6K (5%)`) and in the sidebar. How full is
    it after your first task?

2. Practice working with sessions:

    1. Start a new, empty session with `/new` (or `ctrl+x` followed by `n`). Ask the agent what you asked it to do in
        the previous session. Does it know?

    2. Exit opencode (`/exit`) and start it again with `opencode -c`. This continues the last session. Is the earlier
        conversation back?

    3. Use `/sessions` (or `ctrl+x` followed by `l`) to see all sessions in the project and switch between them. Note
        that opencode gives each session a title based on its content.

3. Let's see what compaction does to the context. Start a new session and give the agent some facts and a rule:

    ```txt
    Project facts, authoritative for this whole session: (1) the codename is ORCHID-7, (2) the on-call
    engineer is Mira and her phone ends in 4417, (3) backups run at 03:20, (4) deploys are frozen on Fridays.
    Rule: every Python function you write must have a name starting with dtu_. Reply only with: ready
    ```

    Then fill up the context with something big. The sandbox contains a script that generates synthetic server logs,
    with each file being around 47 thousand tokens:

    ```bash
    uv run make_logs.py
    ```

    Ask the agent to `Read the whole file logs/server_01.log with your read tool, all the way to the end. Then reply in
    one line: roughly how many ERROR lines are there?` and note the size of the context afterwards. Is the answer right?
    You can check it yourself with `grep -c " ERROR " logs/server_01.log`.

    Now run `/compact`. Read the summary that the harness produced. Which of the facts made it into the summary? How big
    is the context now? Finally, ask:

    ```txt
    Without using any tools: what is the codename, who is on call and what are her phone digits, when do
    backups run, and which weekday are deploys frozen? Then create helpers.py with three small functions:
    add two numbers, reverse a string, count vowels.
    ```

    Check whether the rule survived, without asking the agent: `grep "^def " helpers.py` should only show functions
    starting with `dtu_`.

    ??? success "Solution"

        In our test with `flint-40b-free`, reading the log took the context from around 10 thousand to 48.6 thousand
        tokens, and the agent counted the 154 `ERROR` lines correctly (it used `grep` itself to be sure).
        After `/compact`, the context was down to 13.2 thousand tokens. The summary listed all four facts and the rule,
        and the agent answered every question correctly and named all three functions with `dtu_`.

        This is the usual outcome with a single compaction and a short list of facts: harnesses are good at keeping
        explicit facts and rules in their summaries. What tends to get lost are details that did not look important
        when the summary was written. In one of our longer experiments, an automatic compaction kept the codename and
        the rule, but dropped the on-call engineer, her phone number and the Friday freeze, and the agent then said it
        had no record of them.

4. (Optional) Try to push the agent into the dumb zone. Generate more log files with
    `uv run make_logs.py --n-files 4`, plant facts and a rule as above, and have the agent read one log file after
    another, asking about the facts after each read. Keep an eye on the context size and note when opencode compacts
    the session automatically. Can you make the agent forget a fact or break the rule before the compaction happens?
    After?

    Since the free models have a daily limit per model, this exercise can use up the limit of a model. If you do it in
    class, pick a different model than your neighbour.

    ??? success "Solution"

        Do not be surprised if you cannot break it. In our experiments with five free models, recall of the facts and
        the rule held all the way up to the automatic compaction, at roughly 160 to 190 thousand tokens for models
        with a 200 thousand token window, and one model with a 1 million token window was still fine at 390 thousand
        tokens. Simple "needle in a haystack" recall is something modern models are explicitly trained for. The
        degradation in real work is more subtle: worse code, missed edge cases and instructions followed less
        carefully. That is much harder to show in a short exercise, but it is the reason for the advice above. The one
        failure we saw came from the automatic compaction, which dropped some of the facts.

5. Start a new session and run `/init`. This makes the agent look through the project and write a first `AGENTS.md`
    for you. Read the result critically. Is everything in it true? Is anything missing? Is there anything you would
    remove?

    Generated instruction files tend to be long, and since every line is in every session, a bad line costs you every
    time. Prune the file with the *no-op test* from Matt Pocock's
    [writing-for-agents](https://github.com/mattpocock/skills) skill: for each sentence, ask whether it changes what the
    agent would do by default. If it does not, delete the whole sentence. How much of the file is left?

6. Let's see the effect of a rule. Add the following line to your `AGENTS.md`:

    ```markdown
    - Every public function in `src/agent_sandbox/metrics.py` must also be imported in
      `src/agent_sandbox/__init__.py` and listed in its `__all__`.
    ```

    Start a **new** session (so the agent sees the updated file), and ask it to `Add a function specificity to the
    metrics module, with a test.` When it is done, check whether it followed the rule. The sandbox has a script that
    checks this, without involving the agent:

    ```bash
    uv run check_exports.py
    ```

    Did the agent follow the rule? If not, why not? Change the rule or the code until the check passes, and try again
    in a new session with another function, for example `balanced_accuracy`.

    ??? success "Solution"

        In our tests, the agent did not get it right on the first try, which is a good lesson in itself:

        1. With the rule above, the agent noticed the rule, but did not follow it. It wrote that the missing exports
            were "a pre-existing inconsistency I left untouched to keep this change scoped". The rule described how
            things *should be*, which did not match how they *were*, and the agent chose not to fix it.
        2. With the rule rewritten as an instruction (`Whenever you add a function to metrics.py, also import it in
            __init__.py and add it to __all__ there. Create __all__ if it does not exist yet.`), the agent exported
            the new function, but *only* the new function, so the check still failed for the old ones. It did exactly
            what it was told and nothing more.

        The fix is to make the code match the rule once (ask the agent to export all existing functions, or do it
        yourself), and then keep the rule as an instruction. Even better, turn the rule into a test, so that
        `uv run pytest` catches it no matter who writes the code. Rules in `AGENTS.md` make the right behaviour more
        likely, while checks make sure it happened.

        This is a general rule. HumanLayer puts it as "never send an LLM to do a linter's job", and
        [Anthropic's guide to steering Claude Code](https://claude.com/resources/articles/steering-claude-code-skills-hooks-rules-subagents-and-more)
        says that anything that must *always* or *never* happen belongs in a hook or a permission, not in prose. Here,
        a test does the same job. You will see hooks and permissions in later modules.

7. Add a rule about code style, for example that every function in `src/` must have type hints and a Google style
    docstring. In a new session, ask for another metric, and check the result with the linter instead of the agent:

    ```bash
    uv run ruff check --select D,ANN src
    ```

8. opencode can print its output as JSON, which includes the token usage of each call to the model. The sandbox has a
    small script, `tokens.py`, that summarizes it:

    ```bash
    opencode run --format json "Say hi" | uv run tokens.py
    ```

    How many input, cached and output tokens did it take to say hi? Where do all the cached tokens come from, when your
    prompt was only two words?

    ??? success "Solution"

        In our test, the output was:

        ```txt
        step    input  cache read  cache write  output  reasoning
           1       18        8576            0      72          0
             -> context sent to the model in this step: 8594 tokens
        total output tokens: 72
        ```

        The roughly 8.5 thousand cached tokens are the harness: opencode's system prompt, the definitions of all its
        tools and the `AGENTS.md` file if there is one. They are sent with every single call to the model, which is
        why even "say hi" costs thousands of tokens. They are cached because they are identical in every call, also
        between sessions.

9. Now ask something that makes the agent use a tool:

    ```bash
    opencode run --format json "Read README.md and tell me in one line what this project is." | uv run tokens.py
    ```

    How many steps (calls to the model) did it take? How does the context grow from one step to the next?

10. Continue the same session with `-c` and ask a follow-up question:

    ```bash
    opencode run --format json -c "And how do I run the tests?" | uv run tokens.py
    ```

    Compare the number of cached and new input tokens to the first call. Then attach a file to the prompt with
    `-f src/agent_sandbox/metrics.py` and ask a question about it. What happens to the input tokens?

11. Take a look at the [pricing of the models](https://opencode.ai/docs/zen/) that opencode offers through its own
    provider, and estimate what the session from your first task would have cost with one of the paid models. You can
    see the token usage of all your sessions with `opencode stats`.

## Where to go from here

You now have a sandbox repository where an agent has added code that you have checked yourself, an `AGENTS.md` with
standing instructions, and an `opencode.json` with your choice of model. Before you move on, check that everything is
in place without involving the agent (exercise 1 below).

If you want to go deeper, the best way to understand a harness is to build one. In the blog post
[The Emperor Has No Clothes: How to Code Claude Code in 200 Lines of Code](https://www.mihaileric.com/The-Emperor-Has-No-Clothes/),
Mihail Eric builds a working coding agent with three tools (list files, read a file and edit a file) and a simple agent
loop. The point of the post is that "the LLM never actually touches your filesystem. It just *asks* for things to
happen", and that everything else in a production harness is refinement of the same loop.

### ❔ Exercises

1. Check that you are done, without involving the agent. The first three commands should
    succeed, and the last one should list both files:

    ```bash
    uv run pytest                          # all tests pass
    uv run ruff check --select D,ANN src   # type hints and docstrings everywhere
    uv run check_exports.py                # all metrics are exported
    ls AGENTS.md opencode.json             # both files exist
    ```

2. (Optional) Read the blog post and implement your own version of the agent. The post uses a paid Anthropic model, so
    to keep it free, create an account on [OpenRouter](https://openrouter.ai), create an API key, and use one of the
    free models there (the model id `openrouter/free` picks one for you). OpenRouter is compatible with the OpenAI API,
    so you can use the `openai` Python package with `base_url="https://openrouter.ai/api/v1"`.

    The blog post makes the model call tools by writing lines such as `tool: read_file({"filename": "a.py"})` in its
    answer. In our tests, free models often ignore such a text protocol and use their own built-in format for tool
    calls instead. Try both, and if the text protocol does not work, use the *native tool calling* of the API (the
    `tools` argument), which is what real harnesses use.

    ??? example "Solution"

        Run it from the folder you want the agent to work in, with your key in the `OPENROUTER_API_KEY` environment
        variable: `uv run tiny_agent.py`.

        ```python linenums="1" title="tiny_agent.py"
        --8<-- "s1_development_environment/exercise_files/tiny_agent.py"
        ```

3. (Optional) Try your agent on the sandbox. Each call prints the number of tokens used. How does it compare to
    opencode's roughly 8 to 10 thousand tokens for "say hi"? What would you add next to make your agent more useful, and
    which of the three parts of a harness (tools, memory and context, the loop) does it belong to?

## 🧠 Knowledge check

1. What is the difference between the LLM and the harness of an agent? When you switched model in this module, which
    of the two did you change?

    ??? success "Solution"

        The LLM is the neural network that turns text into text, including requests for tool calls. The harness is the
        program around it that provides the tools, manages the context and runs the agent loop. Switching model
        changes the LLM, while the harness (opencode, with the same tools, system prompt and `AGENTS.md`) stays the
        same.

2. Why did a two-word prompt like "Say hi" cost thousands of input tokens, and why were most of them cached?

    ??? success "Solution"

        Every call to the model includes the system prompt, the definitions of all tools and the instruction files,
        which in opencode add up to around 8 to 10 thousand tokens before your message. These are identical in every
        call, so the provider can serve them from its cache.

3. When should you start a new session instead of continuing the current one?

    ??? success "Solution"

        When you start on a new, unrelated task, when the context is getting large (well before the dumb zone), and
        when the agent starts to forget instructions or make things up. Before you start a new session on a long
        task, it can help to have the agent write down the current state, for example in a file, so the next session
        can pick it up.

4. What belongs in an `AGENTS.md` file, and what does not?

    ??? success "Solution"

        It should contain short, specific and true instructions that the agent cannot easily find out on its own:
        commands to build, test and lint, conventions that differ from the defaults, and known pitfalls. It should not
        contain generic advice, things that are easy to discover (a file tree or a copy of the README), or outdated
        information, since the whole file is added to the context of every session.

5. Think back to the tasks you gave the agent in this module. Where did the agent go wrong, or what did you have to
    correct or ask again? How did you find out, without asking the agent?

    ??? success "Solution"

        This depends on your own runs. Typical answers are missing or wrong edge cases in the metrics (division by
        zero), rules in `AGENTS.md` that were not followed or followed too literally (as in the solution to the
        `__all__` exercise), and claims that something was done or tested when it was not. In all cases, the way to
        find out was a check that does not depend on the agent: reading the changed code, running `uv run pytest`, the linter
        or the `check_exports.py` script.

6. One of the videos in this module argues that the harness is now the main reason one agent outperforms another,
    while the other argues that the differences between harnesses are only a few percent. How could you find out which
    is true for the kind of tasks you care about?

    ??? success "Solution"

        By measuring it: pick a few representative tasks with a clear way to check the result (for example tests that
        must pass), and run them several times with the same model in different harnesses and with different models
        in the same harness. Then compare the success rate, time and token usage. Since agents are not deterministic,
        a single run of each tells you very little. The *Simple evaluations* module does exactly this kind of
        comparison.

This ends the module on setting up a coding agent. You have an agent that you know how to steer: you know what it is
made of, how to choose its model, how to manage its sessions and context, and how to give it standing instructions.
Most importantly, you have practiced checking its work yourself instead of trusting it. The next agentic module,
*Agent safety*, looks at what an agent is allowed to do on your machine, and how to limit it.

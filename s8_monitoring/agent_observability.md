![Logo](../figures/icons/grafana.png){ align=right width="130"}

# Agent observability

---

!!! info "Agentic Module"

You have spent this session monitoring a model. By now you have probably also used a coding agent for a couple of weeks,
and nobody is monitoring that. How many tokens have you used? What kind of tokens were they? What did the agent actually
do in that session that took half an hour? In this module, you and your agent build a small *agent observer* that
answers these questions from the history your agent already keeps on your machine.

This module is more open than the others. We show you what our own observer looks like, tell you which questions yours
has to answer, and give you a way to check its numbers. How you build it is up to you. You end with the observer in a
repository of your own, with a README that answers the questions about your own usage. Plan about two hours, and a bit
more for the optional last exercise, where you design an observer for a whole team. The module builds on
[System monitoring](monitoring.md), and on what
[Set up a coding agent](../s1_development_environment/coding_agent.md) says about tokens and the context window.

## What your agent leaves behind

Every harness saves your conversations, so that you can resume them. That history has more in it than the text:

* A **session** is one conversation. It is a series of **turns**: your prompt, and everything the agent does until it
    answers.
* A turn is one or more **model calls**. Each one is saved with its model, its time and its tokens, split into new
    input, cache reads, cache writes and output.
* A model call can ask for **tool calls**, which are saved with their input, output and duration. One of these tools
    starts a **subagent**, which is a session of its own.

Together this is a **trace**: the tree of everything that happened from your prompt to the answer. It is the same idea
as the trace of a request through several services, and each box in the tree is called a *span* there too.

| Harness | Where the history is |
| ------- | -------------------- |
| opencode | `~/.local/share/opencode/opencode.db`, a SQLite database |
| Claude Code | `~/.claude/projects/<folder>/<session>.jsonl`, subagents in `<session>/subagents/` |
| Codex | `~/.codex/sessions/<year>/<month>/<day>/*.jsonl` |
| GitHub Copilot CLI | `~/.copilot/session-state/<session>/events.jsonl` |
| Gemini CLI | `~/.gemini/tmp/<project>/chats/` |

None of these formats are a public interface, so they can change with any update. This table was checked in January 2027,
with opencode 2.7.

!!! note "Your history is private"

    The history has every prompt you wrote and every file and command output the agent saw, which can include secrets.
    Keep it out of git, and do not let an agent read it unless you are fine with sending all of it to the provider of
    the model. That is why you get a made-up history below: show that one to your agent, and run the finished observer
    on the real one yourself.

## Building your observer

This is our observer, filled with the made-up history of both harnesses. We built it with agents, as you will. It
collects the history of several machines in a database, and has a Grafana dashboard for the totals and a small web page
for the traces.

<figure markdown>
![Image](figures/agent_observability_dashboard.png){ width="900" }
<figcaption> The totals, and the tokens per day by type. The 50 sessions include 6 subagents. </figcaption>
</figure>

<figure markdown>
![Image](figures/agent_observability_trace.png){ width="900" }
<figcaption> The trace of one session: session, turns, model calls and tools on the left, with cost and time. On the
right, the tokens, input and output of the selected call. </figcaption>
</figure>

Yours can be much smaller and only has to run on your laptop. It should be able to show:

* **How much**: the number of sessions, model calls and tokens, in total and per day.
* **What kind**: the same tokens split into input, cache read, cache write and output, and what they would have cost.
* **What happened**: the trace of any session you pick, with the tokens, duration and content of every call, its tools,
    and its subagents.

## An observer for a whole team

Your observer reads the files of one person on one machine. Now imagine a company with 50 developers. They use different
harnesses, some of them work on several machines, and somebody has to pay the bill. The questions are the same, but the
calls now have to get from 50 laptops to one place. There are three common ways to do that:

* A job on each laptop **uploads the history files**, the same files that your observer reads.
* The harness **sends telemetry** while it runs, typically with OpenTelemetry, as a service does.
* All calls go through a **gateway**, a server between the harness and the provider that logs every call.

The system also has to know who made each call, which turns a dashboard about tokens into a dashboard about people. Who
can see what is then just as important as how the calls are stored.

## ❔ Exercises

1. Copy the [exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s8_monitoring/exercise_files/agent_observability)
    to a folder outside the course material, and create the made-up history:

    ```bash
    cp -r dtu_mlops/s8_monitoring/exercise_files/agent_observability ~/agent_observability
    cd ~/agent_observability
    uv run make_history.py
    ```

    This writes three weeks of sessions to `history/`, once in the format of opencode and once in the format of Claude
    Code. Use the one that matches your own harness. If you use another harness, use the one for opencode, and ask your
    agent to add a second reader for your own history at the end.

2. Look at one model call yourself, before you let an agent near it. Save this as `peek.py` and run it with
    `uv run peek.py`:

    === "opencode"

        ```python
        import json
        import sqlite3
        from pathlib import Path

        path = Path("history/opencode/opencode.db")
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)  # read-only
        query = "select data from session_message where type = 'assistant' order by time_created desc limit 1"
        print(json.dumps(json.loads(connection.execute(query).fetchone()[0]), indent=2))
        ```

    === "Claude Code"

        ```python
        import json
        from pathlib import Path

        folder = Path("history/claude-code/projects")
        path = max(folder.glob("*/*.jsonl"), key=lambda file: file.stat().st_mtime)
        entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        print(json.dumps([entry for entry in entries if entry["type"] == "assistant"][-1], indent=2))
        ```

    Find the tokens. How many tokens did the model see in this call, and how many of them were new? Then do the same
    for your own latest call, by changing the path to `Path.home() / ".local/share/opencode/opencode.db"` or
    `Path.home() / ".claude/projects"`.

    ??? success "Solution"

        The model sees the input, the cache reads and the cache writes together. Only the cache reads were seen in an
        earlier call. Notice that opencode keeps `reasoning` next to `output`, while Claude Code's `output_tokens`
        already includes it. Claude Code also has hardly any `input_tokens`, because nearly everything new is counted
        as a cache write.

3. Is your own history complete? Find your oldest session. If you have used more than one machine, or a harness inside
    a container, where is the rest?

    ??? success "Solution"

        Claude Code deletes transcripts after 30 days unless you raise `cleanupPeriodDays` in its
        [settings](https://code.claude.com/docs/en/settings), and a container takes its history with it when it is
        removed. If you want to look back further than that, you have to copy the history somewhere else regularly.

4. Decide what to build it with. A [Streamlit](../s7_deployment/frontend.md) app that reads the history directly is the
    shortest way to something that works. Other options are a script that writes one HTML file, a database behind the
    Grafana you already have from [System monitoring](monitoring.md), or sending the calls as OpenTelemetry spans to
    an existing trace viewer.

    ??? note "Standards for agent traces"

        OpenTelemetry has [conventions for generative AI](https://github.com/open-telemetry/semantic-conventions-genai)
        with names for these spans, such as `invoke_agent` and `execute_tool`. They are still in development, but many
        trace viewers understand them. Some harnesses can send telemetry on their own, for example
        [Claude Code](https://code.claude.com/docs/en/monitoring-usage). That only covers sessions from the moment you
        turn it on, and this module is about the history you already have.

5. Build it with your agent. Work in a new repository with a copy of the `history/` folder in it, and add `history/` to
    `.gitignore` before the first commit. Get the numbers right first and make the plots afterwards: ask for a command
    that prints a JSON object with these nine numbers for a given history.

    | Key | Meaning |
    | --- | ------- |
    | `sessions` | Sessions you started yourself |
    | `subagents` | Sessions started by another session |
    | `model_calls` | Calls to the model, including those of subagents |
    | `input`, `cache_read`, `cache_write` | Tokens sent to the model, by type |
    | `output` | Every token the model wrote, including reasoning |
    | `tool_calls` | Calls to any tool |
    | `failed_tool_calls` | Calls where the tool failed, or where the command it ran failed |

    ??? example "A prompt to start from"

        ```txt
        Build a small local observer for my coding agent history, as a uv project in this folder. The folder history/
        has made-up opencode history in the same format as the real one: a SQLite database at
        history/opencode/opencode.db. Start by looking at its schema and a few rows. Never read my real history in
        ~/.local/share/opencode.

        1. observer.py with a function that reads the database (read-only) and a command
           `uv run observer.py <path to database>` that prints a flat JSON object with nine numbers and nothing else:
           sessions (started by me), subagents (sessions started by another session), model_calls, input, cache_read,
           cache_write, output (everything the model wrote, including reasoning), tool_calls and failed_tool_calls
           (the tool failed, or it ran a command that failed).
        2. app.py, a Streamlit app that uses observer.py, with the totals, tokens per day by type, a table of sessions
           sorted by tokens, and for a selected session its trace: every model call in order with its time, its tokens
           by type, and its tool calls with input, output and duration, with subagents shown under the call that
           started them.

        Keep it short: standard library, pandas and streamlit only. Run the command when you are done and show me what
        it prints.
        ```

6. Check the numbers without asking the agent. `check_observer.py` knows what is in the made-up history and compares it
    with what your observer prints, here for opencode (use `claude-code` for the other one):

    ```bash
    uv run observer.py history/opencode/opencode.db \
        | uv run ~/agent_observability/check_observer.py opencode
    ```

    Keep going until every line says `ok`. Then open the app. Does it show the same numbers as the command?

    ??? success "Solution"

        These are the usual mistakes, with what `check_observer.py` says about them:

        * *Claude Code, tokens more than 2 times too high.* An answer is saved as one line per block (thinking, text, tool
            call), and every line repeats the tokens of the whole call. Count each `message.id` once.
        * *Output too low, 0.45 times the right number for opencode.* The reasoning tokens are missing.
        * *All tokens a bit too low.* The subagents are missing. In opencode they are sessions with a `parent_id`, and
            in Claude Code they are in the `subagents` folder.
        * *Too few failed tool calls in opencode.* A shell command that fails still has the status `completed`. Its exit
            code is in the `metadata`.

        We gave the prompt above to a free model. Its first version had 8 of the 9 numbers right, and found only 10 of
        the 38 failed tool calls. It corrected the command when we showed it the output of `check_observer.py`, but the
        app still said 10: the model had written the same calculation twice, and fixed one of them. Ask for one
        function that both use, and look at the code to see that you got it.

7. Use the traces. The made-up history has four sessions with a problem that you can't see in the totals. Find them
    with your observer:

    1. Which session used the most tokens, and what filled its context?
    2. Which session has the most failed tool calls? What was the agent stuck on, and would you know from its final
        answer?
    3. In one session, fixing a typo cost about as much as all the work before it. Why?
    4. One session has only two model calls and looks tiny. How many tokens did it really use?

    If your observer can't answer one of them, what is missing? Add it.

    ??? success "Solution"

        1. *Errors in the server log*, with 2.4 million tokens. The second call has 40 thousand new tokens: the agent
            read a whole log file to answer one question. The user then continued in the same session with something
            else, so the log was sent again with each of the 36 calls that followed. This is why you start a new session
            for a new task.
        2. *Test for the drift job*. The agent ran the same test 14 times, and it failed each time because the package
            `evidently` is not installed. The final answer says that the test "should pass once the environment is set
            up", which is easy to read as a success.
        3. *Explain the data pipeline*. The user came back after more than two hours, and the provider had deleted the
            cache, so the whole conversation of 79 thousand tokens was sent as new input again. How long a cache lives
            depends on the provider. At [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
            it is 5 minutes, or an hour if the harness pays extra for it.
        4. *Where is the configuration read?* has 18 thousand tokens of its own, but it started three subagents that
            used 360 thousand tokens each. They all searched for the same thing in different folders.

8. Now run the observer on your own history. Keep the app on your own machine: Streamlit listens on all network
    interfaces by default, so start it with

    ```bash
    uv run streamlit run app.py --server.address 127.0.0.1
    ```

    Compare the totals with a tool somebody else wrote. For opencode that is `opencode stats --all --json`, and
    [ccusage](https://github.com/ccusage/ccusage) reads the history of most harnesses (`npx ccusage@latest`). Do they
    agree? If not, find out who is right.

    ??? success "Solution"

        Small differences are normal, and each one has a reason. These are the ones we found with opencode 2.7:

        * `opencode stats` and the sum over all model calls gave exactly the same tokens.
        * The totals that opencode stores on each session are slightly higher. They include the call that writes the
            title of the session, which is not saved as a message.
        * `ccusage` leaves reasoning out of its `outputTokens`, but includes it in `totalTokens`.
        * `opencode stats` counts a shell command that failed as a tool call that succeeded.

        Large differences usually mean that one of the two misses subagents, counts calls twice, or reads a different
        period.

9. Get to know your own usage. Answer these questions with your observer, and write the answers in the README of its
    repository, with a screenshot of your dashboard. Check that the screenshot does not show anything private. There are
    no solutions, since the answers are yours.

    1. How many tokens have you used during the course, and on how many model calls? Which day was the busiest, and what
        were you working on?

    2. What share of your tokens were cache reads, cache writes, new input and output?

    3. What would the tokens have cost at the list price of the models, and which type cost you the most? What would it
        have cost without a cache? For a free model, use the price of the paid version. If you have a subscription, was
        it worth it?

    4. Open the trace of your most expensive session. What made it expensive: a large file, many turns, a cold cache,
        subagents, or the agent going in circles?

    5. What is the largest number of model calls your agent made for one prompt? Was the prompt a good one?

    6. Which tool does your agent use the most, and which one fails the most? Look at a few of the failures. Is there one
        that keeps coming back?

    7. Choose one thing to change, based on what you found. It can be a line in your `AGENTS.md`, a check, a
        [skill](../s2_organisation_and_version_control/agent_skills.md), another model, or a habit of your own. Write down
        the number you expect to change, and look at it again at the end of the project.

    8. Commit the observer and the README. Check what you are about to publish with `git ls-files`: there should be no
        databases, transcripts or exports of them.

10. (Optional) Design an observer for the company with 50 developers. This is mostly a design exercise, so do it with
    your group, on paper or a whiteboard.

    1. Draw the system that stores and shows the usage of everybody, from the laptop of a developer to the dashboard.
        Decide:

        * **Collecting.** How do the calls get from 50 laptops to you? What happens if a laptop is offline, or if somebody
            turns the collection off?
        * **Identity.** How do you know who made a call, on which machine and for which project?
        * **Storing.** What is one row? What if the same session is sent twice? Use your observer to find out how much
            history you produce in a week, and calculate what 50 people produce in a year.
        * **Showing.** What does a developer need to see, and what does the person who pays need to see?

        ??? success "Solution"

            There is no single right answer, but collecting is the choice that decides most of the others:

            * *A job on each laptop uploads the history files.* You get everything, also from before you started. But it
                has to be installed everywhere, and it breaks when a harness changes its format.
            * *The harness sends telemetry while it runs.* There is little to build. But you only get what the harness
                chooses to send, from the day you turn it on, and a developer may be able to turn it off.
            * *All calls go through a gateway.* It knows the user from their key, and can stop somebody who spends too
                much. But it only sees the model calls and not what happens on the laptop, some harnesses can't be sent
                through it, and if it is down, nobody can work.

            For the rest, a reasonable design is one row per model call and per tool call, with the user, machine, project
            and session on each row, and an id that makes it harmless to receive the same row twice. The totals are small
            and can be kept for years. The prompts and tool outputs are nearly all of the data and nearly all of the risk,
            so store them separately and delete them early, or don't collect them.

            Compare with [how Langfuse is built](https://langfuse.com/self-hosting): new events are first written to
            object storage and put in a queue, a worker moves them to ClickHouse, a database made for analytics, and
            Postgres has things like users and settings. They
            [kept the traces in Postgres as well](https://langfuse.com/blog/2026-03-10-simplify-langfuse-for-scale) until
            the end of 2024, so that is a fine place for you to start.

    2. Decide who can see what. Can your manager read your prompts? Can they see a list of who uses the most tokens? What
        would you want to be told before the system is turned on, and what would you do differently once it is?

        ??? success "Solution"

            Usage per person is personal data, and collecting it at work can be a control measure. In Denmark, the
            [guidance from Datatilsynet](https://www.datatilsynet.dk/Media/0/8/Vejledning%20om%20databeskyttelse%20i%20forbindelse%20med%20ans%C3%A6ttelsesforhold.pdf)
            (in Danish, section 5) says that employees must be told about a control measure and its purpose in clear
            language, normally no later than when it starts.

            One compromise is that you see your own traces, and everybody else sees totals per team. Claude Code has a
            similar default: its [telemetry](https://code.claude.com/docs/en/monitoring-usage) has the tokens and the user,
            but leaves out the prompts unless somebody turns them on. Be careful with lists of who uses the most. Many
            tokens can mean a hard task, a bad habit or an agent that got stuck, and the number doesn't tell you which.

    3. Try the smallest version of it: add a `user` to everything your observer stores, and load the made-up opencode
        history as one user and the Claude Code history as another. Then load both of them once more. The numbers of each
        user should still pass `check_observer.py`, also after the second time.

        ??? success "Solution"

            If the numbers doubled, your rows have no fixed identity. Both harnesses give each model call an id, so use
            the user and that id together as the primary key, and replace the row if it is already there.

## 🧠 Knowledge check

1. Most of the tokens of a coding agent are cache reads. Why, and does that mean that cache reads are also what you pay
    most for?

    ??? success "Solution"

        Each model call sends the whole conversation again, and everything except the newest part is already in the
        cache. A session with many calls therefore reads the same tokens many times. In the made-up history, 9 out of 10
        tokens are cache reads. Whether they also cost the most depends on the prices: a cache read is typically around
        10 times cheaper than new input, and output is several times more expensive than input. That is why you have to
        split the tokens by type before you can say anything about cost.

2. Two observers read the same history, and one of them finds twice as many tokens. How would you find out which one is
    right?

    ??? success "Solution"

        Take one short session and count it by hand from the raw history. Then compare the number of model calls before
        you compare tokens: if one observer has more calls than there are answers from the model, it counts something
        twice. A made-up history where you know the answer does the same for all cases at once, and can be used as a test.

3. What can you see in a trace that you can't see in a dashboard with totals? Compare with what you monitored in
    [System monitoring](monitoring.md).

    ??? success "Solution"

        The totals tell you that something is unusual, and the trace tells you why. This is the same as with metrics and
        traces of a service: a latency panel shows that requests got slower, and a trace of one slow request shows which
        step took the time. An agent needs traces even more, since each session takes a different path, and a session
        that went in circles still ends with a polite answer.

4. Where did your agent go wrong while it built the observer, and how did you find out?

    ??? success "Solution"

        This depends on your own run. Typical answers are the mistakes from the solution about `check_observer.py`, a
        trace view that silently leaves out subagents or failed calls, and an agent that says the numbers are verified
        when it only ran the code. You find the first with a history where the answer is known, and the others by
        looking up a session that you remember.

This ends the module on agent observability. You have treated your agent like any other system in production: you
collected what it does, checked the numbers, and looked at single traces to understand them. You built the observer
yourself to learn what is in the data, and now you know what the numbers mean and how to check them.

At work, you would more likely use one of the packages that exist for this. In a
[survey by LangChain](https://www.langchain.com/2026-state-of-agent-engineering) from the end of 2025, 89% of 1,340
respondents had some form of observability for the agents they build, and 62% could look at single steps and tool calls.
LangChain sells such a tool and anybody could answer, so don't read too much into the exact numbers. These are good
places to start:

| Kind | Examples | What you get |
| ---- | -------- | ------------ |
| Trace platform | [Langfuse](https://langfuse.com/resources/engineering/coding-agent-tracing), [MLflow](https://mlflow.org/docs/latest/genai/tracing/), [Phoenix](https://arize.com/docs/phoenix) | Stores traces and shows them with tokens, cost and users. All three can run on your own server and can trace coding agents, for example with the [Langfuse plugin for opencode](https://langfuse.com/integrations/developer-tools/opencode) |
| Gateway | [LiteLLM](https://docs.litellm.ai/docs/proxy/cost_tracking) | One address for many providers, with a key, a budget and the spending for each user or team |
| The monitoring you already have | [Claude Code telemetry](https://code.claude.com/docs/en/monitoring-usage), [Grafana Cloud](https://grafana.com/docs/grafana-cloud/monitor-infrastructure/integrations/integration-reference/integration-claude-code/) | The harness sends its usage with OpenTelemetry to Prometheus and Grafana, like any other service |
| Local tool | [ccusage](https://github.com/ccusage/ccusage) | Totals from the history on your own machine, without a server |

The same packages are used for the agents and LLM applications you build yourself, where the traces come from your own
users. Before you connect one to your harness, check where it sends your prompts.

If you want to read more:

* [How LangChain made coding agent spend predictable](https://www.langchain.com/blog/how-we-made-coding-agent-spend-predictable)
    is about a company that did the team exercise for its own developers, including what did not work.
* [AgentOps: Enabling Observability of LLM Agents](https://arxiv.org/abs/2411.05285) goes through the existing tools and
    lists what should be traced over the lifetime of an agent.

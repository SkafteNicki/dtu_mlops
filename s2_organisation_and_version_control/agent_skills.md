

# Creating good, reproducible skills

---

!!! info "Agentic Module"

![image](../figures/agent_skills_folder.png){ align=right width="300" }

Skills are folders of instructions that save your agent's context window by only being loaded on demand. In this module, you will learn the basics of modern agent skills. 

You will get the opportunity to create your own skills, which come in handy in the project, since it allows your team to make standardlise procedures such as PR review, commits, documentation, etc for your agents. This module also provides a unique opportunity to build your personal DTU HPC skill, that most likely will be quite useful at some point in your DTU compute career.


## What is a skill?

At its core, a skill is a folder containing a **SKILL.md** file. This file consists of metadata (name and description, at minimum) and instructions that tell an agent how to perform a specific task. Skills can also bundle scripts, reference materials, templates, and other resources.

```text
my-skill/
├── SKILL.md          # Required: metadata + instructions
├── scripts/          # Optional: executable code
├── references/       # Optional: documentation
├── assets/           # Optional: templates, resources
└── ...               # Any additional files or directories
```

The agent only loads the metadata into its context window on startup. When a task matches a skill's description, the agent reads the full SKILL.md instructions into context. The agent follows the instructions, optionally executing bundled code or loading referenced files as needed. This 3-stage process is called **progressive disclosure**

## Why use Agent Skills

Skills' primary reason to exist is to avoid filling up the context window with unnecessary information. Without them, your AI agent would a lot faster reach the 'Dumb Zone' mentioned in module A1. Skills give the agent:

* **Domain expertise** Capture specialised knowledge - from connecting to DTU HPC to getting the correct Overleaf-formatted text
* **Repeatable workflows** Turn multi-step tasks into consistent, auditable procedures with specific tests
* **Cross-product reuse** The skills you build can be reused by yourself in different projects or shared across your organisation. 

* **Modular** Replace or upgrade skills without changing the whole system. 


## How to create a skill

Creating a skill is as simple as creating one file `.agents/skills/<skill-name>/SKILL.md`. 

The file should contain name and description encapsulated by three hyphen-minuses `---` and then the body. 

1. **name**: A short identifier for the skill. Must match the folder name.
2. **description**: Tells the agent when to use this skill. This is how the agent decides whether to activate it.
3. **The body**: Instructions the agent follows when the skill activates. Here, the agent is instructed to generate a random number using a terminal command, substituting the number of sides from the user’s request.


??? note ".agents/skills/code-review-and-quality/SKILL.md Example"

                
        ---
        name: code-review-and-quality
        description: Conducts multi-axis code review. Use before merging any change. 
        Use when reviewing code written by yourself, another agent, or a human. 
        Use when you need to assess code quality across multiple dimensions before it enters the main branch. 
        Use when asked to review a diff or a pull request, even when the diff is pasted inline.
        ---

        # Code Review and Quality

        ## Overview

        Multi-dimensional code review with quality gates. 
        Every change gets reviewed before merge, no exceptions. 
        Review covers five axes: correctness, readability, architecture, security, and performance.

        **The approval standard:** Approve a change when it definitely improves overall code health, even if it isn't perfect. Perfect code doesn't exist — the goal is continuous improvement. Don't block a change because it isn't exactly how you would have written it. If it improves the codebase and follows the project's conventions, approve it.

        ## When to Use

        - Before merging any PR or change
        - After completing a feature implementation
        - When another agent or model produced code you need to evaluate
        - When refactoring existing code
        - After any bug fix (review both the fix and the regression test)...


## Best practices 

Skills are essential for utilizing agents to their fullest potential. However, they are a tool designed for a specific purpose and they should be written with that in mind. Here are some best practices designed by [Mihail Eric](https://docs.google.com/presentation/d/15bPu5c-i8D8McTh6l7SpUPk2n9M_Y-CdDQLfyzL8RD8/edit?slide=id.g37c53c6a7a5_0_3#slide=id.g37c53c6a7a5_0_3) 

Keep scope focused - One skill, one clearly defined task
Maintain your own collection of skills that you can easily port across projects
Mine your own transcripts 
 - Skills are processes written as markdown - dig your own chats to see where you intervened or corrected
 - Chefs bring their own knives between kitchens - poteto
Don’t burn tokens/time reinventing the wheel - Equip agents with a CLI tool and wrap the boilerplate in a skill


!!! tip "Debugging"

        | Problem | Check | Fix |
        |---------|-------|-----|
        | Not triggering | YAML syntax | Improve the description and add trigger phrases |
        | Not loading | Path and file name | Correct the path or file name |
        | Wrong skill used | Overlap between descriptions | Make descriptions more distinct from each other |
        | Being shadowed | Priority hierarchy | Rename if needed |
        | Plugin skills missing | `/plugin` for errors | Run `/reload-plugins` |
        | Runtime failure | Dependencies, permissions, and paths | Fix whichever is missing or wrong |





### ❔ Exercises

In these exercises you will write a small skill that decides how your agent writes commit messages, and check that the
agent uses it.

1. If you have not done so already in S1, copy the `s1_development_environment/exercise_files/agent_sandbox` folder to a
    new location outside the course material, for example your home folder:

    ```bash
    cp -r dtu_mlops/s1_development_environment/exercise_files/agent_sandbox ~/agent_sandbox
    cd ~/agent_sandbox
    ```

    You will create your first agent skill in this sandbox. The skill is about commits, so the sandbox has to be a git
    repository. If it is not one already, make it one:

    ```bash
    git init -b main
    git add .
    git commit -m "Initial commit"
    ```

2. Decide what you want to teach your agent. It could be anything from how to write docstrings to which language it
    should respond in. If you cannot decide, use the example below, which the rest of the exercises follow.

    ??? example "Solution"

        A `commit-description` skill that makes the agent write all commit messages in the same format.

3. Create a folder for your skill inside the sandbox. The folder name is also the name of the skill.

    ```bash
    mkdir -p .agents/skills/commit-description
    ```

4. Create a `SKILL.md` file inside the folder. Keep it short, and use the best practices above. Pay special attention to
    the description, since it is all the agent sees when it decides whether to load the skill.

    ??? example "Solution"

        ```markdown title=".agents/skills/commit-description/SKILL.md"
        ---
        name: commit-description
        description: Commit message rules for this project. Always load this skill before running git commit.
        ---

        1. Stage the changes and run `git diff --cached` to see what will be committed.
        2. Write a commit message with a one-line summary, followed by these two lines:

            What: one sentence on what the commit changes.
            Why: one sentence on why the change is needed.
        ```

5. Check that your skill shows up in opencode or your preferred harness.

    === "CLI"

        Start `opencode` inside the sandbox folder and type `/skills`. Your skill should be in the list.

    === "Desktop"

        Open the sandbox folder in the opencode app and type `/skills`. Your skill should be in the list.

6. Start a new session and give the agent a task where it should use the skill, without mentioning the skill. Look for a
    call to the `skill` tool in the conversation. Then check the result yourself, without asking the agent:

    ```bash
    git log -1
    ```

    Does the commit message follow your format? If the agent did not load the skill, make the description clearer, try
    another model, or name the skill in your prompt.

    ??? example "Solution"

        ```txt
        Add a function random_labels(n) to src/agent_sandbox/metrics.py that returns n random 0/1 labels, and commit
        the changes.
        ```

        The commit message should have a summary, a `What:` line and a `Why:` line. In our tests, one free model loaded
        the skill in most runs, while another only did so when the prompt ended with `Use the commit-description skill.`

7. Add a reference file to your skill, and tell the agent in `SKILL.md` when to read it. The agent does not know what
    the file is for unless you say so.

    ??? example "Solution"

        ```text
        .agents/skills/
        └── commit-description/
            ├── SKILL.md
            └── references/
                └── commit-policy.md
        ```

        Write one rule in `commit-policy.md`:

        ```markdown
        The one-line summary must start with `[sandbox]`.
        ```

        Then add a third step to the end of `SKILL.md`:

        ```markdown
        3. Read `references/commit-policy.md` and make sure the message follows it.
        ```

8. Start a new session, give the agent another small task that ends with a commit, and run `git log -1` again. Does the
    message follow the rule from your reference file?

    ??? example "Solution"

        ```txt
        Add a function count_positives(labels) to src/agent_sandbox/metrics.py that returns the number of 1s, and
        commit the changes.
        ```

        The first line of the commit message should now start with `[sandbox]`.


## Where Skills live

You can store skills in different places depending on who needs them:

* **Personal skills** go in ~/.agents/skills (your home directory). These work in all your projects on this machine. This could be your commit message style or how you like code explained. Cloud sessions don't read this folder. 

* **Project skills** go in .agents/skills inside the root directory of your repository. Anyone who clones the repo gets these skills automatically. This is where team standards live, like your preferred ML setup, documentation standard, pr-review, and colors for website design. 


Find your personal skills on mac by pressing `Shift + Command + G:` and enter `~/.agents/skills`

## HPC

DTU Computing Center provides High Performance Computing (HPC) services to all staff and students at DTU. If you are a compute student, chances are that you already have or will at some point have to deal with setting up a SSH connection and send jobs to the HPC Clusters. This is often considered a dounting task, and is a great usecase for a personal agent skill. 

The HPC documentation can be found on this [website](https://www.hpc.dtu.dk). This skill is build on the [login](https://www.hpc.dtu.dk/?page_id=2501) and [batch job](https://www.hpc.dtu.dk/?page_id=1416) sections.   

### ❔ Exercises

1. If you intend to use the HPC outside of DTU wifi and you done so already, install the DTU VPN from this [website](https://net.ait.dtu.dk/vpn/)

    ![image](../figures/agent_skill_cisco_vpn.png){ align=right width="300" }

    1. The download will require you to give access to the cisco app in settings, do so. 

    2. When you open the Cisco Secure Client, enter vpn.dtu.dk under AnyConnect and press Connect.

    3. Login with your DTU credentials. Be ready with [your multifactor authentication](https://www.inside.dtu.dk/en/it-information-technology/it-access-and-network/multifaktorgodkendelse-mfa#set-up-multi-factor-authentication-mfa) to accept the request. Sometimes Cisco does not send a notification to your phone, so you will have to refresh your microsoft authentication app, when you enter your DTU credentials.

    4. You can now connect to the HPC outside of DTU

2. In the terminal, connect to the HPC with the command below and keep the terminal open. The extra options let your
    agent use the connection until you log out, without seeing your password. On Windows, do this inside WSL.

    ```bash
    ssh -M -S ~/.ssh/dtu-hpc <userid>@login2.gbar.dtu.dk
    ```

    You can see your active jobs with the command `bstat`.

    !!! warning "The agent can act as you on the HPC"

        While you are logged in, the agent can do everything you can do on the HPC, including deleting your files. Keep
        an eye on what it runs, and log out with `exit` when you are done.

3. Open the `.agents/skills` folder using the shortcut explained in the "Where Skills live" section above. Create two
    new folders named `submit-job-to-hpc` and `fetch-result-from-hpc`.

4. In the `submit-job-to-hpc` folder, copy this `SKILL.md` file and create a `references` folder with the `jobscript.sh`
    file below. Replace `<userid>` with your own. Read through them and try to make sense of how they work.

    ??? example "SKILL.md"

        ```markdown
        ---
        name: submit-job-to-hpc
        description: How to run a program on the DTU HPC. Always load this skill before writing or submitting a job.
        ---

        1. Run `ssh -S ~/.ssh/dtu-hpc -O check dtu-hpc`. If there is no open connection, stop and ask the user to log in
           with `ssh -M -S ~/.ssh/dtu-hpc <userid>@login2.gbar.dtu.dk` in their own terminal. Never try to log in
           yourself, and never ask for a password.
        2. Copy `references/jobscript.sh` and change the name, resources and command. Do not ask for more time, memory
           or cores than the job needs. Memory is per core.
        3. Show the job script to the user, and wait for a yes before you continue.
        4. Make the folder `~/jobs/<job name>` on the HPC, and copy the files to it with
           `scp -o ControlPath=~/.ssh/dtu-hpc <files> dtu-hpc:jobs/<job name>/`. Submit the job with
           `ssh -S ~/.ssh/dtu-hpc -o BatchMode=yes dtu-hpc "cd ~/jobs/<job name> && bsub < jobscript.sh"`. Never run the
           program itself over `ssh`.
        5. Add the job id and the HPC folder to `hpc_jobs.txt` in the current folder. Do not wait for the job.
        ```

    ??? example "references/jobscript.sh"

        ```bash
        #!/bin/sh
        # Queue and name of the job
        #BSUB -q hpc
        #BSUB -J my_job
        # Number of cores, all on the same computer
        #BSUB -n 1
        #BSUB -R "span[hosts=1]"
        # Memory per core, and the limit where the job is killed
        #BSUB -R "rusage[mem=1GB]"
        #BSUB -M 1GB
        # Maximum run time (hh:mm)
        #BSUB -W 00:05
        # Send an email when the job is done
        #BSUB -N
        # Files for output and errors, where %J is the job id
        #BSUB -o my_job_%J.out
        #BSUB -e my_job_%J.err

        python3 my_script.py
        ```

5. In the `fetch-result-from-hpc` folder, copy this `SKILL.md` file and replace `<userid>` again. Read through this as
    well.

    ??? example "SKILL.md"

        ```markdown
        ---
        name: fetch-result-from-hpc
        description: How to get results from the DTU HPC. Always load this skill when the user says an HPC job is done.
        ---

        1. Run `ssh -S ~/.ssh/dtu-hpc -O check dtu-hpc`. If there is no open connection, stop and ask the user to log in
           with `ssh -M -S ~/.ssh/dtu-hpc <userid>@login2.gbar.dtu.dk` in their own terminal. Never try to log in
           yourself, and never ask for a password.
        2. Find the job id and the HPC folder in `hpc_jobs.txt` in the current folder. If they are not there, ask the
           user. Never guess a result.
        3. Run `ssh -S ~/.ssh/dtu-hpc -o BatchMode=yes dtu-hpc "bjobs <job id>"`. If the job is still waiting or
           running, say so and stop.
        4. Copy the output and error files to a local `results` folder with
           `scp -o ControlPath=~/.ssh/dtu-hpc dtu-hpc:<HPC folder>/<file> results/`.
        5. Read both files, and tell the user if the job succeeded and what the result was.
        ```

6. Open up opencode. Ask it to run the `train_solution.py` on the DTU HPC cluster.

7. In the terminal connected to the HPC, list the jobs again and confirm you see the latest job.

8. The HPC sends you an email when the job is done. When you receive it, ask opencode to fetch the result from
    `train_solution.py`.


## Agent Skills in Code

A harness needs very little code to support skills. It follows the three stages of progressive disclosure from the
beginning of this module, and each stage can be written as one small function:

| Stage | Function | Who calls it, and when | What enters the context window |
|-------|----------|------------------------|--------------------------------|
| 1. Discover | `load_skill_catalog` | The harness, once at startup | The name and description of every skill |
| 2. Activate | `read_skill_instructions` | The model, when a task matches a description | The full `SKILL.md` of that skill |
| 3. Execute | `read_skill_resource` | The model, when the instructions mention a file | The content of that file |

The first function is not a tool. The harness runs it before the conversation starts and puts the result in the system
prompt, so the model always knows which skills exist. The other two are tools, so the model decides when to call them.
Real harnesses work in the same way. In opencode, the tool for the second stage is the `skill` tool you saw in the
first exercises.

### ❔ Exercises

1. (Optional) Give your tiny agent the ability to use skills. Start from the agent you wrote in module A1, or from a copy
    of [tiny_agent.py][tiny-agent].

    1. Write `load_skill_catalog()`. It should find every `.agents/skills/*/SKILL.md` file and return a text with the
        name and description of each skill. Add the text to the system prompt.

        ??? example "Solution"

            The metadata is the text between the first two `---`, and it is written in YAML. Add `pyyaml` to the
            dependencies at the top of your script to be able to import `yaml`.

            ```python
            SKILLS_FOLDER = Path(".agents/skills")


            def load_skill_catalog() -> str:
                """Return one line with the name and description of each skill."""
                catalog = ""
                for file in sorted(SKILLS_FOLDER.glob("*/SKILL.md")):
                    metadata = yaml.safe_load(file.read_text().split("---")[1])  # the text between the first two ---
                    catalog += f"- {metadata['name']}: {metadata['description']}\n"
                return catalog
            ```

    2. Write the two tools `read_skill_instructions(skill)` and `read_skill_resource(skill, path)`, and add them to the
        `TOOLS` dictionary. The model sees the docstring of each tool, so use it to say when the tool should be used.

        ??? example "Solution"

            ```python
            def read_skill_instructions(skill: str) -> str:
                """Read the instructions of a skill. Use this before you start on a task that matches the skill."""
                return (SKILLS_FOLDER / skill / "SKILL.md").read_text()


            def read_skill_resource(skill: str, path: str) -> str:
                """Read a file that the instructions of a skill refer to, for example references/policy.md."""
                return (SKILLS_FOLDER / skill / path).read_text()
            ```

    3. Compare your agent with the full solution. To keep it short, it only looks for skills in the project
        folder, and it only has the two skill tools, not the tools for listing, reading and editing files.

        ??? example "Solution"

            ```python linenums="1" title="tiny_agent_with_skills.py"
            --8<-- "s2_organisation_and_version_control/exercise_files/tiny_agent_with_skills.py"
            ```

2. (Optional) Try your agent on the skill you made in the first exercises. Copy your script, or
    `tiny_agent_with_skills.py`, to the sandbox folder and start it there with your OpenRouter key from module A1:

    ```bash
    cd ~/agent_sandbox
    export OPENROUTER_API_KEY=<your-key>
    uv run tiny_agent_with_skills.py
    ```

    The agent cannot run commands, so ask it to write a commit message instead of making a commit. Which tools does it
    call, and in which order?

    ??? example "Solution"

        ```txt
        Write a commit message for this change: I added a function random_labels(n) to metrics.py, because we need
        random labels for testing. Only write the message, do not commit.
        ```

        With the `commit-description` skill, the agent should first call `read_skill_instructions` and then
        `read_skill_resource`, since the last step in `SKILL.md` says to read `references/commit-policy.md`. The message
        should start with `[sandbox]` and have a `What:` and a `Why:` line. If the agent does not use the skill, name
        the skill in your prompt or run it again, since `openrouter/free` can pick a different model each time.

[tiny-agent]: https://github.com/SkafteNicki/dtu_mlops/blob/dbb5ba342bdfa6fdc3fcb95e4ef1e9e5792c46be/s1_development_environment/exercise_files/tiny_agent.py

## 🧠 Knowledge check

1. What is an agent skill, and what files and folders can it contain?

    ??? success "Solution"

        An agent skill is a folder of reusable instructions for a specific task. It requires a `SKILL.md` file with
        metadata and instructions. It can also contain scripts, reference material, templates, assets, and other
        supporting resources.

2. Explain progressive disclosure and why skills help keep an agent's context focused.

    ??? success "Solution"

        The agent loads only skill metadata at startup. When a skill matches the current task, it loads the full
        `SKILL.md` instructions and can then read bundled files or run scripts as needed. This exposes specialized
        knowledge only when it is relevant instead of filling the context window with every skill up front.

3. Which parts of `SKILL.md` help the agent decide when to use a skill?

    ??? success "Solution"

        The YAML frontmatter is important: `name` gives the skill a short identifier that matches the folder name,
        and `description` explains what the skill does and which trigger phrases or situations should activate it.
        The Markdown body contains the instructions used after activation.

4. How should you decide whether a skill belongs in `~/.agents/skills` or `.agents/skills`?

    ??? success "Solution"

        Put a reusable personal preference or workflow in `~/.agents/skills`, since that collection works across
        projects on the same machine. Put team standards and project-specific procedures in `.agents/skills` in the
        repository, so collaborators receive the skills when they clone the project.

5. What are good ways to keep a skill focused and reliable?

    ??? success "Solution"

        Give one skill one clearly defined task, keep its instructions modular and reusable, and write a specific
        description with clear trigger phrases. Distinct descriptions prevent overlapping skills from competing. Add
        scripts or references only when they support the task, and test the skill in the harness after changing it.

6. A skill is not triggering or is using the wrong instructions. What should you check?

    ??? success "Solution"

        Check YAML syntax and trigger description first, then verify the skill is in the correct location and that
        `SKILL.md` has the expected name and file name. If the wrong skill is selected, make the descriptions more
        distinct. For a runtime failure, check dependencies, permissions, paths, and the priority or shadowing rules
        of the harness.

You now have the concepts and practical workflow needed to create and maintain agent skills. You know how skills use
progressive disclosure, how to structure and locate them, and how to write focused, reusable instructions. Use the
exercise skill you created as a starting point, then improve it with references or scripts and test that it activates
from the scenarios your agent should handle.




















<!--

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
-->

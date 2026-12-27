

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

6. Open up opencode in an empty folder. Ask it to write a Python script that prints the first 1000 prime numbers and run
    it on the DTU HPC cluster.

7. In the terminal connected to the HPC, list the jobs again and confirm you see the latest job. A short job may already
    be done.

8. The HPC sends you an email when the job is done. When you receive it, ask opencode to fetch the result. Open the
    output file yourself. The last prime number should be 7919.

9. (Optional) Run a real training job with `train_solution.py` from the [Code structure](code_structure.md) module:

    * Make a new folder with `train_solution.py`, `data_solution.py` and `model_solution.py` from the `exercise_files`
        folder, and your `data/processed` folder. Rename `data_solution.py` to `data.py` and `model_solution.py` to
        `model.py`, since those are the names the training script imports.

    * In the terminal connected to the HPC, run `linuxsh` to move away from the login node, and install the packages the
        script needs. They take up around 6 GB. Leave again with `exit`.

        ```bash
        curl -LsSf https://astral.sh/uv/install.sh | sh
        ~/.local/bin/uv venv ~/hpc_env --python 3.12
        ~/.local/bin/uv pip install --python ~/hpc_env/bin/python torch torchvision matplotlib typer
        ```

    * Open up opencode in the new folder and give it the task below. Read the job script before you say yes. Did
        the agent change the memory and time limits?

        ```txt
        Run train_solution.py as a job on the DTU HPC with ~/hpc_env/bin/python. It needs data.py, model.py and the
        data folder, 2 GB of memory and 15 minutes.
        ```

    * When you receive the email, ask opencode to fetch the result together with
        `reports/figures/training_statistics.png`. Open the figure. Does the training loss go down?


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

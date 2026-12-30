![Logo](../figures/icons/skills.png){ align=right width="130"}

# Creating good, reproducible skills

---

!!! info "Agentic Module"

![image](../figures/agent_skills_folder.png){ align=right width="300" }

Skills are folders of instructions that save your agent's context window by only being loaded on demand. In this module,
you will learn the basics of modern agent skills.

You will get the opportunity to create your own skills, which come in handy in the project, since they allow your team
to standardise procedures such as PR reviews, commits and documentation for your coding agents. This module also
provides a unique opportunity to build your personal DTU HPC skills, which most likely will be quite useful at some
point in your DTU compute career.

## What is a skill?

At its core, a skill is just a folder containing a **SKILL.md** file. This file consists of metadata (name and
description, at minimum) and instructions that tell an agent how to perform a specific task. Skills can also bundle
scripts, reference materials, templates, and other resources. You have to put these in separate files and in the
SKILL.md file ask the agent to use them.

```text
my-skill/
├── SKILL.md          # Required: metadata + instructions
├── scripts/          # Optional: executable code
├── references/       # Optional: documentation
├── assets/           # Optional: templates, resources
└── ...               # Any additional files or directories
```

The agent only loads the metadata into its context window on startup and caches it. When a task matches a skill's
description, the agent reads the full SKILL.md instructions. The agent follows the instructions, optionally executing
bundled code or loading referenced files into its context window only as needed. This 3-stage process is called
*progressive disclosure*.

**Why use agent skills.** 

Skills' primary reason to exist is to avoid filling up the context window with unnecessary
information. Without them, your AI agent would reach the 'Dumb Zone' mentioned in the
[Set up a coding agent](../s1_development_environment/coding_agent.md) module a lot faster. However, skills also give
the agent:

* **Domain expertise.** Capture specialised knowledge - from connecting to DTU HPC to getting the correct
    Overleaf-formatted text
* **Reproducible workflows.** Turn multi-step tasks into consistent, auditable procedures. Even when a
    new session, or the agent of a teammate, gets the same task, the result has the same structure.
* **Cross-product reuse.** The skills you build can be reused by yourself in different projects or shared across your
    project team in for instance the MLOps course.
* **Modular.** Replace or upgrade skills without changing the whole system - You can plug & play with skills from
    different authors. ALWAYS read a skill before installing it, since it can contain dangerous scripts that your agent
    will follow automatically.

## How to create a skill

Creating a skill is as simple as creating one file `.agents/skills/<skill-name>/SKILL.md`.

The file should contain name and description encapsulated by three hyphen-minuses `---` and then the body.

1. `name`: A short identifier for the skill. Must match the folder name.
2. `description`: Tells the agent when to use this skill. This is how the agent decides whether to activate it.
3. **The body**: Instructions the agent follows when the skill activates. In the example below, the agent is told how to
    review code.

??? note ".agents/skills/code-review/SKILL.md Example"

        ---
        name: code-review
        description: Review code changes for bugs and improvements. Use when asked to review code or inspect a pull request.
        ---

        # Code Review

        1. Read the changed code and surrounding files.
        2. Look for bugs, security problems, and unclear code.
        3. Report issues with the file name and line number.
        4. Suggest a simple fix for each issue.
        5. Do not change the code unless asked.

!!! tip "More Metadata"
    A SKILL.md file can also contain these optional metadata fields:

    - `license`: Specifies the license that applies to the skill.
    - `compatibility`: Describes the environments or tools the skill requires.
    - `metadata`: Contains additional key-value information for the agent or tool. For example:

        ```yaml
        metadata:
          opencode/autoinvoke: false  # Set to false to prevent the agent from calling it by itself
        ```

**Best practices.** 

Skills are essential for utilizing agents to their fullest potential. However, they are a tool
designed for a specific purpose and they should be written with that in mind. Here are some best practices designed by
[Mihail Eric](https://docs.google.com/presentation/d/15bPu5c-i8D8McTh6l7SpUPk2n9M_Y-CdDQLfyzL8RD8/edit?slide=id.g37c53c6a7a5_0_3#slide=id.g37c53c6a7a5_0_3).

* Keep scope focused - One skill, one clearly defined task
* Put trigger situations and request phrases in the description
* Keep the body under 500 lines. To keep it short, use this test by
    [Matt Pocock](https://github.com/mattpocock/skills): Check each sentence, does it change behaviour compared to the
    default? If not, delete the sentence.
* Don't put all information in the SKILL.md file, but use references so the agent can load them when it needs them.
* Keep a verification skill so the agent checks its own work
* Maintain your own collection of skills that you can easily port across projects and keep updating them. This course
    recommends the [AIHero Skills](https://www.aihero.dev/skills)

!!! tip "What does not belong in a skill"

    - Put stable project facts in instruction files such as `AGENTS.md`
    - Put requirements that must always happen in hooks or tests
    - Leave documentation as a last resort

**Debugging best practices.** 

Most problems with a skill have a simple fix:

| Problem | Fix |
| ------- | --- |
| Not triggering | Improve the description and add trigger phrases |
| Not loading | Correct the path or file name |
| Wrong skill used | Make descriptions more distinct from each other |
| Being shadowed | Rename if needed, because some personal or native skill with the same name, might take priority |
| New or changed skill missing | Restart opencode and start a new session |
| Runtime failure | Read through your SKILL and identify the problem. |

Some may wonder why they can't just ask the agent to write the skill. It can, but it will often produce something
verbose that takes up too much of the context window. It may not use the same sharp domain-specific terminology and
intent as you.

### ❔ Exercises

In these exercises you will write a small skill of your choice, check that the agent uses it, and add it to your own
project.

1. If you have not done so already in S1, copy the `s1_development_environment/exercise_files/practice_project` folder to
    a new location outside the course material, for example your home folder:

    ```bash
    cp -r dtu_mlops/s1_development_environment/exercise_files/practice_project ~/practice_project
    cd ~/practice_project
    ```

2. Decide what you want to teach your agent. Preferably, pick something you have had to correct the agent on at least
    twice, for example how it writes commit messages or which language it responds in. If you cannot think of anything,
    use the example below, which the rest of the exercises follow.

    ??? example "Solution"

        A `function-docstring` skill that makes the agent write a docstring in every new function, with certain
        preferences.

3. Create a folder for your skill inside the practice project. The folder name is also the name of the skill.

    ```bash
    mkdir -p .agents/skills/function-docstring
    ```

4. Create a `SKILL.md` file inside the folder. Keep it short, and use the best practices above. Pay special attention to
    the description, since it is all the agent sees when it decides whether to load the skill.

    ??? example "Solution"

        ```markdown title=".agents/skills/function-docstring/SKILL.md"
        ---
        name: function-docstring
        description: Docstring rules for this project. Always load this skill before writing a Python function.
        ---

        Write a docstring with a one-line summary, followed by these lines:
         - Parameters: If the function takes any parameters, explain what their values are
         - Why: one sentence on why the function is needed. Ask the user if you do not know.
         - Author: the name you get from `git config user.name`.
         - Date: Last date the function was modified.
        ```

5. Check that the skill is put together correctly with the `check_skill.py` script from the exercise files. It checks
    the metadata, that the name matches the folder, and that every file you mention in the skill's own `scripts/`,
    `references/` and `assets/` folders exists.

    ```bash
    uv run <path-to-dtu_mlops>/s2_organisation_and_version_control/exercise_files/check_skill.py \
        .agents/skills/function-docstring
    ```

6. Next check that your skill shows up in opencode or your preferred harness.

    === "CLI"

        Start `opencode` inside the `practice_project` folder and type `/skills`. Your skill should be in the list.

    === "Desktop"

        Open the `practice_project` folder in the opencode app and type `/skills`. Your skill should be in the list.

7. Start a new session with opencode and give the agent a task where it should use the skill, without
    mentioning the skill. Look for a call to the `skill` tool in the conversation and verify the result in the code.

    ??? example "Solution"

        ```txt
        Add a function random_labels(n) to src/practice_project/metrics.py that returns n random 0/1 labels. We need it
        to test the metrics.
        ```

        Look for a call to the `skill` tool with `function-docstring` in the conversation.

8. Check that your skill is reproducible. Give the agent the same kind of task in three new sessions, and compare the
    three results yourself. They should have the same structure, but not necessarily the same text. If the structure
    differs, make the instructions in `SKILL.md` more precise and try again.

    ??? example "Solution"

        First delete `random_labels` from the previous exercise. Then use one of these prompts in each session:

        ```txt
        Add a function count_positives(labels) to src/practice_project/metrics.py that returns how many labels are 1.
        We need it to see if a dataset is balanced.
        ```

        ```txt
        Add a function flip_labels(labels) to src/practice_project/metrics.py that swaps 0 and 1 in a list of labels.
        We need it to test the metrics on wrong predictions.
        ```

        ```txt
        Add a function has_one_class(labels) to src/practice_project/metrics.py that returns True if all labels are the
        same. We need it to skip datasets with only one class.
        ```

        All three docstrings should have a one-line summary followed by the `Parameters`, `Why`, `Author` and `Date`
        lines in that order. If only some of them have an extra section, for example `Raises`, the structure is not the
        same. You can then add this line to `SKILL.md`: "Do not add other sections to the docstring."

9. (Optional) Add a script to your skill that checks the result of your skill, and tell the agent in `SKILL.md`
    when to run it.

    ??? example "Solution"

        ```text
        .agents/skills/
        └── function-docstring/
            ├── SKILL.md
            └── scripts/
                └── check_docstrings.py
        ```

        ```python title="check_docstrings.py"
        """List the functions in a file that miss a Why:, Author: or Date: line in their docstring."""

        import ast
        import sys
        from pathlib import Path

        for node in ast.walk(ast.parse(Path(sys.argv[1]).read_text())):
            if isinstance(node, ast.FunctionDef):
                docstring = ast.get_docstring(node) or ""
                missing = [line for line in ("Why:", "Author:", "Date:") if line not in docstring]
                if missing:
                    print(f"{node.name} is missing {', '.join(missing)}")
        ```

        Then add this to the end of `SKILL.md`:

        ```markdown
        When you are done, run `uv run .agents/skills/function-docstring/scripts/check_docstrings.py <file>`.
        If it lists a function you wrote, fix the docstring and run the script again.
        Leave the other functions as they are.
        ```

10. Copy your skill to the project you created in the [Code structure](code_structure.md) module, so everyone who clones
    the project gets it. Run this from the `practice_project` folder:

    ```bash
    mkdir -p <path-to-your-project>/.agents/skills
    cp -r .agents/skills/<skill-name> <path-to-your-project>/.agents/skills/
    ```

11. Open your project's terminal. Try to add and commit the skills file using the git CLI commands taught in
    [git](git.md). Check your results using `git ls-files .agents/skills`, which should list the SKILL.md.

    ??? example "Solution"

        ```bash
        git add .
        git commit -m "feat: add agent skills that <skill-description>"
        ```

## Where Skills live

You can store skills in different places depending on who needs them:

* **Project skills** go in `.agents/skills` inside the root directory of your repository. Anyone who clones the repo
    gets these skills automatically. This is where team standards live, like your preferred ML setup, documentation
    standard, pr-review, and colors for website design.

* **Personal skills** go in `~/.agents/skills` (your home directory). These work in all your projects on your
    computer. This could be your commit message style or how you like code explained. Cloud sessions don't read this
    folder.

If you use Claude Code, put your skills in `.claude/skills` and `~/.claude/skills` instead, since its
[documentation](https://code.claude.com/docs/en/skills) does not list `.agents/skills`.

To find your personal skills in your file browser:

=== "Mac"

    Press `Shift + Command + G` in Finder and enter `~/.agents/skills`.

=== "Windows"

    If you run opencode inside WSL, it looks in the home folder of WSL, which is not the same as your Windows home
    folder. Open the skills folder in File Explorer by running this inside WSL:

    ```bash
    mkdir -p ~/.agents/skills
    cd ~/.agents/skills
    explorer.exe .
    ```

    If you run opencode directly on Windows, enter `%USERPROFILE%\.agents\skills` in the File Explorer address bar.

=== "Linux"

    Press `Ctrl + L` in your file manager and enter `~/.agents/skills`.

## HPC

DTU Computing Center provides High Performance Computing (HPC) services to all staff and students at DTU. If you are a
computer science student, chances are that you already have or will at some point have to deal with setting up an SSH
connection and sending jobs to the HPC Clusters. This is often considered a daunting task, and is a great use case for a
personal agent skill. The HPC documentation is explained in this [module](../s10_extra/high_performance_clusters.md)
later in the course and can be found on this [website](https://www.hpc.dtu.dk). These skills are built on the
[login](https://www.hpc.dtu.dk/?page_id=2501) and [batch job](https://www.hpc.dtu.dk/?page_id=1416) sections.

### ❔ Exercises

1. If you intend to use the HPC outside of DTU wifi and have not done so already, install the DTU VPN from this
    [website](https://net.ait.dtu.dk/vpn/)

    ![image](../figures/agent_skill_cisco_vpn.png){ align=right width="200"}

    1. The download will require you to give access to the Cisco app in settings, do so.

    2. When you open the Cisco Secure Client, enter vpn.dtu.dk under AnyConnect and press Connect.

    3. Login with your DTU credentials. Be ready with
        [your multifactor authentication](https://www.inside.dtu.dk/en/it-information-technology/it-access-and-network/multifaktorgodkendelse-mfa#set-up-multi-factor-authentication-mfa)
        to accept the request. Sometimes Cisco does not send a notification to your phone, so you will have to refresh
        your Microsoft authentication app right after you enter your DTU credentials.

    4. You can now connect to the HPC outside of DTU

2. In the terminal, connect to the HPC with the command below and keep the terminal open. The extra options let your
    agent use the connection until you log out, without seeing your password.

    === "Mac"

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    === "Windows"

        Run this command inside WSL. You also have to run opencode inside WSL in the following exercises, since it
        cannot use the connection from outside WSL:

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    === "Linux"

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    !!! warning "The agent can act as you on the HPC"

        While you are logged in, the agent can do everything you can do on the HPC, including deleting your files. Keep
        an eye on what it runs, and log out with `exit` when you are done. We will take a deeper dive into
        agent safety in the [agent safety module](../s3_reproducibility/agent_safety.md).

3. Confirm that you have no active jobs using the command `bstat`.
4. Open the `.agents/skills` folder on your computer (Not the HPC terminal) using the shortcut explained in the "Where
    Skills live" section above. Create two new folders named `submit-job-to-hpc` and `fetch-result-from-hpc`.

5. In the `submit-job-to-hpc` folder, copy this `SKILL.md` file and create a `references` folder with the `jobscript.sh`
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

6. In the `fetch-result-from-hpc` folder, copy this `SKILL.md` file and replace `<userid>` again. Read through this as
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

7. Open opencode in a new terminal. Ask it to write a Python script that prints the first 1000 prime numbers and run it
    on the DTU HPC cluster.

8. In the terminal connected to the HPC, list the jobs again and confirm you see the latest job. A short job may already
    be done.

9. The HPC sends you an email when the job is done. When you receive it, ask opencode to fetch the result. Open the
    output file yourself.

10. (Optional) Try to get opencode to transfer and run the hpc_train_small_nn.py file on the HPC then fetch the results
    to the exercise folder. Open the output file yourself, and check that the last line is `Final accuracy: 1.000`.

These exercises equip you with a powerful tool: the HPC. The HPC is a shared and limited DTU resource, and you are
responsible for your actions with the agents that use it. Be careful and try to understand its basic rules, but take
advantage of it as much as you can and spare your computer's CPU.

## 🧠 Knowledge check

1. What is an agent skill, and what files and folders can it contain?

    ??? success "Solution"

        An agent skill is a folder of reusable instructions for a specific task. It can contain:

        * `SKILL.md` (required): the metadata and the instructions.
        * `scripts/` (optional): code the agent can run.
        * `references/` (optional): documentation the agent can read when it needs it.
        * `assets/` (optional): templates and other resources.

2. Which parts of `SKILL.md` help the agent decide when to use a skill?

    ??? success "Solution"

        The YAML frontmatter is important: `name` gives the skill a short identifier that matches the folder name,
        and `description` explains what the skill does and which trigger phrases or situations should activate it.
        The Markdown body contains the instructions used after activation.

3. What are good ways to keep a skill focused and reliable?

    ??? success "Solution"

        * Give each skill one clearly defined task.
        * Write a specific description with clear trigger phrases, and make it distinct from your other skills.
        * Add scripts or references only when they support the task, and say in `SKILL.md` when to use them.
        * Test the skill in a new session after you change it.

4. Why are the HPC skills well suited as personal skills, and why is the work split into `submit-job-to-hpc` and
    `fetch-result-from-hpc` instead of one skill?

    ??? success "Solution"

        * **Personal**: you log in with your own DTU user, and you will want to use the HPC from many projects.
        * **Two skills**: submitting a job and fetching its result are two separate tasks. A job can take hours, so you
            will often do them in different sessions, and each session then only loads the instructions it needs.

5. Where did the agent not follow your skill, and what did you change to fix it?

    ??? success "Solution"

        This depends on your skill. With the docstring skill, a typical mistake is that the agent makes up the `Why:`
        line instead of asking you, or forgets the `Date:` line. You find it by reading the docstring, not by asking the
        agent. Possible fixes are to write the instruction more precisely, for example "Stop and ask the user why the
        function is needed before you write it", or to let a script check the result. Try the fix in a new session,
        since the old one still has the old instructions in its context.

This ends the module on agent skills. You have written a skill, checked it yourself instead of trusting the agent, and
shared it through your repository. Skills are also what skill packs are made of: curated sets of skills that take an
agent through a full software development cycle. Working inside such a pack is what separates *agentic engineering* from
*vibe coding*, and now you can read, judge and extend the skills your agent works with.

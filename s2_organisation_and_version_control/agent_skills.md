

# Creating good, reproducible skills

---

!!! info "Agentic Module"

![image](../figures/agent_skills_folder.png){ align=right width="300" }

Skills are folders of instructions that save your agent's context window by only being loaded on demand. In this module, you will learn the basics of modern agent skills. 

You will get the opportunity to create your own skills, which come in handy in the project, since it will allow your team to make standardlise procedures such as PR review, commits, documentation etc for your coding agents. This module also provides a unique opportunity to build your personal DTU HPC skills, that most likely will be quite useful at some point in your DTU compute career.

## What is a skill?

At its core, a skill is just a folder containing a **SKILL.md** file. This file consists of metadata (name and description, at minimum) and instructions that tell an agent how to perform a specific task. Skills can also bundle scripts, reference materials, templates, and other resources. You have to put these in separate files and in the SKILL.md file ask the agent to use them.

```text
my-skill/
├── SKILL.md          # Required: metadata + instructions
├── scripts/          # Optional: executable code
├── references/       # Optional: documentation
├── assets/           # Optional: templates, resources
└── ...               # Any additional files or directories
```

The agent only loads the metadata into its context window on startup and caches it. When a task matches a skill's description, the agent reads the full SKILL.md instructions. The agent follows the instructions, optionally executing bundled code or loading referenced files into its context window only as needed. This 3-stage process is called **progressive disclosure**.

## Why use Agent Skills

Skills' primary reason to exist is to avoid filling up the context window with unnecessary information. Without them, your AI agent would a lot faster reach the 'Dumb Zone' mentioned in module A1. However, skills also give the agent:

* **Domain expertise** Capture specialised knowledge - from connecting to DTU HPC to getting the correct Overleaf-formatted text
* **Repeatable workflows** Turn multi-step tasks into consistent, auditable procedures with specific tests
* **Cross-product reuse** The skills you build can be reused by yourself in different projects or shared across your project team in for instance the MLOps course. 
* **Modular** Replace or upgrade skills without changing the whole system - You can plug & play with skills from different authors. Check out this [marketplace](https://www.skillleaderboard.com) for skills.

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

!!! tip "More Metadata"
        A SKILL.md file can also contain other fields in the metadata that control how the skill is presented or invoked:

        - `argument-hint`: describes the arguments a user should provide when invoking the skill.
        - `model`: specifies the model to use when the skill is active.
        - `disable-model-invocation: true`: prevents the model from automatically invoking the skill.


## Best practices 

Skills are essential for utilizing agents to their fullest potential. However, they are a tool designed for a specific purpose and they should be written with that in mind. Here are some best practices designed by [Mihail Eric](https://docs.google.com/presentation/d/15bPu5c-i8D8McTh6l7SpUPk2n9M_Y-CdDQLfyzL8RD8/edit?slide=id.g37c53c6a7a5_0_3#slide=id.g37c53c6a7a5_0_3).


 - Keep scope focused - One skill, one clearly defined task

 - Put trigger situations and request phrases in the description
 - Keep the body under 300 lines. Check each sentence, does it change behaviour compared to the default? If not, delete
the sentence 
 - Dont put all information in the SKILL.md file, but use reference so the agent can load them when it needs.
 - Keep a verification skill so the agent checks its own work
 - Maintain your own collection of skills that you can easily port across projects and keep updating them. This course recommend the [AIHero Skills](https://www.aihero.dev/skills)

<!-- 
!!! tip "What does not belong in a skill"

        - Put stable project facts in instruction files such as `CLAUDE.md`
        - Put requirements that must always happen in hooks or tests
        - Leave documentation as a last resort
-->


**Debugging Best Practices**

| Problem | Fix |
|---------|-----|
| Not triggering | Improve the description and add trigger phrases |
| Not loading | Correct the path or file name |
| Wrong skill used | Make descriptions more distinct from each other |
| Being shadowed | Rename if needed, because some personal or native skill with the same name, might take priority |
| Plugin skills missing | Run `/reload-plugins` |
| Runtime failure | Read through your SKILL and identify the problem. |


Some may wonder why can't they just ask the agent to write it the Skill. It can, but it will produce something verbose that often take too much of the context window. It may not use the sharp domain-specific terminology and same intent as you. 



### ❔ Exercises

In these exercises you will write a small skill of your choice, and check that the agent
uses it.

1. If you have not done so already in S1, copy the `s1_development_environment/exercise_files/agent_sandbox` folder to a
    new location outside the course material, for example your home folder:

    ```bash
    cp -r dtu_mlops/s1_development_environment/exercise_files/agent_sandbox ~/agent_sandbox
    cd ~/agent_sandbox
    ```


2. Decide what you want to teach your agent. It could be anything from how to write commit messages to which language it
    should respond in. If you cannot decide, use the example below, which the rest of the exercises follow.

    ??? example "Solution"

        A `function-docstring` skill that makes the agent write a docstring in every new function, with certain preferences.

3. Create a folder for your skill inside the sandbox. The folder name is also the name of the skill.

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

5. Check that your skill shows up in opencode or your preferred harness.

    === "CLI"

        Start `opencode` inside the sandbox folder and type `/skills`. Your skill should be in the list.

    === "Desktop"

        Open the sandbox folder in the opencode app and type `/skills`. Your skill should be in the list.

6. Start a new session and give the agent a task where it should use the skill, without mentioning the skill. Look for a
    call to the `skill` tool in the conversation. Then open the file the agent changed and check the result yourself,
    without asking the agent. If the agent did not load the skill, make the description clearer, try another model, or name the skill in your prompt.

    ??? example "Solution"

        ```txt
        Add a function random_labels(n) to src/agent_sandbox/metrics.py that returns n random 0/1 labels. We need it to
        test the metrics.
        ```

        Check the command history for the function-docstring tool

7. (Optional) Add a script to your skill that checks the docstrings, and tell the agent in `SKILL.md` when to run it.
    The agent can forget a line, but a script checks the same way every time.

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

        Give the agent another small task in a new session, and check in the conversation that it runs the script.


## Where Skills live


=== "Mac"

        You can store skills in different places depending on who needs them:


    * **Project skills** go in .agents/skills inside the root directory of your repository. Anyone who clones the repo gets these skills automatically. This is where team standards live, like your preferred ML setup, documentation standard, pr-review, and colors for website design. 

    * **Personal skills** go in ~/.agents/skills (your home directory). These work in all your projects on your computer. This could be your commit message style or how you like code explained. Cloud sessions don't read this folder. 

    Find your personal skills by opening `~/.agents/skills` in your file browser by pressing `Shift + Command + G` and enter `~/.agents/skills`.

=== "Windows"

    You can store skills in different places depending on who needs them:


    * **Project skills** go in .agents/skills inside the root directory of your repository. Anyone who clones the repo gets these skills automatically. This is where team standards live, like your preferred ML setup, documentation standard, pr-review, and colors for website design. 

    * **Personal skills** go in ~/.agents/skills (your home directory). These work in all your projects on your computer. This could be your commit message style or how you like code explained. Cloud sessions don't read this folder. 

    Find your personal skills by opening `~/.agents/skills` in your file browser by entering `%USERPROFILE%\.agents\skills` in the File Explorer address bar.

=== "Linux"

    You can store skills in different places depending on who needs them:


    * **Project skills** go in .agents/skills inside the root directory of your repository. Anyone who clones the repo gets these skills automatically. This is where team standards live, like your preferred ML setup, documentation standard, pr-review, and colors for website design. 

    * **Personal skills** go in ~/.agents/skills (your home directory). These work in all your projects on your computer. This could be your commit message style or how you like code explained. Cloud sessions don't read this folder. 

    Find your personal skills by opening `~/.agents/skills` in your file browser by pressing `Ctrl + L` in your file manager and enter `~/.agents/skills`.

## HPC

DTU Computing Center provides High Performance Computing (HPC) services to all staff and students at DTU. If you are a compute student, chances are that you already have or will at some point have to deal with setting up a SSH connection and send jobs to the HPC Clusters. This is often considered a dounting task, and is a great usecase for a personal agent skill.  The HPC documentation can be found on this [website](https://www.hpc.dtu.dk). This skill is build on the [login](https://www.hpc.dtu.dk/?page_id=2501) and [batch job](https://www.hpc.dtu.dk/?page_id=1416) sections.   

### ❔ Exercises



1. If you intend to use the HPC outside of DTU wifi and you done so already, install the DTU VPN from this [website](https://net.ait.dtu.dk/vpn/)

    ![image](../figures/agent_skill_cisco_vpn.png){ align=right width="200"}


    1. The download will require you to give access to the Cisco app in settings, do so. 

    2. When you open the Cisco Secure Client, enter vpn.dtu.dk under AnyConnect and press Connect.

    3. Login with your DTU credentials. Be ready with [your multifactor authentication](https://www.inside.dtu.dk/en/it-information-technology/it-access-and-network/multifaktorgodkendelse-mfa#set-up-multi-factor-authentication-mfa) to accept the request. Sometimes Cisco does not send a notification to your phone, so you will have to refresh your microsoft authentication app, right after you enter your DTU credentials.

    4. You can now connect to the HPC outside of DTU

2. In the terminal, connect to the HPC with the command below and keep the terminal open. The extra options let your
    agent use the connection until you log out, without seeing your password.

    === "Mac"

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    === "Windows"

        Run this command inside WSL:

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    === "Linux"

        ```bash
        ssh -M -S ~/.ssh/dtu-hpc <enter dtu username here>@login2.gbar.dtu.dk
        ```

    

    !!! warning "The agent can act as you on the HPC"

        While you are logged in, the agent can do everything you can do on the HPC, including deleting your files. Keep
        an eye on what it runs, and log out with `exit` when you are done.

3. Confirm that you have no active using the command `bstat`.
4. Open the `.agents/skills` folder on your computer (Not the HPC terminal) using the shortcut explained in the "Where Skills live" section above. Create two new folders named `submit-job-to-hpc` and `fetch-result-from-hpc`.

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

7. Open up opencode in new terminal. Ask it to write a Python script that prints the first 1000 prime numbers and run
    it on the DTU HPC cluster`.

8. In the terminal connected to the HPC, list the jobs again and confirm you see the latest job. A short job may already
    be done.

9. The HPC sends you an email when the job is done. When you receive it, ask opencode to fetch the result. Open the
    output file yourself. 

10. (Optional) Try to get opencode to transfer and run the hpc_train_small_nn.py file on the HPC then fetch the results to the exercise folder. 


## Agent Skills in Code

A harness needs very little code to support skills. It follows the three stages of progressive disclosure from the
beginning of this module, and each stage can be written as one small function:

| Stage | Function | Who calls it, and when | What enters the context window |
|-------|----------|------------------------|--------------------------------|
| 1. Discover | `load_skill_catalog` | The harness, once at startup | The name and description of every skill |
| 2. Activate | `read_skill_instructions` | The model, when a task matches a description | The full `SKILL.md` of that skill |
| 3. Execute | `read_skill_resource` | The model, when the instructions mention a file | The content of that file |


### ❔ Exercises

1. (Optional) Give your tiny agent the ability to use skills. Start from the agent you wrote in module A1, or from a copy
    of [tiny_agent.py][tiny-agent].

    1. Write `load_skill_catalog()` function. It should find every `.agents/skills/*/SKILL.md` file and return a text with the
        name and description of each skill. 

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


    2. Add the text that `load_skill_catalog()` returns to the system prompt.

        ??? example "Solution"

            ```python
            system_prompt = (
                f"You are a coding assistant working in {Path.cwd()}. Use the tools to inspect and edit files.\n"
                f"You have these skills:\n{load_skill_catalog()}"
            )
            ```

    3. Write the two tools `read_skill_instructions(skill)` and `read_skill_resource(skill, path)`, and add them to the
        `TOOLS` dictionary next to the tools you already have. The model sees the docstring of each tool, so use it to
        say when the tool should be used.

        ??? example "Solution"

            ```python
            def read_skill_instructions(skill: str) -> str:
                """Read the instructions of a skill. Use this before you start on a task that matches the skill."""
                return (SKILLS_FOLDER / skill / "SKILL.md").read_text()


            def read_skill_resource(skill: str, path: str) -> str:
                """Read a file that the instructions of a skill refer to, for example references/policy.md."""
                return (SKILLS_FOLDER / skill / path).read_text()
            ```

    4. Compare your agent with the full solution. It can still list, read and edit files like `tiny_agent.py`, and the
        skill functions come on top. To keep it short, it only looks for skills in the project folder.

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

    Give it a task where it should use your skill and edit a file. Remember the agent cannot run commands, so it cannot look up information

    ??? example "Solution"

        ```txt
        Add a function random_letters(n) to src/agent_sandbox/metrics.py that returns n random letters. Use the function-docstring skill to add a docstring for the function. My name is <your-name> and the date is <today>.
        ```

[tiny-agent]: https://github.com/SkafteNicki/dtu_mlops/blob/dbb5ba342bdfa6fdc3fcb95e4ef1e9e5792c46be/s1_development_environment/exercise_files/tiny_agent.py

## 🧠 Knowledge check

1. What is an agent skill, and what files and folders can it contain?

    ??? success "Solution"

        An agent skill is a folder of reusable instructions for a specific task. It can contain:

        * `SKILL.md` (required): the metadata and the instructions.
        * `scripts/` (optional): code the agent can run.
        * `references/` (optional): documentation the agent can read when it needs it.
        * `assets/` (optional): templates and other resources.

2. Explain progressive disclosure and why skills help keep an agent's context focused.

    ??? success "Solution"

        A skill is loaded in three stages:

        * **Discover**: at startup, only the name and description of every skill are loaded.
        * **Activate**: when a task matches a description, the agent loads the full `SKILL.md` of that skill.
        * **Execute**: the agent reads bundled files or runs scripts when the instructions mention them.

        Specialized knowledge only enters the context window when it is relevant, so you can have many skills without
        filling the context up front.

3. Which parts of `SKILL.md` help the agent decide when to use a skill?

    ??? success "Solution"

        The YAML frontmatter is important: `name` gives the skill a short identifier that matches the folder name,
        and `description` explains what the skill does and which trigger phrases or situations should activate it.
        The Markdown body contains the instructions used after activation.

4. How should you decide whether a skill belongs in `~/.agents/skills` or `.agents/skills`?

    ??? success "Solution"

        Ask who needs the skill:

        * **Only you, in all your projects**: put it in `~/.agents/skills`. It works across projects on the same
            machine.
        * **Everyone on the project**: put it in `.agents/skills` in the repository. Collaborators get it when they
            clone the project.

5. What are good ways to keep a skill focused and reliable?

    ??? success "Solution"

        * Give each skill one clearly defined task.
        * Write a specific description with clear trigger phrases, and make it distinct from your other skills.
        * Add scripts or references only when they support the task, and say in `SKILL.md` when to use them.
        * Test the skill in a new session after you change it.

6. A skill is not triggering or is using the wrong instructions. What should you check?

    ??? success "Solution"

        It depends on the problem:

        * **The skill is not in the list**: check the folder, the file name `SKILL.md` and the YAML syntax.
        * **The skill is in the list, but not used**: make the description clearer and add trigger phrases.
        * **The wrong skill is used**: make the descriptions more distinct, and check if another skill has the same
            name.
        * **The skill is used, but fails**: check dependencies, permissions and paths.

7. How can you check that the agent used your skill and followed it, without asking the agent?

    ??? success "Solution"

        * **Was it loaded?** Look for a call to the `skill` tool in the conversation.
        * **Was it followed?** Look at the result itself. For the docstring skill, open the file and check that the
            docstring has a `Why:` and an `Author:` line.

        Loading a skill does not guarantee that the agent follows every step, so check both.

8. Why are the HPC skills well suited as personal skills, and why is the work split into `submit-job-to-hpc` and
    `fetch-result-from-hpc` instead of one skill?

    ??? success "Solution"

        * **Personal**: you log in with your own DTU user, and you will want to use the HPC from many projects.
        * **Two skills**: submitting a job and fetching its result are two separate tasks. A job can take hours, so you
            will often do them in different sessions, and each session then only loads the instructions it needs.

9. A harness can support skills with the functions `load_skill_catalog`, `read_skill_instructions` and
    `read_skill_resource`. Which of them are tools the model can call, and why is one of them not a tool?

    ??? success "Solution"

        `read_skill_instructions` and `read_skill_resource` are tools, because the model decides when a task needs
        them. `load_skill_catalog` is not a tool. The harness calls it once at startup and puts the result in the
        system prompt. Without it, the model would not know which skills exist, and so not know what to ask for.

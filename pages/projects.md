# Project work

[Slides](../slides/day5_project.pdf){ .md-button }

Approximately 1/3 of the course time is dedicated to doing project work. The projects will serve as the basis of your
exam. In the project, you will essentially re-apply everything that you learn throughout the course to a self chosen
project. The overall goals with the project are:

* Being able to work in a group on a larger project
* To formulate a project within the provided guidelines
* Apply the material taught in the course to the problem
* Present your findings

In the projects you are free to work on whatever problem that you want. If you want inspiration for projects, here are
some examples

1. [Classification of tweets](https://github.com/nielstiben/MLOPS-Project)

2. [Translating from English to German](https://github.com/MikkelGodsk/dtu_mlops_exam_project)

3. [Classification of scientific papers](https://github.com/eyhl/group5-pyg-dtu-mlops)

4. [Classification of rice types from images](https://github.com/Snirpurin/MLOPS_group3)

We hope most students will be able to form groups by themselves. Expected group size is between 3 and 5. If you are not
able to form a group, please make sure to post in the `#looking-for-group` channel on Slack or make sure to be present
on the 4th day of the course (the day before the project work starts) where we will help students that have not found a
group yet.

## Open-source tools

We strive to keep the tools taught in this course as open-source as possible. The great thing about the open-source
community is that whatever problem you are working on, there is probably some package out there that can get you
at least some of the way. For the project, we want to encourage you to explore and find frameworks/packages/tools that
are not covered in the course that can help you with your project.

If you have no idea what framework to include, the [PyTorch landscape](https://landscape.pytorch.org/) is a great place
for finding open-source frameworks that can help you accelerate your own projects where PyTorch is the back engine. All
tools in the landscape should work greatly together with PyTorch. However, it is important to note that the landscape is
not a complete list of all the awesome packages that exist to extend the functionality of PyTorch.

<figure markdown>
![Overview](../figures/pytorch_landscape.png){ width="1000" }
</figure>

## Using coding agents

You don't have to use coding agents (Claude Code, Codex, Cursor, OpenCode, Gemini CLI etc.) in the project. If anyone in
your group does use one, the group must do three things:

1. Use a *skill pack* and commit its configuration to your project repository.

2. Describe how you used it in the [report](https://github.com/SkafteNicki/dtu_mlops/blob/main/reports/README.md)
    (question 31).

3. Hand in the traces of your coding agents, as described in
    [hand-in of coding agent traces](#hand-in-of-coding-agent-traces). Every student does this for their own agents.

A skill pack is a collection of ready-made instructions that make an agent follow an engineering process, for example to
agree on a plan first, write tests and review the result before it is done. This is the difference between *agentic
engineering*, where you decide how the work is done and check it, and *vibe coding*, where you accept whatever the agent
writes. You must use one of these five:

* [Skills by Matt Pocock](https://github.com/mattpocock/skills)
* [Agent skills by Addy Osmani](https://github.com/addyosmani/agent-skills)
* pstack, which is made for Cursor. In other agents, use a community version such as
    [pstack-claude](https://github.com/michael-denyer/pstack-claude)
* [superpowers](https://github.com/obra/superpowers)
* [spec-kit](https://github.com/github/spec-kit)

A pack that you made yourself does not count. If you have a good reason to use something else, contact the course
responsible and ask before you start.

A skill pack is instructions and scripts that your agent follows on your computer, so look through a pack before you
install it. The module on [agent safety](../s3_reproducibility/agent_safety.md) explains why.

## Project days

Each project day is fully dedicated to project work, except for maybe external inspirational lectures in the morning.
The group decides exactly where they want to work on the project, how they want to work on the project, how do
distribute the workload etc. We encourage strongly to parallelize work during the project, because there are a
lot of tasks to do, but it is important that all group members at least have some understanding of the whole project.

Remember that the focus of the project work is not to demonstrate that you can work with the biggest and baddest deep
learning model, but instead that you show that you can incorporate the tools that are taught throughout the course in a
meaningful way.

Also note that the project is not expected to be very large in scope. It may simply be that you want to train X model
on Y data. You will approximately be given 6 full days to work on the project. It is better that you start out with a
smaller project and then add complexity along the way if you have time.

### Day 1

The first project day is all about getting started on the projects and formulating exactly what you want to work on
as a group.

1. Start by brainstorming projects! Try to figure out exactly what you want to work with and begin to investigate what
    third party package that can support the project.

2. When you have come up with an idea, write a project description. The description is the delivery for today and should
    be at least 300 words. Try to answer the following questions in the description:

    * Overall goal of the project
    * What data are you going to run on (initially, may change)
    * What models do you expect to use

3. (Optional) If you want to think more about the product design of your project, feel free to fill out the
    [MLOps canvas](https://github.com/SkafteNicki/dtu_mlops/blob/main/canvas/canvas_en.pdf) (or part of it). You can
    read more about the different fields in the canvas
    [in this document](https://github.com/SkafteNicki/dtu_mlops/blob/main/canvas/full_mlops_canvas_en.pdf). Module
    [O16 on designing ML systems](../s10_extra/design.md) contains a worked example and exercises.

4. After having done the project description, you can start on the actual coding of the project. In the next section,
    a to-do list is attached that summaries what we are doing in the course. You are NOT expected to fulfill all bullet
    points from week 1 today.

The project description will serve as a guideline for us at the exam that you have somewhat reached the goals that you
set out to do. By the end of the day, you should commit your project description to the `README.md` file belonging
to your project repository. If you filled out the MLOps canvas, feel free to include that as part of the `README.md`
file. Also remember to commit whatever you have done on the project until now. When you have done this, go to DTU Learn
and hand-in (as a group) the *link to your GitHub repository* as an assignment.

We will briefly (before next Monday) look over your GitHub repository and project description to check that everything
is fine. If we have any questions/concerns we will contact you.

### Day 2

The goal for today is simply to continue working on your project. Start with bullet points in the checklist from week 1
and continue with bullet points for week 2.

### Day 3

Continue working on your project, today you should hopefully focus on the bullet points in the checklist from week 2.
There is no delivery for this week, but make sure that you have committed all your progress at the end of the day. We
will again briefly look over the repositories and will reach out to your group if we are worried about the progression
of your project.

### Day 4

We have now entered the final week of the course and the second last project day. You are most likely continuing with
bullet points from week 2, but should hopefully begin to look at the bullet points from week 3 today. These are in
general much more complex, so we recommend looking at them until you have completed most from week 2. We also recommend
that you begin to fill the [report template](https://github.com/SkafteNicki/dtu_mlops/blob/main/reports/README.md).

### Day 5

Continue working on your project, checking off bullet points from the checklist. We recommend that you start by creating
an architectural overview of your project similar to this [figure](../reports/figures/overview.png), which needs to be
included in your report. I recommend using [draw.io](https://www.drawio.com/) for creating this kind of diagram, but
feel free to use any tool you like.

### Day 6

Today you are finishing your project. Continue working on checking off bullet points and finish up answering the
questions in the report. Remember that you have until midnight, where you need to hand in everything. This means that
code and report should be committed to the main branch of your repository. Additionally, each of you needs to hand in
your [coding agent traces](#hand-in-of-coding-agent-traces) on DTU Learn.

## Project hints

Below are listed some hints to prevent you from getting stuck during the project work with problems that previous groups
have encountered.

!!! tip "Data"

    * Start out small! We recommend that you start out with less than 1GB of data. If the dataset you want to work with
        is larger, then subsample it. You can use dvc to version control your data and only download the full dataset
        when you are ready to train the model.

    * Be aware of many smaller files. `DVC` does not handle many small files well, and can take a long time to download.
        If you have many small files, consider zipping them together and then unzip them at runtime.

    * You do not need to use `DVC` for everything regarding data. You workflow is to just use `DVC` for version
        controlling the data, but when you need to get it you can just download it from the source. For example if you
        are storing your data in a GCP bucket, you can use the `gsutil` command to download the data or directly
        accessing the it using the
        [cloud storage file system](https://cloud.google.com/vertex-ai/docs/training/cloud-storage-file-system)

!!! tip "Modelling"

    * Again, start out small! Start with a simple model and then add complexity as you go along. It is better to have a
        simple model that works than a complex model that does not work.

    * Try fine-tuning a pre-trained model. This is often much faster than training a model from scratch.

!!! tip "Deployment"

    * When getting around to deployment always start out by running your application locally first, then run it locally
        inside a docker container and then finally try to deploy it in the cloud. This way you can catch errors early
        and not waste time on debugging cloud deployment issues.

## Project checklist

Please note that all the lists are *exhaustive* meaning that I do not expect you to have completed very point on the
checklist for the exam. The parenthesis at the end indicates what module the bullet point is related to.

### Week 1

* [ ] Create a git repository (M5)
* [ ] Make sure that all team members have write access to the GitHub repository (M5)
* [ ] Create the initial file structure using cookiecutter with an appropriate template (M6)
* [ ] Create a dedicated environment for your project to keep track of your packages (M2)
* [ ] Fill out the `data.py` file such that it downloads whatever data you need and preprocesses it (if necessary) (M6)
* [ ] Add a model to `model.py` and a training procedure to `train.py` and get that running (M6)
* [ ] Remember to keeping your `pyproject.toml` and `uv.lock` up-to-date with whatever dependencies that you are using (M2+M6)
* [ ] Remember to comply with good coding practices (`pep8`) while doing the project (O1)
* [ ] Do a bit of code typing and remember to document essential parts of your code (O1)
* [ ] Setup version control for your data or part of your data (M7)
* [ ] Add command line interfaces and project commands to your code where it makes sense (O2)
* [ ] Construct one or multiple docker files for your code (M8)
* [ ] Build the docker files locally and make sure they work as intended (M8)
* [ ] Write one or multiple configurations files for your experiments (O3)
* [ ] Used Hydra to load the configurations and manage your hyperparameters (O3)
* [ ] Use profiling to optimize your code (M9)
* [ ] Use logging to log important events in your code (M10)
* [ ] Use Weights & Biases to log training progress and other important metrics/artifacts in your code (M10)
* [ ] Consider running a hyperparameter optimization sweep (M10)
* [ ] Use PyTorch-lightning (if applicable) to reduce the amount of boilerplate in your code (O5)

### Week 2

* [ ] Write unit tests related to the data part of your code (M11)
* [ ] Write unit tests related to model construction and or model training (M11)
* [ ] Calculate the code coverage (M11)
* [ ] Get some continuous integration running on the GitHub repository (M12)
* [ ] Add caching and multi-os/python/pytorch testing to your continuous integration (M12)
* [ ] Add a linting step to your continuous integration (M12)
* [ ] Add pre-commit hooks to your version control setup (O6)
* [ ] Add a continues workflow that triggers when data changes (O7)
* [ ] Add a continues workflow that triggers when changes to the model registry is made (O7)
* [ ] Create a data storage in GCP Bucket for your data and link this with your data version control setup (M14)
* [ ] Create a trigger workflow for automatically building your docker images (M14)
* [ ] Get your model training in GCP using either the Engine or Vertex AI (M14)
* [ ] Create a FastAPI application that can do inference using your model (M15)
* [ ] Deploy your model in GCP using either Functions or Run as the backend (M16)
* [ ] Write API tests for your application and setup continues integration for these (M17)
* [ ] Load test your application (M17)
* [ ] Create a more specialized ML-deployment API using either ONNX or Ray Serve, or both (O8)
* [ ] Create a frontend for your API (O9)

### Week 3

* [ ] Instrument your API with Prometheus metrics and run Prometheus + Grafana on an always-on VM sized to what it
    needs (M18)
* [ ] Add a Grafana alert on a service metric that notifies a channel (M18)
* [ ] Store a production window and run a scheduled drift check that reports to your monitoring stack (M19)
* [ ] Close the loop: newly labeled data becomes a new version in DVC, and the changed `.dvc` file starts a workflow
    that reruns the pipeline, retrains, and redeploys behind a gate (M20)
* [ ] (Optional) Add a human approval step before promotion to production (M20)
* [ ] Roll out a retrained model with a shadow or canary deployment (O10)
* [ ] If applicable, optimize the performance of your data loading using distributed data loading (M21)
* [ ] If applicable, optimize the performance of your training pipeline by using distributed training (O11)
* [ ] Play around with quantization, compilation and pruning for you trained models to increase inference speed (O12)

### Extra

* [ ] Write some documentation for your application (O13)
* [ ] Publish the documentation to GitHub Pages (O13)
* [ ] Revisit your initial project description. Did the project turn out as you wanted?
* [ ] Create an architectural diagram over your MLOps pipeline
* [ ] Make sure all group members have an understanding about all parts of the project
* [ ] Uploaded all your code to GitHub

## Exam

From January 2026 the exam only consist of a project report. The report should be handed in at midnight on the final day
of the course. For January 2027, this means the 22nd. We provide template folder called
[reports](https://github.com/SkafteNicki/dtu_mlops/tree/main/reports). As the first task you should copy the folder and
all its content to your project repository. Then, you job is to fill out the `README.md` file which contains the report
template. The file itself contains instructions on how to fill it out and instructions on using the included `report.py`
file for validating your work. You will hand-in the template by simple including it in your project repository. By
midnight on the final day of the course, we will automatically scrape the report and use it as the basis for grading
you. Therefore, changes after this point are not registered.

Importantly, for the scraping to work, your repository should as minimum have the following structure (which it will
have if you have used the template from the
[code organization module](../s2_organisation_and_version_control/code_structure.md)):

```plaintext
<repository-name>
├── README.md
├── reports/
│   ├── README.md
│   ├── figures/
│   │   ├── ...
├── ...
```

Which means that there must be a `reports` folder in the root of your repository and that inside this folder there must
be a `README.md` file, which is your report.

### Hand-in of coding agent traces

In addition to the report, *each student* (not each group) needs to hand in the traces of the coding agents (Claude
Code, Codex, Cursor, OpenCode, Gemini CLI etc.) that they have used during the course. We use these to get a better
understanding of how coding agents are used when working on exercises and projects like the ones in this course. It is
also in line with the general rules at DTU: you are allowed to use generative AI, but you must always be transparent
about where it was used
([study notice s1885](https://student.dtu.dk/meddelelser-og-opslag/studiemeddelelser/arkiv/studiemeddelelse-s1885-brug-af-kunstig-intelligens-generativ-ai-i-undervisning-og-eksamen-paa-dtu?lmsgid=b11f57bb-9d05-4a55-aba9-5cbc8e2a2843),
in Danish), and DTU Library recommends that you
[document your use of AI](https://www.bibliotek.dtu.dk/en/research-service/reference-management/kunstig-intelligens)
by saving the prompts, results, date and model used, just like with any other tool. The agent traces are exactly this
documentation for your coding agents. The traces are collected with the [export_agent_data.py](https://github.com/SkafteNicki/dtu_mlops/blob/main/reports/export_agent_data.py)
script that you can find in the `reports` folder. It collects two things:

* The token usage of your coding agents, using [ccusage](https://github.com/ryoppippi/ccusage)
* The conversations with your coding agents, including tool calls, using
    [coding-agent-traces](https://github.com/Infatoshi/traces)

Importantly, the script only collects sessions that were started *inside* the folder you run it from, which should be
your course folder (see the [recommended folder structure](before.md)), or any of its
subfolders. Sessions started anywhere outside your course folder are never included, and with `--exclude dtu_mlops`
neither are sessions started inside the course repository. Each session is tagged with the subfolder it was started in,
so always start your coding agent from the folder of the task that you are working on, e.g.
`cd <02476_XXX>/exercises/exercise_s2_m1` before running `claude` or `codex`. If you use
[T3 Code](https://github.com/pingdotgg/t3code), its threads are included as well. Sessions that ran in a git worktree
outside your course folder count as sessions of the repository that the worktree belongs to.

1. Make sure that you have [uv](https://docs.astral.sh/uv/) installed and either [Node.js](https://nodejs.org/) (which
    comes with `npx`) or [bun](https://bun.sh/) (which comes with `bunx`). The script uses one of these to run `ccusage`,
    so you do not have to install it yourself.

2. Run the script from the root of your course folder. You can either run your local copy of the script or let `uv`
    download and run the newest version directly from GitHub

    === "Local copy"

        Make sure that your local copy of the course repository is up to date, such that you have the newest version of
        the script

        ```bash
        cd <02476_XXX>/dtu_mlops
        git pull
        cd ..
        uv run dtu_mlops/reports/export_agent_data.py --exclude dtu_mlops
        ```

    === "Directly from GitHub"

        `uv run` can also run a script from a URL. It downloads the file, installs its dependencies and runs it

        ```bash
        cd <02476_XXX>
        uv run https://raw.githubusercontent.com/SkafteNicki/dtu_mlops/main/reports/export_agent_data.py \
            --exclude dtu_mlops
        ```

    Make sure that you run the script from the folder that contains *all* your work for the course, also if you did
    not follow the recommended folder structure. Alternatively, use `--root` to point to that folder. For safety, the
    script refuses to run from your home folder, because that would include all your coding agent sessions. Run with
    `--help` to see all options.

3. The script produces a file called `agent-data.zip` in your course folder. If you want to check what is inside before
    handing it in, run the script with `--keep-dir <some-folder>` to also get an unzipped copy.

4. Upload `agent-data.zip` to the coding agent traces assignment on DTU Learn before the deadline of the exam report.

As an alternative, for example if the script fails or does not support the coding agent you are using, you can ask your
own coding agent to collect the traces. Replace everything in `<...>` before you send the prompt, and look through the
zip file before you upload it, because your agent may make mistakes.

??? example "A prompt to start from"

    ```text
    Create a zip file called agent-data.zip with the traces of my coding agents from the course folder
    <path to my course folder>. I am using <e.g. Claude Code and Mistral Vibe> on <Linux, macOS or Windows>, and I run
    them through <the terminal, VS Code, T3 Code, ...>.

    The result should be similar to what this script produces. Read it first to learn the format:
    https://github.com/SkafteNicki/dtu_mlops/blob/main/reports/export_agent_data.py
    If the script works for some of my agents, run it and only collect the remaining agents yourself.
    <The script failed with this error: ...>

    Rules:
    - Find out where each agent stores its sessions on this machine. Only read these files, never change or delete them.
    - Only include sessions that were started in my course folder or its subfolders, or in a git worktree of a
      repository in there. Leave out sessions from the subfolder dtu_mlops and everything else on my machine.
    - Include the full conversations: my prompts, the answers, the tool calls and their results, with timestamps and
      model names. Also include the token usage per session if the agent stores it.
    - Use the same files as the script: manifest.json, sessions.jsonl, usage.jsonl and traces/messages.jsonl. Write in
      manifest.json that the export was made without the script, and which agents it covers.
    - Before you create the zip file, replace API keys, tokens, passwords, emails, my name, my username and absolute
      paths with placeholders such as [SECRET] and [EMAIL]. Then search the files again to check that nothing is left.
    - Do not make anything up. If something is missing or cannot be read, leave it out and tell me.
    - Do not upload or send the files anywhere. I will check the zip file and hand it in myself.

    When you are done, show me the number of sessions per agent and folder, and what you could not include.
    ```

!!! info "What about my privacy?"

    The zip file does not contain your name, username, email or git identity. We know who handed it in from DTU Learn.
    Before anything is written to the zip file, the conversations are run through the redaction of `coding-agent-traces`,
    which replaces secrets (API keys, tokens etc.), emails, usernames and absolute paths with placeholders. The redaction
    is best-effort, so please never paste passwords or other secrets into your coding agent. If you let your
    own coding agent create the zip file, this redaction is not applied automatically, so check the files yourself.

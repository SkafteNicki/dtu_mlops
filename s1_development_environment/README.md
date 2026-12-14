# Setting up a development environment

[Slides](../slides/DeepLearningSoftware.pdf){ .md-button }

<div class="grid cards" markdown>

- ![Terminal icon](../figures/icons/terminal.png){align=right : style="height:100px;width:100px"}

    Learn the basics of the command line, and how to use it to navigate your file system and run programs.

    [:octicons-arrow-right-24: M1: Command line](command_line.md)

- ![uv icon](../figures/icons/uv.png){align=right : style="height:100px;width:100px"}

    Learn how package managers work in Python and how to create reproducible virtual environments using `uv`.

    [:octicons-arrow-right-24: M2: Package Manager](package_manager.md)

- ![VS Code icon](../figures/icons/vscode.png){align=right : style="height:100px;width:100px"}

    Learn how to use a modern editor for code development.

    [:octicons-arrow-right-24: M3: Editor](editor.md)

- ![PyTorch icon](../figures/icons/pytorch.png){align=right : style="height:100px;width:100px"}#

    Refresh your PyTorch skills, implement a simple deep-learning model and (optionally) minimize boilerplate with
    `pytorch-lightning`.

    [:octicons-arrow-right-24: M4: Deep Learning Software](deep_learning_software.md)

- ![opencode icon](../figures/icons/opencode.png){align=right : style="height:100px;width:100px"}

    Set up a coding agent and learn how models, sessions, the context window and `AGENTS.md` work.

    [:octicons-arrow-right-24: A1: Set up a coding agent](coding_agent.md)

</div>

Today, we begin our exploration of machine learning operations (MLOps). Before diving in, we need to ensure a basic
understanding of several key topics that we will use throughout the course. This session focuses on setting up a suitable
development environment. Many of you likely have prior experience with these topics, so this will primarily serve as a
review.

We're starting here because many students lack fundamental skills that are often assumed but not explicitly taught. This
session covers the essential skills to begin your MLOps journey. For a broader overview of computer science
fundamentals, we recommend [The Missing Semester of Your CS Education](https://missing.csail.mit.edu/) from MIT.

!!! tip "Learning objectives"

    The learning objectives of this session are:

    * Understand the basics of the command line
    * Be able to create reproducible virtual environments
    * Be able to use a modern editor for code development
    * Write and run a Python program, implementing a simple deep-learning model
    * Be able to use the `pytorch-lightning` framework to minimize boilerplate code and structure deep learning models

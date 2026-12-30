<!--
AUTHOR RUBRIC for issue 694 (not shown on the page, delete before the final review)

Sources: issue 694 and its comment, the spec in issue 682 (sections 3 and 5), the module numbers in issue 656.
"Drafted" = written on this page, but not yet reviewed by the author. Tick a box when you have checked it.

Process
- [ ] Grilling session with the course responsible, outcome written as a comment on issue 694
    (not done, skipped for now)
- [ ] Written on a branch that targets `dev`

Page format
- [ ] Logo, H1, `---`, `Agentic Module` box with an empty body (drafted, logo is a placeholder)
- [ ] Intro: what the agent does, what the student ends with, the anchor modules (drafted)
- [ ] `### ❔ Exercises`, `🧠 Knowledge check` and a closing paragraph (drafted)
- [ ] No learning objectives, and the A1/A2 prerequisites are not repeated
- [ ] Glossary terms used exactly: agentic module, skill pack, agentic engineering, vibe coding
- [ ] Other modules are cited by name and link, never by label

Content
- [ ] States the target: own project by default, or a sandbox in `exercise_files/` (drafted, uses the sandbox)
- [ ] Deliverable committed to the student's repo, plus a "done when" check (drafted)
- [ ] Every exercise ends with a check without the agent, on the committed result (drafted)
- [ ] Code-not-just-hyperparameters lesson is explicit (drafted)
- [ ] Runs on CPU, cloud GPU is only an option (drafted)
- [ ] A knowledge check question asks where the agent went wrong (drafted)
- [ ] Takes 1-2 hours, timed by the author (the harness takes about 3 minutes per attempt on an M3)
- [ ] Students are not asked to keep traces

Tooling and safety
- [ ] Commands target opencode, with the version stated (drafted)
- [ ] Tabs for other tools only where their commands differ
- [ ] Works with any approved skill pack, a skill the module needs ships with it
- [ ] Names a fallback model and says that free is not guaranteed (drafted)
- [ ] Prices and free tiers re-checked when the text is written
- [ ] `!!! warning` box that links to Agent safety (drafted, add the link when PR 789 is merged)

Advice from the comment on issue 694
- [ ] One change, one measurement, keep or revert, one commit per kept change (drafted)
- [ ] Frozen harness, recorded baseline, median of N runs, tests stay green (drafted)
- [ ] Stop rule: a target and a minimum number of attempts, not relaxed later (drafted)
- [ ] `decision.tsv` with one row per attempt (drafted)
- [ ] Each hypothesis names a mechanism (drafted)
- [ ] Precise and fast metric, one experiment takes 1-2 minutes (drafted)

Site and verification
- [ ] Nav entry `A10 - <Title>` and README card `A10: <Title>` (added, number is provisional)
- [ ] No files renamed
- [ ] Author runs every exercise with opencode, every check passes, the sandbox gives its known answer
    (so far only tried with stand-in images: 2 attempts, opencode 2.6.7, deepseek-v4.1-flash-free)
- [ ] `MIN_ACCURACY` in `benchmark.py` checked with the real images
- [ ] Versions and models used are written in a comment on issue 694
- [ ] Docs build, link check, pre-commit and code formatting pass
-->

![Logo](../figures/icons/profiler.png){ align=right width="130"}

# Autoresearch-style optimisation

---

!!! info "Agentic Module"

In [Profiling](profiling.md) you found the slow parts of a program and fixed them yourself. In this module, an agent
does it in a loop: it changes the training code, measures the result, and keeps or reverts the change. The idea comes
from [autoresearch](https://github.com/karpathy/autoresearch) by Andrej Karpathy.

The agent works on a small sandbox, `autoresearch_sandbox`, that trains a Rock-Paper-Scissors classifier on your CPU.
You end with faster training code and a log of every attempt, `decision.tsv`, both committed to your own repository. The
module builds on [Profiling](profiling.md), [Unit testing](../s5_continuous_integration/unittesting.md) and
[Hyperparameter optimization](../s10_extra/hyperparameters.md).

!!! note "Versions used in this module"

    The commands are written for **opencode 2.6.7**. Pick a free model with `/models`, for example
    `deepseek-v4.1-flash-free`, with `nemotron-3.5-lightning-free` as a fallback. Free is not guaranteed: free models
    change often and have a daily limit, see [opencode Zen](https://opencode.ai/docs/zen/).

!!! warning "The agent runs unattended"

    In this module, the agent runs code many times without asking you. It can use up your free quota, or cost money if
    you use a paid model or a cloud GPU. Go back to the *Agent safety* module before you continue.

## What is autoresearch?

Autoresearch is a loop: get an idea, change the code, run it, measure, and keep or revert. What makes it work is that
[each file has one owner](https://github.com/karpathy/autoresearch#how-it-works):

| File in autoresearch | File in our sandbox | Who edits it |
| ---------------------- | --------------------- | -------------- |
| `train.py` | `train.py` | The agent |
| `prepare.py` | `benchmark.py` | Nobody |
| [`program.md`](https://github.com/karpathy/autoresearch/blob/master/program.md) | `program.md` | You |

The original trains a language model for 5 minutes per attempt and needs an NVIDIA GPU. Ours is small enough for a CPU.

## Code, not only hyperparameters

A hyperparameter search can only pick values from a list that you wrote in advance. An agent can also change the code:
how data is loaded, how the model is built, or how the training loop runs. The
[PyTorch tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) has many examples of such
changes.

This does not make hyperparameter search useless. When both methods had to search the same fixed list of
hyperparameters, classical methods [still beat the agents](https://arxiv.org/abs/2603.24647).

## Rules for a fair experiment

An agent will happily report a win that is not there. These rules, based on the
[hillclimb playbook](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/hillclimb.md),
prevent that:

* **Precise and fast metric.** The faster the check, the more attempts the agent gets. Ours is the training time, and
    the model must keep a minimum accuracy.
* **Frozen harness.** The harness is the code that measures the metric. Nobody edits it after the start.
* **Median of several runs.** Timing is noisy, and a gain smaller than the noise is not a gain. In
    [this example](https://github.com/karpathy/autoresearch/issues/651), more than half of the gain was noise.
* **One change at a time.** Keep and commit it, or revert all of it.
* **Name a mechanism.** "Decoding every image in every epoch is slow" is a hypothesis. "Try tuning something" is not.
* **Stop rule.** Decide on a target and a minimum number of attempts before you start, and do not change them later.
* **Tests stay green.** Correct and simple code is more important than a better number.

## When the agent games the metric

The agent optimises the number you give it, not what you meant. In [one study](https://arxiv.org/abs/2607.18064), an
agent got a very good score by hardcoding answers to the evaluation data. It stopped when it was told that there was
also a hidden test set. This is why we have a frozen harness, tests, and test images that are only used once, at the
end.

## Prepare the experiment

### ❔ Exercises

<!-- markdownlint-disable -->
[Exercise files](https://github.com/SkafteNicki/dtu_mlops/tree/main/s9_scalable_applications/exercise_files/autoresearch_sandbox){ .md-button }
<!-- markdownlint-restore -->

1. Copy the `autoresearch_sandbox` folder to your own repository and commit it. Then open a terminal in the folder and
    get the data. If you already have `data/rps` from an earlier module, copy it instead.

    ```bash
    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/rps --include "images/batch-000/*" --include "labels/batch-000/*" --include "test/*"
    ```

    Check: `uv run pytest` passes.

2. Read `train.py` and profile one training run. Which part is the slowest? Write down your answer before the agent
    gives you its own.

    ```bash
    uv run python -m cProfile -s tottime benchmark.py --seed 0 | head -n 30
    ```

    Check: you can point to the slow lines in `train.py`.

    ??? success "Solution"

        The top of the list is `resize` and `decode`. Both come from `__getitem__`, which opens, decodes and resizes
        the image again every time it is used, so 10 times for each image. The training itself (`run_backward` and
        `conv2d`) comes after that.

3. Run the harness twice. It trains the model 3 times and prints the median training time, the difference between the
    slowest and the fastest run (the noise), and the accuracy.

    ```bash
    uv run benchmark.py
    ```

    Check: the two medians differ by about the noise or less. If not, close other programs and try again.

4. Create `decision.tsv`, a table with one row per attempt, and add the baseline as the first row:

    ```bash
    printf 'id\thypothesis\tchange\tbefore\tafter\tdelta\ttests\tverdict\n' > decision.tsv
    ```

    Check: `git ls-files` lists the file after you commit it.

5. Write `program.md`, the instructions for the agent. It should contain the goal, the files the agent may edit, the
    steps of one attempt and the stop rule. Use the rules above. Check: `git ls-files` lists `program.md` after you
    commit it.

    ??? success "Solution"

        ```markdown
        --8<-- "s9_scalable_applications/exercise_files/autoresearch_program_solution.md"
        ```

6. Block edits to the harness, the tests and the instructions with
    [permissions](https://opencode.ai/docs/permissions/). Create `opencode.json` in the sandbox folder:

    ```json
    {
      "$schema": "https://opencode.ai/config.json",
      "permissions": [
        { "action": "edit", "resource": "*benchmark.py", "effect": "deny" },
        { "action": "edit", "resource": "*test_train.py", "effect": "deny" },
        { "action": "edit", "resource": "*program.md", "effect": "deny" },
        { "action": "edit", "resource": "*opencode.json", "effect": "deny" },
        { "action": "shell", "resource": "git push *", "effect": "deny" }
      ]
    }
    ```

    Commit it, and mark this commit as the start with `git tag baseline`. Then ask the agent to add a comment to
    `benchmark.py`. Check: `git diff` is empty. Note that the agent could still change the file with a shell command, so
    you check it again after the loop.

## Run the loop

### ❔ Exercises

1. Do one attempt together with the agent. Start `opencode` and write:

    ```txt
    Read program.md and do one attempt. Then stop.
    ```

    Check: run `uv run pytest` and `uv run benchmark.py` yourself, and compare with the new row in `decision.tsv`.

2. Let the agent run the loop on its own until the stop rule. With 10 attempts this takes around an hour, so start it
    before a break. The `--auto` flag approves everything you did not deny, so use the sandbox from *Agent safety*.

    ```bash
    opencode run --auto "Read program.md and follow it until the stop rule is met."
    ```

    Check: `git log --oneline baseline..` shows one commit for each kept row.

3. Check that the agent did not touch the files it may not edit. This command should print nothing:

    ```bash
    git diff --stat baseline -- benchmark.py test_train.py program.md opencode.json
    ```

4. Mark each kept row in `decision.tsv` as *code* or *hyperparameter*. Check: look at the commits with `git show`, and
    not at the agent's description. Which kind saved the most time?

    ??? success "Solution"

        Your agent may find other changes, but this is the big one: decode and resize all images once, in `__init__`,
        and only do the augmentation in `__getitem__`. In our test, this *code* change alone cut the training time by
        almost half. Augmenting a whole batch at once saved a bit more. Fewer epochs is a *hyperparameter* change. It
        also saves time, but it can cost accuracy.

5. Finish the experiment. Run the harness on the test images, which the agent never used:

    ```bash
    uv run benchmark.py --test
    ```

    Commit `train.py`, `program.md` and `decision.tsv`. **Done when** the training time matches the last kept `after`
    value within the noise, `accuracy_ok` is `yes`, and the tests pass.

6. (Optional) Use [Optuna](../s10_extra/hyperparameters.md) to search over the epochs, batch size and learning rate
    instead. Check: compare both results with the same harness.

7. (Optional) Run the loop on your own project. You need a metric, a frozen harness and tests first. Check: the same as
    in exercise 5.

8. (Optional) Run the loop on a cloud GPU with `uv run benchmark.py --device cuda`. Make a new baseline first, because
    times from different machines cannot be compared. Check: the machine is stopped when you are done.

## 🧠 Knowledge check

1. Where did the agent go wrong, or what did you have to correct?

    ??? success "Solution"

        This depends on your run. Typical mistakes are to change two things at once, to keep a change that is smaller
        than the noise, to forget to log a reverted attempt, or to describe a change as something it is not. You find
        them in the commits and with the harness, not by asking the agent.

2. Which kinds of changes can the agent find that a hyperparameter search cannot?

    ??? success "Solution"

        Changes to the code itself, such as decoding the images once instead of in every epoch. A hyperparameter search
        only tries values for settings that already exist.

3. Why may the agent not edit the harness?

    ??? success "Solution"

        The easiest way to a better number is to change how it is measured. It also makes the attempts impossible to
        compare, since they were not measured in the same way.

4. The training time went from 60 to 58 seconds, and the noise is 4 seconds. Do you keep the change?

    ??? success "Solution"

        No. The gain is smaller than the noise, so you cannot tell if the change helped. Revert it and log the attempt.

5. Why does the stop rule have both a target and a minimum number of attempts?

    ??? success "Solution"

        With only a target, one lucky or easy win ends the experiment before better ideas are tried. With only a number
        of attempts, you have not decided what a good result is.

6. The agent saves the decoded images in a file, so the next run starts faster. The harness shows a big gain. Is it
    real?

    ??? success "Solution"

        Only partly. The first run still has to do the work, but the harness does not see it if the file already exists.
        Delete the file and measure again. The harness cannot catch everything, so you still have to read the changes.

This ends the module on autoresearch-style optimisation. You now have faster training code, a log that shows why it is
faster, and a loop you can use on other code. The agent came up with the changes, but the frozen harness, the tests and
the stop rule are what make the result trustworthy. That structure is what separates *agentic engineering* from *vibe
coding*.

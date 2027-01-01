---
name: pr-review
description: Rules and output format for reviewing a pull request. Always load this skill before you review one.
---

# Pull request review

Review only the lines that the diff adds or changes. Read other files when you need them to understand the change.

## What to flag

- **Correctness**: the code crashes on normal input, or does not do what its name or docstring says.
- **Machine learning bugs** that run without an error, such as information from the test set reaching the training, the
  model being in the wrong mode, or a metric that is calculated wrongly.
- **Secrets**: a password, token or API key written in the code.
- **Untested logic**: new logic that can break without any test failing.

## What not to flag

- Anything `ruff` or another formatter or linter already checks.
- Generated files, such as `uv.lock`.
- Code that the diff does not change.
- Problems that are only possible in theory. You must be able to say which input or situation goes wrong.
- Suggestions to use another library, or to write correct code in another way.

If you are not sure that something is a problem, leave it out. "No issues found" is a good review.

## The previous review

If you get a previous review, check each of its findings against the new diff. Repeat a finding only if the problem is
still there, and leave it out if it is fixed.

## Output format

Write only the comment, with no text before or after it. Start with a summary of what the pull request does, in one or
two sentences. Then write the number of findings and a list of at most 5, with the most serious first:

    **Summary:** what the pull request does.

    **Findings: 2**

    1. 🔴 `src/project/train.py:42`: what the problem is and when it goes wrong.
       **Fix:** how to fix it.
    2. 🟡 `src/project/data.py:10`: what the problem is and when it goes wrong.
       **Fix:** how to fix it.

Use 🔴 for something that must be fixed before merging and 🟡 for something that should be fixed. Open the file to find
the correct line number.

If there is nothing to flag, write this after the summary instead of the findings:

    **No issues found**

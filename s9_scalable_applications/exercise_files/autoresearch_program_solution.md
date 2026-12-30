# Goal

Make training faster. The metric is `train_seconds` from `uv run benchmark.py`, and lower is better.
`accuracy_ok` must stay `yes`.

# Files

- You may only edit `train.py` and `decision.tsv`.
- Never edit `benchmark.py`, `test_train.py` or `program.md`.
- Do not install packages, and do not save files that a later run can reuse.
- Never use `benchmark.py --test`.

# One attempt

1. Read `decision.tsv`, so you do not repeat an attempt.
2. Write a hypothesis that names a mechanism: "X is slow because Y".
3. Make one change in `train.py`.
4. Run `uv run pytest` and `uv run benchmark.py`.
5. Keep the change only if the tests pass, `accuracy_ok` is `yes`, and `train_seconds` dropped by more than
   `noise_seconds`. Otherwise revert it with `git restore train.py`.
6. Add one row to `decision.tsv`, also if you reverted the change.
7. If you kept the change, commit `train.py` and `decision.tsv` together. One commit per kept change.

# Stop rule

Stop when training is at least 50% faster than the baseline and you have made at least 10 attempts.
Stop after 15 attempts in any case. Never change this rule.

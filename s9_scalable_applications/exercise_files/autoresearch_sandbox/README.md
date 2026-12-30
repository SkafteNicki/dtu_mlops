# Autoresearch sandbox

Sandbox for the *Autoresearch-style optimisation* module. It trains a small Rock-Paper-Scissors classifier on the CPU.

| File | What it does | Who may edit it |
| ------ | -------------- | ----------------- |
| `train.py` | Trains the model | The agent |
| `benchmark.py` | Measures training time and accuracy (the harness) | Nobody |
| `test_train.py` | Tests that must stay green | Nobody |

Download the data (about 220 MB, around 5 minutes):

```bash
uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
    --local-dir data/rps --include "images/batch-000/*" --include "labels/batch-000/*" --include "test/*"
```

Run the tests and the harness:

```bash
uv run pytest
uv run benchmark.py
```

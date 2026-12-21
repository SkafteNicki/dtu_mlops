# agent-safety

A small Python package used in the "Agent safety" module of the DTU MLOps course. It contains a min-max scaler in
`src/agent_safety/scaling.py`, its tests in `tests/` and a `Dockerfile` that runs the tests.

```bash
uv run pytest                                          # run the tests
docker build -t agent-safety . && docker run --rm agent-safety  # run the tests in a container
```

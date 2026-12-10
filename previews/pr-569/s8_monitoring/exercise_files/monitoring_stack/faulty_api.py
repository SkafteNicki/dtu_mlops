"""The S8 classifier API with switchable faults, so we can see what a bad deployment looks like.

    MODEL_CHECKPOINT=models/v1.pth uv run uvicorn faulty_api:app --port 8001
    MODEL_CHECKPOINT=models/v2.pth FAILURE_RATE=0.05 uv run uvicorn faulty_api:app --port 8002

This is the same app as `api.py` from System monitoring: the same /predict, /health and /metrics. Which model it serves
is chosen with MODEL_CHECKPOINT, exactly as before. Two more environment variables inject faults into the model call:

    FAILURE_RATE        probability that a request fails with an HTTP 500 (default 0)
    EXTRA_LATENCY_MS    milliseconds added to every prediction (default 0)

Both faults happen inside the timed part of /predict, so they show up in the metrics Prometheus scrapes: a failed
request is counted in predict_errors_total with reason="injected", and the extra latency in predict_latency_seconds.

API_MODULE selects the module the app is imported from (default: api, your own instrumented API).
"""

import importlib
import os
import random
import time
from contextlib import asynccontextmanager

import torch
from dataset import CHANNELS, IMAGE_SIZE
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter

FAILURE_RATE = float(os.environ.get("FAILURE_RATE", "0"))
EXTRA_LATENCY_MS = float(os.environ.get("EXTRA_LATENCY_MS", "0"))

api = importlib.import_module(os.environ.get("API_MODULE", "api"))
app: FastAPI = api.app
# The error counter from System monitoring, found by its metric name: what you called the variable does not matter.
# (Counters are described without their "_total" suffix.)
ERRORS = next(
    (v for v in vars(api).values() if isinstance(v, Counter) and v.describe()[0].name == "predict_errors"), None
)
if ERRORS is None and FAILURE_RATE > 0:
    # Failures nobody counts look like a healthy canary in Prometheus, so refuse to start instead.
    msg = f"{api.__name__}.py has no Counter predict_errors_total: fill in TODO 3 from System monitoring first"
    raise SystemExit(msg)
# Creating the labelled child now makes the series exist (with value 0) from the first scrape, so Prometheus sees the
# very first injected failure as an increase.
INJECTED = ERRORS.labels(reason="injected") if ERRORS is not None else None


class FaultyModel:
    """Wraps the served model: sleeps and fails as configured, otherwise answers like the model."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Run the model, with the configured faults."""
        if EXTRA_LATENCY_MS > 0:
            time.sleep(EXTRA_LATENCY_MS / 1000)  # /predict is a sync endpoint: this blocks one worker thread only
        if random.random() < FAILURE_RATE:
            if INJECTED is not None:
                INJECTED.inc()
            raise HTTPException(status_code=500, detail="injected failure")
        return self.model(x)


_original_lifespan = app.router.lifespan_context


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the API as usual, then wrap the loaded model."""
    async with _original_lifespan(app):
        # Warm up: the first forward pass is much slower than the rest. Paying for it before the first request keeps
        # a freshly started canary from failing its latency guardrail on a handful of requests.
        with torch.no_grad():
            api.state["model"](torch.zeros(1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE))
        api.state["model"] = FaultyModel(api.state["model"])
        if FAILURE_RATE or EXTRA_LATENCY_MS:
            print(f"injecting faults: FAILURE_RATE={FAILURE_RATE} EXTRA_LATENCY_MS={EXTRA_LATENCY_MS}", flush=True)
        yield


app.router.lifespan_context = lifespan

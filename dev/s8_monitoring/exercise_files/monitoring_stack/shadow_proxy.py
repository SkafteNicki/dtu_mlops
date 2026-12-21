"""Shadow deployment proxy: users get the live model's answer, the candidate model sees a copy of the traffic.

    SHADOW_MODE=async uv run uvicorn shadow_proxy:app --port 8000     # fire-and-forget (default)
    SHADOW_MODE=sync uv run uvicorn shadow_proxy:app --port 8000      # the naive version

In `async` mode the shadow call happens in the background and cannot slow down or break the user's request.
In `sync` mode we wait for both models, so the user pays the latency of the slower one.
In `async` mode, SHADOW_SAMPLE_RATE (default 1.0) mirrors only that share of the requests.
Every shadow call produces one comparison log line (stdout, and a local JSONL file if SHADOW_LOG_FILE is set).
"""

import asyncio
import hashlib
import json
import os
import random
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

PRIMARY_URL = os.getenv("PRIMARY_URL", "http://localhost:8001")
SHADOW_URL = os.getenv("SHADOW_URL", "http://localhost:8002")
SHADOW_TIMEOUT_S = float(os.getenv("SHADOW_TIMEOUT_S", "2.0"))
SHADOW_MODE = os.getenv("SHADOW_MODE", "async")  # "async" or "sync"
SHADOW_SAMPLE_RATE = float(os.getenv("SHADOW_SAMPLE_RATE", "1.0"))  # share of the requests that are mirrored
SHADOW_LOG_FILE = os.getenv("SHADOW_LOG_FILE", "shadow_log.jsonl")

# Keep strong references to background tasks: the event loop only keeps weak references, so a task nobody references
# may be garbage collected before it finishes (see the asyncio.create_task docs).
background_tasks = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """One HTTP client per model. Separate connection pools keep a slow shadow from starving the primary calls."""
    app.state.clients = {PRIMARY_URL: httpx.AsyncClient(timeout=30), SHADOW_URL: httpx.AsyncClient(timeout=30)}
    yield
    for client in app.state.clients.values():
        await client.aclose()


app = FastAPI(title="Shadow proxy", lifespan=lifespan)


async def call(url: str, body: bytes, content_type: str, timeout_s: float) -> tuple[dict | None, float, str | None]:
    """Call one model. Returns (response body or None, latency in ms, error or None). Never raises."""
    start = time.perf_counter()
    try:
        response = await app.state.clients[url].post(
            f"{url}/predict", content=body, headers={"content-type": content_type}, timeout=timeout_s
        )
        response.raise_for_status()
        answer, error = response.json(), None
    except httpx.HTTPError as e:
        answer, error = None, type(e).__name__
    return answer, (time.perf_counter() - start) * 1000, error


def log_comparison(body: bytes, primary: tuple, shadow: tuple) -> None:
    """Write one comparison line. We log a hash of the input, not the image itself (privacy and log volume)."""
    (p_answer, p_ms, _), (s_answer, s_ms, s_error) = primary, shadow
    p_class = p_answer["class"] if p_answer else None
    s_class = s_answer["class"] if s_answer else None
    line = {
        "severity": "INFO",
        "message": "shadow_comparison",
        "request_id": str(uuid.uuid4()),
        "input_hash": hashlib.sha256(body).hexdigest()[:16],
        "primary_prediction": p_class,
        "primary_latency_ms": round(p_ms, 1),
        "shadow_prediction": s_class,
        "shadow_latency_ms": round(s_ms, 1),
        "shadow_error": s_error,
        "agree": s_error is None and p_class == s_class,
    }
    print(json.dumps(line), flush=True)  # on Cloud Run this becomes a jsonPayload in Cloud Logging
    if SHADOW_LOG_FILE:
        with open(SHADOW_LOG_FILE, "a") as f:
            f.write(json.dumps(line) + "\n")


async def shadow_and_log(body: bytes, content_type: str, primary: tuple) -> None:
    """Background job: call the shadow model, then log the comparison."""
    log_comparison(body, primary, await call(SHADOW_URL, body, content_type, SHADOW_TIMEOUT_S))


@app.post("/predict")
async def predict(request: Request) -> JSONResponse:
    """Return the primary answer; compare it with the shadow answer on the side."""
    body, content_type = await request.body(), request.headers.get("content-type", "")
    if SHADOW_MODE == "sync":
        primary, shadow = await asyncio.gather(
            call(PRIMARY_URL, body, content_type, 30), call(SHADOW_URL, body, content_type, SHADOW_TIMEOUT_S)
        )
        log_comparison(body, primary, shadow)
    else:
        primary = await call(PRIMARY_URL, body, content_type, 30)
        if primary[0] is not None and random.random() < SHADOW_SAMPLE_RATE:
            task = asyncio.create_task(shadow_and_log(body, content_type, primary))
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)
    if primary[0] is None:
        raise HTTPException(status_code=502, detail=f"primary model failed: {primary[2]}")
    return JSONResponse(primary[0])

"""A traffic router in front of two model versions: sticky user assignment for A/B tests and canary rollouts.

    uv run uvicorn router:app --port 8000

BACKEND_A and BACKEND_B are the URLs of the two versions (default: the two APIs of compose.deployment.yaml). Each
request is sent to one of them, chosen from the X-User-ID header, so the same user always lands on the same version.
The split is changed at runtime through the admin endpoints:

    curl localhost:8000/admin/weights
    curl -X PUT localhost:8000/admin/weights -H "Content-Type: application/json" -d '{"a": 90, "b": 10}'

The router keeps no metrics of its own: Prometheus scrapes both versions directly. The weights live in memory, so run a
single copy of the router.
"""

import hashlib
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

BACKENDS = {"a": os.getenv("BACKEND_A", "http://localhost:8001"), "b": os.getenv("BACKEND_B", "http://localhost:8002")}
EXPERIMENT = os.getenv("EXPERIMENT", "rps-candidate")
weights = {"a": 50.0, "b": 50.0}  # percentages


def assign_variant(user_id: str, experiment: str, weights: dict[str, float]) -> str:
    """Deterministically map a user to a variant (sticky assignment).

    We hash "experiment:user_id" with SHA-256 and turn it into a bucket in [0, 10000). Variants own consecutive slices
    of the buckets, proportional to their weights. Do NOT use Python's builtin `hash()` here: for strings it is salted
    per process (PYTHONHASHSEED), so every restart or replica would reassign users to other variants. Including the
    experiment name makes assignments independent between experiments.
    """
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    bucket = int(digest, 16) % 10000
    total = sum(weights.values())
    cumulative = 0.0
    for variant, weight in weights.items():
        cumulative += weight / total * 10000
        if bucket < cumulative:
            return variant
    return list(weights)[-1]  # guard against floating point round-off


@asynccontextmanager
async def lifespan(app: FastAPI):
    """One shared HTTP client for all forwarded requests."""
    app.state.client = httpx.AsyncClient(timeout=30)
    yield
    await app.state.client.aclose()


app = FastAPI(title="Router", lifespan=lifespan)


@app.post("/predict")
async def predict(request: Request, x_user_id: str | None = Header(default=None)) -> JSONResponse:
    """Forward the request unchanged to the backend of the user's variant."""
    # Without a user id we fall back to a random one, so assignment is NOT sticky for such requests.
    user_id = x_user_id or str(uuid.uuid4())
    variant = assign_variant(user_id, EXPERIMENT, weights)
    body, content_type = await request.body(), request.headers.get("content-type", "")
    start = time.perf_counter()
    try:
        response = await app.state.client.post(
            f"{BACKENDS[variant]}/predict", content=body, headers={"content-type": content_type}
        )
        status = response.status_code
    except httpx.HTTPError:
        response, status = None, 502
    latency_ms = (time.perf_counter() - start) * 1000

    # On Cloud Run, a JSON line on stdout becomes a structured log entry (`jsonPayload`) that can be queried.
    log = {"severity": "INFO", "message": "ab_assignment", "experiment": EXPERIMENT, "user_id": user_id}
    print(json.dumps({**log, "variant": variant, "status": status, "latency_ms": round(latency_ms, 1)}), flush=True)

    if response is None:
        raise HTTPException(status_code=502, detail=f"backend {variant} is not reachable")
    if status != 200:
        return JSONResponse(response.json(), status_code=status)
    return JSONResponse({**response.json(), "variant": variant})


class Weights(BaseModel):
    """Traffic split in percent."""

    a: float
    b: float


@app.get("/admin/weights")
def get_weights() -> dict:
    """Current traffic split."""
    return weights


@app.put("/admin/weights")
def set_weights(new: Weights) -> dict:
    """Change the traffic split (must sum to 100)."""
    if abs(new.a + new.b - 100) > 1e-6 or min(new.a, new.b) < 0:
        raise HTTPException(status_code=422, detail="weights must be non-negative and sum to 100")
    weights.update(a=new.a, b=new.b)
    return weights

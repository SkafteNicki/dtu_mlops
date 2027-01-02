"""The classifier as an HTTP API, instrumented with Prometheus metrics.

    uv run uvicorn api_solution:app --port 8000      # directly, without Docker
    docker compose up -d --build                     # together with Prometheus and Grafana (see compose.yaml)

POST an image to /predict and get the class, the confidence and the model version back. Prometheus scrapes /metrics.
Every answered request is stored in the production window (see window.py), after the answer has been sent.

Environment: MODEL_CHECKPOINT, the checkpoint to serve (default: models/model.pth). STORAGE_URI, where the production
window goes: a folder or gs://<bucket> (default: not set, nothing is stored).
"""

import os
import time
import uuid
from contextlib import asynccontextmanager

import torch
from dataset import CLASSES, BadImageError, decode, preprocess
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from model import load_checkpoint
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
from window import Window, now

# --- service layer metrics ---------------------------------------------------------------------------------------
REQUESTS_TOTAL = Counter(
    "predict_requests_total",
    "Answered /predict requests, by predicted class",
    ["predicted_class"],
)
LATENCY = Histogram(
    "predict_latency_seconds",
    "Time to answer a /predict request",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
ERRORS = Counter("predict_errors_total", "Rejected /predict requests, by reason", ["reason"])

# --- data layer: the production window (Data drifting) ------------------------------------------------------------
WINDOW_ERRORS = Counter("window_write_errors_total", "Answered requests that could not be stored in the window")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, when the service starts."""
    torch.set_num_threads(1)
    state["model"], state["version"] = load_checkpoint(os.environ.get("MODEL_CHECKPOINT", "models/model.pth"))
    state["window"] = Window.from_env()
    print(f"serving model version {state['version']}", flush=True)
    print(f"production window: {state['window'] or 'off (STORAGE_URI is not set)'}", flush=True)
    yield
    state.clear()


app = FastAPI(title="Image classifier", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Liveness check that also says which model version is served."""
    return {"status": "ok", "model_version": state["version"]}


def store_in_window(img: Image.Image, record: dict) -> None:
    """Runs after the answer has been sent, so a slow or failing write never delays or fails a request."""
    try:
        state["window"].save(img, record)
    except Exception as err:  # noqa: BLE001  (whatever goes wrong, the request was answered: count it, log it)
        WINDOW_ERRORS.inc()
        print(f"could not store request {record['id']} in the production window: {err}", flush=True)


@app.post("/predict")
def predict(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> dict:
    """Classify one image."""
    start = time.perf_counter()
    try:
        img = decode(file.file.read())
    except BadImageError as err:
        ERRORS.labels(reason=err.reason).inc()
        raise HTTPException(status_code=400, detail=str(err)) from None

    with torch.no_grad():
        probs = state["model"](preprocess(img)[None]).softmax(1)[0]
    k = int(probs.argmax())

    REQUESTS_TOTAL.labels(predicted_class=CLASSES[k]).inc()
    LATENCY.observe(time.perf_counter() - start)
    answer = {"class": CLASSES[k], "confidence": round(float(probs[k]), 4), "model_version": state["version"]}

    if state["window"] is not None:
        record = {
            "time": now(),
            "id": uuid.uuid4().hex,
            "model_version": answer["model_version"],
            "predicted": answer["class"],
            "confidence": answer["confidence"],
        }
        background_tasks.add_task(store_in_window, img, record)
    return answer


@app.get("/metrics")
def metrics() -> Response:
    """Every metric in the default registry, in Prometheus' text format."""
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

"""The classifier as an HTTP API, instrumented with Prometheus metrics.

    uv run uvicorn api:app --port 8000      # directly, without Docker
    docker compose up -d --build            # together with Prometheus and Grafana (see compose.yaml)

POST an image to /predict and get the class, the confidence and the model version back. Prometheus scrapes /metrics.
Every answered request is stored in the production window (see window.py), after the answer has been sent.

Environment: MODEL_CHECKPOINT, the checkpoint to serve (default: models/model.pth). STORAGE_URI, where the production
window goes: a folder or gs://<bucket> (default: not set, nothing is stored).
"""

import os
import time
import uuid  # noqa: F401
from contextlib import asynccontextmanager

import torch
from dataset import CLASSES, BadImageError, decode, preprocess
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from model import load_checkpoint
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest  # noqa: F401
from window import Window, now  # noqa: F401

# --- service layer metrics ---------------------------------------------------------------------------------------
# TODO 1: REQUESTS_TOTAL, a Counter "predict_requests_total" of answered requests, with the label "predicted_class".
# TODO 2: LATENCY, a Histogram "predict_latency_seconds" of the time it takes to answer a request. Our answers take
#         milliseconds, so pass buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0).
# TODO 3: ERRORS, a Counter "predict_errors_total" of rejected requests, with the label "reason".
# The prometheus_client docs: https://prometheus.github.io/client_python/instrumenting/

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
        # TODO 3: count the rejected request, labelled with its reason (err.reason).
        raise HTTPException(status_code=400, detail=str(err)) from None

    with torch.no_grad():
        probs = state["model"](preprocess(img)[None]).softmax(1)[0]
    k = int(probs.argmax())

    # TODO 1: count the answered request, labelled with the predicted class (CLASSES[k]).
    # TODO 2: observe the time since `start` in the latency histogram.
    answer = {"class": CLASSES[k], "confidence": round(float(probs[k]), 4), "model_version": state["version"]}

    if state["window"] is not None:
        # TODO 4 (Data drifting): store the request in the production window, after the answer has been sent.
        #         Build `record`, a dict with the five fields of window.RECORD_FIELDS: the time (now()), a new id
        #         (uuid.uuid4().hex, never anything the client sent), the model version, the predicted class and the
        #         confidence. Then run store_in_window(img, record) as a background task, with
        #         background_tasks.add_task: https://fastapi.tiangolo.com/tutorial/background-tasks/
        pass
    return answer


@app.get("/metrics")
def metrics() -> Response:
    """Every metric in the default registry, in Prometheus' text format."""
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

# One image for both model versions; MODEL_CHECKPOINT picks the one to serve. Build it from this folder
# (docker compose -f compose.deployment.yaml up --build does it for you):
#   docker build -f deployment.dockerfile -t classifier-api-versions .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.27 /uv /bin/uv

WORKDIR /app
# CPU-only torch: about 200 MB instead of several GB with the CUDA libraries.
COPY requirements.txt .
RUN uv pip install --system --no-cache torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache -r requirements.txt

# api.py imports window.py (the production window from Data drifting); it stays off unless STORAGE_URI is set.
COPY dataset.py model.py window.py api.py faulty_api.py ./
# Both checkpoints are baked into the image: models/v1.pth (live) and models/v2.pth (candidate).
COPY models/v1.pth models/v2.pth models/

ENV MODEL_CHECKPOINT=models/v1.pth
# Cloud Run tells the container which port to listen on in $PORT; locally it is 8000.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn faulty_api:app --host 0.0.0.0 --port $PORT"]

# The training job as a container image, for Vertex AI. Build it from this folder:
#   docker build --platform linux/amd64 -f trainer.dockerfile -t $REPO/trainer:v1 .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.27 /uv /bin/uv

WORKDIR /app
# CPU-only torch: the model is small enough to train on a CPU in minutes.
COPY jobs.requirements.txt .
RUN uv pip install --system --no-cache torch==2.9.1 torchvision==0.24.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache -r jobs.requirements.txt

# drift.py is yours from Data drifting: the candidate's reference features are computed with your image_features.
COPY dataset.py model.py window.py train.py drift.py reference.py train_loop.py ./

ENTRYPOINT ["python", "train_loop.py"]

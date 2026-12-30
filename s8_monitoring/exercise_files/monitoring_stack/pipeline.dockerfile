# The pipeline stand-in as a container image, for the Cloud Run job. With your own pipeline from Data foundations, build
# the pipeline.dockerfile of your own project instead. Build this one from this folder:
#   docker build --platform linux/amd64 -f pipeline.dockerfile -t $REPO/pipeline:v1 .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.27 /uv /bin/uv

WORKDIR /app
# CPU-only torch: the pipeline only uses it to write gold's .pt files.
COPY jobs.requirements.txt .
RUN uv pip install --system --no-cache torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache -r jobs.requirements.txt

COPY dataset.py window.py pipeline.py silver_rules.csv ./
# Without a Prefect server to talk to, every run starts a temporary one inside the container. On a small Cloud Run
# job, that can take longer than Prefect's default wait. Its anonymous usage report is off: it only adds noise there.
ENV PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=60 PREFECT_SERVER_ANALYTICS_ENABLED=false

ENTRYPOINT ["python", "pipeline.py"]
CMD ["build", "--data-root", "data"]

# The router or the shadow proxy as a container image. Both are small FastAPI apps without torch.
#   docker build -f proxy.dockerfile -t traffic-proxy .
# APP picks the app: router (default) or shadow_proxy. Cloud Run sets $PORT.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.27 /uv /bin/uv

WORKDIR /app
RUN uv pip install --system --no-cache fastapi==0.163.0 starlette==1.11.2 httpx==0.28.1 uvicorn==0.38.0

COPY router.py shadow_proxy.py ./

ENV APP=router
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn ${APP}:app --host 0.0.0.0 --port $PORT"]

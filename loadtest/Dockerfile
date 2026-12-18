# The API alone (no web app), built like the production image, for the local load
# test: run it with Fly's shared-cpu-1x limits (1 CPU at most, 512 MB). See
# docs/mlops.md, "Load test". Build from the repository root:
#   docker build -f loadtest/Dockerfile -t gapquest-api-loadtest .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY jobs/pyproject.toml jobs/
COPY ml/pyproject.toml ml/
COPY services/api/pyproject.toml services/api/
RUN uv sync --locked --no-dev --package gapquest-api --no-install-workspace
COPY ml/ ml/
COPY services/api/ services/api/
RUN uv sync --locked --no-dev --package gapquest-api
COPY data/sample/ data/sample/
ENV PATH="/app/.venv/bin:$PATH" PORT=8080
EXPOSE 8080
# The same command as production: one uvicorn process.
CMD ["sh", "-c", "uvicorn gapquest_api.main:app --host 0.0.0.0 --port $PORT --no-access-log"]

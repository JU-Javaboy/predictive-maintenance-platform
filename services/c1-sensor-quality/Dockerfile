# Build from the repository root so the workspace uv.lock is in the context:
#   docker build -f services/c1-sensor-quality/Dockerfile -t c1-sensor-quality .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, from the lock file, so this layer is cached until uv.lock changes.
COPY pyproject.toml uv.lock ./
COPY services/c1-sensor-quality/pyproject.toml services/c1-sensor-quality/pyproject.toml
RUN uv sync --locked --no-dev --package c1-sensor-quality --no-install-workspace

COPY services/c1-sensor-quality/src services/c1-sensor-quality/src
RUN uv sync --locked --no-dev --package c1-sensor-quality --no-editable

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["uvicorn", "c1_sensor_quality.main:app", "--host", "0.0.0.0", "--port", "8000"]

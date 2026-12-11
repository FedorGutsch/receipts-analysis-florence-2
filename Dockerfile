FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY . .

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "receipts.presentation.web.app:app", "--host", "0.0.0.0", "--port", "8000"]

# The worker image includes the isolated legacy and OpenVINO environments.
# It is intentionally large: Florence-2 PyTorch and OpenVINO cannot share one
# transformers environment.
FROM base AS worker

RUN uv venv legacy/.venv --python 3.12 \
    && uv pip install --python legacy/.venv/bin/python -r legacy/requirements-main.txt \
    && uv venv legacy/.venv_florence --python 3.12 \
    && uv pip install --python legacy/.venv_florence/bin/python -r legacy/requirements-florence.txt \
    && uv venv .venv_openvino --python 3.12 \
    && uv pip install --python .venv_openvino/bin/python -r requirements-openvino.txt

CMD ["uv", "run", "celery", "-A", "receipts.infrastructure.queue.celery_app.celery_app", "worker", "-Q", "ocr", "-c", "1", "--pool=solo", "-l", "INFO"]

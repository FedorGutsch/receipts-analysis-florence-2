SHELL := /bin/bash
PY := .venv/bin/python
OPENVINO_PY := .venv_openvino/bin/python
UV := uv

.PHONY: install dev worker migrate test lint format typecheck check models benchmark plots \
	rabbitmq docker-up docker-down docker-logs check-no-agent-files

install:
	$(UV) sync --frozen --extra dev

dev:
	$(UV) run uvicorn receipts.presentation.web.app:app --reload --host 127.0.0.1 --port 8000

worker:
	$(UV) run celery -A receipts.infrastructure.queue.celery_app.celery_app worker -Q ocr -c 1 --pool=solo -l INFO

migrate:
	$(UV) run alembic upgrade head

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:
	$(UV) run mypy src

check: lint typecheck test

models:
	$(OPENVINO_PY) scripts/convert_openvino.py --model-dir legacy/models/florence2/Florence-2-base-ft --output-dir models/ov/florence2-base-ft/fp32
	$(OPENVINO_PY) scripts/quantize_openvino.py --ir-dir models/ov/florence2-base-ft/fp32 --output-dir models/ov/florence2-base-ft/fp16 --precision fp16
	$(OPENVINO_PY) scripts/quantize_openvino.py --ir-dir models/ov/florence2-base-ft/fp32 --output-dir models/ov/florence2-base-ft/int8 --precision int8
	$(OPENVINO_PY) scripts/quantize_openvino.py --ir-dir models/ov/florence2-base-ft/fp32 --output-dir models/ov/florence2-base-ft/int4 --precision int4

benchmark:
	$(UV) run python scripts/benchmark.py --profiles pytorch-fp32,ov-fp32,ov-fp16,ov-int8,ov-int4 --resize-policies fixed,adaptive

plots:
	$(UV) run python scripts/benchmark.py --render-only benchmarks/results/latest

rabbitmq:
	docker compose up -d rabbitmq

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f web worker

check-no-agent-files:
	@if git ls-files | grep -Eq '(^|/)(AGENTS|CLAUDE|GEMINI)\.md$$|(^|/)opencode\.jsonc?$$|^\.opencode/|^\.cursor/'; then \
		echo "Agent files are tracked in this repository"; \
		git ls-files | grep -E '(^|/)(AGENTS|CLAUDE|GEMINI)\.md$$|(^|/)opencode\.jsonc?$$|^\.opencode/|^\.cursor/'; \
		exit 1; \
	fi
	@echo "No agent files tracked"

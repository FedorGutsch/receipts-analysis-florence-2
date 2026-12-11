# Receipts Analysis Florence-2

Production-обвязка вокруг CPU-only пайплайна распознавания чеков на Florence-2.

## Что внутри

- `legacy/` — проверенный алгоритмический бандл: Florence OCR, crop, layout-эвристики,
  block re-OCR, CORD pilot.
- `src/receipts/` — DDD-приложение: FastAPI + Jinja2, PostgreSQL, MinIO,
  RabbitMQ/Celery, табличное редактирование чека.
- `scripts/openvino_pipeline.py` — OpenVINO OCR с тем же контрактом боксов.
- `scripts/convert_openvino.py`, `scripts/quantize_openvino.py` — IR и
  fp16/int8/int4 варианты.
- `scripts/benchmark.py` — latency / RAM / accuracy и Pareto-графики.
- `docker-compose.yml` — web, worker, Postgres, MinIO, RabbitMQ, миграции.

## Быстрый старт (mock OCR, без модели)

Нужны Python 3.12 и `uv`.

```sh
cp .env.example .env
uv sync --frozen --extra dev
uv run alembic upgrade head
uv run uvicorn receipts.presentation.web.app:app --reload
```

Откройте <http://127.0.0.1:8000>. По умолчанию `OCR_ENGINE=mock`, поэтому
можно проверить загрузку, таблицу редактирования и JSON-экспорт без весов.

В `.env` можно включить реальный движок:

```dotenv
OCR_ENGINE=pytorch
OCR_PRECISION=fp32
RESIZE_POLICY=adaptive
```

## Legacy PyTorch OCR

```sh
cd legacy
bash setup.sh
cd ..
```

Скрипт создаёт `legacy/.venv` и `legacy/.venv_florence`
(`transformers==4.46.3`). Florence remote code несовместим с main
`transformers`, поэтому окружения разделены.

Проверка:

```sh
cd legacy
./.venv/bin/python process_receipt.py \
  --image cord/test/images/0001.jpg \
  --profile cord \
  --output-dir /tmp/receipt-0001
```

`setup.sh` не скачивает веса. Положите `model.safetensors` в
`legacy/models/florence2/Florence-2-base-ft/` (он уже есть в локальном архиве).
Веса не коммитятся.

## OpenVINO

Florence-2 нет в списке поддерживаемых `optimum-intel`, поэтому конвертация
идёт через официальный OpenVINO notebook helper, лежащий в
`scripts/vendor/ov_florence2_helper.py`.

Рабочий пин: `openvino==2025.4.1`, `nncf==2.19.0`, `torch==2.8.0`,
`torchvision==0.23.0`, `numpy==2.2.6`. OpenVINO 2026.5.1 давал вырожденный
stateful-decoder output на этом же IR; не обновлять без smoke `0001`/`0004`
и повторного CORD-бенчмарка.

```sh
uv venv .venv_openvino --python 3.12
uv pip install --python .venv_openvino/bin/python -r requirements-openvino.txt

make models
```

`make models` создаёт:

```text
models/ov/florence2-base-ft/fp32
models/ov/florence2-base-ft/fp16
models/ov/florence2-base-ft/int8
models/ov/florence2-base-ft/int4
```

Профили:

| Профиль | Что квантуется |
|---|---|
| `ov-fp32` | IR без сжатия |
| `ov-fp16` | IR с `compress_to_fp16=True` |
| `ov-int8` | NNCF weight-only INT8 |
| `ov-int4` | NNCF weight-only INT4, mixed с INT8 backup |

INT4 — weight-only; фактические прецизионности по компонентам записываются в
`manifest.json`. На CPU INT4 не гарантирует ускорение, а FP16 не всегда
быстрее FP32.

Запуск OpenVINO OCR:

```sh
.venv_openvino/bin/python scripts/openvino_pipeline.py \
  --image legacy/cord/test/images/0004.jpg \
  --model-dir models/ov/florence2-base-ft/int8 \
  --output-dir /tmp/ov-0004
```

## Бенчмарки

```sh
# ARM smoke (не финальные выводы)
uv run python scripts/benchmark.py \
  --profiles mock,pytorch-fp32,ov-fp32,ov-fp16,ov-int8,ov-int4 \
  --resize-policies fixed,adaptive \
  --save-db

# перегенерировать графики из готового прогона
uv run python scripts/benchmark.py --render-only benchmarks/results/latest
```

Результаты: `benchmarks/results/<run_id>/metrics.json`, `summary.csv`,
`plots/*.png`, `report.html`. Страница `/benchmarks` показывает последние
прогоны и графики.

Первый ARM smoke и графики лежат в [`docs/benchmarks/`](docs/benchmarks/README.md).

Правила интерпретации:

- 10 CORD-картинок — pilot, не статистика.
- ARM-цифры помечаются `dev-smoke`; финальные графики — только `linux-x86_64`.
- Калибровка квантования — только train/val, не test.
- Сравнивать warm inference и cold start отдельно, с одинаковым preprocessing,
  prompt, threads и `max_new_tokens`.

## Docker

```sh
cp .env.example .env
docker compose up --build
```

Сервисы: `web` (8000), `worker`, `postgres`, `rabbitmq` (15672), `minio`
(9000/9001). Модельные веса монтируются из `legacy/models` и `models`.
Worker-образ тяжёлый: в нём отдельно стоят PyTorch legacy, Florence и OpenVINO
окружения.

Для реального OCR в `.env` укажите `OCR_ENGINE=pytorch` или
`OCR_ENGINE=openvino` (иначе Compose подхватит mock из примера) и заранее
подготовьте соответствующие веса/IR.

## Тесты и проверки

```sh
uv run pytest
uv run pytest tests/unit/test_domain.py::test_money_parsing_handles_legacy_formats
uv run ruff check .
uv run ruff format --check .
uv run mypy src
make check-no-agent-files
```

## Платформы

- Сейчас основной стенд: macOS arm64 (Apple M4), CPU-only.
- Целевой прод и финальные графики: linux/amd64.
- Один код, два runtime-профиля; отдельные ветки под ARM/x86 не создаются.
- OpenVINO IR переносим между архитектурами; compiled model cache — нет.

## Ограничения

- GPU/MPS, Qwen, SmolVLM, Moondream в runtime не используются.
- `legacy/docs/DESIGN.md` исторический: часть модулей в бандл не входит.
- `cord_bench.run_model()` — про SmolVLM/MPS, не про Florence.
- Деньги в legacy приходят как `float`; в domain используются `Decimal`/IDR.

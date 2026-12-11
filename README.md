# Receipts Analysis Florence-2

Production-обвязка вокруг CPU-only пайплайна распознавания чеков на Florence-2.

## Текущее состояние

- `legacy/` — импортированный рабочий бандл: OCR, crop, layout-эвристики, block re-OCR, CORD pilot.
- Веса `model.safetensors` (463 МБ) **не хранятся в Git**. Локально они лежат в
  `legacy/models/florence2/Florence-2-base-ft/`.
- Продакшн-каркас (FastAPI + Jinja2, PostgreSQL, MinIO, RabbitMQ, OpenVINO,
  benchmark-стенд и табличный редактор чека) ещё не добавлен.

## Legacy quick start

Нужны Python 3.12+ и `uv` (или `python -m venv`).

```sh
cd legacy
bash setup.sh
```

Скрипт создаёт два окружения:

- `legacy/.venv` — основной процесс, OpenCV, layout, CLI;
- `legacy/.venv_florence` — Florence-2, `transformers==4.46.3`.

Florence remote code несовместим с `transformers` из основного окружения,
поэтому окружения разделены.

```sh
cd legacy

./.venv/bin/python process_receipt.py \
  --image cord/test/images/0001.jpg \
  --profile cord \
  --output-dir /tmp/receipt-0001

./.venv/bin/python process_receipt.py \
  --image cord/test/images/0004.jpg \
  --profile photo \
  --output-dir /tmp/receipt-0004
```

Ожидание: `0001` — 3 позиции, total/cash 91000; `0004` — core exact.
Это pilot на 10 CORD-картинках, не статистика.

## Платформы

- Сейчас: macOS arm64 (Apple M4), CPU-only.
- Позже: linux/amd64 для финальных benchmark-графиков.
- Один код и два runtime-профиля; отдельные ветки под ARM/x86 не создаются.

## Документация

- `legacy/README.md` — алгоритм и профили;
- `legacy/docs/DESIGN.md` — исторический дизайн (часть модулей в бандл не входит).

# Receipt app: CPU-only Florence + price-aware heuristics

Минимальный production-бандл для обработки фото чеков без GPU и без Qwen.

## Что внутри

| Компонент | Файл |
|---|---|
| End-to-end CLI | `process_receipt.py` |
| Florence OCR | `florence_ocr.py` |
| Classical crop | `receipt_crop.py` |
| Layout/эвристики | `layout_json.py` |
| Block re-OCR | `ocr_repair.py` |
| Debug overlays | `receipt_viz.py` |
| Общие утилиты/метрики | `cord_bench.py` |
| Florence weights | `models/florence2/Florence-2-base-ft/` |
| Demo data | `cord/test/` |
| Дизайн | `docs/DESIGN.md` |

Модель: `Florence-2-base-ft`, 0.23B, MIT, PyTorch CPU fp32.
Никакого Qwen, SmolVLM, Moondream или GPU в runtime.

## Установка

Нужны Python 3.12+ и (желательно) `uv`.

```sh
bash setup.sh
```

Скрипт создаёт два окружения:

- `.venv` — основной процесс, OpenCV, layout, CLI;
- `.venv_florence` — Florence-2 с `transformers==4.46.3`.

Florence remote code несовместим с main `transformers 4.57`, поэтому окружения разделены.

## Запуск

```sh
# чек уже обрезан / занимает весь кадр
./.venv/bin/python process_receipt.py \
  --image cord/test/images/0001.jpg \
  --profile cord \
  --output-dir results/0001

# фото с фоном / проблемный кейс (image 4)
./.venv/bin/python process_receipt.py \
  --image cord/test/images/0004.jpg \
  --profile photo \
  --output-dir results/0004
```

Профили:

| Profile | Crop | Tiled | Block re-OCR | Когда |
|---|---|---|---|---|
| `cord` | off | always | off | чек уже в кадре |
| `photo` | auto | auto | always | чек на фоне, сложный кейс |
| `fast` | off | off | off | минимум latency |
| `manual` | flags | flags | flags | ручной режим |

## Выход

`results/<id>/result.json`:

```json
{
  "items": [
    {"name": "...", "qty": null, "unit_price": null, "amount": 0}
  ],
  "subtotal": null,
  "tax": null,
  "total": null,
  "payment": {"cash": null, "change": null, "card": null}
}
```

Артефакты:

- `working.png` — изображение после crop;
- `detection.png` — найденный чек;
- `ocr_boxes.png` — OCR-боксы;
- `candidates` в JSON — full/tiled/block predictions и confidence.

## Результаты на CORD pilot

- `--profile cord`: 9/10 core exact; image 4 остаётся OCR-провалом.
- `--profile photo` на image 4: item F1 1.0, core exact true.

10 изображений — pilot, не статистика.

## Перенос на x86

- Пересоздать оба venv под x86.
- На Windows: `florence_ocr.py` по умолчанию ищет `.venv_florence/Scripts/python.exe`.
- `FLORENCE_PYTHON` можно переопределить:
  ```sh
  FLORENCE_PYTHON=/path/to/.venv_florence/bin/python .venv/bin/python process_receipt.py ...
  ```
- `resource` в `florence_ocr._rss_mb` Unix-only; для Windows заменить на `psutil`.
- macOS-шрифты в `receipt_viz` имеют fallback.
- Веса и CORD переносятся как есть; latency на x86/AVX будет другой.

## Лицензии

- Florence-2-base-ft — MIT (microsoft/Florence-2-base-ft).
- CORD — см. оригинальный датасет и условия использования.

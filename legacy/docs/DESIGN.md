# Дизайн текущего решения

## 1. Задача

CPU-only анализ фотографий чеков: найти чек на изображении, вытащить текст, собрать нормализованный JSON с позициями, суммами и оплатой.

Ограничения проекта:

- без GPU;
- без Qwen и 2B+ general VLM;
- сверхлёгкие модели;
- основной стенд — Apple M4, 16 ГБ, macOS;
- целевой перенос — x86 CPU.

## 2. Архитектура

```text
фото
  │
  ├─ (optional) классический детектор чека
  │     OpenCV: threshold → contour → minAreaRect → perspective warp
  │
  ├─ Florence-2 OCR
  │     <OCR_WITH_REGION>
  │     full-frame 768×768
  │     tiled 1024×1024 fallback
  │
  ├─ layout_json
  │     boxes → строки → item/totals groups
  │     правая числовая колонка = цена
  │     qty только слева / menu.cnt / 1x / x2
  │
  ├─ price-aware эвристики
  │     items, subtotal, tax, total, cash, change, card
  │
  ├─ block re-OCR fallback
  │     items block / totals block → 768×768 → Florence
  │
  ├─ арифметическая валидация
  │     subtotal = total + discount
  │     item sum ↔ subtotal
  │     cash/change
  │
  └─ result.json + debug images
```

## 3. Компоненты

| Компонент | Файл | Движок | Точность |
|---|---|---|---|
| Классический crop | `receipt_crop.py` | OpenCV CPU | — |
| OCR | `florence_ocr.py` | PyTorch CPU | fp32 |
| Layout + эвристики | `layout_json.py` | Python | — |
| Block re-OCR | `ocr_repair.py` | Florence + PyTorch CPU | fp32 |
| Полный CLI | `process_receipt.py` | Python | — |
| Опциональный LLM | `smollm_gguf.py` | llama.cpp | Q4_K_M |
| Сравнение VLM | `moondream2_vlm.py` | llama.cpp | Q4_K_M |

Финальный пайплайн **не использует LLM**. SmolLM2 и Moondream 2 оставлены как сравнение и/или fallback-исследование.

## 4. OCR-слой

Модель: `microsoft/Florence-2-base-ft`, 0.23B.

- вход letterbox 768×768;
- task prompt `<OCR_WITH_REGION>`;
- DaViT vision encoder + BART decoder;
- выход: текст + `<loc_...>` токены → quad-боксы;
- full-frame: ~2–3 с;
- tiled 1024 с overlap 0.2: ~4–24 с;
- fp32, RSS ~1.6–1.9 ГБ.

Florence запускается в отдельном `.venv_florence` с `transformers==4.46.3`, потому что remote code несовместим с 4.57.6. Основной `.venv` вызывает её через subprocess.

## 5. Классический crop

`receipt_crop.py`:

1. grayscale + blur;
2. пороги Otsu + 90…130;
3. morphological close/open;
4. самый большой контур;
5. min-area rectangle;
6. скоринг: rectangularity + размер;
7. perspective warp + padding 2%.

На image 4 найден quad `67–865 × 110–1153`, crop 824×1081, score 0.89.

Crop — preprocessing, не замена OCR: он убирает фон и перспективу, но не исправляет неверные цифры.

## 6. Layout и эвристики

`layout_json.py`:

- строгий numeric-детектор: `82,000`, `@11000`, `1X`, `x2` — числа; `Kupon 15`, `TOTAL 91000` — нет;
- строки группируются по y-центру, без цепного склеивания;
- item-группы:
  - name-only + qty/price-only строки сливаются;
  - **rightmost numeric = цена/amount**;
  - qty: `menu.cnt`, маленькое целое слева, `1x`, `x2`, `2 x`, prefix/suffix в названии;
- keywords с OCR-алиасами:
  - `SUB TOTA`, `SUBT`, `BUB TOTAL`;
  - `PBI`, `PB1`, `PPN`;
  - `KOMBALIAN`, `CASA`, `CASN`, `EDC`;
  - `TOTAL ITEMS`, `1.00xITEMS` — qty-счётчики, не items/total.

Арифметика:

- `subtotal = total + discount`;
- лишний ноль: `110,000 → 11,000`;
- `total ≈ subtotal`;
- сумма items ↔ subtotal;
- `change = cash - total`;
- `cash = subtotal + change`;
- один item не может стоить больше total;
- один подозрительный item корректируется к subtotal, если отклонение однозначно.

## 7. Block re-OCR

`ocr_repair.py`:

- из layout берутся **items block** и **totals block**;
- каждый блок масштабируется в квадрат 768×768;
- Florence читает блоки отдельно;
- items берутся из item-блока, итоги и оплата — из totals-блока;
- результат проходит арифметику.

Это targeted fallback для случаев, где полный кадр теряет ведущую цифру. На image 4 он исправляет `82,000` и даёт core exact.

## 8. Результаты

### GT-эвристика

На CORD GT boxes:

- item F1 = 1.0;
- core exact = 10/10;
- qty = 10/10.

Это проверяет правило «справа цена, не qty».

### Florence full/tiled hybrid

| Режим | Core exact |
|---|---:|
| full-frame | 7/10 |
| tiled | 9/10 |
| confidence selection | 9/10 |

Оставался image 4.

### Block re-OCR

| Режим | Item F1 | Core exact |
|---|---:|---:|
| crop full | 0.33 | ❌ |
| block re-OCR | **1.0** | **✅** |

С block fallback 10-картиночный pilot фактически достигает **10/10 core exact**.

### Qty

- `1x`, `1X`, `2 x`, `x3`, `4` — корректно;
- `1 EGG TART`, `1x EGG TART`, `x2 COFFEE`, `EGG TART 3x` — корректно;
- `Kupon 15` остаётся названием;
- image 4: `qty=None`, потому что Florence не отдаёт цифры средней колонки; item F1/core не страдают.

## 9. Что не используется в финале

| Модель | Статус | Почему |
|---|---|---|
| SmolVLM-256M/500M | CPU baseline | patch budget меняет latency, но JSON слабый |
| Moondream 2 1.8B Q4 | comparison | 22–37 с, JSON галлюцинирует |
| SmolLM2-1.7B Q4 | ablation | 10–18 с, не бьёт эвристики |
| Qwen | удалён | вне scope |

## 10. Квантование

Сейчас:

- Florence — **fp32**, без INT8/INT4;
- SmolVLM — fp32 в CPU-экспериментах; OpenVINO INT8-экспорт есть, но не в финале;
- SmolLM2 / Moondream — только GGUF Q4 для сравнения.

Следующий эксперимент: Florence INT8 dynamic PyTorch → ONNX INT8/INT4, с проверкой OCR и end-to-end core exact.

## 11. CLI

```sh
# already-framed receipt: full + tiled OCR, no crop/block
.venv/bin/python process_receipt.py \
  --image cord/test/images/0001.jpg \
  --profile cord

# photo with background: crop + block re-OCR
.venv/bin/python process_receipt.py \
  --image cord/test/images/0004.jpg \
  --profile photo \
  --output-dir results/pipeline/0004_photo
```

Профили:

| Profile | Crop | Tiled | Block re-OCR | Назначение |
|---|---|---|---|---|
| `cord` | off | always | off | уже обрезанные чеки, 9/10 pilot |
| `photo` | auto | auto | always | чек на фоне, image 4 → core true |
| `fast` | off | off | off | минимум latency, ниже качество |
| `manual` | flags | flags | flags | ручной режим |

Опции:

- `--crop auto|on|off`
- `--tiled auto|always|off`
- `--block-repair auto|always|off`
- `--max-new-tokens`

Выход:

- `result.json` — чистый JSON;
- `working.png` — изображение после crop;
- `detection.png` — найденный чек;
- `ocr_boxes.png` — выбранные OCR-боксы;
- `candidates` — full/tiled/block predictions с confidence.

Важно: `cord`-профиль на 10 CORD даёт **9/10** core exact (image 4 остаётся OCR-провалом). `photo`-профиль на image 4 даёт **10/10**-качество для этого кейса: item F1 1.0, core exact true.

## 12. Переносимость на x86

Переносится:

- Python-код;
- веса Florence/SmolVLM;
- GGUF-файлы;
- OpenCV/ONNX/OpenVINO IR.

Нужно поправить:

- пересоздать `.venv` / `.venv_florence` под x86;
- `requirements.txt`: убрать macOS-only пакеты;
- путь к Python в `florence_ocr.py` (Windows: `Scripts/python.exe`);
- `resource` → `psutil` для RSS;
- путь к `llama-cli` / `llama-mtmd-cli`;
- macOS-шрифты в `receipt_viz.py`;
- `threads` не хардкодить.

Mac остаётся валидным демо-стендом; для утверждений про AVX нужен отдельный x86-прогон.

## 13. Ограничения

- 10 CORD-изображений — pilot, не статистика.
- image 4 требует crop + block re-OCR; без них пайплайн даёт 9/10.
- qty на image 4 не читается Florence.
- crop/block re-OCR добавляют latency; это quality-first режим.
- нет INT8/INT4 Florence; квантование — следующий этап.
- блок-ре-OCR использует эвристики и арифметику, а не обучаемую модель.

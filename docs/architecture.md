# Architecture

## Runtime flow

```text
Browser (Jinja2 form)
  -> FastAPI upload
  -> original image in MinIO/local storage
  -> Receipt + ProcessingJob in PostgreSQL
  -> Celery task via RabbitMQ
  -> worker downloads original
  -> OCR adapter (PyTorch legacy or OpenVINO)
  -> layout_json heuristics + arithmetic repair
  -> artifacts in MinIO/local storage
  -> receipt status completed/failed
  -> HTML table editor / JSON export
```

The web process never imports Florence or torch. It only creates jobs and
publishes messages. The worker invokes OCR in isolated Python environments:

```text
.venv                 FastAPI, SQLAlchemy, Celery, application services
legacy/.venv          legacy pipeline, OpenCV, layout, PyTorch OCR subprocess
legacy/.venv_florence Florence-2 with transformers 4.46.3
.venv_openvino        OpenVINO IR runtime + NNCF conversion/quantization
```

## DDD boundaries

- `domain/` — `Money`, `Receipt`, `ReceiptItem`, `Payment`, `ProcessingJob`,
  `InferenceProfile`, ports. No framework imports.
- `application/` — submit, process, edit, export use cases. Depends on domain
  ports only.
- `infrastructure/` — SQLAlchemy repositories, MinIO/local storage, Celery,
  PyTorch/OpenVINO OCR adapters, benchmark runner.
- `presentation/` — FastAPI routers, Jinja2 templates, static assets. No
  business logic.

## Database

- `receipts` — upload metadata, current `document` JSON, raw `ocr_payload`,
  status, profile, version.
- `receipt_items` — queryable copy of the current item rows.
- `processing_jobs` — queue/processing state and errors.
- `receipt_revisions` — edit history.
- `benchmark_runs` / `benchmark_rows` — benchmark summaries and per-profile
  metrics.

Migrations are Alembic-only. Local SQLite is a convenience for development;
production uses PostgreSQL.

## Web routes

- `GET /` — upload form and receipt list.
- `POST /receipts` — upload and enqueue OCR, then redirect to the receipt list
  with a queue alert (no automatic jump to the detail page).
- `GET /receipts/{id}` — receipt detail and editable table.
- `POST /receipts/{id}` — save table edits with optimistic locking.
- `GET /receipts/{id}/export.json` — download edited receipt as JSON.
- `GET /receipts/{id}/artifact/{kind}` — original/debug artifacts.
- `GET /benchmarks` — benchmark runs and plots.
- `GET /health` — configuration smoke check.

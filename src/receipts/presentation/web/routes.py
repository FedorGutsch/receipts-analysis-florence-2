from __future__ import annotations

from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from receipts.application.services import (
    GetReceipt,
    ListReceipts,
    SubmitReceipt,
    UpdateReceipt,
)
from receipts.config import Settings, get_settings
from receipts.domain.errors import NotFoundError, OcrError, ValidationError
from receipts.domain.profile import InferenceProfile
from receipts.domain.receipt import ReceiptData, ReceiptStatus
from receipts.infrastructure.db.repositories import (
    SqlBenchmarkRepository,
    SqlJobRepository,
    SqlReceiptRepository,
)
from receipts.infrastructure.queue.publisher import CeleryTaskQueue
from receipts.infrastructure.storage.factory import build_storage

from .dependencies import get_benchmarks, get_jobs, get_receipts

router = APIRouter()


def _templates(request: Request) -> Jinja2Templates:
    return request.app.state.templates


def _profile(engine: str, precision: str, resize_policy: str) -> InferenceProfile:
    if engine != "openvino":
        precision = "fp32"
    try:
        return InferenceProfile(
            engine=engine or "pytorch",
            precision=precision or "fp32",
            resize_policy=resize_policy or "adaptive",
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


@router.get("/")
def index(
    request: Request,
    receipts: SqlReceiptRepository = Depends(get_receipts),
    settings: Settings = Depends(get_settings),
):
    items = ListReceipts(receipts).execute(limit=50)
    query = request.query_params
    active = any(
        receipt.status in {ReceiptStatus.QUEUED, ReceiptStatus.PROCESSING} for receipt in items
    )
    return _templates(request).TemplateResponse(
        request,
        "index.html",
        {
            "receipts": items,
            "settings": settings,
            "message": query.get("message"),
            "error": query.get("error"),
            "highlight_id": query.get("receipt_id"),
            "job_id": query.get("job_id"),
            "task_id": query.get("task_id"),
            "auto_refresh": active,
        },
    )


@router.post("/receipts")
async def create_receipt(
    request: Request,
    file: UploadFile = File(...),
    engine: str = Form("pytorch"),
    precision: str = Form("fp32"),
    resize_policy: str = Form("adaptive"),
    receipts: SqlReceiptRepository = Depends(get_receipts),
    jobs: SqlJobRepository = Depends(get_jobs),
    settings: Settings = Depends(get_settings),
):
    try:
        profile = _profile(engine, precision, resize_policy)
        content = await file.read()
        receipt_id, job_id = SubmitReceipt(
            settings,
            receipts,
            jobs,
            build_storage(settings),
            CeleryTaskQueue(),
        ).execute(
            filename=file.filename or "receipt.jpg",
            content=content,
            content_type=file.content_type or "application/octet-stream",
            profile=profile,
        )
    except (ValidationError, OcrError) as exc:
        return RedirectResponse(url=f"/?{urlencode({'error': str(exc)})}", status_code=303)

    job = jobs.find_by_receipt(receipt_id)
    params = {
        "message": "Чек отправлен в очередь",
        "receipt_id": receipt_id,
        "job_id": job_id,
    }
    if job is not None and job.celery_task_id:
        params["task_id"] = job.celery_task_id
    return RedirectResponse(url=f"/?{urlencode(params)}", status_code=303)


@router.get("/receipts/{receipt_id}")
def receipt_detail(
    receipt_id: str,
    request: Request,
    receipts: SqlReceiptRepository = Depends(get_receipts),
    jobs: SqlJobRepository = Depends(get_jobs),
    settings: Settings = Depends(get_settings),
):
    receipt, job = GetReceipt(receipts, jobs).execute(receipt_id)
    artifacts = []
    for kind in ("working", "detection", "ocr_boxes"):
        if kind in receipt.artifacts:
            artifacts.append({"kind": kind, "url": f"/receipts/{receipt_id}/artifact/{kind}"})
    return _templates(request).TemplateResponse(
        request,
        "receipt_detail.html",
        {
            "receipt": receipt,
            "job": job,
            "artifacts": artifacts,
            "message": request.query_params.get("message"),
            "settings": settings,
        },
    )


@router.post("/receipts/{receipt_id}")
async def save_receipt(
    receipt_id: str,
    request: Request,
    receipts: SqlReceiptRepository = Depends(get_receipts),
):
    form = await request.form()
    expected_version = int(str(form.get("version") or "0"))
    data = ReceiptData.from_form(form)
    try:
        UpdateReceipt(receipts).execute(receipt_id, data, expected_version)
    except ValidationError as exc:
        return RedirectResponse(
            url=f"/receipts/{receipt_id}?message={quote(str(exc))}", status_code=303
        )
    return RedirectResponse(
        url=f"/receipts/{receipt_id}?message={quote('Сохранено')}", status_code=303
    )


@router.get("/receipts/{receipt_id}/export.json")
def export_receipt(
    receipt_id: str,
    receipts: SqlReceiptRepository = Depends(get_receipts),
    jobs: SqlJobRepository = Depends(get_jobs),
):
    receipt, _ = GetReceipt(receipts, jobs).execute(receipt_id)
    return JSONResponse(
        content=receipt.export_payload(),
        headers={"Content-Disposition": f'attachment; filename="receipt-{receipt_id}.json"'},
    )


@router.get("/receipts/{receipt_id}/artifact/{kind}")
def receipt_artifact(
    receipt_id: str,
    kind: str,
    receipts: SqlReceiptRepository = Depends(get_receipts),
    settings: Settings = Depends(get_settings),
):
    receipt = receipts.get(receipt_id)
    if receipt is None:
        raise NotFoundError(f"Receipt {receipt_id} not found")
    key = receipt.object_key if kind == "original" else receipt.artifacts.get(kind)
    if not key:
        raise NotFoundError(f"Artifact {kind} not found")
    content = build_storage(settings).get_bytes(key)
    media_type = "application/octet-stream"
    if key.endswith(".png"):
        media_type = "image/png"
    elif key.endswith(".jpg") or key.endswith(".jpeg"):
        media_type = "image/jpeg"
    elif key.endswith(".json"):
        media_type = "application/json"
    headers = {}
    if kind == "result_json":
        headers["Content-Disposition"] = f'attachment; filename="receipt-{receipt_id}.json"'
    return Response(content=content, media_type=media_type, headers=headers)


@router.get("/benchmarks")
def benchmarks_page(
    request: Request,
    benchmarks: SqlBenchmarkRepository = Depends(get_benchmarks),
    settings: Settings = Depends(get_settings),
):
    runs = benchmarks.list_runs(limit=20)
    for run in runs:
        run.artifacts = {
            **run.artifacts,
            "plot_urls": [
                f"/benchmarks/{run.id}/artifact/{name}"
                for name in (run.artifacts or {}).get("plots", [])
            ],
        }
    return _templates(request).TemplateResponse(
        request,
        "benchmarks.html",
        {"runs": runs, "settings": settings},
    )


@router.get("/benchmarks/{run_id}/artifact/{name}")
def benchmark_artifact(
    run_id: str,
    name: str,
    settings: Settings = Depends(get_settings),
):
    if Path(name).name != name or name.startswith("."):
        raise NotFoundError("Invalid artifact name")
    path = settings.benchmark_results_dir / run_id / name
    if not path.is_file():
        raise NotFoundError(f"Benchmark artifact not found: {name}")
    media_type = "image/png" if name.endswith(".png") else "application/octet-stream"
    if name.endswith(".json"):
        media_type = "application/json"
    if name.endswith(".html"):
        media_type = "text/html"
    return Response(content=path.read_bytes(), media_type=media_type)

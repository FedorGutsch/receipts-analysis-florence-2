from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from receipts.config import get_settings
from receipts.domain.errors import NotFoundError, ReceiptAppError
from receipts.infrastructure.db.base import Base
from receipts.infrastructure.db.session import get_engine
from receipts.presentation.web.routes import router

logging.basicConfig(level=logging.INFO)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR.parent / "templates"
STATIC_DIR = PACKAGE_DIR.parent / "static"


def _init_local_sqlite() -> None:
    settings = get_settings()
    if settings.database_url.startswith("sqlite"):
        Base.metadata.create_all(get_engine())


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    _init_local_sqlite()
    yield


app = FastAPI(title="Receipts Analysis", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)
app.state.templates = templates
app.include_router(router)


@app.exception_handler(NotFoundError)
async def not_found_handler(request: Request, exc: NotFoundError):
    return templates.TemplateResponse(
        request,
        "error.html",
        {"message": str(exc), "status_code": 404, "settings": get_settings()},
        status_code=404,
    )


@app.exception_handler(ReceiptAppError)
async def app_error_handler(request: Request, exc: ReceiptAppError):
    return templates.TemplateResponse(
        request,
        "error.html",
        {"message": str(exc), "status_code": 400, "settings": get_settings()},
        status_code=400,
    )


@app.get("/health", response_class=JSONResponse)
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "database": settings.database_url.split("://", 1)[0],
        "storage": settings.storage_backend,
        "ocr_engine": settings.ocr_engine,
        "queue_mode": "eager" if settings.celery_task_always_eager else "rabbitmq",
    }

"""HTTP-приложение. Синхронные маршруты выполняются в пуле потоков."""

import logging
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, Path as PathParam, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from sqlalchemy.exc import SQLAlchemyError
from starlette.middleware.base import RequestResponseEndpoint

from autorag.domain import Document, Problem, Reply
from autorag.files import MAX_BYTES
from autorag.service import Service

STATIC = Path(__file__).with_name("static")


class Question(BaseModel):
    """Входная реплика клиента."""

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


class Error(BaseModel):
    """Понятное сообщение без внутренних деталей."""

    detail: str


def create_app(service: Service) -> FastAPI:
    """Собрать маршруты вокруг готового сценария."""
    app = FastAPI(
        title="Пит-Стоп · AutoRAG",
        version="1.0",
        responses={
            422: {"model": Error, "description": "Неверные данные"},
            503: {"model": Error, "description": "Модель или база недоступна"},
            504: {"model": Error, "description": "Истекло время ожидания модели"},
        },
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started = perf_counter()
        request_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        logging.info(
            "request_id=%s method=%s status=%d duration_ms=%.1f",
            request_id,
            request.method,
            response.status_code,
            (perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(Problem)
    async def problem(_request: Request, exc: Problem) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Проверьте файл, ID или вопрос (1–2000 символов)."}, 422)

    @app.exception_handler(SQLAlchemyError)
    async def database(_request: Request, _exc: SQLAlchemyError) -> JSONResponse:
        return JSONResponse({"detail": "Ошибка базы документов. Повторите позже."}, 503)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health", summary="Проверка готовности")
    def health() -> dict[str, str]:
        if not service.store.seeded() or not service.models.ready():
            raise Problem(503, "База или модели не готовы.")
        return {"status": "ok"}

    @app.get("/api/documents", summary="Список документов")
    def documents() -> list[Document]:
        return service.store.documents()

    @app.post(
        "/api/documents",
        status_code=201,
        summary="Добавить документ",
        responses={
            409: {"model": Error, "description": "Дубликат"},
            413: {"model": Error, "description": "Превышен лимит"},
            415: {"model": Error, "description": "Неподдерживаемый формат"},
        },
    )
    def upload(file: UploadFile) -> Document:
        return service.upload(file.filename or "", file.file.read(MAX_BYTES + 1))

    @app.delete(
        "/api/documents/{id}",
        status_code=204,
        summary="Удалить документ",
        responses={404: {"model": Error, "description": "Не найден"}},
    )
    def delete(document_id: Annotated[UUID, PathParam(alias="id")]) -> Response:
        service.store.delete(document_id)
        return Response(status_code=204)

    @app.post("/api/chat", summary="Задать вопрос")
    def chat(body: Question) -> Reply:
        return service.ask(body.question)

    return app

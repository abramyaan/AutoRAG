"""Сборка приложения для Uvicorn и измерений."""

import logging
import os
import sys
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from sqlalchemy import Engine, create_engine

from autorag.api import create_app
from autorag.calibration import calibrate
from autorag.ollama import Ollama
from autorag.service import Service
from autorag.store import Postgres


def migrate(engine: Engine) -> None:
    """Провести миграции в том же PostgreSQL, что и приложение."""
    config = Config("alembic.ini")
    with engine.begin() as conn:
        config.attributes["connection"] = conn
        command.upgrade(config, "head")


def tag(value: str) -> str:
    """Дополнить краткое имя стандартным тегом."""
    return value if ":" in value else f"{value}:latest"


def build() -> Service:
    """Подготовить модели и постоянный индекс до приёма запросов."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    zone = ZoneInfo(os.getenv("SERVICE_TZ", "Europe/Moscow"))
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True, hide_parameters=True)
    migrate(engine)
    client = httpx.Client(base_url=os.getenv("OLLAMA_URL", "http://ollama:11434"), trust_env=False)
    models = Ollama(
        client,
        tag(os.getenv("EMBED_MODEL", "bge-m3")),
        tag(os.getenv("CHAT_MODEL", "qwen2.5:1.5b")),
    ).prepare()
    provider = TracerProvider()
    if os.getenv("TRACE_CONSOLE", "0") == "1":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stdout)))
    tracer = provider.get_tracer("autorag")

    def span(name: str) -> AbstractContextManager[object]:
        return tracer.start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        )

    setting = os.getenv("MIN_SIMILARITY", "auto")
    threshold = calibrate(models, Path("examples")) if setting == "auto" else float(setting)
    if not -1 <= threshold <= 1:
        raise ValueError("MIN_SIMILARITY вне диапазона от -1 до 1")
    service = Service(
        Postgres(engine),
        models,
        threshold,
        lambda: datetime.now(zone).date(),
        span,
    )
    service.initialize(Path("examples"))
    logging.info("Индекс готов. Документов: %d", len(service.store.documents()))
    return service


def application() -> FastAPI:
    """Фабрика для одного процесса Uvicorn."""
    return create_app(build())

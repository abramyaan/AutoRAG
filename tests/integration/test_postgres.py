"""Настоящие PostgreSQL, vector, Alembic и FastAPI. Подменяются только модели."""

from collections.abc import Iterator
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from testcontainers.postgres import PostgresContainer

from autorag.api import create_app
from autorag.domain import DIMENSION, Document, Piece, Problem, Source, Vector
from autorag.files import MAX_BYTES
from autorag.main import application, migrate
from autorag.service import Service
from autorag.store import Postgres

pytestmark = pytest.mark.integration
DOCS = "/api/documents"
CHAT = "/api/chat"
PRICE = "Сколько стоит замена масла?"


def vector(a: float, b: float) -> Vector:
    return [a, b] + [0.0] * (DIMENSION - 2)


class FakeModels:
    """Геометрия с заранее известными косинусами."""

    model = "test"
    failed = False
    generations = 0

    def ready(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[Vector]:
        if self.failed:
            raise Problem(503, "ошибка модели")
        return [vector(1, 0) if "масл" in line else vector(0, 1) for line in texts]

    def generate(self, question: str, sources: list[Source]) -> str:
        self.generations += 1
        return sources[0].text + " [1]"


@pytest.fixture(scope="module")
def database() -> Iterator[Postgres]:
    with PostgresContainer("pgvector/pgvector:pg16") as pg:
        engine = create_engine(pg.get_connection_url())
        try:
            migrate(engine)
            migrate(engine)
            yield Postgres(engine)
        finally:
            engine.dispose()


@pytest.fixture
def empty_database(database: Postgres) -> Postgres:
    with database.engine.begin() as conn:
        conn.execute(text("TRUNCATE initialization, chunks, documents"))
    return database


@pytest.fixture
def service(empty_database: Postgres) -> Service:
    return Service(empty_database, FakeModels(), 0.5, lambda: date(2026, 1, 3))


@pytest.fixture
def client(service: Service) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as http:
        yield http


def test_startup_and_traces(
    empty_database: Postgres, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Запустить фабрику на пустом индексе и проверить содержимое трасс."""
    url = empty_database.engine.url.render_as_string(hide_password=False)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("MIN_SIMILARITY", "auto")
    monkeypatch.setenv("TRACE_CONSOLE", "1")
    with patch("autorag.main.Ollama.prepare", return_value=FakeModels()):
        with TestClient(application()) as http:
            assert http.get("/health").status_code == 200
            assert len(http.get(DOCS).json()) == 3
            reply = http.post(CHAT, json={"question": PRICE}).json()
            assert "800 ₽" in reply["answer"]
    traces = capsys.readouterr().out
    assert "rag.search" in traces and "rag.generate" in traces
    assert PRICE not in traces and "800 ₽" not in traces and "prices.md" not in traces


def test_demo(client: TestClient, service: Service, database: Postgres) -> None:
    assert client.post(CHAT, json={"question": PRICE}).json()["status"] == "no_data"
    directory = Path("examples")
    service.initialize(directory)
    service.initialize(directory)
    docs = client.get(DOCS).json()
    assert len(docs) == 3
    assert "800 ₽" in client.post(CHAT, json={"question": PRICE}).json()["answer"]
    doc = next(d for d in docs if d["name"] == "prices.md")
    assert client.delete(f"{DOCS}/{doc['id']}").status_code == 204
    with database.engine.connect() as conn:
        assert (
            conn.scalar(
                text("SELECT count(*) FROM chunks WHERE document_id=:id"), {"id": doc["id"]}
            )
            == 0
        )
    service.initialize(directory)
    assert len(client.get(DOCS).json()) == 2
    assert client.post(CHAT, json={"question": PRICE}).json()["status"] == "no_data"
    original = (directory / "prices.md").read_bytes()
    changed = original.replace(b"800 ", b"950 ", 1)
    result = client.post(DOCS, files={"file": ("edited.md", changed)})
    assert result.status_code == 201
    assert client.post(DOCS, files={"file": ("copy.txt", changed)}).status_code == 409
    reply = client.post(CHAT, json={"question": PRICE}).json()
    assert "950 ₽" in reply["answer"]
    assert reply["sources"][0]["text"] == changed.decode()
    assert client.delete(f"{DOCS}/{result.json()['id']}").status_code == 204
    assert client.post(DOCS, files={"file": ("prices.md", original)}).status_code == 201


def record(model: str = "test") -> Document:
    return Document(id=uuid4(), model=model, name="doc.md", chunks=1, created_at=datetime.now(UTC))


def test_distance_and_constraints(service: Service, database: Postgres) -> None:
    for i, coords in enumerate([(0, 1), (3, 4), (1, 0), (-1, 0), (1, 2), (1, 3)]):
        database.save(record(), str(i), [(Piece(str(i)), vector(*coords))])
    database.save(record("other"), "other", [(Piece("other"), vector(1, 0))])
    rows = database.nearest(vector(1, 0), "test")
    assert len(rows) == 5
    assert [s.text for s in service.retrieve("масло")] == ["2", "1"]
    assert rows[1].similarity == pytest.approx(0.6)
    with pytest.raises(Problem, match="уже"):
        database.save(record(), "1", [(Piece("dup"), vector(1, 0))])
    with pytest.raises(IntegrityError), database.engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO chunks (id,document_id,number,body,embedding)
                            SELECT :id,document_id,number,body,embedding FROM chunks LIMIT 1"""
            ),
            {"id": uuid4()},
        )
    with pytest.raises(DBAPIError):
        database.save(record(), "broken", [(Piece("ok"), vector(1, 0)), (Piece("bad"), [1.0])])
    assert not database.contains("broken")


def test_failures(client: TestClient, service: Service) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=100)
    stream = BytesIO()
    writer.write(stream)
    for name, body, status in [
        ("scan.pdf", stream.getvalue(), 422),
        ("bad.pdf", b"%PDF-x", 422),
        ("too.md", b"a" * (MAX_BYTES + 1), 413),
        ("empty.txt", b"", 422),
        ("x.exe", b"123", 415),
    ]:
        assert client.post(DOCS, files={"file": (name, body)}).status_code == status
    for q in ["   ", "a" * 2001]:
        assert client.post(CHAT, json={"question": q}).status_code == 422
    assert client.delete(f"{DOCS}/{uuid4()}").status_code == 404
    assert isinstance(service.models, FakeModels)
    service.models.failed = True
    assert client.post(DOCS, files={"file": ("a.md", b"123")}).status_code == 503
    assert client.get(DOCS).json() == []

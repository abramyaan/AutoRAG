"""Проверка правил и сервисов без внешних зависимостей."""

from collections.abc import Callable
from datetime import date
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from autorag.answers import clarification, dated, verified
from autorag.api import create_app
from autorag.calibration import TRAIN, calibrate
from autorag.domain import Models, Problem, Source, Store
from autorag.files import MAX_BYTES, MAX_TEXT, parse, split
from autorag.service import Service

Factory = Callable[[float], Source]


@pytest.fixture
def source() -> Factory:
    """Создать фабрику результатов поиска."""

    def make(score: float) -> Source:
        return Source(
            label=1,
            name="файл.md",
            number=2,
            page=None,
            document_id=uuid4(),
            text="Замена масла — 800 ₽.",
            similarity=score,
        )

    return make


@pytest.fixture
def models() -> Mock:
    adapter = Mock(spec=Models)
    adapter.model = "тест"
    adapter.embed.side_effect = lambda texts: [[1.0] for _ in texts]
    adapter.generate.return_value = "Замена масла — 800 ₽ [1]"
    return adapter


@pytest.fixture
def store() -> Mock:
    adapter = Mock(spec=Store)
    adapter.documents.return_value = []
    adapter.contains.return_value = False
    adapter.seeded.return_value = False
    return adapter


@pytest.fixture
def service(store: Mock, models: Mock) -> Service:
    return Service(store, models, 0.4, lambda: date(2026, 1, 3))


@pytest.mark.parametrize("length", [1, 149, 150, 151, 1199, 1200, 1201, 2250, 2251, 10_000])
def test_split(length: int) -> None:
    text = ("привет" * length)[:length]
    parts = list(split(text))
    assert parts[0] + "".join(piece[150:] for piece in parts[1:]) == text
    assert all(0 < len(piece) <= 1200 for piece in parts)
    for left, right in zip(parts, parts[1:]):
        assert left[-150:] == right[:150]


def test_paragraph_and_path() -> None:
    text = "ё" * 700 + "\n\n" + "я" * 600
    name, parts = parse(r"..\..\прайс.MD", text.encode("utf-8-sig"))
    assert name == "прайс.MD"
    assert parts[0].text == "ё" * 700 + "\n\n"
    assert parts[1].text == text[552:]


@pytest.mark.parametrize(
    ("name", "body", "code"),
    [
        ("x.txt", b"", 422),
        ("x.md", b"\xff", 422),
        ("x.txt", b"\0", 422),
        ("x.txt", b"%PDF-", 422),
        ("bad.exe", b"123", 415),
        ("x.md", b" " * (MAX_BYTES + 1), 413),
        ("x.txt", b"x" * (MAX_TEXT + 1), 413),
        ("", b"foo", 422),
    ],
    ids=["empty", "encoding", "binary", "pdf", "format", "size", "text", "name"],
)
def test_bad_files(name: str, body: bytes, code: int) -> None:
    with pytest.raises(Problem) as failure:
        parse(name, body)
    assert failure.value.status == code


@pytest.mark.parametrize("score", [0.39999, 0.4, 0.9])
def test_threshold(
    score: float, source: Factory, service: Service, store: Mock, models: Mock
) -> None:
    store.nearest.return_value = [source(score)]
    reply = service.ask("скок стоит масло поменять?")
    if score < 0.4:
        assert reply.status == "no_data"
        models.generate.assert_not_called()
    else:
        assert reply.status == "ok"
        assert reply.sources[0].text == "Замена масла — 800 ₽."


@pytest.mark.parametrize("price", ["800", "950"])
def test_oil_price(
    price: str, service: Service, source: Factory, store: Mock, models: Mock
) -> None:
    row = f"- Замена масла — {price} ₽. Масло и фильтр оплачиваются отдельно."
    text = row + "\n- Базовое ТО — от 2 500 ₽."
    original = source(1).model_copy(update={"text": text})
    store.nearest.return_value = [original]
    models.generate.return_value = f"{price} рублей [1]"
    reply = service.ask("скок стоит масло поменять?")
    models.generate.assert_called_once_with(
        "Сколько стоит замена масла?", [original.model_copy(update={"text": row})]
    )
    assert reply.answer == row[2:] + " [1]"
    assert reply.sources == [original]
    models.generate.return_value = "2 500 ₽ [1]"
    assert service.ask("Сколько стоит замена масла?").status == "no_data"


def test_no_match(source: Factory, service: Service, store: Mock, models: Mock) -> None:
    store.nearest.return_value = []
    assert service.ask("тест").status == "no_data"
    store.nearest.return_value = [source(1)]
    assert service.ask("Сколько стоит замена сцепления?").status == "no_data"
    assert service.ask("Сколько стоит?").status == "clarify"
    models.generate.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "0 ₽ [1]",
        "Нет данных",
        "Вы записаны [1]",
        "Да",
        "Да [0]",
        "Да [2]",
        "Да [1][25]",
        "Да [1] [abc]",
    ],
)
def test_reject(answer: str, source: Factory) -> None:
    reply = verified(answer, [source(1)])
    assert reply.status == "no_data" and not reply.sources


def test_dates() -> None:
    assert "воскресенье" in dated("Завтра открыты?", date(2026, 1, 3))
    assert "понедельник" in dated("Сегодня?", date(2026, 1, 5))
    assert clarification("Шиномонтаж") is not None
    assert clarification("Переобуть R16 сколько?") is None


def test_index(service: Service, store: Mock, models: Mock) -> None:
    doc = service.upload("док.md", b"x" * 12000)
    assert doc.chunks == 12
    assert [len(call.args[0]) for call in models.embed.call_args_list] == [8, 4]
    store.save.assert_called_once()
    store.contains.return_value = True
    with pytest.raises(Problem, match="уже"):
        service.upload("другой.md", b"x" * 12000)
    store.documents.return_value = [doc]
    models.model = "другая"
    with pytest.raises(Problem, match="переиндексация"):
        service.initialize(Path("examples"))


def test_seed(service: Service, store: Mock, models: Mock) -> None:
    directory = Path("examples")
    models.embed.side_effect = Problem(503, "ошибка")
    with pytest.raises(Problem):
        service.initialize(directory)
    store.mark_seeded.assert_not_called()
    store.save.assert_not_called()
    store.contains.return_value = True
    service.initialize(directory)
    store.mark_seeded.assert_called_once()
    store.seeded.return_value = True
    service.initialize(directory)
    store.mark_seeded.assert_called_once()


def test_calibrate(models: Mock) -> None:
    basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    names = ["hours.md", "prices.md", "service.md"]
    models.embed.side_effect = [
        basis,
        [basis[names.index(t)] if t else [-1.0, 0.0, 0.0] for t in TRAIN.values()],
    ]
    assert calibrate(models, Path("examples")) == 0.01


def test_routes(service: Service, store: Mock, source: Factory) -> None:
    with TestClient(create_app(service)) as client:
        assert "Пит-Стоп" in client.get("/").text
        assert client.get("/docs").status_code == 200
        assert (
            "409"
            in client.get("/openapi.json").json()["paths"]["/api/documents"]["post"]["responses"]
        )
        assert client.get("/health").status_code == 503
        store.seeded.return_value = True
        assert client.get("/health").json() == {"status": "ok"}
        store.nearest.return_value = [source(0.5)]
        response = client.post("/api/chat", json={"question": "  масло "})
        assert response.json()["sources"][0]["number"] == 2
        assert response.headers["X-Request-ID"]
        assert client.post("/api/chat", json={"question": " "}).status_code == 422
        assert client.post("/api/documents", files={"file": ("a.md", b"123")}).status_code == 201
        assert client.delete(f"/api/documents/{uuid4()}").status_code == 204
        store.documents.side_effect = OperationalError("SECRET", {}, ValueError())
        response = client.get("/api/documents")
        assert response.status_code == 503 and "SECRET" not in response.text

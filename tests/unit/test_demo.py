"""Проверка сценариев защиты на границе с генератором."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest

from autorag.answers import (
    booking_instructions,
    dated,
    evidence,
    preserve_terms,
    search_text,
    verified,
)
from autorag.domain import Source
from autorag.ollama import Draft


def example(name: str) -> Source:
    return Source(
        label=1,
        name=name,
        number=1,
        document_id=uuid4(),
        page=None,
        similarity=1.0,
        text=(Path("examples") / name).read_text(encoding="utf-8"),
    )


@pytest.mark.parametrize(
    ("question", "draft", "terms"),
    [
        ("Почём ТО?", "2 500 ₽", ["от 2 500", "отдельно"]),
        ("скок стоит масло поменять?", "800 ₽", ["800 ₽", "отдельно", "фильтр"]),
        ("Переобуть R16 сколько?", "2800 ₽", ["R16", "2 800", "Балансировка"]),
        ("Сколько стоит диагностика?", "600 ₽", ["1 200 ₽", "600 ₽"]),
        ("Цена колодок?", "1 500 ₽", ["от 1 500", "ось", "детал"]),
    ],
)
def test_conditions(question: str, draft: str, terms: list[str]) -> None:
    sources = evidence(question, [example("prices.md"), example("hours.md")])
    assert len(sources) == 1
    reply = preserve_terms(question, verified(draft + " [1]", sources))
    assert all(t in reply.answer for t in terms)
    assert reply.sources == sources


def test_booking() -> None:
    question = "Запишите на 15 часов"
    sources = evidence(question, [example("service.md"), example("hours.md")])
    reply = booking_instructions(question, sources)
    assert reply is not None and reply.sources == sources
    assert "15" not in reply.answer
    missing = booking_instructions(question, [example("hours.md")])
    assert missing is not None and missing.status == "no_data"
    assert "service@pitstop.example" in reply.answer
    assert "Дождитесь подтверждения" in reply.answer
    assert verified("Напишите user@wrong.test [1]", sources).status == "no_data"
    assert verified("Вы записаны [1]", sources).status == "no_data"
    assert not evidence("Сколько стоит масло?", sources)


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2026, 1, 2), "В субботу работаем с 10:00 до 18:00."),
        (date(2026, 1, 3), "В воскресенье выходной."),
        (date(2026, 1, 4), "С понедельника по пятницу работаем с 09:00 до 20:00."),
    ],
)
def test_hours(today: date, expected: str) -> None:
    question = dated("Завтра открыты?", today)
    sources = [example("hours.md")]
    reply = preserve_terms(question, verified("В воскресенье также работаем [1]", sources))
    assert reply.answer == expected + " [1]"
    assert reply.sources == sources
    assert preserve_terms(question, verified("Открыты [2]", sources)).status == "no_data"


def test_payment_and_queue() -> None:
    question = "Можно без записи и картой?"
    source = example("service.md")
    draft = verified("Да, можно приехать без записи и карты. [1]", [source])
    reply = preserve_terms(question, draft)
    assert "живой очереди" in reply.answer and "банковские карты" in reply.answer
    assert "без записи и карты" not in reply.answer
    assert reply.sources == [source]


def test_refusal_and_context() -> None:
    assert Draft(answer="тест", labels=[]).render() == "НЕТ ДАННЫХ"
    assert "режим работы" in search_text("До скольки работаете?")
    assert evidence("Можно без записи и картой?", [example("service.md")])
    assert verified("4 колеса [1]", [example("prices.md")]).status == "ok"
    assert not evidence("Сколько стоит замена сцепления?", [example("prices.md")])

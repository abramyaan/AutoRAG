"""Настройка порога на неизменяемых обучающих парах вне пользовательского индекса."""

import logging
from math import hypot, sumprod
from pathlib import Path

from autorag.domain import Models

TRAIN = {
    "Стоимость диагностики двигателя": "prices.md",
    "Сколько стоит замена масла?": "prices.md",
    "Режим работы в выходные": "hours.md",
    "Как записаться на ремонт?": "service.md",
    "Сколько спутников у Юпитера?": "",
    "Где купить билеты в театр?": "",
}


def calibrate(models: Models, directory: Path) -> float:
    """Выбрать порог по F2, отдавая приоритет полноте поиска."""
    names = ("hours.md", "prices.md", "service.md")
    docs = models.embed([(directory / name).read_text(encoding="utf-8") for name in names])
    questions = models.embed(list(TRAIN))
    pairs = [
        (sumprod(q, v) / (hypot(*q) * hypot(*v)), name == target)
        for q, target in zip(questions, TRAIN.values(), strict=True)
        for v, name in zip(docs, names, strict=True)
    ]

    def score(value: float) -> float:
        correct = sum(hit and sim >= value for sim, hit in pairs)
        return (
            5 * correct / (4 * sum(hit for _, hit in pairs) + sum(sim >= value for sim, _ in pairs))
        )

    best = max((i / 100 for i in range(101)), key=score)
    logging.info("Порог %.2f, F2 %.3f, пар %d", best, score(best), len(pairs))
    return best

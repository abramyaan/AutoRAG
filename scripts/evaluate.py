"""Измерение качества на отдельной выборке с реальными моделями."""

import logging
from statistics import mean
from time import perf_counter

from autorag.main import build

CONTROL = {
    "Во сколько обойдётся проверка подвески?": "prices.md",
    "Какой тариф на передние колодки?": "prices.md",
    "Где находится мастерская?": "hours.md",
    "У вас есть обеденный перерыв?": "hours.md",
    "Берёте наличные деньги?": "service.md",
    "Кому написать для визита?": "service.md",
}
UNKNOWN = [
    "В какой год основана компания?",
    "Какая гарантия на аккумулятор?",
    "Сколько стоит ремонт коробки передач?",
    "Как зовут директора?",
]


def main() -> None:
    """Измерить попадания, отказы и задержку без времени старта."""
    service = build()
    hits = 0
    refusals = 0
    times = []
    for question, expected in CONTROL.items():
        hits += int(any(s.name == expected for s in service.retrieve(question)))
    for i, question in enumerate([*CONTROL, *UNKNOWN]):
        start = perf_counter()
        reply = service.ask(question)
        times.append(perf_counter() - start)
        if question in UNKNOWN:
            refusals += int(reply.status == "no_data")
        logging.info("Пример %d, статус %s, %.2f с", i + 1, reply.status, times[-1])
    logging.info(
        "Попадания %d/%d, отказы %d/%d, среднее %.2f с",
        hits,
        len(CONTROL),
        refusals,
        len(UNKNOWN),
        mean(times),
    )


if __name__ == "__main__":
    main()

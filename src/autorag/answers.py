"""Нормализация вопросов и проверка опоры на найденный текст."""

import re
from datetime import date, timedelta

from autorag.domain import NO_DATA, Reply, Source

DAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
PRICE = re.compile(r"сто(ит|ят|им)|цен[ауые]|поч[её]м|скол\w*|скок", re.I)
BOOKING = re.compile(r"запишите|записаться|заброниру|запиши меня", re.I)
HINTS = (
    (r"переобу|шиномонтаж", "шиномонтаж колёс"),
    (r"\bто\b", "стоимость базового ТО"),
    (r"масл.*помен|замен.*масл", "замена моторного масла"),
    (r"работаете|открыт|закрыва|выходн", "режим работы в выходные и будни"),
    (r"без записи|картой", "приём клиентов и оплата"),
    (BOOKING.pattern, "предварительная запись у администратора"),
)


def search_text(question: str) -> str:
    """Дополнить разговорные запросы терминами из предметной области."""
    for pattern, hint in HINTS:
        if re.search(pattern, question, re.I):
            return f"{question} — {hint}"
    return question


def dated(question: str, today: date) -> str:
    """Разрешить относительные даты до обращения к модели."""

    def weekday(match: re.Match[str]) -> str:
        day = today + timedelta(days=int(match[0].lower() == "завтра"))
        return f"{match[0]} ({DAYS[day.weekday()]})"

    return re.sub(r"\b(сегодня|завтра)\b", weekday, question, flags=re.I)


def clarification(question: str) -> Reply | None:
    """Запросить недостающие данные для оценки стоимости."""
    prompt = ""
    if re.fullmatch(r"(?:а )?(?:сколько стоит|почём|скок стоит|какая цена)[?!. ]*", question, re.I):
        prompt = "Стоимость какой услуги вас интересует?"
    if re.search("переобу|шиномонтаж", question, re.I) and not re.search(r"\d+", question):
        prompt = "Уточните диаметр колёс, например R16."
    return Reply(answer=prompt, status="clarify") if prompt else None


def evidence(question: str, sources: list[Source]) -> list[Source]:
    """Отсеять нерелевантные тарифы, оставив исходные выдержки нетронутыми."""
    query = question.lower()
    if BOOKING.search(query):
        return [s for s in sources if "администратор" in s.text.lower()]
    if not PRICE.search(query) or re.search(r"скольк[ио] (час|работ|откр|закр)", query):
        return sources
    if not re.search(r"стои|цен|поч[её]м|скок|переобу|шиномонтаж|замен|масл|диагност", query):
        return sources
    keywords = re.findall(
        r"масл|диагност|сцеплен|колод|подвес|двигател|коробк|аккумулятор|\bто\b|[rр]\d+", query
    )
    return [
        s
        for s in sources
        if re.search(r"₽|руб", s.text, re.I)
        and all(re.search(r"\b" + k, s.text, re.I) for k in keywords)
    ]


def generation_input(question: str, sources: list[Source]) -> tuple[str, list[Source]]:
    """Отделить цену замены масла от тарифа ТО, куда тоже входит замена."""
    pattern = r"(?:скок|сколько) стоит (?:масло поменять|поменять масло|замена масла)[?!. ]*"
    if not re.fullmatch(pattern, question, re.I):
        return question, sources
    focused = []
    for source in sources:
        rows = [
            line
            for line in source.text.splitlines()
            if re.match(r"- Замена (?:моторного )?масла\b", line, re.I)
            and re.search(r"₽|руб", line, re.I)
        ]
        focused.append(source.model_copy(update={"text": "\n".join(rows)}) if rows else source)
    return "Сколько стоит замена масла?", focused


def verified(answer: str, sources: list[Source]) -> Reply:
    """Принять только существующие номера и числа из цитируемых фрагментов."""
    if "нет данных" in answer.lower() or NO_DATA.lower() in answer.lower():
        return Reply()
    labels = re.findall(r"\[([1-5])\]", answer)
    plain = re.sub(r"\[[1-5]\]", "", answer)
    cited = [s for s in sources if str(s.label) in labels]
    if (
        not plain.strip()
        or not labels
        or len(set(labels)) != len(cited)
        or re.search(r"[\[\]]", plain)
    ):
        return Reply()
    facts = " ".join(s.text for s in cited)
    numbers = r"\d+(?:[ \u00a0\u202f]\d{3})*"
    allowed = {re.sub(r"\s", "", n) for n in re.findall(numbers, facts)}
    if "четыр" in facts.lower():
        allowed.add("4")
    if any(mail not in facts for mail in re.findall(r"[\w.-]+@[\w-]+(?:\.[\w-]+)+", plain)):
        return Reply()
    if any(re.sub(r"\s", "", n) not in allowed for n in re.findall(numbers, plain)):
        return Reply()
    if re.search(
        r"вы записаны|записал[иа]? вас|есть свободные места|запись подтверждена", plain, re.I
    ):
        return Reply()
    return Reply(answer=answer, status="ok", sources=cited)


def booking_instructions(question: str, sources: list[Source]) -> Reply | None:
    """Вернуть порядок записи из источника без генерации обещаний о брони."""
    if not BOOKING.search(question):
        return None
    for source in sources:
        for paragraph in source.text.split("\n\n"):
            if re.search("администратор", paragraph, re.I) and re.search(
                r"запис|брон", paragraph, re.I
            ):
                return verified(f"{paragraph.strip()} [{source.label}]", [source])
    return Reply()


def _service_terms(question: str, text: str) -> str:
    """Выбрать дословные условия обслуживания из подтверждённого фрагмента."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    if re.search("без записи", question, re.I) and re.search("карт", question, re.I):
        terms = [s for s in sentences if re.search(r"без записи|банковск\w* карт", s, re.I)]
        if any("без записи" in s.lower() for s in terms) and any(
            "карт" in s.lower() for s in terms
        ):
            return " ".join(terms)
    if re.search("открыт|работаете|закрыва|выходн", question, re.I):
        day = re.search(r"\b(?:сегодня|завтра) \((\w+)\)", question, re.I)
        if day and day[1] in DAYS:
            pattern = {"суббота": r"в субботу", "воскресенье": r"в воскресенье"}.get(
                day[1], "с понедельника по пятницу"
            )
            for sentence in sentences:
                if re.search(pattern, sentence, re.I) and re.search(
                    r"\d:\d|выходн", sentence, re.I
                ):
                    return sentence
    return ""


def preserve_terms(question: str, reply: Reply) -> Reply:
    """Сохранить условия обслуживания и оговорки прайса после проверки ссылок."""
    if reply.status != "ok" or len(reply.sources) != 1:
        return reply
    source = reply.sources[0]
    answer = reply.answer.lower()
    if terms_text := _service_terms(question, source.text):
        return reply.model_copy(update={"answer": terms_text + f" [{source.label}]"})
    patterns = (
        (r"\bто\b", r"\bто\b", ("от ", "отдельно")),
        (r"масл", r"замен\w* .*масл", ("отдельно", "фильтр")),
        (r"диагност(?!.*(?:подвес|двигател))", r"диагност", ("двигател", "подвес")),
        (r"колод", r"колод", ("от ", "ось", "детал")),
        (r"переобу|шиномонтаж", r"шиномонтаж", ("балансир", "кол")),
    )
    if not PRICE.search(question):
        return reply
    for query, pattern, terms in patterns:
        if not re.search(query, question, re.I):
            continue
        lines = [
            line[2:]
            for line in source.text.splitlines()
            if line.startswith("- ") and re.search(pattern, line, re.I)
        ]
        if "масл" in query:
            lines = [line for line in lines if not re.search(r"\bто\b", line, re.I)]
        if lines and any(term not in answer for term in terms):
            return reply.model_copy(update={"answer": "\n".join(lines) + f" [{source.label}]"})
        break
    return reply

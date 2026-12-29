"""Сценарии индексации и ответа."""

import hashlib
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import batched
from pathlib import Path
from uuid import uuid4

from autorag.answers import (
    booking_instructions,
    clarification,
    dated,
    evidence,
    generation_input,
    preserve_terms,
    search_text,
    verified,
)
from autorag.domain import Document, Models, Problem, Reply, Source, Store
from autorag.files import parse


def no_span(_name: str) -> AbstractContextManager[object]:
    """В модульных тестах экспорт телеметрии не требуется."""
    return nullcontext()


@dataclass
class Service:
    """Сценарии зависят лишь от портов хранилища и моделей."""

    store: Store
    models: Models
    threshold: float
    today: Callable[[], date]
    span: Callable[[str], AbstractContextManager[object]] = no_span

    def upload(self, filename: str, data: bytes) -> Document:
        """Сначала подготовить все векторы, затем открыть транзакцию."""
        name, parts = parse(filename, data)
        digest = hashlib.sha256(data).hexdigest()
        if self.store.contains(digest):
            raise Problem(409, "Этот файл уже есть в базе.")
        vectors = [
            v for batch in batched(parts, 8) for v in self.models.embed([p.text for p in batch])
        ]
        doc = Document(
            id=uuid4(),
            name=name,
            chunks=len(parts),
            created_at=datetime.now(UTC),
            model=self.models.model,
        )
        self.store.save(doc, digest, list(zip(parts, vectors, strict=True)))
        return doc

    def initialize(self, directory: Path) -> None:
        """Продолжить прерванную инициализацию или оставить текущую базу."""
        if any(d.model != self.models.model for d in self.store.documents()):
            raise Problem(503, "Сменилась модель векторов. Нужна переиндексация.")
        if self.store.seeded():
            return
        for filename in ("hours.md", "prices.md", "service.md"):
            try:
                self.upload(filename, (directory / filename).read_bytes())
            except Problem as exc:
                if exc.status != 409:
                    raise
        self.store.mark_seeded()

    def retrieve(self, question: str) -> list[Source]:
        """Найти контекст и применить включительный порог сходства."""
        with self.span("rag.search"):
            vector = self.models.embed([search_text(question)])[0]
            rows = self.store.nearest(vector, self.models.model)
            return [s for s in rows if s.similarity >= self.threshold]

    def ask(self, question: str) -> Reply:
        """Проверить намерение, выполнить поиск, генерацию и проверку."""
        query = dated(question, self.today())
        sources = self.retrieve(query)
        logging.info("Найдено фрагментов: %d", len(sources))
        if not sources:
            return Reply()
        if prompt := clarification(question):
            return prompt
        selected = evidence(query, sources)
        if not selected:
            return Reply()
        selected = [s.model_copy(update={"label": i}) for i, s in enumerate(selected, 1)]
        if instructions := booking_instructions(query, selected):
            return instructions
        prompt_text, context = generation_input(query, selected)
        with self.span("rag.generate"):
            answer = self.models.generate(prompt_text, context)
        reply = verified(answer, context)
        originals = [selected[s.label - 1] for s in reply.sources]
        return preserve_terms(query, reply.model_copy(update={"sources": originals}))

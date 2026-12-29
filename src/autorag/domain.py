"""Контракты сценариев, независимые от HTTP и SQL."""

from abc import abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel

DIMENSION = 1024
NO_DATA = "В базе документов недостаточно данных для ответа"
Vector = list[float]


class Problem(Exception):
    """Ошибка с безопасным сообщением для клиента."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Document(BaseModel):
    """Карточка документа."""

    id: UUID
    name: str
    chunks: int
    created_at: datetime
    model: str


@dataclass(frozen=True)
class Piece:
    """Часть одной страницы."""

    text: str
    page: int | None = None


class Source(BaseModel):
    """Дословная выдержка с номером ссылки в ответе."""

    label: int
    document_id: UUID
    name: str
    number: int
    page: int | None
    text: str
    similarity: float


class Reply(BaseModel):
    """Ответ или явный отказ без ссылок."""

    answer: str = NO_DATA
    status: Literal["ok", "no_data", "clarify"] = "no_data"
    sources: list[Source] = []


class Models(Protocol):
    """Сетевой порт локальных моделей."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Идентификатор пространства векторов."""

    @abstractmethod
    def ready(self) -> bool:
        """Проверить наличие весов."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[Vector]:
        """Закодировать пакет в исходном порядке."""

    @abstractmethod
    def generate(self, question: str, sources: list[Source]) -> str:
        """Сгенерировать ответ с номерами источников."""


class Store(Protocol):
    """Порт постоянного индекса."""

    @abstractmethod
    def seeded(self) -> bool:
        """Прочитать отметку первого запуска."""

    @abstractmethod
    def mark_seeded(self) -> None:
        """Завершить первичную загрузку."""

    @abstractmethod
    def documents(self) -> list[Document]:
        """Получить список документов."""

    @abstractmethod
    def contains(self, digest: str) -> bool:
        """Проверить хеш."""

    @abstractmethod
    def save(self, doc: Document, digest: str, parts: list[tuple[Piece, Vector]]) -> None:
        """Записать документ целиком или откатить."""

    @abstractmethod
    def delete(self, document_id: UUID) -> None:
        """Удалить документ вместе с векторами."""

    @abstractmethod
    def nearest(self, vector: Vector, model: str) -> list[Source]:
        """Получить до пяти соседей по убыванию сходства."""

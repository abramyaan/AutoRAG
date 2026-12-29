"""Разбор загруженных документов без сохранения оригиналов."""

import re
from collections.abc import Iterator
from io import BytesIO
from pathlib import PureWindowsPath
from zlib import error as ZlibError

from autorag.domain import Piece, Problem

try:
    import pypdf
    from pypdf.errors import PyPdfError

    PDF_READY = True
except ModuleNotFoundError:
    PDF_READY = False

MAX_BYTES = 5 * 1024**2
MAX_TEXT = 250_000
SIZE = 1200
OVERLAP = 150


def split(text: str) -> Iterator[str]:
    """Выдать непрерывные выдержки, не разрезая абзац без необходимости."""
    start = 0
    while start < len(text):
        end = min(start + SIZE, len(text))
        if end < len(text):
            boundary = text.rfind("\n\n", start + SIZE // 2, end)
            if boundary > 0:
                end = boundary + 2
        if text[start:end].strip():
            yield text[start:end]
        if end == len(text):
            break
        start = end - OVERLAP


def _pdf(data: bytes) -> Iterator[Piece]:
    if not PDF_READY:
        raise Problem(503, "Модуль чтения PDF недоступен. Установите зависимости проекта.")
    if not data.startswith(b"%PDF-"):
        raise Problem(422, "Ожидается текстовый PDF.")
    try:
        reader = pypdf.PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise Problem(422, "Снимите пароль с PDF перед загрузкой.")
        for number, page in enumerate(reader.pages, start=1):
            yield Piece(page.extract_text(), number)
    except (
        PyPdfError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        ZlibError,
        RecursionError,
        OverflowError,
        AssertionError,
        AttributeError,
    ) as exc:
        raise Problem(422, "Не удалось прочитать PDF. Проверьте файл.") from exc


def parse(filename: str, data: bytes) -> tuple[str, list[Piece]]:
    """Проверить формат и ограничения, вернуть безопасное имя и фрагменты."""
    if len(data) > MAX_BYTES:
        raise Problem(413, "Файл больше 5 МиБ.")
    name = PureWindowsPath(filename).name.strip()
    if not name or len(name) > 200 or not name.isprintable():
        raise Problem(422, "Проверьте имя файла.")
    suffix = PureWindowsPath(name).suffix.lower()
    pages: Iterator[Piece]
    if suffix == ".pdf":
        pages = _pdf(data)
    elif suffix in {".txt", ".md"}:
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise Problem(422, "Сохраните текст в кодировке UTF-8.") from exc
        if content.startswith("%PDF-") or re.search(r"[\x00-\x08\x0b\x0e-\x1f]", content):
            raise Problem(422, "Вместо текста загружен двоичный файл.")
        pages = iter([Piece(content)])
    else:
        raise Problem(415, "Поддерживаются только TXT, MD и PDF.")
    parts: list[Piece] = []
    total = 0
    for page in pages:
        total += len(page.text)
        if total > MAX_TEXT or (page.page or 0) > 500:
            raise Problem(413, "Лимит — 250 000 символов и 500 страниц.")
        parts.extend(Piece(chunk, page.page) for chunk in split(page.text))
    if not parts:
        raise Problem(422, "Нет текста. Для скана сначала распознайте текст.")
    return name, parts

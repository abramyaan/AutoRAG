"""Текстовые PDF и отказ для нечитаемых документов."""

from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from autorag.domain import Piece, Problem
from autorag.files import parse


def pdf(texts: list[str], password: str = "") -> bytes:
    writer = PdfWriter()
    for text in texts:
        writer.add_blank_page(width=300, height=300)
        page = writer.pages[-1]
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 14 Tf 10 100 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pdf_pages() -> None:
    _, parts = parse("test.pdf", pdf(["one", "", "two"]))
    assert parts == [Piece("one", 1), Piece("two", 3)]


def test_bad_pdf() -> None:
    for data in [b"TXT", b"%PDF-invalid", pdf([""]), pdf(["foo"], "password")]:
        with pytest.raises(Problem) as failure:
            parse("test.pdf", data)
        assert failure.value.status == 422

"""PostgreSQL с точным поиском pgvector."""

import json
from typing import override
from uuid import UUID, uuid4

from sqlalchemy import Engine, text

from autorag.domain import Document, Piece, Problem, Source, Store, Vector


class Postgres(Store):
    """Каждая операция использует собственное короткое соединение."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @override
    def seeded(self) -> bool:
        with self.engine.connect() as conn:
            return bool(conn.scalar(text("SELECT 1 FROM initialization WHERE key='examples'")))

    @override
    def mark_seeded(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text("INSERT INTO initialization VALUES ('examples') ON CONFLICT DO NOTHING")
            )

    @override
    def documents(self) -> list[Document]:
        query = text(
            """
            SELECT d.id, d.name, d.model, d.created_at, count(*) AS chunks
            FROM documents d JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id ORDER BY d.created_at, d.id
        """
        )
        with self.engine.connect() as conn:
            return [Document.model_validate(row) for row in conn.execute(query).mappings()]

    @override
    def contains(self, digest: str) -> bool:
        with self.engine.connect() as conn:
            return bool(
                conn.scalar(
                    text("SELECT 1 FROM documents WHERE digest=:digest"), {"digest": digest}
                )
            )

    @override
    def save(self, doc: Document, digest: str, parts: list[tuple[Piece, Vector]]) -> None:
        insert = text(
            """
            INSERT INTO documents (id, name, model, created_at, digest)
            VALUES (:id, :name, :model, :created_at, :digest)
            ON CONFLICT (digest) DO NOTHING RETURNING id
        """
        )
        with self.engine.begin() as conn:
            if conn.scalar(insert, {**doc.model_dump(), "digest": digest}) is None:
                raise Problem(409, "Этот файл уже есть в базе.")
            conn.execute(
                text(
                    """
                INSERT INTO chunks (id,document_id,number,page,body,embedding)
                VALUES (:id,:doc,:n,:page,:body,CAST(:vector AS vector))
            """
                ),
                [
                    {
                        "id": uuid4(),
                        "doc": doc.id,
                        "n": n,
                        "page": piece.page,
                        "body": piece.text,
                        "vector": json.dumps(vector),
                    }
                    for n, (piece, vector) in enumerate(parts, 1)
                ],
            )

    @override
    def delete(self, document_id: UUID) -> None:
        with self.engine.begin() as conn:
            result = conn.execute(
                text("DELETE FROM documents WHERE id=:id RETURNING id"), {"id": document_id}
            )
            if result.scalar() is None:
                raise Problem(404, "Документ не найден.")

    @override
    def nearest(self, vector: Vector, model: str) -> list[Source]:
        query = text(
            """
            SELECT d.id AS document_id, d.name, c.number, c.page, c.body AS text,
                   1 - (c.embedding <=> CAST(:vector AS vector)) AS similarity
            FROM chunks c JOIN documents d ON c.document_id = d.id
            WHERE d.model=:model ORDER BY similarity DESC, c.id LIMIT 5
        """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(query, {"vector": json.dumps(vector), "model": model})
            return [
                Source.model_validate({"label": n, **row})
                for n, row in enumerate(rows.mappings(), 1)
            ]

"""Создание индекса и журнала инициализации."""
from alembic import op

revision = "001"
down_revision = None


def upgrade() -> None:
    """Создать таблицы PostgreSQL."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE TABLE initialization (key text PRIMARY KEY)")
    op.execute(
        """
        CREATE TABLE documents (
            id uuid PRIMARY KEY,
            name text NOT NULL,
            digest text NOT NULL UNIQUE,
            created_at timestamptz NOT NULL,
            model text NOT NULL
        )
    """
    )
    op.execute(
        """
        CREATE TABLE chunks (
            id uuid PRIMARY KEY,
            document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            number integer NOT NULL CHECK (number > 0),
            page integer CHECK (page > 0),
            body text NOT NULL,
            embedding vector(1024) NOT NULL,
            UNIQUE (document_id, number)
        )
    """
    )


def downgrade() -> None:
    """Удалить таблицы приложения."""
    for table in ("chunks", "documents", "initialization"):
        op.drop_table(table)

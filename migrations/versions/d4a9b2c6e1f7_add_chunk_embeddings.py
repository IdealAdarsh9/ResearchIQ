"""enable pgvector and add chunk embeddings

Revision ID: d4a9b2c6e1f7
Revises: c3f8a1d5e920
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "d4a9b2c6e1f7"
down_revision: str | Sequence[str] | None = "c3f8a1d5e920"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "chunk_embeddings",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("chunk_id", sa.UUID(), nullable=False),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("model", sa.String(100), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "dimensions = vector_dims(embedding)",
            name="ck_chunk_embeddings_dimensions",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["document_chunks.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "chunk_id", "provider", "model", name="uq_chunk_embeddings_chunk_model"
        ),
    )
    op.create_index(
        "ix_chunk_embeddings_hnsw_cosine",
        "chunk_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    # Removes only embeddings, which can be regenerated. The extension stays,
    # because other objects may depend on it.
    op.drop_table("chunk_embeddings")

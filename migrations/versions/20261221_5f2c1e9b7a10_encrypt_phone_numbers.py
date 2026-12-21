"""encrypt phone numbers at rest

Revision ID: 5f2c1e9b7a10
Revises: 8a6d45e076a5
Create Date: 2026-12-21 22:00:00

Phone columns become Fernet ciphertext (core/crypto.py): wider type, and existing
plaintext rows are encrypted in place. Needs DATA_ENCRYPTION_KEY if any rows hold a
phone number. Downgrade decrypts them back.
"""

from collections.abc import Callable, Sequence

import sqlalchemy as sa
from alembic import op

from voiceagent.core import crypto
from voiceagent.core.config import get_settings

revision: str = "5f2c1e9b7a10"
down_revision: str | None = "8a6d45e076a5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = [
    ("calls", "phone_number"),
    ("appointments", "customer_phone"),
    ("callback_requests", "customer_phone"),
]


def _convert(table: str, column: str, fn: Callable[[str], str]) -> None:
    # S608: table and column come from COLUMNS above, never from input.
    conn = op.get_bind()
    rows = conn.execute(
        sa.text(f"SELECT id, {column} FROM {table} WHERE {column} IS NOT NULL")  # noqa: S608
    ).all()
    for row_id, value in rows:
        conn.execute(
            sa.text(f"UPDATE {table} SET {column} = :v WHERE id = :id"),  # noqa: S608
            {"v": fn(value), "id": row_id},
        )


def upgrade() -> None:
    crypto.configure(get_settings().data_encryption_key)
    for table, column in COLUMNS:
        op.alter_column(table, column, type_=sa.Text(), existing_type=sa.String(32))
        _convert(table, column, crypto.encrypt)


def downgrade() -> None:
    crypto.configure(get_settings().data_encryption_key)
    for table, column in COLUMNS:
        _convert(table, column, crypto.decrypt)
        op.alter_column(table, column, type_=sa.String(32), existing_type=sa.Text())

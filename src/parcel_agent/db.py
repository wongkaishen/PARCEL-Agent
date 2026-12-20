"""Database engine and per-run reset.

- sqlite: used by pytest and dry runs (no Docker needed).
- postgres: used for the main runs. Start it with `docker compose up -d` and set
  DATABASE_URL in .env.

Every run starts from the same data: all tables are dropped, created and seeded again.
(A faster PostgreSQL reset from a template database can replace this later if needed.)
"""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from .domains import shop
from .models import Settings


def make_engine(settings: Settings, root: Path | None = None) -> Engine:
    if settings.db.backend == "postgres":
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL is not set (see .env.example)")
        return create_engine(url, future=True)
    path = Path(settings.db.sqlite_path)
    if root is not None and not path.is_absolute():
        path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", future=True)


def reset(engine: Engine) -> None:
    """Drop, create and seed the shop so the run starts from the fixed starting data."""
    shop.metadata.drop_all(engine)
    shop.metadata.create_all(engine)
    with engine.begin() as conn:
        shop.seed(conn)

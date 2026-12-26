from collections.abc import Generator
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from rag_app.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy ORM models."""


def build_engine(database_url: str):
    kwargs: dict[str, Any] = {"future": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(database_url, **kwargs)


_engine = None
_session_factory: sessionmaker[Session] | None = None
_active_url: str | None = None


def _ensure_answer_freshness_columns(engine) -> None:
    """Non-destructive migration for existing SQLite databases."""
    if not str(engine.url).startswith("sqlite"):
        return
    inspector = inspect(engine)
    if "answers" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("answers")}
    additions = [
        ("freshness_status", "VARCHAR(32) NOT NULL DEFAULT 'valid'"),
        ("staleness_reason", "TEXT"),
        ("superseded_by_answer_id", "VARCHAR(64)"),
        ("last_checked_at", "DATETIME"),
    ]
    with engine.begin() as conn:
        for col_name, col_def in additions:
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE answers ADD COLUMN {col_name} {col_def}"))


def get_engine(database_url: str | None = None):
    global _engine, _session_factory, _active_url

    resolved_url = database_url or get_settings().database_url
    if _engine is None or _active_url != resolved_url:
        _engine = build_engine(resolved_url)
        from rag_app.db import models  # noqa: F401

        Base.metadata.create_all(bind=_engine)
        _ensure_answer_freshness_columns(_engine)
        _session_factory = sessionmaker(
            bind=_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )
        _active_url = resolved_url
    return _engine


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    get_engine(database_url)
    assert _session_factory is not None
    return _session_factory


def init_db(database_url: str | None = None) -> None:
    # Import models so metadata is populated before create_all.
    from rag_app.db import models  # noqa: F401

    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()

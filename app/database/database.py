"""Database engine, session factory, and initialization for SQLite."""

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """SQLAlchemy declarative base class."""


_engine = None
_SessionLocal = None


def get_engine(database_url: str | None = None):
    """Create or return the singleton SQLAlchemy engine."""
    global _engine
    if database_url:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        eng = create_engine(database_url, connect_args=connect_args, future=True)
        if database_url.startswith("sqlite"):
            _enable_sqlite_fk(eng)
        return eng

    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=connect_args, future=True)
        if url.startswith("sqlite"):
            _enable_sqlite_fk(_engine)
    return _engine


def _enable_sqlite_fk(eng) -> None:
    @event.listens_for(eng, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SessionLocal


def reset_engine(database_url: str | None = None) -> None:
    """Reset cached engine and session factory (used in tests)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = get_engine(database_url) if database_url else None
    _SessionLocal = (
        sessionmaker(autocommit=False, autoflush=False, bind=_engine) if _engine else None
    )


def init_db(bind_engine=None) -> None:
    """Create all database tables if they do not exist."""
    from app.database import models  # noqa: F401

    target = bind_engine or get_engine()
    Base.metadata.create_all(bind=target)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager for scripts and standalone callers."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

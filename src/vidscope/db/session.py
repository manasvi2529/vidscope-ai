"""SQLAlchemy 2.0 database engine and session management."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.config import Settings, get_settings


def create_db_engine(
    settings: Settings | None = None, *, unpooled: bool = False
) -> Engine:
    """Create a Neon-friendly SQLAlchemy engine with pre-ping health checks."""
    cfg = settings or get_settings()
    url = cfg.get_sqlalchemy_url(unpooled=unpooled)
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured sessionmaker bound to the given SQLAlchemy engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(
    session_factory: sessionmaker[Session],
) -> Generator[Session, None, None]:
    """Transactional session scope with automatic rollback on failure."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

"""Secret-safe runtime configuration and database readiness probe for VIDSCOPE AI."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from vidscope.core.config import Settings, get_settings
from vidscope.db.repository import VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory


@dataclass(frozen=True, slots=True)
class RuntimeReadinessStatus:
    """Diagnostic summary of configuration, datasets, and optional Neon DB health."""

    ready: bool
    database_url_configured: bool
    google_api_key_configured: bool
    database_connected: bool | None
    pgvector_installed: bool | None
    pgvector_version: str | None
    datasets_present: list[str]
    notes: list[str]


def check_runtime_readiness(
    settings: Settings | None = None,
    *,
    verify_db: bool = True,
    repo_root: Path | None = None,
) -> RuntimeReadinessStatus:
    """Inspect runtime configuration and optionally check Neon connectivity without exposing secrets."""
    cfg = settings or get_settings()
    root = repo_root or Path(__file__).resolve().parents[3]
    dataset_dir = root / "eval" / "datasets"
    datasets = (
        sorted(p.name for p in dataset_dir.glob("*.json"))
        if dataset_dir.is_dir()
        else []
    )

    db_configured = bool(cfg.database_url and cfg.database_url.get_secret_value().strip())
    gemini_configured = bool(cfg.google_api_key and cfg.google_api_key.get_secret_value().strip())
    notes: list[str] = []

    if not db_configured:
        notes.append("DATABASE_URL is not configured.")
    if not gemini_configured:
        notes.append("GOOGLE_API_KEY is not configured; keyword search and offline tools remain available.")

    db_connected: bool | None = None
    pgvector_ok: bool | None = None
    pgvector_ver: str | None = None

    if verify_db:
        if not db_configured:
            db_connected = False
            pgvector_ok = False
        else:
            try:
                engine = create_db_engine(cfg)
                sf = create_session_factory(engine)
                health = VideoRepository(sf).verify_health()
                db_connected = health.connected
                pgvector_ok = health.pgvector_installed
                pgvector_ver = health.pgvector_version
                if not health.connected:
                    notes.append(f"Database connectivity check failed ({health.error or 'unknown error'}).")
                elif not health.pgvector_installed:
                    notes.append("pgvector extension is not installed on target PostgreSQL database.")
            except Exception as exc:
                db_connected = False
                pgvector_ok = False
                notes.append(f"Database check raised {type(exc).__name__}.")

    ready = db_configured and (True if not verify_db else bool(db_connected and pgvector_ok))
    return RuntimeReadinessStatus(
        ready=ready,
        database_url_configured=db_configured,
        google_api_key_configured=gemini_configured,
        database_connected=db_connected,
        pgvector_installed=pgvector_ok,
        pgvector_version=pgvector_ver,
        datasets_present=datasets,
        notes=notes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vidscope.core.health",
        description="Verify VIDSCOPE AI runtime configuration and Neon pgvector health.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Validate configuration and dataset presence without connecting to Neon.",
    )
    args = parser.parse_args(argv)
    status = check_runtime_readiness(verify_db=not args.offline)
    print(json.dumps(asdict(status), indent=2))
    return 0 if status.ready else 1


if __name__ == "__main__":
    sys.exit(main())

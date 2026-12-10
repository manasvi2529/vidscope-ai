"""Structured logging setup for VIDSCOPE AI."""

from __future__ import annotations

import logging


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger once with a clean, secret-safe format."""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("vidscope")
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the `vidscope` hierarchy."""
    return logging.getLogger(f"vidscope.{name}")

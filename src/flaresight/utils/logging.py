"""Consistent stderr logger so stdout stays clean for JSON output."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "flaresight", level: int = logging.INFO) -> logging.Logger:
    """Return a configured stderr logger without duplicating handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger

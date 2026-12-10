"""Structured logging.

Never log API keys, tokens or secrets. This module only configures a plain stream logger; callers must
not pass secrets into log messages.
"""
from __future__ import annotations

import logging
import sys

_CONFIGURED: set[str] = set()


def get_logger(name: str = "qgas", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if name not in _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        _CONFIGURED.add(name)
    return logger

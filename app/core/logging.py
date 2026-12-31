"""Logging configuration for the ``app`` logger namespace."""

import logging

_HANDLER_NAME = "app-console"
_LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def configure_logging(level: str) -> None:
    """Configure the ``app`` logger. Safe to call multiple times (idempotent)."""
    logger = logging.getLogger("app")
    logger.setLevel(level)

    if not any(handler.get_name() == _HANDLER_NAME for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)

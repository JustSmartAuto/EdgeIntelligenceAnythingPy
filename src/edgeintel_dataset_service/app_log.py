from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from .paths import default_log_path

_logger: logging.Logger | None = None
_lock = None


def get_logger() -> logging.Logger:
    global _logger, _lock
    if _logger is not None:
        return _logger
    import threading

    _lock = threading.Lock()
    logger = logging.getLogger("edgeintel_dataset_service")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    try:
        handler = RotatingFileHandler(default_log_path(), maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    except Exception:
        pass
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    _logger = logger
    return logger


def log_info(message: str) -> None:
    try:
        get_logger().info(message)
    except Exception:
        pass


def log_warning(message: str) -> None:
    try:
        get_logger().warning(message)
    except Exception:
        pass


def log_error(message: str, exc: Exception | None = None) -> None:
    try:
        get_logger().error(message, exc_info=exc)
    except Exception:
        pass

"""``pathssl.data`` のロガーの設定（コンソールとログファイルへの出力）．"""

from __future__ import annotations

import logging
import os
from pathlib import Path

LOGGER_NAME = "pathssl.data"


def setup_logging(log_file: str | os.PathLike | None = None, *, verbose: bool = False) -> logging.Logger:
    """コンソール（stderr）とログファイル（追記）へ出す．何度呼んでも二重にならない．"""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(logger.handlers):
        if getattr(h, "_pathssl_data", False):
            logger.removeHandler(h)
            h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        h._pathssl_data = True  # type: ignore[attr-defined]
        logger.addHandler(h)
    logger.propagate = False
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")

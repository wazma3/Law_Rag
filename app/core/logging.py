"""统一日志：控制台 + 按日期滚动文件。"""
from __future__ import annotations

import logging
import sys
from datetime import date
from logging.handlers import TimedRotatingFileHandler

from app.core.config import settings

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("legalmind")
    if logger.handlers:  # 防重复挂载
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(_FMT, datefmt=_DATEFMT)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(settings.LOG_CONSOLE_LEVEL)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = TimedRotatingFileHandler(
        settings.LOG_DIR / f"legalmind_{date.today():%Y%m%d}.log",
        when="midnight",
        backupCount=14,
        encoding="utf-8",
    )
    file_handler.setLevel(settings.LOG_FILE_LEVEL)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


logger = _build_logger()

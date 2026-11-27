"""轻量级标准库诊断日志（默认写入 %APPDATA%\\ChemChat\\chemchat.log）。"""
from __future__ import annotations
import logging
from logging.handlers import RotatingFileHandler
import os
import pathlib

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def log_path() -> pathlib.Path:
    base = os.environ.get("APPDATA") or str(pathlib.Path.home())
    return pathlib.Path(base) / "ChemChat" / "chemchat.log"


def get_logger(name: str = "chemchat") -> logging.Logger:
    root = logging.getLogger("chemchat")
    if not root.handlers:
        root.setLevel(logging.INFO)
        root.propagate = False
        if os.environ.get("CHEMCHAT_DISABLE_FILE_LOG", "").strip().lower() in ("1", "true", "yes"):
            root.addHandler(logging.NullHandler())
        else:
            try:
                p = log_path()
                p.parent.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(
                    p, maxBytes=1_048_576, backupCount=2, encoding="utf-8", delay=True
                )
                handler.setFormatter(logging.Formatter(_FORMAT))
                root.addHandler(handler)
            except OSError:
                root.addHandler(logging.NullHandler())
    return logging.getLogger(name)

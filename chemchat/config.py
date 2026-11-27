"""用户配置的读写（保存在 %APPDATA%\\ChemChat\\config.json）。"""
from __future__ import annotations
import json
import os
import pathlib


def config_path() -> pathlib.Path:
    base = os.environ.get("APPDATA") or str(pathlib.Path.home())
    return pathlib.Path(base) / "ChemChat" / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


def default_out_dir() -> str:
    docs = pathlib.Path.home() / "Documents"
    return str((docs if docs.exists() else pathlib.Path.home()) / "ChemChat")


def get_api_base(cfg: dict) -> str:
    """获取 API 基础地址（支持配置项、环境变量，默认空字符串表示 DeepSeek 官方地址）。"""
    return cfg.get("api_base") or os.environ.get("CHEMCHAT_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""


"""用户配置的读写（保存在 %APPDATA%\\ChemChat\\config.json），含本地服务地址判定与 Windows DPAPI 密钥保护。"""
from __future__ import annotations
import base64
import ctypes
from ctypes import wintypes
import ipaddress
import json
import os
import pathlib
import sys
import urllib.parse

CONFIG_SCHEMA_VERSION = 1
PUBCHEM_CACHE_ENV = "CHEMCHAT_PUBCHEM_CACHE"


def config_path() -> pathlib.Path:
    base = os.environ.get("APPDATA") or str(pathlib.Path.home())
    return pathlib.Path(base) / "ChemChat" / "config.json"


def pubchem_cache_path() -> pathlib.Path:
    """返回 PubChem 本地解析缓存文件路径（支持环境变量覆盖，默认 %APPDATA%\\ChemChat\\pubchem_cache.json）。"""
    override = (os.environ.get(PUBCHEM_CACHE_ENV) or "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    base = os.environ.get("APPDATA") or str(pathlib.Path.home())
    return pathlib.Path(base) / "ChemChat" / "pubchem_cache.json"


def _protect_secret(value: str) -> str:
    """在 Windows 上使用当前用户 DPAPI 加密敏感凭据；非 Windows 或异常时退回原值。"""
    if not value or value.startswith("dpapi:") or sys.platform != "win32":
        return value
    try:
        class _Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

        raw = value.encode("utf-8")
        buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        in_blob = _Blob(len(raw), buf)
        out_blob = _Blob()
        if not ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return value
        try:
            enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return "dpapi:" + base64.b64encode(enc).decode("ascii")
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)
    except Exception:                                                # noqa: BLE001
        return value


def _unprotect_secret(value: str) -> str:
    """在 Windows 上解密 dpapi: 前缀的凭据；非加密串或非 Windows 原样返回。"""
    if not value or not value.startswith("dpapi:") or sys.platform != "win32":
        return value
    try:
        class _Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

        enc = base64.b64decode(value[6:].encode("ascii"))
        buf = (ctypes.c_ubyte * len(enc)).from_buffer_copy(enc)
        in_blob = _Blob(len(enc), buf)
        out_blob = _Blob()
        if not ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return ""
        try:
            dec = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return dec.decode("utf-8")
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)
    except Exception:                                                # noqa: BLE001
        return ""


def load_config() -> dict:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("api_key"), str):
            data["api_key"] = _unprotect_secret(data["api_key"])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    out = dict(cfg)
    out.setdefault("schema_version", CONFIG_SCHEMA_VERSION)
    if isinstance(out.get("api_key"), str) and out["api_key"]:
        out["api_key"] = _protect_secret(out["api_key"])
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def default_out_dir() -> str:
    docs = pathlib.Path.home() / "Documents"
    return str((docs if docs.exists() else pathlib.Path.home()) / "ChemChat")


def get_api_base(cfg: dict) -> str:
    """获取 API 基础地址（支持配置项、环境变量，默认空字符串表示 DeepSeek 官方地址）。"""
    return cfg.get("api_base") or os.environ.get("CHEMCHAT_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""


def is_local_url(url: str | None) -> bool:
    """精确判断给定 API URL 是否指向本机/局域网私有服务（支持 localhost / .local / 私有 IP）。"""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


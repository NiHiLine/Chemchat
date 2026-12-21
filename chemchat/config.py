"""用户配置的读写（保存在 %APPDATA%\\ChemChat\\config.json），含多 Profile 管理、全局保密出网网关与 Windows DPAPI 密钥保护。"""
from __future__ import annotations
import base64
import contextlib
import copy
import ctypes
from ctypes import wintypes
import ipaddress
import json
import os
import pathlib
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

_STDLIB_URLOPEN = urllib.request.urlopen

CONFIG_SCHEMA_VERSION = 2
PUBCHEM_CACHE_ENV = "CHEMCHAT_PUBCHEM_CACHE"
CONFIDENTIAL_MODE_ENV = "CHEMCHAT_CONFIDENTIAL_MODE"

DEFAULT_PROFILE_CLOUD = "云端模型"
DEFAULT_PROFILE_LOCAL = "本地模型（保密）"
_LEGACY_PROFILE_RENAMES: dict[str, str] = {
    "云端主力": DEFAULT_PROFILE_CLOUD,
    "本地保密": DEFAULT_PROFILE_LOCAL,
}
PROFILE_FIELDS = (
    "api_key",
    "api_base",
    "model",
    "style",
    "native_labels",
    "compact_rows",
    "confidential_mode",
)
DEFAULT_PROFILES: dict[str, dict] = {
    DEFAULT_PROFILE_CLOUD: {
        "api_base": "",
        "model": "deepseek-chat",
        "style": "ACS 1996",
        "native_labels": True,
        "compact_rows": False,
        "confidential_mode": False,
    },
    DEFAULT_PROFILE_LOCAL: {
        "api_base": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5-coder:latest",
        "style": "ACS 1996",
        "native_labels": True,
        "compact_rows": False,
        "confidential_mode": True,
    },
}

_CONFIDENTIAL_LOCK = threading.Lock()
_CONFIDENTIAL_OVERRIDE: bool | None = None


class ConfidentialModeError(RuntimeError):
    """保密离线模式下拦截公网出流时抛出的异常。"""


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def set_confidential_mode(enabled: bool | None) -> None:
    """设置进程级保密模式覆盖开关（传入 None 清除覆盖）。"""
    global _CONFIDENTIAL_OVERRIDE
    with _CONFIDENTIAL_LOCK:
        _CONFIDENTIAL_OVERRIDE = None if enabled is None else bool(enabled)


@contextlib.contextmanager
def confidential_scope(enabled: bool | None):
    """临时切换当前进程保密模式，退出作用域后恢复原值。"""
    global _CONFIDENTIAL_OVERRIDE
    with _CONFIDENTIAL_LOCK:
        prev = _CONFIDENTIAL_OVERRIDE
        _CONFIDENTIAL_OVERRIDE = None if enabled is None else bool(enabled)
    try:
        yield
    finally:
        with _CONFIDENTIAL_LOCK:
            _CONFIDENTIAL_OVERRIDE = prev


def is_confidential_mode(cfg: dict | None = None) -> bool:
    """判断当前是否处于保密离线模式（环境变量 > cfg 显式配置 > 进程级作用域）。"""
    env_val = _parse_bool_env(CONFIDENTIAL_MODE_ENV)
    if env_val is not None:
        return env_val
    if isinstance(cfg, dict):
        if "confidential_mode" in cfg:
            return bool(cfg["confidential_mode"])
        profiles = cfg.get("profiles")
        active = cfg.get("active_profile")
        if isinstance(profiles, dict) and isinstance(active, str):
            prof = profiles.get(active)
            if isinstance(prof, dict) and "confidential_mode" in prof:
                return bool(prof["confidential_mode"])
    with _CONFIDENTIAL_LOCK:
        if _CONFIDENTIAL_OVERRIDE is not None:
            return bool(_CONFIDENTIAL_OVERRIDE)
    return False


def is_outbound_allowed(
    url: str | None,
    *,
    confidential: bool | None = None,
    cfg: dict | None = None,
) -> bool:
    """校验给定目标 URL 在当前保密策略下是否允许访问。"""
    active = is_confidential_mode(cfg) if confidential is None else bool(confidential)
    if not active:
        return True
    return is_local_url(url)


def assert_outbound_allowed(
    url: str | None,
    *,
    service: str = "外部网络服务",
    confidential: bool | None = None,
    cfg: dict | None = None,
) -> None:
    """保密离线模式开启时硬阻断任何非本机/局域网出网请求。"""
    if is_outbound_allowed(url, confidential=confidential, cfg=cfg):
        return
    raw = (url or "").strip()
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"http://{raw}") if raw else None
    target = (parsed.netloc or parsed.hostname or raw) if parsed else raw
    target = target or "公网默认端点"
    raise ConfidentialModeError(
        f"保密离线模式已开启，已拦截对 {service}（{target}）的公网请求。"
        "请仅使用本机/局域网模型与本地词典缓存，或在设置中关闭保密模式。"
    )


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


def _default_profiles_copy() -> dict[str, dict]:
    return {k: dict(v) for k, v in DEFAULT_PROFILES.items()}


def migrate_config(data: dict) -> dict:
    """将 v1 或部分配置无损迁移为 schema_version=2 多 Profile 结构（不修改输入字典）。"""
    out = copy.deepcopy(data) if isinstance(data, dict) else {}
    raw_profiles = out.get("profiles")
    valid_profiles = (
        {k: dict(v) for k, v in raw_profiles.items() if isinstance(k, str) and k.strip() and isinstance(v, dict)}
        if isinstance(raw_profiles, dict)
        else {}
    )
    if not valid_profiles:
        profiles = _default_profiles_copy()
        active_name = (
            DEFAULT_PROFILE_LOCAL
            if (bool(out.get("confidential_mode")) or is_local_url(out.get("api_base")))
            else DEFAULT_PROFILE_CLOUD
        )
        for field in PROFILE_FIELDS:
            if field in out:
                profiles[active_name][field] = out[field]
        out["profiles"] = profiles
        out["active_profile"] = active_name
    else:
        remapped: dict[str, dict] = {}
        for k, v in valid_profiles.items():
            target_k = _LEGACY_PROFILE_RENAMES.get(k, k)
            if target_k in remapped and target_k != k:
                remapped[k] = v
            else:
                remapped[target_k] = v
        out["profiles"] = remapped
        active_name = out.get("active_profile")
        if isinstance(active_name, str):
            mapped_active = _LEGACY_PROFILE_RENAMES.get(active_name, active_name)
            if mapped_active in remapped:
                active_name = mapped_active
        if not isinstance(active_name, str) or active_name not in remapped:
            active_name = next(iter(remapped))
        out["active_profile"] = active_name
        active_prof = remapped[active_name]
        for field in PROFILE_FIELDS:
            if field not in out and field in active_prof:
                out[field] = active_prof[field]
    out["schema_version"] = CONFIG_SCHEMA_VERSION
    return out


def list_profiles(cfg: dict) -> list[str]:
    """返回配置中可用的 Profile 名称列表。"""
    if isinstance(cfg, dict) and isinstance(cfg.get("profiles"), dict) and cfg["profiles"]:
        return [k for k, v in cfg["profiles"].items() if isinstance(k, str) and isinstance(v, dict)]
    return list(DEFAULT_PROFILES.keys())


def get_active_profile_name(cfg: dict) -> str:
    """返回当前激活的 Profile 名称。"""
    if isinstance(cfg, dict):
        active = cfg.get("active_profile")
        profiles = cfg.get("profiles")
        if isinstance(active, str) and isinstance(profiles, dict) and active in profiles:
            return active
        if isinstance(profiles, dict) and profiles:
            return next(iter(profiles))
        if bool(cfg.get("confidential_mode")) or is_local_url(cfg.get("api_base")):
            return DEFAULT_PROFILE_LOCAL
    return DEFAULT_PROFILE_CLOUD


def get_profile(cfg: dict, name: str | None = None) -> dict:
    """读取指定 Profile（缺省为当前激活 Profile）的参数字典副本。"""
    migrated = migrate_config(cfg)
    target = name if (isinstance(name, str) and name in migrated["profiles"]) else migrated["active_profile"]
    return dict(migrated["profiles"][target])


def switch_profile(cfg: dict, name: str) -> dict:
    """切换到指定 Profile 并将该 Profile 参数同步到顶层键（不修改输入字典）。"""
    out = migrate_config(cfg)
    if name not in out["profiles"]:
        raise KeyError(f"未知配置 Profile: {name!r}")
    out["active_profile"] = name
    prof = out["profiles"][name]
    for field in PROFILE_FIELDS:
        if field == "api_key":
            val = prof.get("api_key", "")
            if isinstance(val, str) and val:
                out["api_key"] = val
            else:
                out.pop("api_key", None)
        elif field == "api_base":
            val = prof.get("api_base", "")
            if isinstance(val, str) and val:
                out["api_base"] = val
            else:
                out["api_base"] = ""
        elif field in prof:
            out[field] = prof[field]
    return out


def upsert_profile(cfg: dict, name: str, profile_data: dict, *, activate: bool = False) -> dict:
    """新增或更新一个 Profile；可选立即激活。"""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Profile 名称不能为空")
    out = migrate_config(cfg)
    base = dict(out["profiles"].get(clean_name) or {})
    for k, v in (profile_data or {}).items():
        if k in PROFILE_FIELDS:
            base[k] = v
    out["profiles"][clean_name] = base
    if activate or clean_name == out.get("active_profile"):
        out = switch_profile(out, clean_name)
    return out


def delete_profile(cfg: dict, name: str) -> dict:
    """删除指定 Profile；禁止删除最后一个可用 Profile。"""
    out = migrate_config(cfg)
    if name not in out["profiles"]:
        raise KeyError(f"未知配置 Profile: {name!r}")
    if len(out["profiles"]) <= 1:
        raise ValueError("至少需要保留一个配置 Profile")
    del out["profiles"][name]
    if out.get("active_profile") == name:
        out = switch_profile(out, next(iter(out["profiles"])))
    return out


def load_config() -> dict:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        if isinstance(data.get("api_key"), str):
            data["api_key"] = _unprotect_secret(data["api_key"])
        profiles = data.get("profiles")
        if isinstance(profiles, dict):
            for prof in profiles.values():
                if isinstance(prof, dict) and isinstance(prof.get("api_key"), str):
                    prof["api_key"] = _unprotect_secret(prof["api_key"])
        return migrate_config(data)
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    out = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}
    out["schema_version"] = CONFIG_SCHEMA_VERSION
    if isinstance(out.get("api_key"), str) and out["api_key"]:
        out["api_key"] = _protect_secret(out["api_key"])
    profiles = out.get("profiles")
    if isinstance(profiles, dict):
        for prof in profiles.values():
            if isinstance(prof, dict) and isinstance(prof.get("api_key"), str) and prof["api_key"]:
                prof["api_key"] = _protect_secret(prof["api_key"])
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def default_out_dir() -> str:
    docs = pathlib.Path.home() / "Documents"
    return str((docs if docs.exists() else pathlib.Path.home()) / "ChemChat")


def get_api_base(cfg: dict) -> str:
    """获取 API 基础地址（支持配置项、环境变量，默认空字符串表示 DeepSeek 官方地址）。"""
    return cfg.get("api_base") or os.environ.get("CHEMCHAT_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""


GOOGLE_AI_STUDIO_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def is_google_ai_studio_url(url: str | None) -> bool:
    """是否为 Google AI Studio（Gemini API）的 OpenAI 兼容地址。"""
    return "generativelanguage.googleapis.com" in (url or "").strip().lower()


def env_api_key(api_base: str | None = "") -> str:
    """按服务商读取环境变量中的 API Key（Google AI Studio 用 GEMINI_API_KEY / GOOGLE_API_KEY，其余用 DEEPSEEK_API_KEY）。"""
    if is_google_ai_studio_url(api_base):
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return os.environ.get("DEEPSEEK_API_KEY", "")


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


def _localhost_to_ipv4(url: str) -> str | None:
    """将 localhost URL 转为 IPv4 127.0.0.1（规避禁用 IPv6 时 ::1 连接拒绝或超时）。"""
    parsed = urllib.parse.urlparse(url)
    if (parsed.hostname or "").strip().lower() != "localhost":
        return None
    port = f":{parsed.port}" if parsed.port else ""
    userinfo = ""
    if parsed.username:
        userinfo = parsed.username
        if parsed.password:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    return urllib.parse.urlunparse(parsed._replace(netloc=f"{userinfo}127.0.0.1{port}"))


def _clone_request_with_url(req_or_url, new_url: str):
    if isinstance(req_or_url, urllib.request.Request):
        return urllib.request.Request(
            new_url,
            data=req_or_url.data,
            headers=dict(req_or_url.header_items()),
            method=req_or_url.get_method(),
        )
    return new_url


def open_url(req_or_url, *, timeout: float, bypass_proxy: bool | None = None):
    """统一 HTTP 打开器：本机/局域网地址默认绕过系统代理，并在 localhost 失败时回退 127.0.0.1。"""
    url_str = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
    should_bypass = is_local_url(url_str) if bypass_proxy is None else bool(bypass_proxy)

    if urllib.request.urlopen is not _STDLIB_URLOPEN:
        return urllib.request.urlopen(req_or_url, timeout=timeout)

    if not should_bypass:
        return urllib.request.urlopen(req_or_url, timeout=timeout)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        return opener.open(req_or_url, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        ipv4_url = _localhost_to_ipv4(url_str)
        if not ipv4_url:
            raise
        return opener.open(_clone_request_with_url(req_or_url, ipv4_url), timeout=timeout)


def is_connection_refused_error(err: BaseException) -> bool:
    """判断异常是否为目标端口未监听导致的连接被拒绝（WinError 10061 / ECONNREFUSED）。"""
    cur: BaseException | None = err
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if getattr(cur, "errno", None) in (10061, 111, 61):
            return True
        msg = str(cur).lower()
        if "10061" in msg or "积极拒绝" in msg or "connection refused" in msg:
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            cur = reason
            continue
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False



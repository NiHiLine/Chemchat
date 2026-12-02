"""PubChem PUG REST 查询（仅标准库）：线程安全的持久化缓存 + 限速 + 并行批量查询。

PubChem 要求每个 IP 每秒不超过 5 次请求，所以请求的"起始时刻"全局限速（_MIN_INTERVAL），
并行只是让多个请求同时在途，而不是同时发出。"""
from __future__ import annotations

import json
import os
import pathlib
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import config

CACHE_SCHEMA_VERSION = 1
DEFAULT_CACHE_TTL = 30 * 24 * 3600  # 30 天（秒）；None 或 <= 0 表示永不过期
_LEGACY_CACHE_FILE = pathlib.Path.home() / ".chemdraw_agent_pubchem_cache.json"
_DEFAULT_CACHE_FILE = config.pubchem_cache_path()
CACHE_FILE = _DEFAULT_CACHE_FILE

_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/{}/JSON"
_MIN_INTERVAL = 0.22            # 相邻两次请求起始时刻的最小间隔（秒）
_LOCK = threading.Lock()        # 保护缓存的读-改-写与统计计数
_RATE_LOCK = threading.Lock()
_last_start = 0.0
_MEM: dict[str, dict] | None = None
_MEM_PATH: pathlib.Path | None = None
_STATS = {"hits": 0, "misses": 0, "expired_hits": 0}


def cache_path() -> pathlib.Path:
    """解析当前生效的 PubChem 持久化缓存路径。

    若调用方显式覆写了模块级 CACHE_FILE（常见于测试 monkeypatch），优先尊重；
    否则动态读取 config.pubchem_cache_path()（支持 APPDATA / CHEMCHAT_PUBCHEM_CACHE 覆写）。
    """
    current = pathlib.Path(CACHE_FILE)
    if current != _DEFAULT_CACHE_FILE:
        return current
    return config.pubchem_cache_path()


def _parse_cache_payload(raw_text: str) -> dict[str, dict]:
    try:
        raw = json.loads(raw_text)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    if "schema_version" in raw and isinstance(raw.get("entries"), dict):
        src = raw["entries"]
    else:
        src = raw
    return {str(k): dict(v) for k, v in src.items() if isinstance(k, str) and isinstance(v, dict)}


def _cache_locked(path: pathlib.Path) -> dict[str, dict]:
    """须在持有 _LOCK 时调用。按路径变化懒加载磁盘缓存，并透明兼容旧版扁平缓存。"""
    global _MEM, _MEM_PATH
    if _MEM is None or _MEM_PATH != path:
        entries: dict[str, dict] = {}
        if path.exists():
            try:
                entries = _parse_cache_payload(path.read_text(encoding="utf-8"))
            except Exception:
                entries = {}
        elif (
            path == config.pubchem_cache_path()
            and not (os.environ.get(config.PUBCHEM_CACHE_ENV) or "").strip()
            and pathlib.Path(CACHE_FILE) == _DEFAULT_CACHE_FILE
            and _LEGACY_CACHE_FILE.exists()
        ):
            try:
                entries = _parse_cache_payload(_LEGACY_CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                entries = {}
        _MEM = entries
        _MEM_PATH = path
    return _MEM


def _cache() -> dict[str, dict]:
    """须在持有 _LOCK 时调用。"""
    return _cache_locked(cache_path())


def _persist_locked(path: pathlib.Path, entries: dict[str, dict]) -> None:
    """须在持有 _LOCK 时调用。原子写盘，自动创建父目录。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": CACHE_SCHEMA_VERSION, "entries": entries}
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _remember(key: str, value: dict) -> None:
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        c[key] = dict(value)
        _persist_locked(path, c)


def _normalize_cache_key(key: str, *, kind: str = "name") -> str:
    raw = (key or "").strip()
    if raw.startswith("smi_name:"):
        return "smi_name:" + raw[9:].strip()
    if kind == "smiles":
        return f"smi_name:{raw}"
    return raw.lower()


def is_entry_expired(
    entry: dict,
    *,
    now: float | None = None,
    default_ttl: float | None = DEFAULT_CACHE_TTL,
) -> bool:
    """判断单条缓存记录是否已过 TTL；无时间戳的旧版兼容条目视为未过期。"""
    if not isinstance(entry, dict):
        return True
    ts = entry.get("ts")
    if ts is None:
        return False
    ttl = entry["ttl"] if "ttl" in entry else default_ttl
    if ttl is None:
        return False
    try:
        ttl_val = float(ttl)
        if ttl_val <= 0:
            return False
        cur = time.time() if now is None else float(now)
        return (cur - float(ts)) > ttl_val
    except (TypeError, ValueError):
        return True


def get_cached(
    key: str,
    *,
    kind: str = "name",
    ttl: float | None = DEFAULT_CACHE_TTL,
    now: float | None = None,
) -> dict | None:
    """读取并校验单条缓存；若已过期则自动淘汰并落盘。"""
    norm = _normalize_cache_key(key, kind=kind)
    if not norm or norm == "smi_name:":
        return None
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        entry = c.get(norm)
        if entry is None:
            return None
        if is_entry_expired(entry, now=now, default_ttl=ttl):
            del c[norm]
            _persist_locked(path, c)
            _STATS["expired_hits"] += 1
            return None
        _STATS["hits"] += 1
        return dict(entry)


def invalidate_cache(key: str, *, kind: str = "name") -> bool:
    """使指定名称或 SMILES 的缓存条目失效；命中并删除返回 True。"""
    norm = _normalize_cache_key(key, kind=kind)
    if not norm or norm == "smi_name:":
        return False
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        if norm not in c:
            return False
        del c[norm]
        _persist_locked(path, c)
        return True


def prune_expired_cache(
    *,
    ttl: float | None = DEFAULT_CACHE_TTL,
    now: float | None = None,
) -> int:
    """清理所有已过期条目并持久化，返回清理条数。"""
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        expired_keys = [k for k, v in c.items() if is_entry_expired(v, now=now, default_ttl=ttl)]
        if not expired_keys:
            return 0
        for k in expired_keys:
            del c[k]
        _persist_locked(path, c)
        return len(expired_keys)


def clear_cache(*, reset_stats: bool = False) -> int:
    """清空内存与磁盘缓存（写入空 schema 结构，不删除文件），返回清除条目数。"""
    global _MEM, _MEM_PATH
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        count = len(c)
        _MEM = {}
        _MEM_PATH = path
        _persist_locked(path, _MEM)
        if reset_stats:
            _STATS["hits"] = 0
            _STATS["misses"] = 0
            _STATS["expired_hits"] = 0
        return count


def reload_cache() -> dict[str, dict]:
    """强制丢弃内存副本并从磁盘重新加载缓存。"""
    global _MEM, _MEM_PATH
    with _LOCK:
        _MEM = None
        _MEM_PATH = None
        path = cache_path()
        c = _cache_locked(path)
        return {k: dict(v) for k, v in c.items()}


def cache_stats(
    *,
    ttl: float | None = DEFAULT_CACHE_TTL,
    now: float | None = None,
) -> dict:
    """返回缓存路径、条目数及命中/过期统计信息。"""
    with _LOCK:
        path = cache_path()
        c = _cache_locked(path)
        total = len(c)
        expired = sum(1 for v in c.values() if is_entry_expired(v, now=now, default_ttl=ttl))
        return {
            "path": str(path),
            "schema_version": CACHE_SCHEMA_VERSION,
            "exists": path.exists(),
            "total": total,
            "active": total - expired,
            "expired": expired,
            "hits": _STATS["hits"],
            "misses": _STATS["misses"],
            "expired_hits": _STATS["expired_hits"],
        }


def _throttle() -> None:
    global _last_start
    with _RATE_LOCK:
        wait = _last_start + _MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_start = time.monotonic()


def fetch_smiles(
    name: str,
    timeout: float = 15.0,
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
    ttl: float | None = DEFAULT_CACHE_TTL,
):
    """返回 (smiles, cid)，结果带立体信息。失败抛 RuntimeError（中文信息）。"""
    key = name.strip().lower()
    if use_cache and not force_refresh:
        hit = get_cached(key, kind="name", ttl=ttl)
        if hit and hit.get("smiles"):
            return hit["smiles"], hit.get("cid")
    config.assert_outbound_allowed(_BASE.format("check", "SMILES"), service="PubChem")
    with _LOCK:
        _STATS["misses"] += 1
    last = None
    for prop in ("SMILES", "IsomericSMILES"):                # PubChem 近年改了属性名，两个都试
        url = _BASE.format(urllib.parse.quote(name), prop)
        for attempt in range(2):
            try:
                _throttle()
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    data = json.load(r)
                p = data["PropertyTable"]["Properties"][0]
                smi = p.get("SMILES") or p.get("IsomericSMILES")
                if smi:
                    if use_cache:
                        _remember(
                            key,
                            {"smiles": smi, "cid": p.get("CID"), "ts": time.time(), "ttl": ttl},
                        )
                    return smi, p.get("CID")
                last = RuntimeError("返回内容里没有 SMILES")
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise RuntimeError(f"PubChem 中找不到 {name!r}")
                if e.code in (429, 503) and attempt == 0:   # 被限流：等一下重试一次
                    time.sleep(1.0)
                    continue
                last = e                                    # 400 等：换下一个属性名
                break
            except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as e:
                raise RuntimeError(f"PubChem 查询 {name!r} 失败（网络问题：{e}）")
            except (KeyError, IndexError, ValueError) as e:
                last = e
                break
    raise RuntimeError(f"PubChem 查询 {name!r} 失败：{last}")


def fetch_many(
    names,
    max_workers: int = 4,
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
    ttl: float | None = DEFAULT_CACHE_TTL,
) -> dict:
    """并行查询一批名称。返回 {名称小写: (smiles, cid) 或 Exception}；单个失败不影响其他。
    同名（忽略大小写）只查一次。"""
    keys = {}
    for n in names:
        if n and n.strip():
            keys.setdefault(n.strip().lower(), n.strip())
    if not keys:
        return {}

    def one(item):
        k, n = item
        try:
            return k, fetch_smiles(n, use_cache=use_cache, force_refresh=force_refresh, ttl=ttl)
        except Exception as e:
            return k, e
    with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as ex:
        return dict(ex.map(one, keys.items()))


def fetch_name_by_smiles(
    smiles: str,
    timeout: float = 10.0,
    *,
    use_cache: bool = True,
    force_refresh: bool = False,
    ttl: float | None = DEFAULT_CACHE_TTL,
) -> str | None:
    """根据 SMILES 反查 PubChem 常见名称（Title/IUPACName），失败返回 None。"""
    smi = (smiles or "").strip()
    if not smi:
        return None
    key = f"smi_name:{smi}"
    if use_cache and not force_refresh:
        hit = get_cached(key, kind="smiles", ttl=ttl)
        if isinstance(hit, dict) and "name" in hit:
            return hit["name"] or None
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title,IUPACName/JSON"
    config.assert_outbound_allowed(url, service="PubChem")
    with _LOCK:
        _STATS["misses"] += 1
    body = urllib.parse.urlencode({"smiles": smi}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        _throttle()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
        props = (data.get("PropertyTable") or {}).get("Properties") or []
        if props:
            title = (props[0].get("Title") or props[0].get("IUPACName") or "").strip()
            if title:
                if use_cache:
                    _remember(key, {"name": title, "ts": time.time(), "ttl": ttl})
                return title
    except Exception:
        pass
    return None

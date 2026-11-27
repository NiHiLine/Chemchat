"""PubChem PUG REST 查询（仅标准库）：线程安全的本地缓存 + 限速 + 并行批量查询。

PubChem 要求每个 IP 每秒不超过 5 次请求，所以请求的"起始时刻"全局限速（_MIN_INTERVAL），
并行只是让多个请求同时在途，而不是同时发出。"""
import json
import pathlib
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CACHE_FILE = pathlib.Path.home() / ".chemdraw_agent_pubchem_cache.json"
_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/{}/JSON"
_MIN_INTERVAL = 0.22            # 相邻两次请求起始时刻的最小间隔（秒）
_LOCK = threading.Lock()        # 保护缓存的读-改-写
_RATE_LOCK = threading.Lock()
_last_start = 0.0
_MEM = None                     # 内存缓存（首次使用时从文件载入）


def _cache() -> dict:           # 须在持有 _LOCK 时调用
    global _MEM
    if _MEM is None:
        try:
            _MEM = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            _MEM = {}
    return _MEM


def _remember(key: str, value: dict) -> None:
    with _LOCK:
        c = _cache()
        c[key] = value
        try:
            tmp = CACHE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(CACHE_FILE)                 # 原子替换，避免写到一半被读到
        except OSError:
            pass


def _throttle() -> None:
    global _last_start
    with _RATE_LOCK:
        wait = _last_start + _MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_start = time.monotonic()


def fetch_smiles(name: str, timeout: float = 15.0):
    """返回 (smiles, cid)，结果带立体信息。失败抛 RuntimeError（中文信息）。"""
    key = name.strip().lower()
    with _LOCK:
        hit = _cache().get(key)
    if hit:
        return hit["smiles"], hit["cid"]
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
                    _remember(key, {"smiles": smi, "cid": p.get("CID")})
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


def fetch_many(names, max_workers: int = 4) -> dict:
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
            return k, fetch_smiles(n)
        except Exception as e:
            return k, e
    with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as ex:
        return dict(ex.map(one, keys.items()))


def fetch_name_by_smiles(smiles: str, timeout: float = 10.0) -> str | None:
    """根据 SMILES 反查 PubChem 常见名称（Title/IUPACName），失败返回 None。"""
    smi = (smiles or "").strip()
    if not smi:
        return None
    key = f"smi_name:{smi}"
    with _LOCK:
        hit = _cache().get(key)
    if isinstance(hit, dict) and "name" in hit:
        return hit["name"] or None
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title,IUPACName/JSON"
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
                _remember(key, {"name": title})
                return title
    except Exception:
        pass
    return None

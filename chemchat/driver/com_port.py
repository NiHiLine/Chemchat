"""ChemDraw COM 适配器（Windows + pywin32）。

这是整个系统里唯一直接碰 ChemDraw 的一层，很薄。以下做法来自 live-chemdraw-mcp 的 AGENTS.md
（别人在 ChemDraw 26 / Windows 11 上逐条验证过的事实；这里只借鉴事实，代码是自己写的）：

  · 插入走 `Objects.Data` 这个带参数的属性，用原始 Invoke(PROPERTYPUT, mime, payload)；
    传了错误的 MIME 类型会"成功"返回但什么也不插入——所以每次插入后必须核对原子数；
  · 每次 Data 插入产生一个 Group，它就是可寻址的"结构句柄"；
  · 只用文档级集合（doc.Atoms / doc.Groups）；在组作用域的 Atoms/Bonds 上调 .Item() 会让 ChemDraw 崩溃；
  · ActiveDocument 偶尔返回 None，所以按名字跟踪工作文档，并重试；
  · 刚修改完立刻查询可能读到旧的计数，所以核对前先"安顿"一下再重读；
  · 坐标单位 pt，原点在左上，默认键长 14.4pt（与我们的约定一致）；
  · 撤销对 COM 发起的编辑无效 → 由 Session 在操作前备份。

!! 我在没有 ChemDraw 的环境里写的这层：行为用 tests/fakecom.py 的假 COM 对象测过，但真实 ChemDraw 上
   是否完全一致，需要你运行 `python -m chemchat.diagnose` 验证。"""
from __future__ import annotations
import os
import re
import time
import traceback
import xml.etree.ElementTree as ET

from ..cdxml_read import content_bounds, fragment_centroids
from ..log import get_logger
from ..model import Rect
from . import pngutil, winutil
from .payload import strip_xml_header
from .port import ChemDrawError, ChemDrawPort, InsertResult, NotAvailable
from .worker import BULK_TIMEOUT, DEFAULT_TIMEOUT, SLOW_TIMEOUT, ComWorker, WedgedError

_LOG = get_logger(__name__)

DISPATCH_PROPERTYGET = 2
DISPATCH_PROPERTYPUT = 4
PROGIDS = ("ChemDraw_x64.Application", "ChemDraw.Application")     # 优先 64 位，现代版本主流

# 4 类死代理 / RPC 断开 HRESULT（统一无符号 32 位比对）：
#   0x800706BA RPC_S_SERVER_UNAVAILABLE (-2147023174)
#   0x80010108 RPC_E_DISCONNECTED       (-2147417848)
#   0x800706BE RPC_S_CALL_FAILED        (-2147023170)
#   0x80010001 RPC_E_CALL_REJECTED      (-2147418111)
DEAD_PROXY_HRESULTS = frozenset({0x800706BA, 0x80010108, 0x800706BE, 0x80010001})

_HEX_HRESULT_RE = re.compile(r"0x([0-9a-fA-F]{8})\b")
_NEG_HRESULT_RE = re.compile(r"(?<!\d)(-\d{9,10})\b")

_UTF8_TEXT_MIMES = frozenset({
    "text/xml",
    "chemical/x-cdxml",
    "chemical/x-mdl-molfile",
    "chemical/x-daylight-smiles",
    "chemical/x-smiles",
    "text/plain",
})
_BULK_PAYLOAD_THRESHOLD = 200_000


def _extract_hresult(exc: BaseException | None) -> int | None:
    """从 pywintypes.com_error / OSError / 嵌套异常中提取无符号 32 位 HRESULT。"""
    if exc is None:
        return None
    hr = getattr(exc, "hresult", None)
    if isinstance(hr, int) and not isinstance(hr, bool):
        return hr & 0xFFFFFFFF
    args = getattr(exc, "args", ()) or ()
    if args:
        a0 = args[0]
        if isinstance(a0, int) and not isinstance(a0, bool) and (a0 < 0 or a0 >= 0x80000000):
            u0 = a0 & 0xFFFFFFFF
            # DISP_E_EXCEPTION (0x80020009) 可能在 excepinfo[5] 中携带深层 scode
            if u0 == 0x80020009 and len(args) >= 3 and isinstance(args[2], tuple) and len(args[2]) >= 6:
                scode = args[2][5]
                if isinstance(scode, int) and not isinstance(scode, bool) and scode != 0:
                    return scode & 0xFFFFFFFF
            return u0
    msg = str(exc)
    m_hex = _HEX_HRESULT_RE.search(msg)
    if m_hex:
        return int(m_hex.group(1), 16) & 0xFFFFFFFF
    for m_neg in _NEG_HRESULT_RE.finditer(msg):
        val = int(m_neg.group(1))
        if -0x80000000 <= val < 0:
            return val & 0xFFFFFFFF
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return _extract_hresult(cause)
    return None


def _is_dead_proxy_error(exc: BaseException | None) -> bool:
    hr = _extract_hresult(exc)
    return hr in DEAD_PROXY_HRESULTS if hr is not None else False


def _clsid_of(progid: str) -> str | None:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, f"{progid}\\CLSID") as k:
            return winreg.QueryValue(k, None)
    except Exception:                                                # noqa: BLE001
        return None


def default_app_factory():
    try:
        import win32com.client as wc
        import pythoncom
    except ImportError:
        raise NotAvailable("需要安装 pywin32：pip install pywin32（并且只能在 Windows 上使用）") from None
    attempts = []

    # 1. 优先从 Windows 运行对象表 (ROT) 接管正在运行的 ChemDraw
    # ChemDraw 手动从桌面启动时在 ROT 中注册为 !{CLSID}，GetActiveObject 偶尔抓不到，但枚举 ROT 一定能抓到
    clsids = set()
    for progid in PROGIDS:
        c = _clsid_of(progid)
        if c:
            clsids.add(c.upper())
    clsids.add("{C172F840-938F-4A55-A732-4A036E3FBF3D}")           # ChemDraw 64-bit 常见 CLSID

    try:
        rot = pythoncom.GetRunningObjectTable()
        for moniker in rot.EnumRunning():
            ctx = pythoncom.CreateBindCtx()
            name = moniker.GetDisplayName(ctx, None).upper()
            if any(c in name for c in clsids) or "CHEMDRAW" in name:
                unk = rot.GetObject(moniker)
                disp = unk.QueryInterface(pythoncom.IID_IDispatch)
                return wc.Dispatch(disp)
    except Exception as e:                                           # noqa: BLE001
        attempts.append(f"ROT: {type(e).__name__}: {e}")

    # 2. 尝试 GetActiveObject
    for progid in PROGIDS:
        try:
            return wc.GetActiveObject(progid)
        except Exception as e:                                       # noqa: BLE001
            attempts.append(f"GetActiveObject({progid}): {type(e).__name__}: {e}")

    # 3. 没有运行中的实例就启动新进程
    for progid in PROGIDS:
        try:
            return wc.Dispatch(progid)
        except Exception as e:                                       # noqa: BLE001
            attempts.append(f"Dispatch({progid}): {type(e).__name__}: {e}")
    details = "；".join(attempts)
    hint = ""
    if any("80080005" in a or "-2146959355" in a for a in attempts):
        hint = "（提示：错误 0x80080005 通常表示 ChemDraw 与当前命令行/控制台的管理员权限级别不一致，请尝试以相同权限运行或关闭 ChemDraw 后重试）"
    raise NotAvailable(f"连不上 ChemDraw（请确认已安装 ChemDraw 桌面版）：{details}{hint}")


def _com_init():
    try:
        import pythoncom
        pythoncom.CoInitialize()
    except ImportError:
        pass


def _dispid(obj, name: str):
    """pywin32 的 GetIDsOfNames 对单个名字返回一个整数（对多个名字才返回元组）。
    !! 这里曾经写成 `[0]`，真实 ChemDraw 上所有 Data 读写都因此失败——假 COM 对象返回的是列表，把这个错误假设掩盖了。"""
    ids = obj._oleobj_.GetIDsOfNames(name)
    return ids[0] if isinstance(ids, (tuple, list)) else ids


def data_put(objects, mime: str, payload: str | bytes, *, as_utf8_bytes: bool = True) -> None:
    dispid = _dispid(objects, "Data")
    if as_utf8_bytes and isinstance(payload, str) and (mime or "").strip().lower() in _UTF8_TEXT_MIMES:
        raw = payload.encode("utf-8")
        try:
            objects._oleobj_.Invoke(dispid, 0, DISPATCH_PROPERTYPUT, 0, mime, raw)
            return
        except Exception as e:                                       # noqa: BLE001
            if isinstance(e, WedgedError) or _is_dead_proxy_error(e):
                raise
            _LOG.debug("data_put UTF-8 bytes 回退为 str (mime=%s): %s", mime, e)
    objects._oleobj_.Invoke(dispid, 0, DISPATCH_PROPERTYPUT, 0, mime, payload)


def data_get(objects, mime: str):
    return objects._oleobj_.Invoke(_dispid(objects, "Data"), 0, DISPATCH_PROPERTYGET, 1, mime)


def _where(e: BaseException) -> str:
    """异常发生的位置（文件:行 函数），写进错误信息，方便远程排查。"""
    try:
        tb = traceback.extract_tb(e.__traceback__)
        mine = [f for f in tb if "chemchat" in f.filename.replace("\\", "/")]
        f = (mine or tb)[-1]
        return f"{os.path.basename(f.filename)}:{f.lineno} {f.name}"
    except Exception:                                                # noqa: BLE001
        return "位置未知"


def member_names(obj, limit: int = 400) -> list[str]:
    """COM 对象公开的成员名（只有名字，不含数据）。优先读类型库；读不到就用 dir()。"""
    try:
        ti = obj._oleobj_.GetTypeInfo()
        attr = ti.GetTypeAttr()
        names = set()
        for i in range(attr.cFuncs):
            n = ti.GetNames(ti.GetFuncDesc(i).memid)
            if n:
                names.add(n[0])
        for i in range(attr.cVars):
            n = ti.GetNames(ti.GetVarDesc(i).memid)
            if n:
                names.add(n[0])
        if names:
            return sorted(names)[:limit]
    except Exception:                                                # noqa: BLE001
        pass
    return sorted(n for n in dir(obj) if not n.startswith("_"))[:limit]


# WHATWG Windows-1252 扩展单字节反查表（涵盖 Latin-1 0x80..0xFF 及全部 cp1252 0x80..0x9F 可见符号）
_CP1252_EXT_ENCODE: dict[str, int] = {chr(i): i for i in range(256)}
for _b in range(0x80, 0xA0):
    try:
        _CP1252_EXT_ENCODE[bytes([_b]).decode("cp1252")] = _b
    except UnicodeDecodeError:
        pass

_CP1252_NON_ASCII_CHARS = "".join(sorted(ch for ch in _CP1252_EXT_ENCODE if ord(ch) >= 0x80))
_CP1252_NON_ASCII_RE = re.compile(f"[{re.escape(_CP1252_NON_ASCII_CHARS)}]{{2,}}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MOJIBAKE_HINT_RE = re.compile(
    r"[\u00c2\u00c3\u00ce\u00cf\u00e2-\u00ef\u00f0-\u00f4]"
    r"[\u0080-\u00bf\u20ac\u201a\u0192\u201e\u2026\u2020\u2021\u02c6\u2030\u0160"
    r"\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122"
    r"\u0161\u203a\u0153\u017e\u0178]"
)


def fix_mojibake(text: str) -> str:
    """安全修复 cp1252/latin1 误解码产生的 UTF-8 乱码（如 Ã©、âˆ’、æ°´æ\x9d¨é…¸），绝不误伤正常中文、希腊字母与真减号。"""
    if not text or text.isascii():
        return text
    if _CJK_RE.search(text) and not _MOJIBAKE_HINT_RE.search(text):
        return text

    def _fix_run(match: re.Match[str]) -> str:
        seg = match.group(0)
        try:
            raw = bytes(_CP1252_EXT_ENCODE[ch] for ch in seg)
            decoded = raw.decode("utf-8", "strict")
        except (KeyError, UnicodeDecodeError):
            return seg
        if len(decoded) >= len(seg):
            return seg
        # 2 字节组合仅放行 Latin-1 Supplement (0xC2..0xC3) 与希腊字母 (0xCE..0xCF)，保护 Å² / Å³ 等合法化学单位
        if len(raw) == 2 and raw[0] not in (0xC2, 0xC3, 0xCE, 0xCF):
            return seg
        if any(ord(c) < 0x20 or 0x80 <= ord(c) <= 0x9F for c in decoded):
            return seg
        return decoded

    return _CP1252_NON_ASCII_RE.sub(_fix_run, text)


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, memoryview):
        return fix_mojibake(v.tobytes().decode("utf-8", "replace"))
    if isinstance(v, (bytes, bytearray)):
        return fix_mojibake(bytes(v).decode("utf-8", "replace"))
    return fix_mojibake(str(v))


_DOC_SETTINGS_FLOAT_ATTRS = (
    "BondLength",
    "LineWidth",
    "BoldWidth",
    "BondSpacing",
    "HashSpacing",
    "MarginWidth",
    "ChainAngle",
    "LabelSize",
    "CaptionSize",
)
_DOC_SETTINGS_FONT_ATTRS = ("LabelFont", "CaptionFont")


def _coord_paste_ref_bond_length(clean_cdxml: str, doc_bl: float = 14.4) -> float | None:
    """估算含拉长键（如 ChemChat_Coord 配位模板或 Br—Br 均裂双原子）CDXML 的粘贴基准键长，规避 ChemDraw 23.1.1 缩回 14.4pt。"""
    if not clean_cdxml:
        return None
    try:
        import math
        import statistics
        root = ET.fromstring(strip_xml_header(clean_cdxml))
    except Exception:                                                # noqa: BLE001
        return None
    is_coord = "ChemChat_Coord" in clean_cdxml
    cov_lens: list[float] = []
    all_lens: list[float] = []
    has_labeled_bond = False
    has_dash_bond = False
    for frag in root.iter("fragment"):
        pos: dict[str, tuple[float, float]] = {}
        labeled_nids: set[str] = set()
        for n in frag.findall("n"):
            nid = n.get("id")
            parts = (n.get("p") or "").split()
            if nid and len(parts) >= 2:
                try:
                    pos[nid] = (float(parts[0]), float(parts[1]))
                except ValueError:
                    pass
                if n.get("Element") or n.get("NumHydrogens") or n.find("t") is not None:
                    labeled_nids.add(nid)
        for b in frag.findall("b"):
            is_dash = (b.get("Display") or "").strip().lower() == "dash"
            if is_dash:
                has_dash_bond = True
            bid_a = b.get("B") or ""
            bid_b = b.get("E") or ""
            pa = pos.get(bid_a)
            pb = pos.get(bid_b)
            if pa and pb:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if d > 0.1:
                    all_lens.append(d)
                    if not is_dash and (b.get("Order") or "1").strip().lower() != "dative":
                        cov_lens.append(d)
                    if bid_a in labeled_nids or bid_b in labeled_nids:
                        has_labeled_bond = True
    if not is_coord and not has_labeled_bond and not has_dash_bond:
        return None
    if not all_lens:
        return None
    base = float(doc_bl) if doc_bl and doc_bl > 0.5 else 14.4
    med = float(statistics.median(all_lens))
    if is_coord and cov_lens:
        med = max(med, float(statistics.median(cov_lens)))
    if med <= 1.08 * base:
        return None
    return min(48.0, max(base, med))


def _put_cdxml_preserving_coord_bonds(doc, mime: str, payload: str, clean_cdxml: str = "") -> None:
    """写入 CDXML；若含拉长键（配位模板长金属-配体键或 Br—Br 等扩展双原子键），粘贴瞬间临时匹配 doc.Settings.BondLength 并立即恢复。"""
    settings = getattr(doc, "Settings", None)
    orig_bl: float | None = None
    if settings is not None and clean_cdxml:
        try:
            cur_bl = float(getattr(settings, "BondLength", 0.0) or 0.0)
        except Exception:                                            # noqa: BLE001
            cur_bl = 0.0
        if cur_bl > 0.5:
            ref_bl = _coord_paste_ref_bond_length(clean_cdxml, cur_bl)
            if ref_bl is not None and ref_bl > cur_bl * 1.08:
                try:
                    settings.BondLength = ref_bl
                    orig_bl = cur_bl
                except Exception:                                    # noqa: BLE001
                    orig_bl = None
    try:
        data_put(doc.Objects, mime, payload)
    finally:
        if orig_bl is not None and settings is not None:
            try:
                settings.BondLength = orig_bl
            except Exception:                                        # noqa: BLE001
                pass


def _clear_doc_graphics(doc) -> dict:
    """安全清空 doc.Graphics（兼容 ChemDraw 26 .Clear() 与 ChemDraw 23.1.1 逐项 Delete 回退）。"""
    graphics = getattr(doc, "Graphics", None)
    if graphics is None:
        return {"has_graphics": False, "method": "none", "cleared": 0, "remaining": 0, "ok": True}
    try:
        before_cnt = int(getattr(graphics, "Count", 0) or 0)
    except Exception as e:                                           # noqa: BLE001
        if _is_dead_proxy_error(e):
            raise
        before_cnt = 0
    try:
        graphics.Clear()
        return {"has_graphics": True, "method": "clear", "cleared": before_cnt, "remaining": 0, "ok": True}
    except Exception as e:                                           # noqa: BLE001
        if _is_dead_proxy_error(e):
            raise
        if not isinstance(e, AttributeError) and _extract_hresult(e) != 0x80020003:
            raise
    cnt = int(getattr(graphics, "Count", 0) or 0)
    if cnt <= 0:
        return {"has_graphics": True, "method": "already_empty", "cleared": 0, "remaining": 0, "ok": True}
    for i in range(cnt, 0, -1):
        g = graphics.Item(i)
        for fn in (lambda x: x.Delete(), lambda x: x.Objects.Clear()):
            try:
                fn(g)
                break
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
    remaining = int(getattr(graphics, "Count", 0) or 0)
    return {
        "has_graphics": True,
        "method": "item_delete",
        "cleared": max(0, cnt - remaining),
        "remaining": remaining,
        "ok": remaining == 0,
    }


def _sync_doc_settings_from_cdxml(doc, clean_cdxml: str) -> None:
    """将 CDXML 根样式属性与字体名同步写入 ChemDraw doc.Settings，并在宽幅 poster 模式下切入连续海报画布。"""
    if not clean_cdxml:
        return
    try:
        root = ET.fromstring(strip_xml_header(clean_cdxml))
    except Exception:                                                # noqa: BLE001
        return

    settings = getattr(doc, "Settings", None)
    if settings is not None:
        for attr in _DOC_SETTINGS_FLOAT_ATTRS:
            raw = root.get(attr)
            if raw is None or not raw.strip():
                continue
            try:
                setattr(settings, attr, float(raw.strip()))
            except Exception:                                        # noqa: BLE001
                pass

        font_map: dict[str, str] = {}
        ft = root.find("fonttable")
        if ft is not None:
            for f_el in ft.findall("font"):
                fid = (f_el.get("id") or "").strip()
                fname = (f_el.get("name") or "").strip()
                if fid and fname:
                    font_map[fid] = fname

        for attr in _DOC_SETTINGS_FONT_ATTRS:
            raw = (root.get(attr) or "").strip()
            if not raw:
                continue
            fname = font_map.get(raw)
            if not fname and not raw.isdigit():
                fname = raw
            if not fname:
                continue
            try:
                setattr(settings, attr, fname)
            except Exception:                                        # noqa: BLE001
                pass

    page_el = root.find("page")
    ds = ((page_el.get("DrawingSpace") if page_el is not None else "") or "").strip().lower()
    if ds == "poster":
        try:
            import math
            cur_ds = int(getattr(doc, "DrawingSpace", 0) or 0)
            cur_wp = max(1, int(getattr(doc, "NumPagesWide", 1) or 1))
            cur_hp = max(1, int(getattr(doc, "NumPagesHigh", 1) or 1))
            cur_doc_w = float(getattr(doc, "Width", 540.0) or 540.0)
            cur_doc_h = float(getattr(doc, "Height", 720.0) or 720.0)
            cur_w = cur_doc_w / cur_wp if cur_wp > 0 else cur_doc_w
            cur_h = cur_doc_h / cur_hp if cur_hp > 0 else cur_doc_h
            bounds = content_bounds(clean_cdxml)
            content_right = bounds.right if bounds is not None else 0.0
            content_bottom = bounds.bottom if bounds is not None else 0.0
            target_w = cur_w if content_right <= cur_w + 0.5 else float(math.ceil(content_right + 72.0))
            target_h = cur_h if content_bottom <= cur_h + 0.5 else float(math.ceil(content_bottom + 72.0))
            if hasattr(doc, "DrawingSpace"):
                doc.DrawingSpace = 1
            if hasattr(doc, "Width"):
                base_w = cur_doc_w if cur_ds == 1 else cur_w
                doc.Width = max(base_w, target_w)
            if hasattr(doc, "Height"):
                base_h = cur_doc_h if cur_ds == 1 else cur_h
                doc.Height = max(base_h, target_h)
        except Exception:                                            # noqa: BLE001
            pass


def _snapshot_anchor(cdxml: str, *, use_fragments: bool = True) -> tuple[float, float] | None:
    if use_fragments:
        cents = fragment_centroids(cdxml)
        if cents:
            n = len(cents)
            return (sum(p[0] for p in cents) / n, sum(p[1] for p in cents) / n)
    b = content_bounds(cdxml)
    return (b.cx, b.cy) if b is not None else None


class ComPort(ChemDrawPort):
    def __init__(self, worker: ComWorker | None = None, app_factory=None, settle: float = 0.15, retries: int = 3):
        self._custom_worker = worker is not None
        self._hwnd: int | None = None
        self._pid: int | None = None
        self._w = worker or ComWorker(init=_com_init, nudge=lambda: winutil.send_escape(self._hwnd))
        self._factory = app_factory or default_app_factory
        self._settle, self._retries = settle, retries
        self._app = None
        self._doc_name: str | None = None

    # ------------------------------------------------------------ 内部
    def _effective_timeout(self, requested: float | None) -> float | None:
        if requested is None:
            return None
        w_timeout = getattr(self._w, "timeout", DEFAULT_TIMEOUT)
        if self._custom_worker and isinstance(w_timeout, (int, float)) and w_timeout < DEFAULT_TIMEOUT:
            return min(float(requested), float(w_timeout))
        return float(requested)

    @staticmethod
    def _payload_timeout(payload: str | bytes | None) -> float:
        if payload is not None and len(payload) >= _BULK_PAYLOAD_THRESHOLD:
            return BULK_TIMEOUT
        return SLOW_TIMEOUT

    def _clear_cached_refs(self) -> None:
        self._app = None
        self._doc_name = None
        self._hwnd = None
        self._pid = None

    def _capture_window_info(self, app) -> None:
        hwnd: int | None = None
        try:
            mw = getattr(app, "MainWindow", None)
            if mw is not None:
                cand = int(mw)
                if cand > 0:
                    hwnd = cand
        except Exception:                                            # noqa: BLE001
            hwnd = None
        if hwnd is None:
            hw = winutil.find_chemdraw_window()
            if hw:
                hwnd = int(hw[0])
        self._hwnd = hwnd
        self._pid = winutil.window_pid(hwnd) if hwnd else None

    def _probe_app_alive(self) -> bool:
        app = self._app
        if app is None:
            return False
        try:
            _ = bool(app.Visible)
            return True
        except AttributeError:
            return True                                              # 极简 mock 未定义 Visible 时不误判
        except Exception as e:                                       # noqa: BLE001
            return not _is_dead_proxy_error(e)

    def _reconnect_in_worker(self):
        self._clear_cached_refs()
        app = self._factory()
        try:
            app.Visible = True
        except Exception:                                            # noqa: BLE001
            pass
        self._app = app
        self._capture_window_info(app)
        return app

    def _run(
        self,
        fn,
        *,
        timeout: float | None = None,
        op: str = "",
        retry_dead_proxy: bool = False,
    ):
        eff_timeout = self._effective_timeout(timeout)

        def _wrapped():
            try:
                return fn()
            except (ChemDrawError, WedgedError):
                raise
            except Exception as e:                                   # noqa: BLE001
                if not _is_dead_proxy_error(e):
                    raise
                hr = _extract_hresult(e)
                hr_hex = f"0x{hr:08X}" if hr is not None else "unknown"
                _LOG.warning(
                    "ChemDraw COM 死代理错误 (%s, op=%s): %s",
                    hr_hex,
                    op or getattr(fn, "__name__", ""),
                    e,
                )
                alive = self._probe_app_alive()
                if not alive:
                    self._clear_cached_refs()
                if retry_dead_proxy:
                    if hr == 0x80010001 and alive and self._app is not None:
                        if self._settle > 0:
                            time.sleep(min(0.2, self._settle))
                        try:
                            return fn()
                        except Exception as e2:                      # noqa: BLE001
                            if not _is_dead_proxy_error(e2):
                                raise
                            alive = False
                    if not alive or self._app is None or hr in (0x800706BA, 0x80010108, 0x800706BE):
                        self._reconnect_in_worker()
                    try:
                        return fn()
                    except Exception as e3:                          # noqa: BLE001
                        if _is_dead_proxy_error(e3):
                            self._clear_cached_refs()
                            raise ChemDrawError(
                                f"ChemDraw 连接已断开（{hr_hex}），自动重连后仍失败，已重置连接，请重试。"
                                f"（{type(e3).__name__}: {e3}，{_where(e3)}）"
                            ) from e3
                        raise
                self._clear_cached_refs()
                raise ChemDrawError(
                    f"ChemDraw 连接已断开（{hr_hex}），已清理并重置失效连接，请重试当前操作。"
                    f"（{type(e).__name__}: {e}，{_where(e)}）"
                ) from e

        try:
            return self._w.call(_wrapped, timeout=eff_timeout, op=op)
        except (ChemDrawError, WedgedError):
            raise
        except Exception as e:                                       # noqa: BLE001  com_error 等
            raise ChemDrawError(f"ChemDraw 调用失败：{type(e).__name__}: {e}（{_where(e)}）") from e

    def _need_app(self):
        if self._app is None:
            raise ChemDrawError("尚未连接 ChemDraw")
        return self._app

    def _doc_by_name(self, name: str):
        docs = self._app.Documents
        for i in range(1, int(docs.Count) + 1):
            d = docs.Item(i)
            if d.Name == name:
                return d
        return None

    def _find_doc(self, *, activate: bool = True):
        app = self._need_app()
        if self._doc_name:
            d = self._doc_by_name(self._doc_name)
            if d is not None:
                return d
        doc = None
        for _ in range(self._retries + 1):                           # ActiveDocument 偶尔返回 None
            try:
                doc = app.ActiveDocument
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                doc = None
            if doc is not None:
                break
            time.sleep(self._settle)
        if doc is None:
            docs = app.Documents
            if int(docs.Count):
                doc = docs.Item(1)
            else:
                doc = docs.Add()
            if activate:
                try:
                    doc.Activate()
                except Exception as e:                               # noqa: BLE001
                    if _is_dead_proxy_error(e):
                        raise
                time.sleep(self._settle * 2)
        elif activate:
            try:
                doc.Activate()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
        return doc

    def _touch(self):
        try:
            self._need_app().Activate()
        except Exception as e:                                       # noqa: BLE001
            if _is_dead_proxy_error(e):
                raise

    # ------------------------------------------------------------ 接口
    def reset_connection(self, *, kill_process: bool = False) -> None:
        """同步清理失效缓存并重建干净 STA 线程（绝不在卡死旧线程里执行任何 COM 调用）。"""
        pid = self._pid
        if kill_process and pid:
            winutil.terminate_pid(pid)
        self._clear_cached_refs()
        self._w.reset()

    def fast_status(self) -> dict:
        """非阻塞状态快照（纯内存 + Win32 ctypes，严禁触碰 COM 或投递到工作线程）。"""
        pid = self._pid
        return {
            "connected": self._app is not None,
            "wedged": self._w.wedged,
            "current_op": self._w.current_op,
            "op_elapsed": round(self._w.op_elapsed, 3),
            "hwnd": self._hwnd,
            "pid": pid,
            "process_alive": winutil.is_pid_alive(pid) if pid else None,
            "doc_name": self._doc_name,
        }

    def attach(self) -> str:
        def f():
            app = self._factory()
            try:
                app.Visible = True
            except Exception:                                        # noqa: BLE001
                pass
            self._app = app
            self._capture_window_info(app)
            try:
                return f"{app.Name} {app.Version}".strip()
            except Exception:                                        # noqa: BLE001
                return "ChemDraw"
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="attach")

    def ensure_document(self) -> str:
        def f():
            doc = self._find_doc(activate=True)
            self._doc_name = str(doc.Name)
            return self._doc_name
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="ensure_document", retry_dead_proxy=True)

    def new_document(self) -> str:
        """在 STA 线程内新建独立空白文档并激活跟踪，确保绝不污染用户原有打开文档。"""
        def f():
            app = self._need_app()
            doc = app.Documents.Add()
            try:
                doc.Activate()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            if self._settle > 0:
                time.sleep(self._settle)
            self._doc_name = str(doc.Name)
            return self._doc_name
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="new_document", retry_dead_proxy=True)

    def close_document(self, *, save: bool = False) -> None:
        """在 STA 线程内安全关闭当前跟踪的文档（仅关闭 self._doc_name）并清空文档跟踪状态。"""
        def f():
            if self._app is None:
                self._doc_name = None
                return
            doc = self._doc_by_name(self._doc_name) if self._doc_name else None
            try:
                if doc is not None:
                    try:
                        doc.Close(bool(save))
                    except Exception as e1:                          # noqa: BLE001
                        if _is_dead_proxy_error(e1):
                            raise
                        try:
                            doc.Close()
                        except Exception as e2:                      # noqa: BLE001
                            if _is_dead_proxy_error(e2):
                                raise
                            _LOG.debug("close_document 忽略关闭异常: %s / %s", e1, e2)
            finally:
                self._doc_name = None
        self._run(f, timeout=DEFAULT_TIMEOUT, op="close_document")

    def export_png(self, path: str, *, dpi: int = 300, prefer_emf_300dpi: bool = False) -> dict:
        """在 STA 线程内按多级可靠通道将当前文档导出为校验通过的 PNG 文件。"""
        if not path or not str(path).strip():
            raise ChemDrawError("PNG 导出路径不能为空")
        abs_path = os.path.abspath(str(path).strip())
        parent_dir = os.path.dirname(abs_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        def f():
            doc = self._find_doc(activate=False)
            try:
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            res = pngutil.export_doc_png(
                doc,
                abs_path,
                dpi=dpi,
                prefer_emf_300dpi=prefer_emf_300dpi,
                data_get_fn=data_get,
                is_dead_proxy_fn=_is_dead_proxy_error,
            )
            updated_name = res.pop("doc_name", "")
            if updated_name:
                self._doc_name = updated_name
            if not res.get("ok"):
                raise ChemDrawError(f"无法导出 PNG（{res.get('error') or '所有通道均失败'}）")
            return res

        return self._run(f, timeout=SLOW_TIMEOUT, op="export_png", retry_dead_proxy=True)

    def export_cdxml(self) -> str:
        return self._run(
            lambda: _text(data_get(self._find_doc(activate=False).Objects, "text/xml")),
            timeout=SLOW_TIMEOUT,
            op="export_cdxml",
            retry_dead_proxy=True,
        )

    def _counts(self, doc):
        """(原子数, 组数)。优先用文档级集合；读不到时退回数导出 CDXML 里的 <n>（此时组数未知 = None）。"""
        try:
            return int(doc.Atoms.Count), int(doc.Groups.Count)
        except Exception as e:                                       # noqa: BLE001
            if _is_dead_proxy_error(e):
                raise
            xml = _text(data_get(doc.Objects, "text/xml"))
            return len(re.findall(r"<n\b", xml)), None

    def insert(self, payload: str, mime: str) -> InsertResult:
        def f():
            doc = self._find_doc(activate=True)
            a0, g0 = self._counts(doc)
            try:
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            clean = ""
            if (
                mime in ("text/xml", "chemical/x-cdxml")
                and isinstance(payload, str)
                and "<CDXML" in payload
            ):
                clean = strip_xml_header(payload)
                if (
                    a0 == 0
                    and (g0 is None or g0 == 0)
                    and clean
                    and "<CDXML" in clean
                ):
                    _sync_doc_settings_from_cdxml(doc, clean)
            _put_cdxml_preserving_coord_bonds(doc, mime, payload, clean)
            a1, g1 = a0, g0
            for _ in range(self._retries + 1):                       # 读到旧计数时多读几次，才下"静默失败"的结论
                a1, g1 = self._counts(doc)
                if a1 > a0 or (g0 is not None and g1 is not None and g1 > g0):
                    break
                time.sleep(self._settle)
                self._touch()
            added = (g1 - g0) if (g0 is not None and g1 is not None) else 0
            # 当插入产生多个组（例如 CDXML 的外层 group + 内层 fragment）时，
            # 优先选取新增组中外框面积最大的外层父组（读框异常或并列时回退 g0 + 1），
            # 防止子组排在父组前导致移动错组。
            target_group = (g0 + 1) if (added > 0 and g0 is not None) else None
            if added > 1 and g0 is not None and g1 is not None:
                best_idx = g0 + 1
                best_area = -1.0
                for idx in range(g0 + 1, g1 + 1):
                    try:
                        g = doc.Groups.Item(idx)
                        l, t, r, b = float(g.Left), float(g.Top), float(g.Right), float(g.Bottom)
                        area = abs(r - l) * abs(b - t)
                        if area > best_area + 1e-6:
                            best_area = area
                            best_idx = idx
                    except Exception as e:                           # noqa: BLE001
                        if _is_dead_proxy_error(e):
                            raise
                        best_idx = g0 + 1
                        break
                target_group = best_idx
            try:
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            return InsertResult(a1 - a0, added, target_group)
        return self._run(f, timeout=self._payload_timeout(payload), op="insert")

    def bounds_of(self, group_index: int) -> Rect | None:
        def f():
            g = self._find_doc(activate=False).Groups.Item(group_index)
            try:
                l, t, r, b = float(g.Left), float(g.Top), float(g.Right), float(g.Bottom)
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                return None
            return Rect(min(l, r), min(t, b), max(l, r), max(t, b))
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="bounds_of", retry_dead_proxy=True)

    def move_group(self, group_index: int, dx: float, dy: float) -> None:
        """移动第 group_index 个组。
        
        在 ChemDraw 中，插入 CDXML 会产生两个 COM 组：
        - 外层组 (g0 + 1)：作为包含分子结构（Fragment）与标注文字（Caption）的父组；
        - 内层组 (g0 + 2)：仅包含化学原子与键（Fragment）。
        
        移动外层组 (g0 + 1) 时，ChemDraw 会同时移动其包含的所有子对象（包括原子、键和文字）。
        切勿额外移动内层组，否则内层组会产生二次位移导致结构与文字错位分离。
        """
        def f():
            doc = self._find_doc(activate=True)
            doc.Groups.Item(group_index).Objects.Move(dx, dy)
            try:
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
        self._run(f, timeout=DEFAULT_TIMEOUT, op="move_group")

    def open_file(self, path: str) -> None:
        if not path or not str(path).strip():
            raise ChemDrawError("无法打开空文件路径")
        path_str = str(path).strip()
        if self._factory is default_app_factory and not os.path.isfile(path_str):
            raise ChemDrawError(f"文件不存在：{path_str}")

        def f():
            app = self._need_app()
            norm_abs = os.path.normcase(os.path.abspath(path_str))
            slash_low = path_str.replace("\\", "/").lower()
            base_name = os.path.basename(slash_low)
            has_dir = bool(os.path.dirname(slash_low))
            docs = app.Documents
            for i in range(1, int(docs.Count) + 1):
                d = docs.Item(i)
                d_full = str(getattr(d, "FullName", "") or "").strip()
                d_name = str(getattr(d, "Name", "") or "").strip()
                matched = False
                if d_full:
                    if (
                        os.path.normcase(os.path.abspath(d_full)) == norm_abs
                        or d_full.replace("\\", "/").lower() == slash_low
                    ):
                        matched = True
                if not matched and (not d_full or not has_dir) and d_name and base_name and d_name.lower() == base_name:
                    matched = True
                if matched:
                    try:
                        d.Activate()
                    except Exception as e:                           # noqa: BLE001
                        if _is_dead_proxy_error(e):
                            raise
                    self._doc_name = d_name or None
                    return
            opened = docs.Open(path_str)
            if opened is None:
                raise ChemDrawError(f"ChemDraw 未能打开文件：{path_str}")
            try:
                opened.Activate()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            self._doc_name = str(getattr(opened, "Name", "") or "") or None
        self._run(f, timeout=SLOW_TIMEOUT, op="open_file")

    def set_poster_mode(self, min_w: float = 0.0, min_h: float = 0.0) -> None:
        """将当前文档切换为连续海报画布模式（DrawingSpace=1）；单页内放得下时严守单页宽高（保持 WidthPages=1）。"""
        def f():
            doc = self._find_doc(activate=True)
            try:
                import math
                cur_ds = int(getattr(doc, "DrawingSpace", 0) or 0)
                cur_wp = max(1, int(getattr(doc, "NumPagesWide", 1) or 1))
                cur_hp = max(1, int(getattr(doc, "NumPagesHigh", 1) or 1))
                cur_doc_w = float(getattr(doc, "Width", 540.0) or 540.0)
                cur_doc_h = float(getattr(doc, "Height", 720.0) or 720.0)
                cur_w = cur_doc_w / cur_wp if cur_wp > 0 else cur_doc_w
                cur_h = cur_doc_h / cur_hp if cur_hp > 0 else cur_doc_h
                base_w = cur_doc_w if cur_ds == 1 else cur_w
                base_h = cur_doc_h if cur_ds == 1 else cur_h
                if hasattr(doc, "DrawingSpace"):
                    doc.DrawingSpace = 1
                if hasattr(doc, "Width"):
                    target_w = cur_w if min_w <= cur_w + 16.0 else float(math.ceil(min_w))
                    doc.Width = max(base_w, target_w)
                if hasattr(doc, "Height"):
                    target_h = cur_h if min_h <= cur_h + 16.0 else float(math.ceil(min_h))
                    doc.Height = max(base_h, target_h)
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                _LOG.debug("set_poster_mode 跳过: %s", e)
        self._run(f, timeout=DEFAULT_TIMEOUT, op="set_poster_mode")

    @staticmethod
    def _ensure_doc_page_size(doc, needed_w: float, needed_h: float) -> tuple[int, int]:
        """按所需宽高扩展 ChemDraw 文档页面（兼容 Poster 与分页模式）。"""
        import math
        drawing_space = int(getattr(doc, "DrawingSpace", 0) or 0)
        cur_wp = max(1, int(getattr(doc, "NumPagesWide", 1) or 1))
        cur_hp = max(1, int(getattr(doc, "NumPagesHigh", 1) or 1))
        doc_w = float(getattr(doc, "Width", 540.0) or 540.0)
        doc_h = float(getattr(doc, "Height", 720.0) or 720.0)

        if drawing_space == 1:
            base_w = doc_w / cur_wp if cur_wp > 0 else 540.0
            base_h = doc_h / cur_hp if cur_hp > 0 else 720.0
            poster_w = doc_w if needed_w <= doc_w + 0.5 else float(math.ceil(needed_w + 72.0))
            poster_h = doc_h if needed_h <= doc_h + 0.5 else float(math.ceil(needed_h + 72.0))
            if poster_w > doc_w:
                doc.Width = poster_w
            if poster_h > doc_h:
                doc.Height = poster_h
            final_w = float(getattr(doc, "Width", doc_w) or doc_w)
            final_h = float(getattr(doc, "Height", doc_h) or doc_h)
            return (
                max(1, int(math.ceil(final_w / base_w))) if base_w > 0 else cur_wp,
                max(1, int(math.ceil(final_h / base_h))) if base_h > 0 else cur_hp,
            )

        single_w = doc_w / cur_wp if cur_wp > 0 else 540.0
        single_h = doc_h / cur_hp if cur_hp > 0 else 720.0
        req_wp = max(1, int(math.ceil(needed_w / single_w)))
        req_hp = max(1, int(math.ceil(needed_h / single_h)))
        target_wp = max(cur_wp, req_wp)
        target_hp = max(cur_hp, req_hp)
        if target_wp > cur_wp:
            doc.NumPagesWide = target_wp
        if target_hp > cur_hp:
            doc.NumPagesHigh = target_hp
        return (int(doc.NumPagesWide), int(doc.NumPagesHigh))

    def ensure_page_size(self, needed_w: float, needed_h: float) -> tuple[int, int]:
        """根据内容所需的宽高，确保 ChemDraw 文档画布足够（兼容 Pages 与 Poster 双模式）。返回 (wp, hp)。"""
        def f():
            doc = self._find_doc(activate=True)
            try:
                return self._ensure_doc_page_size(doc, needed_w, needed_h)
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                _LOG.warning("ensure_page_size 调整失败，回退 (1, 1): %s", e)
                return (1, 1)
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="ensure_page_size")

    def clear_selection(self) -> None:
        """安全取消当前 ChemDraw 文档中的所有对象选中状态（吞掉空文档等无害 COM 异常）。"""
        def f():
            try:
                doc = self._find_doc(activate=False)
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                _LOG.debug("clear_selection 跳过: %s", e)
        try:
            self._run(f, timeout=DEFAULT_TIMEOUT, op="clear_selection")
        except ChemDrawError:
            pass

    def bring_to_front(self) -> None:
        winutil.bring_to_front(self._hwnd)
        try:
            self._run(self._touch, timeout=DEFAULT_TIMEOUT, op="bring_to_front")
        except ChemDrawError:
            pass

    def restore_snapshot(self, snapshot: str) -> None:
        """恢复到指定 CDXML 快照（撤销生成或写回局部 DOM 修改），并补偿 ChemDraw 自动居中偏移。"""
        def f():
            doc = self._find_doc(activate=True)
            try:
                doc.Objects.Clear()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            try:
                _clear_doc_graphics(doc)
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            clean = strip_xml_header(snapshot) if snapshot else ""
            if clean and "<CDXML" in clean:
                _sync_doc_settings_from_cdxml(doc, clean)
            if snapshot and any(tag in snapshot for tag in ("<fragment", "<n ", "<t ", "<arrow", "<graphic")):
                expected = content_bounds(clean)
                if expected is not None:
                    try:
                        cur_wp = max(1, int(getattr(doc, "NumPagesWide", 1) or 1))
                        cur_hp = max(1, int(getattr(doc, "NumPagesHigh", 1) or 1))
                        cur_doc_w = float(getattr(doc, "Width", 540.0) or 540.0)
                        cur_doc_h = float(getattr(doc, "Height", 720.0) or 720.0)
                        single_w = cur_doc_w / cur_wp if cur_wp > 0 else cur_doc_w
                        single_h = cur_doc_h / cur_hp if cur_hp > 0 else cur_doc_h
                        need_w = min(single_w, expected.right + 8.0) if expected.right <= single_w + 0.5 else expected.right + 36.0
                        need_h = min(single_h, expected.bottom + 8.0) if expected.bottom <= single_h + 0.5 else expected.bottom + 36.0
                        self._ensure_doc_page_size(doc, need_w, need_h)
                    except Exception as e:                           # noqa: BLE001
                        if _is_dead_proxy_error(e):
                            raise
                        _LOG.debug("restore_snapshot 扩页跳过: %s", e)
                _put_cdxml_preserving_coord_bonds(doc, "text/xml", clean, clean)
                if expected is not None:
                    try:
                        exp_use_frags = bool(fragment_centroids(clean))
                        exp_pt = _snapshot_anchor(clean, use_fragments=exp_use_frags)
                        act_pt = _snapshot_anchor(_text(data_get(doc.Objects, "text/xml")), use_fragments=exp_use_frags)
                        if exp_pt is not None and act_pt is not None:
                            dx = exp_pt[0] - act_pt[0]
                            dy = exp_pt[1] - act_pt[1]
                            if abs(dx) > 1.0 or abs(dy) > 1.0:
                                doc.Objects.Move(dx, dy)
                                act_pt2 = _snapshot_anchor(_text(data_get(doc.Objects, "text/xml")), use_fragments=exp_use_frags)
                                if act_pt2 is not None:
                                    ax, ay = act_pt2[0] - act_pt[0], act_pt2[1] - act_pt[1]
                                    sx = -1.0 if abs(dx) > 2.0 and ax * dx < 0 else 1.0
                                    sy = -1.0 if abs(dy) > 2.0 and ay * dy < 0 else 1.0
                                    if sx < 0 or sy < 0:
                                        doc.Objects.Move((exp_pt[0] - act_pt2[0]) * sx, (exp_pt[1] - act_pt2[1]) * sy)
                    except Exception as e:                           # noqa: BLE001
                        if _is_dead_proxy_error(e):
                            raise
                        _LOG.debug("restore_snapshot 位置补偿跳过: %s", e)
            try:
                doc.Objects.Unselect()
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
        self._run(f, timeout=self._payload_timeout(snapshot), op="restore_snapshot")

    def get_selection_cdxml(self) -> str | None:
        """获取当前在 ChemDraw 中选中的内容 CDXML；未选中返回 None。"""
        def f():
            try:
                doc = self._find_doc(activate=False)
                sel = getattr(doc, "Selection", None)
                if sel is None:
                    return None
                objs = getattr(sel, "Objects", sel)
                xml = _text(data_get(objs, "text/xml"))
                if xml and any(tag in xml for tag in ("<fragment", "<n ", "<t ", "<arrow", "<graphic")):
                    return xml
                return None
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
                _LOG.debug("get_selection_cdxml 读取失败: %s", e)
                return None
        return self._run(f, timeout=DEFAULT_TIMEOUT, op="get_selection_cdxml", retry_dead_proxy=True)

    def export_data(self, mime: str):
        """按指定 MIME 类型读取数据（例如 text/xml, chemical/x-cdxml, chemical/x-cdx 等）。"""
        return self._run(
            lambda: data_get(self._find_doc(activate=False).Objects, mime),
            timeout=SLOW_TIMEOUT,
            op="export_data",
            retry_dead_proxy=True,
        )

    def describe_com(self) -> dict:
        """各 COM 对象公开的成员名（只有名字）。用来在真实 ChemDraw 上核对我们假设的 API 名字是否存在。"""
        def f():
            app = self._need_app()
            doc = self._find_doc(activate=False)
            targets = [("Application", lambda: app), ("Document", lambda: doc), ("Objects", lambda: doc.Objects),
                       ("Groups", lambda: doc.Groups), ("Atoms", lambda: doc.Atoms), ("Documents", lambda: app.Documents),
                       ("Selection", lambda: getattr(doc, "Selection", None)),
                       ("Captions", lambda: getattr(doc, "Captions", None)),
                       ("Texts", lambda: getattr(doc, "Texts", None)),
                       ("Pages", lambda: getattr(doc, "Pages", None)),
                       ("Bonds", lambda: getattr(doc, "Bonds", None)),
                       ("Graphics", lambda: getattr(doc, "Graphics", None))]
            try:
                if int(doc.Groups.Count) > 0:
                    g = doc.Groups.Item(1)
                    targets += [("Group", lambda: g), ("Group.Objects", lambda: g.Objects)]
            except Exception as e:                                   # noqa: BLE001
                if _is_dead_proxy_error(e):
                    raise
            out = {}
            for name, get in targets:
                try:
                    obj = get()
                    if obj is not None:
                        out[name] = member_names(obj)
                    else:
                        out[name] = {"not_present": True}
                except Exception as e:                               # noqa: BLE001
                    if _is_dead_proxy_error(e):
                        raise
                    out[name] = {"error": f"{type(e).__name__}: {e}"}
            return out
        return self._run(f, timeout=SLOW_TIMEOUT, op="describe_com")

    def close(self):
        self._w.close()

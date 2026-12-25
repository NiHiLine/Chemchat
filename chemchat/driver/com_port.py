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

from ..cdxml_read import content_bounds
from ..log import get_logger
from ..model import Rect
from . import winutil
from .payload import strip_xml_header
from .port import ChemDrawError, ChemDrawPort, InsertResult, NotAvailable
from .worker import ComWorker, WedgedError

_LOG = get_logger(__name__)

DISPATCH_PROPERTYGET = 2
DISPATCH_PROPERTYPUT = 4
PROGIDS = ("ChemDraw_x64.Application", "ChemDraw.Application")     # 优先 64 位，现代版本主流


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


def data_put(objects, mime: str, payload: str) -> None:
    objects._oleobj_.Invoke(_dispid(objects, "Data"), 0, DISPATCH_PROPERTYPUT, 0, mime, payload)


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


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", "replace")
    return str(v)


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
            if (b.get("Display") or "").strip().lower() == "dash":
                continue
            bid_a = b.get("B") or ""
            bid_b = b.get("E") or ""
            pa = pos.get(bid_a)
            pb = pos.get(bid_b)
            if pa and pb:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if d > 0.1:
                    all_lens.append(d)
                    if (b.get("Order") or "1").strip().lower() != "dative":
                        cov_lens.append(d)
                    if bid_a in labeled_nids or bid_b in labeled_nids:
                        has_labeled_bond = True
    if not is_coord and not has_labeled_bond:
        return None
    lens = cov_lens or all_lens
    if not lens:
        return None
    base = float(doc_bl) if doc_bl and doc_bl > 0.5 else 14.4
    med = float(statistics.median(lens))
    if med <= 1.15 * base:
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
            if ref_bl is not None and ref_bl > cur_bl * 1.15:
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
            target_w = cur_w if content_right <= cur_w - 8.0 else float(math.ceil(content_right + 72.0))
            target_h = cur_h if content_bottom <= cur_h - 8.0 else float(math.ceil(content_bottom + 72.0))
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


class ComPort(ChemDrawPort):
    def __init__(self, worker: ComWorker | None = None, app_factory=None, settle: float = 0.15, retries: int = 3):
        self._w = worker or ComWorker(init=_com_init, nudge=winutil.send_escape)
        self._factory = app_factory or default_app_factory
        self._settle, self._retries = settle, retries
        self._app = None
        self._doc_name: str | None = None

    # ------------------------------------------------------------ 内部
    def _run(self, fn):
        try:
            return self._w.call(fn)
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

    def _find_doc(self):
        app = self._need_app()
        if self._doc_name:
            d = self._doc_by_name(self._doc_name)
            if d is not None:
                return d
        doc = None
        for _ in range(self._retries + 1):                           # ActiveDocument 偶尔返回 None
            try:
                doc = app.ActiveDocument
            except Exception:                                        # noqa: BLE001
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
            try:
                doc.Activate()
            except Exception:                                        # noqa: BLE001
                pass
            time.sleep(self._settle * 2)
        else:
            try:
                doc.Activate()
            except Exception:                                        # noqa: BLE001
                pass
        return doc

    def _touch(self):
        try:
            self._need_app().Activate()
        except Exception:                                            # noqa: BLE001
            pass

    # ------------------------------------------------------------ 接口
    def attach(self) -> str:
        def f():
            app = self._factory()
            try:
                app.Visible = True
            except Exception:                                        # noqa: BLE001
                pass
            self._app = app
            try:
                return f"{app.Name} {app.Version}".strip()
            except Exception:                                        # noqa: BLE001
                return "ChemDraw"
        return self._run(f)

    def ensure_document(self) -> str:
        def f():
            doc = self._find_doc()
            self._doc_name = str(doc.Name)
            return self._doc_name
        return self._run(f)

    def export_cdxml(self) -> str:
        return self._run(lambda: _text(data_get(self._find_doc().Objects, "text/xml")))

    def _counts(self, doc):
        """(原子数, 组数)。优先用文档级集合；读不到时退回数导出 CDXML 里的 <n>（此时组数未知 = None）。"""
        try:
            return int(doc.Atoms.Count), int(doc.Groups.Count)
        except Exception:                                            # noqa: BLE001
            xml = _text(data_get(doc.Objects, "text/xml"))
            return len(re.findall(r"<n\b", xml)), None

    def insert(self, payload: str, mime: str) -> InsertResult:
        def f():
            doc = self._find_doc()
            a0, g0 = self._counts(doc)
            try:
                doc.Objects.Unselect()
            except Exception:                                        # noqa: BLE001
                pass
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
                    except Exception:                                # noqa: BLE001
                        best_idx = g0 + 1
                        break
                target_group = best_idx
            try:
                doc.Objects.Unselect()
            except Exception:                                        # noqa: BLE001
                pass
            return InsertResult(a1 - a0, added, target_group)
        return self._run(f)

    def bounds_of(self, group_index: int) -> Rect | None:
        def f():
            g = self._find_doc().Groups.Item(group_index)
            try:
                l, t, r, b = float(g.Left), float(g.Top), float(g.Right), float(g.Bottom)
            except Exception:                                        # noqa: BLE001
                return None
            return Rect(min(l, r), min(t, b), max(l, r), max(t, b))
        return self._run(f)

    def move_group(self, group_index: int, dx: float, dy: float) -> None:
        """移动第 group_index 个组。
        
        在 ChemDraw 中，插入 CDXML 会产生两个 COM 组：
        - 外层组 (g0 + 1)：作为包含分子结构（Fragment）与标注文字（Caption）的父组；
        - 内层组 (g0 + 2)：仅包含化学原子与键（Fragment）。
        
        移动外层组 (g0 + 1) 时，ChemDraw 会同时移动其包含的所有子对象（包括原子、键和文字）。
        切勿额外移动内层组，否则内层组会产生二次位移导致结构与文字错位分离。
        """
        def f():
            doc = self._find_doc()
            doc.Groups.Item(group_index).Objects.Move(dx, dy)
            try:
                doc.Objects.Unselect()
            except Exception:                                        # noqa: BLE001
                pass
        self._run(f)

    def open_file(self, path: str) -> None:
        def f():
            self._need_app().Documents.Open(path)
            self._doc_name = None                                    # 新打开的文档成为当前文档，下次重新解析
        self._run(f)

    def set_poster_mode(self, min_w: float = 0.0, min_h: float = 0.0) -> None:
        """将当前文档切换为连续海报画布模式（DrawingSpace=1）；单页内放得下时严守单页宽高（保持 WidthPages=1）。"""
        def f():
            doc = self._find_doc()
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
                    target_w = cur_w if min_w <= cur_w + 4.0 else float(math.ceil(min_w))
                    doc.Width = max(base_w, target_w)
                if hasattr(doc, "Height"):
                    target_h = cur_h if min_h <= cur_h + 4.0 else float(math.ceil(min_h))
                    doc.Height = max(base_h, target_h)
            except Exception as e:                                   # noqa: BLE001
                _LOG.debug("set_poster_mode 跳过: %s", e)
        self._run(f)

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
            doc = self._find_doc()
            try:
                return self._ensure_doc_page_size(doc, needed_w, needed_h)
            except Exception as e:                                        # noqa: BLE001
                _LOG.warning("ensure_page_size 调整失败，回退 (1, 1): %s", e)
                return (1, 1)
        return self._run(f)

    def clear_selection(self) -> None:
        """安全取消当前 ChemDraw 文档中的所有对象选中状态（吞掉空文档等无害 COM 异常）。"""
        def f():
            try:
                doc = self._find_doc()
                doc.Objects.Unselect()
            except Exception as e:                                       # noqa: BLE001
                _LOG.debug("clear_selection 跳过: %s", e)
        try:
            self._run(f)
        except ChemDrawError:
            pass

    def bring_to_front(self) -> None:
        winutil.bring_to_front()
        try:
            self._run(self._touch)
        except ChemDrawError:
            pass

    def restore_snapshot(self, snapshot: str) -> None:
        """恢复到指定 CDXML 快照（撤销生成或写回局部 DOM 修改），并补偿 ChemDraw 自动居中偏移。"""
        def f():
            doc = self._find_doc()
            try:
                doc.Objects.Clear()
            except Exception:
                pass
            clean = strip_xml_header(snapshot) if snapshot else ""
            if clean and "<CDXML" in clean:
                _sync_doc_settings_from_cdxml(doc, clean)
            if snapshot and any(tag in snapshot for tag in ("<fragment", "<n ", "<t ", "<arrow", "<graphic")):
                expected = content_bounds(clean)
                if expected is not None:
                    try:
                        cur_ds = int(getattr(doc, "DrawingSpace", 0) or 0)
                        cur_wp = max(1, int(getattr(doc, "NumPagesWide", 1) or 1))
                        cur_doc_w = float(getattr(doc, "Width", 540.0) or 540.0)
                        single_w = cur_doc_w / cur_wp if (cur_ds == 0 and cur_wp > 0) else cur_doc_w
                        need_w = (
                            expected.right + 8.0
                            if (cur_ds == 0 and expected.right + 8.0 <= single_w + 0.5)
                            else expected.right + 36.0
                        )
                        self._ensure_doc_page_size(doc, need_w, expected.bottom + 36.0)
                    except Exception as e:                                     # noqa: BLE001
                        _LOG.debug("restore_snapshot 扩页跳过: %s", e)
                _put_cdxml_preserving_coord_bonds(doc, "text/xml", clean, clean)
                if expected is not None:
                    try:
                        actual = content_bounds(_text(data_get(doc.Objects, "text/xml")))
                        if actual is not None:
                            dx = expected.cx - actual.cx
                            dy = expected.cy - actual.cy
                            if abs(dx) > 1.0 or abs(dy) > 1.0:
                                doc.Objects.Move(dx, dy)
                                actual2 = content_bounds(_text(data_get(doc.Objects, "text/xml")))
                                if actual2 is not None:
                                    ax, ay = actual2.cx - actual.cx, actual2.cy - actual.cy
                                    sx = -1.0 if abs(dx) > 2.0 and ax * dx < 0 else 1.0
                                    sy = -1.0 if abs(dy) > 2.0 and ay * dy < 0 else 1.0
                                    if sx < 0 or sy < 0:
                                        doc.Objects.Move((expected.cx - actual2.cx) * sx, (expected.cy - actual2.cy) * sy)
                    except Exception as e:                                 # noqa: BLE001
                        _LOG.debug("restore_snapshot 位置补偿跳过: %s", e)
            try:
                doc.Objects.Unselect()
            except Exception:                                            # noqa: BLE001
                pass
        self._run(f)

    def get_selection_cdxml(self) -> str | None:
        """获取当前在 ChemDraw 中选中的内容 CDXML；未选中返回 None。"""
        def f():
            try:
                doc = self._find_doc()
                sel = getattr(doc, "Selection", None)
                if sel is None:
                    return None
                objs = getattr(sel, "Objects", sel)
                xml = _text(data_get(objs, "text/xml"))
                if xml and any(tag in xml for tag in ("<fragment", "<n ", "<t ", "<arrow", "<graphic")):
                    return xml
                return None
            except Exception as e:
                _LOG.debug("get_selection_cdxml 读取失败: %s", e)
                return None
        return self._run(f)

    def export_data(self, mime: str):
        """按指定 MIME 类型读取数据（例如 text/xml, chemical/x-cdxml, chemical/x-cdx 等）。"""
        return self._run(lambda: data_get(self._find_doc().Objects, mime))

    def describe_com(self) -> dict:
        """各 COM 对象公开的成员名（只有名字）。用来在真实 ChemDraw 上核对我们假设的 API 名字是否存在。"""
        def f():
            app = self._need_app()
            doc = self._find_doc()
            targets = [("Application", lambda: app), ("Document", lambda: doc), ("Objects", lambda: doc.Objects),
                       ("Groups", lambda: doc.Groups), ("Atoms", lambda: doc.Atoms), ("Documents", lambda: app.Documents),
                       ("Selection", lambda: getattr(doc, "Selection", None)),
                       ("Captions", lambda: getattr(doc, "Captions", None)),
                       ("Texts", lambda: getattr(doc, "Texts", None)),
                       ("Pages", lambda: getattr(doc, "Pages", None)),
                       ("Bonds", lambda: getattr(doc, "Bonds", None))]
            try:
                if int(doc.Groups.Count) > 0:
                    g = doc.Groups.Item(1)
                    targets += [("Group", lambda: g), ("Group.Objects", lambda: g.Objects)]
            except Exception:                                        # noqa: BLE001
                pass
            out = {}
            for name, get in targets:
                try:
                    obj = get()
                    if obj is not None:
                        out[name] = member_names(obj)
                    else:
                        out[name] = {"not_present": True}
                except Exception as e:                               # noqa: BLE001
                    out[name] = {"error": f"{type(e).__name__}: {e}"}
            return out
        return self._run(f)

    def close(self):
        self._w.close()

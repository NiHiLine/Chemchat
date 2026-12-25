"""模拟 ChemDraw 的 COM 对象模型（只实现 ComPort 用到的那部分），并能按开关复现真实踩过的故障：

  supported_mimes   不在其中的格式：Data 写入"成功"返回，但什么也不插（静默失败）
  recenter          粘贴后整体被挪到这个中心点（模拟粘贴到视图中央）
  stale_reads       修改后接下来 N 次读计数仍返回旧值
  active_none       ActiveDocument 前 N 次返回 None
  move_sign         Move 的实际方向 (sx, sy)，(1, -1) 模拟 y 轴反向
  inflate           对象的真实外框比 CDXML 声明的每边大这么多（真实标签/文字比估计的大）
  put_error         写 Data 时抛出的异常
  move_noop         Move 什么也不做
  bounds_missing    Left/Top/Right/Bottom 读不到
  counts_broken     doc.Atoms / doc.Groups 的 Count 读不到（只能靠导出的 CDXML 数原子）
  tuple_ids         GetIDsOfNames 返回元组（真实 pywin32 对单个名字返回整数——这是这个假对象曾经出错的地方）
  version_error     读 app.Version 抛异常（真实报告里就是这样）

!! 教训：这个假对象最初的 GetIDsOfNames 返回的是 [1]（列表），而真实 pywin32 返回整数 1。
   适配器里的 `GetIDsOfNames(name)[0]` 因此在假对象上通过、在真实 ChemDraw 上全部失败。
   假对象必须和真实接口的"形状"一致，否则测试只是在验证我自己的假设。
"""
import copy
import math
import os
import re
import xml.etree.ElementTree as ET

from chemchat.cdxml_read import content_bounds
from chemchat.model import Rect


def _shift(el, dx, dy):
    for e in el.iter():
        p = e.get("p")
        if p:
            x, y = (float(v) for v in p.split()[:2])
            e.set("p", f"{x + dx:.2f} {y + dy:.2f}")
        bb = e.get("BoundingBox")
        if bb and e.tag != "page":
            a = [float(v) for v in bb.split()[:4]]
            e.set("BoundingBox", f"{a[0] + dx:.2f} {a[1] + dy:.2f} {a[2] + dx:.2f} {a[3] + dy:.2f}")
        if e.tag == "arrow":
            for attr in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                val = e.get(attr)
                if val:
                    parts = val.split()
                    if len(parts) >= 2:
                        nx, ny = float(parts[0]) + dx, float(parts[1]) + dy
                        tail = (" " + " ".join(parts[2:])) if len(parts) > 2 else ""
                        e.set(attr, f"{nx:.2f} {ny:.2f}{tail}")


def _payload_to_str(payload):
    if isinstance(payload, memoryview):
        return payload.tobytes().decode("utf-8", "replace")
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload).decode("utf-8", "replace")
    return payload


def _to_cp1252_mojibake(text: str) -> str:
    """模拟 COM 将 UTF-8 字节流按 Windows-1252/Latin-1 误解码产生的字符串。"""
    out = []
    for b in text.encode("utf-8"):
        try:
            out.append(bytes([b]).decode("cp1252"))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


class FakeComError(OSError):
    """模拟 pywintypes.com_error：同时提供 .hresult 属性与 args=(hresult, message)。"""
    def __init__(self, hresult: int, message: str = "Simulated COM error"):
        self.hresult = int(hresult)
        super().__init__(int(hresult), message)


class _Oleobj:
    """pywin32 PyIDispatch 的最小替身：GetIDsOfNames / Invoke。"""
    def __init__(self, owner):
        self.owner = owner

    def GetIDsOfNames(self, name):
        if name != "Data":
            raise AttributeError(name)
        return (1,) if self.owner.doc.app.tuple_ids else 1          # 真实 pywin32：单个名字返回整数

    def Invoke(self, dispid, lcid, flags, want, *args):
        if flags == 4:                                    # PROPERTYPUT：args = (mime, payload)
            mime, raw_payload = args[0], args[1]
            self.owner.doc.recorded_put_payloads.append((mime, raw_payload))
            if self.owner.doc.app.put_reject_bytes and isinstance(raw_payload, (bytes, bytearray, memoryview)):
                raise TypeError("simulated COM reject bytes payload")
            return self.owner._put(mime, _payload_to_str(raw_payload))
        if flags == 2:                                    # PROPERTYGET：args = (mime,)
            return self.owner._get(args[0])
        raise ValueError(flags)


class FakeMove:
    def __init__(self, group):
        self.g = group

    def Move(self, dx, dy):
        app = self.g.doc.app
        app._maybe_raise_dead_proxy("move")
        if app.move_noop:
            return
        sx, sy = app.move_sign
        dx, dy = dx * sx, dy * sy
        self.g.rect = self.g.rect.moved(dx, dy)
        _shift(self.g.el, dx, dy)
        self.g.doc.has_selection = True
        self.g.doc._mutated()


class FakeGroup:
    def __init__(self, doc, el, rect, atoms):
        self.doc, self.el, self.rect, self.atoms = doc, el, rect, atoms
        self.Objects = FakeMove(self)

    def _r(self):
        self.doc.app._maybe_raise_dead_proxy("bounds")
        if self.doc.app.bounds_missing:
            raise AttributeError("Left")
        i = self.doc.app.inflate
        return Rect(self.rect.left - i, self.rect.top - i, self.rect.right + i, self.rect.bottom + i)

    Left = property(lambda s: s._r().left)
    Top = property(lambda s: s._r().top)
    Right = property(lambda s: s._r().right)
    Bottom = property(lambda s: s._r().bottom)


class _Count:
    def __init__(self, fn):
        self.fn = fn

    @property
    def Count(self):
        return self.fn()


class _Groups(_Count):
    def __init__(self, doc):
        super().__init__(doc._group_count)
        self.doc = doc

    def Item(self, i):
        return self.doc.groups[i - 1]


class FakeGraphics:
    def __init__(self, doc):
        self.doc = doc
        self.items: list = []

    @property
    def Count(self):
        return len(self.items)

    def Item(self, i):
        return self.items[i - 1]

    def Add(self, item=None):
        self.items.append(item if item is not None else ET.Element("graphic"))
        return self.items[-1]

    def Clear(self):
        self.doc.app._maybe_raise_dead_proxy("clear")
        self.items.clear()
        self.doc.graphics_cleared += 1


class FakeObjects:
    def __init__(self, doc):
        self.doc = doc
        self._oleobj_ = _Oleobj(self)

    def _put(self, mime, payload):
        payload = _payload_to_str(payload)
        app = self.doc.app
        app._maybe_raise_dead_proxy("put")
        if app.put_error:
            raise app.put_error
        self.doc.puts.append(mime)
        if mime not in app.supported_mimes:
            return None                                   # 静默"成功"，什么也没插
        self.doc._insert(mime, payload)

    def _get(self, mime):
        app = self.doc.app
        app._maybe_raise_dead_proxy("get")
        if mime == "image/png":
            src = app.png_data_bytes
            if src is None:
                return None
            return src(self.doc) if callable(src) else src
        if mime == "image/x-emf":
            src = app.emf_data_bytes
            if src is None:
                return None
            return src(self.doc) if callable(src) else src
        if mime != "text/xml":
            return None
        xml = self.doc._export()
        if app.return_memoryview:
            return memoryview(xml.encode("utf-8"))
        if app.mojibake_export or app.return_mojibake_bytes:
            return _to_cp1252_mojibake(xml)
        return xml

    def Clear(self):
        self.doc.app._maybe_raise_dead_proxy("clear")
        self.doc.groups.clear()
        self.doc._root_attrs.clear()
        self.doc._fonttable = None
        self.doc._mutated()

    def Unselect(self):
        self.doc.app._maybe_raise_dead_proxy("unselect")
        self.doc.unselect_calls += 1
        self.doc.has_selection = False
        self.doc.selected_xml = None

    def Move(self, dx, dy):
        app = self.doc.app
        app._maybe_raise_dead_proxy("move")
        if app.move_noop:
            return
        sx, sy = app.move_sign
        dx, dy = dx * sx, dy * sy
        for g in self.doc.groups:
            g.rect = g.rect.moved(dx, dy)
            _shift(g.el, dx, dy)
        self.doc.has_selection = True
        self.doc._mutated()


class FakeSelection:
    def __init__(self, doc, xml):
        self.doc, self.xml = doc, xml
        self.Objects = FakeObjects(doc)
        self.Objects._get = lambda mime: self.xml if mime == "text/xml" else None


class FakeDoc:
    def __init__(self, app, name):
        self.app, self.Name, self.groups, self.puts = app, name, [], []
        self.FullName: str = ""
        self.Objects = FakeObjects(self)
        self.Groups = _Groups(self)
        self.Atoms = _Count(self._atom_count)
        self.Graphics = FakeGraphics(self)
        self.graphics_cleared: int = 0
        self.activate_count: int = 0
        self.recorded_put_payloads: list[tuple[str, object]] = []
        self._num_pages_wide = 1
        self._num_pages_high = 1
        self._width = float(app.page[0])
        self._height = float(app.page[1])
        self.DrawingSpace = int(getattr(app, "drawing_space", 0))
        self._stale = 0
        self._last = (0, 0)
        self.selected_xml = None
        self.unselect_calls: int = 0
        self.has_selection: bool = False
        self.closed: bool = False
        self.closed_with_save: bool | None = None
        self.saved_as: list[tuple[str, str | None]] = []
        self._root_attrs: dict[str, str] = {}
        self._fonttable: ET.Element | None = None

    @property
    def activate_calls(self) -> int:
        return self.activate_count

    def Activate(self):
        self.app._maybe_raise_dead_proxy("activate")
        self.activate_count += 1

    def Close(self, save=False):
        self.app._maybe_raise_dead_proxy("close")
        self.closed = True
        self.closed_with_save = bool(save)
        if self in self.app.docs:
            self.app.docs.remove(self)

    def SaveAs(self, path, mime=None):
        self.app._maybe_raise_dead_proxy("save_as")
        path_str = str(path)
        self.saved_as.append((path_str, mime))
        low = path_str.lower()
        data = None
        if (mime == "image/png" or low.endswith(".png")) and self.app.save_png_bytes is not None:
            src = self.app.save_png_bytes
            data = src(self) if callable(src) else src
        elif (mime == "image/x-emf" or low.endswith(".emf")) and self.app.save_emf_bytes is not None:
            src = self.app.save_emf_bytes
            data = src(self) if callable(src) else src
        if data is not None:
            parent = os.path.dirname(os.path.abspath(path_str))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path_str, "wb") as fh:
                fh.write(bytes(data))

    @property
    def NumPagesWide(self):
        return self._num_pages_wide

    @NumPagesWide.setter
    def NumPagesWide(self, val):
        if self.DrawingSpace == 1:
            return
        self._num_pages_wide = max(1, int(val))
        self._width = float(self.app.page[0]) * self._num_pages_wide

    @property
    def NumPagesHigh(self):
        return self._num_pages_high

    @NumPagesHigh.setter
    def NumPagesHigh(self, val):
        if self.DrawingSpace == 1:
            return
        self._num_pages_high = max(1, int(val))
        self._height = float(self.app.page[1]) * self._num_pages_high

    @property
    def Width(self):
        return self._width

    @Width.setter
    def Width(self, val):
        self._width = float(val)

    @property
    def Height(self):
        return self._height

    @Height.setter
    def Height(self, val):
        self._height = float(val)

    @property
    def Selection(self):
        return FakeSelection(self, self.selected_xml) if self.selected_xml else None

    def select_ids(self, ids, *, renumber_offset: int = 0) -> str:
        """从当前文档导出切片出指定 ID 集合的选区 CDXML，并可选模拟 ChemDraw 重编号。"""
        id_set = {str(i) for i in ids}
        root = ET.fromstring(self._export())
        page = root.find("page")
        sel_page = ET.Element("page", dict(page.attrib) if page is not None else {})
        if page is not None:
            for ch in list(page):
                if ch.get("id") in id_set or any(sub.get("id") in id_set for sub in ch.iter()):
                    copied = copy.deepcopy(ch)
                    if renumber_offset:
                        for el in copied.iter():
                            raw = el.get("id")
                            if raw and raw.isdigit():
                                el.set("id", str(int(raw) + renumber_offset))
                            if el.tag == "b":
                                for ep in ("B", "E"):
                                    ev = el.get(ep)
                                    if ev and ev.isdigit():
                                        el.set(ep, str(int(ev) + renumber_offset))
                    sel_page.append(copied)
        sel_root = ET.Element("CDXML", dict(root.attrib))
        ft = root.find("fonttable")
        if ft is not None:
            sel_root.append(copy.deepcopy(ft))
        sel_root.append(sel_page)
        self.selected_xml = ET.tostring(sel_root, encoding="unicode")
        self.has_selection = True
        return self.selected_xml

    def clear_selection(self) -> None:
        self.selected_xml = None
        self.has_selection = False

    # 计数（支持"刚改完读到旧值"）
    def _real(self):
        return sum(g.atoms for g in self.groups), len(self.groups)

    def _mutated(self):
        self._stale = self.app.stale_reads

    def _atom_count(self):
        if self.app.counts_broken:
            raise AttributeError("Atoms")
        if self._stale > 0:
            return self._last[0]
        self._last = self._real()
        return self._last[0]

    def _group_count(self):
        if self.app.counts_broken:
            raise AttributeError("Groups")
        if self._stale > 0:
            self._stale -= 1
            return self._last[1]
        self._last = self._real()
        return self._last[1]

    def _insert(self, mime, payload):
        if mime in ("text/xml", "chemical/x-cdxml"):
            clean = re.sub(r"^\s*(?:<\?xml[^>]*\?>\s*)?(?:<!DOCTYPE[^>]*>\s*)?", "", payload)
            root = ET.fromstring(clean)
            page_el = root.find(".//page")
            if not self.groups:
                self._root_attrs = dict(root.attrib)
                ft = root.find("fonttable")
                self._fonttable = copy.deepcopy(ft) if ft is not None else None
            # 全文档恢复（restore_snapshot / preload）可能包含多个顶层 group/fragment/t/arrow
            children = (
                [c for c in page_el if c.tag in ("group", "fragment", "t", "arrow", "graphic")]
                if (page_el is not None and not self.groups)
                else []
            )
            if len(children) > 1:
                doc_rect = content_bounds(clean)
                dx_rec = dy_rec = 0.0
                if self.app.recenter and doc_rect is not None:
                    cx, cy = self.app.recenter
                    dx_rec, dy_rec = cx - doc_rect.cx, cy - doc_rect.cy
                for ch in children:
                    el = copy.deepcopy(ch)
                    if dx_rec or dy_rec:
                        _shift(el, dx_rec, dy_rec)
                    rect = content_bounds(ET.tostring(el, encoding="unicode")) or Rect(0, 0, 10, 10)
                    atoms = len(el.findall(".//n"))
                    self.groups.append(FakeGroup(self, el, rect, atoms))
                self.has_selection = True
                self._mutated()
                return
            grp = root.find(".//group")
            if grp is not None:
                el = copy.deepcopy(grp)
            elif len(children) == 1:
                el = copy.deepcopy(children[0])
            else:
                el = copy.deepcopy(page_el)
            rect = content_bounds(clean)
            atoms = len(el.findall(".//n"))
        elif mime == "chemical/x-mdl-molfile":
            lines = payload.splitlines()
            na = int(lines[3][:3])
            xs = [float(l[0:10]) * 9.6 for l in lines[4:4 + na]]
            ys = [-float(l[10:20]) * 9.6 for l in lines[4:4 + na]]
            rect = Rect(min(xs) - 8, min(ys) - 8, max(xs) + 8, max(ys) + 8)
            el = ET.Element("group")
            atoms = na
        else:                                             # smiles：位置不可控，放在一个固定处
            atoms = len(re.findall(r"[A-Z]", payload))
            rect = Rect(100, 100, 160, 140)
            el = ET.Element("group")
        if self.app.recenter and rect is not None:
            cx, cy = self.app.recenter
            dx, dy = cx - rect.cx, cy - rect.cy
            rect = rect.moved(dx, dy)
            _shift(el, dx, dy)
        self.groups.append(FakeGroup(self, el, rect, atoms))
        self.has_selection = True
        self._mutated()

    def _export(self):
        attrs = {
            "BoundingBox": f"0 0 {self._width:g} {self._height:g}",
            "WidthPages": str(self._num_pages_wide),
            "HeightPages": str(self._num_pages_high),
        }
        if self.DrawingSpace == 1:
            attrs["Width"] = f"{self._width:g}"
            attrs["Height"] = f"{self._height:g}"
            attrs["DrawingSpace"] = "poster"
        page = ET.Element("page", attrs)
        for g in self.groups:
            page.append(copy.deepcopy(g.el))
        root = ET.Element("CDXML", dict(self._root_attrs))
        if self._fonttable is not None:
            root.append(copy.deepcopy(self._fonttable))
        root.append(page)
        return ET.tostring(root, encoding="unicode")


class _Docs:
    def __init__(self, app):
        self.app = app

    @property
    def Count(self):
        self.app._maybe_raise_dead_proxy("documents")
        return len(self.app.docs)

    def Item(self, i):
        self.app._maybe_raise_dead_proxy("documents")
        return self.app.docs[i - 1]

    def Add(self):
        self.app._maybe_raise_dead_proxy("documents")
        d = FakeDoc(self.app, f"Untitled-{len(self.app.docs) + 1}")
        self.app.docs.append(d)
        return d

    def Open(self, path):
        self.app._maybe_raise_dead_proxy("open")
        if self.app.open_returns_none:
            return None
        d = FakeDoc(self.app, path.replace("\\", "/").split("/")[-1])
        d.opened_from = path
        d.FullName = path
        self.app.docs.append(d)
        self.app.opened.append(path)
        return d


class FakeApp:
    Name = "ChemDraw"

    @property
    def Version(self):
        if self.version_error:
            raise AttributeError("Version")
        return "99.0-fake"

    def __init__(self, *, supported_mimes=("text/xml",), recenter=None, stale_reads=0, active_none=0,
                 move_sign=(1, 1), inflate=0.0, put_error=None, move_noop=False, bounds_missing=False,
                 page=(540, 720), preload_cdxml=None, doc_name="Untitled Document", counts_broken=False,
                 tuple_ids=False, version_error=False, drawing_space=0,
                 return_memoryview=False, return_mojibake_bytes=False, mojibake_export=False,
                 dead_proxy_hresult=None, dead_proxy_calls_before_fail=0,
                 dead_proxy_visible_fails=True, dead_proxy_methods=None,
                 main_hwnd=None, open_returns_none=False, put_reject_bytes=False,
                 save_png_bytes=None, png_data_bytes=None,
                 save_emf_bytes=None, emf_data_bytes=None):
        self.counts_broken, self.tuple_ids, self.version_error = counts_broken, tuple_ids, version_error
        self.drawing_space = drawing_space
        self.return_memoryview = return_memoryview
        self.return_mojibake_bytes = return_mojibake_bytes
        self.mojibake_export = mojibake_export
        self.dead_proxy_hresult = dead_proxy_hresult
        self.dead_proxy_calls_before_fail = dead_proxy_calls_before_fail
        self.dead_proxy_visible_fails = dead_proxy_visible_fails
        self.dead_proxy_methods = set(dead_proxy_methods) if dead_proxy_methods is not None else None
        self._dead_proxy_call_count = 0
        self._dead_proxy_tripped = False
        self.MainWindow = main_hwnd
        self.open_returns_none = open_returns_none
        self.put_reject_bytes = put_reject_bytes
        self.save_png_bytes = save_png_bytes
        self.png_data_bytes = png_data_bytes
        self.save_emf_bytes = save_emf_bytes
        self.emf_data_bytes = emf_data_bytes
        self.supported_mimes = set(supported_mimes)
        self.recenter, self.stale_reads, self._active_none = recenter, stale_reads, active_none
        self.move_sign, self.inflate, self.put_error = move_sign, inflate, put_error
        self.move_noop, self.bounds_missing, self.page = move_noop, bounds_missing, page
        self._visible = False
        self.opened, self.activated = [], 0
        self.docs = [FakeDoc(self, doc_name)]
        self.Documents = _Docs(self)
        if preload_cdxml:
            self.docs[0]._insert("text/xml", preload_cdxml)
            self.docs[0]._stale = 0

    def _maybe_raise_dead_proxy(self, method: str = ""):
        hr = self.dead_proxy_hresult
        if hr is None:
            return
        if method == "visible":
            if self.dead_proxy_visible_fails and (
                self._dead_proxy_tripped or self._dead_proxy_call_count >= self.dead_proxy_calls_before_fail
            ):
                raise FakeComError(hr, f"Simulated dead proxy on Visible (0x{int(hr) & 0xFFFFFFFF:08X})")
            return
        if self.dead_proxy_methods is not None and method not in self.dead_proxy_methods:
            return
        self._dead_proxy_call_count += 1
        if self._dead_proxy_call_count > self.dead_proxy_calls_before_fail:
            self._dead_proxy_tripped = True
            raise FakeComError(hr, f"Simulated dead proxy on {method or 'COM'} (0x{int(hr) & 0xFFFFFFFF:08X})")

    @property
    def Visible(self):
        self._maybe_raise_dead_proxy("visible")
        return self._visible

    @Visible.setter
    def Visible(self, val):
        self._visible = bool(val)

    @property
    def ActiveDocument(self):
        self._maybe_raise_dead_proxy("active_document")
        if self._active_none > 0:
            self._active_none -= 1
            return None
        return self.docs[-1] if self.docs else None

    def Activate(self):
        self._maybe_raise_dead_proxy("activate")
        self.activated += 1

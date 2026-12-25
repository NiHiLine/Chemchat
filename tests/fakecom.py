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
            return self.owner._put(args[0], args[1])
        if flags == 2:                                    # PROPERTYGET：args = (mime,)
            return self.owner._get(args[0])
        raise ValueError(flags)


class FakeMove:
    def __init__(self, group):
        self.g = group

    def Move(self, dx, dy):
        app = self.g.doc.app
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


class FakeObjects:
    def __init__(self, doc):
        self.doc = doc
        self._oleobj_ = _Oleobj(self)

    def _put(self, mime, payload):
        app = self.doc.app
        if app.put_error:
            raise app.put_error
        self.doc.puts.append(mime)
        if mime not in app.supported_mimes:
            return None                                   # 静默"成功"，什么也没插
        self.doc._insert(mime, payload)

    def _get(self, mime):
        return self.doc._export() if mime == "text/xml" else None

    def Clear(self):
        self.doc.groups.clear()
        self.doc._root_attrs.clear()
        self.doc._fonttable = None
        self.doc._mutated()

    def Unselect(self):
        self.doc.unselect_calls += 1
        self.doc.has_selection = False
        self.doc.selected_xml = None

    def Move(self, dx, dy):
        app = self.doc.app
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
        self.Objects = FakeObjects(self)
        self.Groups = _Groups(self)
        self.Atoms = _Count(self._atom_count)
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
        self._root_attrs: dict[str, str] = {}
        self._fonttable: ET.Element | None = None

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
        if self.DrawingSpace == 1:
            self._num_pages_wide = max(1, int(math.ceil(self._width / float(self.app.page[0]))))

    @property
    def Height(self):
        return self._height

    @Height.setter
    def Height(self, val):
        self._height = float(val)
        if self.DrawingSpace == 1:
            self._num_pages_high = max(1, int(math.ceil(self._height / float(self.app.page[1]))))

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
        return len(self.app.docs)

    def Item(self, i):
        return self.app.docs[i - 1]

    def Add(self):
        d = FakeDoc(self.app, f"Untitled-{len(self.app.docs) + 1}")
        self.app.docs.append(d)
        return d

    def Open(self, path):
        d = FakeDoc(self.app, path.replace("\\", "/").split("/")[-1])
        d.opened_from = path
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
                 tuple_ids=False, version_error=False, drawing_space=0):
        self.counts_broken, self.tuple_ids, self.version_error = counts_broken, tuple_ids, version_error
        self.drawing_space = drawing_space
        self.supported_mimes = set(supported_mimes)
        self.recenter, self.stale_reads, self._active_none = recenter, stale_reads, active_none
        self.move_sign, self.inflate, self.put_error = move_sign, inflate, put_error
        self.move_noop, self.bounds_missing, self.page = move_noop, bounds_missing, page
        self.Visible, self.opened, self.activated = False, [], 0
        self.docs = [FakeDoc(self, doc_name)]
        self.Documents = _Docs(self)
        if preload_cdxml:
            self.docs[0]._insert("text/xml", preload_cdxml)
            self.docs[0]._stale = 0

    @property
    def ActiveDocument(self):
        if self._active_none > 0:
            self._active_none -= 1
            return None
        return self.docs[-1] if self.docs else None

    def Activate(self):
        self.activated += 1

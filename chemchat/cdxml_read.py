"""读取 ChemDraw 导出的 CDXML（纯 Python）：页面大小、已有内容的边界、顶层结构数。

ChemDraw 自己导出的文档与我们写出的不同：带自己的分页属性、嵌套的缩写基团、更多的属性。
这里只取我们需要的几个量，并尽量宽容。"""
from __future__ import annotations
import xml.etree.ElementTree as ET

from .model import Rect
from .selfcheck import top_fragments

DEFAULT_PAGE = (540.0, 720.0)          # Letter 去掉边距；ChemDraw 读不到时的兜底


def _floats(s: str | None, n: int):
    try:
        v = [float(x) for x in (s or "").split()]
        return v if len(v) >= n else None
    except ValueError:
        return None


def parse_doc_bond_length(cdxml: str) -> float | None:
    """读取文档根节点声明的 BondLength（pt）；读取不到或非法时返回 None。"""
    if not cdxml or not cdxml.strip():
        return None
    try:
        root = ET.fromstring(cdxml)
        raw = root.get("BondLength")
        if not raw:
            return None
        val = float(raw)
        return val if val > 0.1 else None
    except (ET.ParseError, ValueError):
        return None


def parse_page_size(cdxml: str, default=DEFAULT_PAGE) -> tuple[float, float]:
    """单页的可用大小 (宽, 高)。取第一个 <page> 的 BoundingBox，再除以页数（海报分页时 BoundingBox 是整个海报）。"""
    try:
        root = ET.fromstring(cdxml)
        page = next(root.iter("page"), None)
        bb = _floats(page.get("BoundingBox"), 4) if page is not None else None
        if not bb:
            return default
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        wp = max(1, int(page.get("WidthPages", "1") or 1))
        hp = max(1, int(page.get("HeightPages", "1") or 1))
        w, h = w / wp, h / hp
        return (w, h) if w > 50 and h > 50 else default
    except Exception:
        return default


def content_bounds(cdxml: str) -> Rect | None:
    """文档里所有对象的并集边界；没有内容返回 None。不含 <page> 和根节点自己的 BoundingBox。"""
    try:
        root = ET.fromstring(cdxml)
    except ET.ParseError:
        return None
    pts: list[Rect] = []
    for el in root.iter():
        if el.tag in ("fragment", "group", "t", "arrow", "graphic", "curve"):
            bb = _floats(el.get("BoundingBox"), 4)
            if bb:
                pts.append(Rect(min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3])))
                continue
        if el.tag in ("n", "t"):
            p = _floats(el.get("p"), 2)
            if p:
                pts.append(Rect(p[0], p[1], p[0], p[1]))
    if not pts:
        return None
    r = pts[0]
    for q in pts[1:]:
        r = r.union(q)
    return r


def count_fragments(cdxml: str) -> int:
    try:
        return len(top_fragments(ET.fromstring(cdxml)))
    except ET.ParseError:
        return 0


def fragment_centroids(cdxml: str) -> list[tuple[float, float]]:
    """顶层结构片段的原子位置质心，按文档顺序。用来精确测量"结构实际在哪"——
    比用包含文字的外框中心可靠：文字宽度的估计总有几 pt 的误差，原子坐标没有。"""
    try:
        root = ET.fromstring(cdxml)
    except ET.ParseError:
        return []
    out = []
    for frag in top_fragments(root):
        pts = [_floats(n.get("p"), 2) for n in frag.findall("n")]
        pts = [p for p in pts if p]
        out.append((sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else (0.0, 0.0))
    return out

"""ChemDraw 富选区与画布对象采集器（纯 Python + 可选 RDKit）。

从当前 ChemDraw 文档与选区 CDXML 中提取：
  - 对象 ID、类型（fragment / text / arrow / group）
  - 几何边界（bbox）与质心（centroid）
  - 结构 SMILES（含 R/R1/R2/X/Ar/* 替换位点）、文本内容、箭头长度等语义信息
  - 兼容 ChemDraw 选区 CDXML 重新编号时的几何坐标回退匹配
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import xml.etree.ElementTree as ET

from .model import Rect
from .style_apply import (
    _collect_targets_by_geometry,
    _fragment_centroid,
    element_bbox,
    extract_selection_ids,
    extract_xml_header,
    parse_floats,
)


@dataclass
class SelectedObject:
    """ChemDraw 画布或选区中的单个可编辑对象。"""

    id: str
    kind: str  # "fragment" | "text" | "arrow" | "group"
    bbox: Rect | None = None
    centroid: tuple[float, float] | None = None
    smiles: str = ""
    text: str = ""
    label: str = ""
    length: float | None = None
    parent_group_id: str = ""
    atom_count: int = 0
    site_order: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "bbox": (
                [round(self.bbox.left, 2), round(self.bbox.top, 2), round(self.bbox.right, 2), round(self.bbox.bottom, 2)]
                if self.bbox is not None
                else None
            ),
            "centroid": (
                [round(self.centroid[0], 2), round(self.centroid[1], 2)]
                if self.centroid is not None
                else None
            ),
            "smiles": self.smiles,
            "text": self.text,
            "label": self.label,
            "length": round(self.length, 2) if self.length is not None else None,
            "parent_group_id": self.parent_group_id,
            "atom_count": self.atom_count,
            "site_order": list(self.site_order),
        }

    def summary(self) -> str:
        tag = f"{self.kind}#{self.id}" if self.id else self.kind
        if self.kind == "fragment":
            parts = []
            if self.smiles:
                parts.append(f"SMILES: {self.smiles}")
            if self.site_order:
                parts.append(f"含替换位点: {', '.join(self.site_order)}")
            if self.label:
                parts.append(f'标签: "{self.label}"')
            if not parts:
                parts.append(f"{self.atom_count} atoms")
            return f"{tag} ({', '.join(parts)})"
        if self.kind == "text":
            return f'{tag} "{self.text}"'
        if self.kind == "arrow":
            len_txt = f"len={self.length:.1f}pt" if self.length is not None else "arrow"
            return f"{tag} ({len_txt})"
        return tag


@dataclass
class SelectionSnapshot:
    """一次选区/画布采集的结构化快照。"""

    objects: list[SelectedObject] = field(default_factory=list)
    raw_selection_ids: set[str] = field(default_factory=set)
    matched_by: str = "none"  # "id" | "geometry" | "selection_only" | "canvas" | "none"

    @property
    def is_empty(self) -> bool:
        return len(self.objects) == 0

    @property
    def fragments(self) -> list[SelectedObject]:
        return [o for o in self.objects if o.kind == "fragment"]

    @property
    def texts(self) -> list[SelectedObject]:
        return [o for o in self.objects if o.kind == "text"]

    @property
    def arrows(self) -> list[SelectedObject]:
        return [o for o in self.objects if o.kind == "arrow"]

    @property
    def groups(self) -> list[SelectedObject]:
        return [o for o in self.objects if o.kind == "group"]

    def to_dict(self) -> dict:
        return {
            "matched_by": self.matched_by,
            "raw_selection_ids": sorted(self.raw_selection_ids),
            "objects": [o.to_dict() for o in self.objects],
        }

    def format_context(self) -> str:
        return format_selection_context(self)


def _parse_cdxml_root(cdxml: str | None) -> ET.Element | None:
    if not cdxml or not cdxml.strip():
        return None
    _, body = extract_xml_header(cdxml)
    try:
        return ET.fromstring(body)
    except ET.ParseError:
        return None


def _extract_fragment_semantics(frag: ET.Element) -> tuple[str, list[str]]:
    """提取 <fragment> 的 SMILES 与替换位点列表（容错处理无 RDKit 或通式位点）。"""
    smiles = ""
    site_order: list[str] = []
    try:
        from rdkit import Chem
        from .properties import fragment_to_mol
        from .selfcheck import cdxml_to_core

        frag_xml = f"<CDXML><page>{ET.tostring(frag, encoding='unicode')}</page></CDXML>"
        try:
            core = cdxml_to_core(frag_xml)
            if core.site_order:
                m_core = Chem.MolFromMolBlock(core.molblock, sanitize=True, removeHs=True)
                if m_core is not None:
                    return Chem.MolToSmiles(m_core, isomericSmiles=True), list(core.site_order)
        except Exception:
            pass

        mol, _ = fragment_to_mol(frag, keep_stereo=True)
        if mol is not None:
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return smiles, site_order


def find_fragment_caption(frag: ET.Element, parent: ET.Element | None) -> ET.Element | None:
    """定位属于该 <fragment> 的标题 <t> 节点（兼容单分子组及反应式多分子共享组）。"""
    if parent is None:
        return None
    if parent.tag == "group" and len(parent.findall("fragment")) == 1 and not parent.findall("arrow"):
        for child in parent:
            if child.tag == "t" and "".join(child.itertext()).strip():
                return child
        return None
    fb = element_bbox(frag)
    if fb is None:
        return None
    best: ET.Element | None = None
    best_dist = float("inf")
    for child in parent:
        if child.tag != "t":
            continue
        if not "".join(child.itertext()).strip():
            continue
        tp = parse_floats(child.get("p"), 2)
        if not tp:
            continue
        tx, ty = tp[0], tp[1]
        if (fb.left - 24.0) <= tx <= (fb.right + 24.0) and (fb.bottom - 2.0) <= ty <= (fb.bottom + 48.0):
            dist = math.hypot(tx - fb.cx, ty - fb.bottom)
            if dist < best_dist:
                best_dist = dist
                best = child
    return best


def _fragment_caption_text(frag: ET.Element, parent: ET.Element | None) -> str:
    cap = find_fragment_caption(frag, parent)
    return "".join(cap.itertext()).strip() if cap is not None else ""


def _single_mol_group_caption(parent: ET.Element | None) -> str:
    """若 <fragment> 位于仅含单分子的 <group> 内，提取其主标题文本。"""
    if parent is None or parent.tag != "group":
        return ""
    if len(parent.findall("fragment")) != 1 or parent.findall("arrow"):
        return ""
    for child in parent:
        if child.tag == "t":
            txt = "".join(child.itertext()).strip()
            if txt:
                return txt
    return ""


def _build_selected_object(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> SelectedObject | None:
    eid = str(el.get("id") or "")
    parent = parent_map.get(el)
    parent_gid = str(parent.get("id") or "") if (parent is not None and parent.tag == "group") else ""

    if el.tag == "fragment":
        # 跳过 <n> 内部嵌的 superatom 子结构
        if parent is not None and parent.tag == "n":
            return None
        bbox = element_bbox(el)
        cent = _fragment_centroid(el)
        if cent is None and bbox is not None:
            cent = (bbox.cx, bbox.cy)
        smiles, site_order = _extract_fragment_semantics(el)
        label = _fragment_caption_text(el, parent)
        return SelectedObject(
            id=eid,
            kind="fragment",
            bbox=bbox,
            centroid=cent,
            smiles=smiles,
            label=label,
            parent_group_id=parent_gid,
            atom_count=len(el.findall("n")),
            site_order=site_order,
        )

    if el.tag == "t":
        # 跳过原子标签 <n><t>...</t></n>
        if parent is not None and parent.tag == "n":
            return None
        txt = "".join(el.itertext()).strip()
        bbox = element_bbox(el)
        tp = parse_floats(el.get("p"), 2)
        cent = (bbox.cx, bbox.cy) if bbox is not None else ((tp[0], tp[1]) if tp else None)
        return SelectedObject(
            id=eid,
            kind="text",
            bbox=bbox,
            centroid=cent,
            text=txt,
            parent_group_id=parent_gid,
        )

    if el.tag == "arrow":
        h = parse_floats(el.get("Head3D"), 2)
        t = parse_floats(el.get("Tail3D"), 2)
        bbox = element_bbox(el)
        length = math.hypot(h[0] - t[0], h[1] - t[1]) if (h and t) else None
        if h and t:
            cent = ((h[0] + t[0]) / 2.0, (h[1] + t[1]) / 2.0)
        elif bbox is not None:
            cent = (bbox.cx, bbox.cy)
        else:
            cent = None
        return SelectedObject(
            id=eid,
            kind="arrow",
            bbox=bbox,
            centroid=cent,
            length=length,
            parent_group_id=parent_gid,
        )

    return None


def inspect_canvas_objects(doc_cdxml: str) -> list[SelectedObject]:
    """按文档顺序采集整张画布中的所有可编辑对象（fragment / text / arrow）。"""
    root = _parse_cdxml_root(doc_cdxml)
    if root is None:
        return []
    parent_map = {child: parent for parent in root.iter() for child in parent}
    objects: list[SelectedObject] = []
    for el in root.iter():
        if el.tag in ("fragment", "t", "arrow"):
            obj = _build_selected_object(el, parent_map)
            if obj is not None:
                objects.append(obj)
    return objects


def _collect_matched_elements(
    root: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    direct_hits: set[ET.Element],
) -> list[ET.Element]:
    """将直接命中的节点（含 group / n / b）规整为有序的顶层可编辑对象列表。"""
    picked: set[ET.Element] = set()
    for el in direct_hits:
        if el.tag == "group":
            for sub in el.iter():
                if sub.tag in ("fragment", "t", "arrow"):
                    p = parent_map.get(sub)
                    if p is not None and p.tag == "n":
                        continue
                    picked.add(sub)
        elif el.tag in ("n", "b"):
            cur = parent_map.get(el)
            while cur is not None and cur.tag != "fragment":
                cur = parent_map.get(cur)
            if cur is not None:
                p = parent_map.get(cur)
                if p is not None and p.tag == "n":
                    cur = parent_map.get(p)
                    while cur is not None and cur.tag != "fragment":
                        cur = parent_map.get(cur)
                if cur is not None:
                    picked.add(cur)
        elif el.tag in ("fragment", "t", "arrow"):
            p = parent_map.get(el)
            if p is not None and p.tag == "n":
                continue
            picked.add(el)

    return [el for el in root.iter() if el in picked]


def inspect_selection(doc_cdxml: str | None, selection_cdxml: str | None) -> SelectionSnapshot:
    """采集当前 ChemDraw 选区的富信息（ID、类型、bbox、SMILES/文本/箭头长度）。"""
    if not selection_cdxml or not selection_cdxml.strip():
        return SelectionSnapshot()

    raw_ids = extract_selection_ids(selection_cdxml)
    doc_root = _parse_cdxml_root(doc_cdxml)
    if doc_root is None:
        sel_objs = inspect_canvas_objects(selection_cdxml)
        return SelectionSnapshot(
            objects=sel_objs,
            raw_selection_ids=raw_ids,
            matched_by="selection_only" if sel_objs else "none",
        )

    parent_map = {child: parent for parent in doc_root.iter() for child in parent}
    direct_hits: set[ET.Element] = set()
    matched_by = "none"

    if raw_ids:
        for el in doc_root.iter():
            if el.tag in ("group", "fragment", "n", "b", "t", "arrow") and el.get("id") in raw_ids:
                direct_hits.add(el)
        if direct_hits:
            matched_by = "id"

    if not direct_hits:
        direct_hits = _collect_targets_by_geometry(doc_root, selection_cdxml)
        if direct_hits:
            matched_by = "geometry"

    if not direct_hits:
        return SelectionSnapshot(raw_selection_ids=raw_ids, matched_by="none")

    ordered_els = _collect_matched_elements(doc_root, parent_map, direct_hits)
    objects: list[SelectedObject] = []
    for el in ordered_els:
        obj = _build_selected_object(el, parent_map)
        if obj is not None:
            objects.append(obj)
    return SelectionSnapshot(
        objects=objects,
        raw_selection_ids=raw_ids,
        matched_by=matched_by if objects else "none",
    )


def format_selection_context(snapshot: SelectionSnapshot | None) -> str:
    """将 SelectionSnapshot 格式化为紧凑且含 ID/SMILES/文本的上下文提示词。"""
    if snapshot is None or snapshot.is_empty:
        return ""
    if len(snapshot.objects) == 1 and snapshot.objects[0].kind == "fragment" and snapshot.objects[0].smiles:
        o = snapshot.objects[0]
        site_note = f"（含替换位点: {', '.join(o.site_order)}）" if o.site_order else ""
        lbl_note = f'，标签: "{o.label}"' if o.label else ""
        id_note = f"fragment#{o.id} " if o.id else ""
        return f"[选中的结构 {id_note}SMILES: {o.smiles}{site_note}{lbl_note}]"

    parts = [o.summary() for o in snapshot.objects]
    return f"[ChemDraw 选区: {'; '.join(parts)}]"

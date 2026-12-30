"""机理排版数据模型、常量定义与阶段拓扑排序。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..ir import normalize_mech_layout
from ..model import Rect
from ..prepare import Unit

MECH_TAG_NAME = "ChemChat_Mech"
MARGIN = 36.0


@dataclass
class MechAnnotationSpec:
    """已绑定的单个原语标注规格。"""

    symbol: str
    atom_map: int = 0
    species_index: int = 0
    position: str = "auto"


@dataclass
class MechCurvedArrowEndpoint:
    """电子推动弯箭头的起止端点规格（确定性定位到已落位原子/键中点）。"""

    kind: str = "atom"
    atom_map: int = 0
    bond_maps: tuple[int, int] | None = None
    smarts: str = ""
    smarts_index: int = 0
    smarts_index2: int | None = None
    site: str = ""
    species_index: int | None = None
    occurrence: int = 0


@dataclass
class MechCurvedArrowSpec:
    """机理阶段内的电子推动弯箭头规格（双电子全箭头 / 单电子鱼钩半箭头）。"""

    from_ep: MechCurvedArrowEndpoint
    to_ep: MechCurvedArrowEndpoint
    electrons: int = 2
    arrow_head: str = "full"
    side: str = "auto"
    curvature: float | None = None
    label: str = ""


@dataclass
class MechStageSpec:
    """机理排版中的单个阶段（已解析为 Unit 列表）。"""

    id: str
    kind: str = "species"
    units: list[Unit] = field(default_factory=list)
    unit_coeffs: list[int] = field(default_factory=list)
    label: str = ""
    sublabel: str = ""
    annotations: list[MechAnnotationSpec] = field(default_factory=list)
    curved_arrows: list[MechCurvedArrowSpec] = field(default_factory=list)
    bracket_charge: str = ""
    show_formal_charges: bool = True
    show_radicals: bool = True
    coord_template: str = ""
    template_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MechArrowSpec:
    """机理排版中的阶段间箭头规格。"""

    from_stage: str
    to_stage: str
    arrow_type: str = "single"
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    branch: str = ""


@dataclass
class MechanismScheme:
    """反应机理完整排版输入。"""

    stages: list[MechStageSpec]
    arrows: list[MechArrowSpec] = field(default_factory=list)
    layout: str = "linear"
    title: str = ""
    arrow_len: float = 50.0
    gap: float = 12.0
    plus_gap: float = 12.0
    charge_style: str = ""
    expand_walden_3d: bool = False


@dataclass
class MechanismLayoutResult:
    """机理排版输出与几何元数据（供绘图、SessionMemory 与测试断言使用）。"""

    cdxml: str
    rect: Rect
    stage_boxes: dict[str, Rect]
    atom_coords: dict[str, dict[int, tuple[float, float]]]
    drawn_units: list[Unit]
    layout_mode: str
    warnings: list[str] = field(default_factory=list)


def _assign_columns(stages: list[MechStageSpec], arrows: list[MechArrowSpec]) -> dict[str, int]:
    ids = [st.id for st in stages]
    id_set = set(ids)
    out_adj: dict[str, list[str]] = {sid: [] for sid in ids}
    in_deg: dict[str, int] = {sid: 0 for sid in ids}
    for ar in arrows:
        if ar.from_stage in id_set and ar.to_stage in id_set:
            out_adj[ar.from_stage].append(ar.to_stage)
            in_deg[ar.to_stage] += 1

    col: dict[str, int] = {sid: 0 for sid in ids}
    q: deque[str] = deque(sid for sid in ids if in_deg[sid] == 0)
    if not q and ids:
        q.append(ids[0])
    visits: dict[str, int] = {sid: 0 for sid in ids}
    max_visits = max(4, len(ids) * 2)
    while q:
        u = q.popleft()
        for v in out_adj[u]:
            if col[v] < col[u] + 1 and visits[v] < max_visits:
                col[v] = col[u] + 1
                visits[v] += 1
                q.append(v)
    return col


def _order_stages_and_mode(scheme: MechanismScheme) -> tuple[list[MechStageSpec], str]:
    """确定机理阶段的排版模式（linear/branched/gallery）与发射顺序。"""
    if not scheme.stages:
        return [], "linear"
    stage_map = {st.id: st for st in scheme.stages}
    out_edges: dict[str, list[MechArrowSpec]] = {st.id: [] for st in scheme.stages}
    in_deg: dict[str, int] = {st.id: 0 for st in scheme.stages}
    for ar in scheme.arrows:
        if ar.from_stage in stage_map and ar.to_stage in stage_map:
            out_edges[ar.from_stage].append(ar)
            in_deg[ar.to_stage] += 1

    mode = normalize_mech_layout(scheme.layout)
    if mode == "gallery":
        return list(scheme.stages), "gallery"
    all_coord_stages = len(scheme.stages) >= 2 and all(
        bool(st.coord_template)
        or any(bool(getattr(u.mol, "coord_tag", "")) for u in st.units)
        for st in scheme.stages
    )
    if not scheme.arrows and all_coord_stages:
        return list(scheme.stages), "gallery"
    if any(len(v) >= 2 for v in out_edges.values()) or any(v >= 2 for v in in_deg.values()):
        mode = "branched"

    if mode == "branched":
        # 拓扑列序优先，保证 XML 与 drawn_units 顺序确定且一致
        col = _assign_columns(scheme.stages, scheme.arrows)
        ordered = sorted(
            scheme.stages,
            key=lambda st: (col.get(st.id, 0), scheme.stages.index(st)),
        )
        return ordered, "branched"

    # 线性模式：沿链序（若无完整链则保持原始顺序）
    if not scheme.arrows:
        return list(scheme.stages), "linear"
    roots = [st.id for st in scheme.stages if in_deg[st.id] == 0]
    start_id = roots[0] if roots else scheme.stages[0].id
    ordered_ids: list[str] = []
    seen: set[str] = set()
    cur: str | None = start_id
    while cur is not None and cur not in seen:
        seen.add(cur)
        ordered_ids.append(cur)
        nxts = out_edges.get(cur) or []
        cur = nxts[0].to_stage if nxts else None
    for st in scheme.stages:
        if st.id not in seen:
            ordered_ids.append(st.id)
    return [stage_map[sid] for sid in ordered_ids], "linear"


def mechanism_drawn_units(scheme: MechanismScheme) -> list[Unit]:
    """按 XML 发射顺序返回机理图中所有非占位符 Unit（供 default_checker 1:1 核对）。"""
    ordered, _ = _order_stages_and_mode(scheme)
    out: list[Unit] = []
    for st in ordered:
        for u in st.units:
            if not u.is_placeholder and u.mol.atoms:
                out.append(u)
    return out

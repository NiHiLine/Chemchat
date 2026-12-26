"""双循环拓扑规范化、耦合桥识别与初始角寻优（chemchat.cycle.bridge_norm）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

from ..ir import (
    dedupe_cycle_reagents,
    normalize_bridge_coupling_mode,
    normalize_cycle_direction,
)
from ..model import Rect
from .model import (
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleSubLoopSpec,
    _ET_BRIDGE_TEXT_RE,
    _REDOX_EDGE_HINT_RE,
    _visible_units,
)
from .richtext_ext import _normalize_cycle_text


@dataclass
class _SolvedLoop:
    """局部坐标系 (中心 0, 0) 下已完成防碰撞求解的单个催化循环。"""

    spec: CycleSubLoopSpec
    direction: str
    edges: list[CycleEdgeSpec]
    radius: float
    angles: list[float]
    core_boxes: list[Rect]
    arc_spans: list[tuple[float, float]]
    node_displays: list[tuple[str, str, str]]
    node_main_lines: list[list[str]]
    node_outer_rects: list[Rect]
    node_outer_by_node: list[list[Rect]]
    node_outer_items: list[list[tuple[float, float, str, str, float, bool, Rect]]]
    center_lines: list[str]
    center_sub_lines: list[str]
    center_rect: Rect | None
    edge_lines_list: list[list[str]]
    branch_meta: list[dict]
    r_b: float
    off_cycle_meta: list[dict]
    off_cycle_boxes: list[Rect]
    all_rects: list[Rect]
    local_bounds: Rect
    warnings: list[str]
    main_arc_pts_list: list[list[tuple[float, float]]] = field(default_factory=list)
    placed_branch_boxes: list[Rect] = field(default_factory=list)
    placed_edge_label_rects: list[Rect] = field(default_factory=list)
    off_cycle_reag_boxes: list[Rect] = field(default_factory=list)
    branch_arc_pts_list: list[list[tuple[float, float]]] = field(default_factory=list)


_RADICAL_BRIDGE_TEXT_RE = re.compile(r"(?:\u2022|自由基|radical)", re.IGNORECASE)
_RADICAL_TOKEN_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9\u2022])"
    r"(?:\u2022[A-Za-z0-9_()\[\]+\-]+|[A-Za-z0-9_()\[\]+\-]+\u2022)"
    r"(?![A-Za-z0-9\u2022])"
)
_NON_REDOX_BRIDGE_EDGE_RE = re.compile(
    r"(?:还原消除|氧化加成|自由基捕获|甲基捕获|捕获|光激发|激发|"
    r"reductive\s+elimination|oxidative\s+addition|radical\s+capture|capture|photoexcitation|excitation)",
    re.IGNORECASE,
)
_QUENCH_EDGE_RE = re.compile(r"(?:还原[淬猝]灭|[淬猝]灭|quench|生成.*(?:自由基|\u2022))", re.IGNORECASE)
_CAPTURE_EDGE_RE = re.compile(r"(?:自由基捕获|甲基捕获|自由基加成|捕获|capture|radical\s+addition)", re.IGNORECASE)


def _is_radical_transfer_bridge(br: CycleBridgeSpec) -> bool:
    """判断桥接是否为自由基转移桥接（如 CH3• / R• / 自由基转移 / SET 生成 CH3•）。"""
    if br.kind == "shared_node":
        return False
    combined = f"{br.label or ''} {' '.join(br.reagents or [])}"
    return bool(_RADICAL_BRIDGE_TEXT_RE.search(combined))


def _is_electron_transfer_bridge(br: CycleBridgeSpec) -> bool:
    """判断桥接是否为纯电子转移 / 氧化还原桥接（如 SET / e- / 单电子转移 / electron_transfer）。"""
    if br.kind == "shared_node" or _visible_units(br.units) or _is_radical_transfer_bridge(br):
        return False
    cmode = normalize_bridge_coupling_mode(br.coupling_mode, raw_kind=br.kind, label=br.label)
    if cmode == "electron_transfer":
        return True
    combined = f"{br.label or ''} {' '.join(br.reagents or [])}"
    return bool(_ET_BRIDGE_TEXT_RE.search(combined))


def _loop_edge_text(loop: CycleSubLoopSpec, e_idx: int) -> str:
    if not loop.edges or not (0 <= e_idx < len(loop.edges)):
        return ""
    ed = loop.edges[e_idx]
    return f"{ed.label or ''} {' '.join(ed.reagents or [])}"


def _loop_node_text(loop: CycleSubLoopSpec, n_idx: int) -> str:
    if not loop.nodes or not (0 <= n_idx < len(loop.nodes)):
        return ""
    nd = loop.nodes[n_idx]
    return f"{nd.unit.name or ''} {nd.outer_label or ''} {nd.outer_sublabel or ''}"


def _find_redox_regen_edge(loop: CycleSubLoopSpec, *, exclude_edges: set[int] | None = None) -> int | None:
    """在子环中定位真实氧化还原催化剂再生弧段（如 SET 还原 / Ni(I)->Ni(0) / SET 氧化 / Ir(II)->Ir(III)）。"""
    n = len(loop.nodes)
    if n <= 0:
        return None
    excl = exclude_edges or set()
    # 1. 优先通过边标签匹配明确的非猝灭氧化还原/再生边
    for e_idx in range(n):
        if e_idx in excl:
            continue
        txt = _loop_edge_text(loop, e_idx)
        if _REDOX_EDGE_HINT_RE.search(txt) and not _NON_REDOX_BRIDGE_EDGE_RE.search(txt) and not _QUENCH_EDGE_RE.search(txt):
            return e_idx
    # 2. 次优：通过相邻节点氧化态跃迁匹配 Ni(I)->Ni(0) 或 Ir(II)/Ir(IV)->Ir(III)（非 *Ir）
    for e_idx in range(n):
        if e_idx in excl:
            continue
        t_from = _loop_node_text(loop, e_idx)
        t_to = _loop_node_text(loop, (e_idx + 1) % n)
        is_ni_regen = bool(re.search(r"\bNi\s*\(\s*I\s*\)|\bNi\s*\(\s*1\s*\)", t_from)) and bool(
            re.search(r"\bNi\s*\(\s*0\s*\)", t_to)
        )
        is_ir_regen = bool(re.search(r"\bIr\s*\(\s*(?:II|IV)\s*\)|PC\u2022[-−]", t_from)) and bool(
            re.search(r"\bIr\s*\(\s*III\s*\)|\bPC\b", t_to) and "*" not in t_to
        )
        if is_ni_regen or is_ir_regen:
            return e_idx
    return None


def _find_quenching_edge(loop: CycleSubLoopSpec) -> int | None:
    """定位光催化环中的还原/氧化猝灭（生成自由基）弧段，如 *Ir(III) -> Ir(II)。"""
    n = len(loop.nodes)
    if n <= 0:
        return None
    for e_idx in range(n):
        if _QUENCH_EDGE_RE.search(_loop_edge_text(loop, e_idx)):
            return e_idx
    for e_idx in range(n):
        t_from = _loop_node_text(loop, e_idx)
        t_to = _loop_node_text(loop, (e_idx + 1) % n)
        if "*" in t_from and re.search(r"\bIr\s*\(\s*(?:II|IV)\s*\)|PC\u2022", t_to):
            return e_idx
    return None


def _find_radical_capture_edge(loop: CycleSubLoopSpec) -> int | None:
    """定位过渡金属环中的自由基捕获弧段（如 自由基捕获 / 甲基捕获 / Ni(II) -> Ni(III)）。"""
    n = len(loop.nodes)
    if n <= 0:
        return None
    for e_idx in range(n):
        if _CAPTURE_EDGE_RE.search(_loop_edge_text(loop, e_idx)):
            return e_idx
    for e_idx in range(n):
        t_from = _loop_node_text(loop, e_idx)
        t_to = _loop_node_text(loop, (e_idx + 1) % n)
        if re.search(r"\bNi\s*\(\s*II\s*\)", t_from) and re.search(r"\bNi\s*\(\s*III\s*\)", t_to):
            return e_idx
    return None


def _map_redox_node_to_edge(
    loop: CycleSubLoopSpec,
    node_idx: int,
    *,
    require_explicit_redox_edge: bool = False,
) -> int | None:
    """将 SET/氧化还原桥接的节点引用映射为该节点相邻的氧化还原弧段（默认优先出发弧 node_idx -> (node_idx+1)%n）。"""
    n = len(loop.nodes)
    if n <= 0:
        return None if require_explicit_redox_edge else 0
    out_e = node_idx % n
    in_e = (node_idx - 1) % n
    edges = loop.edges
    if not edges or len(edges) != n:
        return None if require_explicit_redox_edge else out_e

    out_is_redox = bool(_REDOX_EDGE_HINT_RE.search(_loop_edge_text(loop, out_e)))
    in_is_redox = bool(_REDOX_EDGE_HINT_RE.search(_loop_edge_text(loop, in_e)))
    if out_is_redox:
        return out_e
    if in_is_redox:
        return in_e
    if require_explicit_redox_edge:
        return None
    return out_e


def _extract_radical_branch_label(br: CycleBridgeSpec) -> str:
    """从自由基转移桥接提取标准自由基物种标签（如 CH3• / •CH3 / R•）。"""
    for raw in [br.label or "", *(br.reagents or [])]:
        norm = _normalize_cycle_text(raw)
        m = _RADICAL_TOKEN_EXTRACT_RE.search(norm)
        if m:
            return m.group(0)
    return "R\u2022"


def _edge_has_radical_branch(branches: list[CycleBranchSpec], rad_label: str) -> bool:
    """检查支路列表中是否已存在匹配的自由基物种（如 CH3• / •CH3 / Me• / R•）。"""
    rad_norm = _normalize_cycle_text(rad_label).replace(" ", "").lower()
    rad_core = rad_norm.replace("\u2022", "")
    for br in branches:
        raw = " ".join(
            [br.text or ""]
            + [f"{u.mol.name or ''} {u.query or ''}" for u in br.units]
        )
        norm_disp = _normalize_cycle_text(raw)
        norm = norm_disp.replace(" ", "").lower()
        if not norm:
            continue
        if "\u2022" in norm:
            br_core = norm.replace("\u2022", "")
            if (
                br_core == rad_core
                or (br_core in ("r", "me", "ch3") and rad_core in ("r", "me", "ch3"))
                or bool(_RADICAL_TOKEN_EXTRACT_RE.search(norm_disp))
            ):
                return True
        if "自由基" in norm or "radical" in norm:
            return True
    return False


def _normalize_dual_bridges_for_layout(
    cycles: list[CycleSubLoopSpec],
    bridges: list[CycleBridgeSpec],
) -> list[CycleBridgeSpec]:
    """统一规范双催化循环桥接：
    1. 去除桥接 reagents 中与主标签重复的词元（如 label='单电子转移 (SET)' + reagents=['SET']）；
    2. SET 电子转移桥接自动映射为 arc-to-arc 氧化还原耦合，并将误连到 还原消除/氧化加成/自由基捕获/光激发 的端点自动吸附到真实氧化还原再生弧；
    3. 自由基转移桥接（CH3• / R• / 自由基）自动将误连节点/弧段吸附到 还原淬灭 -> 自由基捕获 弧段；
       若吸附后的捕获弧位于右环外侧（非面向中央通道），则将其转为成对环外支路（淬灭 leaving + 捕获 entering）并移除中央死路直箭头。
    """
    node_pair_keys = {
        (br.from_cycle, br.from_node, br.to_cycle, br.to_node)
        for br in bridges
        if br.from_edge is None and br.to_edge is None and br.from_node is not None and br.to_node is not None
    }
    multi_bridge = len(bridges) >= 2
    rad_used_edges: dict[int, set[int]] = {}
    resolved: list[CycleBridgeSpec] = []

    # 第一遍先解析自由基转移桥并记录其占用的淬灭/捕获弧，便于第二遍 SET 桥精准避开淬灭弧落到再生弧
    prelim: list[tuple[bool, CycleBridgeSpec]] = []
    for br in bridges:
        clean_reag = dedupe_cycle_reagents(br.label, br.reagents)
        if _is_radical_transfer_bridge(br):
            fe, fn = br.from_edge, br.from_node
            te, tn = br.to_edge, br.to_node
            if 0 <= br.from_cycle < len(cycles):
                floop = cycles[br.from_cycle]
                cur_ftxt = _loop_edge_text(floop, fe) if fe is not None else ""
                if fe is None or not _QUENCH_EDGE_RE.search(cur_ftxt):
                    qe = _find_quenching_edge(floop)
                    if qe is not None:
                        fe, fn = qe, None
            if 0 <= br.to_cycle < len(cycles):
                tloop = cycles[br.to_cycle]
                cur_ttxt = _loop_edge_text(tloop, te) if te is not None else ""
                if te is None or not _CAPTURE_EDGE_RE.search(cur_ttxt):
                    ce = _find_radical_capture_edge(tloop)
                    if ce is not None:
                        te, tn = ce, None
            if fe is not None:
                rad_used_edges.setdefault(br.from_cycle, set()).add(fe)
            if te is not None:
                rad_used_edges.setdefault(br.to_cycle, set()).add(te)
            prelim.append(
                (
                    True,
                    CycleBridgeSpec(
                        kind=br.kind,
                        from_cycle=br.from_cycle,
                        from_node=fn,
                        from_edge=fe,
                        to_cycle=br.to_cycle,
                        to_node=tn,
                        to_edge=te,
                        label=br.label,
                        reagents=clean_reag,
                        arrow_type=br.arrow_type,
                        units=list(br.units),
                        coupling_mode=br.coupling_mode,
                    ),
                )
            )
        else:
            prelim.append((False, br))

    for is_rad, br in prelim:
        if is_rad:
            resolved.append(br)
            continue
        clean_reag = dedupe_cycle_reagents(br.label, br.reagents)
        is_opposing_pair = (
            br.from_edge is None
            and br.to_edge is None
            and br.from_node is not None
            and br.to_node is not None
            and (br.to_cycle, br.to_node, br.from_cycle, br.from_node) in node_pair_keys
        )
        if _is_electron_transfer_bridge(br) and not is_opposing_pair:
            fe = br.from_edge
            fn = br.from_node
            te = br.to_edge
            tn = br.to_node
            if fe is None and fn is not None and 0 <= br.from_cycle < len(cycles):
                mapped_fe = _map_redox_node_to_edge(
                    cycles[br.from_cycle], fn, require_explicit_redox_edge=multi_bridge
                )
            else:
                mapped_fe = fe
            if te is None and tn is not None and 0 <= br.to_cycle < len(cycles):
                mapped_te = _map_redox_node_to_edge(
                    cycles[br.to_cycle], tn, require_explicit_redox_edge=multi_bridge
                )
            else:
                mapped_te = te
            if (not multi_bridge) or (mapped_fe is not None and mapped_te is not None):
                if fe is None and mapped_fe is not None:
                    fe = mapped_fe
                    fn = None
                if te is None and mapped_te is not None:
                    te = mapped_te
                    tn = None
            # 语义拓扑自动吸附：SET 桥若指向非氧化还原步（如 还原消除/氧化加成/自由基捕获/光激发），自动吸附到真实氧化还原再生弧
            if 0 <= br.to_cycle < len(cycles):
                tloop = cycles[br.to_cycle]
                if te is not None and _NON_REDOX_BRIDGE_EDGE_RE.search(_loop_edge_text(tloop, te)):
                    snapped_te = _find_redox_regen_edge(tloop, exclude_edges=rad_used_edges.get(br.to_cycle))
                    if snapped_te is not None:
                        te, tn = snapped_te, None
            if 0 <= br.from_cycle < len(cycles):
                floop = cycles[br.from_cycle]
                ftxt = _loop_edge_text(floop, fe) if fe is not None else ""
                if fe is not None and (
                    _NON_REDOX_BRIDGE_EDGE_RE.search(ftxt)
                    or (fe in rad_used_edges.get(br.from_cycle, set()))
                ):
                    snapped_fe = _find_redox_regen_edge(floop, exclude_edges=rad_used_edges.get(br.from_cycle))
                    if snapped_fe is not None:
                        fe, fn = snapped_fe, None
            resolved.append(
                CycleBridgeSpec(
                    kind=br.kind,
                    from_cycle=br.from_cycle,
                    from_node=fn,
                    from_edge=fe,
                    to_cycle=br.to_cycle,
                    to_node=tn,
                    to_edge=te,
                    label=br.label,
                    reagents=clean_reag,
                    arrow_type=br.arrow_type,
                    units=list(br.units),
                    coupling_mode=br.coupling_mode,
                )
            )
        else:
            resolved.append(
                CycleBridgeSpec(
                    kind=br.kind,
                    from_cycle=br.from_cycle,
                    from_node=br.from_node,
                    from_edge=br.from_edge,
                    to_cycle=br.to_cycle,
                    to_node=br.to_node,
                    to_edge=br.to_edge,
                    label=br.label,
                    reagents=clean_reag,
                    arrow_type=br.arrow_type,
                    units=list(br.units),
                    coupling_mode=br.coupling_mode,
                )
            )

    if len(cycles) >= 2 and resolved:
        non_rad_bridges = [b for b in resolved if not _is_radical_transfer_bridge(b)]
        ref_bridges = non_rad_bridges if non_rad_bridges else resolved
        t0_0 = _choose_dual_loop_start_angle(cycles[0], 0, ref_bridges)
        left_y_sin: float | None = None
        if ref_bridges:
            n_l0 = len(cycles[0].nodes)
            s_dir_0 = 1.0 if normalize_cycle_direction(cycles[0].direction) == "cw" else -1.0
            step_0 = (2.0 * math.pi / n_l0) if n_l0 > 0 else 0.0
            l0_sins: list[float] = []
            for br_i in ref_bridges:
                if br_i.from_cycle == 0:
                    if br_i.from_edge is not None:
                        l0_sins.append(math.sin(t0_0 + s_dir_0 * step_0 * (br_i.from_edge + 0.5)))
                    elif br_i.from_node is not None:
                        l0_sins.append(math.sin(t0_0 + s_dir_0 * step_0 * br_i.from_node))
                if br_i.to_cycle == 0:
                    if br_i.to_edge is not None:
                        l0_sins.append(math.sin(t0_0 + s_dir_0 * step_0 * (br_i.to_edge + 0.5)))
                    elif br_i.to_node is not None:
                        l0_sins.append(math.sin(t0_0 + s_dir_0 * step_0 * br_i.to_node))
            if l0_sins:
                left_y_sin = sum(l0_sins) / len(l0_sins)
        t0_1 = _choose_dual_loop_start_angle(cycles[1], 1, ref_bridges, target_y_sin=left_y_sin)
        t0_by_loop = [t0_0, t0_1]

        def _edge_facing_cos(c_idx: int, e_idx: int | None) -> float | None:
            if e_idx is None or not (0 <= c_idx < 2):
                return None
            cyc = cycles[c_idx]
            n_c = len(cyc.nodes)
            if n_c <= 0 or not (0 <= e_idx < n_c):
                return None
            s_dir_c = 1.0 if normalize_cycle_direction(cyc.direction) == "cw" else -1.0
            step_c = 2.0 * math.pi / n_c
            mid_ang = t0_by_loop[c_idx] + s_dir_c * step_c * (e_idx + 0.5)
            facing_x = 1.0 if c_idx == 0 else -1.0
            return math.cos(mid_ang) * facing_x

        filtered: list[CycleBridgeSpec] = []
        for br in resolved:
            if (
                _is_radical_transfer_bridge(br)
                and not _visible_units(br.units)
                and br.from_edge is not None
                and br.to_edge is not None
            ):
                to_cos = _edge_facing_cos(br.to_cycle, br.to_edge)
                from_cos = _edge_facing_cos(br.from_cycle, br.from_edge)
                is_non_facing = (to_cos is not None and to_cos <= 0.20) or (from_cos is not None and from_cos <= -0.20)
                if is_non_facing:
                    rad_label = _extract_radical_branch_label(br)
                    if 0 <= br.from_cycle < len(cycles):
                        f_edges = cycles[br.from_cycle].edges
                        if f_edges and 0 <= br.from_edge < len(f_edges):
                            f_ed = f_edges[br.from_edge]
                            if not _edge_has_radical_branch(f_ed.leaving, rad_label):
                                f_ed.leaving = list(f_ed.leaving) + [CycleBranchSpec(direction="out", text=rad_label)]
                    if 0 <= br.to_cycle < len(cycles):
                        t_edges = cycles[br.to_cycle].edges
                        if t_edges and 0 <= br.to_edge < len(t_edges):
                            t_ed = t_edges[br.to_edge]
                            if not _edge_has_radical_branch(t_ed.entering, rad_label):
                                t_ed.entering = list(t_ed.entering) + [CycleBranchSpec(direction="in", text=rad_label)]
                    continue
            filtered.append(br)
        resolved = filtered

    return resolved


def _choose_dual_loop_start_angle(
    loop: CycleSubLoopSpec,
    loop_idx: int,
    bridges: list[CycleBridgeSpec],
    *,
    target_y_sin: float | None = None,
) -> float:
    """双循环先定耦合面再定相位：保证被 bridges 引用的耦合弧段/节点正对中央通道（cos_face >= 0.55）。"""
    if loop.start_angle_deg is not None:
        return math.radians(loop.start_angle_deg)
    default_theta0 = -math.pi / 2.0
    n = len(loop.nodes)
    if n < 2 or not bridges:
        return default_theta0

    direction = normalize_cycle_direction(loop.direction)
    s_dir = 1.0 if direction == "cw" else -1.0
    step_angle = 2.0 * math.pi / n
    facing_x = 1.0 if loop_idx == 0 else -1.0

    anchors: list[tuple[bool, float]] = []
    for br in bridges:
        if br.from_cycle == loop_idx:
            if br.from_edge is not None:
                anchors.append((True, float(br.from_edge) + 0.5))
            elif br.from_node is not None:
                anchors.append((False, float(br.from_node)))
        if br.to_cycle == loop_idx:
            if br.to_edge is not None:
                anchors.append((True, float(br.to_edge) + 0.5))
            elif br.to_node is not None:
                anchors.append((False, float(br.to_node)))
    if not anchors:
        return default_theta0

    def _score(t0: float) -> float:
        return sum(math.cos(t0 + s_dir * step_angle * off) * facing_x for _, off in anchors) / len(anchors)

    def _mean_sin(t0: float) -> float:
        return sum(math.sin(t0 + s_dir * step_angle * off) for _, off in anchors) / len(anchors)

    default_score = _score(default_theta0)
    has_edge_anchor = any(is_e for is_e, _ in anchors)
    default_y_ok = True
    if has_edge_anchor and target_y_sin is not None and len(anchors) == 1:
        # 若另一环的面对弧明显处于相反垂直半球，则检查是否需要旋转以对齐同一垂直半球
        if abs(target_y_sin) >= 0.45 and abs(_mean_sin(default_theta0)) >= 0.45 and (_mean_sin(default_theta0) * target_y_sin < 0.0):
            default_y_ok = False
    if (has_edge_anchor and default_score >= 0.55 and default_y_ok) or (not has_edge_anchor and default_score >= -0.15):
        return default_theta0

    best_t0 = default_theta0
    best_key: tuple[int, float] = (-1, -1e9)
    oc_nodes = {oc.node_index for oc in loop.off_cycle}
    cand_degs = (
        0, -30, 30, -60, 60, -90, 90, -120, 120, -150, 150, 180,
        -15, 15, -45, 45, -75, 75, -105, 105, -135, 135, -165, 165,
    )
    for deg in cand_degs:
        cand_t0 = default_theta0 + math.radians(deg)
        sc = _score(cand_t0)
        meets_face = 1 if sc >= 0.55 else 0
        oc_vert_bonus = (
            0.35 * sum(abs(math.sin(cand_t0 + s_dir * step_angle * ni)) for ni in oc_nodes) / len(oc_nodes)
            if oc_nodes
            else 0.0
        )
        y_align_bonus = (
            -0.30 * abs(_mean_sin(cand_t0) - target_y_sin)
            if target_y_sin is not None
            else 0.0
        )
        fine_pen = 0.02 if (deg % 30 != 0) else 0.0
        obj = sc + oc_vert_bonus + y_align_bonus - fine_pen - 0.0005 * abs(deg)
        cand_key = (meets_face, obj)
        if cand_key > best_key:
            best_key = cand_key
            best_t0 = cand_t0
    return best_t0

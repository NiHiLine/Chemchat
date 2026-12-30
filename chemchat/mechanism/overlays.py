"""原子标签包围盒、部分键延展、叠符防碰撞方向求解与坐标缩放辅助。"""
from __future__ import annotations

from xml.sax.saxutils import escape
import math

from ..cdxml import _fmt, _wrap_width
from ..coord_templates import COORD_TAG_NAME
from ..geom.metrics import FACE_FORMULA, measure_run_width
from ..ir import normalize_charge_style
from ..labels import isolated_atom_formula, needs_label
from ..model import Atom2D, Mol2D, Rect
from ..prepare import Unit
from ..reactions import _format_chem_label
from ..richtext import FACE_PLAIN, mech_symbol_runs, runs_to_cdxml
from ..selfcheck import _SYMBOLS
from ..tidy import text_width
from ..xml_emit.doc import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID
from .model import MECH_TAG_NAME, MechAnnotationSpec


def _mech_tag(tid: int, value: str) -> str:
    return (
        f'<objecttag id="{tid}" TagType="String" Visible="no" Persistent="yes" '
        f'Name="{MECH_TAG_NAME}" Value="{escape(value)}"/>'
    )


def _coord_tag(tid: int, value: str) -> str:
    return (
        f'<objecttag id="{tid}" TagType="String" Visible="no" Persistent="yes" '
        f'Name="{COORD_TAG_NAME}" Value="{escape(value)}"/>'
    )


def _mech_symbol_el(
    tid: int,
    x: float,
    y: float,
    symbol_kind: str,
    fs: float,
    ids,
    *,
    tag_value: str,
    just: str = "Center",
    base_face: int = FACE_PLAIN,
) -> str:
    """严格复用 richtext.mech_symbol_runs 生成机理符号 <t>，并附带 ChemChat_Mech 标签。"""
    runs = mech_symbol_runs(symbol_kind, base_face=base_face)
    inner = runs_to_cdxml(
        runs,
        FONT_ID,
        fs,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    plain = "".join(t for t, _ in runs)
    tag = _mech_tag(next(ids), tag_value)
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(plain, fs)}" InterpretChemically="no">'
        f"{inner}{tag}</t>"
    )


def _symbol_graphic_el(
    gid: int,
    cx: float,
    cy: float,
    symbol_type: str,
    radius: float,
    attr: str,
    target_atom_id: int,
    ids,
    *,
    tag_value: str,
) -> str:
    """生成 ChemDraw 原生 <graphic GraphicType="Symbol"> + <represent>（用于电荷圆圈与自由基电子点）。"""
    tag = _mech_tag(next(ids), tag_value)
    return (
        f'<graphic id="{gid}" BoundingBox="{_fmt(cx)} {_fmt(cy)} {_fmt(cx - radius)} {_fmt(cy)}" '
        f'IgnoreWarnings="yes" GraphicType="Symbol" SymbolType="{symbol_type}">'
        f'<represent attribute="{attr}" object="{target_atom_id}"/>'
        f"{tag}</graphic>"
    )


def _formula_text_width(text: str, fs: float) -> float:
    """基于 chemchat.geom.metrics 计算原子公式标签的精确排版宽度（pt，支持 CJK/下标/窄字母）。"""
    if not text:
        return 0.0
    return measure_run_width(text, font_name="Arial", font_size=fs, face=FACE_FORMULA)


def _dist_to_rect(x: float, y: float, r: Rect) -> float:
    dx = max(r.left - x, 0.0, x - r.right)
    dy = max(r.top - y, 0.0, y - r.bottom)
    return math.hypot(dx, dy)


def _charge_sign_str(charge: int) -> str:
    if not charge:
        return ""
    mag = str(abs(charge)) if abs(charge) > 1 else ""
    return mag + ("+" if charge > 0 else "\u2212")


def _atom_label_box(
    ax: float,
    ay: float,
    a: Atom2D,
    has_nbr: bool,
    label_info: tuple[str, str, float] | None,
    fs: float,
    *,
    native_labels: bool = True,
    force_label: bool = False,
    has_cov_nbr: bool | None = None,
    charge_style: str = "superscript",
    eff_charge: int | None = None,
    vertical_h_stack: int = 0,
) -> Rect | None:
    if has_cov_nbr is None:
        has_cov_nbr = has_nbr
    q = a.charge if eff_charge is None else eff_charge
    custom_lbl = (getattr(a, "label", "") or "").strip()
    if custom_lbl:
        just = label_info[1] if label_info is not None else "Center"
        h = fs * 0.95
        half = fs * 0.36
        pad_r = fs * 0.06
        chg_w = (fs * 0.42 * len(_charge_sign_str(q))) if (abs(q) >= 2) else 0.0
        w = max(fs * 0.65, _formula_text_width(custom_lbl, fs)) + chg_w
        sub_drop = fs * 0.16 if any(ch.isdigit() for ch in custom_lbl) else 0.0
        if just == "Right":
            return Rect(ax + half - w - pad_r, ay - h * 0.55, ax + half, ay + h * 0.45 + sub_drop)
        if just == "Center":
            return Rect(ax - w / 2.0, ay - h * 0.55, ax + w / 2.0, ay + h * 0.45 + sub_drop)
        return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)
    if not force_label:
        if not needs_label(a, has_nbr):
            return None
        if a.z == 6 and has_nbr and a.charge != 0:
            # 已成键带电荷裸碳（如 t-Bu+、Et+）不渲染文字标签，返回 None 避免电荷外推过远
            return None
    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
    h = fs * 0.95
    half = fs * 0.36
    pad_r = fs * 0.06
    add_sup = bool(abs(q) >= 2)
    chg_w = (fs * 0.42 * len(_charge_sign_str(q))) if add_sup else 0.0
    if native_labels and not has_nbr and not force_label:
        # 孤立多字符原子（如 H3O+、H2O、HO-、NH2-、Br-、CH3•）按左对齐横向展开，O/S/卤素恒为 H 在前
        txt = isolated_atom_formula(a.z, sym, a.h)
        w = max(fs * 0.65, _formula_text_width(txt, fs)) + chg_w
        sub_drop = fs * 0.16 if any(ch.isdigit() for ch in txt) else 0.0
        return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)
    if native_labels and vertical_h_stack != 0 and a.h >= 1 and has_nbr and not force_label:
        # ChemDraw 原生排版中，内部含氢带电杂原子（如 [OH+]、[NH+]、[NH2+]）会将隐式 H 竖直堆叠在原子正下方/正上方
        sym_w = max(fs * 0.65, _formula_text_width(sym, fs))
        h_txt = "H" if a.h == 1 else f"H{a.h}"
        h_w = _formula_text_width(h_txt, fs)
        half_s = max(fs * 0.39, sym_w * 0.5)
        left = ax - half_s
        right = max(ax + half_s, ax - sym_w * 0.5 + h_w)
        if vertical_h_stack > 0:
            return Rect(left, ay - h * 0.55, right, ay + 1.65 * fs)
        return Rect(left, ay - 1.65 * fs, right, ay + h * 0.45)

    if label_info is not None:
        text, just, _ = label_info
    else:
        text = isolated_atom_formula(a.z, sym, a.h) if not has_nbr else (f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym))
        just = "Left"

    # 无任何 XML <b> 键的孤立原子按 Left 对齐渲染
    if not has_nbr:
        just = "Left"

    min_w = 2.0 if (native_labels and has_nbr and not force_label and not custom_lbl and a.h == 0) else (fs * 0.65)
    w = max(min_w, _formula_text_width(text, fs)) + chg_w
    sub_drop = fs * 0.16 if any(ch.isdigit() for ch in text) else 0.0
    if just == "Right":
        return Rect(ax + half - w - pad_r, ay - h * 0.55, ax + half, ay + h * 0.45 + sub_drop)
    if just == "Center":
        return Rect(ax - w / 2.0, ay - h * 0.55, ax + w / 2.0, ay + h * 0.45 + sub_drop)
    return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)


def _explicit_carbon_labels(mol: Mol2D, fs: float) -> dict[int, tuple[str, str, float]]:
    """对单碳分子（CH3Br/CH3OH 等）、无共价键相连的碳原子（如 SN2 中心 CH3），
    以及直接连在 SN2 过渡态多部分键中心碳上的端基甲基（CH3）强制输出显式标签。"""
    n = len(mol.atoms)
    carbon_count = sum(1 for a in mol.atoms if a.z == 6)
    cov_deg = [0] * n
    pb_deg = [0] * n
    cov_nbrs: list[list[int]] = [[] for _ in range(n)]
    all_nbrs: list[list[int]] = [[] for _ in range(n)]
    for b in mol.bonds:
        all_nbrs[b.a].append(b.b)
        all_nbrs[b.b].append(b.a)
        if not b.partial:
            cov_deg[b.a] += 1
            cov_deg[b.b] += 1
            cov_nbrs[b.a].append(b.b)
            cov_nbrs[b.b].append(b.a)
        else:
            pb_deg[b.a] += 1
            pb_deg[b.b] += 1

    out: dict[int, tuple[str, str, float]] = {}
    half = fs * 0.36
    for i, a in enumerate(mol.atoms):
        if a.z != 6 or a.h <= 0:
            continue
        is_ts_terminal_me = (
            a.h == 3
            and cov_deg[i] == 1
            and pb_deg[i] == 0
            and mol.atoms[cov_nbrs[i][0]].z == 6
            and pb_deg[cov_nbrs[i][0]] >= 2
        )
        if carbon_count != 1 and cov_deg[i] != 0 and not is_ts_terminal_me:
            continue
        sym = a.symbol or "C"
        hs = "H" if a.h == 1 else f"H{a.h}"
        nbrs = all_nbrs[i]
        if not nbrs:
            text = f"{sym}{hs}"
            just = "Left"
        else:
            dxs = [mol.atoms[j].x - a.x for j in nbrs]
            mean_dx = sum(dxs) / len(dxs)
            if all(dx > 0.5 for dx in dxs) or (min(dxs) >= -0.5 and mean_dx > 0.5):
                text = f"{hs}{sym}"
                just = "Right"
            elif all(dx < -0.5 for dx in dxs) or (max(dxs) <= 0.5 and mean_dx < -0.5):
                text = f"{sym}{hs}"
                just = "Left"
            else:
                text = f"{sym}{hs}"
                just = "Center"
        w = _formula_text_width(text, fs)
        if just == "Right":
            pdx = half - w
        elif just == "Center":
            pdx = -w / 2.0
        else:
            pdx = -half
        out[i] = (text, just, pdx)
    return out


def _box_exit_dist(
    px: float,
    py: float,
    ux: float,
    uy: float,
    box: Rect,
    pad: float,
) -> float:
    """计算从点 (px, py) 沿单位方向 (ux, uy) 穿出外扩 pad 后的矩形 box 所需的距离。"""
    left, top, right, bottom = box.left - pad, box.top - pad, box.right + pad, box.bottom + pad
    if px < left or px > right or py < top or py > bottom:
        return 0.0
    ts: list[float] = []
    if ux > 1e-6:
        ts.append((right - px) / ux)
    elif ux < -1e-6:
        ts.append((left - px) / ux)
    if uy > 1e-6:
        ts.append((bottom - py) / uy)
    elif uy < -1e-6:
        ts.append((top - py) / uy)
    pos_ts = [t for t in ts if t >= 0.0]
    return min(pos_ts) if pos_ts else 0.0


def _clip_partial_segment(
    p1: tuple[float, float],
    p2: tuple[float, float],
    box1: Rect | None,
    box2: Rect | None,
    *,
    pad: float = 3.0,
    bare_inset: float = 1.2,
    min_pad: float = 2.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """按两端原子标签外框裁切虚线部分键的起止端点，严禁将端点倒缩进标签外框内部。"""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return p1, p2
    ux, uy = dx / dist, dy / dist
    t1 = _box_exit_dist(p1[0], p1[1], ux, uy, box1, pad) if box1 is not None else bare_inset
    t2 = _box_exit_dist(p2[0], p2[1], -ux, -uy, box2, pad) if box2 is not None else bare_inset
    eff_min_pad = min(pad, min_pad)
    t1_floor = _box_exit_dist(p1[0], p1[1], ux, uy, box1, eff_min_pad) if box1 is not None else bare_inset
    t2_floor = _box_exit_dist(p2[0], p2[1], -ux, -uy, box2, eff_min_pad) if box2 is not None else bare_inset
    min_seg = min(dist, max(3.0, dist * 0.28))
    if t1 + t2 > dist - min_seg:
        # 优先缩减 min_seg，不压缩已满足 pad 的端点净空
        if dist - (t1 + t2) < 2.0:
            target_seg = max(2.0, dist - (t1_floor + t2_floor))
            slack1 = max(0.0, t1 - t1_floor)
            slack2 = max(0.0, t2 - t2_floor)
            need_trim = (t1 + t2) - (dist - target_seg)
            if need_trim > 0.0 and (slack1 + slack2) > 1e-6:
                ratio = min(1.0, need_trim / (slack1 + slack2))
                t1 -= slack1 * ratio
                t2 -= slack2 * ratio
            t1 = max(t1, t1_floor)
            t2 = max(t2, t2_floor)
            if t1 + t2 > dist:
                mid = max(0.0, min(dist, 0.5 * (t1 + (dist - t2))))
                return (p1[0] + ux * mid, p1[1] + uy * mid), (p1[0] + ux * mid, p1[1] + uy * mid)
    return (p1[0] + ux * t1, p1[1] + uy * t1), (p2[0] - ux * t2, p2[1] - uy * t2)


def _expand_partial_bond_spans(
    work_mol: Mol2D,
    dx: float,
    dy: float,
    atom_label_boxes: dict[int, Rect | None],
    *,
    pad: float = 3.0,
    min_dash: float = 11.0,
    bare_exit: float = 1.2,
) -> None:
    """对跨不同共价连通分量的部分键自适应拉宽跨度，保证真实标签外框净空与对称虚线长度。"""
    n = len(work_mol.atoms)
    partial_bonds = [b for b in work_mol.bonds if b.partial]
    if not partial_bonds or n < 2:
        return

    cov_adj: list[list[int]] = [[] for _ in range(n)]
    for b in work_mol.bonds:
        if not b.partial:
            cov_adj[b.a].append(b.b)
            cov_adj[b.b].append(b.a)

    comp_id = [-1] * n
    comps: list[list[int]] = []
    for i in range(n):
        if comp_id[i] != -1:
            continue
        cid = len(comps)
        members: list[int] = []
        stack = [i]
        comp_id[i] = cid
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in cov_adj[cur]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    stack.append(nb)
        comps.append(members)

    comp_pb_deg = [0] * len(comps)
    for b in partial_bonds:
        ca, cb = comp_id[b.a], comp_id[b.b]
        if ca != cb:
            comp_pb_deg[ca] += 1
            comp_pb_deg[cb] += 1

    def _shift_comp(cid: int, sx: float, sy: float) -> None:
        if abs(sx) < 1e-6 and abs(sy) < 1e-6:
            return
        for idx in comps[cid]:
            work_mol.atoms[idx].x += sx
            work_mol.atoms[idx].y += sy
            lb = atom_label_boxes.get(idx)
            if lb is not None:
                atom_label_boxes[idx] = lb.moved(sx, sy)

    for b in partial_bonds:
        ca, cb = comp_id[b.a], comp_id[b.b]
        if ca == cb:
            continue
        pa_x, pa_y = work_mol.atoms[b.a].x + dx, work_mol.atoms[b.a].y + dy
        pb_x, pb_y = work_mol.atoms[b.b].x + dx, work_mol.atoms[b.b].y + dy
        vx, vy = pb_x - pa_x, pb_y - pa_y
        dist = math.hypot(vx, vy)
        if dist < 1e-4:
            continue
        ux, uy = vx / dist, vy / dist
        box_a = atom_label_boxes.get(b.a)
        box_b = atom_label_boxes.get(b.b)
        e_a = _box_exit_dist(pa_x, pa_y, ux, uy, box_a, 0.0) if box_a is not None else bare_exit
        e_b = _box_exit_dist(pb_x, pb_y, -ux, -uy, box_b, 0.0) if box_b is not None else bare_exit
        req_dist = e_a + e_b + 2.0 * pad + min_dash
        if dist >= req_dist - 1e-4:
            continue
        delta = req_dist - dist
        deg_a, deg_b = comp_pb_deg[ca], comp_pb_deg[cb]
        if deg_a >= 2 and deg_b == 1:
            _shift_comp(cb, ux * delta, uy * delta)
        elif deg_b >= 2 and deg_a == 1:
            _shift_comp(ca, -ux * delta, -uy * delta)
        else:
            _shift_comp(ca, -ux * delta * 0.5, -uy * delta * 0.5)
            _shift_comp(cb, ux * delta * 0.5, uy * delta * 0.5)


def _boxes_overlap(a: Rect, b: Rect, pad: float = 2.2) -> bool:
    return not (
        a.right <= b.left - pad
        or b.right + pad <= a.left
        or a.bottom <= b.top - pad
        or b.bottom + pad <= a.top
    )


def _symbol_box(x: float, y: float, symbol_kind: str, fs: float, just: str = "Center") -> Rect:
    runs = mech_symbol_runs(symbol_kind)
    txt = "".join(t for t, _ in runs)
    w = max(7.0, text_width(txt, fs) + 2.0)
    h = max(8.0, fs * 1.1)
    if symbol_kind in ("delta_plus", "delta_minus"):
        if just == "Left":
            return Rect(x, y - h * 0.82, x + w, y + h * 0.08)
        if just == "Right":
            return Rect(x - w, y - h * 0.82, x, y + h * 0.08)
        return Rect(x - w / 2.0, y - h * 0.82, x + w / 2.0, y + h * 0.08)
    if just == "Left":
        return Rect(x, y - h * 0.75, x + w, y + h * 0.25)
    if just == "Right":
        return Rect(x - w, y - h * 0.75, x, y + h * 0.25)
    return Rect(x - w / 2.0, y - h * 0.65, x + w / 2.0, y + h * 0.35)


def _unit_struct_rect(u: Unit) -> Rect:
    if u.is_placeholder or not u.mol.atoms:
        disp = f"[{_format_chem_label(u.name) or 'Species'}]"
        w = max(36.0, text_width(disp, 10.0) + 10.0)
        return Rect(-w / 2.0, -9.0, w / 2.0, 9.0)
    x0, y0, x1, y1 = u.mol.bbox()
    return Rect(x0, y0, x1, y1)


def _open_direction(mol: Mol2D, atom_idx: int, pos_hint: str = "auto") -> tuple[float, float]:
    """计算第 atom_idx 个原子避开已成键邻居的外推单位方向向量。"""
    hint_map = {
        "top": (0.0, -1.0),
        "up": (0.0, -1.0),
        "bottom": (0.0, 1.0),
        "down": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "top_right": (0.707, -0.707),
        "top_left": (-0.707, -0.707),
        "bottom_right": (0.707, 0.707),
        "bottom_left": (-0.707, 0.707),
    }
    if pos_hint in hint_map:
        return hint_map[pos_hint]

    a = mol.atoms[atom_idx]
    nbrs = []
    for b in mol.bonds:
        if b.a == atom_idx:
            nbrs.append(mol.atoms[b.b])
        elif b.b == atom_idx:
            nbrs.append(mol.atoms[b.a])
    if not nbrs:
        return (0.78, -0.62)
    vx = sum(a.x - nb.x for nb in nbrs)
    vy = sum(a.y - nb.y for nb in nbrs)
    norm = math.hypot(vx, vy)
    if norm < 1e-4:
        nbr_dirs = []
        for nb in nbrs:
            dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
            d_nb = math.hypot(dx_nb, dy_nb)
            if d_nb > 1e-4:
                nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))
        gaps = _angular_gap_bisectors(nbr_dirs)
        return (gaps[0][1], gaps[0][2]) if gaps else (0.0, -1.0)
    ux, uy = vx / norm, vy / norm
    # 端基裸碳负离子（如烯醇负离子末端 CH2−）：若外推偏向下方则改置右肩/外上肩，避免远离顶点下漂
    if len(nbrs) == 1 and a.z == 6 and a.charge < 0 and uy > 0.15:
        return (0.82 if ux >= 0.0 else -0.82, -0.57)
    # 若仅有一个水平向左/右邻居，微向上抬 22° 使电荷/自由基更符合教科书视觉重心
    if len(nbrs) == 1 and abs(uy) < 0.25:
        uy = -0.38
        n2 = math.hypot(ux, uy)
        ux, uy = ux / n2, uy / n2
    return (ux, uy)


def _rotate_vec(ux: float, uy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (ux * c - uy * s, ux * s + uy * c)


def _angular_gap_bisectors(nbr_dirs: list[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """扫描原子所有邻居键方向之间的角度空隙，按角跨度从大到小返回 (span, ux, uy)。"""
    if not nbr_dirs:
        return []
    angles = sorted(math.atan2(ny, nx) for nx, ny in nbr_dirs)
    gaps: list[tuple[float, float, float]] = []
    n = len(angles)
    for i in range(n):
        a0 = angles[i]
        a1 = angles[i + 1] if i + 1 < n else (angles[0] + 2.0 * math.pi)
        span = a1 - a0
        if span < 1e-4:
            continue
        mid = a0 + span / 2.0
        gaps.append((span, math.cos(mid), math.sin(mid)))
    gaps.sort(key=lambda g: (-round(g[0], 3), 0 if g[2] <= 0.15 else 1, -g[1]))
    return gaps


def _pick_gap_dirs(
    nbr_dirs: list[tuple[float, float]],
    count: int,
    used_dirs: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float]]:
    """从邻居键角空隙中选取 count 个互不挤压且避开已有方向的单位外推方向。"""
    gaps = _angular_gap_bisectors(nbr_dirs)
    if not gaps:
        return [(0.78, -0.62)] * count
    picked: list[tuple[float, float]] = []
    taken = list(used_dirs)
    for _, gx, gy in gaps:
        if all(gx * tx + gy * ty < 0.72 for tx, ty in taken):
            picked.append((gx, gy))
            taken.append((gx, gy))
            if len(picked) >= count:
                return picked
    widest_span, _, _ = gaps[0]
    widest_mid = math.atan2(gaps[0][2], gaps[0][1])
    sub_k = 1
    while len(picked) < count and sub_k <= 6:
        step = widest_span / (2.0 * (sub_k + 1))
        for sign in (1.0, -1.0):
            ang = widest_mid + sign * sub_k * step
            cand = (math.cos(ang), math.sin(ang))
            if all(cand[0] * tx + cand[1] * ty < 0.85 for tx, ty in taken):
                picked.append(cand)
                taken.append(cand)
                if len(picked) >= count:
                    return picked
        sub_k += 1
    idx = 0
    while len(picked) < count:
        _, gx, gy = gaps[idx % len(gaps)]
        picked.append((gx, gy))
        idx += 1
    return picked


def _overlay_directions(
    mol: Mol2D,
    idx: int,
    ovs: list[tuple[str, str]],
    has_nbr: bool,
    lbl_box: Rect | None,
    fs: float,
    *,
    occupied_dirs: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float]]:
    """为同一原子的叠加原语分配外推方向（联合避开已占用的弯箭头象限、邻键与非成键原子）。"""
    ux, uy = _open_direction(mol, idx, ovs[0][1])
    a = mol.atoms[idx]
    nbr_dirs: list[tuple[float, float]] = []
    bonded_set: set[int] = set()
    for b in mol.bonds:
        if b.a == idx or b.b == idx:
            nb_idx = b.b if b.a == idx else b.a
            bonded_set.add(nb_idx)
            nb = mol.atoms[nb_idx]
            dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
            d_nb = math.hypot(dx_nb, dy_nb)
            if d_nb > 1e-4:
                nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))

    non_bonded_pts = [
        (other.x, other.y)
        for j, other in enumerate(mol.atoms)
        if j != idx and j not in bonded_set
    ]
    bonded_pts = [(mol.atoms[j].x, mol.atoms[j].y) for j in bonded_set]

    def _dir_clear(vx: float, vy: float) -> bool:
        return all(vx * nx + vy * ny < 0.45 for nx, ny in nbr_dirs)

    def _non_host_penalty(vx: float, vy: float, probe_dist: float = 13.5) -> float:
        px = a.x + vx * probe_dist
        py = a.y + vy * probe_dist
        pen = 0.0
        for ox_a, oy_a in non_bonded_pts:
            d_other = math.hypot(px - ox_a, py - oy_a)
            if d_other <= probe_dist + 1.0:
                pen += 1000.0 + (probe_dist + 1.5 - d_other) ** 2
            elif d_other < probe_dist + 4.5:
                pen += (probe_dist + 4.5 - d_other) ** 2
        for bx_a, by_a in bonded_pts:
            d_b = math.hypot(px - bx_a, py - by_a)
            if d_b < 10.5:
                pen += 500.0 + (10.5 - d_b) ** 2
        for oux, ouy in occupied_dirs:
            dot = vx * oux + vy * ouy
            if dot > 0.72:
                pen += 280.0 + (dot - 0.72) * 300.0
        return pen

    def _avoid_non_host_clash(vx_init: float, vy_init: float) -> tuple[float, float]:
        if _non_host_penalty(vx_init, vy_init) <= 0.0 and _dir_clear(vx_init, vy_init):
            return (vx_init, vy_init)
        cands: list[tuple[float, float]] = [(vx_init, vy_init)]
        for deg in (-30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, -150.0, 150.0, 180.0):
            cands.append(_rotate_vec(vx_init, vy_init, deg))
        for _, gx, gy in _angular_gap_bisectors(nbr_dirs):
            cands.append((gx, gy))
        return min(
            cands,
            key=lambda c: (
                0 if _dir_clear(c[0], c[1]) else 1,
                round(_non_host_penalty(c[0], c[1]), 1),
                0 if c[1] <= 0.15 else 1,
                -(c[0] * vx_init + c[1] * vy_init),
            ),
        )

    def _lift_from_horiz(vx: float, vy: float, min_abs_y: float = 0.62) -> tuple[float, float]:
        if abs(vy) >= min_abs_y:
            return (vx, vy)
        ny = -min_abs_y if vy <= 0.15 else min_abs_y
        nx = (1.0 if vx >= 0 else -1.0) * math.sqrt(max(0.01, 1.0 - ny * ny))
        return (nx, ny)

    charge_syms = {"plus_circle", "minus_circle", "plus_bare", "minus_bare", "multi_charge", "radical"}
    delta_syms = {"delta_plus", "delta_minus"}
    if len(ovs) == 2 and all(ph == "auto" for _, ph in ovs):
        s0, s1 = ovs[0][0], ovs[1][0]
        if (s0 in charge_syms and s1 in delta_syms) or (s1 in charge_syms and s0 in delta_syms):
            c_idx = 0 if s0 in charge_syms else 1
            d_idx = 1 - c_idx
            dirs: list[tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]
            if not has_nbr:
                wide_iso = (
                    ovs[c_idx][0] in ("plus_circle", "minus_circle", "radical")
                    and lbl_box is not None
                    and lbl_box.width > fs * 1.3
                )
                if wide_iso and ovs[c_idx][0] == "radical":
                    dirs[c_idx] = (0.88, -0.475)
                elif wide_iso:
                    dirs[c_idx] = (0.82, -0.57)
                else:
                    dirs[c_idx] = (0.78, -0.62)
                dirs[d_idx] = (0.0, -1.0)
                return dirs
            if len(nbr_dirs) >= 3:
                gap_dirs = _pick_gap_dirs(nbr_dirs, 2)
                dirs[d_idx] = gap_dirs[0]
                dirs[c_idx] = gap_dirs[1]
                return dirs
            pref_c = (0.78, -0.62) if ux >= -0.2 else (-0.78, -0.62)
            c_dir = (
                pref_c
                if (_dir_clear(*pref_c) and _non_host_penalty(*pref_c) <= 0.0)
                else _avoid_non_host_clash(*_lift_from_horiz(ux, uy, 0.62))
            )
            if uy > 0.15:
                cands = [
                    (0.45 if ux >= 0 else -0.45, 0.89),
                    (0.0, 1.0),
                    (0.0, -1.0),
                    (0.55 if ux >= 0 else -0.55, -0.835),
                    (-0.55 if ux >= 0 else 0.55, -0.835),
                ]
            else:
                cands = [
                    (0.0, -1.0),
                    (0.55 if ux >= 0 else -0.55, -0.835),
                    (-0.55 if ux >= 0 else 0.55, -0.835),
                    (0.0, 1.0),
                    (0.45 if ux >= 0 else -0.45, 0.89),
                ]
            d_dir = None
            best_d_score = None
            for cand in cands:
                if _dir_clear(*cand) and (cand[0] * c_dir[0] + cand[1] * c_dir[1]) < 0.55:
                    score = (_non_host_penalty(*cand), cands.index(cand))
                    if best_d_score is None or score < best_d_score:
                        best_d_score = score
                        d_dir = cand
            if d_dir is None:
                g_fb = _pick_gap_dirs(nbr_dirs, 1, used_dirs=[c_dir])
                d_dir = g_fb[0] if g_fb else _rotate_vec(c_dir[0], c_dir[1], -50.0 if ux >= 0 else 50.0)
                d_dir = _avoid_non_host_clash(*d_dir)
            dirs[c_idx] = c_dir
            dirs[d_idx] = d_dir
            return dirs

    auto_dir_map: dict[int, tuple[float, float]] = {}
    if len(nbr_dirs) >= 3:
        explicit_dirs = [_open_direction(mol, idx, ph) for _, ph in ovs if ph != "auto"] + list(occupied_dirs)
        auto_indices = [k for k, (_, ph) in enumerate(ovs) if ph == "auto"]
        if auto_indices:
            auto_order = sorted(auto_indices, key=lambda k: (0 if ovs[k][0] in delta_syms else 1, k))
            gap_dirs = _pick_gap_dirs(nbr_dirs, len(auto_order), used_dirs=explicit_dirs)
            auto_dir_map = {k: d for k, d in zip(auto_order, gap_dirs)}

    out: list[tuple[float, float]] = []
    m = len(ovs)
    for k, (sym, pos_hint) in enumerate(ovs):
        if pos_hint != "auto":
            dux, duy = _open_direction(mol, idx, pos_hint)
        elif k in auto_dir_map:
            dux, duy = auto_dir_map[k]
        elif m > 1:
            spread = (k - (m - 1) / 2.0) * 38.0
            dux, duy = _rotate_vec(ux, uy, spread)
        elif (
            not has_nbr
            and sym == "radical"
            and lbl_box is not None
            and lbl_box.width > fs * 1.3
        ):
            dux, duy = (0.88, -0.475)
        elif (
            not has_nbr
            and sym in ("plus_circle", "minus_circle")
            and lbl_box is not None
            and lbl_box.width > fs * 1.3
        ):
            dux, duy = (0.82, -0.57)
        else:
            dux, duy = ux, uy
        if pos_hint == "auto" and has_nbr:
            dux, duy = _avoid_non_host_clash(dux, duy)
        if pos_hint == "auto" and has_nbr and sym in (charge_syms | delta_syms) and lbl_box is not None:
            lifted = None
            if sym in delta_syms and lbl_box.width > fs * 1.4 and abs(duy) < 0.92:
                lifted = _lift_from_horiz(dux, duy, 0.92)
            elif lbl_box.width > fs * 1.1 and abs(duy) < 0.72:
                lifted = _lift_from_horiz(dux, duy, 0.72)
            elif lbl_box.width > fs * 0.9 and abs(duy) < 0.55:
                lifted = _lift_from_horiz(dux, duy, 0.62)
            if (
                lifted is not None
                and (len(nbr_dirs) <= 2 or _dir_clear(*lifted))
                and _non_host_penalty(*lifted) <= _non_host_penalty(dux, duy)
            ):
                dux, duy = lifted
        out.append((dux, duy))
    return out


def _collect_atom_overlays(
    mol: Mol2D,
    *,
    species_index: int,
    is_ts: bool = False,
    is_closed_shell_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool,
    show_radicals: bool,
    extra_annotations: list[MechAnnotationSpec],
    charge_style: str = "superscript",
) -> tuple[dict[int, list[tuple[str, str]]], list[MechAnnotationSpec], set[int], set[int]]:
    """汇总某物种每个原子上的原语标注 [(symbol_kind, pos_hint), ...]，严格遵守全局电荷样式与 IUPAC GR5-01。"""
    map_to_idx: dict[int, int] = {}
    for idx, a in enumerate(mol.atoms):
        if a.atom_map > 0 and a.atom_map not in map_to_idx:
            map_to_idx[a.atom_map] = idx

    per_atom: dict[int, list[tuple[str, str]]] = {}
    unmapped: list[MechAnnotationSpec] = []

    for an in extra_annotations:
        if an.species_index != species_index:
            continue
        if an.atom_map > 0 and an.atom_map in map_to_idx:
            aidx = map_to_idx[an.atom_map]
            per_atom.setdefault(aidx, []).append((an.symbol, an.position))
        else:
            unmapped.append(an)

    partial_atom_idxs = {idx for b in mol.bonds if b.partial for idx in (b.a, b.b)}
    suppressed_charge_atoms: set[int] = set()
    suppressed_radical_atoms: set[int] = set()
    if is_ts:
        ts_has_delta = any(
            sym in ("delta_plus", "delta_minus")
            for ovs in per_atom.values()
            for sym, _ in ovs
        )
        ts_has_ionic = has_bracket_charge or any(a.charge != 0 for a in mol.atoms)
        if is_closed_shell_ts or ts_has_delta or ts_has_ionic:
            # 闭壳层/离子型过渡态部分键端点严禁自动发射虚假自由基电子点（<graphic SymbolType="Electron"> / Radical）
            suppressed_radical_atoms.update(partial_atom_idxs)
        for idx in range(len(mol.atoms)):
            has_delta = any(sym in ("delta_plus", "delta_minus") for sym, _ in per_atom.get(idx, ()))
            if idx in partial_atom_idxs or has_bracket_charge or has_delta:
                suppressed_charge_atoms.add(idx)
                if idx in per_atom:
                    filtered = [(sym, pos) for sym, pos in per_atom[idx] if sym not in ("plus_circle", "minus_circle")]
                    if filtered:
                        per_atom[idx] = filtered
                    else:
                        per_atom.pop(idx, None)

    has_nbrs = [False] * len(mol.atoms)
    has_cov_nbrs = [False] * len(mol.atoms)
    for b in mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
        if not b.partial:
            has_cov_nbrs[b.a] = has_cov_nbrs[b.b] = True

    # 非过渡态孤立正式离子（如 HO-、Br-，|q|>=1 且无共价键）严禁附加冗余 δ-/δ+ 局部偶极标注
    if not is_ts:
        for idx, a in enumerate(mol.atoms):
            if abs(a.charge) >= 1 and not has_cov_nbrs[idx] and idx in per_atom:
                filtered_d = [
                    (sym, pos) for sym, pos in per_atom[idx] if sym not in ("delta_minus", "delta_plus")
                ]
                if filtered_d:
                    per_atom[idx] = filtered_d
                else:
                    per_atom.pop(idx, None)
        if len(mol.atoms) == 1 and abs(mol.atoms[0].charge) >= 1 and not has_cov_nbrs[0]:
            unmapped = [an for an in unmapped if an.symbol not in ("delta_minus", "delta_plus")]

    eff_cs = normalize_charge_style(charge_style) or "superscript"
    for idx, a in enumerate(mol.atoms):
        # 严格禁止同一文档混排 ⊕/⊖ 与裸上标电荷，同时落实 IUPAC GR5-01（|q|>=2 永不画圆圈）
        if idx in per_atom and (eff_cs == "superscript" or abs(a.charge) >= 2):
            filtered = [
                (sym, pos)
                for sym, pos in per_atom[idx]
                if not (sym in ("plus_circle", "minus_circle") and (eff_cs == "superscript" or abs(a.charge) >= 2))
            ]
            if filtered:
                per_atom[idx] = filtered
            else:
                per_atom.pop(idx, None)

        existing = {sym for sym, _ in per_atom.get(idx, ())}
        if show_formal_charges and a.charge != 0 and idx not in suppressed_charge_atoms:
            if eff_cs == "circled" and abs(a.charge) == 1:
                csym = "plus_circle" if a.charge > 0 else "minus_circle"
                if csym not in existing:
                    per_atom.setdefault(idx, []).append((csym, "auto"))
            elif abs(a.charge) == 1:
                # 统一使用 ChemDraw 原生无圈 <graphic SymbolType="Plus"/"Minus"><represent attribute="Charge"/></graphic>：
                # 零 "ChemDraw can't interpret this label." 警告、真减号字形、零圆圈混排、同行电荷高度差 <= 0.5pt
                csym = "plus_bare" if a.charge > 0 else "minus_bare"
                if csym not in existing:
                    per_atom.setdefault(idx, []).append((csym, "auto"))
            elif a.z == 6 and has_nbrs[idx] and not (getattr(a, "label", "") or "").strip():
                # 多电荷裸碳离子（|q|>=2）：裸上标文本（GR5-01 严禁圆圈）
                if "multi_charge" not in existing:
                    per_atom.setdefault(idx, []).append(("multi_charge", "auto"))
        if show_radicals and a.radical > 0 and idx not in suppressed_radical_atoms:
            if "radical" not in existing:
                per_atom.setdefault(idx, []).append(("radical", "auto"))

    return per_atom, unmapped, suppressed_charge_atoms, suppressed_radical_atoms


def _scale_pt(pt: tuple[float, float], ox: float, oy: float, scale: float) -> tuple[float, float]:
    return (ox + (pt[0] - ox) * scale, oy + (pt[1] - oy) * scale)


def _scale_rect(r: Rect, ox: float, oy: float, scale: float) -> Rect:
    return Rect(
        ox + (r.left - ox) * scale,
        oy + (r.top - oy) * scale,
        ox + (r.right - ox) * scale,
        oy + (r.bottom - oy) * scale,
    )


def _clone_scaled_mol(mol: Mol2D, scale: float) -> Mol2D:
    """Return a non-mutating coordinate-scaled copy of `mol` for boundary bond-length normalization."""
    if abs(scale - 1.0) <= 1e-4 or not mol.atoms:
        return mol
    cx = sum(a.x for a in mol.atoms) / len(mol.atoms)
    cy = sum(a.y for a in mol.atoms) / len(mol.atoms)
    atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=cx + (a.x - cx) * scale,
            y=cy + (a.y - cy) * scale,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in mol.atoms
    ]
    extra_lbls = [
        (cx + (lx - cx) * scale, cy + (ly - cy) * scale, lt, lf, lr)
        for lx, ly, lt, lf, lr in (getattr(mol, "extra_labels", []) or [])
    ]
    return Mol2D(
        atoms,
        list(mol.bonds),
        name=mol.name,
        sub=mol.sub,
        formula=mol.formula,
        coord_tag=getattr(mol, "coord_tag", ""),
        extra_labels=extra_lbls,
        bracket_charge=getattr(mol, "bracket_charge", ""),
    )


def _clone_scaled_unit(u: Unit, scale: float) -> Unit:
    if abs(scale - 1.0) <= 1e-4 or u.is_placeholder or not u.mol.atoms:
        return u
    return Unit(
        mol=_clone_scaled_mol(u.mol, scale),
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )

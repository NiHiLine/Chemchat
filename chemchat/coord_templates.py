"""ISSUE-016 立体配位与构象模板构造器（纯净室确定性几何，无第三方依赖）。

支持 6 类出版级化学模板，所有产物均标记 `<objecttag Name="ChemChat_Coord" Value="{kind}"/>`：
1. `square_planar`      — 平面四方金属配合物（2 前楔 + 2 后虚楔，支持可选 Dative 配位键）
2. `octahedral`         — 八面体金属配合物（2 轴向实键 + 2 前楔 + 2 后虚楔，支持可选 Dative）
3. `tetrahedral`        — 四面体中心（2 平面实键 + 1 前楔 + 1 后虚楔）
4. `trigonal_bipyramid` — 三角双锥（别名 `sn2_tbp`：轴向水平/竖直共线 180° + 1 平面 + 1 楔 + 1 虚楔）
5. `chair`              — 环己烷椅式构象（严格平行对边、前景粗键 `Bold`、±90° 交替直立键与平伏键及可选 `ax`/`eq` 标注）
6. `metalloporphyrin`   — 金属卟啉大环（别名 `tetrapyrrole`：C4 对称四吡咯大环 + 4 条 `N -> M` `Dative` 配位键）
"""
from __future__ import annotations

import math
from typing import Any

from .geom.metrics import FACE_FORMULA, FACE_ITALIC, measure_run_width
from .model import BOND_LEN, Atom2D, Bond2D, Mol2D

COORD_TAG_NAME = "ChemChat_Coord"

VALID_COORD_TEMPLATES: tuple[str, ...] = (
    "square_planar",
    "octahedral",
    "tetrahedral",
    "trigonal_bipyramid",
    "chair",
    "metalloporphyrin",
)

_TEMPLATE_ALIASES: dict[str, str] = {
    "square_planar": "square_planar",
    "square-planar": "square_planar",
    "sq_planar": "square_planar",
    "octahedral": "octahedral",
    "oct": "octahedral",
    "tetrahedral": "tetrahedral",
    "tet": "tetrahedral",
    "trigonal_bipyramid": "trigonal_bipyramid",
    "trigonal_bipyramidal": "trigonal_bipyramid",
    "tbp": "trigonal_bipyramid",
    "sn2_tbp": "trigonal_bipyramid",
    "chair": "chair",
    "cyclohexane_chair": "chair",
    "metalloporphyrin": "metalloporphyrin",
    "porphyrin": "metalloporphyrin",
    "tetrapyrrole": "metalloporphyrin",
}

_ELEMENT_Z: dict[str, int] = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17,
    "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Br": 35, "Zr": 40, "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47,
    "Sn": 50, "I": 53, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79,
}

_LEFT_FLIP_LABELS: dict[str, str] = {
    "OH": "HO",
    "NH2": "H2N",
    "NH3": "H3N",
    "PPh3": "Ph3P",
    "PR3": "R3P",
    "PMe3": "Me3P",
    "PEt3": "Et3P",
    "PCy3": "Cy3P",
    "CO": "OC",
    "CN": "NC",
    "CH3": "H3C",
    "CF3": "F3C",
    "NO2": "O2N",
    "SH": "HS",
    "OR": "RO",
    "OMe": "MeO",
    "OEt": "EtO",
    "OAc": "AcO",
}

_RIGHT_FLIP_LABELS: dict[str, str] = {v: k for k, v in _LEFT_FLIP_LABELS.items()}

_NEUTRAL_DONOR_LIGANDS = {
    "pph3", "ph3p", "pr3", "r3p", "pme3", "pet3", "pcy3",
    "nh3", "h3n", "co", "oc", "py", "h2o", "oh2", "thf", "mecn", "ncme", "l",
}


def normalize_coord_template(raw: str | None) -> str:
    """规范化模板名称；未知名称返回空字符串。"""
    key = (raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not key:
        return ""
    return _TEMPLATE_ALIASES.get(key, "")


def _infer_element(text: str) -> tuple[int, str, bool]:
    """从配体或中心原子文本推断 (原子序数, 主元素符号, 是否需要显式多字符标签)。"""
    s = (text or "").strip()
    if not s:
        return (6, "C", False)
    if s in _ELEMENT_Z:
        return (_ELEMENT_Z[s], s, False)
    # 先匹配双字母元素（如 Cl, Br, Pd, Pt, Fe, Ru, Ir, Rh, Mg, Zn, Co, Ni, Cu, Mn）
    if len(s) >= 2 and s[:2] in _ELEMENT_Z and (len(s) == 2 or not s[1].isupper()):
        el = s[:2]
        return (_ELEMENT_Z[el], el, len(s) > 2)
    # 常见左侧反转配体（如 Ph3P, H3N, HO, OC, H3C）
    upper_key = s
    if upper_key in _RIGHT_FLIP_LABELS:
        canon = _RIGHT_FLIP_LABELS[upper_key]
        z, el, _ = _infer_element(canon)
        return (z, el, True)
    if s[0] in _ELEMENT_Z:
        return (_ELEMENT_Z[s[0]], s[0], len(s) > 1)
    # 常见有机基团或占位符（Me, Et, Ph, R, L, py, X, Nu, LG）
    low = s.lower()
    if low in ("py", "bipy", "en"):
        return (7, "N", True)
    if low in ("thf", "oac", "ome", "oet", "or"):
        return (8, "O", True)
    return (6, "C", True)


def _orient_ligand_text(raw: str, on_left: bool) -> str:
    """规范化配体缩写为 ChemDraw 原生正向化学式写法（例如 Ph3P → PPh3、HO → OH、H3C → CH3）。

    在 ChemDraw 23.1.1 CDXML 中，当原子位于键左侧且标注 `LabelAlignment="Right"` 时，
    ChemDraw 会自动将正向化学式反转渲染为给体朝向中心的形式（`PPh3` → `Ph₃P`、`OH` → `HO`、`CH3` → `H₃C`）；
    若预先手工反转再附 `LabelAlignment="Right"`，会被 ChemDraw 二次反转回错方向并触发价态警告。
    """
    s = (raw or "").strip()
    if not s:
        return "L"
    _ = on_left
    return _RIGHT_FLIP_LABELS.get(s, s)


def _make_ligand_atom(
    text: str,
    x: float,
    y: float,
    *,
    on_left: bool,
    charge: int = 0,
) -> Atom2D:
    oriented = _orient_ligand_text(text, on_left=on_left)
    z, sym, need_custom = _infer_element(oriented)
    # 若仅是单元素卤素/氢/碳等纯元素符号，直接使用原生元素显示；多字符缩写或 L/R/X/Me 使用显式 label
    if oriented in _ELEMENT_Z:
        return Atom2D(
            z=z,
            symbol=sym,
            x=x,
            y=y,
            h=0,
            charge=charge,
            ignore_warnings=True,
            label="",
        )
    return Atom2D(
        z=z,
        symbol=sym,
        x=x,
        y=y,
        h=0,
        charge=charge,
        ignore_warnings=True,
        label=oriented,
    )


def _make_center_atom(text: str, x: float = 0.0, y: float = 0.0, *, charge: int = 0, bare_carbon: bool = False) -> Atom2D:
    s = (text or "Pd").strip()
    if bare_carbon and s == "C":
        return Atom2D(z=6, symbol="C", x=x, y=y, h=0, charge=charge, ignore_warnings=True, label="")
    z, sym, need_custom = _infer_element(s)
    return Atom2D(
        z=z,
        symbol=sym,
        x=x,
        y=y,
        h=0,
        charge=charge,
        ignore_warnings=True,
        label=s if need_custom else "",
    )


def _resolve_display(
    idx: int,
    ligand_text: str,
    default_display: str,
    params: dict[str, Any],
) -> tuple[str, bool]:
    """解析单条配位键显示类型，返回 (display_str, donor_to_center)。"""
    bond_displays = params.get("bond_displays")
    if isinstance(bond_displays, (list, tuple)) and idx < len(bond_displays):
        raw_d = str(bond_displays[idx] or "").strip()
        if raw_d:
            is_dative = raw_d.lower() == "dative"
            return (raw_d, is_dative)
    dative_cfg = params.get("dative")
    if dative_cfg is True:
        return ("Dative", True)
    if isinstance(dative_cfg, (list, tuple, set)):
        if idx in dative_cfg:
            return ("Dative", True)
    elif dative_cfg == "auto":
        if (ligand_text or "").strip().lower() in _NEUTRAL_DONOR_LIGANDS:
            return ("Dative", True)
    return (default_display, default_display.lower() == "dative")


def _build_square_planar(params: dict[str, Any], bl: float) -> Mol2D:
    metal = str(params.get("metal") or params.get("center") or "Pd").strip() or "Pd"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 4:
        ligs = [str(x) for x in raw_ligs[:4]]
    else:
        ligs = ["PPh3", "Cl", "Cl", "PPh3"]
    charge = int(params.get("center_charge", 0) or 0)
    r = 1.55 * bl

    atoms = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []
    # (angle_deg, default_display, on_left)
    slots = [
        (-150.0, "WedgedHashBegin", True),
        (-30.0, "WedgedHashBegin", False),
        (150.0, "WedgeBegin", True),
        (30.0, "WedgeBegin", False),
    ]
    for idx, (ang_deg, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = r * math.cos(rad), r * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="square_planar")


def _build_octahedral(params: dict[str, Any], bl: float) -> Mol2D:
    metal = str(params.get("metal") or params.get("center") or "Ru").strip() or "Ru"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 6:
        ligs = [str(x) for x in raw_ligs[:6]]
    else:
        ligs = ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"]
    charge = int(params.get("center_charge", 0) or 0)
    r_ax = 1.50 * bl
    r_eq = 1.65 * bl

    atoms = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []
    slots = [
        (-90.0, r_ax, "", False),
        (90.0, r_ax, "", False),
        (-150.0, r_eq, "WedgedHashBegin", True),
        (-30.0, r_eq, "WedgedHashBegin", False),
        (150.0, r_eq, "WedgeBegin", True),
        (30.0, r_eq, "WedgeBegin", False),
    ]
    for idx, (ang_deg, rad_len, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = rad_len * math.cos(rad), rad_len * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        # 八面体赤道面 4 条立体键（idx 2,3 后虚楔 WedgedHashBegin；idx 4,5 前实楔 WedgeBegin）
        # 默认保留三维楔/虚楔透视，不被 `dative` 覆盖掉立体感（除非显式通过 bond_displays 指定）。
        explicit_bds = params.get("bond_displays")
        has_explicit_bd = isinstance(explicit_bds, (list, tuple)) and idx < len(explicit_bds) and bool(str(explicit_bds[idx] or "").strip())
        if idx >= 2 and donor_to_center and not has_explicit_bd:
            disp = def_disp
            donor_to_center = False
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="octahedral")


def _build_tetrahedral(params: dict[str, Any], bl: float) -> Mol2D:
    center = str(params.get("center") or params.get("metal") or "C").strip() or "C"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 4:
        ligs = [str(x) for x in raw_ligs[:4]]
    else:
        ligs = ["Me", "H", "Cl", "Br"]
    charge = int(params.get("center_charge", 0) or 0)
    bare_c = bool(params.get("bare_carbon", center == "C"))
    r = 1.45 * bl

    atoms = [_make_center_atom(center, 0.0, 0.0, charge=charge, bare_carbon=bare_c)]
    bonds: list[Bond2D] = []
    # 2 平面键（上 -90°、左下 +150°）+ 1 前楔（右下 +60°）+ 1 后虚楔（右偏下 +10°）
    slots = [
        (-90.0, "", False),
        (150.0, "", True),
        (60.0, "WedgeBegin", False),
        (10.0, "WedgedHashBegin", False),
    ]
    for idx, (ang_deg, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = r * math.cos(rad), r * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="tetrahedral")


def _build_trigonal_bipyramid(params: dict[str, Any], bl: float, *, raw_alias: str = "") -> Mol2D:
    is_sn2 = (raw_alias.strip().lower() == "sn2_tbp") or (str(params.get("axial", "")).strip().lower() == "horizontal")
    center = str(params.get("center") or params.get("metal") or ("C" if is_sn2 else "P")).strip()
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 5:
        ligs = [str(x) for x in raw_ligs[:5]]
    elif is_sn2:
        ligs = ["HO", "Br", "H", "H", "H"]
    else:
        ligs = ["Cl", "Cl", "Cl", "Cl", "Cl"]
    charge = int(params.get("center_charge", 0) or 0)
    bare_c = bool(params.get("bare_carbon", center == "C"))
    axial_disp = str(params.get("axial_display", "Dash" if is_sn2 else "") or "").strip()

    atoms = [_make_center_atom(center, 0.0, 0.0, charge=charge, bare_carbon=bare_c)]
    bonds: list[Bond2D] = []

    if is_sn2:
        r_ax = max(1.60 * bl, 23.0)
        r_eq = 1.15 * bl if all(len(x) <= 1 for x in ligs[2:5]) else 1.40 * bl
        slots = [
            (180.0, r_ax, axial_disp, True, "forming" if axial_disp.lower() == "dash" else ""),
            (0.0, r_ax, axial_disp, False, "breaking" if axial_disp.lower() == "dash" else ""),
            (-90.0, r_eq, "", False, ""),
            (130.0, r_eq, "WedgeBegin", True, ""),
            (50.0, r_eq, "WedgedHashBegin", False, ""),
        ]
    else:
        r_ax = 1.50 * bl
        r_eq = 1.50 * bl
        slots = [
            (-90.0, r_ax, axial_disp, False, ""),
            (90.0, r_ax, axial_disp, False, ""),
            (180.0, r_eq, "", True, ""),
            (30.0, r_eq, "WedgeBegin", False, ""),
            (-30.0, r_eq, "WedgedHashBegin", False, ""),
        ]

    for idx, (ang_deg, rad_len, def_disp, on_left, pkind) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = rad_len * math.cos(rad), rad_len * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, partial=pkind, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, partial=pkind, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="trigonal_bipyramid")


def _build_chair(params: dict[str, Any], bl: float) -> Mol2D:
    """标准环己烷椅式构象（对边严格平行，键长 = 1.0*BL，前景 C2-C3 粗键 Bold，交替 ±90° 直立键与平行平伏键）。"""
    # 规范 6 环顶点（y 轴向下，中心对称于 (0, 0)，对边严格平行）
    # C1(右顶UP), C2(前右DOWN), C3(前左UP), C4(左底DOWN), C5(后左UP), C6(后右DOWN)
    ring_unit = [
        (1.235, -0.433),   # C1 (idx 0, UP)
        (0.735, 0.433),    # C2 (idx 1, DOWN)
        (-0.250, 0.259),   # C3 (idx 2, UP)
        (-1.235, 0.433),   # C4 (idx 3, DOWN)
        (-0.735, -0.433),  # C5 (idx 4, UP)
        (0.250, -0.259),   # C6 (idx 5, DOWN)
    ]
    atoms = [
        Atom2D(z=6, symbol="C", x=ux * bl, y=uy * bl, h=0, ignore_warnings=True)
        for ux, uy in ring_unit
    ]
    bonds: list[Bond2D] = [
        Bond2D(0, 1, order=1),
        Bond2D(1, 2, order=1, display="Bold"),  # 前景加粗键
        Bond2D(2, 3, order=1),
        Bond2D(3, 4, order=1),
        Bond2D(4, 5, order=1),
        Bond2D(5, 0, order=1),
    ]

    # 严格交替直立（±90°）与平行平伏键单位方向
    ax_dir = [
        (0.0, -1.0),   # C1 UP
        (0.0, 1.0),    # C2 DOWN
        (0.0, -1.0),   # C3 UP
        (0.0, 1.0),    # C4 DOWN
        (0.0, -1.0),   # C5 UP
        (0.0, 1.0),    # C6 DOWN
    ]
    eq_dir = [
        (0.985, 0.174),    # C1 平行于 C5-C6
        (0.985, -0.174),   # C2 平行于 C6-C1
        (-0.500, 0.866),   # C3 平行于 C1-C2
        (-0.985, -0.174),  # C4 平行于 C2-C3
        (-0.985, 0.174),   # C5 平行于 C3-C4
        (0.500, -0.866),   # C6 平行于 C4-C5
    ]

    # 解析取代基配置；默认在 C1 与 C4 上显式展示直立/平伏键（无环边交叉）
    raw_subs = params.get("substituents")
    sub_map: dict[int, dict[str, str]] = {}
    if isinstance(raw_subs, dict) and raw_subs:
        for k, v in raw_subs.items():
            try:
                ci = int(str(k).lstrip("Cc")) - 1
            except ValueError:
                continue
            if 0 <= ci < 6 and isinstance(v, dict):
                sub_map[ci] = {str(sk).lower(): str(sv) for sk, sv in v.items() if sv is not None}
    else:
        sub_map = {
            0: {"ax": str(params.get("c1_ax", "H")), "eq": str(params.get("c1_eq", "Me"))},
            3: {"ax": str(params.get("c4_ax", "H")), "eq": str(params.get("c4_eq", "H"))},
        }

    show_ax_eq = bool(params.get("show_ax_eq", True))
    extra_labels: list[tuple[float, float, str, int, float]] = []
    sub_len = 0.96 * bl
    nom_fs = 10.0 * (bl / BOND_LEN)
    ann_ratio = 0.72
    ann_fs = max(6.0, nom_fs * ann_ratio)
    ann_gap = max(4.0, 0.28 * bl)

    for ci in sorted(sub_map.keys()):
        cx, cy = atoms[ci].x, atoms[ci].y
        spec = sub_map[ci]
        for kind, dirs in (("ax", ax_dir), ("eq", eq_dir)):
            if kind not in spec:
                continue
            dx, dy = dirs[ci]
            sx, sy = cx + dx * sub_len, cy + dy * sub_len
            lbl_text = str(spec[kind] or "H").strip()
            s_idx = len(atoms)
            atoms.append(_make_ligand_atom(lbl_text, sx, sy, on_left=(dx < -0.2)))
            bonds.append(Bond2D(ci, s_idx, order=1))
            if show_ax_eq:
                # 精确度量取代基实际标签宽与斜体 ax/eq 宽度，严格将角标置于取代基标签外框之外，零碰撞
                sub_w = max(
                    nom_fs * 0.65,
                    measure_run_width(lbl_text, font_name="Arial", font_size=nom_fs, face=FACE_FORMULA),
                )
                ann_w = max(
                    6.0,
                    measure_run_width(kind, font_name="Arial", font_size=ann_fs, face=FACE_ITALIC),
                )
                half_c = nom_fs * 0.36
                if dx > 0.2:
                    sub_l, sub_r = sx - half_c, sx - half_c + sub_w
                elif dx < -0.2:
                    sub_r, sub_l = sx + half_c, sx + half_c - sub_w
                else:
                    sub_l, sub_r = sx - 0.5 * sub_w, sx + 0.5 * sub_w
                sub_t = sy - nom_fs * 0.55
                sub_b = sy + nom_fs * 0.50

                if abs(dx) < 0.2:
                    # 直立键 ax：严格置于取代基外框上方或下方并轻微向环外侧偏移
                    side_sign = 1.0 if cx >= 0.0 else -1.0
                    lx = sx + side_sign * max(0.45 * bl, 0.5 * sub_w + 0.5 * ann_w + 1.5)
                    ly = (sub_t - 2.0) if dy < 0.0 else (sub_b + ann_fs + 1.5)
                elif dx > 0.0:
                    # 右侧平伏键 eq：严格置于取代基右边界外侧 + ann_gap
                    lx = sub_r + ann_gap + 0.5 * ann_w
                    ly = sy + nom_fs * 0.22
                else:
                    # 左侧平伏键 eq：严格置于取代基左边界外侧 - ann_gap
                    lx = sub_l - ann_gap - 0.5 * ann_w
                    ly = sy + nom_fs * 0.22
                extra_labels.append((lx, ly, kind, 2, ann_ratio))

    # 未挂显式取代基的环碳补足隐式氢数（不产生额外标签，保持经典骨骼式）
    deg = [0] * len(atoms)
    for b in bonds:
        deg[b.a] += 1
        deg[b.b] += 1
    for ci in range(6):
        atoms[ci].h = max(0, 4 - deg[ci])

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="chair", extra_labels=extra_labels)


def _build_metalloporphyrin(params: dict[str, Any], bl: float) -> Mol2D:
    """C4 对称金属卟啉大环（25 原子 C20H12N4M + 4 条 N -> M Dative 配位键 + 11 条共轭双键）。"""
    metal = str(params.get("metal") or params.get("center") or "Fe").strip() or "Fe"
    charge = int(params.get("center_charge", 0) or 0)
    r_n = 1.45 * bl
    m_coord = 1.774 * bl

    atoms: list[Atom2D] = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []

    # 单个东向吡咯单元相对坐标（单位 bl，五元环每条边严格 1.000 * bl）
    c54, s54 = math.cos(math.radians(54.0)), math.sin(math.radians(54.0))
    c18 = math.cos(math.radians(18.0))
    pyr_local = [
        (r_n, 0.0),                                   # N
        (r_n + c54 * bl, -s54 * bl),                  # Ca1
        (r_n + (c54 + c18) * bl, -0.5 * bl),          # Cb1
        (r_n + (c54 + c18) * bl, 0.5 * bl),           # Cb2
        (r_n + c54 * bl, s54 * bl),                   # Ca2
    ]

    pyr_ids: list[list[int]] = []
    for k in range(4):
        ang = math.radians(90.0 * k)
        ca, sa = math.cos(ang), math.sin(ang)
        ids_k: list[int] = []
        for j, (lx, ly) in enumerate(pyr_local):
            rx = lx * ca - ly * sa
            ry = lx * sa + ly * ca
            idx = len(atoms)
            if j == 0:
                atoms.append(Atom2D(z=7, symbol="N", x=rx, y=ry, h=0, ignore_warnings=True))
            elif j in (2, 3):
                atoms.append(Atom2D(z=6, symbol="C", x=rx, y=ry, h=1, ignore_warnings=True))
            else:
                atoms.append(Atom2D(z=6, symbol="C", x=rx, y=ry, h=0, ignore_warnings=True))
            ids_k.append(idx)
        pyr_ids.append(ids_k)

    # 4 个 meso-CH 桥连碳（分别位于 SE, SW, NW, NE）
    meso_signs = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    meso_ids: list[int] = []
    for sx, sy in meso_signs:
        mid = len(atoms)
        atoms.append(Atom2D(z=6, symbol="C", x=sx * m_coord, y=sy * m_coord, h=1, ignore_warnings=True))
        meso_ids.append(mid)

    # 4 条 N - M 配位键：2 个亚胺氮（k=0, 2，环内含 C=N 双键）为中性配位键 N -> M (Order="dative")，
    # 2 个去质子化吡咯氮（k=1, 3，环内两条单键）为共价单键 N - M (Order="1")，
    # 严格符合二价卟啉配体化学价态，确保 ChemDraw 23.1.1 对全部 4 个氮原子零价态警告。
    for k in range(4):
        if k in (0, 2):
            bonds.append(Bond2D(a=pyr_ids[k][0], b=0, order=1, display="Dative"))
        else:
            bonds.append(Bond2D(a=pyr_ids[k][0], b=0, order=1))

    # 11 条化学等价 Kekule 共轭双键 + 单键闭合 4 个吡咯与 4 个 meso 桥
    # k=0: N0=Ca1_0, Cb1_0=Cb2_0, Ca2_0=meso0
    # k=1: Ca1_1=Cb1_1, Cb2_1=Ca2_1
    # k=2: meso1=Ca1_2, Cb1_2=Cb2_2, Ca2_2=N2
    # k=3: meso2=Ca1_3, Cb1_3=Cb2_3, Ca2_3=meso3
    for k in range(4):
        n_id, ca1, cb1, cb2, ca2 = pyr_ids[k]
        m_id = meso_ids[k]
        next_ca1 = pyr_ids[(k + 1) % 4][1]

        if k == 0:
            bonds.extend([
                Bond2D(n_id, ca1, order=2),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=2),
                Bond2D(m_id, next_ca1, order=1),
            ])
        elif k == 1:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=2),
                Bond2D(cb1, cb2, order=1),
                Bond2D(cb2, ca2, order=2),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=1),
                Bond2D(m_id, next_ca1, order=2),
            ])
        elif k == 2:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=2),
                Bond2D(ca2, m_id, order=1),
                Bond2D(m_id, next_ca1, order=2),
            ])
        else:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=2),
                Bond2D(m_id, next_ca1, order=1),
            ])

    # 可选 meso 位取代基（如 Ph -> TPP）
    meso_sub = str(params.get("meso_substituent") or "").strip()
    if meso_sub:
        sub_dist = 1.15 * bl
        inv_s2 = 1.0 / math.sqrt(2.0)
        for idx_m, (sx, sy) in zip(meso_ids, meso_signs):
            atoms[idx_m].h = 0
            mx, my = atoms[idx_m].x, atoms[idx_m].y
            sid = len(atoms)
            atoms.append(
                _make_ligand_atom(
                    meso_sub,
                    mx + sx * inv_s2 * sub_dist,
                    my + sy * inv_s2 * sub_dist,
                    on_left=(sx < 0),
                )
            )
            bonds.append(Bond2D(idx_m, sid, order=1))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="metalloporphyrin")


def build_coord_template(
    template: str,
    params: dict[str, Any] | None = None,
    *,
    bond_length: float = BOND_LEN,
    name: str = "",
    sub: str = "",
) -> Mol2D:
    """按模板名构建确定性立体配位/构象 Mol2D（自动附带 `coord_tag`）。"""
    canon = normalize_coord_template(template)
    if not canon:
        raise ValueError(
            f"未知配位/构象模板 '{template}'，支持: {', '.join(VALID_COORD_TEMPLATES)}"
        )
    p = dict(params) if isinstance(params, dict) else {}
    bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
    if canon == "square_planar":
        mol = _build_square_planar(p, bl)
    elif canon == "octahedral":
        mol = _build_octahedral(p, bl)
    elif canon == "tetrahedral":
        mol = _build_tetrahedral(p, bl)
    elif canon == "trigonal_bipyramid":
        mol = _build_trigonal_bipyramid(p, bl, raw_alias=template)
    elif canon == "chair":
        mol = _build_chair(p, bl)
    elif canon == "metalloporphyrin":
        mol = _build_metalloporphyrin(p, bl)
    else:  # pragma: no cover
        raise ValueError(f"unsupported template: {canon}")
    if name:
        mol.name = name
    if sub:
        mol.sub = sub
    return mol

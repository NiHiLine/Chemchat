"""原子标签的摆放（纯几何，无 RDKit / ChemDraw 依赖）。

带 H 的杂原子（NH、OH、NH2…）可以把 H 放在左边（"HN"，右对齐）或右边（"NH"，左对齐）。
这里按碰撞打分选更好的一侧，并给出标签外框（供预览裁剪键、供包围盒估算）。
注意：写 CDXML 时默认交给 ChemDraw 原生排版标签（见 cdxml.write_cdxml 的 native_labels），
本模块的结果主要用于预览图，以及 native_labels=False 时的手写标签。"""
from __future__ import annotations

from .model import Atom2D, Mol2D
from .tidy import char_width


H_FIRST_WHEN_ISOLATED = (8, 9, 16, 17, 34, 35, 53)


def needs_label(a: Atom2D, has_nbrs: bool) -> bool:
    return not (a.z == 6 and a.charge == 0 and has_nbrs)


def explicit_single_carbon_labels(mol: Mol2D, size: float) -> dict[int, tuple[str, str, float]]:
    """为单碳多原子分子（如 H3C—Br、H3C—OH、H3C—Cl）的碳原子生成显式方向性标签（H3C 右对齐 / CH3 左对齐）。"""
    atoms = mol.atoms
    n = len(atoms)
    if n < 2:
        return {}
    carbon_count = sum(1 for a in atoms if a.z == 6)
    if carbon_count != 1:
        return {}

    all_nbrs: list[list[int]] = [[] for _ in range(n)]
    explicit_h_nbrs = [0] * n
    for b in mol.bonds:
        if 0 <= b.a < n and 0 <= b.b < n and b.a != b.b:
            all_nbrs[b.a].append(b.b)
            all_nbrs[b.b].append(b.a)
            if atoms[b.b].z == 1:
                explicit_h_nbrs[b.a] += 1
            if atoms[b.a].z == 1:
                explicit_h_nbrs[b.b] += 1

    out: dict[int, tuple[str, str, float]] = {}
    half = size * 0.36
    for i, a in enumerate(atoms):
        if a.z != 6 or a.charge != 0 or a.h <= 0:
            continue
        nbrs = all_nbrs[i]
        if not nbrs or explicit_h_nbrs[i] > 0:
            continue
        sym = a.symbol or "C"
        hs = "H" if a.h == 1 else f"H{a.h}"
        dxs = [atoms[j].x - a.x for j in nbrs]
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
        width = sum(char_width(c, size) for c in text)
        pdx = -width / 2 if just == "Center" else ((half - width) if just == "Right" else -half)
        out[i] = (text, just, pdx)
    return out


def _build_text(a: Atom2D, h_first: bool) -> str:
    if a.h == 0:
        return a.symbol
    hs = "H" if a.h == 1 else f"H{a.h}"
    return (hs + a.symbol) if h_first else (a.symbol + hs)


def _rel_box(a: Atom2D, text: str, just: str, size: float):
    """标签文字相对原子中心的外框 (x0, x1, y0, y1)，单位 pt。含电荷上标的近似宽度。"""
    w = sum(char_width(c, size) for c in text)
    half, hh = size * 0.36, size * 0.36 + 1.2
    if just == "Right":
        x0, x1 = half - w, half
    elif just == "Center":
        x0, x1 = -w / 2, w / 2
    else:
        x0, x1 = -half, -half + w
    if a.charge:
        x1 += size * 0.5 * (2 if abs(a.charge) > 1 else 1)
    return (x0, x1, -hh, hh)


def _h_part(a: Atom2D, text: str, just: str, size: float):
    """标签里 H 部分（杂原子符号之外的那段）的外框；没有则返回 None。"""
    x0, x1, y0, y1 = _rel_box(a, text, just, size)
    half, sw = size * 0.36, sum(char_width(c, size) for c in a.symbol)
    if just == "Left":
        r = (-half + sw, x1, y0, y1)
    elif just == "Right":
        r = (x0, half - sw, y0, y1)
    else:
        return None
    return r if r[1] - r[0] > 0.5 else None


def seg_hits(p, q, r) -> bool:
    """线段 pq 是否与矩形 r=(x0,x1,y0,y1) 相交（Liang–Barsky）。"""
    x0, x1, y0, y1 = r
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return t0 <= t1


def rects_overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def compute_labels(mol: Mol2D, size: float) -> dict:
    """每个需要标签的（杂）原子 → (text, justification, p_dx)。CDXML 输出和预览共用。

    带 H 的杂原子（NH、OH、NH2…）可以把 H 放在左边（"HN"，右对齐）或右边（"NH"，左对齐）。
    先按邻居方向给默认值，再按碰撞打分选更好的一侧：
      · 标签外框压到别的键上                       +1.0 / 条
      · 本原子自己的键穿过标签的 H 部分             +1.5 / 条
      · 与别的标签重叠                             +2.0 / 个
    平手时保持默认，所以没有碰撞的分子输出与以前完全相同。"""
    atoms, n = mol.atoms, len(mol.atoms)
    nb = [[] for _ in range(n)]
    for b in mol.bonds:
        nb[b.a].append(b.b)
        nb[b.b].append(b.a)
    state = {}                                           # i -> (text, just)
    for i, a in enumerate(atoms):
        if not needs_label(a, bool(nb[i])):
            continue
        if not nb[i]:                                    # 单原子（水、氨、离子）：居中
            state[i] = (_build_text(a, a.h > 0 and a.z in H_FIRST_WHEN_ISOLATED), "Center")
        else:
            mean_dx = sum(atoms[j].x - a.x for j in nb[i]) / len(nb[i])
            h_first = a.h > 0 and mean_dx > 0.5          # 邻居在右侧 → H 写在前面（H2N / HO / HN）
            state[i] = (_build_text(a, h_first), "Right" if h_first else "Left")

    def rect_abs(i, text, just):
        r = _rel_box(atoms[i], text, just, size)
        return (atoms[i].x + r[0], atoms[i].x + r[1], atoms[i].y + r[2], atoms[i].y + r[3])

    def penalty(i, text, just):
        a, me, pen = atoms[i], rect_abs(i, text, just), 0.0
        pad = 2.0                                        # 余量：擦边也算碰撞
        padded = (me[0] - pad, me[1] + pad, me[2] - pad, me[3] + pad)
        for b in mol.bonds:
            if i not in (b.a, b.b) and seg_hits((atoms[b.a].x, atoms[b.a].y), (atoms[b.b].x, atoms[b.b].y), padded):
                pen += 1.0
        hp = _h_part(a, text, just, size)
        if hp:
            habs = (a.x + hp[0], a.x + hp[1], a.y + hp[2], a.y + hp[3])
            pen += 1.5 * sum(seg_hits((a.x, a.y), (atoms[j].x, atoms[j].y), habs) for j in nb[i])
        for k, (t, jst) in state.items():
            if k != i and rects_overlap(me, rect_abs(k, t, jst)):
                pen += 2.0
        return pen

    choosable = [i for i in state if nb[i] and atoms[i].h > 0]
    for _ in range(2):
        for i in choosable:
            cur = state[i][1]
            alts = sorted((("Left", _build_text(atoms[i], False)), ("Right", _build_text(atoms[i], True))),
                          key=lambda t: 0 if t[0] == cur else 1)          # 默认值排第一，平手时保留
            best = None
            for just, text in alts:
                p = penalty(i, text, just)
                if best is None or p < best[0] - 1e-9:
                    best = (p, text, just)
            state[i] = (best[1], best[2])

    out = {}
    for i, (text, just) in state.items():
        width = sum(char_width(c, size) for c in text)
        half = size * 0.36
        out[i] = (text, just, -width / 2 if just == "Center" else (half - width) if just == "Right" else -half)
    return out


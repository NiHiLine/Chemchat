"""纯几何的整理工具（无 RDKit 依赖，可单独测试）。"""
from __future__ import annotations
import math


def snap_rotation(points, step_deg: float = 30.0, min_ratio: float = 1.3) -> float:
    """返回把主轴转到水平所需的旋转角（弧度），按 step_deg 取整，保证键角仍是 30° 的整数倍。
    形状接近圆形（没有明显主轴）时返回 0。"""
    n = len(points)
    if n < 3:
        return 0.0
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    d = math.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    lam1, lam2 = (sxx + syy) / 2 + d, (sxx + syy) / 2 - d
    if lam2 <= 1e-9 or lam1 / max(lam2, 1e-9) < min_ratio:
        return 0.0 if lam2 > 1e-9 else _line_case(sxx, syy, sxy, step_deg)
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    k = round(math.degrees(-theta) / step_deg)
    return math.radians(k * step_deg)


def _line_case(sxx, syy, sxy, step_deg):
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    return math.radians(round(math.degrees(-theta) / step_deg) * step_deg)


def rotate(points, angle: float):
    """绕质心旋转。"""
    n = len(points)
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    c, s = math.cos(angle), math.sin(angle)
    return [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in points]


def label_half_width(a, has_nbr: bool = True) -> float:
    """估算（杂）原子标签的半宽（pt），用于包围盒与片段间距。a 需有 z/symbol/h/charge（可选 radical/label）。"""
    custom_lbl = (getattr(a, "label", "") or "").strip()
    if custom_lbl:
        return max(8.0, 3.6 * (len(custom_lbl) + (1 if getattr(a, "charge", 0) else 0)) + 3.0)
    rad = getattr(a, "radical", 0) or 0
    if a.z == 6 and not a.charge and not rad and has_nbr:
        return 8.0
    chars = (
        len(a.symbol)
        + ((len(str(a.h)) + 1) if a.h > 1 else (1 if a.h == 1 else 0))
        + (1 if a.charge else 0)
        + (1 if rad else 0)
    )
    return max(8.0, 3.6 * chars + 3.0)


def _components(n: int, bonds) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for b in bonds:
        parent[find(b.a)] = find(b.b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def separate_fragments(atoms, bonds, gap: float = 18.0) -> int:
    """把互不相连的片段在平面上排布整齐。
    - 若为一个主要有机分子结构 + 小抗衡离子（如 乙酸钠 中的 Na+ 与 乙酸根）：
      将抗衡离子智能放置在主要分子上带相反电荷的原子的外侧紧邻处，形成规范优美的离子对；
    - 若为纯小无机盐离子对（如 [Na+].[OH-]、[Na+].[Cl-]）：
      使用紧凑间距（gap = 6pt），避免被过度拉伸疏离；
    - 其余多个独立多分子片段：按水平方向排开。"""
    comps = _components(len(atoms), bonds)
    if len(comps) < 2:
        return len(comps)

    # 1. 智能有机盐抗衡离子紧凑配对
    main_comps = [c for c in comps if len(c) >= 3]
    small_counterions = [c for c in comps if len(c) <= 2 and any(atoms[i].charge != 0 for i in c)]
    if len(main_comps) == 1 and len(small_counterions) == len(comps) - 1:
        main_c = main_comps[0]
        used_targets = set()
        for cf in small_counterions:
            q_c = sum(atoms[i].charge for i in cf)
            target_idx = None
            if q_c > 0:
                candidates = [i for i in main_c if atoms[i].charge < 0 and i not in used_targets]
                if candidates:
                    target_idx = candidates[0]
                else:
                    het = [i for i in main_c if atoms[i].z in (8, 7) and i not in used_targets]
                    if het:
                        target_idx = het[0]
            else:
                candidates = [i for i in main_c if atoms[i].charge > 0 and i not in used_targets]
                if candidates:
                    target_idx = candidates[0]
                else:
                    het = [i for i in main_c if atoms[i].z == 7 and i not in used_targets]
                    if het:
                        target_idx = het[0]

            if target_idx is not None:
                used_targets.add(target_idx)
                tx, ty = atoms[target_idx].x, atoms[target_idx].y
                nbrs = [b.b if b.a == target_idx else b.a for b in bonds if b.a == target_idx or b.b == target_idx]
                if nbrs:
                    avg_vx = sum(atoms[n].x - tx for n in nbrs) / len(nbrs)
                    avg_vy = sum(atoms[n].y - ty for n in nbrs) / len(nbrs)
                    d = (avg_vx ** 2 + avg_vy ** 2) ** 0.5
                    if d > 1e-4:
                        dir_x, dir_y = -avg_vx / d, -avg_vy / d
                    else:
                        dir_x, dir_y = 1.0, -0.6
                else:
                    dir_x, dir_y = 1.0, -0.6

                dist = 14.0
                cx, cy = tx + dir_x * dist, ty + dir_y * dist
                cur_cx = sum(atoms[i].x for i in cf) / len(cf)
                cur_cy = sum(atoms[i].y for i in cf) / len(cf)
                for i in cf:
                    atoms[i].x += (cx - cur_cx)
                    atoms[i].y += (cy - cur_cy)
        return len(comps)

    # 2. 纯小无机盐离子对：紧凑间距
    if all(len(c) <= 2 for c in comps):
        gap = 6.0

    # 3. 常规水平排开
    info = []
    for c in comps:
        has_nbr = len(c) > 1
        x0 = min(atoms[i].x - label_half_width(atoms[i], has_nbr=has_nbr) for i in c)
        x1 = max(atoms[i].x + label_half_width(atoms[i], has_nbr=has_nbr) for i in c)
        y0, y1 = min(atoms[i].y for i in c), max(atoms[i].y for i in c)
        info.append(dict(idx=c, x0=x0, x1=x1, cy=(y0 + y1) / 2, q=sum(atoms[i].charge for i in c)))
    pos = sorted((f for f in info if f["q"] > 0), key=lambda f: -len(f["idx"]))
    neu = sorted((f for f in info if f["q"] == 0), key=lambda f: -len(f["idx"]))
    neg = sorted((f for f in info if f["q"] < 0), key=lambda f: -len(f["idx"]))
    if len(pos) == 1 and len(neg) >= 2 and not neu:
        h = len(neg) // 2
        order = neg[:h] + pos + neg[h:]
    else:
        order = pos + neu + neg
    cursor = 0.0
    for f in order:
        dx, dy = cursor - f["x0"], -f["cy"]
        for i in f["idx"]:
            atoms[i].x += dx
            atoms[i].y += dy
        cursor += (f["x1"] - f["x0"]) + gap
    return len(comps)


from .geom.metrics import measure_run_width, measure_text_block


def char_width(ch: str, size: float) -> float:
    """原子标签里单个字符的精确宽度（pt），委托给 geom.metrics 单一真值。"""
    if not ch or size <= 0:
        return 0.0
    return measure_run_width(ch, font_name="Arial", font_size=float(size))


def text_width(t: str, size: float) -> float:
    """名称、英文名、分子式与中英混排说明文字的精确宽度（pt，多行取最宽行），委托给 geom.metrics 单一真值。"""
    if not t or size <= 0:
        return 0.0
    return measure_text_block(t, font_size=float(size), font_name="Arial")[0]

"""测试辅助：造 Mol2D（不需要 RDKit）。"""
import math
from chemchat.model import Atom2D, Bond2D, Mol2D

L = 14.4


def chain(n: int, name: str, sub: str = "", formula: str = "", hetero: bool = True) -> Mol2D:
    """n 个碳的锯齿链，两端 NH2 / OH；宽度约 n * 12.5 pt。"""
    at, bd = [], []
    for i in range(n):
        at.append(Atom2D(6, "C", i * L * math.cos(math.radians(30)), (i % 2) * L * 0.5, 2))
        if i:
            bd.append(Bond2D(i - 1, i))
    if hetero:
        at.append(Atom2D(7, "N", -L * 0.87, -L * 0.5, 2)); bd.append(Bond2D(len(at) - 1, 0))
        at.append(Atom2D(8, "O", at[n - 1].x + L * 0.87, at[n - 1].y - L * 0.5, 1)); bd.append(Bond2D(n - 1, len(at) - 1))
    m = Mol2D(at, bd, name=name, sub=sub)
    m.formula = formula
    return m


def units(widths, **kw):
    """widths：每个分子的碳链长度，决定宽度。"""
    return [chain(w, f"m{i}", **kw) for i, w in enumerate(widths)]

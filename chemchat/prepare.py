"""清单 → 待画单元（Unit）：解析 SMILES、画 2D 坐标、命名、自检用的 SMILES。不涉及任何输出（文件或 ChemDraw）。"""
from __future__ import annotations
from dataclasses import dataclass, field

from . import pubchem
from .compounds import Compound, name_lines, resolve
from .model import Mol2D
from .options import RenderOptions
from .styles import get_style


@dataclass
class Unit:
    mol: Mol2D                       # 排版数据：name / sub / formula 已设置
    smiles: str = ""                 # 最终采用的 SMILES（读回核对用）
    source: str = ""
    formula: str = ""
    mw: float | None = None
    warnings: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.mol.name


def prepare_units(compounds: list[Compound], opts: RenderOptions | None = None) -> tuple[list[Unit], list[dict]]:
    """返回 (units, errors)。units 保持清单顺序；解析失败的化合物进 errors，不影响其他。"""
    from .chem2d import RefPool, depict          # RDKit 延迟导入，纯逻辑测试不需要它
    opts = opts or RenderOptions()
    preset = get_style(getattr(opts, "style", None))
    units, errors = [], []
    pool = RefPool()
    prefetched = pubchem.fetch_many([c.query for c in compounds if c.query]) if opts.use_pubchem else {}
    for c in compounds:
        try:
            resolve(c, opts.use_pubchem, prefetched)
            name, sub = name_lines(c, opts.show_english)
            dep = depict(c.smiles, name, sub, ref=pool.pick(c.smiles), bond_length=preset.bond_length)
            pool.add(dep)
            m = dep.mol2d
            m.formula = c.info.get("formula", "") if opts.show_formula else ""
            units.append(Unit(m, c.smiles, c.source, c.info.get("formula", ""), c.info.get("mw"), list(c.warnings)))
        except Exception as e:
            errors.append(dict(name=c.query or c.smiles, error=str(e)))
    return units, errors

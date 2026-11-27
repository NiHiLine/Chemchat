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
    is_placeholder: bool = False     # True 时仅渲染文本占位符（无 <fragment>）
    query: str = ""                  # 原始查询名（用于多步去重归一化）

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
    to_prefetch = [c.query for c in compounds if c.query and not (c.placeholder and not c.smiles)]
    prefetched = pubchem.fetch_many(to_prefetch) if (opts.use_pubchem and to_prefetch) else {}
    for c in compounds:
        if c.placeholder and not c.smiles:
            label = c.display or c.query or "Placeholder"
            m = Mol2D([], [], name=label)
            units.append(Unit(m, "", "placeholder", "", None, list(c.warnings),
                              is_placeholder=True, query=c.query))
            continue
        try:
            resolve(c, opts.use_pubchem, prefetched)
            name, sub = name_lines(c, opts.show_english)
            dep = depict(c.smiles, name, sub, ref=pool.pick(c.smiles), bond_length=preset.bond_length)
            pool.add(dep)
            m = dep.mol2d
            m.formula = c.info.get("formula", "") if opts.show_formula else ""
            units.append(Unit(m, c.smiles, c.source, c.info.get("formula", ""), c.info.get("mw"),
                              list(c.warnings), is_placeholder=False, query=c.query))
        except Exception as e:
            errors.append(dict(name=c.query or c.smiles, error=str(e)))
    return units, errors

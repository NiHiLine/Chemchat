"""清单 → 待画单元（Unit）：解析 SMILES、画 2D 坐标、命名、自检用的 SMILES。不涉及任何输出（文件或 ChemDraw）。"""
from __future__ import annotations
from dataclasses import dataclass, field

from . import data, pubchem
from .compounds import Compound, _expected_single_cip, name_lines, resolve
from .log import get_logger
from .model import Mol2D
from .options import RenderOptions
from .styles import get_style

_LOG = get_logger(__name__)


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


def _rendered_centers(mol2d: Mol2D) -> list[tuple[int, str]]:
    from rdkit import Chem
    from .cdxml import build_cdxml
    from .selfcheck import cdxml_to_molblocks

    xml, _ = build_cdxml([mol2d])
    blocks = cdxml_to_molblocks(xml)
    if not blocks:
        return []
    rendered = Chem.MolFromMolBlock(blocks[0], sanitize=True, removeHs=True)
    if rendered is None:
        return []
    return Chem.FindMolChiralCenters(rendered, includeUnassigned=True, useLegacyImplementation=False)


def _verify_rendered_cip(mol2d: Mol2D, expected_smiles: str, name_hint: str, query: str) -> str | None:
    """用 RDKit 校验渲染后的 2D 楔形/虚线键是否与目标 CIP 构型一致；单手性中心若意外反转则自动翻转纠正。"""
    from .chem2d import cip_labels

    if not mol2d.atoms or not mol2d.bonds:
        return None
    exp_cip = cip_labels(expected_smiles)
    prefix_cip = _expected_single_cip(name_hint) or _expected_single_cip(query)
    if not exp_cip and not prefix_cip:
        return None

    centers = _rendered_centers(mol2d)
    got_cip = "".join(sorted(c for _, c in centers if c in ("R", "S")))
    target = prefix_cip or exp_cip
    if got_cip == target:
        _LOG.debug("CIP 校验通过: query=%r smiles=%r centers=%s", query, expected_smiles, centers)
        return None

    # 防御性兜底：若 2D 构象楔形键在单手性中心上发生意外翻转，反转 wedge<->hash 并重检
    if len(target) == 1 and len(centers) == 1 and centers[0][1] in ("R", "S") and centers[0][1] != target:
        for b in mol2d.bonds:
            if b.stereo == "wedge":
                b.stereo = "hash"
            elif b.stereo == "hash":
                b.stereo = "wedge"
        centers2 = _rendered_centers(mol2d)
        got_cip2 = "".join(sorted(c for _, c in centers2 if c in ("R", "S")))
        if got_cip2 == target:
            _LOG.warning("2D 楔形键渲染后与期望构型不符，已自动翻转校准: query=%r -> (%s)", query, target)
            return f"已校准 2D 立体键方向以匹配 ({target}) 构型"
    _LOG.warning("CIP 校验不一致: query=%r expected=%s got=%s centers=%s", query, target, got_cip, centers)
    return f"渲染立体构型 ({got_cip or '?'}) 与期望 ({target}) 不一致，请核对"


def prepare_units(
    compounds: list[Compound],
    opts: RenderOptions | None = None,
    *,
    request: str = "",
) -> tuple[list[Unit], list[dict]]:
    """返回 (units, errors)。units 保持清单顺序；解析失败的化合物进 errors，不影响其他。"""
    from .chem2d import RefPool, depict          # RDKit 延迟导入，纯逻辑测试不需要它
    from .coord_templates import build_coord_template, resolve_coord_template_spec

    opts = opts or RenderOptions()
    preset = get_style(getattr(opts, "style", None))
    units, errors = [], []
    pool = RefPool()

    resolved_coords: list[tuple[str, dict, str]] = [
        resolve_coord_template_spec(
            getattr(c, "coord_template", ""),
            getattr(c, "template_params", None),
            name=getattr(c, "query", ""),
            label=getattr(c, "display", ""),
            smiles=getattr(c, "smiles", ""),
            request=request,
        )
        for c in compounds
    ]

    def _needs_pubchem(idx: int, c: Compound) -> bool:
        if resolved_coords[idx][0]:
            return False
        if not c.query or (c.placeholder and not c.smiles):
            return False
        local = data.lookup_local_dict(c.query)
        if local and local.get("prefer_local", True):
            return False
        return True

    to_prefetch = [c.query for i, c in enumerate(compounds) if _needs_pubchem(i, c)]
    prefetched = pubchem.fetch_many(to_prefetch) if (opts.use_pubchem and to_prefetch) else {}
    for idx, c in enumerate(compounds):
        tpl_name, tpl_params, clean_cap = resolved_coords[idx]
        if tpl_name:
            try:
                disp_name = clean_cap or c.display or c.query or tpl_name
                m = build_coord_template(
                    tpl_name,
                    tpl_params,
                    bond_length=preset.bond_length,
                    name=disp_name,
                    sub=(c.sub or "").strip(),
                )
                units.append(
                    Unit(
                        m,
                        "",
                        "coord_template",
                        "",
                        None,
                        list(c.warnings),
                        is_placeholder=False,
                        query=c.query or disp_name,
                    )
                )
            except Exception as e:
                errors.append(dict(name=c.query or c.display or tpl_name, error=str(e)))
            continue
        if c.placeholder and not c.smiles:
            label = c.display or c.query or "Placeholder"
            m = Mol2D([], [], name=label)
            units.append(Unit(m, "", "placeholder", "", None, list(c.warnings),
                              is_placeholder=True, query=c.query))
            continue
        try:
            prefer_zh = bool(getattr(opts, "prefer_chinese", False)) and not opts.show_english
            resolve(c, opts.use_pubchem, prefetched, prefer_chinese=prefer_zh)
            name, sub = name_lines(c, opts.show_english, prefer_chinese=prefer_zh)
            dep = depict(c.smiles, name, sub, ref=pool.pick(c.smiles), bond_length=preset.bond_length)
            pool.add(dep)
            m = dep.mol2d
            m.formula = c.info.get("formula", "") if opts.show_formula else ""
            cip_warn = _verify_rendered_cip(m, c.smiles, name, c.query)
            warns = list(c.warnings)
            if cip_warn:
                warns.append(cip_warn)
            units.append(Unit(m, c.smiles, c.source, c.info.get("formula", ""), c.info.get("mw"),
                              warns, is_placeholder=False, query=c.query))
        except Exception as e:
            errors.append(dict(name=c.query or c.smiles, error=str(e)))
    return units, errors

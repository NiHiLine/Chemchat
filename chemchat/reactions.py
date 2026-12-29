"""化学反应方程式与多步反应路线排版支持（Reaction & Multi-Step Pathway Layout）。

支持单步与多步连续反应方程式的 IUPAC / ACS Document 1996 规范排版：
  - 多步串联中间体去重（Canonical SMILES / 名称归一化）
  - 试剂居上、条件与收率居下的分层标注，超宽自动换行并重算垂直留白
  - 5 种反应箭头（single / equilibrium / resonance / dashed / retrosynthesis）
  - 超画布宽度自动折行且行间距一致
  - 整套反应式单块 full_cdxml 原子化输出（单 <group> 包裹）
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace as _dc_replace
import itertools
import math
import re

from .cdxml import (
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
    _fmt,
    _fragment,
    _rich_text_el,
    _text_el,
)
from .ir import normalize_arrow_type, normalize_yield, split_condition_items
from .model import Rect
from .prepare import Unit
from .styles import StylePreset, get_style
from .tidy import text_width
from .xml_emit.arrows import build_reaction_arrow_xml
from .xml_emit.doc import wrap_cdxml_document

_PAGE_MARGIN = 36.0

_CATALYST_SLASH_RE = re.compile(
    r"(?i)\b(?:Pd|Pt|Rh|Ru|Ni|Cu|Au|Ag|Fe|Co|Ir)/(?:C|SiO2|Al2O3|BaSO4|CaCO3|TiO2)\b"
)


@dataclass
class ReactionScheme:
    reactants: list[Unit]
    products: list[Unit]
    reagents: str = ""        # 箭头上方标注（催化剂、试剂，例如 "HBr", "conc. H2SO4"）
    conditions: str = ""      # 箭头下方标注（温度、时间、溶剂，例如 "Et2O, 0 °C -> rt", "reflux, 2 h"）
    title: str = ""           # 反应名称 / 说明
    arrow_len: float = 72.0   # 箭头基础长度（pt）
    gap: float = 22.0         # 分子与符号/箭头间的水平间距（充足留白，严禁箭头穿透结构）
    plus_gap: float = 14.0
    yield_text: str = ""
    arrow_type: str = "single"
    reagents_above: list[str] | None = None
    conditions_below: list[str] | None = None
    structures_above: list[Unit] = field(default_factory=list)
    structures_below: list[Unit] = field(default_factory=list)


@dataclass
class ReactionStepSpec:
    """已解析的单个反应步骤（包含 Unit 对象与条件/收率/箭头类型）。"""

    reactants: list[Unit]
    products: list[Unit]
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    arrow_type: str = "single"
    structures_above: list[Unit] = field(default_factory=list)
    structures_below: list[Unit] = field(default_factory=list)


@dataclass
class ReactionPathwayScheme:
    """多步反应路线排版输入。"""

    steps: list[ReactionStepSpec]
    title: str = ""
    arrow_len: float = 72.0
    gap: float = 14.0
    plus_gap: float = 14.0


_SMALL_REAGENT_PROMOTION: dict[str, tuple[str, tuple[str, ...]]] = {
    "nitric acid": ("HNO3", ("hno3", "dil. hno3", "conc. hno3", "fuming hno3", "硝酸", "稀硝酸")),
    "hno3": ("HNO3", ("hno3", "nitric acid", "dil. hno3", "conc. hno3")),
    "sulfuric acid": ("H2SO4", ("h2so4", "conc. h2so4", "dil. h2so4", "硫酸", "浓硫酸")),
    "h2so4": ("H2SO4", ("h2so4", "sulfuric acid")),
    "hydrochloric acid": ("HCl", ("hcl", "conc. hcl", "盐酸")),
    "hcl": ("HCl", ("hcl", "hydrochloric acid")),
    "acetic anhydride": ("Ac2O", ("ac2o", "(ch3co)2o", "acetic anhydride", "乙酸酐")),
    "acetyl chloride": ("AcCl", ("accl", "ch3cocl", "acetyl chloride", "乙酰氯")),
    "sodium hydroxide": ("NaOH", ("naoh", "sodium hydroxide", "氢氧化钠")),
    "potassium hydroxide": ("KOH", ("koh", "potassium hydroxide", "氢氧化钾")),
    "hydrogen": ("H2", ("h2", "hydrogen", "氢气")),
    "water": ("H2O", ("h2o", "water", "水")),
    "acetic acid": ("AcOH", ("acoh", "ch3cooh", "hoac", "acetic acid", "乙酸", "醋酸")),
    "ammonia": ("NH3", ("nh3", "ammonia", "氨")),
    "bromine": ("Br2", ("br2", "bromine", "溴")),
    "thionyl chloride": ("SOCl2", ("socl2", "thionyl chloride", "氯化亚砜")),
    "hydrogen peroxide": ("H2O2", ("h2o2", "hydrogen peroxide", "过氧化氢", "双氧水")),
    "sodium borohydride": ("NaBH4", ("nabh4", "sodium borohydride", "硼氢化钠")),
    "lithium aluminum hydride": ("LiAlH4", ("lialh4", "lah", "lithium aluminum hydride", "四氢铝锂")),
}

_SMALL_REAGENT_SMILES: dict[str, str] = {
    "O=[N+]([O-])O": "nitric acid",
    "O=S(=O)(O)O": "sulfuric acid",
    "Cl": "hydrochloric acid",
    "CC(=O)OC(C)=O": "acetic anhydride",
    "CC(=O)Cl": "acetyl chloride",
    "[Na+].[OH-]": "sodium hydroxide",
    "[OH-].[Na+]": "sodium hydroxide",
    "[K+].[OH-]": "potassium hydroxide",
    "[OH-].[K+]": "potassium hydroxide",
    "[HH]": "hydrogen",
    "O": "water",
    "CC(=O)O": "acetic acid",
    "N": "ammonia",
    "BrBr": "bromine",
    "O=S(Cl)Cl": "thionyl chloride",
    "OO": "hydrogen peroxide",
}


@dataclass
class ReactionStep:
    name: str                 # 步骤名称（供 UI 显示进度）
    cdxml: str                # 可独立插入 ChemDraw 的 CDXML
    target_rect: Rect         # 在页面上的目标绝对外框


@dataclass
class _DeduplicatedStep:
    index: int
    drawn_reactants: list[Unit]
    products: list[Unit]
    reagents_above: list[str]
    conditions_below: list[str]
    yield_text: str
    arrow_type: str
    chained: bool
    structures_above: list[Unit] = field(default_factory=list)
    structures_below: list[Unit] = field(default_factory=list)
    matched_prev_indices: list[int] = field(default_factory=list)


@dataclass
class _ArrowSpec:
    above_lines: list[str]
    below_lines: list[str]
    eff_arrow_len: float
    arrow_type: str
    shaft_pad: float
    line_h: float
    top_req: float
    bottom_req: float
    structures_above: list[Unit] = field(default_factory=list)
    structures_below: list[Unit] = field(default_factory=list)
    above_struct_w: float = 0.0
    above_struct_h: float = 0.0
    below_struct_w: float = 0.0
    below_struct_h: float = 0.0
    above_struct_nlines: int = 0
    below_struct_nlines: int = 0


def _replace_greek_prefixes(text: str, *, include_gamma: bool = True) -> str:
    """将英文希腊字母前缀（epsilon-/alpha-/beta-/gamma-）替换为标准希腊符号。"""
    t = re.sub(r"(?i)\bepsilon-", "ε-", text)
    t = re.sub(r"(?i)\balpha-", "α-", t)
    t = re.sub(r"(?i)\bbeta-", "β-", t)
    if include_gamma:
        t = re.sub(r"(?i)\bgamma-", "γ-", t)
    return t


def _clean_condition_text(text: str) -> str:
    """依据 IUPAC/ACS 规范清洗条件文本：规范希腊字母、清理机理名、清理多余中文与冗余 Δ。"""
    if not text:
        return ""
    t = _replace_greek_prefixes(text.strip(), include_gamma=True)
    t = re.sub(r"(?i)\b(rearrangement|hydrolysis|重排|水解)\b", "", t).strip(" ,，")
    t = re.sub(r"\(或[^)]+\)", "", t).strip()
    if re.search(r"\d+\s*°C", t):
        t = re.sub(r"(?i)\s*,\s*(\bdelta\b|[Δ△])", "", t)
        t = re.sub(r"(?i)(\bdelta\b|[Δ△])\s*,\s*", "", t)
        t = re.sub(r"(?i)^\s*(\bdelta\b|[Δ△])\s*", "", t)
        t = re.sub(r"(?i)\s*(\bdelta\b|[Δ△])\s*$", "", t)
        t = re.sub(r"(?i)\bdelta\b|[Δ△]", "", t)
    t = re.sub(r"(\d+)\s*-\s*(\d+)", r"\1–\2", t)
    t = re.sub(r"(\d+)\s*(°C|h|min|s|atm|equiv|eq)\b", r"\1 \2", t)
    return t.strip(" ,，")


def _format_chem_label(name: str) -> str:
    """规范化化合物名称（如将英文单词 epsilon- 替换为希腊字母 ε-）。"""
    if not name:
        return ""
    return _replace_greek_prefixes(name.strip(), include_gamma=True)


def _condition_text_el(tid: int, x: float, y: float, text: str, fs: float, just: str = "Center") -> str:
    """生成带化学式下标与 ACS 斜体构型的条件文本 XML（条件文本化学式沿用 face=96）。"""
    return _rich_text_el(
        tid,
        x,
        y,
        text,
        fs,
        base_face=0,
        just=just,
        formulas=True,
        italics=True,
        formula_mode="formula",
    )


def _wrap_cdxml(
    body: str,
    preset: StylePreset,
    total_w: float,
    total_h: float,
    ids,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    pad: float = 50.0,
    print_margins: str | None = None,
) -> str:
    pw_val = max(total_w + pad, page_w)
    ph_val = max(total_h + pad, page_h)
    wp = max(1, math.ceil(pw_val / max(1.0, page_w)))
    hp = max(1, math.ceil(ph_val / max(1.0, page_h)))
    return wrap_cdxml_document(
        body,
        preset,
        wp * page_w,
        hp * page_h,
        width_pages=wp,
        height_pages=hp,
        drawing_space="poster",
        include_cjk=None,
        include_xml_header=True,
        page_id=next(ids),
        creation_program="ChemChat",
        print_margins=print_margins,
    )


def _canonical_smiles(smiles: str) -> str:
    s = (smiles or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        if m is not None:
            return Chem.MolToSmiles(m, isomericSmiles=True)
    except Exception:
        pass
    return s


def _unit_keys(u: Unit) -> set[str]:
    keys: set[str] = set()
    if u.smiles and not u.is_placeholder:
        csmi = _canonical_smiles(u.smiles)
        if csmi:
            keys.add(f"smi:{csmi}")
    for raw in (u.query, u.name):
        norm = _format_chem_label(raw).strip().lower()
        if norm:
            keys.add(f"name:{norm}")
    return keys


def _as_pathway(scheme: ReactionScheme | ReactionPathwayScheme) -> ReactionPathwayScheme:
    if isinstance(scheme, ReactionPathwayScheme):
        return scheme
    above = (
        list(scheme.reagents_above)
        if scheme.reagents_above is not None
        else split_condition_items(scheme.reagents)
    )
    below = (
        list(scheme.conditions_below)
        if scheme.conditions_below is not None
        else split_condition_items(scheme.conditions)
    )
    step = ReactionStepSpec(
        reactants=list(scheme.reactants),
        products=list(scheme.products),
        reagents_above=above,
        conditions_below=below,
        yield_text=scheme.yield_text,
        arrow_type=scheme.arrow_type,
        structures_above=list(scheme.structures_above),
        structures_below=list(scheme.structures_below),
    )
    return ReactionPathwayScheme(
        steps=[step],
        title=scheme.title,
        arrow_len=scheme.arrow_len,
        gap=scheme.gap,
        plus_gap=scheme.plus_gap,
    )


def _match_small_reagent(u: Unit) -> tuple[str, tuple[str, ...]] | None:
    if u.is_placeholder:
        return None
    for raw in (u.query, u.name):
        k = (raw or "").strip().lower()
        if k in _SMALL_REAGENT_PROMOTION:
            return _SMALL_REAGENT_PROMOTION[k]
    if u.smiles:
        csmi = _canonical_smiles(u.smiles)
        canon_key = _SMALL_REAGENT_SMILES.get(csmi)
        if canon_key and canon_key in _SMALL_REAGENT_PROMOTION:
            return _SMALL_REAGENT_PROMOTION[canon_key]
    return None


def _reagent_already_listed(u: Unit, reagents_above: list[str]) -> bool:
    joined = " ".join(reagents_above).lower()
    if not joined:
        return False
    for raw in (u.query, u.name):
        k = (raw or "").strip().lower()
        if k and k in joined:
            return True
    promo = _match_small_reagent(u)
    if promo:
        formula, aliases = promo
        if formula.lower() in joined or any(al in joined for al in aliases):
            return True
    return False


def _clean_step_reagents(
    drawn_reactants: list[Unit],
    reagents_above: list[str],
    *,
    is_multistep: bool,
    step_index: int,
    chained: bool,
) -> tuple[list[Unit], list[str]]:
    """剔除已在 reagents_above 重复出现的反应物，并在多步合成中将多余无机/小分子试剂提升至箭头上方。"""
    above = list(reagents_above)
    kept: list[Unit] = []
    for idx, u in enumerate(drawn_reactants):
        has_other_substrate = bool(kept) or any(
            not _reagent_already_listed(other, above) for other in drawn_reactants[idx + 1 :]
        )
        can_drop = chained or (step_index > 0) or has_other_substrate
        if can_drop and _reagent_already_listed(u, above):
            continue
        if is_multistep and (chained or has_other_substrate):
            promo = _match_small_reagent(u)
            if promo is not None:
                formula, _ = promo
                if not _reagent_already_listed(u, above):
                    above.append(formula)
                continue
        kept.append(u)
    return kept, above


def deduplicate_steps(steps: list[ReactionStepSpec]) -> list[_DeduplicatedStep]:
    """多步反应中间体去重：第 N+1 步若匹配第 N 步产物（按 Canonical SMILES/名称），则复用而不重复绘制。"""
    is_multistep = len(steps) >= 2
    out: list[_DeduplicatedStep] = []
    for idx, step in enumerate(steps):
        arrow_type = normalize_arrow_type(step.arrow_type)
        if idx == 0:
            drawn, above = _clean_step_reagents(
                list(step.reactants),
                list(step.reagents_above),
                is_multistep=is_multistep,
                step_index=idx,
                chained=False,
            )
            out.append(
                _DeduplicatedStep(
                    index=idx,
                    drawn_reactants=drawn,
                    products=list(step.products),
                    reagents_above=above,
                    conditions_below=list(step.conditions_below),
                    yield_text=step.yield_text,
                    arrow_type=arrow_type,
                    chained=False,
                    structures_above=list(step.structures_above),
                    structures_below=list(step.structures_below),
                    matched_prev_indices=[],
                )
            )
            continue

        prev_products = steps[idx - 1].products
        if not step.reactants and prev_products:
            out.append(
                _DeduplicatedStep(
                    index=idx,
                    drawn_reactants=[],
                    products=list(step.products),
                    reagents_above=list(step.reagents_above),
                    conditions_below=list(step.conditions_below),
                    yield_text=step.yield_text,
                    arrow_type=arrow_type,
                    chained=True,
                    structures_above=list(step.structures_above),
                    structures_below=list(step.structures_below),
                    matched_prev_indices=list(range(len(prev_products))),
                )
            )
            continue

        prev_keys = [_unit_keys(p) for p in prev_products]
        used_prev: set[int] = set()
        remaining: list[Unit] = []
        matched_any = False
        for r in step.reactants:
            r_keys = _unit_keys(r)
            matched_idx = None
            for p_idx, p_k in enumerate(prev_keys):
                if p_idx not in used_prev and r_keys & p_k:
                    matched_idx = p_idx
                    break
            if matched_idx is not None:
                used_prev.add(matched_idx)
                matched_any = True
            else:
                remaining.append(r)

        raw_drawn = remaining if matched_any else list(step.reactants)
        drawn, above = _clean_step_reagents(
            raw_drawn,
            list(step.reagents_above),
            is_multistep=is_multistep,
            step_index=idx,
            chained=matched_any,
        )
        out.append(
            _DeduplicatedStep(
                index=idx,
                drawn_reactants=drawn,
                products=list(step.products),
                reagents_above=above,
                conditions_below=list(step.conditions_below),
                yield_text=step.yield_text,
                arrow_type=arrow_type,
                chained=matched_any,
                structures_above=list(step.structures_above),
                structures_below=list(step.structures_below),
                matched_prev_indices=sorted(used_prev),
            )
        )
    return out


def reaction_drawn_units(scheme: ReactionScheme | ReactionPathwayScheme) -> list[Unit]:
    """按文档发射顺序返回实际绘制出 <fragment> 的非占位符 Unit 列表，供结构自检 1:1 核对。"""
    pathway = _as_pathway(scheme)
    dedup = deduplicate_steps(pathway.steps)
    units: list[Unit] = []
    for st in dedup:
        for u in st.drawn_reactants:
            if not u.is_placeholder:
                units.append(u)
        for u in st.structures_above:
            if not u.is_placeholder:
                units.append(u)
        for u in st.structures_below:
            if not u.is_placeholder:
                units.append(u)
        for u in st.products:
            if not u.is_placeholder:
                units.append(u)
    return units


def _tokenize_condition_item(item: str) -> list[str]:
    """按 ', ' / '; ' / ' / ' 安全拆分条件片段，保留 '10% Pd/C' 与紧凑体系如 'H2O/AcOH'。"""
    cleaned = _clean_condition_text(item)
    if not cleaned:
        return []
    return [sp.strip() for sp in re.split(r"(?:;\s*|,\s+|\s+/\s+)", cleaned) if sp.strip()]


def _wrap_condition_tokens(tokens: list[str], cfs: float, max_w: float) -> list[str]:
    if not tokens:
        return []
    expanded: list[str] = []
    for tok in tokens:
        if (
            text_width(tok, cfs) > max_w
            and "/" in tok
            and not _CATALYST_SLASH_RE.search(tok)
            and not re.search(r"\d/\d", tok)
        ):
            expanded.extend(p.strip() for p in tok.split("/") if p.strip())
        else:
            expanded.append(tok)
    lines: list[str] = []
    cur = expanded[0]
    for tok in expanded[1:]:
        cand = f"{cur}, {tok}"
        if text_width(cand, cfs) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return lines


_LEADING_ID_RE = re.compile(r"<\w+\s+[^>]*?\bid=\"([^\"]+)\"")


def _leading_xml_id(xml_str: str) -> str:
    m = _LEADING_ID_RE.search(xml_str or "")
    return m.group(1) if m else ""


def _align_pathway_species(dedup_steps: list[_DeduplicatedStep], bond_length: float) -> None:
    """对整条反应路线的主物种执行 MCS 骨架朝向锁定（Δθ_MCS <= 2.0°），并确保锚点 6 元芳香环尖顶朝向。"""
    try:
        from .chem2d import (
            _find_linear_para_aryl_axis,
            _mol2d_to_sanitized_rdmol,
            align_mol2d_to_reference,
            ensure_aromatic_six_ring_pointy_top_mol2d,
            mcs_atom_count,
        )
    except Exception:
        return

    def _is_linear_para_unit(u: Unit) -> bool:
        try:
            rd_u = _mol2d_to_sanitized_rdmol(u.mol)
            aro6_u = [
                tuple(r)
                for r in rd_u.GetRingInfo().AtomRings()
                if len(r) == 6 and all(rd_u.GetAtomWithIdx(i).GetIsAromatic() for i in r)
            ]
            return _find_linear_para_aryl_axis(rd_u, aro6_u) is not None
        except Exception:
            return False

    ordered_units: list[Unit] = []
    seen_ids: set[int] = set()
    for st in dedup_steps:
        for u in st.drawn_reactants + st.products:
            if u.is_placeholder or len(u.mol.atoms) < 5:
                continue
            if id(u) not in seen_ids:
                seen_ids.add(id(u))
                ordered_units.append(u)
    if not ordered_units:
        return

    def _has_ring(u: Unit) -> bool:
        n = len(u.mol.atoms)
        m = sum(1 for b in u.mol.bonds if not b.partial)
        return m >= n and n >= 5

    # 优先选最大含环物种（如最终产物或最大核心骨架）作为锚点，保证长链/复杂官能团保持舒展横向布局且 6 元芳环尖顶朝上
    ring_units = [u for u in ordered_units if _has_ring(u)]
    if ring_units:
        anchor = max(ring_units, key=lambda u: len(u.mol.atoms))
    else:
        anchor = max(ordered_units, key=lambda u: len(u.mol.atoms))

    def _copy_unit(orig: Unit, new_mol) -> Unit:
        return Unit(
            mol=new_mol,
            smiles=orig.smiles,
            source=orig.source,
            formula=orig.formula,
            mw=orig.mw,
            warnings=list(orig.warnings),
            is_placeholder=orig.is_placeholder,
            query=orig.query,
        )

    aligned_map: dict[int, Unit] = {}
    anchor_aligned = _copy_unit(anchor, ensure_aromatic_six_ring_pointy_top_mol2d(anchor.mol))
    aligned_map[id(anchor)] = anchor_aligned
    pool: list[Unit] = [anchor_aligned]
    linear_frame_ids: set[int] = {id(anchor_aligned)} if _is_linear_para_unit(anchor_aligned) else set()

    # 按重原子数从大到小依次向已对齐池锁角，避免高对称小分子（如裸苯环）把大侧链带偏
    remaining = sorted(
        [u for u in ordered_units if id(u) != id(anchor)],
        key=lambda u: len(u.mol.atoms),
        reverse=True,
    )
    for u in remaining:
        if id(u) in aligned_map:
            continue
        best_ref: Unit | None = None
        best_mcs = 4
        u_is_linear = _is_linear_para_unit(u)
        # 优先选择 MCS 原子数最大的参考；平手时优先较大/先入池的核心参考
        # 若参考处于水平平顶联苯/对位骨架坐标系而当前物种为非对位单环（如 PhB(OH)2），仅在共享 >=7 原子（超越裸苯环）时才强锁角
        for ref_u in pool:
            cnt = mcs_atom_count(u.mol, ref_u.mol)
            req_mcs = 7 if (id(ref_u) in linear_frame_ids and not u_is_linear) else 5
            if cnt >= req_mcs and cnt > best_mcs:
                best_mcs = cnt
                best_ref = ref_u
        if best_ref is not None:
            new_mol = align_mol2d_to_reference(
                u.mol,
                best_ref.mol,
                smiles=u.smiles,
                ref_smiles=best_ref.smiles,
                bond_length=bond_length,
                min_atoms=5,
            )
            in_linear_frame = u_is_linear or (id(best_ref) in linear_frame_ids)
        else:
            new_mol = ensure_aromatic_six_ring_pointy_top_mol2d(u.mol)
            in_linear_frame = u_is_linear
        u_aligned = _copy_unit(u, new_mol)
        aligned_map[id(u)] = u_aligned
        pool.append(u_aligned)
        if in_linear_frame:
            linear_frame_ids.add(id(u_aligned))

    for st in dedup_steps:
        st.drawn_reactants = [aligned_map.get(id(u), u) for u in st.drawn_reactants]
        st.products = [aligned_map.get(id(u), u) for u in st.products]


def _measure_arrow_structures(
    units: list[Unit],
    cfs: float,
    gap: float = 12.0,
) -> tuple[float, float, int, list[tuple[float, float, float, list[str]]]]:
    """测量箭头上方/下方 2D 试剂结构排布尺寸，返回 (row_w, max_sh, max_nlines, items)。"""
    if not units:
        return 0.0, 0.0, 0, []
    items: list[tuple[float, float, float, list[str]]] = []
    for u in units:
        uname = _format_chem_label(u.name)
        if u.is_placeholder:
            disp = f"[{uname or 'Reagent'}]"
            sw = max(32.0, text_width(disp, cfs) + 6.0)
            sh = cfs + 6.0
            items.append((sw, sw, sh, []))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            sw = max(1.0, bx1 - bx0)
            sh = max(1.0, by1 - by0)
            nlines = _wrap_compound_name(uname, cfs, sw) if uname else []
            nw = max((text_width(ln, cfs) for ln in nlines), default=0.0)
            items.append((max(sw, nw), sw, sh, nlines))
    row_w = sum(it[0] for it in items) + gap * max(0, len(items) - 1)
    max_sh = max((it[2] for it in items), default=0.0)
    max_nlines = max((len(it[3]) for it in items), default=0)
    return row_w, max_sh, max_nlines, items


def _prepare_arrow_conditions(
    reagents_above: list[str],
    conditions_below: list[str],
    yield_text: str,
    arrow_type: str,
    fs: float,
    base_arrow_len: float,
    max_cond_width: float = 110.0,
    *,
    arrow_margin: float = 24.0,
    min_arrow_len: float = 56.0,
    structures_above: list[Unit] | tuple[Unit, ...] = (),
    structures_below: list[Unit] | tuple[Unit, ...] = (),
) -> _ArrowSpec:
    above_tokens: list[str] = []
    for item in reagents_above:
        above_tokens.extend(_tokenize_condition_item(item))

    below_tokens: list[str] = []
    for item in conditions_below:
        below_tokens.extend(_tokenize_condition_item(item))

    norm_yield = normalize_yield(yield_text)
    if norm_yield:
        joined_below = ", ".join(below_tokens).lower()
        if norm_yield.lower() not in joined_below:
            below_tokens.append(norm_yield)

    # 跨条目去除与明确温度（如 100–130 °C）重复的冗余 Δ / delta
    if any(re.search(r"\d+\s*°C", t) for t in below_tokens):
        below_tokens = [t for t in below_tokens if not re.fullmatch(r"(?i)(?:delta|[Δ△])", t.strip())]
    if any(re.search(r"\d+\s*°C", t) for t in above_tokens):
        above_tokens = [t for t in above_tokens if not re.fullmatch(r"(?i)(?:delta|[Δ△])", t.strip())]

    # 单一物理条件（无试剂、无 2D 试剂结构、无单独收率时）：条件移至箭头上方，下方留空
    if not above_tokens and not structures_above and len(below_tokens) == 1 and not norm_yield:
        above_tokens = below_tokens
        below_tokens = []

    cfs = max(6.0, fs - 1.0)
    above_lines = _wrap_condition_tokens(above_tokens, cfs, max_cond_width)
    below_lines = _wrap_condition_tokens(below_tokens, cfs, max_cond_width)
    # 2 条短条件 + 收率（如 DCM, reflux + quant. 或 DCM, 0 °C + 85%）优先排成整齐 2 行，避免在紧凑单行下堆叠 3 瘦行
    if len(below_tokens) == 3 and len(below_lines) == 3:
        t0, t1, t2 = below_tokens
        pair_01 = f"{t0}, {t1}"
        pair_12 = f"{t1}, {t2}"
        pair_limit = max(max_cond_width, 50.0) if max_cond_width >= 44.0 else max_cond_width
        if norm_yield and t2.lower() == norm_yield.lower() and text_width(pair_01, cfs) <= pair_limit + 0.5:
            below_lines = [pair_01, t2]
        elif text_width(pair_12, cfs) <= pair_limit + 0.5:
            below_lines = [t0, pair_12]
        elif text_width(pair_01, cfs) <= pair_limit + 0.5:
            below_lines = [pair_01, t2]

    sa_list = list(structures_above)
    sb_list = list(structures_below)
    ab_sw, ab_sh, ab_nl, _ = _measure_arrow_structures(sa_list, cfs)
    bl_sw, bl_sh, bl_nl, _ = _measure_arrow_structures(sb_list, cfs)

    max_line_w = max(
        [text_width(ln, cfs) for ln in above_lines + below_lines],
        default=0.0,
    )
    eff_arrow_len = max(
        base_arrow_len,
        max_line_w + arrow_margin,
        (ab_sw + arrow_margin) if sa_list else 0.0,
        (bl_sw + arrow_margin) if sb_list else 0.0,
        min_arrow_len,
    )
    if arrow_type == "failed":
        shaft_pad = 6.0
    elif arrow_type in ("equilibrium", "retrosynthesis"):
        shaft_pad = 4.5
    else:
        shaft_pad = 2.5
    line_h = cfs + 3.0

    ab_cap_h = (ab_nl * (cfs + 2.0) + 4.0) if ab_nl > 0 else 0.0
    bl_cap_h = (bl_nl * (cfs + 2.0) + 4.0) if bl_nl > 0 else 0.0

    if above_lines and sa_list:
        top_text_h = shaft_pad + 5.5 + (len(above_lines) - 1) * line_h + cfs * 0.9
        top_req = top_text_h + 6.0 + ab_sh + ab_cap_h + 4.0
    elif sa_list:
        top_req = shaft_pad + 6.0 + ab_sh + ab_cap_h + 4.0
    elif above_lines:
        top_req = len(above_lines) * line_h + shaft_pad + 8.0
    else:
        top_req = shaft_pad + 6.0

    if below_lines and sb_list:
        bot_text_h = shaft_pad + 11.5 + (len(below_lines) - 1) * line_h + 3.5
        bottom_req = bot_text_h + 6.0 + bl_sh + bl_cap_h + 4.0
    elif sb_list:
        bottom_req = shaft_pad + 6.0 + bl_sh + bl_cap_h + 4.0
    elif below_lines:
        bottom_req = len(below_lines) * line_h + shaft_pad + 10.0
    else:
        bottom_req = shaft_pad + 6.0

    return _ArrowSpec(
        above_lines=above_lines,
        below_lines=below_lines,
        eff_arrow_len=eff_arrow_len,
        arrow_type=arrow_type,
        shaft_pad=shaft_pad,
        line_h=line_h,
        top_req=top_req,
        bottom_req=bottom_req,
        structures_above=sa_list,
        structures_below=sb_list,
        above_struct_w=ab_sw,
        above_struct_h=ab_sh,
        below_struct_w=bl_sw,
        below_struct_h=bl_sh,
        above_struct_nlines=ab_nl,
        below_struct_nlines=bl_nl,
    )


def _build_arrow_xml(
    arrow_x0: float,
    arrow_x1: float,
    arrow_y: float,
    arrow_type: str,
    ids,
    *,
    preset: StylePreset | None = None,
) -> list[str]:
    """根据 arrow_type 生成规范 CDXML <arrow> 元素（统一委托 xml_emit.arrows）。"""
    return build_reaction_arrow_xml(arrow_x0, arrow_x1, arrow_y, arrow_type, ids, preset=preset)


_RXN_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_CJK_CHEM_BOUNDARIES: tuple[str, ...] = (
    "苯甲", "苯乙", "乙酰", "酰氯", "酰胺", "甲酸", "乙酸", "丙酸", "丁酸",
    "磺酰", "羧酸", "羟基", "氨基", "吡啶", "吲哚", "环己", "甲基", "乙基",
)


def _wrap_compound_name(name: str, fs: float, struct_w: float, *, max_w_override: float | None = None) -> list[str]:
    """将超长化合物名称（支持英文与中文化学名）智能折为最多 2 行，缩短单行占据宽度并杜绝单字孤行。"""
    if not name:
        return []
    full_w = text_width(name, fs)
    limit_w = max_w_override if max_w_override is not None else max(72.0, struct_w + 8.0)
    if full_w <= limit_w:
        return [name]

    # (priority_pen, max_line_w, left, right)
    candidates: list[tuple[float, float, str, str]] = []
    has_cjk = bool(_RXN_CJK_RE.search(name))

    for idx, ch in enumerate(name):
        if ch == " ":
            left = name[:idx].rstrip()
            right = name[idx + 1 :].lstrip()
            if len(left) >= 3 and len(right) >= 3:
                mw = max(text_width(left, fs), text_width(right, fs))
                candidates.append((0.0, mw, left, right))
        elif ch == "-":
            left = name[: idx + 1]
            right = name[idx + 1 :]
            if (
                len(left) >= 6
                and len(right) >= 5
                and (re.search(r"[A-Za-z]{3,}\)?-$", left) or (has_cjk and bool(_RXN_CJK_RE.search(left[-2:-1]))))
            ):
                mw = max(text_width(left, fs), text_width(right, fs))
                candidates.append((2.0, mw, left, right))

    if has_cjk:
        seen_splits: set[int] = set()
        for stem in _CJK_CHEM_BOUNDARIES:
            start_pos = 0
            while True:
                pos = name.find(stem, start_pos)
                if pos == -1:
                    break
                start_pos = pos + 1
                if pos < 2 or pos > len(name) - 2 or pos in seen_splits:
                    continue
                left = name[:pos].rstrip()
                right = name[pos:].lstrip()
                if len(left) < 2 or len(right) < 2 or left.endswith("-"):
                    continue
                seen_splits.add(pos)
                mw = max(text_width(left, fs), text_width(right, fs))
                # 优先在完整官能团/母核边界处断行（如 2-乙酰氧基 | 苯甲酰氯、N-甲基-2-乙酰氧基 | 苯甲酰胺）
                pen = -24.0 if mw <= limit_w else -6.0
                candidates.append((pen, mw, left, right))

        # 通用 CJK 安全中点折行（避免拆断连续 ASCII/数字词元，严禁行尾残留 '-' 或产生 1 字孤行）
        for pos in range(2, len(name) - 1):
            if pos in seen_splits:
                continue
            prev_ch, cur_ch = name[pos - 1], name[pos]
            if prev_ch in "-(" or cur_ch in "-)":
                continue
            if prev_ch.isascii() and prev_ch.isalnum() and cur_ch.isascii() and cur_ch.isalnum():
                continue
            left = name[:pos].rstrip()
            right = name[pos:].lstrip()
            if len(left) < 2 or len(right) < 2 or left.endswith("-"):
                continue
            mw = max(text_width(left, fs), text_width(right, fs))
            candidates.append((4.0, mw, left, right))

    if not candidates:
        return [name]
    _, best_w, best_left, best_right = min(candidates, key=lambda c: (c[1] + c[0], abs(len(c[2]) - len(c[3]))))
    if best_w <= full_w - 8.0:
        return [best_left, best_right]
    return [name]


def _unit_name_lines(u: Unit, fs: float, *, max_w_override: float | None = None) -> list[str]:
    uname = _format_chem_label(u.name)
    if not uname or u.is_placeholder:
        return []
    bx0, _, bx1, _ = u.mol.bbox()
    struct_w = max(1.0, bx1 - bx0)
    return _wrap_compound_name(uname, fs, struct_w, max_w_override=max_w_override)


def _unit_box(u: Unit, fs: float, *, max_w_override: float | None = None) -> tuple[float, float]:
    """返回 (comp_w, struct_h)。占位符仅以文本宽度估算，长化合物名按折行后最大行宽计算。"""
    uname = _format_chem_label(u.name)
    if u.is_placeholder:
        disp = f"[{uname or 'Placeholder'}]"
        return max(36.0, text_width(disp, fs) + 8.0), fs + 8.0
    bx0, by0, bx1, by1 = u.mol.bbox()
    w = max(1.0, bx1 - bx0)
    h = max(1.0, by1 - by0)
    lines = _wrap_compound_name(uname, fs, w, max_w_override=max_w_override) if uname else []
    nw = max((text_width(ln, fs) for ln in lines), default=0.0)
    return max(w, nw), h


def _unit_struct_w(u: Unit, fs: float) -> float:
    """返回分子结构本身宽度（不含名称文字宽度）。"""
    if u.is_placeholder:
        return _unit_box(u, fs)[0]
    bx0, _, bx1, _ = u.mol.bbox()
    return max(1.0, bx1 - bx0)


def _row_start_plus_metrics(u0: Unit, fs: float, gap: float) -> tuple[float, float, float]:
    """计算折行行首 '+' 的推进宽度、中心偏移与 '+' 字符宽度，使 '+' 紧贴分子结构左缘。"""
    plus_w = max(7.0, text_width("+", fs))
    lead_gap = max(6.0, min(gap, 8.0))
    u0_comp_w, _ = _unit_box(u0, fs)
    u0_struct_w = _unit_struct_w(u0, fs)
    u0_left_inset = max(0.0, (u0_comp_w - u0_struct_w) / 2.0)
    lead_advance = max(0.0, (plus_w + lead_gap) - u0_left_inset)
    plus_offset_x = lead_advance + u0_left_inset - lead_gap - plus_w / 2.0
    return lead_advance, plus_offset_x, plus_w


def _measure_side(units: list[Unit], fs: float, gap: float, plus_gap: float) -> float:
    """测量反应物或产物一侧的总水平宽度。"""
    total = 0.0
    for idx, u in enumerate(units):
        comp_w, _ = _unit_box(u, fs)
        total += comp_w + gap
        if idx < len(units) - 1:
            total += plus_gap + gap
    return total


def _layout_side(
    units: list[Unit],
    role_label: str,
    start_x: float,
    yc: float,
    name_y: float,
    fs: float,
    gap: float,
    plus_gap: float,
    preset: StylePreset,
    ids,
    native_labels: bool,
    *,
    leading_plus: bool = False,
    row_start_plus: bool = False,
    min_comp_w: float | None = None,
) -> tuple[float, list[ReactionStep], list[str], list[str]]:
    """排布反应物或产物一侧的所有分子、名称与加号，返回 (结束横坐标, 步骤列表, XML 片段列表, 物种主对象 ID 列表)。"""
    cur_x = start_x
    side_steps: list[ReactionStep] = []
    side_parts: list[str] = []
    emitted_ids: list[str] = []
    plus_y = yc + preset.ratio("plus_baseline_factor_fs", 0.36) * fs

    if leading_plus and units:
        if row_start_plus:
            lead_advance, plus_offset_x, _ = _row_start_plus_metrics(units[0], fs, gap)
            plus_cx = cur_x + plus_offset_x
            side_parts.append(_text_el(next(ids), plus_cx, plus_y, "+", fs, face=0))
            cur_x += lead_advance
        else:
            plus_cx = cur_x + plus_gap / 2.0
            side_parts.append(_text_el(next(ids), plus_cx, plus_y, "+", fs, face=0))
            cur_x += plus_gap + gap

    placements: list[tuple[float, float, float, float, float]] = []
    tmp_x = cur_x
    for idx, u in enumerate(units):
        comp_w, h = _unit_box(u, fs)
        if min_comp_w is not None and len(units) == 1:
            comp_w = max(comp_w, min_comp_w)
        struct_w = _unit_struct_w(u, fs)
        u_cx = tmp_x + comp_w / 2.0
        placements.append((tmp_x, u_cx, comp_w, struct_w, h))
        tmp_x += comp_w + gap
        if idx < len(units) - 1:
            tmp_x += plus_gap + gap

    for idx, u in enumerate(units):
        uname = _format_chem_label(u.name)
        cur_x, u_cx, comp_w, struct_w, h = placements[idx]

        if u.is_placeholder:
            disp = f"[{uname or 'Placeholder'}]"
            ph_tid = next(ids)
            ph_el = _text_el(ph_tid, u_cx, plus_y, disp, fs, face=1)
            side_parts.append(ph_el)
            emitted_ids.append(str(ph_tid))
            step_rect = Rect(cur_x, yc - h / 2.0, cur_x + comp_w, yc + h / 2.0 + 4.0)
            step_xml = _wrap_cdxml(
                f'<group id="{next(ids)}">{ph_el}</group>',
                preset,
                step_rect.width + 20,
                step_rect.height + 20,
                ids,
            )
            side_steps.append(ReactionStep(f"{role_label}: {disp}", step_xml, step_rect))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            dx = u_cx - (bx0 + bx1) / 2.0
            dy = yc - (by0 + by1) / 2.0

            step_parts = [f'<group id="{next(ids)}">']
            frag_el = _fragment(u.mol, dx, dy, ids, fs, native_labels)
            fid = _leading_xml_id(frag_el)
            if fid:
                emitted_ids.append(fid)
            step_parts.append(frag_el)
            side_parts.append(frag_el)

            name_lines = _wrap_compound_name(uname, fs, struct_w) if uname else []
            has_cjk_name = bool(_RXN_CJK_RE.search(uname))
            is_short_cjk = has_cjk_name and len(uname) <= 10 and ("\n" not in uname)
            cap_base_face = 1 if is_short_cjk else (0 if (len(uname) > 16 or has_cjk_name) else 1)
            for li, line_txt in enumerate(name_lines):
                t_el = _rich_text_el(
                    next(ids),
                    u_cx,
                    name_y + li * (fs + 3.2),
                    line_txt,
                    fs,
                    base_face=cap_base_face,
                    formulas=True,
                    italics=True,
                    formula_mode="explicit",
                    debold_cjk=not is_short_cjk,
                )
                step_parts.append(t_el)
                side_parts.append(t_el)

            step_parts.append("</group>")
            last_name_y = name_y + max(0, len(name_lines) - 1) * (fs + 3.2)
            step_rect = Rect(cur_x, yc - h / 2.0, cur_x + comp_w, last_name_y + 4.0)
            step_xml = _wrap_cdxml(
                "".join(step_parts), preset, step_rect.width + 20, step_rect.height + 20, ids
            )
            side_steps.append(ReactionStep(f"{role_label}: {uname}", step_xml, step_rect))

        cur_x += comp_w + gap
        if idx < len(units) - 1:
            _, next_u_cx, _, next_struct_w, _ = placements[idx + 1]
            left_struct_right = u_cx + struct_w / 2.0
            right_struct_left = next_u_cx - next_struct_w / 2.0
            plus_cx = (left_struct_right + right_struct_left) / 2.0
            plus_el = _text_el(next(ids), plus_cx, plus_y, "+", fs, face=0)
            side_parts.append(plus_el)
            cur_x += plus_gap + gap
    return cur_x, side_steps, side_parts, emitted_ids


@dataclass
class _VisualRow:
    items: list[tuple[int, str]]  # (step_idx, mode: "full" | "reactants_only" | "arrow_products")
    gap: float
    plus_gap: float
    arrow_pad: float = 8.0
    prod_min_comp_w: float | None = None
    start_x_offset: float = 0.0
    react_min_comp_w: float | None = None
    step_prod_min_comp_w: dict[int, float] = field(default_factory=dict)


def _step_segment_width(
    st: _DeduplicatedStep,
    arrow_spec: _ArrowSpec,
    fs: float,
    gap: float,
    plus_gap: float,
    *,
    is_row_start: bool,
    arrow_pad: float = 8.0,
    part_mode: str = "full",
    react_min_comp_w: float | None = None,
    prod_min_comp_w: float | None = None,
) -> float:
    w = 0.0
    has_left_reactants = part_mode in ("full", "reactants_only") and bool(st.drawn_reactants)
    if has_left_reactants:
        if not is_row_start or st.chained:
            if is_row_start and st.chained:
                lead_advance, _, _ = _row_start_plus_metrics(st.drawn_reactants[0], fs, gap)
                w += lead_advance
            else:
                w += plus_gap + gap
        react_w = _measure_side(st.drawn_reactants, fs, gap, plus_gap)
        if react_min_comp_w is not None and len(st.drawn_reactants) == 1:
            orig_rw, _ = _unit_box(st.drawn_reactants[0], fs)
            if react_min_comp_w > orig_rw:
                react_w += react_min_comp_w - orig_rw
        w += react_w
    if part_mode in ("full", "arrow_products"):
        l_pad = 0.0 if (is_row_start and not has_left_reactants) else arrow_pad
        w += l_pad + arrow_spec.eff_arrow_len + gap + arrow_pad
        prod_w = _measure_side(st.products, fs, gap, plus_gap)
        if prod_min_comp_w is not None and len(st.products) == 1:
            orig_w, _ = _unit_box(st.products[0], fs)
            if prod_min_comp_w > orig_w:
                prod_w += prod_min_comp_w - orig_w
        w += prod_w
    return w


def _visual_row_width(
    vrow: _VisualRow,
    dedup_steps: list[_DeduplicatedStep],
    arrow_specs: list[_ArrowSpec],
    fs: float,
) -> float:
    total = vrow.start_x_offset
    for pos, (s_idx, mode) in enumerate(vrow.items):
        prod_mw = vrow.step_prod_min_comp_w.get(
            s_idx,
            vrow.prod_min_comp_w if len(vrow.items) == 1 else None,
        )
        total += _step_segment_width(
            dedup_steps[s_idx],
            arrow_specs[s_idx],
            fs,
            vrow.gap,
            vrow.plus_gap,
            is_row_start=(pos == 0),
            arrow_pad=vrow.arrow_pad,
            part_mode=mode,
            react_min_comp_w=(vrow.react_min_comp_w if pos == 0 else None),
            prod_min_comp_w=prod_mw,
        )
    return max(0.0, total - vrow.gap)


def plan_reaction_layout(
    scheme: ReactionScheme | ReactionPathwayScheme,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    origin_y: float = 36.0,
    style: str | StylePreset | None = None,
    font_size: float | None = None,
    native_labels: bool = True,
    compact_rows: bool = True,
) -> tuple[list[ReactionStep], str, Rect]:
    """规划单步或多步反应方程式在画板上的排版与完整 CDXML 生成。

    遵循 IUPAC / ACS Document 1996 规范：
      - 中轴线对齐：底物、加号、箭头、产物沿当前行水平中轴齐平
      - 基线对齐：同行所有化合物下方名称统一在同一水平线基线对齐
      - 留白保护：箭头两端留有 >= 8pt 安全间距，严禁切断穿透结构式
      - 条件规范：试剂居上方，物理条件与收率居下方；超宽自动换行并重算箭头间距
      - 自动折行：多步超画布宽度时自动折行，默认紧凑行距与按行自适应行高
    """
    pathway = _as_pathway(scheme)
    if not pathway.steps:
        raise ValueError("反应方程式至少需要包含一个步骤")
    for idx, sp in enumerate(pathway.steps):
        if not sp.products:
            raise ValueError(f"第 {idx + 1} 步反应至少需要包含一个产物")
        if idx == 0 and not sp.reactants:
            raise ValueError("第 1 步反应至少需要包含一个反应物")

    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = float(font_size) if font_size is not None else float(preset.label_size)
    cfs = max(6.0, fs - 1.0)
    ids = itertools.count(300)

    dedup_steps = deduplicate_steps(pathway.steps)
    _align_pathway_species(dedup_steps, preset.bond_length)
    arrow_specs = [
        _prepare_arrow_conditions(
            st.reagents_above,
            st.conditions_below,
            st.yield_text,
            st.arrow_type,
            fs,
            pathway.arrow_len,
            structures_above=st.structures_above,
            structures_below=st.structures_below,
        )
        for st in dedup_steps
    ]

    # 按可用画布宽度自动折行（与页面边距 _PAGE_MARGIN 对齐）
    usable_w = max(220.0, page_w - 2.0 * _PAGE_MARGIN) if page_w >= 300.0 else max(200.0, page_w - 48.0)
    max_single_row_w = min(504.0, page_w - 36.0) if page_w >= 300.0 else max(200.0, page_w - 48.0)

    is_chained_3step_4mol = (
        len(dedup_steps) == 3
        and len(dedup_steps[0].drawn_reactants) == 1
        and len(dedup_steps[0].products) == 1
        and dedup_steps[1].chained
        and not dedup_steps[1].drawn_reactants
        and len(dedup_steps[1].products) == 1
        and dedup_steps[2].chained
        and not dedup_steps[2].drawn_reactants
        and len(dedup_steps[2].products) == 1
    )

    visual_rows: list[_VisualRow] = []
    if is_chained_3step_4mol:
        # 3 步（4 分子）连续反应：优先单行均衡排版（含温和压缩），超宽时回退严格 2×2 列对齐网格
        nom_1row = _VisualRow(
            items=[(0, "full"), (1, "full"), (2, "full")],
            gap=pathway.gap,
            plus_gap=pathway.plus_gap,
            arrow_pad=8.0,
        )
        if _visual_row_width(nom_1row, dedup_steps, arrow_specs, fs) <= usable_w + 0.5:
            visual_rows = [nom_1row]
        else:
            min_ar = max(3.2 * preset.bond_length, 36.0)
            comp_gap = max(8.0, 0.65 * preset.bond_length)
            comp_specs = [
                _prepare_arrow_conditions(
                    st.reagents_above,
                    st.conditions_below,
                    st.yield_text,
                    st.arrow_type,
                    fs,
                    min(pathway.arrow_len, max(54.0, min_ar)),
                    max_cond_width=76.0,
                    arrow_margin=14.0,
                    min_arrow_len=min_ar,
                    structures_above=st.structures_above,
                    structures_below=st.structures_below,
                )
                for st in dedup_steps
            ]
            fitted_1row: _VisualRow | None = None
            fitted_specs: list[_ArrowSpec] | None = None
            for cand_pad in (4.0, 2.0, 0.0):
                cand_row = _VisualRow(
                    items=[(0, "full"), (1, "full"), (2, "full")],
                    gap=comp_gap,
                    plus_gap=min(pathway.plus_gap, 10.0),
                    arrow_pad=cand_pad,
                )
                if _visual_row_width(cand_row, dedup_steps, comp_specs, fs) <= max_single_row_w + 0.5:
                    fitted_1row = cand_row
                    fitted_specs = comp_specs
                    break
            if fitted_1row is None:
                # 二级单行适配：箭头条件整洁 2 行折排，使 4 个紧凑苯环衍生物稳妥落于单行 <= 504 pt
                tier3_gap = max(6.0, 0.45 * preset.bond_length)
                for cond_w_try, base_try, min_try, mar_try, gap_try in (
                    (50.0, 48.0, 40.0, 8.0, 7.0),
                    (50.0, 46.0, 38.0, 6.0, 6.0),
                    (50.0, 44.0, 36.0, 4.0, 4.5),
                    (50.0, 42.0, 34.0, 3.0, 4.0),
                    (50.0, 40.0, 32.0, 2.0, 3.5),
                    (48.0, 46.0, 40.0, 10.0, 8.0),
                    (42.0, 44.0, 38.0, 8.0, 7.5),
                    (38.0, 42.0, 36.0, 8.0, 6.5),
                    (38.0, 40.0, 34.0, 10.0, tier3_gap),
                    (36.0, 32.0, 30.0, 6.0, 6.0),
                ):
                    tight_specs = [
                        _prepare_arrow_conditions(
                            st.reagents_above,
                            st.conditions_below,
                            st.yield_text,
                            st.arrow_type,
                            fs,
                            min(pathway.arrow_len, base_try),
                            max_cond_width=cond_w_try,
                            arrow_margin=mar_try,
                            min_arrow_len=min_try,
                            structures_above=st.structures_above,
                            structures_below=st.structures_below,
                        )
                        for st in dedup_steps
                    ]
                    cand_row = _VisualRow(
                        items=[(0, "full"), (1, "full"), (2, "full")],
                        gap=gap_try,
                        plus_gap=min(pathway.plus_gap, 10.0),
                        arrow_pad=0.0,
                    )
                    if _visual_row_width(cand_row, dedup_steps, tight_specs, fs) <= max_single_row_w + 0.5:
                        fitted_1row = cand_row
                        fitted_specs = tight_specs
                        break
            if fitted_1row is not None and fitted_specs is not None:
                arrow_specs = fitted_specs
                visual_rows = [fitted_1row]
            else:
                # 严格 2×2 列对齐网格：Row 1 = A -> B，Row 2 = -> C -> D（A/C 垂直对齐，B/D 垂直对齐，箭头 1/3 对齐）
                u_a = dedup_steps[0].drawn_reactants[0]
                u_b = dedup_steps[0].products[0]
                u_c = dedup_steps[1].products[0]
                u_d = dedup_steps[2].products[0]
                col1_w = max(_unit_box(u_a, fs)[0], _unit_box(u_c, fs)[0])
                col2_w = max(_unit_box(u_b, fs)[0], _unit_box(u_d, fs)[0])

                def _build_2x2(specs: list[_ArrowSpec], g: float, ap: float) -> tuple[list[_ArrowSpec], list[_VisualRow], float]:
                    lead_len = specs[1].eff_arrow_len
                    mid_len = max(specs[0].eff_arrow_len, specs[2].eff_arrow_len)
                    uni_specs = [
                        _dc_replace(specs[0], eff_arrow_len=mid_len),
                        specs[1],
                        _dc_replace(specs[2], eff_arrow_len=mid_len),
                    ]
                    r1 = _VisualRow(
                        items=[(0, "full")],
                        gap=g,
                        plus_gap=pathway.plus_gap,
                        arrow_pad=ap,
                        start_x_offset=lead_len + g + ap,
                        react_min_comp_w=col1_w,
                        step_prod_min_comp_w={0: col2_w},
                    )
                    r2 = _VisualRow(
                        items=[(1, "full"), (2, "full")],
                        gap=g,
                        plus_gap=pathway.plus_gap,
                        arrow_pad=ap,
                        start_x_offset=0.0,
                        step_prod_min_comp_w={1: col1_w, 2: col2_w},
                    )
                    w_tot = max(
                        _visual_row_width(r1, dedup_steps, uni_specs, fs),
                        _visual_row_width(r2, dedup_steps, uni_specs, fs),
                    )
                    return uni_specs, [r1, r2], w_tot

                best_specs, best_rows, best_w = _build_2x2(arrow_specs, pathway.gap, 8.0)
                if best_w > usable_w + 0.5:
                    for cand_specs, cg, cap in (
                        (arrow_specs, max(8.0, 0.75 * preset.bond_length), 4.0),
                        (arrow_specs, comp_gap, 2.0),
                        (comp_specs, comp_gap, 2.0),
                        (comp_specs, comp_gap, 0.0),
                    ):
                        u_sp, u_rows, u_w = _build_2x2(cand_specs, cg, cap)
                        if u_w < best_w:
                            best_specs, best_rows, best_w = u_sp, u_rows, u_w
                        if best_w <= usable_w + 0.5:
                            break
                arrow_specs = best_specs
                visual_rows = best_rows

    if not visual_rows:
        rows: list[list[int]] = []
        cur_row: list[int] = []
        cur_row_w = 0.0

        for idx, (st, aspec) in enumerate(zip(dedup_steps, arrow_specs)):
            is_row_start = len(cur_row) == 0
            seg_w = _step_segment_width(
                st, aspec, fs, pathway.gap, pathway.plus_gap, is_row_start=is_row_start
            )
            if cur_row and (not st.chained or (cur_row_w + seg_w - pathway.gap) > usable_w):
                rows.append(cur_row)
                cur_row = [idx]
                cur_row_w = _step_segment_width(
                    st, aspec, fs, pathway.gap, pathway.plus_gap, is_row_start=True
                )
            else:
                cur_row.append(idx)
                cur_row_w += seg_w
        if cur_row:
            rows.append(cur_row)

        # 相邻 chained 续行贪心打包（消除 2–4 步硬折多行的大面积右侧留白；保留 >=3 行纯箭头阶梯的纵列对齐）
        packed_rows: list[tuple[list[int], float, float]] = [
            (r_indices, pathway.gap, 8.0) for r_indices in rows
        ]
        pure_arrow_rows = sum(
            1
            for r_indices in rows
            if len(r_indices) == 1
            and not dedup_steps[r_indices[0]].drawn_reactants
            and len(dedup_steps[r_indices[0]].products) == 1
        )
        pack_limit_tight = min(max_single_row_w, usable_w + 24.0, 504.0)
        p_idx = 0
        while pure_arrow_rows < 3 and p_idx + 1 < len(packed_rows):
            r_cur, _, _ = packed_rows[p_idx]
            r_nxt, _, _ = packed_rows[p_idx + 1]
            if not dedup_steps[r_nxt[0]].chained:
                p_idx += 1
                continue
            merged_indices = r_cur + r_nxt
            merged_ok: tuple[list[int], float, float, dict[int, _ArrowSpec]] | None = None
            tier_plans: tuple[tuple[float, float, float | None, float | None, float], ...] = (
                (pathway.gap, 8.0, None, None, usable_w + 0.5),
                (max(8.0, 0.70 * preset.bond_length), 4.0, 16.0, 92.0, usable_w + 0.5),
                (max(8.0, 0.62 * preset.bond_length), 2.0, 14.0, 82.0, pack_limit_tight + 0.5),
            )
            for cand_gap, cand_pad, cand_margin, cand_cond_w, width_cap in tier_plans:
                trial_specs = list(arrow_specs)
                updated_map: dict[int, _ArrowSpec] = {}
                if cand_margin is not None and cand_cond_w is not None:
                    min_ar = max(3.2 * preset.bond_length, 40.0)
                    for s_i in merged_indices:
                        st_i = dedup_steps[s_i]
                        new_sp = _prepare_arrow_conditions(
                            st_i.reagents_above,
                            st_i.conditions_below,
                            st_i.yield_text,
                            st_i.arrow_type,
                            fs,
                            min(pathway.arrow_len, max(54.0, min_ar)),
                            max_cond_width=cand_cond_w,
                            arrow_margin=cand_margin,
                            min_arrow_len=min_ar,
                            structures_above=st_i.structures_above,
                            structures_below=st_i.structures_below,
                        )
                        trial_specs[s_i] = new_sp
                        updated_map[s_i] = new_sp
                cand_vrow = _VisualRow(
                    items=[(s_i, "full") for s_i in merged_indices],
                    gap=cand_gap,
                    plus_gap=pathway.plus_gap,
                    arrow_pad=cand_pad,
                )
                if _visual_row_width(cand_vrow, dedup_steps, trial_specs, fs) <= width_cap:
                    merged_ok = (merged_indices, cand_gap, cand_pad, updated_map)
                    break
            if merged_ok is not None:
                m_idx, m_gap, m_pad, m_specs = merged_ok
                for s_i, new_sp in m_specs.items():
                    arrow_specs[s_i] = new_sp
                packed_rows[p_idx : p_idx + 2] = [(m_idx, m_gap, m_pad)]
            else:
                p_idx += 1

        # 宽单步防超宽三级压缩（Tier 1 收窄间距 → Tier 2 收紧条件折行与箭头 → Tier 3 断行）
        for r_indices, r_gap, r_pad in packed_rows:
            vrow = _VisualRow(
                items=[(s_idx, "full") for s_idx in r_indices],
                gap=r_gap,
                plus_gap=pathway.plus_gap,
                arrow_pad=r_pad,
            )
            if len(vrow.items) == 1 and _visual_row_width(vrow, dedup_steps, arrow_specs, fs) > usable_w:
                # Tier 1: 收窄水平间距（保持箭头左右 >= 8pt）
                vrow.gap = min(pathway.gap, 8.0)
                vrow.plus_gap = min(pathway.plus_gap, 10.0)
                vrow.arrow_pad = max(0.0, 8.0 - vrow.gap) + 2.0

                if _visual_row_width(vrow, dedup_steps, arrow_specs, fs) > usable_w:
                    # Tier 2: 收紧条件换行宽度与箭头长度
                    s_idx = vrow.items[0][0]
                    st = dedup_steps[s_idx]
                    for cond_w, base_len, min_len, a_margin in (
                        (76.0, min(pathway.arrow_len, 52.0), 48.0, 16.0),
                        (60.0, min(pathway.arrow_len, 48.0), 44.0, 14.0),
                    ):
                        arrow_specs[s_idx] = _prepare_arrow_conditions(
                            st.reagents_above,
                            st.conditions_below,
                            st.yield_text,
                            st.arrow_type,
                            fs,
                            base_len,
                            max_cond_width=cond_w,
                            arrow_margin=a_margin,
                            min_arrow_len=min_len,
                            structures_above=st.structures_above,
                            structures_below=st.structures_below,
                        )
                        if _visual_row_width(vrow, dedup_steps, arrow_specs, fs) <= usable_w:
                            break

                if (
                    _visual_row_width(vrow, dedup_steps, arrow_specs, fs) > usable_w
                    and dedup_steps[vrow.items[0][0]].drawn_reactants
                ):
                    # Tier 3: 极端宽单步在「反应物 | 箭头」处拆分为两行
                    s_idx = vrow.items[0][0]
                    visual_rows.append(
                        _VisualRow(
                            items=[(s_idx, "reactants_only")],
                            gap=vrow.gap,
                            plus_gap=vrow.plus_gap,
                            arrow_pad=vrow.arrow_pad,
                        )
                    )
                    visual_rows.append(
                        _VisualRow(
                            items=[(s_idx, "arrow_products")],
                            gap=vrow.gap,
                            plus_gap=vrow.plus_gap,
                            arrow_pad=vrow.arrow_pad,
                        )
                    )
                    continue

            visual_rows.append(vrow)

    # 连续纯箭头串联行（如多步无左侧反应物行）统一箭头长度与产物列中心对齐
    arrow_col_rows = [
        i
        for i, vr in enumerate(visual_rows)
        if len(vr.items) == 1
        and vr.items[0][1] == "full"
        and not dedup_steps[vr.items[0][0]].drawn_reactants
        and len(dedup_steps[vr.items[0][0]].products) == 1
    ]
    if len(arrow_col_rows) >= 2:
        unified_len = max(
            arrow_specs[visual_rows[i].items[0][0]].eff_arrow_len for i in arrow_col_rows
        )
        unified_prod_w = max(
            _unit_box(dedup_steps[visual_rows[i].items[0][0]].products[0], fs)[0]
            for i in arrow_col_rows
        )
        max_gap_pad = max(
            visual_rows[i].gap + visual_rows[i].arrow_pad for i in arrow_col_rows
        )
        if unified_len + max_gap_pad + unified_prod_w <= usable_w:
            for i in arrow_col_rows:
                s_idx = visual_rows[i].items[0][0]
                old_spec = arrow_specs[s_idx]
                arrow_specs[s_idx] = _dc_replace(old_spec, eff_arrow_len=unified_len)
                visual_rows[i].prod_min_comp_w = unified_prod_w

    # 计算每行尺寸与纵轴 span
    name_gap = 8.0 if compact_rows else 14.0
    row_widths: list[float] = []
    row_max_sh: list[float] = []
    row_max_nlines: list[int] = []
    row_top_spans: list[float] = []
    row_bot_spans: list[float] = []

    for vrow in visual_rows:
        rw = _visual_row_width(vrow, dedup_steps, arrow_specs, fs)
        r_units: list[Unit] = []
        r_top = 0.0
        r_bot = 0.0
        for s_idx, mode in vrow.items:
            st = dedup_steps[s_idx]
            aspec = arrow_specs[s_idx]
            if mode in ("full", "reactants_only"):
                r_units.extend(st.drawn_reactants)
            if mode in ("full", "arrow_products"):
                r_units.extend(st.products)
                r_top = max(r_top, aspec.top_req)
                r_bot = max(r_bot, aspec.bottom_req)
        max_sh = max((_unit_box(u, fs)[1] for u in r_units), default=40.0)
        max_nlines = max((len(_unit_name_lines(u, fs)) for u in r_units), default=1)
        max_nlines = max(1, max_nlines)
        row_widths.append(rw)
        row_max_sh.append(max_sh)
        row_max_nlines.append(max_nlines)
        if compact_rows:
            row_top_spans.append(max(max_sh / 2.0 + 5.0, r_top))
            row_bot_spans.append(
                max(max_sh / 2.0 + name_gap + fs + (max_nlines - 1) * (fs + 3.2) + 4.0, r_bot)
            )
        else:
            row_top_spans.append(max(max_sh / 2.0 + 8.0, r_top))
            row_bot_spans.append(
                max(max_sh / 2.0 + 18.0 + fs + (max_nlines - 1) * (fs + 3.2), r_bot)
            )

    single_row = len(visual_rows) == 1
    max_row_w = max(row_widths)
    block_origin_x = max(_PAGE_MARGIN, (page_w - max_row_w) / 2.0)

    if single_row:
        ycs = [origin_y + row_top_spans[0]]
    elif not compact_rows:
        uniform_top = max(row_top_spans)
        uniform_bot = max(row_bot_spans)
        row_pitch = uniform_top + uniform_bot + 28.0
        ycs = [origin_y + uniform_top + r_idx * row_pitch for r_idx in range(len(visual_rows))]
    else:
        row_hs = [t + b for t, b in zip(row_top_spans, row_bot_spans)]
        row_gap = 12.0
        uniform_top = max(row_top_spans)
        uniform_bot = max(row_bot_spans)
        uniform_pitch = uniform_top + uniform_bot + row_gap
        uniform_bottom = origin_y + uniform_top + (len(visual_rows) - 1) * uniform_pitch + uniform_bot
        if (max(row_hs) - min(row_hs) <= 24.0) and (uniform_bottom <= page_h - _PAGE_MARGIN):
            ycs = [origin_y + uniform_top + r_idx * uniform_pitch for r_idx in range(len(visual_rows))]
        else:
            def _adaptive_ycs(gap_y: float) -> list[float]:
                ys = [origin_y + row_top_spans[0]]
                for i in range(1, len(visual_rows)):
                    ys.append(ys[-1] + row_bot_spans[i - 1] + gap_y + row_top_spans[i])
                return ys

            ycs = _adaptive_ycs(row_gap)
            total_span_bottom = ycs[-1] + row_bot_spans[-1]
            avail_bottom = page_h - _PAGE_MARGIN
            if total_span_bottom > avail_bottom:
                excess = total_span_bottom - avail_bottom
                shrink = min(4.0, excess / (len(visual_rows) - 1))
                ycs = _adaptive_ycs(max(8.0, row_gap - shrink))

    steps_out: list[ReactionStep] = []
    full_body_parts = [f'<group id="{next(ids)}">']
    step_scheme_meta: list[dict[str, list[str]]] = [
        {"reactants": [], "products": [], "arrows": [], "above": [], "below": []}
        for _ in dedup_steps
    ]
    max_right = block_origin_x
    max_bottom = origin_y + 40.0

    def _emit_arrow_structures(
        units: list[Unit],
        arrow_cx: float,
        struct_cy: float,
        first_name_y: float | None,
        out_step_parts: list[str],
        out_body_parts: list[str],
        out_obj_ids: list[str],
    ) -> None:
        if not units:
            return
        row_w, _, _, items = _measure_arrow_structures(units, cfs)
        s_gap = 12.0
        sx = arrow_cx - row_w / 2.0
        for u, (item_w, _, _, nlines) in zip(units, items):
            u_cx = sx + item_w / 2.0
            if u.is_placeholder:
                disp = f"[{_format_chem_label(u.name) or 'Reagent'}]"
                ptid = next(ids)
                pel = _text_el(ptid, u_cx, struct_cy + cfs * 0.36, disp, cfs, face=1)
                out_step_parts.append(pel)
                out_body_parts.append(pel)
                out_obj_ids.append(str(ptid))
            else:
                bx0, by0, bx1, by1 = u.mol.bbox()
                dx = u_cx - (bx0 + bx1) / 2.0
                dy = struct_cy - (by0 + by1) / 2.0
                fel = _fragment(u.mol, dx, dy, ids, fs, native_labels)
                fid = _leading_xml_id(fel)
                if fid:
                    out_obj_ids.append(fid)
                out_step_parts.append(fel)
                out_body_parts.append(fel)
                if first_name_y is not None:
                    for li, line_txt in enumerate(nlines):
                        ntid = next(ids)
                        nel = _rich_text_el(
                            ntid,
                            u_cx,
                            first_name_y + li * (cfs + 2.0),
                            line_txt,
                            cfs,
                            base_face=0,
                            formulas=True,
                            italics=True,
                            formula_mode="explicit",
                        )
                        out_step_parts.append(nel)
                        out_body_parts.append(nel)
                        out_obj_ids.append(str(ntid))
            sx += item_w + s_gap

    for r_idx, vrow in enumerate(visual_rows):
        yc = ycs[r_idx]
        max_sh = row_max_sh[r_idx]
        max_nlines = row_max_nlines[r_idx]
        name_y = yc + max_sh / 2.0 + name_gap + fs
        name_tail_y = name_y + (max_nlines - 1) * (fs + 3.2)
        cur_x = block_origin_x + vrow.start_x_offset

        for pos, (s_idx, mode) in enumerate(vrow.items):
            st = dedup_steps[s_idx]
            aspec = arrow_specs[s_idx]
            smeta = step_scheme_meta[s_idx]

            # 1. 排布本步反应物（折行到行首且有共反应物时紧贴左边距排布 '+'）
            has_left_reactants = mode in ("full", "reactants_only") and bool(st.drawn_reactants)
            if has_left_reactants:
                cur_x, r_steps, r_parts, r_ids = _layout_side(
                    st.drawn_reactants,
                    "反应物",
                    cur_x,
                    yc,
                    name_y,
                    fs,
                    vrow.gap,
                    vrow.plus_gap,
                    preset,
                    ids,
                    native_labels,
                    leading_plus=st.chained,
                    row_start_plus=(pos == 0 and st.chained),
                    min_comp_w=(vrow.react_min_comp_w if pos == 0 else None),
                )
                steps_out.extend(r_steps)
                full_body_parts.extend(r_parts)
                smeta["reactants"].extend(r_ids)

            if mode == "reactants_only":
                max_right = max(max_right, cur_x - vrow.gap)
                max_bottom = max(max_bottom, name_tail_y + (6.0 if compact_rows else 20.0))
                continue

            # 2. 排布反应箭头与条件（箭头两端保留 >= 8pt 安全留白；行首无左侧反应物时左缘贴齐 block_origin_x）
            cur_x += 0.0 if (pos == 0 and not has_left_reactants) else vrow.arrow_pad
            arrow_x0 = cur_x
            arrow_x1 = arrow_x0 + aspec.eff_arrow_len
            arrow_cx = (arrow_x0 + arrow_x1) / 2.0
            arrow_y = yc

            arrow_step_parts = [f'<group id="{next(ids)}">']
            for a_xml in _build_arrow_xml(arrow_x0, arrow_x1, arrow_y, aspec.arrow_type, ids, preset=preset):
                aid = _leading_xml_id(a_xml)
                if aid:
                    smeta["arrows"].append(aid)
                arrow_step_parts.append(a_xml)
                full_body_parts.append(a_xml)

            # 箭头上方 2D 试剂结构（置于上方文本行之上，保证零重叠与清晰净空）
            if aspec.structures_above:
                if aspec.above_lines:
                    top_text_y = arrow_y - (aspec.shaft_pad + 5.5) - (len(aspec.above_lines) - 1) * aspec.line_h
                    ab_block_bot = top_text_y - cfs * 0.9 - 6.0
                else:
                    ab_block_bot = arrow_y - (aspec.shaft_pad + 6.0)
                if aspec.above_struct_nlines > 0:
                    ab_first_ny = ab_block_bot - 2.0 - (aspec.above_struct_nlines - 1) * (cfs + 2.0)
                    ab_struct_bot = ab_first_ny - cfs - 4.0
                else:
                    ab_first_ny = None
                    ab_struct_bot = ab_block_bot
                ab_struct_cy = ab_struct_bot - aspec.above_struct_h / 2.0
                _emit_arrow_structures(
                    aspec.structures_above,
                    arrow_cx,
                    ab_struct_cy,
                    ab_first_ny,
                    arrow_step_parts,
                    full_body_parts,
                    smeta["above"],
                )

            if aspec.above_lines:
                base_above_y = arrow_y - (aspec.shaft_pad + 5.5)
                n_ab = len(aspec.above_lines)
                for li, line_txt in enumerate(aspec.above_lines):
                    ly = base_above_y - (n_ab - 1 - li) * aspec.line_h
                    rtid = next(ids)
                    r_el = _condition_text_el(rtid, arrow_cx, ly, line_txt, cfs)
                    smeta["above"].append(str(rtid))
                    arrow_step_parts.append(r_el)
                    full_body_parts.append(r_el)

            if aspec.below_lines:
                base_below_y = arrow_y + (aspec.shaft_pad + 11.5)
                for li, line_txt in enumerate(aspec.below_lines):
                    ly = base_below_y + li * aspec.line_h
                    ctid = next(ids)
                    c_el = _condition_text_el(ctid, arrow_cx, ly, line_txt, cfs)
                    smeta["below"].append(str(ctid))
                    arrow_step_parts.append(c_el)
                    full_body_parts.append(c_el)

            # 箭头下方 2D 试剂结构（置于下方文本行之下，保证零重叠与清晰净空）
            if aspec.structures_below:
                if aspec.below_lines:
                    bot_text_y = arrow_y + (aspec.shaft_pad + 11.5) + (len(aspec.below_lines) - 1) * aspec.line_h
                    bl_struct_top = bot_text_y + 3.5 + 6.0
                else:
                    bl_struct_top = arrow_y + (aspec.shaft_pad + 6.0)
                bl_struct_cy = bl_struct_top + aspec.below_struct_h / 2.0
                bl_first_ny = (
                    (bl_struct_top + aspec.below_struct_h + 4.0 + cfs)
                    if aspec.below_struct_nlines > 0
                    else None
                )
                _emit_arrow_structures(
                    aspec.structures_below,
                    arrow_cx,
                    bl_struct_cy,
                    bl_first_ny,
                    arrow_step_parts,
                    full_body_parts,
                    smeta["below"],
                )

            arrow_step_parts.append("</group>")
            arrow_top = arrow_y - aspec.top_req
            arrow_bottom = arrow_y + aspec.bottom_req
            arrow_rect = Rect(arrow_x0, arrow_top, arrow_x1, arrow_bottom)
            arrow_xml = _wrap_cdxml(
                "".join(arrow_step_parts), preset, arrow_rect.width + 20, arrow_rect.height + 30, ids
            )
            steps_out.append(ReactionStep("反应箭头与条件", arrow_xml, arrow_rect))

            cur_x = arrow_x1 + vrow.gap + vrow.arrow_pad

            # 3. 排布本步产物
            prod_mw = vrow.step_prod_min_comp_w.get(
                s_idx,
                vrow.prod_min_comp_w if len(vrow.items) == 1 else None,
            )
            cur_x, p_steps, p_parts, p_ids = _layout_side(
                st.products,
                "产物",
                cur_x,
                yc,
                name_y,
                fs,
                vrow.gap,
                vrow.plus_gap,
                preset,
                ids,
                native_labels,
                min_comp_w=prod_mw,
            )
            steps_out.extend(p_steps)
            full_body_parts.extend(p_parts)
            smeta["products"].extend(p_ids)

            max_right = max(max_right, cur_x - vrow.gap)
            if compact_rows:
                max_bottom = max(max_bottom, name_tail_y + 6.0, arrow_bottom + 4.0)
            else:
                max_bottom = max(max_bottom, name_tail_y + 20.0, arrow_bottom + 8.0)

    full_body_parts.append("</group>")

    # 发射原生 CDXML <scheme><step .../></scheme>（作为 <page> 直接子节点与 <group> 平级，零自引用、零祖先组引用）
    scheme_steps_xml: list[str] = []
    for s_idx, st in enumerate(dedup_steps):
        smeta = step_scheme_meta[s_idx]
        r_ids = list(smeta["reactants"])
        if st.chained and s_idx > 0:
            prev_p = step_scheme_meta[s_idx - 1]["products"]
            inherited = [prev_p[k] for k in st.matched_prev_indices if 0 <= k < len(prev_p)]
            if not inherited and prev_p:
                inherited = [prev_p[0]]
            r_ids = inherited + [rid for rid in r_ids if rid not in inherited]
        p_ids = list(smeta["products"])
        p_set = set(p_ids)
        r_ids = [rid for rid in r_ids if rid not in p_set]
        a_ids = list(smeta["arrows"])
        ab_ids = list(smeta["above"])
        bl_ids = list(smeta["below"])
        if not a_ids:
            continue
        s_attrs = [f'id="{next(ids)}"']
        if r_ids:
            s_attrs.append(f'ReactionStepReactants="{" ".join(r_ids)}"')
        if p_ids:
            s_attrs.append(f'ReactionStepProducts="{" ".join(p_ids)}"')
        s_attrs.append(f'ReactionStepArrows="{" ".join(a_ids)}"')
        if ab_ids:
            s_attrs.append(f'ReactionStepObjectsAboveArrow="{" ".join(ab_ids)}"')
        if bl_ids:
            s_attrs.append(f'ReactionStepObjectsBelowArrow="{" ".join(bl_ids)}"')
        scheme_steps_xml.append(f"<step {' '.join(s_attrs)}/>")
    if scheme_steps_xml:
        full_body_parts.append(f'<scheme id="{next(ids)}">{"".join(scheme_steps_xml)}</scheme>')
    total_w = max(120.0, max_right - block_origin_x)
    total_h = max(max_bottom - origin_y, 60.0)
    full_rect = Rect(block_origin_x, origin_y, block_origin_x + total_w, origin_y + total_h)
    single_page_cap = min(504.0, page_w - 36.0) if page_w >= 300.0 else max(200.0, page_w - 48.0)
    if full_rect.width <= single_page_cap + 0.5 and full_rect.right <= page_w + 0.5:
        wrap_w = min(page_w, full_rect.right + 8.0)
        rxn_print_margins = "18 36 18 36" if full_rect.right > 514.0 else None
    else:
        wrap_w = full_rect.right + _PAGE_MARGIN
        rxn_print_margins = None
    full_cdxml = _wrap_cdxml(
        "".join(full_body_parts),
        preset,
        wrap_w,
        full_rect.bottom + _PAGE_MARGIN,
        ids,
        page_w=page_w,
        page_h=page_h,
        pad=0.0,
        print_margins=rxn_print_margins,
    )
    return steps_out, full_cdxml, full_rect


def build_reaction_cdxml(
    scheme: ReactionScheme | ReactionPathwayScheme,
    *,
    style: str | StylePreset | None = None,
    font_size: float = 10.0,
    native_labels: bool = True,
    compact_rows: bool = True,
) -> tuple[str, Rect]:
    """向下兼容的反应式单块 CDXML 生成器。"""
    _, full_cdxml, rect = plan_reaction_layout(
        scheme,
        style=style,
        font_size=font_size,
        native_labels=native_labels,
        compact_rows=compact_rows,
    )
    return full_cdxml, rect

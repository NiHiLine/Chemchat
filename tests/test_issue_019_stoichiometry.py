"""ISSUE-019 专项测试：投料当量表与实验记录联动（Stoichiometry）精度、选区/记忆、6 维兼容矩阵与预算守卫。"""
from __future__ import annotations

import copy
import json
import pathlib
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

from rdkit import Chem
from rdkit.Chem import AllChem

from chemchat import agent
from chemchat.config import confidential_scope
from chemchat.driver.port import NotAvailable
from chemchat.driver.session import LiveUnavailable
from chemchat.ir import IRValidationError, PropertiesIR, StoichItemIR, StoichiometryIR
from chemchat.linter import lint_cdxml
from chemchat.memory import EntityRecord, IRSnapshot, SessionMemory
from chemchat.properties import SI_TAG_NAME
from chemchat.runner import Runner
from chemchat.stoichiometry import (
    STOICH_TAG_NAME,
    _fmt_mmol,
    _fmt_volume,
    _round_half_up,
    compute_stoichiometry,
    extract_reaction_species_from_cdxml,
    parse_chemical_formula_mw,
    plan_stoichiometry_layout,
    resolve_species_mw,
    sync_reaction_conditions_with_stoichiometry,
)
from chemchat.style_apply import STANDARD_CDXML_HEADER, apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import MAX_UNDO, PanelController

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.fakecom import FakeApp
    from tests.helpers import FakeView, SyncThread, make_fake_port
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from fakecom import FakeApp  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread, make_fake_port  # type: ignore[no-redef]


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _no_port_not_available():
    raise NotAvailable("offline file-mode test: no COM port")


def _no_port_live_unavailable():
    raise LiveUnavailable("offline file-mode test: LiveUnavailable")


def _parse_body(cdxml: str) -> ET.Element:
    _, body = extract_xml_header(cdxml)
    return ET.fromstring(body)


def _plain_text(cdxml: str) -> str:
    root = _parse_body(cdxml)
    return " ".join(
        "".join(t.itertext()).strip()
        for t in root.iter("t")
        if "".join(t.itertext()).strip()
    )


def _mol_fragment_xml(
    smiles: str,
    *,
    frag_id: str,
    start_id: int,
    offset_x: float,
    offset_y: float,
    caption: str = "",
) -> tuple[str, int]:
    """用 RDKit 生成离线确定性 <fragment> 与可选标题 <t> XML 片段。"""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"invalid test smiles: {smiles}"
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    scale = 14.4 / 1.5
    nid = start_id
    atom_ids: dict[int, str] = {}
    xs, ys = [], []
    parts = [f'<fragment id="{frag_id}">']
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        x = offset_x + pos.x * scale
        y = offset_y - pos.y * scale
        xs.append(x)
        ys.append(y)
        aid = str(nid)
        nid += 1
        atom_ids[idx] = aid
        attrs = [f'id="{aid}"', f'p="{x:.2f} {y:.2f}"']
        z = atom.GetAtomicNum()
        if z != 6:
            attrs.append(f'Element="{z}"')
        chg = atom.GetFormalCharge()
        if chg:
            attrs.append(f'Charge="{chg}"')
        parts.append("<n " + " ".join(attrs) + "/>")
    for bond in mol.GetBonds():
        bid = str(nid)
        nid += 1
        bt = bond.GetBondType()
        order = "1"
        if bt == Chem.BondType.DOUBLE:
            order = "2"
        elif bt == Chem.BondType.TRIPLE:
            order = "3"
        elif bt == Chem.BondType.AROMATIC:
            order = "1.5"
        parts.append(
            f'<b id="{bid}" B="{atom_ids[bond.GetBeginAtomIdx()]}" '
            f'E="{atom_ids[bond.GetEndAtomIdx()]}" Order="{order}"/>'
        )
    parts.append("</fragment>")
    if caption:
        cx = sum(xs) / len(xs)
        cy = max(ys) + 16.0
        parts.append(
            f'<t id="{nid}" p="{cx:.2f} {cy:.2f}" Justification="Center">'
            f'<s font="3" size="10" face="1">{caption}</s></t>'
        )
        nid += 1
    return "".join(parts), nid


def _build_reaction_cdxml() -> str:
    """构造含左反应物(1a, 1b)、<arrow> 与右产物(2a) 的纯离线反应式 CDXML。"""
    f1, nid = _mol_fragment_xml("Brc1ccccc1", frag_id="10", start_id=11, offset_x=90.0, offset_y=120.0, caption="1a")
    f2, nid = _mol_fragment_xml("OB(O)c1ccccc1", frag_id="40", start_id=nid + 5, offset_x=175.0, offset_y=120.0, caption="1b")
    arrow = (
        f'<arrow id="{nid + 5}" BoundingBox="230.00 116.00 295.00 124.00" '
        f'FillType="None" ArrowheadHead="Full" ArrowheadType="Solid" '
        f'HeadSize="1000" Tail3D="230.00 120.00 0" Head3D="295.00 120.00 0"/>'
    )
    f3, _ = _mol_fragment_xml("c1ccc(-c2ccccc2)cc1", frag_id="80", start_id=nid + 10, offset_x=360.0, offset_y=120.0, caption="2a")
    return (
        f'{STANDARD_CDXML_HEADER}'
        f'<CDXML BondLength="14.4" LineWidth="0.6" BoldWidth="2.0" BondSpacing="18" '
        f'HashSpacing="2.5" MarginWidth="1.6" ChainAngle="120" LabelFont="3" CaptionFont="3" '
        f'LabelSize="10" CaptionSize="10">'
        f'<fonttable><font id="3" name="Arial"/><font id="4" name="Times New Roman"/><font id="5" name="Microsoft YaHei"/></fonttable>'
        f'<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
        f'{f1}{f2}{arrow}{f3}'
        f'</page></CDXML>'
    )


def _assert_bw_and_true_minus(tc: unittest.TestCase, cdxml: str, ctx: str = "") -> None:
    root = _parse_body(cdxml)
    colored = [
        el for el in root.iter()
        if el.tag in ("graphic", "arrow", "s", "t") and el.get("color") is not None
    ]
    tc.assertEqual(colored, [], f"{ctx}: expected 100% B&W with no color attrs, got {colored}")
    for t in root.iter("t"):
        raw_t = "".join(t.itertext()).strip()
        tc.assertIsNone(
            re.fullmatch(r"-\d+(?:\.\d+)?", raw_t),
            f"{ctx}: bare ASCII minus found in <t>: {raw_t!r}",
        )


def _assert_line_text_clearance(tc: unittest.TestCase, cdxml: str, min_gap_pt: float = 3.0, ctx: str = "") -> None:
    """用 golden_auditor 同源文本度量，显式校验表内所有水平线与文本的垂直间距 >= min_gap_pt。"""
    root = ga.parse_cdxml_root(cdxml)
    fmap = ga._font_table(root)
    pmap = ga._parent_map(root)
    default_font = fmap.get(str(root.get("CaptionFont") or "3"), "Arial") or "Arial"
    try:
        default_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        default_size = 10.0

    lines: list[tuple[str, float, float, float]] = []
    for gr in root.iter("graphic"):
        if (gr.get("GraphicType") or "").strip() != "Line":
            continue
        bb = ga._parse_floats(gr.get("BoundingBox"), 4)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        if abs(y1 - y0) <= 0.2:
            lines.append((gr.get("id") or "?", min(x0, x1), max(x0, x1), 0.5 * (y0 + y1)))
    tc.assertGreaterEqual(len(lines), 3, f"{ctx}: expected at least 3 horizontal rules in stoichiometry table")

    text_boxes: list[tuple[str, str, ga.BBox]] = []
    for t in root.iter("t"):
        if ga._has_ancestor_tag(t, pmap, ("n", "objecttag")):
            continue
        raw = "".join(t.itertext()).strip()
        if not raw:
            continue
        tb = ga.measure_text_element_bbox(t, fmap, default_font=default_font, default_size=default_size)
        tc.assertIsNotNone(tb, f"{ctx}: could not measure bbox for <t> {raw!r}")
        text_boxes.append((t.get("id") or "?", raw, tb))

    tc.assertGreaterEqual(len(text_boxes), 6, f"{ctx}: expected table text elements")
    for lid, lx0, lx1, ly in lines:
        for tid, raw, tb in text_boxes:
            if tb.right <= lx0 or tb.left >= lx1:
                continue
            if ly <= tb.top:
                gap = tb.top - ly
            elif ly >= tb.bottom:
                gap = ly - tb.bottom
            else:
                gap = 0.0
            tc.assertGreaterEqual(
                gap,
                min_gap_pt,
                f"{ctx}: line {lid} (y={ly:.2f}) too close/colliding with <t id={tid}> {raw!r} "
                f"(top={tb.top:.2f}, bot={tb.bottom:.2f}, gap={gap:.2f} < {min_gap_pt})",
            )


def _assert_all_stoich_golden_and_lint(
    tc: unittest.TestCase,
    cdxml: str,
    *,
    style_name: str = "ACS 1996",
    ctx: str = "",
    lint_rules: list[str] | None = None,
) -> None:
    eff_rules = list(lint_rules) if lint_rules is not None else ["all"]
    lrep_all = lint_cdxml(cdxml, rules=eff_rules)
    tc.assertEqual(lrep_all.error_count, 0, f"{ctx} lint(rules={eff_rules}) errors: {lrep_all.issues}")
    tc.assertEqual(lrep_all.warning_count, 0, f"{ctx} lint(rules={eff_rules}) warnings: {lrep_all.issues}")

    ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
    tc.assertTrue(ov.passed, f"{ctx} text overlaps: {ov.overlaps}")

    pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
    tc.assertTrue(pb.passed, f"{ctx} page bounds: {pb}")
    tc.assertEqual(pb.width_pages, 1, f"{ctx} WidthPages != 1: {pb.width_pages}")

    cjk = ga.audit_cjk_font_hygiene(cdxml)
    tc.assertTrue(cjk.passed, f"{ctx} CJK font hygiene: {cjk.violations}")

    chem = ga.audit_chemical_notation(cdxml)
    tc.assertTrue(chem.passed, f"{ctx} chemical notation: {chem.violations}")

    ra = ga.audit_root_style_attrs(cdxml, style_name)
    tc.assertTrue(ra.passed, f"{ctx} root style attrs ({style_name}): {ra.mismatches}")

    _assert_bw_and_true_minus(tc, cdxml, ctx=ctx)
    _assert_line_text_clearance(tc, cdxml, min_gap_pt=3.0, ctx=ctx)


class TestStoichiometryPrecisionAndMarkdown(unittest.TestCase):
    """1. 化学计量计算精度全场景：双入口、密度体积、溶液浓度、mol%、纯度折算、收率、离线无机物 MW 与 Markdown 输出。"""

    def test_solid_dual_entry_mmol_and_mass_mg_g(self):
        # 1a. mmol 入口（0.5 mmol）
        ir_mmol = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "4-Bromoanisole", "smiles": "COc1ccc(Br)cc1", "role": "limiting"},
                {"name": "K2CO3", "role": "base", "equiv": 2.0},
            ],
            "use_selection": False,
        })
        rep_mmol = compute_stoichiometry(ir_mmol)
        mw_sub = rep_mmol.rows[0].mw
        self.assertIsNotNone(mw_sub)
        self.assertAlmostEqual(mw_sub, 187.036, places=2)
        self.assertAlmostEqual(rep_mmol.scale_mmol, 0.5, places=6)
        self.assertAlmostEqual(rep_mmol.rows[0].equiv, 1.0, places=6)
        self.assertAlmostEqual(rep_mmol.rows[0].mass_mg, 0.5 * mw_sub, places=4)
        self.assertAlmostEqual(rep_mmol.rows[1].mmol, 1.0, places=6)

        # 1b. mg 入口（100 mg）
        ir_mg = StoichiometryIR.from_dict({
            "scale": "100 mg",
            "stoich_items": [
                {"name": "4-Bromoanisole", "smiles": "COc1ccc(Br)cc1", "role": "limiting"},
                {"name": "K2CO3", "role": "base", "equiv": 2.0},
            ],
            "use_selection": False,
        })
        rep_mg = compute_stoichiometry(ir_mg)
        exp_mmol = 100.0 / mw_sub
        self.assertAlmostEqual(rep_mg.scale_mmol, exp_mmol, places=6)
        self.assertAlmostEqual(rep_mg.rows[0].mass_mg, 100.0, places=4)
        self.assertAlmostEqual(rep_mg.rows[1].mmol, 2.0 * exp_mmol, places=6)

        # 1c. g 入口（1.0 g -> 1000 mg）
        ir_g = StoichiometryIR.from_dict({
            "scale": "1.0 g",
            "stoich_items": [
                {"name": "4-Bromoanisole", "smiles": "COc1ccc(Br)cc1", "role": "limiting"},
            ],
            "use_selection": False,
        })
        rep_g = compute_stoichiometry(ir_g)
        self.assertAlmostEqual(rep_g.rows[0].mass_mg, 1000.0, places=4)
        self.assertAlmostEqual(rep_g.scale_mmol, 1000.0 / mw_sub, places=6)
        self.assertIn("1.00 g", rep_g.markdown_table)

    def test_liquid_density_volume_ml_and_ul_precision(self):
        # 100-999 µL 级别（< 1.0 mL 自动显示整数 µL：1.0 mmol * 2.0 equiv Et3N, d=0.726 g/mL -> 279 µL）
        ir_mid = StoichiometryIR.from_dict({
            "scale": "1.0 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "Et3N", "smiles": "CCN(CC)CC", "role": "base", "equiv": 2.0, "density": 0.726},
            ],
            "use_selection": False,
        })
        rep_mid = compute_stoichiometry(ir_mid)
        et3n_row = rep_mid.rows[1]
        exp_mass = 2.0 * et3n_row.mw
        exp_vol = exp_mass / (1000.0 * 0.726)
        self.assertGreater(exp_vol, 0.1)
        self.assertLess(exp_vol, 1.0)
        self.assertAlmostEqual(et3n_row.mass_mg, exp_mass, places=4)
        self.assertAlmostEqual(et3n_row.volume_ml, exp_vol, places=6)
        self.assertIn(f"{_round_half_up(exp_vol * 1000.0, 0)} \u00b5L", rep_mid.markdown_table)

        # >= 1.0 mL 显示 2 位小数 mL（10.0 mmol * 2.0 equiv Et3N -> 2.79 mL）
        ir_ml = StoichiometryIR.from_dict({
            "scale": "10.0 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "Et3N", "smiles": "CCN(CC)CC", "role": "base", "equiv": 2.0, "density": 0.726},
            ],
            "use_selection": False,
        })
        rep_ml = compute_stoichiometry(ir_ml)
        self.assertIn(f"{_round_half_up(rep_ml.rows[1].volume_ml, 2)} mL", rep_ml.markdown_table)

        # < 0.01 mL (< 10 µL) 显示 1 位小数 µL（0.1 mmol * 0.5 equiv Et3N, d=0.726 g/mL -> 7.0 µL）
        ir_ul = StoichiometryIR.from_dict({
            "scale": "0.1 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "Et3N", "smiles": "CCN(CC)CC", "role": "base", "equiv": 0.5, "density": 0.726},
            ],
            "use_selection": False,
        })
        rep_ul = compute_stoichiometry(ir_ul)
        et3n_ul = rep_ul.rows[1]
        exp_vol_ul = (0.05 * et3n_ul.mw) / (1000.0 * 0.726)
        self.assertLess(exp_vol_ul, 0.1)
        self.assertAlmostEqual(et3n_ul.volume_ml, exp_vol_ul, places=6)
        self.assertIn("\u00b5L", rep_ul.markdown_table)
        self.assertIn(f"{_round_half_up(exp_vol_ul * 1000.0, 1)} \u00b5L", rep_ul.markdown_table)

    def test_solution_molarity_volume_ml_and_ul(self):
        # 2.0 M @ 1.0 mmol * 1.2 equiv -> 0.60 mL = 600 µL (< 1.0 mL 统一以 µL 输出)
        ir_sol_mid = StoichiometryIR.from_dict({
            "scale": "1.0 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "n-BuLi", "role": "reagent", "equiv": 1.2, "molarity": "2.0 M"},
            ],
            "use_selection": False,
        })
        rep_mid = compute_stoichiometry(ir_sol_mid)
        self.assertAlmostEqual(rep_mid.rows[1].volume_ml, 0.60, places=6)
        self.assertIn("600 \u00b5L", rep_mid.markdown_table)
        self.assertIn("2 M", rep_mid.markdown_table)

        # 2.0 M @ 5.0 mmol * 1.2 equiv -> 3.00 mL
        ir_sol_ml = StoichiometryIR.from_dict({
            "scale": "5.0 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "n-BuLi", "role": "reagent", "equiv": 1.2, "molarity": "2.0 M"},
            ],
            "use_selection": False,
        })
        rep_ml = compute_stoichiometry(ir_sol_ml)
        self.assertIn("3.00 mL", rep_ml.markdown_table)

        # 2.5 M @ 0.1 mmol * 1.1 equiv -> 0.044 mL = 44.0 µL
        ir_sol_ul = StoichiometryIR.from_dict({
            "scale": "0.1 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "n-BuLi", "role": "reagent", "equiv": 1.1, "molarity": 2.5},
            ],
            "use_selection": False,
        })
        rep_ul = compute_stoichiometry(ir_sol_ul)
        self.assertAlmostEqual(rep_ul.rows[1].volume_ml, 0.044, places=6)
        self.assertIn("44.0 \u00b5L", rep_ul.markdown_table)

    def test_catalyst_mol_pct_to_equiv(self):
        ir = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
            ],
            "use_selection": False,
        })
        rep = compute_stoichiometry(ir)
        cat = rep.rows[1]
        self.assertAlmostEqual(cat.mol_pct, 5.0, places=6)
        self.assertAlmostEqual(cat.equiv, 0.05, places=6)
        self.assertAlmostEqual(cat.mmol, 0.025, places=6)
        self.assertAlmostEqual(cat.mass_mg, 0.025 * cat.mw, places=4)
        self.assertIn("5 mol%", rep.markdown_table)
        self.assertIn("0.05", rep.markdown_table)

    def test_purity_normalization_and_roundtrip_precision(self):
        # 小数 0.95 自动归一化为 95.0%
        it_dec = StoichItemIR.from_dict({"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting", "purity": 0.95})
        self.assertAlmostEqual(it_dec.purity, 95.0, places=6)
        it_str = StoichItemIR.from_dict({"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting", "purity": "95%"})
        self.assertAlmostEqual(it_str.purity, 95.0, places=6)

        # 正向：0.5 mmol -> actual mg = (0.5 * mw) / 0.95
        ir_fwd = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting", "purity": 95},
            ],
            "use_selection": False,
        })
        rep_fwd = compute_stoichiometry(ir_fwd)
        r_fwd = rep_fwd.rows[0]
        actual_mg = r_fwd.mass_mg
        self.assertAlmostEqual(r_fwd.pure_mass_mg, 0.5 * r_fwd.mw, places=4)
        self.assertAlmostEqual(actual_mg, (0.5 * r_fwd.mw) / 0.95, places=4)

        # 逆向：actual mg -> pure mmol == 0.5 mmol
        ir_rev = StoichiometryIR.from_dict({
            "scale_mg": actual_mg,
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting", "purity": 0.95},
            ],
            "use_selection": False,
        })
        rep_rev = compute_stoichiometry(ir_rev)
        self.assertAlmostEqual(rep_rev.scale_mmol, 0.5, places=5)
        self.assertAlmostEqual(rep_rev.rows[0].mass_mg, actual_mg, places=4)

    def test_theoretical_and_expected_yield_calculation(self):
        ir = StoichiometryIR.from_dict({
            "scale": "1.0 mmol",
            "expected_yield_pct": 85,
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "PhB(OH)2", "smiles": "OB(O)c1ccccc1", "role": "reactant", "equiv": 1.2},
                {"name": "Biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1", "role": "product"},
            ],
            "use_selection": False,
        })
        rep = compute_stoichiometry(ir)
        self.assertEqual(len(rep.product_rows), 1)
        prod = rep.product_rows[0]
        self.assertTrue(prod.is_product)
        self.assertAlmostEqual(prod.mmol, 1.0, places=6)
        self.assertAlmostEqual(prod.mass_mg, prod.mw * 1.0, places=4)
        self.assertAlmostEqual(prod.expected_mmol, 0.85, places=6)
        self.assertAlmostEqual(prod.expected_mass_mg, prod.mw * 0.85, places=4)
        self.assertIn("Theoretical Yield (100%)", rep.markdown_table)
        self.assertIn("Expected Yield (85%)", rep.markdown_table)

    def test_offline_inorganic_salts_complexes_and_hydrates_mw(self):
        expected_approx = {
            "K2CO3": 138.205,
            "Cs2CO3": 325.82,
            "Pd(OAc)2": 224.51,
            "Pd(PPh3)4": 1155.56,
            "CuI": 190.45,
            "NaBH4": 37.83,
            "CuSO4·5H2O": 249.68,
        }
        with confidential_scope(True), test_conftest.OfflineSocketGuard():
            for formula, ref_mw in expected_approx.items():
                with self.subTest(species=formula):
                    parsed = parse_chemical_formula_mw(formula)
                    self.assertIsNotNone(parsed, f"parse_chemical_formula_mw failed for {formula}")
                    self.assertAlmostEqual(parsed[0], ref_mw, delta=0.15)
                    mw, _, _, src = resolve_species_mw(StoichItemIR(name=formula))
                    self.assertIsNotNone(mw)
                    self.assertAlmostEqual(mw, ref_mw, delta=0.15)
                    self.assertNotEqual(src, "unresolved")

    def test_markdown_eln_formats_latex_and_plain(self):
        for fmt in ("latex", "plain"):
            with self.subTest(table_format=fmt):
                ir = StoichiometryIR.from_dict({
                    "scale": "0.5 mmol",
                    "table_format": fmt,
                    "expected_yield_pct": 90,
                    "stoich_items": [
                        {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                        {"name": "Et3N", "smiles": "CCN(CC)CC", "role": "base", "equiv": 2.0, "density": 0.726},
                        {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
                        {"name": "Biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1", "role": "product"},
                    ],
                    "use_selection": False,
                })
                rep = compute_stoichiometry(ir)
                md = rep.markdown_table
                self.assertIn("| Compound | Role | MW (g/mol) | Equiv | mmol | Mass | Volume | Notes |", md)
                self.assertIn("PhBr*", md)
                self.assertIn("*Limiting reagent.", md)
                self.assertIn("Theoretical Yield (100%)", md)
                self.assertIn("Expected Yield (90%)", md)


class TestStoichiometrySelectionMemoryRevisionAndModes(unittest.TestCase):
    """2. 选区/记忆自动带入、多轮修订、annotate=False 与 SI 向下兼容。"""

    def test_extract_from_reaction_cdxml_and_merge_scale_equiv(self):
        rxn_cdxml = _build_reaction_cdxml()
        extracted, scope_applied = extract_reaction_species_from_cdxml(rxn_cdxml, scope="all")
        self.assertEqual(scope_applied, "all")
        self.assertEqual([it.name for it in extracted], ["1a", "1b", "2a"])
        self.assertEqual([it.role for it in extracted], ["limiting", "reactant", "product"])

        ir = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "1b", "equiv": 1.2},
                {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
            ],
            "use_selection": True,
            "use_memory": False,
        })
        rep = compute_stoichiometry(ir, doc_cdxml=rxn_cdxml)
        names = [r.name for r in rep.rows]
        self.assertEqual(names, ["1a", "1b", "Pd(OAc)2", "2a"])
        self.assertAlmostEqual(rep.rows[0].mmol, 0.5, places=6)   # 1a limiting
        self.assertAlmostEqual(rep.rows[1].mmol, 0.6, places=6)   # 1b 1.2 equiv
        self.assertAlmostEqual(rep.rows[2].mmol, 0.025, places=6) # Pd(OAc)2 5 mol%
        self.assertAlmostEqual(rep.product_rows[0].mmol, 0.5, places=6)  # 2a product

    def test_session_memory_entity_alias_and_reaction_snapshot_autofill(self):
        mem = SessionMemory()
        mem.upsert_entity(
            EntityRecord(code="1a", name="4-Bromoanisole", label="1a", smiles="COc1ccc(Br)cc1", kind="compound"),
            commit=True,
        )
        mem.set_alias("Ar", "4-MeOC6H4")

        # 1. 实体账本 1a + 自定义缩写 Ar -> 4-MeOC6H4 展开 Ar-B(OH)2
        ir_mem = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "1a", "role": "limiting"},
                {"name": "Ar-B(OH)2", "role": "reactant", "equiv": 1.2},
            ],
            "use_selection": False,
            "use_memory": True,
        })
        rep_mem = compute_stoichiometry(ir_mem, memory=mem)
        self.assertIsNotNone(rep_mem.rows[0].mw)
        self.assertAlmostEqual(rep_mem.rows[0].mw, 187.036, places=2)
        self.assertIsNotNone(rep_mem.rows[1].mw)
        # 4-MeOC6H4B(OH)2 (C7H9BO3) MW ~ 151.96
        self.assertAlmostEqual(rep_mem.rows[1].mw, 151.96, delta=0.2)

        # 2. 最近 "reaction" 快照自动带入
        mem.record_snapshot(
            IRSnapshot(
                uid="ir-rxn",
                kind="reaction",
                ir_dict={
                    "steps": [{
                        "reactants": [
                            {"name": "PhBr", "smiles": "Brc1ccccc1"},
                            {"name": "PhB(OH)2", "smiles": "OB(O)c1ccccc1"},
                        ],
                        "products": [
                            {"name": "Biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"},
                        ],
                    }],
                },
            ),
            commit=True,
        )
        ir_snap = StoichiometryIR.from_dict({
            "scale": "1.0 mmol",
            "stoich_items": [],
            "use_selection": False,
            "use_memory": True,
        })
        rep_snap = compute_stoichiometry(ir_snap, memory=mem)
        self.assertEqual(rep_snap.scope_applied, "memory")
        self.assertEqual([r.name for r in rep_snap.rows], ["PhBr", "PhB(OH)2", "Biphenyl"])
        self.assertAlmostEqual(rep_snap.product_rows[0].mmol, 1.0, places=6)

    def test_multiturn_revision_of_and_inplace_replacement(self):
        app = FakeApp()
        mem = SessionMemory()
        turns = [
            {
                "action": "annotate_properties",
                "annotate_properties": {
                    "mode": "stoichiometry",
                    "scale": "0.5 mmol",
                    "stoich_items": [
                        {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                        {"name": "K2CO3", "role": "base", "equiv": 2.0, "purity": 98},
                        {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
                        {"name": "Biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1", "role": "product"},
                    ],
                },
            },
            {
                "action": "annotate_properties",
                "revision_of": "ir-1",
                "annotate_properties": {
                    "mode": "stoichiometry",
                    "revision_of": "ir-1",
                    "scale": "2.0 mmol",
                },
            },
            {
                "action": "annotate_properties",
                "revision_of": "ir-1",
                "annotate_properties": {
                    "mode": "stoichiometry",
                    "revision_of": "ir-1",
                    "expected_yield_pct": 85,
                    "stoich_items": [
                        {"name": "K2CO3", "equiv": 3.0, "purity": 95},
                    ],
                },
            },
        ]
        queue = [copy.deepcopy(t) for t in turns]
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": queue.pop(0)},
                    session_memory=mem,
                )
                r1 = runner.run("按 0.5 mmol 生成投料表", "")
                self.assertTrue(r1.ok, r1.summary)
                self.assertEqual(len(app.docs[0].groups), 1)
                self.assertAlmostEqual(r1.report.meta["scale_mmol"], 0.5, places=4)

                r2 = runner.run("把刚才的投料表放大到 2.0 mmol", "")
                self.assertTrue(r2.ok, r2.summary)
                self.assertIs(r2.report.meta.get("replaced_in_place"), True)
                self.assertEqual(len(app.docs[0].groups), 1, "turn 2 must replace in-place")
                self.assertAlmostEqual(r2.report.meta["scale_mmol"], 2.0, places=4)
                k2_row2 = next(r for r in r2.report.meta["stoichiometry_report"]["rows"] if r["name"] == "K2CO3")
                self.assertAlmostEqual(k2_row2["mmol"], 4.0, places=4)

                r3 = runner.run("把 K2CO3 改成 3.0 equiv、纯度 95%，按 85% 预期收率计算", "")
                self.assertTrue(r3.ok, r3.summary)
                self.assertIs(r3.report.meta.get("replaced_in_place"), True)
                self.assertEqual(len(app.docs[0].groups), 1, "turn 3 must replace in-place")
                k2_row3 = next(r for r in r3.report.meta["stoichiometry_report"]["rows"] if r["name"] == "K2CO3")
                self.assertAlmostEqual(k2_row3["equiv"], 3.0, places=4)
                self.assertAlmostEqual(k2_row3["mmol"], 6.0, places=4)
                self.assertAlmostEqual(k2_row3["purity"], 95.0, places=4)
                self.assertIn("Expected Yield (85%)", r3.report.meta["markdown_table"])

    def test_annotate_false_markdown_only_no_canvas_mutation_or_undo_push(self):
        rxn_cdxml = _build_reaction_cdxml()
        app = FakeApp(preload_cdxml=rxn_cdxml)
        before_xml = app.docs[0]._export()
        plan = {
            "action": "annotate_properties",
            "annotate_properties": {
                "mode": "stoichiometry",
                "scale": "0.5 mmol",
                "annotate": False,
                "stoich_items": [
                    {"name": "1b", "equiv": 1.2},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                ],
            },
        }
        created_runners: list[Runner] = []

        def _make_runner(cfg, emit):
            r = Runner(
                cfg,
                emit=emit,
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
            )
            created_runners.append(r)
            return r

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {
                        "api_key": "",
                        "api_base": "http://127.0.0.1:11434/v1",
                        "use_pubchem": False,
                        "confidential_mode": True,
                        "out_dir": td,
                    },
                    runner_factory=_make_runner,
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                ctrl.submit("仅计算投料表输出 Markdown，不写画布")
                ctrl.pump()
                res = ctrl.last_result
                self.assertIsNotNone(res)
                self.assertTrue(res.ok, res.summary)
                self.assertIs(res.report.meta.get("annotated_on_canvas"), False)
                self.assertEqual(len(created_runners), 1)
                self.assertIsNone(created_runners[0].last_snapshot)
                self.assertIsNone(ctrl.last_runner)
                self.assertEqual(len(ctrl.undo_stack), 0, "annotate=False must not push to undo_stack")
                self.assertEqual(app.docs[0]._export(), before_xml, "annotate=False must not modify ChemDraw canvas")
                self.assertNotIn(STOICH_TAG_NAME, app.docs[0]._export())
                md_path = res.report.meta.get("markdown_path")
                self.assertTrue(md_path and pathlib.Path(md_path).exists())
                md_txt = pathlib.Path(md_path).read_text(encoding="utf-8")
                self.assertIn("1a*", md_txt)
                self.assertIn("K2CO3", md_txt)
                self.assertTrue(ctrl.last_markdown_table)

    def test_si_mode_backward_compatibility_zero_regression(self):
        # 1. PropertiesIR 默认 mode="si" 向下兼容
        si_ir = PropertiesIR.from_dict({
            "fields": ["formula", "mw", "exact_mass", "hrms"],
            "adducts": ["[M+H]+", "[M+Na]+"],
        })
        self.assertEqual(si_ir.mode, "si")
        self.assertIsNone(si_ir.stoichiometry)

        # 2. Runner 端到端 SI 性质标注仍正常工作
        frag_xml, _ = _mol_fragment_xml("CC(=O)Oc1ccccc1C(=O)O", frag_id="10", start_id=11, offset_x=150.0, offset_y=150.0)
        canvas_cdxml = (
            f'{STANDARD_CDXML_HEADER}'
            f'<CDXML BondLength="14.4" LabelFont="3" CaptionFont="3" CaptionSize="10">'
            f'<page id="1" BoundingBox="0 0 540 720">{frag_xml}</page></CDXML>'
        )
        app = FakeApp(preload_cdxml=canvas_cdxml)
        plan = {
            "action": "annotate_properties",
            "annotate_properties": {
                "mode": "si",
                "fields": ["formula", "mw", "exact_mass", "hrms"],
                "adducts": ["[M+H]+"],
            },
        }
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                )
                res = runner.run("标注当前画布分子的分子式、MW 和 HRMS", "")
                self.assertTrue(res.ok, res.summary)
                self.assertEqual(res.report.kind, "properties")
                self.assertEqual(res.report.meta.get("annotated"), 1)
                self.assertEqual(res.report.meta["results"][0]["formula"], "C9H8O4")
                self.assertIn(SI_TAG_NAME, app.docs[0]._export())


class TestStoichiometryCompatibilityMatrixAndGuards(unittest.TestCase):
    """3 & 4. 6 维跨功能兼容矩阵 + 上下文/代码预算与工具守卫硬断言。"""

    def _sample_report(self, *, long_bilingual: bool = False):
        if long_bilingual:
            ir = StoichiometryIR.from_dict({
                "scale": "0.5 mmol",
                "expected_yield_pct": 88,
                "stoich_items": [
                    {"name": "4-溴苯甲醚 (底物 1a)", "smiles": "COc1ccc(Br)cc1", "role": "limiting", "purity": 98},
                    {"name": "4-甲氧基苯硼酸频哪醇酯 (芳基硼酸酯试剂)", "smiles": "COc1ccc(B2OC(C)(C)C(C)(C)O2)cc1", "role": "reactant", "equiv": 1.5},
                    {"name": "三乙胺 (有机碱)", "smiles": "CCN(CC)CC", "role": "base", "equiv": 2.0, "density": 0.726},
                    {"name": "Pd(OAc)2 (催化剂)", "role": "catalyst", "mol_pct": 5},
                    {"name": "4,4'-二甲氧基联苯", "smiles": "COc1ccc(-c2ccc(OC)cc2)cc1", "role": "product"},
                ],
                "use_selection": False,
            })
        else:
            ir = StoichiometryIR.from_dict({
                "scale": "0.5 mmol",
                "expected_yield_pct": 85,
                "stoich_items": [
                    {"name": "4-Bromoanisole", "label": "1a", "smiles": "COc1ccc(Br)cc1", "role": "limiting", "purity": 98},
                    {"name": "Et3N", "smiles": "CCN(CC)CC", "role": "base", "equiv": 2.0, "density": 0.726},
                    {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                    {"name": "THF", "role": "solvent", "volume_ml": 5.0},
                    {"name": "4-Methoxybiphenyl", "label": "2a", "smiles": "COc1ccc(-c2ccccc2)cc1", "role": "product"},
                ],
                "use_selection": False,
            })
        return compute_stoichiometry(ir)

    def test_dim1_chemchat_stoich_isolation_and_style_switching(self):
        report = self._sample_report(long_bilingual=False)
        orig_xml = plan_stoichiometry_layout(report, style="ACS 1996").full_cdxml
        orig_root = _parse_body(orig_xml)
        orig_col_xs = [
            (t.get("Justification"), round(float(t.get("p").split()[0]), 2))
            for t in orig_root.iter("t")
            if any(ot.get("Name") == STOICH_TAG_NAME and ot.get("Value") == "header" for ot in t.findall("objecttag"))
        ]

        for st_name in ("ACS 1996", "RSC", "Wiley", "Nature"):
            with self.subTest(style=st_name):
                from chemchat.styles import get_style
                preset = get_style(st_name)
                styled_xml = apply_style_to_cdxml(orig_xml, st_name, scope="all").cdxml
                sroot = _parse_body(styled_xml)

                # 1. ChemChat_Stoich <objecttag> 保留
                tags = [
                    ot for ot in sroot.iter("objecttag")
                    if ot.get("Name") == STOICH_TAG_NAME and ot.get("Value") == "stoich_table"
                ]
                self.assertEqual(len(tags), 1, f"{st_name}: lost ChemChat_Stoich tag")

                # 2. 顶底粗线与栏目细线线宽同步
                exp_thick = round(max(1.2, preset.line_width * 1.8), 2)
                exp_thin = round(max(0.6, preset.line_width), 2)
                for g in sroot.iter("graphic"):
                    if g.get("GraphicType") != "Line":
                        continue
                    role_val = next(
                        (ot.get("Value") for ot in g.findall("objecttag") if ot.get("Name") == STOICH_TAG_NAME),
                        "",
                    )
                    lw = float(g.get("LineWidth") or "0")
                    if role_val in ("rule_top", "rule_bot"):
                        self.assertAlmostEqual(lw, exp_thick, places=2, msg=f"{st_name} {role_val} lw mismatch")
                    elif role_val in ("rule_mid", "rule_sep"):
                        self.assertAlmostEqual(lw, exp_thin, places=2, msg=f"{st_name} {role_val} lw mismatch")

                # 3. 字体切换为目标期刊 caption_font
                fmap = {f.get("id"): f.get("name") for f in sroot.findall("./fonttable/font")}
                hdr_t = next(
                    t for t in sroot.iter("t")
                    if any(ot.get("Name") == STOICH_TAG_NAME and ot.get("Value") == "header" for ot in t.findall("objecttag"))
                )
                hdr_fonts = {fmap.get(s.get("font") or "") for s in hdr_t.findall("s")}
                self.assertIn(preset.caption_font, hdr_fonts)

                # 4. 列对齐与 x 坐标不破坏
                styled_col_xs = [
                    (t.get("Justification"), round(float(t.get("p").split()[0]), 2))
                    for t in sroot.iter("t")
                    if any(ot.get("Name") == STOICH_TAG_NAME and ot.get("Value") == "header" for ot in t.findall("objecttag"))
                ]
                self.assertEqual(styled_col_xs, orig_col_xs)

                # 5. 全量 golden_auditor + lint_cdxml 零重叠/零误报
                _assert_all_stoich_golden_and_lint(self, styled_xml, style_name=st_name, ctx=f"dim1_{st_name}")

    def test_dim2_lint_cdxml_zero_false_positives_and_mixed_canvas_boundary(self):
        # 1. 独立投料表（含中英文物料名、Pd(OAc)2、*Limiting reagent）零误报
        report = self._sample_report(long_bilingual=True)
        stoich_xml = plan_stoichiometry_layout(report, style="ACS 1996").full_cdxml
        rep_standalone = lint_cdxml(stoich_xml, rules=["all"])
        self.assertEqual(rep_standalone.error_count, 0, rep_standalone.issues)
        self.assertEqual(rep_standalone.warning_count, 0, rep_standalone.issues)

        # 2. 反应式 + 下方投料表混合画布零假阳性
        from chemchat.prepare import Unit
        from chemchat.chem2d import depict
        from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout

        bal_rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    [
                        Unit(depict("C=CC=C", name="1,3-Butadiene").mol2d, smiles="C=CC=C", source="test", query="1,3-Butadiene"),
                        Unit(depict("C=CC=O", name="Acrolein").mol2d, smiles="C=CC=O", source="test", query="Acrolein"),
                    ],
                    [Unit(depict("O=CC1CC=CCC1", name="Product").mol2d, smiles="O=CC1CC=CCC1", source="test", query="Product")],
                    conditions_below=["heat"],
                )
            ]
        )
        _, rxn_xml, rxn_rect = plan_reaction_layout(bal_rxn, page_w=540.0, style="ACS 1996")
        hdr, rxn_body = extract_xml_header(rxn_xml)
        rxn_root = ET.fromstring(rxn_body)
        rxn_page = rxn_root.find("page")
        self.assertIsNotNone(rxn_page)

        stoich_sub = plan_stoichiometry_layout(report, origin_y=rxn_rect.bottom + 24.0, style="ACS 1996").full_cdxml
        stoich_root = _parse_body(stoich_sub)
        rxn_ft = rxn_root.find("fonttable")
        st_ft = stoich_root.find("fonttable")
        if rxn_ft is not None and st_ft is not None:
            existing_fids = {f.get("id") for f in rxn_ft.findall("font")}
            for f in st_ft.findall("font"):
                if f.get("id") not in existing_fids:
                    rxn_ft.append(copy.deepcopy(f))
        stoich_grp = copy.deepcopy(stoich_root.find(".//group"))
        self.assertIsNotNone(stoich_grp)
        max_id = max((int(el.get("id")) for el in rxn_root.iter() if (el.get("id") or "").isdigit()), default=100)
        for el in stoich_grp.iter():
            if el.get("id"):
                max_id += 1
                el.set("id", str(max_id))
        rxn_page.append(stoich_grp)
        mixed_ok_xml = hdr + ET.tostring(rxn_root, encoding="unicode")

        rep_mixed = lint_cdxml(mixed_ok_xml, rules=["all"])
        self.assertEqual(rep_mixed.error_count, 0, rep_mixed.issues)
        self.assertEqual(rep_mixed.warning_count, 0, rep_mixed.issues)

        # 3. 在混合画布反应式区故意注入五价碳异常，必须准确检出 valence Error
        bad_root = ET.fromstring(extract_xml_header(mixed_ok_xml)[1])
        bad_page = bad_root.find("page")
        frag = ET.SubElement(bad_page, "fragment", {"id": "9500"})
        ET.SubElement(frag, "n", {"id": "9501", "p": "120.00 320.00"})
        for idx, (nx, ny) in enumerate(
            ((134.4, 320.0), (105.6, 320.0), (120.0, 305.6), (120.0, 334.4), (130.0, 330.0)),
            start=9502,
        ):
            ET.SubElement(frag, "n", {"id": str(idx), "p": f"{nx:.2f} {ny:.2f}"})
            ET.SubElement(frag, "b", {"id": str(idx + 20), "B": "9501", "E": str(idx), "Order": "1"})
        mixed_bad_xml = hdr + ET.tostring(bad_root, encoding="unicode")
        rep_bad = lint_cdxml(mixed_bad_xml, rules=["all"])
        valence_hits = [iss for iss in rep_bad.issues if iss.rule == "valence" and "9501" in iss.element_ids]
        self.assertTrue(valence_hits, f"expected valence error for pentavalent carbon #9501, got {rep_bad.issues}")

    def test_dim3_golden_auditor_and_line_text_zero_collision(self):
        for case_name, long_bi in (("standard", False), ("bilingual_wrapped", True)):
            with self.subTest(case=case_name):
                report = self._sample_report(long_bilingual=long_bi)
                cdxml = plan_stoichiometry_layout(report, style="ACS 1996").full_cdxml
                _assert_all_stoich_golden_and_lint(self, cdxml, style_name="ACS 1996", ctx=f"dim3_{case_name}")

    def test_dim4_panel_controller_20_step_undo_redo_and_failed_no_push(self):
        self.assertEqual(MAX_UNDO, 20)

        def _st_plan(scale: str, *, equiv: float = 2.0, purity: float = 100.0, yield_pct: float | None = None, rev: str = "", title: str = ""):
            inner: dict = {
                "mode": "stoichiometry",
                "scale": scale,
                "stoich_items": [
                    {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                    {"name": "K2CO3", "role": "base", "equiv": equiv, "purity": purity},
                    {"name": "Biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1", "role": "product"},
                ],
            }
            if yield_pct is not None:
                inner["expected_yield_pct"] = yield_pct
            if rev:
                inner["revision_of"] = rev
            if title:
                inner["title"] = title
            pl: dict = {"action": "annotate_properties", "annotate_properties": inner}
            if rev:
                pl["revision_of"] = rev
            return pl

        scripted: list[tuple[bool, str, dict]] = [
            (True, "Step-01 创建投料表", _st_plan("0.5 mmol", title="ST-01")),
            (True, "Step-02 放大到 1.0 mmol", _st_plan("1.0 mmol", rev="ir-1", title="ST-02")),
            (True, "Step-03 切换为 RSC", {"action": "format_style", "format_style": {"style": "RSC", "scope": "all"}}),
            (True, "Step-04 K2CO3 改 2.5 equiv", _st_plan("1.0 mmol", equiv=2.5, rev="ir-1", title="ST-04")),
            (True, "Step-05 切换为 Wiley", {"action": "format_style", "format_style": {"style": "Wiley", "scope": "all"}}),
            (True, "Step-06 K2CO3 纯度 95%", _st_plan("1.0 mmol", equiv=2.5, purity=95, rev="ir-1", title="ST-06")),
            # 故意失败 #1：越界纯度 120%
            (False, "失败请求：纯度 120%", _st_plan("1.0 mmol", purity=120)),
            (True, "Step-07 预期收率 85%", _st_plan("1.0 mmol", equiv=2.5, purity=95, yield_pct=85, rev="ir-1", title="ST-07")),
            (True, "Step-08 新建第二张表", _st_plan("2.0 mmol", title="ST-08")),
            (True, "Step-09 切换为 Nature", {"action": "format_style", "format_style": {"style": "Nature", "scope": "all"}}),
            (True, "Step-10 修订第二张表", _st_plan("2.5 mmol", equiv=3.0, rev="ir-2", title="ST-10")),
            (True, "Step-11 切回 ACS 1996", {"action": "format_style", "format_style": {"style": "ACS 1996", "scope": "all"}}),
            (True, "Step-12 修订第二张表收率 80%", _st_plan("2.5 mmol", equiv=3.0, yield_pct=80, rev="ir-2", title="ST-12")),
            (True, "Step-13 新建第三张表", _st_plan("5.0 mmol", title="ST-13")),
            # 故意失败 #2：未知样式
            (False, "失败请求：未知样式", {"action": "format_style", "format_style": {"style": "NoSuchJournal999", "scope": "all"}}),
            (True, "Step-14 修订第三张表", _st_plan("4.0 mmol", rev="ir-3", title="ST-14")),
            (True, "Step-15 切换为 RSC", {"action": "format_style", "format_style": {"style": "RSC", "scope": "all"}}),
            (True, "Step-16 K2CO3 改 1.5 equiv", _st_plan("4.0 mmol", equiv=1.5, rev="ir-3", title="ST-16")),
            (True, "Step-17 K2CO3 纯度 90%", _st_plan("4.0 mmol", equiv=1.5, purity=90, rev="ir-3", title="ST-17")),
            (True, "Step-18 切换为 Wiley", {"action": "format_style", "format_style": {"style": "Wiley", "scope": "all"}}),
            (True, "Step-19 预期收率 92%", _st_plan("4.0 mmol", equiv=1.5, purity=90, yield_pct=92, rev="ir-3", title="ST-19")),
            (True, "Step-20 最终修订 3.0 mmol", _st_plan("3.0 mmol", equiv=1.5, purity=90, yield_pct=92, rev="ir-3", title="ST-20")),
        ]
        self.assertEqual(sum(1 for ok, _, _ in scripted if ok), 20)
        self.assertEqual(sum(1 for ok, _, _ in scripted if not ok), 2)

        app = FakeApp()
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {
                        "api_key": "",
                        "api_base": "http://127.0.0.1:11434/v1",
                        "use_pubchem": False,
                        "confidential_mode": True,
                        "out_dir": td,
                    },
                    runner_factory=lambda cfg, emit: Runner(
                        cfg,
                        emit=emit,
                        port_factory=lambda: make_fake_port(app),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(scripted[0][2])},
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )

                snapshots: list[tuple[int, int, str]] = [(ctrl.memory.current_version, 0, "")]
                valid_done = 0
                while scripted:
                    expect_ok, prompt, _ = scripted[0]
                    ctrl.submit(prompt)
                    scripted.pop(0)
                    ctrl.pump()
                    self.assertIsNotNone(ctrl.last_result)
                    if expect_ok:
                        valid_done += 1
                        self.assertTrue(ctrl.last_result.ok, f"step {valid_done} ({prompt}) failed: {ctrl.last_result.summary}")
                        self.assertEqual(len(ctrl.undo_stack), valid_done)
                        snapshots.append((
                            ctrl.memory.current_version,
                            len(app.docs[0].groups),
                            app.docs[0]._export(),
                        ))
                    else:
                        self.assertFalse(ctrl.last_result.ok, f"expected failure for {prompt}")
                        self.assertEqual(len(ctrl.undo_stack), valid_done)
                        self.assertEqual(ctrl.memory.current_version, snapshots[-1][0])
                        self.assertEqual(len(app.docs[0].groups), snapshots[-1][1])
                        self.assertEqual(app.docs[0]._export(), snapshots[-1][2])

                self.assertEqual(valid_done, 20)
                self.assertEqual(len(ctrl.undo_stack), 20)

                for k in range(19, -1, -1):
                    ctrl.undo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"undo to step {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver, f"undo {k} memory version mismatch")
                    self.assertEqual(len(app.docs[0].groups), exp_groups, f"undo {k} group count mismatch")
                    if k > 0:
                        self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

                for k in range(1, 21):
                    ctrl.redo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"redo to step {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver, f"redo {k} memory version mismatch")
                    self.assertEqual(len(app.docs[0].groups), exp_groups, f"redo {k} group count mismatch")
                    self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

    def test_dim5_offline_filemode_fallback(self):
        plan = {
            "action": "annotate_properties",
            "annotate_properties": {
                "mode": "stoichiometry",
                "scale": "0.5 mmol",
                "stoich_items": [
                    {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                    {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
                ],
            },
        }
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for label, pf in (("NotAvailable", _no_port_not_available), ("LiveUnavailable", _no_port_live_unavailable)):
                    with self.subTest(err=label):
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=pf,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": copy.deepcopy(_p)},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run("生成投料当量表", "")
                        self.assertTrue(res.ok, f"{label}: {res.summary}")
                        self.assertEqual(res.mode, "file")
                        self.assertIs(res.report.meta.get("unrendered_draft"), True)
                        self.assertTrue(res.file and pathlib.Path(res.file).exists())
                        md_path = res.report.meta.get("markdown_path")
                        self.assertTrue(md_path and pathlib.Path(md_path).exists())
                        xml = pathlib.Path(res.file).read_text(encoding="utf-8")
                        self.assertIn(STOICH_TAG_NAME, xml)
                        _assert_all_stoich_golden_and_lint(self, xml, style_name="ACS 1996", ctx=f"dim5_{label}")

    def test_dim6_confidential_mode_zero_outbound(self):
        app = FakeApp()
        plan = {
            "action": "annotate_properties",
            "annotate_properties": {
                "mode": "stoichiometry",
                "scale": "0.5 mmol",
                "expected_yield_pct": 85,
                "stoich_items": [
                    {"name": "4-Bromoanisole", "smiles": "COc1ccc(Br)cc1", "role": "limiting"},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                    {"name": "Pd(OAc)2", "role": "catalyst", "mol_pct": 5},
                    {"name": "CuSO4·5H2O", "role": "additive", "mol_pct": 10},
                    {"name": "4-Methoxybiphenyl", "smiles": "COc1ccc(-c2ccccc2)cc1", "role": "product"},
                ],
            },
        }
        with confidential_scope(True), test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": True},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                )
                res = runner.run("保密模式下计算投料当量表", "")
                self.assertTrue(res.ok, res.summary)
                self.assertIn("4-Bromoanisole*", res.report.meta["markdown_table"])
                self.assertIn("CuSO4", res.report.meta["markdown_table"])
                xml = app.docs[0]._export()
                self.assertIn(STOICH_TAG_NAME, xml)
                _assert_all_stoich_golden_and_lint(self, xml, style_name="ACS 1996", ctx="dim6_confidential")

    def test_budget_and_tool_guard(self):
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        self.assertLessEqual(len(agent.SYSTEM), 6000)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars, 0.5 * full_chars)

        st_path = REPO_ROOT / "chemchat" / "stoichiometry.py"
        st_render_path = REPO_ROOT / "chemchat" / "stoichiometry_render.py"
        loc = len(st_path.read_text(encoding="utf-8").splitlines())
        loc_render = len(st_render_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 900, f"chemchat/stoichiometry.py LOC={loc} > 900")
        self.assertLessEqual(loc_render, 900, f"chemchat/stoichiometry_render.py LOC={loc_render} > 900")

        # Tool Guard 拦截边界验证
        bad_cases = [
            {"mode": "stoichiometry", "scale": "0.5 mmol", "stoich_items": [{"name": "PhBr", "role": "limiting", "purity": 120}]},
            {"mode": "stoichiometry", "scale": "0.5 mmol", "stoich_items": [{"name": "Et3N", "role": "base", "equiv": 2.0, "density": 0}]},
            {"mode": "stoichiometry", "stoich_items": [{"name": "PhBr", "role": "limiting"}]},
            {"mode": "stoichiometry", "scale": "0.5 mmol", "stoich_items": [{"name": "Bad", "smiles": "C(C)(C", "role": "limiting"}]},
        ]
        for bc in bad_cases:
            self.assertTrue(agent._find_tool_validation_errors("annotate_properties", bc), f"expected reject for {bc}")

        self.assertEqual(
            agent._find_tool_validation_errors(
                "annotate_properties",
                {"mode": "stoichiometry", "revision_of": "ir-1", "scale": "2.0 mmol"},
            ),
            [],
        )


class TestStoichiometryRound3ReviewFixes(unittest.TestCase):
    """第 3 轮评审 6 大闭环修复专项回归测试（ST-01~ST-06 全覆盖）。"""

    def test_decimal_round_half_up_mmol_3_sigfigs_and_ul_threshold(self):
        # 1. Decimal ROUND_HALF_UP（淘汰浮点银行家舍入）
        self.assertEqual(_round_half_up(0.625, 2), "0.63")
        self.assertEqual(_round_half_up(1.005, 2), "1.01")

        # 2. mmol 统一 3 位有效数字
        self.assertEqual(_fmt_mmol(0.005), "0.0050")
        self.assertEqual(_fmt_mmol(0.025), "0.025")
        self.assertEqual(_fmt_mmol(0.5), "0.500")
        self.assertEqual(_fmt_mmol(0.625), "0.625")
        self.assertEqual(_fmt_mmol(0.64846), "0.648")
        self.assertEqual(_fmt_mmol(0.6485), "0.649")
        self.assertEqual(_fmt_mmol(0.9727), "0.973")
        self.assertEqual(_fmt_mmol(1.2), "1.20")
        self.assertEqual(_fmt_mmol(12.54), "12.5")
        self.assertEqual(_fmt_mmol(125.4), "125")

        # 3. 小体积 < 1.0 mL 统一以 µL 输出
        self.assertEqual(_fmt_volume(0.0075), "7.5 \u00b5L")
        self.assertEqual(_fmt_volume(0.0639), "63.9 \u00b5L")
        self.assertEqual(_fmt_volume(0.1029), "103 \u00b5L")
        self.assertEqual(_fmt_volume(0.1147), "115 \u00b5L")
        self.assertEqual(_fmt_volume(0.440), "440 \u00b5L")
        self.assertEqual(_fmt_volume(5.0), "5.00 mL")

    def test_zh_locale_full_localization_cjk_parens_prime_and_italics(self):
        ir = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "expected_yield_pct": 92,
            "locale": "auto",
            "stoich_items": [
                {"name": "4'-溴苯乙酮", "smiles": "CC(=O)c1ccc(Br)cc1", "role": "limiting", "purity": 98},
                {"name": "2',6'-二甲基苯硼酸", "smiles": "Cc1cccc(C)c1B(O)O", "role": "reactant", "equiv": 1.2},
                {"name": "四（三苯基膦）钯", "mol_pct": 3},
                {"name": "碳酸铯", "equiv": 2.0},
                {"name": "n-BuLi", "equiv": 1.1, "density": 1.494},
                {"name": "产物联苯", "smiles": "CC(=O)c1ccc(-c2c(C)cccc2C)cc1", "role": "product"},
            ],
            "use_selection": False,
        })
        rep = compute_stoichiometry(ir)
        self.assertEqual(rep.locale, "zh")

        # Markdown 全量中文化 + 角分符 + 自动 Role 细分
        md = rep.markdown_table
        self.assertIn("| 物料名称 | 角色 | MW (g/mol) | 当量 | mmol | 质量 | 体积 | 备注 |", md)
        self.assertIn("主底物", md)
        self.assertIn("催化剂", md)
        self.assertIn("碱", md)
        self.assertIn("产物", md)
        self.assertIn("98% 纯度", md)
        self.assertIn("预期 (92%):", md)
        self.assertIn("*限制性反应物（主底物）。", md)
        self.assertIn("4\u2032-溴苯乙酮*", md)
        self.assertIn("2\u2032,6\u2032-二甲基苯硼酸", md)

        # CDXML 校验：全中文表头/角色/脚注、四(三苯基膦)钯无多余空格、n-BuLi 与 d= 斜体、零重叠零误报
        cdxml = plan_stoichiometry_layout(rep, style="ACS 1996").full_cdxml
        _assert_all_stoich_golden_and_lint(self, cdxml, style_name="ACS 1996", ctx="zh_full_loc")
        plain = _plain_text(cdxml)
        self.assertIn("投料当量表", plain)
        self.assertIn("物料名称", plain)
        self.assertIn("MW (g/mol)", plain)
        self.assertIn("四(三苯基膦)钯", plain)
        self.assertNotIn("四 (三苯基膦)钯", plain)
        self.assertIn("4\u2032-溴苯乙酮*", plain)
        self.assertIn("限制性反应物（主底物）", plain)

        root = _parse_body(cdxml)
        # 验证 n-BuLi 的 'n' 为斜体 (face=2)
        nbuli_t = next(t for t in root.iter("t") if "BuLi" in "".join(t.itertext()))
        self.assertTrue(
            any(s.text == "n" and (int(s.get("face") or "0") & 2) for s in nbuli_t.findall("s")),
            f"expected italic 'n' in n-BuLi, got {[(s.text, s.get('face')) for s in nbuli_t.findall('s')]}",
        )
        # 验证 Notes 中 'd = 1.494 g/mL' 的 'd' 为斜体 (face=2)
        dens_t = next(t for t in root.iter("t") if "1.494 g/mL" in "".join(t.itertext()))
        self.assertTrue(
            any(s.text == "d" and (int(s.get("face") or "0") & 2) for s in dens_t.findall("s")),
            f"expected italic 'd' in density note, got {[(s.text, s.get('face')) for s in dens_t.findall('s')]}",
        )

    def test_auto_role_classification_and_mw_unit_header(self):
        ir = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "Cs2CO3", "equiv": 2.0},
                {"name": "Et3N", "smiles": "CCN(CC)CC", "equiv": 1.5, "density": 0.726},
                {"name": "Pd(PPh3)4", "mol_pct": 3},
                {"name": "TFA", "equiv": 1.0},
                {"name": "THF", "volume_ml": 5.0},
            ],
            "use_selection": False,
        })
        rep = compute_stoichiometry(ir)
        by_name = {r.name: r for r in rep.rows}
        self.assertEqual(by_name["Cs2CO3"].role, "base")
        self.assertEqual(by_name["Cs2CO3"].role_display, "Base")
        self.assertEqual(by_name["Et3N"].role, "base")
        self.assertEqual(by_name["Pd(PPh3)4"].role, "catalyst")
        self.assertEqual(by_name["Pd(PPh3)4"].role_display, "Catalyst")
        self.assertEqual(by_name["TFA"].role, "acid")
        self.assertEqual(by_name["THF"].role, "solvent")

        cdxml = plan_stoichiometry_layout(rep, style="ACS 1996").full_cdxml
        self.assertIn("MW (g/mol)", _plain_text(cdxml))
        _assert_all_stoich_golden_and_lint(self, cdxml, style_name="ACS 1996", ctx="auto_role_mw_hdr")

    def test_st06_arrow_condition_sync_and_single_step_undo_rollback(self):
        from chemchat.compounds import Compound
        from chemchat.prepare import prepare_units
        from chemchat.reactions import ReactionScheme, plan_reaction_layout

        r1 = Compound(query="4-Bromobenzaldehyde", display="4-Bromobenzaldehyde", smiles="O=Cc1ccc(Br)cc1")
        r2 = Compound(query="Phenylboronic acid", display="Phenylboronic acid", smiles="OB(O)c1ccccc1")
        p1 = Compound(query="4-Phenylbenzaldehyde", display="4-Phenylbenzaldehyde", smiles="O=Cc1ccc(-c2ccccc2)cc1")
        units, _ = prepare_units([p1, r1, r2])
        sch = ReactionScheme(
            reactants=[units[1], units[2]],
            products=[units[0]],
            reagents_above=["Pd(OAc)2 (5 mol%), K2CO3 (2.0 equiv)"],
            conditions_below=["EtOH/H2O, 80 °C, 4 h"],
        )
        _, rxn_xml, _ = plan_reaction_layout(sch, page_w=540.0, style="ACS 1996")

        # 1. 纯函数级 sync 验证
        ir_2pct = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "4-Bromobenzaldehyde", "smiles": "O=Cc1ccc(Br)cc1", "role": "limiting"},
                {"name": "Pd(OAc)2", "mol_pct": 2},
                {"name": "K2CO3", "equiv": 3.0},
            ],
            "use_selection": False,
        })
        rep_2pct = compute_stoichiometry(ir_2pct)
        synced_xml, n_upd = sync_reaction_conditions_with_stoichiometry(rxn_xml, rep_2pct)
        self.assertEqual(n_upd, 2)
        self.assertIn("2 mol%", _plain_text(synced_xml))
        self.assertNotIn("5 mol%", _plain_text(synced_xml))
        self.assertIn("3.0 equiv", _plain_text(synced_xml))

        # 2. PanelController 端到端：反应式 + 初始投料表(5 mol%) -> revision_of 改 2 mol% -> 同步箭头 & 记忆 -> 单步 Undo 双回滚
        app = FakeApp(preload_cdxml=rxn_xml)
        plans = [
            {
                "action": "annotate_properties",
                "annotate_properties": {
                    "mode": "stoichiometry",
                    "scale": "0.5 mmol",
                    "stoich_items": [
                        {"name": "4-Bromobenzaldehyde", "smiles": "O=Cc1ccc(Br)cc1", "role": "limiting"},
                        {"name": "Phenylboronic acid", "smiles": "OB(O)c1ccccc1", "role": "reactant", "equiv": 1.2},
                        {"name": "Pd(OAc)2", "mol_pct": 5},
                        {"name": "K2CO3", "equiv": 2.0},
                        {"name": "4-Phenylbenzaldehyde", "smiles": "O=Cc1ccc(-c2ccccc2)cc1", "role": "product"},
                    ],
                },
            },
            {
                "action": "annotate_properties",
                "revision_of": "ir-2",
                "annotate_properties": {
                    "mode": "stoichiometry",
                    "revision_of": "ir-2",
                    "stoich_items": [
                        {"name": "Pd(OAc)2", "mol_pct": 2},
                    ],
                },
            },
        ]
        queue = [copy.deepcopy(pl) for pl in plans]
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {
                        "api_key": "",
                        "api_base": "http://127.0.0.1:11434/v1",
                        "use_pubchem": False,
                        "confidential_mode": True,
                        "out_dir": td,
                    },
                    runner_factory=lambda cfg, emit: Runner(
                        cfg,
                        emit=emit,
                        port_factory=lambda: make_fake_port(app),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": queue.pop(0)},
                        session_memory=ctrl.memory,
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                # 预置最近 reaction 快照
                ctrl.memory.record_snapshot(
                    IRSnapshot(
                        uid="ir-1",
                        kind="reaction",
                        ir_dict={
                            "steps": [{
                                "reactants": [{"name": "4-Bromobenzaldehyde", "smiles": "O=Cc1ccc(Br)cc1"}],
                                "products": [{"name": "4-Phenylbenzaldehyde", "smiles": "O=Cc1ccc(-c2ccccc2)cc1"}],
                                "reagents_above": ["Pd(OAc)2 (5 mol%), K2CO3 (2.0 equiv)"],
                                "conditions_below": ["EtOH/H2O, 80 °C, 4 h"],
                            }]
                        },
                    ),
                    commit=True,
                )

                ctrl.submit("生成 0.5 mmol 投料表")
                ctrl.pump()
                self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
                self.assertIn("5 mol%", _plain_text(app.docs[0]._export()))

                # 修订 Pd(OAc)2 -> 2 mol%：同步更新箭头与投料表及 reaction 快照
                ctrl.submit("把 Pd(OAc)2 改为 2 mol%")
                ctrl.pump()
                self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
                after_rev = app.docs[0]._export()
                self.assertIn("2 mol%", _plain_text(after_rev))
                self.assertNotIn("5 mol%", _plain_text(after_rev))
                self.assertEqual(ctrl.last_result.report.meta.get("conditions_synced"), 1)
                rxn_sn = ctrl.memory.get_latest_snapshot("reaction")
                self.assertIn("2 mol%", rxn_sn.ir_dict["steps"][0]["reagents_above"][0])

                # 单步 Undo 必须同时回滚反应箭头 (2 mol% -> 5 mol%)、投料表及 reaction 记忆快照
                ctrl.undo(1)
                ctrl.pump()
                self.assertTrue(ctrl.last_result.ok)
                after_undo = app.docs[0]._export()
                self.assertIn("5 mol%", _plain_text(after_undo))
                self.assertNotIn("2 mol%", _plain_text(after_undo))
                rxn_sn_undo = ctrl.memory.get_latest_snapshot("reaction")
                self.assertIn("5 mol%", rxn_sn_undo.ir_dict["steps"][0]["reagents_above"][0])

    def test_st05_wiley_mixed_canvas_alignment_no_orphan_wrap_and_arrow_clearance(self):
        from chemchat.compounds import Compound
        from chemchat.memory import append_ir_block_to_cdxml
        from chemchat.prepare import prepare_units
        from chemchat.reactions import ReactionScheme, plan_reaction_layout
        from chemchat.style_apply import _live_container_bbox, _measured_text_rect, element_bbox
        from chemchat.styles import get_style

        r1 = Compound(query="4-Bromobenzaldehyde", display="4-Bromobenzaldehyde", smiles="O=Cc1ccc(Br)cc1")
        r2 = Compound(query="Phenylboronic acid", display="Phenylboronic acid", smiles="OB(O)c1ccccc1")
        p1 = Compound(query="4-Phenylbenzaldehyde", display="4-Phenylbenzaldehyde", smiles="O=Cc1ccc(-c2ccccc2)cc1")
        units, _ = prepare_units([p1, r1, r2])
        sch = ReactionScheme(
            reactants=[units[1], units[2]],
            products=[units[0]],
            reagents_above=["Pd(OAc)2 (5 mol%), K2CO3 (2.0 equiv)"],
            conditions_below=["EtOH/H2O, 80 °C, 4 h"],
        )
        _, rxn_xml, rxn_rect = plan_reaction_layout(sch, page_w=540.0, style="ACS 1996")
        # 模拟 ChemDraw 导出窄 WordWrapWidth="106.00" 导致 12pt Wiley 下 '4-' 孤立断行
        rxn_root = _parse_body(rxn_xml)
        for t in rxn_root.iter("t"):
            if "".join(t.itertext()).strip() == "4-Phenylbenzaldehyde":
                t.set("WordWrapWidth", "106.00")
        hdr = extract_xml_header(rxn_xml)[0]
        rxn_xml_tight = hdr + ET.tostring(rxn_root, encoding="unicode")

        st_ir = StoichiometryIR.from_dict({
            "scale": "0.5 mmol",
            "stoich_items": [
                {"name": "4-Bromobenzaldehyde", "smiles": "O=Cc1ccc(Br)cc1", "role": "limiting"},
                {"name": "Phenylboronic acid", "smiles": "OB(O)c1ccccc1", "role": "reactant", "equiv": 1.2},
                {"name": "Pd(OAc)2", "mol_pct": 5},
                {"name": "K2CO3", "equiv": 2.0},
                {"name": "4-Phenylbenzaldehyde", "smiles": "O=Cc1ccc(-c2ccccc2)cc1", "role": "product"},
            ],
            "use_selection": False,
        })
        st_rep = compute_stoichiometry(st_ir)
        st_layout = plan_stoichiometry_layout(st_rep, origin_y=rxn_rect.bottom + 28.0, style="ACS 1996")
        mixed = append_ir_block_to_cdxml(
            rxn_xml_tight, st_layout.full_cdxml, target_top=rxn_rect.bottom + 28.0, target_cx=270.0, page_w=540.0, page_h=720.0
        ).cdxml

        wiley_xml = apply_style_to_cdxml(mixed, "Wiley", scope="all").cdxml
        wroot = _parse_body(wiley_xml)
        fmap = {str(f.get("id")): str(f.get("name")) for f in wroot.findall("./fonttable/font")}
        wpreset = get_style("Wiley")
        page = wroot.find("page")
        self.assertEqual(page.get("WidthPages"), "1")

        stoich_grp = next(g for g in page.findall("group") if any(ot.get("Name") == STOICH_TAG_NAME for ot in g.findall("objecttag")))
        scheme_grp = next(g for g in page.findall("group") if g is not stoich_grp)
        sc_bb = _live_container_bbox(scheme_grp, fmap, wpreset)
        st_bb = _live_container_bbox(stoich_grp, fmap, wpreset)

        # 1. 宽度锁死：scheme_width <= table_width <= 504 pt 且左缘 >= 36 pt
        self.assertLessEqual(sc_bb.width, st_bb.width + 0.5)
        self.assertLessEqual(st_bb.width, 504.0)
        self.assertGreaterEqual(sc_bb.left, 35.9)
        self.assertGreaterEqual(st_bb.left, 35.9)

        # 2. 4-Phenylbenzaldehyde WordWrapWidth 已扩容避免 '4-' 孤立断行
        p_cap = next(t for t in scheme_grp.findall("t") if "".join(t.itertext()).strip() == "4-Phenylbenzaldehyde")
        p_rect = _measured_text_rect(p_cap, fmap, wpreset.caption_font, wpreset.caption_size)
        self.assertGreaterEqual(float(p_cap.get("WordWrapWidth")), p_rect.width + 15.0)

        # 3. 反应条件文本严格落在拉长后的反应箭头范围内
        ar_bb = element_bbox(scheme_grp.find("arrow"))
        cond_t = next(t for t in scheme_grp.findall("t") if "80" in "".join(t.itertext()))
        cond_rect = _measured_text_rect(cond_t, fmap, wpreset.caption_font, wpreset.condition_size)
        self.assertGreaterEqual(cond_rect.left, ar_bb.left + 2.0)
        self.assertLessEqual(cond_rect.right, ar_bb.right - 2.0)

        # 4. 左侧两反应物底标净空 >= 10.0 pt
        c1 = _measured_text_rect(
            next(t for t in scheme_grp.findall("t") if "".join(t.itertext()).strip() == "4-Bromobenzaldehyde"),
            fmap, wpreset.caption_font, wpreset.caption_size,
        )
        c2 = _measured_text_rect(
            next(t for t in scheme_grp.findall("t") if "".join(t.itertext()).strip() == "Phenylboronic acid"),
            fmap, wpreset.caption_font, wpreset.caption_size,
        )
        self.assertGreaterEqual(c2.left - c1.right, 10.0)

        # 5. 全量 golden_auditor + 标准 10 项 lint 校验（排除有机交叉偶联天然省略无机副产物的 step_balance）
        from chemchat.ir import DEFAULT_LINT_RULES

        _assert_all_stoich_golden_and_lint(
            self, wiley_xml, style_name="Wiley", ctx="st05_wiley_mixed", lint_rules=list(DEFAULT_LINT_RULES)
        )

    def test_st01_aldehyde_mcs_orientation_consistent_between_reactant_and_product(self):
        import math
        from chemchat.compounds import Compound
        from chemchat.prepare import prepare_units

        r1 = Compound(query="4-Bromobenzaldehyde", smiles="O=Cc1ccc(Br)cc1")
        r2 = Compound(query="Phenylboronic acid", smiles="OB(O)c1ccccc1")
        p1 = Compound(query="4-Phenylbenzaldehyde", smiles="O=Cc1ccc(-c2ccccc2)cc1")
        units, errs = prepare_units([p1, r1, r2])
        self.assertEqual(errs, [])

        def _co_unit_vec(mol):
            for b in mol.bonds:
                if b.order == 2:
                    a1, a2 = mol.atoms[b.a], mol.atoms[b.b]
                    if {a1.z, a2.z} == {6, 8}:
                        c_at, o_at = (a1, a2) if a1.z == 6 else (a2, a1)
                        dx, dy = o_at.x - c_at.x, o_at.y - c_at.y
                        ln = math.hypot(dx, dy)
                        return (dx / ln, dy / ln)
            raise AssertionError("C=O bond not found")

        v_prod = _co_unit_vec(units[0].mol)
        v_react = _co_unit_vec(units[1].mol)
        dot = v_prod[0] * v_react[0] + v_prod[1] * v_react[1]
        self.assertGreater(dot, 0.99, f"aldehyde C=O flipped: prod={v_prod}, react={v_react}, dot={dot:.3f}")


if __name__ == "__main__":
    unittest.main()

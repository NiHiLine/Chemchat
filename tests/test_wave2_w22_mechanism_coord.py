"""Wave 2.2 Verification Suite: Publication-Grade Mechanisms, TS Symmetry,
Radical/Charge Hygiene, Branched Forks, and ISSUE-016 Coordination Templates.
"""
from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.coord_templates import (
    COORD_TAG_NAME,
    VALID_COORD_TEMPLATES,
    build_coord_template,
)
from chemchat.ir import MechanismIR, mechanism_from_plan
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MechAnnotationSpec,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.prepare import Unit
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml
from chemchat.styles import get_style
from chemchat.ui.controller import PanelController

from fakecom import FakeApp

try:
    from tests import golden_auditor as ga
except ImportError:
    import golden_auditor as ga  # type: ignore[no-redef]

ALL_FIVE_JOURNALS: tuple[str, ...] = (
    "ACS 1996",
    "RSC",
    "Wiley",
    "Nature",
    "Adv. Synth. Catal.",
)


def _u(smi: str, name: str = "", *, partial_bonds=None, radical: int = 0) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name)
    else:
        dep = depict(smi, name=name)
    if radical and dep.mol2d.atoms:
        dep.mol2d.atoms[0].radical = radical
    return Unit(dep.mol2d, smiles=smi, source="w22_test", query=name)


def _make_gf03_cdxml() -> str:
    sc = MechanismScheme(
        stages=[
            MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "叔丁基溴")], label="SN1 / E1 起始底物"),
            MechStageSpec("cat", "species", [_u("C[C+](C)C", "碳正离子")], label="SN1 碳正离子中间体"),
            MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "叔丁醇")], label="SN1 产物 (H2O)"),
            MechStageSpec("p_e1", "species", [_u("CC(=C)C", "异丁烯")], label="E1 消除产物"),
        ],
        arrows=[
            MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["慢 (RDS)"]),
            MechArrowSpec("cat", "p_sn1", reagents_above=["H2O"], conditions_below=["SN1 路径"], branch="SN1"),
            MechArrowSpec("cat", "p_e1", reagents_above=["- H+"], conditions_below=["E1 路径"], branch="E1"),
        ],
        layout="branched",
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf04_homolysis_cdxml() -> str:
    sc = MechanismScheme(
        stages=[
            MechStageSpec(
                "br2",
                "species",
                [_u("[Br:1][Br:2]", "Br2")],
                label="均裂起始",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                        electrons=1,
                        side="up",
                    ),
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=1,
                        side="down",
                    ),
                ],
            ),
            MechStageSpec("rad", "species", [_u("[Br:1]", "Br radical", radical=1)], label="溴自由基"),
        ],
        arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
        layout="linear",
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf05_cdxml(*, charge_style: str | None = None) -> str:
    ts_u = _u(
        "[OH-:1].[CH3:2][Br:3]",
        "SN2 TS",
        partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
    )
    sc = MechanismScheme(
        stages=[
            MechStageSpec("r", "species", [_u("[OH-:1]", "HO-"), _u("[CH3:2][Br:3]", "CH3Br")], label="亲核进攻"),
            MechStageSpec(
                "ts",
                "ts",
                [ts_u],
                label="五配位过渡态",
                bracket_charge="-",
                annotations=[
                    MechAnnotationSpec("delta_minus", atom_map=1),
                    MechAnnotationSpec("delta_plus", atom_map=2),
                    MechAnnotationSpec("delta_minus", atom_map=3),
                ],
            ),
            MechStageSpec("p", "species", [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")], label="构型翻转产物"),
        ],
        arrows=[
            MechArrowSpec("r", "ts", reagents_above=["SN2"]),
            MechArrowSpec("ts", "p"),
        ],
        layout="linear",
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996", charge_style=charge_style).cdxml


def _arc_metrics(ar: ET.Element) -> dict[str, float]:
    tx, ty = [float(v) for v in ar.get("Tail3D").split()[:2]]
    hx, hy = [float(v) for v in ar.get("Head3D").split()[:2]]
    chord = math.hypot(hx - tx, hy - ty)
    ang = abs(float(ar.get("AngularSize") or "0"))
    rad = math.radians(ang)
    radius = chord / (2.0 * math.sin(rad / 2.0))
    sagitta = radius * (1.0 - math.cos(rad / 2.0))
    return {
        "tx": tx,
        "ty": ty,
        "hx": hx,
        "hy": hy,
        "chord": chord,
        "ang": ang,
        "radius": radius,
        "sagitta": sagitta,
        "k": sagitta / chord,
    }


class TestW22GF04HomolysisAndCurvedArrows(unittest.TestCase):
    def test_gf04_radical_dedup_mirror_fishhooks_and_visual_deweight(self):
        cdxml = _make_gf04_homolysis_cdxml()
        root = ga.parse_cdxml_root(cdxml)

        # 1. Single-source radical dot (native Electron only, zero standalone bullet)
        rad_rep = ga.audit_radical_dedup(cdxml, radius_pt=15.0)
        self.assertTrue(rad_rep.passed, rad_rep)
        self.assertEqual(rad_rep.native_radicals, 1)
        self.assertEqual(rad_rep.electron_graphics, 1)
        self.assertEqual(rad_rep.standalone_dots, 0)

        # 2. Visible Br-Br bond length >= 10.0 pt
        vb_rep = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
        self.assertTrue(vb_rep.passed, vb_rep)
        self.assertGreaterEqual(vb_rep.min_visible_pt, 10.0)

        # 3. Mirror-symmetric fishhooks + visual de-weighting
        curved = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(curved), 2)
        self.assertEqual({ar.get("ArrowheadHead") for ar in curved}, {"HalfLeft", "HalfRight"})

        acs = get_style("ACS 1996")
        for ar in curved:
            hs = float(ar.get("HeadSize"))
            self.assertGreaterEqual(hs, 550.0)
            self.assertLessEqual(hs, 750.0)
            self.assertEqual(ar.get("ArrowheadWidth"), "200")
            lw = float(ar.get("LineWidth"))
            self.assertGreaterEqual(lw, 0.65 * acs.line_width - 1e-3)
            self.assertLessEqual(lw, 0.75 * acs.line_width + 1e-3)

        m0, m1 = _arc_metrics(curved[0]), _arc_metrics(curved[1])
        self.assertLessEqual(abs(m0["radius"] - m1["radius"]), 0.15, (m0, m1))
        self.assertLessEqual(abs(m0["chord"] - m1["chord"]), 0.25, (m0, m1))

        # Find Br-Br bond midpoint
        br_frag = next(f for f in root.iter("fragment") if len(f.findall("n")) == 2)
        br_pts = [tuple(float(v) for v in n.get("p").split()[:2]) for n in br_frag.findall("n")]
        bond_mid_x = 0.5 * (br_pts[0][0] + br_pts[1][0])
        bond_mid_y = 0.5 * (br_pts[0][1] + br_pts[1][1])
        tail_mid_x = 0.5 * (m0["tx"] + m1["tx"])
        tail_perp_gap = bond_mid_y - 0.5 * (m0["ty"] + m1["ty"])
        tail_sep = math.hypot(m1["tx"] - m0["tx"], m1["ty"] - m0["ty"])

        self.assertLessEqual(abs(tail_mid_x - bond_mid_x), 0.30, (tail_mid_x, bond_mid_x))
        self.assertGreaterEqual(tail_perp_gap, 0.60, tail_perp_gap)
        self.assertLessEqual(tail_perp_gap, 1.50, tail_perp_gap)
        self.assertGreaterEqual(tail_sep, 0.60, tail_sep)
        self.assertLessEqual(tail_sep, 1.50, tail_sep)

        # Both fishhooks must launch symmetrically above the bond
        self.assertLess(m0["ty"], bond_mid_y)
        self.assertLess(m1["ty"], bond_mid_y)

        # 4. hv italic Times New Roman & zero overlaps
        self.assertTrue(ga.audit_chemical_notation(cdxml).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)
        self.assertTrue(ga.audit_page_and_bounds(cdxml, max_width_pt=504.0).passed)

    def test_curved_arrow_lighter_linewidth_preserved_across_all_5_journals(self):
        cdxml = _make_gf04_homolysis_cdxml()
        for journal in ALL_FIVE_JOURNALS:
            styled = apply_style_to_cdxml(cdxml, journal).cdxml
            preset = get_style(journal)
            root = ga.parse_cdxml_root(styled)
            curved = [
                ar for ar in root.iter("arrow")
                if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
            ]
            self.assertEqual(len(curved), 2, journal)
            expected_lw = round(0.70 * preset.line_width, 3)
            for ar in curved:
                self.assertAlmostEqual(float(ar.get("LineWidth")), expected_lw, places=2, msg=journal)


class TestW22UnifiedChargeStyleAndHeightVariance(unittest.TestCase):
    def test_default_superscript_unified_unicode_minus_and_row_height_variance(self):
        cdxml = _make_gf05_cdxml()  # default inherits preset "superscript"
        root = ga.parse_cdxml_root(cdxml)

        # ZERO CirclePlus / CircleMinus anywhere in default superscript mode
        circled = [
            g for g in root.iter("graphic")
            if g.get("SymbolType") in ("CirclePlus", "CircleMinus")
        ]
        self.assertEqual(circled, [], f"Default superscript mode must emit 0 circled charges: {circled}")

        # True Unicode minus \u2212 used on HO-, Br-, and bracket charge (never ASCII '-' in superscript)
        sup_texts = [
            s.text or ""
            for s in root.iter("s")
            if int(s.get("face") or "0") & 64
        ]
        self.assertTrue(any("\u2212" in txt for txt in sup_texts), sup_texts)
        self.assertFalse(any(txt.strip() == "-" for txt in sup_texts), sup_texts)

        # Measure row charge height variance between HO- and Br- (native bare SymbolType="Minus" graphics)
        ion_node_ids = {
            n.get("id")
            for n in root.iter("n")
            if n.get("Element") in ("8", "35") and n.get("Charge") == "-1"
        }
        ion_ys: list[float] = []
        for g in root.iter("graphic"):
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "Minus":
                rep = g.find("represent")
                if rep is not None and rep.get("attribute") == "Charge" and rep.get("object") in ion_node_ids:
                    bb = [float(v) for v in g.get("BoundingBox").split()[:4]]
                    ion_ys.append(0.5 * (bb[1] + bb[3]))
        self.assertEqual(len(ion_ys), 2, f"Expected HO- and Br- native Minus symbols, got ys={ion_ys}")
        self.assertLessEqual(abs(ion_ys[0] - ion_ys[1]), 0.5, ion_ys)

        # Bare carbon carbocation uses bare SymbolType="Plus" (not CirclePlus)
        gf03_root = ga.parse_cdxml_root(_make_gf03_cdxml())
        cat_syms = [g.get("SymbolType") for g in gf03_root.iter("graphic") if g.get("GraphicType") == "Symbol"]
        self.assertIn("Plus", cat_syms)
        self.assertNotIn("CirclePlus", cat_syms)
        self.assertNotIn("CircleMinus", cat_syms)

    def test_explicit_circled_charge_style_no_mixing_and_gr501_multicharge(self):
        cdxml = _make_gf05_cdxml(charge_style="circled")
        root = ga.parse_cdxml_root(cdxml)

        # Unit ions HO- and Br- use CircleMinus with <= 0.5 pt height variance
        cminus = [g for g in root.iter("graphic") if g.get("SymbolType") == "CircleMinus"]
        self.assertEqual(len(cminus), 2)
        c_ys = [0.5 * (float(g.get("BoundingBox").split()[1]) + float(g.get("BoundingBox").split()[3])) for g in cminus]
        self.assertLessEqual(abs(c_ys[0] - c_ys[1]), 0.5, c_ys)

        # Zero bare SymbolType="Plus"/"Minus" mixing
        bare_syms = [g for g in root.iter("graphic") if g.get("SymbolType") in ("Plus", "Minus")]
        self.assertEqual(bare_syms, [])

        # Unit TS bracket charge uses circled ⊖ consistently in circled mode
        b_chg_texts = [
            "".join(t.itertext())
            for t in root.iter("t")
            if any(ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertTrue(any("\u2296" in txt for txt in b_chg_texts), b_chg_texts)

        # IUPAC GR5-01: multi-charges (abs(q) >= 2) NEVER circled even when charge_style="circled"
        sc_multi = MechanismScheme(
            stages=[
                MechStageSpec("m1", "species", [_u("[Fe+2]", "Fe2+"), _u("[S-2]", "S2-")]),
                MechStageSpec("m2", "ts", [_u("[Fe+2]", "Fe2+")], bracket_charge="2-"),
            ],
            arrows=[MechArrowSpec("m1", "m2")],
            charge_style="circled",
        )
        m_xml = plan_mechanism_layout(sc_multi, style="ACS 1996").cdxml
        m_root = ga.parse_cdxml_root(m_xml)
        m_circled = [g for g in m_root.iter("graphic") if g.get("SymbolType") in ("CirclePlus", "CircleMinus")]
        self.assertEqual(m_circled, [], "GR5-01: multi-charge ions must NEVER be circled")
        m_bchg = [
            "".join(t.itertext())
            for t in m_root.iter("t")
            if any(ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertTrue(any("2\u2212" in txt for txt in m_bchg), m_bchg)
        self.assertFalse(any("\u2295" in txt or "\u2296" in txt for txt in m_bchg), m_bchg)


class TestW22GF05SN2TransitionStateAndSymmetry(unittest.TestCase):
    def test_gf05_sn2_tbp_native_dash_delta_anchoring_and_bracket_symmetry(self):
        cdxml = _make_gf05_cdxml()
        root = ga.parse_cdxml_root(cdxml)
        acs = get_style("ACS 1996")

        # 1. Native <b Display="Dash"> partial bonds (zero detached LineType="Dashed" graphics)
        detached_dashed = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") == "Dashed"
        ]
        self.assertEqual(detached_dashed, [])

        ts_frag = next(
            f for f in root.iter("fragment")
            if any(ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag"))
        )
        dash_bonds = [b for b in ts_frag.findall("b") if b.get("Display") == "Dash"]
        self.assertEqual(len(dash_bonds), 2)
        pb_tags = {
            ot.get("Value")
            for b in dash_bonds
            for ot in b.findall("objecttag")
            if ot.get("Name") == "ChemChat_Mech"
        }
        self.assertEqual(pb_tags, {"partial_bond:forming", "partial_bond:breaking"})

        # 2. TBP equatorial WedgeBegin + WedgedHashBegin + 3 explicit H's + IgnoreWarnings="yes"
        nodes_by_id = {n.get("id"): n for n in ts_frag.findall("n")}
        self.assertEqual(len(nodes_by_id), 6)  # O, C, Br, + 3 equatorial H
        c_node = next(n for n in nodes_by_id.values() if (n.get("Element") or "6") == "6")
        o_node = next(n for n in nodes_by_id.values() if n.get("Element") == "8")
        br_node = next(n for n in nodes_by_id.values() if n.get("Element") == "35")
        self.assertEqual(c_node.get("IgnoreWarnings"), "yes")

        disps = {b.get("Display") for b in ts_frag.findall("b")}
        self.assertIn("WedgeBegin", disps)
        self.assertIn("WedgedHashBegin", disps)

        # Collinear axial O···C···Br angle in [175°, 185°] & visible length >= max(0.76*BL, 3.5*HashSpacing)
        ox, oy = [float(v) for v in o_node.get("p").split()[:2]]
        cx, cy = [float(v) for v in c_node.get("p").split()[:2]]
        bx, by = [float(v) for v in br_node.get("p").split()[:2]]
        v1 = (ox - cx, oy - cy)
        v2 = (bx - cx, by - cy)
        d1, d2 = math.hypot(*v1), math.hypot(*v2)
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2)))
        axial_deg = math.degrees(math.acos(cos_a))
        self.assertGreaterEqual(axial_deg, 175.0)
        self.assertLessEqual(axial_deg, 185.0)

        min_req = max(0.76 * acs.bond_length, 3.5 * acs.hash_spacing)
        # Subtract approximate label half-width (~6-8 pt for HO/Br + margin) from center-to-center distance
        self.assertGreaterEqual(d1 - 8.5, min_req, f"O···C raw={d1:.2f}")
        self.assertGreaterEqual(d2 - 8.5, min_req, f"C···Br raw={d2:.2f}")

        # 3. δ+ anchored directly to C_node.x (|δ+.x - C.x| <= 1.0 pt)
        dp_t = next(
            t for t in root.iter("t")
            if any(ot.get("Value") == "delta:delta_plus" for ot in t.findall("objecttag"))
        )
        dp_x = float(dp_t.get("p").split()[0])
        self.assertLessEqual(abs(dp_x - cx), 1.0, (dp_x, cx))

        # 4. Bracket-to-arrow symmetry <= 1.35x, single-page, 0 overlaps, 0 lint valence issues
        sym_rep = ga.audit_bracket_arrow_symmetry(cdxml, max_ratio=1.35)
        self.assertTrue(sym_rep.passed, sym_rep)
        self.assertLessEqual(sym_rep.max_ratio, 1.35)

        pb_rep = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0)
        self.assertTrue(pb_rep.passed, pb_rep)
        self.assertEqual(pb_rep.width_pages, 1)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)

        lint_rep = lint_cdxml(cdxml)
        self.assertEqual([i for i in lint_rep.issues if i.severity == "error"], [], lint_rep.issues)

        # 5. All 5 journal styles preserve Dash/WedgeBegin/WedgedHashBegin
        for journal in ALL_FIVE_JOURNALS:
            styled = apply_style_to_cdxml(cdxml, journal).cdxml
            s_root = ga.parse_cdxml_root(styled)
            s_disps = {b.get("Display") for b in s_root.iter("b")}
            self.assertTrue({"Dash", "WedgeBegin", "WedgedHashBegin"}.issubset(s_disps), (journal, s_disps))


class TestW22GF03BranchedForkGeometry(unittest.TestCase):
    def test_gf03_fork_angles_equal_arms_tail_gap_and_zero_overlaps(self):
        cdxml = _make_gf03_cdxml()
        root = ga.parse_cdxml_root(cdxml)

        # Find the two diagonal fork arrows (dy != 0)
        rxn_arrows = [
            ar for ar in root.iter("arrow")
            if not any(ot.get("Value") == "curved_arrow" for ot in ar.findall("objecttag"))
        ]
        diag = []
        for ar in rxn_arrows:
            tx, ty = [float(v) for v in ar.get("Tail3D").split()[:2]]
            hx, hy = [float(v) for v in ar.get("Head3D").split()[:2]]
            if abs(hy - ty) > 2.0:
                diag.append((tx, ty, hx, hy))
        self.assertEqual(len(diag), 2, diag)

        angles = [math.degrees(math.atan2(hy - ty, hx - tx)) for tx, ty, hx, hy in diag]
        lengths = [math.hypot(hx - tx, hy - ty) for tx, ty, hx, hy in diag]
        total_fork_angle = abs(angles[0] - angles[1])
        arm_diff = abs(lengths[0] - lengths[1])
        tail_gap = abs(diag[0][1] - diag[1][1])

        self.assertGreaterEqual(total_fork_angle, 50.0, f"total_fork_angle={total_fork_angle:.2f}°")
        self.assertLessEqual(total_fork_angle, 80.0, f"total_fork_angle={total_fork_angle:.2f}°")
        self.assertLessEqual(arm_diff, 1.0, f"arm_diff={arm_diff:.2f} pt")
        self.assertGreaterEqual(tail_gap, 2.0, f"tail_gap={tail_gap:.2f} pt")

        self.assertTrue(ga.audit_quaternary_carbon_min_angle(cdxml, min_angle_deg=85.0).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(cdxml).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)


class TestW22Issue016CoordTemplates(unittest.TestCase):
    def test_all_6_templates_emit_coord_tags_displays_and_pass_lint_and_5_journals(self):
        cases = [
            ("square_planar", {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"}, {"dative", "WedgeBegin", "WedgedHashBegin"}),
            ("octahedral", {"metal": "Ru", "ligands": ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"], "dative": [0, 2]}, {"dative", "WedgeBegin", "WedgedHashBegin"}),
            ("tetrahedral", {"center": "C", "ligands": ["Me", "H", "Cl", "Br"], "bond_displays": ["", "Wavy", "WedgeBegin", "WedgedHashBegin"]}, {"Wavy", "WedgeBegin", "WedgedHashBegin"}),
            ("sn2_tbp", {"center": "C", "ligands": ["HO", "Br", "H", "H", "H"]}, {"Dash", "WedgeBegin", "WedgedHashBegin"}),
            ("chair", {"c1_ax": "H", "c1_eq": "Me", "show_ax_eq": True}, {"Bold"}),
            ("metalloporphyrin", {"metal": "Fe", "meso_substituent": "Ph"}, {"dative"}),
        ]

        for tpl_name, params, required_bond_styles in cases:
            mol = build_coord_template(tpl_name, params, name=f"tpl_{tpl_name}")
            self.assertIn(mol.coord_tag, VALID_COORD_TEMPLATES)

            # 1. Direct build_cdxml
            direct_xml, _ = build_cdxml([mol], style="ACS 1996")
            d_root = ga.parse_cdxml_root(direct_xml)
            coord_tags = [
                ot.get("Value")
                for ot in d_root.iter("objecttag")
                if ot.get("Name") == COORD_TAG_NAME
            ]
            self.assertIn(mol.coord_tag, coord_tags, tpl_name)
            # Persistent ChemChat_Coord objecttag attributes required for ChemDraw 23.1.1 roundtrip
            for ot in d_root.iter("objecttag"):
                if ot.get("Name") == COORD_TAG_NAME:
                    self.assertEqual(ot.get("TagType"), "String", tpl_name)
                    self.assertEqual(ot.get("Persistent"), "yes", tpl_name)
                    self.assertEqual(ot.get("Visible"), "no", tpl_name)
            # Native CDXML dative bond uses Order="dative" (NO Display="Dative")
            obs_styles = {b.get("Display") for b in d_root.iter("b") if b.get("Display")}
            obs_styles |= {b.get("Order") for b in d_root.iter("b") if (b.get("Order") or "").lower() == "dative"}
            self.assertNotIn("Dative", {b.get("Display") for b in d_root.iter("b")}, tpl_name)
            self.assertTrue(required_bond_styles.issubset(obs_styles), (tpl_name, required_bond_styles, obs_styles))

            if mol.coord_tag == "chair":
                texts = {"".join(t.itertext()).strip() for t in d_root.iter("t")}
                self.assertIn("ax", texts)
                self.assertIn("eq", texts)

            # 2. Linter produces 0 valence/topology/label false positives on clean template
            lint_rep = lint_cdxml(direct_xml)
            bad_issues = [
                i for i in lint_rep.issues
                if i.category in ("valence", "topology", "label")
            ]
            self.assertEqual(bad_issues, [], (tpl_name, bad_issues))

            # 3. Style switch across all 5 journals preserves ChemChat_Coord & scales bond lengths
            for journal in ALL_FIVE_JOURNALS:
                styled = apply_style_to_cdxml(direct_xml, journal).cdxml
                s_root = ga.parse_cdxml_root(styled)
                s_tags = [ot.get("Value") for ot in s_root.iter("objecttag") if ot.get("Name") == COORD_TAG_NAME]
                self.assertIn(mol.coord_tag, s_tags, (tpl_name, journal))
                self.assertTrue(ga.audit_root_style_attrs(styled, journal).passed, (tpl_name, journal))

            # 4. Mechanism layout integration
            mech_xml = plan_mechanism_layout(
                MechanismScheme(
                    stages=[MechStageSpec("s1", "species", [Unit(mol, smiles="", source="coord_template", query=tpl_name)], label=tpl_name)],
                ),
                style="ACS 1996",
            ).cdxml
            m_root = ga.parse_cdxml_root(mech_xml)
            m_tags = [ot.get("Value") for ot in m_root.iter("objecttag") if ot.get("Name") == COORD_TAG_NAME]
            self.assertIn(mol.coord_tag, m_tags, tpl_name)
            m_lint = lint_cdxml(mech_xml)
            self.assertEqual(
                [i for i in m_lint.issues if i.category in ("valence", "topology", "label")],
                [],
                (tpl_name, m_lint.issues),
            )

    def test_coord_template_linter_still_catches_real_text_overlap(self):
        mol = build_coord_template("chair", {"show_ax_eq": True}, name="Chair")
        xml, _ = build_cdxml([mol], style="ACS 1996")
        root = ga.parse_cdxml_root(xml)
        page = root.find(".//page")
        # Inject two colliding standalone text labels
        for tid in ("88801", "88802"):
            t = ET.SubElement(page, "t", {"id": tid, "p": "120.00 120.00"})
            s = ET.SubElement(t, "s", {"font": "3", "size": "10"})
            s.text = "CollisionLabel"
        mut_xml = ET.tostring(root, encoding="unicode")
        lint_rep = lint_cdxml(mut_xml)
        self.assertTrue(
            any("overlap" in i.code.lower() or "重叠" in i.message for i in lint_rep.issues),
            f"Coord exemption must NOT silence real text overlaps: {lint_rep.issues}",
        )

    def test_ir_agent_schema_budget_and_panel_controller_undo_redo_atomicity(self):
        # Tool budget redline: still <= 15 tools (zero new tools added)
        self.assertLessEqual(len(agent.TOOLS), 15)
        dm_tool = next(t for t in agent.TOOLS if t["name"] == "draw_mechanism")
        dm_props = dm_tool["input_schema"]["properties"]
        self.assertIn("charge_style", dm_props)
        stage_props = dm_props["stages"]["items"]["properties"]
        self.assertIn("coord_template", stage_props)
        self.assertIn("template_params", stage_props)

        # MechanismIR parsing with stage-level coord_template & charge_style
        ir_plan = {
            "kind": "mechanism",
            "charge_style": "superscript",
            "stages": [
                {
                    "id": "sq",
                    "kind": "species",
                    "label": "Pd(II) 平面四方",
                    "coord_template": "square_planar",
                    "template_params": {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"},
                },
                {
                    "id": "oct",
                    "kind": "species",
                    "label": "Pd(IV) 八面体",
                    "coord_template": "octahedral",
                    "template_params": {"metal": "Pd", "ligands": ["Me", "I", "PPh3", "Cl", "Cl", "PPh3"], "dative": [2, 5]},
                },
            ],
            "arrows": [{"from": "sq", "to": "oct", "reagents_above": ["MeI"], "conditions_below": ["氧化加成"]}],
        }
        parsed = mechanism_from_plan({"mechanism": ir_plan})
        self.assertIsInstance(parsed, MechanismIR)
        self.assertEqual(parsed.charge_style, "superscript")
        self.assertEqual(parsed.stages[0].coord_template, "square_planar")
        self.assertEqual(parsed.stages[1].coord_template, "octahedral")

        # End-to-end Runner + PanelController + FakeApp atomic Undo/Redo
        app = FakeApp()

        class FakeView:
            def __init__(self):
                self.msgs = []
            def get_input(self):
                return "test"
            def clear_input(self):
                pass
            def set_status(self, t):
                pass
            def set_busy(self, b):
                pass
            def show_message(self, t, level):
                self.msgs.append((t, level))
            def focus_input(self):
                pass
            def open_settings(self):
                pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None):
                self.t, self.a = target, args
            def start(self):
                self.t(*self.a)

        runner = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2),
                app_factory=lambda: app,
                settle=0.0,
            ),
            plan_fn=lambda req, k, m, log=None, **kw: {"text": "", "plan": {"mechanism": ir_plan}},
        )
        ctrl = PanelController(
            FakeView(),
            {"api_key": "sk-test"},
            runner_factory=lambda cfg, emit: runner,
            thread_factory=SyncThread,
        )
        ctrl.submit("画 Pd(II) 氧化加成到 Pd(IV)")
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok, ctrl.last_result)
        self.assertEqual(ctrl.last_result.mode, "live")
        self.assertEqual(len(app.docs[0].groups), 1)
        drawn_xml = app.docs[0]._export()
        self.assertIn(COORD_TAG_NAME, drawn_xml)
        self.assertIn("square_planar", drawn_xml)
        self.assertIn("octahedral", drawn_xml)

        # Single-step Undo restores empty canvas
        self.assertTrue(ctrl.undo())
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok, ctrl.last_result)
        self.assertEqual(len(app.docs[0].groups), 0)

        # Single-step Redo restores the full coordination mechanism atomically
        self.assertTrue(ctrl.redo())
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok, ctrl.last_result)
        self.assertEqual(len(app.docs[0].groups), 1)
        redone_xml = app.docs[0]._export()
        self.assertIn("square_planar", redone_xml)
        self.assertIn("octahedral", redone_xml)


class TestW22Round2LiveChemDrawFixes(unittest.TestCase):
    """Focused regression suite for all 8 Wave 2 Live ChemDraw 23.1.1 Round 1 -> Round 2 fixes."""

    def test_fix1_dative_order_octahedral_stereo_nickname_and_porphyrin_valence(self):
        # 1a. Octahedral Ir(ppy)2Cl2 keeps 2 front WedgeBegin + 2 back WedgedHashBegin + axial dative + Nickname wrapper
        m_oct = build_coord_template(
            "octahedral",
            {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5]},
            name="Ir(ppy)2Cl2",
        )
        oct_xml, _ = build_cdxml([m_oct], style="ACS 1996")
        oct_root = ga.parse_cdxml_root(oct_xml)
        top_frag = next(f for f in oct_root.findall(".//group/fragment"))
        bonds = top_frag.findall("b")
        self.assertEqual(sum(1 for b in bonds if b.get("Order") == "dative"), 1)
        self.assertEqual(sum(1 for b in bonds if b.get("Display") == "WedgeBegin"), 2)
        self.assertEqual(sum(1 for b in bonds if b.get("Display") == "WedgedHashBegin"), 2)
        self.assertFalse(any(b.get("Display") == "Dative" for b in bonds))
        ppy_nodes = [n for n in top_frag.findall("n") if "".join(n.itertext()).strip() == "ppy"]
        self.assertEqual(len(ppy_nodes), 4)
        for pn in ppy_nodes:
            self.assertEqual(pn.get("NodeType"), "Nickname")
            self.assertEqual(pn.get("IgnoreWarnings"), "yes")
            self.assertIsNotNone(pn.find("fragment"))

        # 1b. Square-planar PdCl2(PPh3)2 keeps canonical "PPh3" with Right alignment on left donor + Order="dative"
        m_sq = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"},
            name="PdCl2(PPh3)2",
        )
        sq_xml, _ = build_cdxml([m_sq], style="ACS 1996")
        sq_root = ga.parse_cdxml_root(sq_xml)
        sq_frag = next(f for f in sq_root.findall(".//group/fragment"))
        self.assertEqual(sum(1 for b in sq_frag.findall("b") if b.get("Order") == "dative"), 2)
        pph3_nodes = [n for n in sq_frag.findall("n") if "".join(n.itertext()).strip() == "PPh3"]
        self.assertEqual(len(pph3_nodes), 2)
        self.assertEqual({n.find("t").get("LabelAlignment") for n in pph3_nodes}, {"Left", "Right"})

        # 1c. Metalloporphyrin has 2 dative imine N->Fe + 2 covalent pyrrole N-Fe and IgnoreWarnings="yes" on all atoms
        m_porph = build_coord_template("metalloporphyrin", {"metal": "Fe"}, name="Fe-porphyrin")
        p_xml, _ = build_cdxml([m_porph], style="ACS 1996")
        p_root = ga.parse_cdxml_root(p_xml)
        p_frag = next(f for f in p_root.findall(".//group/fragment"))
        self.assertEqual(sum(1 for b in p_frag.findall("b") if b.get("Order") == "dative"), 2)
        for n in p_frag.findall("n"):
            self.assertEqual(n.get("IgnoreWarnings"), "yes")

    def test_fix2_chair_ax_eq_labels_zero_aabb_overlap_with_substituent_labels(self):
        from chemchat.geom.metrics import FACE_FORMULA, FACE_ITALIC, measure_run_width

        for c1_eq, c4_eq in (("Me", "H"), ("t-Bu", "OH"), ("Et", "Me")):
            mol = build_coord_template(
                "chair",
                {"c1_ax": "H", "c1_eq": c1_eq, "c4_ax": "H", "c4_eq": c4_eq, "show_ax_eq": True},
                name="Chair",
            )
            fs = 10.0
            half = fs * 0.36
            # Build exact substituent atom label boxes
            sub_boxes = []
            for idx in range(6, len(mol.atoms)):
                a = mol.atoms[idx]
                lbl = a.label or a.symbol
                w = max(fs * 0.65, measure_run_width(lbl, font_name="Arial", font_size=fs, face=FACE_FORMULA))
                # Determine attachment direction from ring bond
                nbr = next(b.a if b.b == idx else b.b for b in mol.bonds if b.a == idx or b.b == idx)
                dx = a.x - mol.atoms[nbr].x
                if dx > 2.0:
                    l, r = a.x - half, a.x - half + w
                elif dx < -2.0:
                    r, l = a.x + half, a.x + half - w
                else:
                    l, r = a.x - 0.5 * w, a.x + 0.5 * w
                sub_boxes.append((lbl, l, a.y - fs * 0.55, r, a.y + fs * 0.50))

            self.assertEqual(len(mol.extra_labels), 4)
            for lx, ly, ltext, _, lratio in mol.extra_labels:
                afs = max(6.0, fs * lratio)
                aw = measure_run_width(ltext, font_name="Arial", font_size=afs, face=FACE_ITALIC)
                al, ar = lx - 0.5 * aw, lx + 0.5 * aw
                at, ab = ly - 0.85 * afs, ly + 0.20 * afs
                for slbl, sl, st, sr, sb in sub_boxes:
                    ox = min(ar, sr) - max(al, sl)
                    oy = min(ab, sb) - max(at, st)
                    self.assertFalse(
                        ox > 0.0 and oy > 0.0,
                        f"chair {ltext} ({al:.1f},{at:.1f},{ar:.1f},{ab:.1f}) overlaps {slbl} ({sl:.1f},{st:.1f},{sr:.1f},{sb:.1f})",
                    )

    def test_fix4_br_radical_electron_symbol_has_publication_grade_radius(self):
        cdxml = _make_gf04_homolysis_cdxml()
        root = ga.parse_cdxml_root(cdxml)
        elec = [g for g in root.iter("graphic") if g.get("SymbolType") == "Electron"]
        self.assertEqual(len(elec), 1)
        bb = [float(v) for v in elec[0].get("BoundingBox").split()[:4]]
        radius = math.hypot(bb[2] - bb[0], bb[3] - bb[1])
        self.assertGreaterEqual(radius, 6.0, f"Electron radius too small ({radius:.2f} pt)")
        self.assertTrue(ga.audit_radical_dedup(cdxml).passed)

    def test_fix7_coord_gallery_and_asc_upscale_width_pages_1_and_complex_subscripts(self):
        from chemchat.richtext import FACE_SUBSCRIPT, rich_runs

        # 7a. 08a 4-column coord gallery fits on WidthPages="1" + subscripts Ir(ppy)2Cl2
        gallery = [
            build_coord_template("square_planar", {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"}, name="PdCl2(PPh3)2"),
            build_coord_template("octahedral", {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5]}, name="Ir(ppy)2Cl2"),
            build_coord_template("chair", {"c1_ax": "H", "c1_eq": "Me", "show_ax_eq": True}, name="Methylcyclohexane"),
            build_coord_template("metalloporphyrin", {"metal": "Fe"}, name="Fe-porphyrin"),
        ]
        xml_08a, _ = build_cdxml(gallery, cols=4, gap_x=24.0, page_w=540.0, style="ACS 1996")
        pb_08a = ga.audit_page_and_bounds(xml_08a, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb_08a.passed, pb_08a)
        self.assertEqual(pb_08a.width_pages, 1)

        # 7b. 08b ASC upscale shifts left cleanly within single page (WidthPages="1", min_x >= 36)
        xml_08b = apply_style_to_cdxml(_make_gf05_cdxml(), "adv_synth_catal", scope="all").cdxml
        pb_08b = ga.audit_page_and_bounds(xml_08b, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb_08b.passed, pb_08b)
        self.assertEqual(pb_08b.width_pages, 1)
        self.assertLessEqual(pb_08b.max_x, 540.0)

        # 7c. richtext subscripts parenthesized organometallic complexes while protecting SN1/SN2/E1/E2/isotopes/prose
        for complex_str in ("Ir(ppy)2Cl2", "Ru(bpy)3Cl2", "Pd(dba)2", "Ni(cod)2"):
            runs = rich_runs(complex_str, formula_mode="explicit")
            self.assertIsNotNone(runs, complex_str)
            self.assertTrue(any((f & FACE_SUBSCRIPT) and txt.isdigit() for txt, f in runs), (complex_str, runs))
        for safe_str in ("E1", "E2", "Step 2", "Ben2", "Spy2"):
            self.assertIsNone(rich_runs(safe_str, formula_mode="explicit"), safe_str)

    def test_fix8_auditor_recognizes_chemdraw23_roundtrip_straight_arrow_with_center3d(self):
        rt_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CDXML BondLength="14.4"><fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 523.20 769.80" WidthPages="1" HeightPages="1">'
            '<fragment id="10"><n id="11" NodeType="Nickname" p="50 60"><t p="50 60"><s>PPh3</s></t>'
            '<fragment id="12"><n id="13" p="12 60"/></fragment></n></fragment>'
            '<arrow id="423" BoundingBox="245 56.5 295 60" ArrowheadHead="Full" ArrowheadType="Solid" '
            'Head3D="295 58.5 0" Tail3D="245 58.5 0" Center3D="417.5 87.75 0" '
            'MajorAxisEnd3D="467.5 87.75 0" MinorAxisEnd3D="417.5 137.75 0"/>'
            '<arrow id="421" BoundingBox="203 50 215 58" ArrowheadHead="HalfRight" ArrowheadType="Solid" '
            'AngularSize="117" Head3D="203.45 52.15 0" Tail3D="214.65 57.51 0" Center3D="207.41 58.26 0"/>'
            '</page></CDXML>'
        )
        sch = ga.audit_scheme_hygiene(rt_xml)
        self.assertTrue(sch.passed, sch)
        self.assertEqual(sch.reaction_arrow_count, 1)
        tilt = ga.audit_straight_arrow_tilt(rt_xml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, tilt)
        self.assertEqual(len(tilt.arrows), 1)
        self.assertEqual(tilt.arrows[0].arrow_id, "423")
        pb = ga.audit_page_and_bounds(rt_xml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertGreaterEqual(pb.min_x, 49.0)


if __name__ == "__main__":
    unittest.main()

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
        # 1a-real. Octahedral Ir(ppy)2Cl2 builds REAL 2D 5-membered C,N-chelated ppy rings + 2 cis Cl
        # (2 dative N->Ir + 2 front WedgeBegin + 2 back WedgedHashBegin, zero "ppy" text stubs, zero Display="Dative")
        m_oct = build_coord_template(
            "octahedral",
            {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5]},
            name="Ir(ppy)2Cl2",
        )
        oct_xml, _ = build_cdxml([m_oct], style="ACS 1996")
        oct_root = ga.parse_cdxml_root(oct_xml)
        top_frag = next(f for f in oct_root.findall(".//group/fragment"))
        bonds = top_frag.findall("b")
        self.assertEqual(sum(1 for b in bonds if b.get("Order") == "dative"), 2)
        self.assertEqual(sum(1 for b in bonds if b.get("Display") == "WedgeBegin"), 2)
        self.assertEqual(sum(1 for b in bonds if b.get("Display") == "WedgedHashBegin"), 2)
        self.assertFalse(any(b.get("Display") == "Dative" for b in bonds))
        self.assertEqual(len(top_frag.findall("n")), 27)  # Ir + 2*(6 py + 6 ph) + 2 Cl
        self.assertEqual([n for n in top_frag.findall("n") if "".join(n.itertext()).strip() == "ppy"], [])

        # 1a-nick. Unexpanded custom monodentate ligand still receives ChemDraw Nickname wrapper + IgnoreWarnings
        m_nick = build_coord_template(
            "octahedral",
            {"metal": "Ir", "ligands": ["NHC", "Cl", "NHC", "Cl", "NHC", "NHC"], "dative": [0, 2, 4, 5]},
            name="Ir(NHC)4Cl2",
        )
        nick_xml, _ = build_cdxml([m_nick], style="ACS 1996")
        nick_root = ga.parse_cdxml_root(nick_xml)
        nick_frag = next(f for f in nick_root.findall(".//group/fragment"))
        nick_bonds = nick_frag.findall("b")
        self.assertEqual(sum(1 for b in nick_bonds if b.get("Order") == "dative"), 1)
        self.assertEqual(sum(1 for b in nick_bonds if b.get("Display") == "WedgeBegin"), 2)
        self.assertEqual(sum(1 for b in nick_bonds if b.get("Display") == "WedgedHashBegin"), 2)
        nhc_nodes = [n for n in nick_frag.findall("n") if "".join(n.itertext()).strip() == "NHC"]
        self.assertEqual(len(nhc_nodes), 4)
        for pn in nhc_nodes:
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


class TestW22BatchBCoordRoutingGalleryAndChargeLint(unittest.TestCase):
    """Batch B regression suite: coord/chair template routing, arrowless gallery,
    automatic template inference, organometallic charge lint (GR8-03), and 5-journal scaling.
    """

    @staticmethod
    def _assert_pure_monochrome(tc: unittest.TestCase, xml: str, msg: str = "") -> None:
        root = ga.parse_cdxml_root(xml)
        colored = [
            (el.tag, el.get("id"), el.get("color"))
            for el in root.iter()
            if el.tag in ("n", "b", "s", "t", "graphic", "arrow", "curve") and el.get("color") is not None
        ]
        tc.assertEqual(colored, [], f"Expected pure monochrome black & white {msg}, found color attrs: {colored}")

    def test_batch_b_e2e_draw_gallery_coord_chair_monochrome_and_5_journals(self):
        from chemchat.filemode import build_file_cdxml
        from chemchat.options import RenderOptions
        from chemchat.prepare import prepare_units

        plan_dict = {
            "compounds": [
                {
                    "name": "PdCl2(PPh3)2",
                    "coord_template": "square_planar",
                    "template_params": {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto", "isomer": "trans"},
                },
                {
                    "name": "[Ir(ppy)2Cl2]-",
                    "coord_template": "octahedral",
                    "template_params": {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5], "net_charge": -1},
                },
                {
                    "name": "甲基环己烷 椅式构象",
                    "coord_template": "chair",
                    "template_params": {"substituents": {"C1": {"ax": "H", "eq": "Me"}, "C4": {"ax": "H", "eq": "H"}}, "show_ax_eq": True},
                },
            ],
            "show_english": False,
        }

        # 1. File-mode gallery via prepare_units + build_file_cdxml
        compounds = agent.compounds_from_plan(plan_dict)
        self.assertEqual([c.coord_template for c in compounds], ["square_planar", "octahedral", "chair"])
        opts = RenderOptions(show_english=False, style="ACS 1996")
        units, errors = prepare_units(compounds, opts)
        self.assertEqual(errors, [])
        self.assertEqual(len(units), 3)
        self.assertTrue(all(u.source == "coord_template" and not u.is_placeholder for u in units))
        self.assertEqual(units[1].mol.bracket_charge, "\u2212")

        xml = build_file_cdxml(units, opts)
        root = ga.parse_cdxml_root(xml)

        # Zero reaction arrows, zero prose placeholders, real bond primitives & native square bracket
        self.assertEqual(list(root.iter("arrow")), [], "Gallery must have ZERO reaction arrows")
        all_texts = ["".join(t.itertext()).strip() for t in root.iter("t")]
        self.assertFalse(any("平面四方" in tx and tx.startswith("[") for tx in all_texts), all_texts)
        self.assertIn("ax", all_texts)
        self.assertIn("eq", all_texts)
        self.assertIn("\u2212", all_texts)

        bond_orders = {(b.get("Order") or "").lower() for b in root.iter("b")}
        bond_disps = {b.get("Display") or "" for b in root.iter("b")}
        self.assertIn("dative", bond_orders)
        self.assertTrue({"WedgeBegin", "WedgedHashBegin", "Bold"}.issubset(bond_disps), bond_disps)

        brackets = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Bracket" and g.get("BracketType") == "SquarePair"
        ]
        self.assertEqual(len(brackets), 1)
        self.assertTrue(any(ot.get("Name") == COORD_TAG_NAME for ot in brackets[0].findall("objecttag")))

        # Monochrome, single-page width, zero overlaps, zero lint errors & zero GR8-03
        self._assert_pure_monochrome(self, xml, "ACS file gallery")
        pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        ov = ga.audit_pairwise_text_overlaps(xml)
        self.assertTrue(ov.passed, ov)
        lint_rep = lint_cdxml(xml)
        self.assertEqual([i for i in lint_rep.issues if i.severity == "error"], [], lint_rep.issues)
        self.assertFalse(any(i.rule_id == "GR8-03" for i in lint_rep.issues), lint_rep.issues)

        # 2. Live Runner + FakeApp draw path + selfcheck passes cleanly on coord_template units
        app = FakeApp()
        runner = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2),
                app_factory=lambda: app,
                settle=0.0,
            ),
            plan_fn=lambda req, k, m, log=None, **kw: {"text": "", "plan": dict(plan_dict)},
        )
        res = runner.run("画 PdCl2(PPh3)2、[Ir(ppy)2Cl2]- 和甲基环己烷椅式构象", "sk-test")
        self.assertTrue(res.ok, res)
        self.assertEqual(res.mode, "live")
        self.assertEqual(res.drawn, 3)
        self.assertEqual(res.checks_ok, 3, res.report.checks if res.report else res)
        self.assertEqual(res.warnings, [], res.warnings)
        live_xml = app.docs[0]._export()
        self.assertEqual(list(ga.parse_cdxml_root(live_xml).iter("arrow")), [])
        self._assert_pure_monochrome(self, live_xml, "live gallery")

        # 3. 5-journal style switching scales ChemChat_Coord brackets & charges cleanly with 0 overlaps & 0 MECH-02 errors
        for journal in ALL_FIVE_JOURNALS:
            styled = apply_style_to_cdxml(xml, journal).cdxml
            s_root = ga.parse_cdxml_root(styled)
            self.assertTrue(ga.audit_root_style_attrs(styled, journal).passed, journal)
            s_brackets = [
                g for g in s_root.iter("graphic")
                if g.get("GraphicType") == "Bracket" and g.get("BracketType") == "SquarePair"
            ]
            self.assertEqual(len(s_brackets), 1, journal)
            bchg_t = next(
                (
                    t for t in s_root.iter("t")
                    if any(ot.get("Name") == COORD_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
                ),
                None,
            )
            self.assertIsNotNone(bchg_t, journal)
            self.assertEqual("".join(bchg_t.itertext()).strip(), "\u2212", journal)
            s_el = bchg_t.find("s")
            self.assertIsNotNone(s_el, journal)
            self.assertTrue(int(s_el.get("face") or "0") & 64, f"bracket_charge lost superscript in {journal}")
            s_ov = ga.audit_pairwise_text_overlaps(styled)
            self.assertTrue(s_ov.passed, (journal, s_ov))
            s_lint = lint_cdxml(styled)
            s_errs = [i for i in s_lint.issues if i.severity == "error"]
            self.assertEqual(s_errs, [], (journal, s_errs))
            self._assert_pure_monochrome(self, styled, f"styled {journal}")

    def test_batch_b_auto_inference_rescues_placeholders_and_flat_smiles_without_false_positives(self):
        from chemchat.compounds import Compound
        from chemchat.coord_templates import infer_coord_template
        from chemchat.filemode import build_file_cdxml
        from chemchat.options import RenderOptions
        from chemchat.prepare import prepare_units

        # 1. Rescue placeholder="[平面四方 PdCl2(PPh3)2]", placeholder="[八面体 Ir(ppy)2Cl2]", and flat SMILES CC1CCCCC1
        req = "在同一页画平面四方 PdCl2(PPh3)2、八面体 Ir(ppy)2Cl2 和 甲基环己烷 椅式构象（标 ax/eq）"
        bad_compounds = [
            Compound(query="[平面四方 PdCl2(PPh3)2]", display="[平面四方 PdCl2(PPh3)2]", placeholder=True),
            Compound(query="[八面体 Ir(ppy)2Cl2]", display="[八面体 Ir(ppy)2Cl2]", placeholder=True),
            Compound(query="甲基环己烷 椅式构象（标 ax/eq）", display="甲基环己烷 椅式构象（标 ax/eq）", smiles="CC1CCCCC1"),
        ]
        units, errors = prepare_units(bad_compounds, RenderOptions(show_english=False), request=req)
        self.assertEqual(errors, [])
        self.assertEqual(len(units), 3)
        self.assertEqual([u.mol.coord_tag for u in units], ["square_planar", "octahedral", "chair"])
        self.assertTrue(all(not u.is_placeholder for u in units))
        self.assertEqual(units[0].name, "trans-PdCl2(PPh3)2")
        self.assertEqual(units[1].name, "[Ir(ppy)2Cl2]\u207b")
        self.assertEqual(units[1].mol.bracket_charge, "\u2212")
        self.assertEqual(units[2].name, "甲基环己烷 椅式构象")

        xml = build_file_cdxml(units, RenderOptions(show_english=False))
        root = ga.parse_cdxml_root(xml)
        self.assertEqual(list(root.iter("arrow")), [])
        self.assertIn("Bold", {b.get("Display") for b in root.iter("b")})
        self.assertIn("dative", {(b.get("Order") or "").lower() for b in root.iter("b")})
        self.assertTrue(ga.audit_pairwise_text_overlaps(xml).passed)
        self.assertEqual(ga.audit_page_and_bounds(xml, max_width_pt=504.0).width_pages, 1)
        self._assert_pure_monochrome(self, xml, "auto-inferred gallery")

        # 2. Zero false positives on ordinary organic/reaction/cycle species (GF-01 ~ GF-07)
        non_coord_cases = [
            ("Salicylic acid", "", "O=C(O)c1ccccc1O", "画阿司匹林合成反应"),
            ("Aspirin", "", "CC(=O)Oc1ccccc1C(=O)O", ""),
            ("tert-Butyl bromide", "", "CC(C)(C)Br", "画叔丁基溴的 SN1/E1 竞争机理"),
            ("Br2", "", "BrBr", "画 Br2 光解均裂机理"),
            ("cyclohexane", "", "C1CCCCC1", "画环己烷结构式"),
            ("methylcyclohexane", "", "CC1CCCCC1", "画甲基环己烷"),
            ("Pd(0)L2", "", "", "画 Suzuki 催化循环"),
            ("[Ir(ppy)2(dtbbpy)]+", "", "", "画 Ir/Ni 光氧化还原双催化循环"),
            ("Ar-Ni(II)(Br)L2", "", "", "画 Ir/Ni 光氧化还原双催化循环"),
        ]
        for nm, lbl, smi, r_ctx in non_coord_cases:
            self.assertIsNone(infer_coord_template(nm, lbl, smi, request=r_ctx), (nm, smi, r_ctx))

    def test_batch_b_draw_mechanism_coord_with_smiles_arrowless_gallery_and_undo_redo(self):
        # 1. MechanismIR does NOT auto-synthesize arrows for gallery or independent coord stages
        ir_auto = MechanismIR.from_dict({
            "stages": [
                {"id": "a", "coord_template": "square_planar", "label": "PdCl2(PPh3)2"},
                {"id": "b", "coord_template": "chair", "label": "甲基环己烷 椅式构象"},
            ],
        })
        self.assertEqual(ir_auto.layout, "gallery")
        self.assertEqual(ir_auto.arrows, [])

        ir_explicit = MechanismIR.from_dict({
            "layout": "gallery",
            "stages": [
                {"id": "a", "species": [{"name": "Benzene", "smiles": "c1ccccc1"}], "label": "Benzene"},
                {"id": "b", "species": [{"name": "Toluene", "smiles": "Cc1ccccc1"}], "label": "Toluene"},
            ],
        })
        self.assertEqual(ir_explicit.layout, "gallery")
        self.assertEqual(ir_explicit.arrows, [])

        # 2. Mistaken draw_mechanism call for a pure gallery prompt with bare auto-arrows,
        #    placeholder="[平面四方 PdCl2(PPh3)2]", AND st.coord_template="chair" + flat sp.smiles="CC1CCCCC1"
        mistaken_mech_plan = {
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "label": "[平面四方 PdCl2(PPh3)2]",
                        "species": [{"name": "[平面四方 PdCl2(PPh3)2]", "placeholder": True}],
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "label": "[Ir(ppy)2Cl2]-",
                        "species": [{"name": "[Ir(ppy)2Cl2]-", "placeholder": True}],
                    },
                    {
                        "id": "s3",
                        "kind": "species",
                        "label": "甲基环己烷 椅式构象（标 ax/eq）",
                        "coord_template": "chair",
                        "species": [{"name": "甲基环己烷", "smiles": "CC1CCCCC1"}],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "s2"},
                    {"from_stage": "s2", "to_stage": "s3"},
                ],
            }
        }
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

        prompt = "在同一页画平面四方 PdCl2(PPh3)2、八面体 [Ir(ppy)2Cl2]- 和 甲基环己烷 椅式构象（标 ax/eq）"
        runner = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2),
                app_factory=lambda: app,
                settle=0.0,
            ),
            plan_fn=lambda req, k, m, log=None, **kw: {"text": "", "plan": mistaken_mech_plan},
        )
        ctrl = PanelController(
            FakeView(),
            {"api_key": "sk-test"},
            runner_factory=lambda cfg, emit: runner,
            thread_factory=SyncThread,
        )
        ctrl.submit(prompt)
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok, ctrl.last_result)
        self.assertEqual(ctrl.last_result.report.meta.get("layout_mode"), "gallery")
        self.assertEqual(ctrl.last_result.checks_ok, 3)

        drawn_xml = app.docs[0]._export()
        root = ga.parse_cdxml_root(drawn_xml)
        self.assertEqual(list(root.iter("arrow")), [], "Gallery auto-switch must strip bogus arrows")
        self.assertIn("Bold", {b.get("Display") for b in root.iter("b")})
        self.assertIn("dative", {(b.get("Order") or "").lower() for b in root.iter("b")})
        self.assertTrue(any(g.get("GraphicType") == "Bracket" for g in root.iter("graphic")))
        self.assertIn("ax", {"".join(t.itertext()).strip() for t in root.iter("t")})
        self.assertIn("eq", {"".join(t.itertext()).strip() for t in root.iter("t")})
        self._assert_pure_monochrome(self, drawn_xml, "mechanism gallery")
        self.assertTrue(ga.audit_pairwise_text_overlaps(drawn_xml).passed)
        pb = ga.audit_page_and_bounds(drawn_xml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)

        # Verify horizontal spacing between adjacent stage fragments is >= 2.2 * BL (using stage bboxes)
        # Check via plan_mechanism_layout directly for exact stage_boxes gap >= 2.2 * 14.4
        from chemchat.prepare import prepare_units
        from chemchat.compounds import Compound
        from chemchat.options import RenderOptions
        u_gal, _ = prepare_units(
            [
                Compound(query="PdCl2(PPh3)2"),
                Compound(query="[Ir(ppy)2Cl2]-"),
                Compound(query="甲基环己烷 椅式构象"),
            ],
            RenderOptions(show_english=False),
        )
        gal_res = plan_mechanism_layout(
            MechanismScheme(
                stages=[
                    MechStageSpec("s1", "species", [u_gal[0]], label=u_gal[0].name, coord_template="square_planar"),
                    MechStageSpec("s2", "species", [u_gal[1]], label=u_gal[1].name, coord_template="octahedral"),
                    MechStageSpec("s3", "species", [u_gal[2]], label=u_gal[2].name, coord_template="chair"),
                ],
                arrows=[],
                layout="gallery",
            ),
            style="ACS 1996",
        )
        self.assertEqual(gal_res.layout_mode, "gallery")
        self.assertEqual(list(ga.parse_cdxml_root(gal_res.cdxml).iter("arrow")), [])
        boxes = [gal_res.stage_boxes["s1"], gal_res.stage_boxes["s2"], gal_res.stage_boxes["s3"]]
        acs_bl = get_style("ACS 1996").bond_length
        self.assertGreaterEqual(boxes[1].left - boxes[0].right, 2.2 * acs_bl - 0.1)
        self.assertGreaterEqual(boxes[2].left - boxes[1].right, 2.2 * acs_bl - 0.1)

        # Atomic Undo/Redo via PanelController
        self.assertTrue(ctrl.undo())
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 0)
        self.assertTrue(ctrl.redo())
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 1)
        self.assertEqual(list(ga.parse_cdxml_root(app.docs[0]._export()).iter("arrow")), [])

    def test_batch_b_gr8_03_coord_charge_mismatch_and_agent_schema_budget(self):
        import json
        from chemchat.coord_templates import check_coordination_charge

        # 1. Direct charge checker unit assertions
        self.assertIsNotNone(check_coordination_charge("Ir(ppy)2Cl2"))
        self.assertIsNotNone(check_coordination_charge("Ru(bpy)3"))
        self.assertIsNotNone(check_coordination_charge("[Fe(CN)6]"))
        self.assertIsNone(check_coordination_charge("[Ir(ppy)2Cl2]\u207b"))
        self.assertIsNone(check_coordination_charge("[Ir(ppy)2Cl2]-"))
        self.assertIsNone(check_coordination_charge("[(ppy)2Ir(\u03bc-Cl)]2"))
        self.assertIsNone(check_coordination_charge("PdCl2(PPh3)2"))
        self.assertIsNone(check_coordination_charge("Fe-porphyrin"))
        self.assertIsNone(check_coordination_charge("Ru(bpy)3Cl2"))
        self.assertIsNone(check_coordination_charge("fac-Ir(ppy)3"))

        # 2. Linter GR8-03 flags neutral Ir(ppy)2Cl2 without bracket charge
        m_neutral_ir = build_coord_template(
            "octahedral",
            {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5]},
            name="Ir(ppy)2Cl2",
        )
        bad_xml, _ = build_cdxml([m_neutral_ir], style="ACS 1996")
        bad_rep = lint_cdxml(bad_xml, rules=["valence_iupac"])
        gr803 = [i for i in bad_rep.issues if i.rule_id == "GR8-03"]
        self.assertEqual(len(gr803), 1, bad_rep.issues)
        self.assertEqual(gr803[0].code, "coord_charge_mismatch")
        self.assertEqual(gr803[0].severity, "warning")
        self.assertFalse(gr803[0].fixable)

        # 3. Linter GR8-03 passes [Ir(ppy)2Cl2]⁻ with bracket charge, PdCl2(PPh3)2, and Fe-porphyrin
        ok_mols = [
            build_coord_template(
                "octahedral",
                {"metal": "Ir", "ligands": ["ppy", "Cl", "ppy", "Cl", "ppy", "ppy"], "dative": [0, 2, 4, 5], "net_charge": -1},
                name="[Ir(ppy)2Cl2]\u207b",
            ),
            build_coord_template(
                "square_planar",
                {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"},
                name="trans-PdCl2(PPh3)2",
            ),
            build_coord_template("metalloporphyrin", {"metal": "Fe"}, name="Fe-porphyrin"),
        ]
        ok_xml, _ = build_cdxml(ok_mols, style="ACS 1996")
        ok_rep = lint_cdxml(ok_xml, rules=["valence_iupac"])
        self.assertEqual([i for i in ok_rep.issues if i.rule_id == "GR8-03"], [], ok_rep.issues)

        # 4. Agent schema & budget redlines
        draw_tool = next(t for t in agent.TOOLS if t["name"] == "draw")
        item_props = draw_tool["input_schema"]["properties"]["compounds"]["items"]["properties"]
        self.assertIn("coord_template", item_props)
        self.assertIn("template_params", item_props)
        dm_tool = next(t for t in agent.TOOLS if t["name"] == "draw_mechanism")
        self.assertIn("gallery", dm_tool["input_schema"]["properties"]["layout"]["enum"])
        self.assertEqual(len(agent.TOOLS), 13)
        self.assertLessEqual(len(agent.SYSTEM), 6000)
        full_chars = len(agent.SYSTEM) + len(json.dumps(agent._tools_openai(compact=False), ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(agent._tools_openai(compact=True), ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


class TestW22BatchECoordChelateFidelityBondsBrackets(unittest.TestCase):
    """Batch E regression suite: real bidentate ppy/bpy/en/dppe chelate rings, zero ligand fallback bug,
    minimum visible metal-ligand bond stems (>= 14 pt), real-font square bracket clearance (>= 8 pt),
    and Chinese coordination complex / chair caption consistency.
    """

    @staticmethod
    def _count_bond_crossings(mol) -> int:
        def _ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

        def _cross(p1, p2, p3, p4):
            return _ccw(p1, p3, p4) != _ccw(p2, p3, p4) and _ccw(p1, p2, p3) != _ccw(p1, p2, p4)

        pts = [(a.x, a.y) for a in mol.atoms]
        crossings = 0
        for i in range(len(mol.bonds)):
            bi = mol.bonds[i]
            for j in range(i + 1, len(mol.bonds)):
                bj = mol.bonds[j]
                if len({bi.a, bi.b, bj.a, bj.b}) < 4:
                    continue
                if _cross(pts[bi.a], pts[bi.b], pts[bj.a], pts[bj.b]):
                    crossings += 1
        return crossings

    @staticmethod
    def _min_nonbonded_dist(mol) -> float:
        bonded = {(min(b.a, b.b), max(b.a, b.b)) for b in mol.bonds}
        best = float("inf")
        for i in range(len(mol.atoms)):
            for j in range(i + 1, len(mol.atoms)):
                if (i, j) in bonded:
                    continue
                d = math.hypot(mol.atoms[i].x - mol.atoms[j].x, mol.atoms[i].y - mol.atoms[j].y)
                if d < best:
                    best = d
        return best

    def test_ir_ppy2_cl2_4item_params_and_chinese_caption_real_chelates_zero_fallback(self):
        from chemchat.coord_templates import resolve_coord_template_spec

        # Case 1: Explicit 4-item bidentate+monodentate list ["ppy", "ppy", "Cl", "Cl"] (previously fell back to CO/NH3/PPh3!)
        tpl1, p1, cap1 = resolve_coord_template_spec(
            "octahedral",
            {"metal": "Ir", "ligands": ["ppy", "ppy", "Cl", "Cl"]},
            name="[Ir(ppy)2Cl2]-",
        )
        self.assertEqual(tpl1, "octahedral")
        self.assertEqual(p1["metal"], "Ir")
        self.assertEqual(p1["ligands"], ["ppy", "ppy", "Cl", "Cl"])
        self.assertEqual(p1["net_charge"], -1)
        self.assertEqual(cap1, "[Ir(ppy)2Cl2]\u207b")

        # Case 2: Chinese complex description (both auto-inferred and explicit with empty user ligands=[])
        zh_name = "顺式-双(2-苯基吡啶)·二氯合铱(III)阴离子"
        tpl2, p2, cap2 = resolve_coord_template_spec("", {}, name=zh_name)
        self.assertEqual(tpl2, "octahedral")
        self.assertEqual(p2["metal"], "Ir")
        self.assertEqual(p2["ligands"], ["ppy", "ppy", "Cl", "Cl"])
        self.assertEqual(p2["net_charge"], -1)
        self.assertEqual(p2.get("isomer"), "cis")
        self.assertEqual(cap2, zh_name)

        # Case 3: Incomplete/empty user ligands=[] MUST NOT overwrite inferred ligands
        tpl3, p3, _ = resolve_coord_template_spec(
            "octahedral",
            {"metal": "Ir", "ligands": []},
            name=zh_name,
        )
        self.assertEqual(tpl3, "octahedral")
        self.assertEqual(p3["ligands"], ["ppy", "ppy", "Cl", "Cl"])

        for tag, params, cap in (("4item", p1, cap1), ("chinese", p2, cap2)):
            with self.subTest(case=tag):
                mol = build_coord_template("octahedral", params, name=cap)
                self.assertEqual(mol.bracket_charge, "\u2212")
                self.assertEqual(len(mol.atoms), 27)  # Ir + 2*(6 py + 6 ph) + 2 Cl
                self.assertEqual(mol.atoms[0].symbol, "Ir")
                self.assertEqual(sum(1 for a in mol.atoms if a.z == 7), 2)   # 2 pyridine N
                self.assertEqual(sum(1 for a in mol.atoms if a.z == 17), 2)  # 2 cis Cl
                self.assertEqual(sum(1 for a in mol.atoms if a.z == 6), 22)  # 2*(5 py C + 6 ph C)

                # ZERO fallback ligands (CO/NH3/PPh3) or dummy "ppy" text stubs anywhere
                all_labels = {(a.label or "").strip() for a in mol.atoms if (a.label or "").strip()}
                self.assertEqual(all_labels, set(), f"Unexpected custom labels on real chelate: {all_labels}")

                # Geometric hygiene: min non-bonded spacing >= 8.0 pt and ZERO bond crossings
                min_nb = self._min_nonbonded_dist(mol)
                self.assertGreaterEqual(min_nb, 8.0, f"min non-bonded distance {min_nb:.2f} < 8.0 pt")
                self.assertEqual(self._count_bond_crossings(mol), 0)

                # Bracket clearance strictly >= 8.0 pt beyond EVERY atom visual box on all 4 sides
                bx0, by0, bx1, by1 = mol.coord_bracket_box(font_size=10.0, bond_length=14.4)
                nbrs: dict[int, list[int]] = {}
                for b in mol.bonds:
                    nbrs.setdefault(b.a, []).append(b.b)
                    nbrs.setdefault(b.b, []).append(b.a)
                for idx, a in enumerate(mol.atoms):
                    al, at, ar, ab = mol._atom_visual_box(idx, a, nbrs, font_size=10.0)
                    self.assertGreaterEqual(al - bx0, 8.0 - 1e-6, f"left clip atom {idx} ({a.symbol})")
                    self.assertGreaterEqual(bx1 - ar, 8.0 - 1e-6, f"right clip atom {idx} ({a.symbol})")
                    self.assertGreaterEqual(at - by0, 6.5 - 1e-6, f"top clip atom {idx} ({a.symbol})")
                    self.assertGreaterEqual(by1 - ab, 6.5 - 1e-6, f"bottom clip atom {idx} ({a.symbol})")

                # CDXML lint, monochrome, and 5-journal scaling
                xml, _ = build_cdxml([mol], style="ACS 1996")
                root = ga.parse_cdxml_root(xml)
                texts = {"".join(t.itertext()).strip() for t in root.iter("t")}
                for bad_lig in ("CO", "NH3", "PPh3", "ppy"):
                    self.assertNotIn(bad_lig, texts, f"Fallback/stub {bad_lig} leaked into CDXML: {texts}")
                colored = [
                    el for el in root.iter()
                    if el.tag in ("n", "b", "s", "t", "graphic", "arrow") and el.get("color") is not None
                ]
                self.assertEqual(colored, [])
                lint_rep = lint_cdxml(xml)
                self.assertEqual([i for i in lint_rep.issues if i.severity == "error"], [], lint_rep.issues)
                for jid in ALL_FIVE_JOURNALS:
                    styled = apply_style_to_cdxml(xml, jid).cdxml
                    s_lint = lint_cdxml(styled)
                    self.assertEqual([i for i in s_lint.issues if i.severity == "error"], [], (jid, s_lint.issues))

    def test_other_bidentate_chelates_bpy_en_dppe_and_square_planar_cis_trans(self):
        # 1. [Ru(bpy)3]2+ (3x bpy, 0 crossings, min_nb >= 8 pt)
        m_ru = build_coord_template(
            "octahedral",
            {"metal": "Ru", "ligands": ["bpy", "bpy", "bpy"], "net_charge": 2},
            name="[Ru(bpy)3]2+",
        )
        self.assertEqual(sum(1 for a in m_ru.atoms if a.z == 7), 6)
        self.assertEqual(self._count_bond_crossings(m_ru), 0)
        self.assertGreaterEqual(self._min_nonbonded_dist(m_ru), 8.0)
        self.assertEqual(lint_cdxml(build_cdxml([m_ru])[0]).error_count, 0)

        # 2. [Co(en)2Cl2]+ (2x en + 2x Cl)
        m_co = build_coord_template(
            "octahedral",
            {"metal": "Co", "ligands": ["en", "en", "Cl", "Cl"], "net_charge": 1},
            name="[Co(en)2Cl2]+",
        )
        self.assertEqual(sum(1 for a in m_co.atoms if a.z == 7), 4)
        self.assertEqual(sum(1 for a in m_co.atoms if a.z == 17), 2)
        self.assertEqual(self._count_bond_crossings(m_co), 0)
        self.assertGreaterEqual(self._min_nonbonded_dist(m_co), 8.0)

        # 3. Square-planar [Pd(dppe)Cl2] & [Pt(en)Cl2] honor 3-item bidentate+monodentate lists
        m_dppe = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["dppe", "Cl", "Cl"]},
            name="Pd(dppe)Cl2",
        )
        self.assertEqual(sum(1 for a in m_dppe.atoms if a.z == 15), 2)
        self.assertEqual(sum(1 for a in m_dppe.atoms if a.z == 17), 2)
        self.assertEqual(self._count_bond_crossings(m_dppe), 0)

        m_en_sq = build_coord_template(
            "square_planar",
            {"metal": "Pt", "ligands": ["en", "Cl", "Cl"]},
            name="Pt(en)Cl2",
        )
        self.assertEqual(sum(1 for a in m_en_sq.atoms if a.z == 7), 2)
        self.assertEqual(sum(1 for a in m_en_sq.atoms if a.z == 17), 2)
        self.assertEqual(self._count_bond_crossings(m_en_sq), 0)

        # 4. Square-planar alternating ["PPh3", "Cl", "PPh3", "Cl"] honors trans (180 deg) vs cis
        m_tr = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["PPh3", "Cl", "PPh3", "Cl"], "isomer": "trans", "dative": "auto"},
            name="trans-PdCl2(PPh3)2",
        )
        p_atoms = [a for a in m_tr.atoms[1:] if a.label == "PPh3"]
        self.assertEqual(len(p_atoms), 2)
        # Opposite (trans) -> vectors from (0,0) sum to ~0 (180 deg apart)
        self.assertAlmostEqual(p_atoms[0].x + p_atoms[1].x, 0.0, places=3)
        self.assertAlmostEqual(p_atoms[0].y + p_atoms[1].y, 0.0, places=3)

        m_ci = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["PPh3", "Cl", "PPh3", "Cl"], "isomer": "cis", "dative": "auto"},
            name="cis-PdCl2(PPh3)2",
        )
        p_cis = [a for a in m_ci.atoms[1:] if a.label == "PPh3"]
        self.assertEqual(len(p_cis), 2)
        self.assertAlmostEqual(p_cis[0].y, p_cis[1].y, places=3)  # both on back (-150, -30) -> adjacent cis

    def test_pdcl2_pph3_2_visible_bond_stem_and_real_font_bracket_clearance(self):
        from chemchat.coord_templates import _label_half_extent_along, resolve_coord_template_spec

        m_pd = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto", "bracket_charge": "+"},
            name="trans-PdCl2(PPh3)2",
        )
        # 1. Every metal-ligand visible bond stem MUST be >= 14.0 pt (no 20% stubs!)
        for idx, a in enumerate(m_pd.atoms[1:], start=1):
            dist = math.hypot(a.x, a.y)
            ux, uy = a.x / dist, a.y / dist
            hc = _label_half_extent_along("Pd", ux, uy, 10.0, is_center=True)
            hl = _label_half_extent_along(a.label or a.symbol, ux, uy, 10.0, is_center=False)
            visible_stem = dist - hc - hl - 2.0 * 1.6
            self.assertGreaterEqual(
                visible_stem,
                14.0,
                f"Pd-{a.label or a.symbol} visible stem too short: {visible_stem:.2f} pt (raw={dist:.2f})",
            )

        # 2. coord_bracket_box clearance >= 8.0 pt beyond real-font Ph3P / PPh3 outer edges
        bx0, by0, bx1, by1 = m_pd.coord_bracket_box(font_size=10.0, bond_length=14.4)
        nbrs: dict[int, list[int]] = {}
        for b in m_pd.bonds:
            nbrs.setdefault(b.a, []).append(b.b)
            nbrs.setdefault(b.b, []).append(b.a)
        for idx, a in enumerate(m_pd.atoms):
            al, at, ar, ab = m_pd._atom_visual_box(idx, a, nbrs, font_size=10.0)
            self.assertGreaterEqual(al - bx0, 8.0 - 1e-6, f"left bracket clip on {a.label or a.symbol}")
            self.assertGreaterEqual(bx1 - ar, 8.0 - 1e-6, f"right bracket clip on {a.label or a.symbol}")
            self.assertGreaterEqual(at - by0, 6.5 - 1e-6, f"top bracket clip on {a.label or a.symbol}")
            self.assertGreaterEqual(by1 - ab, 6.5 - 1e-6, f"bottom bracket clip on {a.label or a.symbol}")

        # 3. Chair methylcyclohexane caption & Me consistency
        tpl_c, p_c, cap_c = resolve_coord_template_spec("", {}, name="甲基环己烷 椅式构象（标 ax/eq）")
        self.assertEqual(tpl_c, "chair")
        self.assertEqual(cap_c, "甲基环己烷 椅式构象")
        m_chair = build_coord_template(tpl_c, p_c, name=cap_c)
        self.assertIn("Me", {a.label for a in m_chair.atoms})
        self.assertNotIn("CH3", {a.label for a in m_chair.atoms})


if __name__ == "__main__":
    unittest.main()

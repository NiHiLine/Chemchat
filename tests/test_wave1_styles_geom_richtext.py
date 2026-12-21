"""Wave 1 (W1.1 + W1.2) 综合回归测试：StylePreset v2.0、geom 度量与原语、richtext 词法/脚本分片、xml_emit 与 style_apply。"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.geom import (
    BBox,
    Point2D,
    arc_bbox,
    arc_points,
    measure_run_width,
    measure_runs,
    measure_text_block,
    point_to_segment_dist,
    segment_intersection,
    segment_intersects_rect,
    segments_intersect,
    text_bbox_from_baseline,
)
from chemchat.linter import _estimate_text_bbox, lint_cdxml
from chemchat.model import Atom2D, Bond2D, Mol2D
from chemchat.prepare import Unit
from chemchat.reactions import ReactionScheme, plan_reaction_layout
from chemchat.richtext import (
    FACE_BOLD,
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    italicize_descriptors,
    normalize_typographic_minus,
    rich_runs_detailed,
    runs_to_cdxml,
)
from chemchat.scope import build_scope_cdxml
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.styles import (
    AESTHETIC_DEFAULTS,
    STYLE_PRESETS,
    default_style,
    get_color_palette,
    get_style,
    reload_styles,
    resolve_style,
)
from chemchat.xml_emit import (
    CAPTION_FONT_ID,
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
    build_curved_arrow_xml,
    build_reaction_arrow_xml,
    wrap_cdxml_document,
)


class TestStylesSchemaV2(unittest.TestCase):
    def tearDown(self):
        reload_styles(include_user=False)

    def test_all_seven_presets_match_chemdraw_2311_cds_truth(self):
        reload_styles(include_user=False)
        expected = {
            # id: (bl, lw, bw, bs, hs, mw, label_font, cap_font, lsz, csz, lface, cface, mag, pal)
            "acs": (14.4, 0.6, 2.0, 18.0, 2.5, 1.6, "Arial", "Arial", 10.0, 10.0, 96, 0, None, "standard_8"),
            "rsc": (12.2, 0.45, 1.6, 20.0, 1.75, 1.25, "Arial", "Arial", 7.0, 7.0, 96, 96, 1234, "standard_8"),
            "rsc_2col": (12.2, 0.45, 1.6, 20.0, 1.75, 1.25, "Arial", "Arial", 7.0, 7.0, 96, 0, None, "standard_8"),
            "wiley": (17.0, 0.75, 2.6, 18.0, 2.6, 2.0, "Arial", "Arial", 12.0, 12.0, 96, 0, 700, "standard_8"),
            "nature": (10.8, 0.6, 1.56, 18.0, 1.7, 1.19, "Arial", "Arial", 6.0, 6.0, 96, 96, None, "nature_research_17"),
            "adv_synth_catal": (17.0, 1.0, 2.0, 18.0, 2.5, 1.6, "Arial", "Times New Roman", 10.0, 12.0, 96, 0, None, "standard_8"),
            "synthesis_synlett": (17.0, 0.8, 2.0, 18.0, 2.5, 1.3, "Arial", "Arial", 10.0, 10.0, 96, 0, None, "standard_8"),
        }
        for pid, vals in expected.items():
            self.assertIn(pid, STYLE_PRESETS)
            p = STYLE_PRESETS[pid]
            self.assertAlmostEqual(p.bond_length, vals[0], places=3, msg=pid)
            self.assertAlmostEqual(p.line_width, vals[1], places=3, msg=pid)
            self.assertAlmostEqual(p.bold_width, vals[2], places=3, msg=pid)
            self.assertAlmostEqual(p.bond_spacing, vals[3], places=3, msg=pid)
            self.assertAlmostEqual(p.hash_spacing, vals[4], places=3, msg=pid)
            self.assertAlmostEqual(p.margin_width, vals[5], places=3, msg=pid)
            self.assertEqual(p.label_font, vals[6], pid)
            self.assertEqual(p.caption_font, vals[7], pid)
            self.assertAlmostEqual(p.label_size, vals[8], places=3, msg=pid)
            self.assertAlmostEqual(p.caption_size, vals[9], places=3, msg=pid)
            self.assertEqual(p.label_face, vals[10], pid)
            self.assertEqual(p.caption_face, vals[11], pid)
            self.assertEqual(p.magnification, vals[12], pid)
            self.assertEqual(p.color_palette_id, vals[13], pid)
            self.assertAlmostEqual(p.chain_angle, 120.0, places=3, msg=pid)
            self.assertIn("single_col_pt", p.publisher_constraints)
            self.assertGreater(p.ratio("ts_bracket_pad_x_bl"), 0.0)

        self.assertEqual(default_style().id, "acs")
        self.assertEqual(resolve_style("RSC").id, "rsc")
        self.assertEqual(resolve_style("RSC (1 Column)").id, "rsc")
        self.assertEqual(resolve_style("RSC (2 Column)").id, "rsc_2col")
        self.assertEqual(resolve_style("Adv. Synth. Catal.").id, "adv_synth_catal")
        self.assertEqual(resolve_style("SYNLETT").id, "synthesis_synlett")

        self.assertEqual(AESTHETIC_DEFAULTS.get("charge_style"), "superscript")
        self.assertTrue(AESTHETIC_DEFAULTS.get("suppress_internal_title"))
        self.assertEqual(AESTHETIC_DEFAULTS.get("hnu_font"), "Times New Roman")
        self.assertTrue(AESTHETIC_DEFAULTS.get("prefer_single_col_for_compact"))

        self.assertEqual(len(get_color_palette("standard_8")), 8)
        self.assertEqual(len(get_color_palette("okabe_ito_8")), 9)
        self.assertEqual(len(get_color_palette("nature_research_17")), 17)

    def test_legacy_ten_field_custom_styles_json_backward_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "styles.json"
            p.write_text(
                json.dumps({
                    "presets": [{
                        "id": "legacy_lab",
                        "name": "Legacy Lab",
                        "bond_length": 16.0,
                        "line_width": 0.65,
                        "bold_width": 2.1,
                        "bond_spacing": 18.0,
                        "hash_spacing": 2.5,
                        "margin_width": 1.6,
                        "font_name": "Helvetica",
                        "label_size": 9.5,
                        "caption_size": 9.5,
                        "condition_size": 8.5,
                    }]
                }),
                encoding="utf-8",
            )
            reload_styles(extra_paths=[p], include_user=False)
            leg = resolve_style("legacy_lab")
            self.assertIsNotNone(leg)
            self.assertEqual(leg.label_font, "Helvetica")
            self.assertEqual(leg.caption_font, "Helvetica")
            self.assertEqual(leg.chain_angle, 120.0)
            self.assertEqual(leg.label_face, 96)
            self.assertEqual(leg.caption_face, 0)
            self.assertAlmostEqual(leg.ratio("ts_bracket_pad_x_bl"), 0.56, places=2)


class TestGeomMetricsAndPrimitives(unittest.TestCase):
    def test_metrics_script_weight_sub_multiline_and_baseline(self):
        # Narrow vs wide Latin
        w_i = measure_run_width("iiii", "Arial", 10.0)
        w_W = measure_run_width("WWWW", "Arial", 10.0)
        self.assertLess(w_i, w_W * 0.4)

        # CJK full-width vs Latin
        w_cjk = measure_run_width("氧化加成", "Microsoft YaHei", 10.0)
        self.assertGreaterEqual(w_cjk, 36.0)
        self.assertLessEqual(w_cjk, 44.0)

        # Bold wider than regular
        w_plain = measure_run_width("Benzene", "Arial", 10.0, face=FACE_PLAIN)
        w_bold = measure_run_width("Benzene", "Arial", 10.0, face=FACE_BOLD)
        self.assertGreater(w_bold, w_plain)

        # Subscript / superscript ~0.72x
        w_norm = measure_run_width("23", "Arial", 10.0, face=FACE_PLAIN)
        w_sub = measure_run_width("23", "Arial", 10.0, face=FACE_SUBSCRIPT)
        w_sup = measure_run_width("23", "Arial", 10.0, face=FACE_SUPERSCRIPT)
        self.assertAlmostEqual(w_sub / w_norm, 0.72, delta=0.08)
        self.assertAlmostEqual(w_sup / w_norm, 0.72, delta=0.08)

        # Fallback agrees reasonably with GDI
        w_fb = measure_run_width("Benzene", "Arial", 10.0, face=FACE_PLAIN, use_gdi=False)
        self.assertAlmostEqual(w_fb, w_plain, delta=4.0)

        # Multiline returns max line width (NOT sum!) and multi-line height
        w1, h1 = measure_text_block("Short", 10.0)
        w2, h2 = measure_text_block("Short\nMuch Longer Line", 10.0)
        w_long, _ = measure_text_block("Much Longer Line", 10.0)
        self.assertAlmostEqual(w2, w_long, places=2)
        self.assertGreater(h2, h1 * 1.8)

        # Baseline-anchored bbox (Center / Left / Right)
        l, t, r, b = text_bbox_from_baseline(100.0, 50.0, 40.0, 10.0, justification="Center", n_lines=1)
        self.assertAlmostEqual(l, 80.0)
        self.assertAlmostEqual(r, 120.0)
        self.assertAlmostEqual(t, 42.0)  # 50 - 0.80 * 10
        self.assertAlmostEqual(b, 52.5)  # 50 + 0.25 * 10

        # measure_runs with mixed scripts
        wm, hm = measure_runs([("氧化加成", 0), (" (OA)", 0)], default_font="Arial", font_size=10.0)
        self.assertGreater(wm, 55.0)
        self.assertGreater(hm, 9.0)

        # linter _estimate_text_bbox uses baseline coordinates and CJK widths
        t_el = ET.fromstring('<t id="1" p="100 50" Justification="Center"><s font="5" size="10">氧化加成</s></t>')
        rect = _estimate_text_bbox(t_el, font_map={"5": "Microsoft YaHei"})
        self.assertIsNotNone(rect)
        self.assertAlmostEqual(rect.top, 42.0, places=1)
        self.assertAlmostEqual(rect.bottom, 52.5, places=1)
        self.assertGreaterEqual(rect.width, 36.0)

    def test_primitives_bbox_segment_and_arc(self):
        b1 = BBox(0.0, 0.0, 10.0, 10.0)
        b2 = BBox(5.0, 5.0, 15.0, 15.0)
        b3 = BBox(20.0, 0.0, 30.0, 10.0)
        self.assertTrue(b1.intersects(b2))
        self.assertAlmostEqual(b1.overlap_area(b2), 25.0)
        self.assertFalse(b1.intersects(b3))
        self.assertAlmostEqual(b1.distance_to_rect(b3), 10.0)
        self.assertEqual(b1.union(b2), BBox(0.0, 0.0, 15.0, 15.0))
        self.assertEqual(b1.expand(2.0, 3.0), BBox(-2.0, -3.0, 12.0, 13.0))
        self.assertEqual(b1.shift(4.0, -2.0), BBox(4.0, -2.0, 14.0, 8.0))

        self.assertTrue(segments_intersect((0, 0), (10, 10), (0, 10), (10, 0)))
        ipt = segment_intersection((0, 0), (10, 10), (0, 10), (10, 0))
        self.assertEqual(ipt, Point2D(5.0, 5.0))
        self.assertFalse(segments_intersect((0, 0), (10, 0), (0, 5), (10, 5)))
        self.assertTrue(segment_intersects_rect((-5, 5), (15, 5), b1))
        self.assertFalse(segment_intersects_rect((-5, 15), (15, 15), b1, pad=0.0))
        self.assertTrue(segment_intersects_rect((-5, 12), (15, 12), b1, pad=3.0))
        self.assertAlmostEqual(point_to_segment_dist((5, 3), (0, 0), (10, 0)), 3.0)

        pts = arc_points((0, 0), 10.0, 0.0, math.pi, steps=16)
        self.assertEqual(len(pts), 17)
        self.assertAlmostEqual(pts[0].x, 10.0, places=4)
        self.assertAlmostEqual(pts[-1].x, -10.0, places=4)
        # Upper semicircle from -pi to 0 hits cardinal extrema (0, -10)
        abb = arc_bbox((0, 0), 10.0, -math.pi, math.pi)
        self.assertAlmostEqual(abb.left, -10.0, places=4)
        self.assertAlmostEqual(abb.right, 10.0, places=4)
        self.assertAlmostEqual(abb.top, -10.0, places=4)
        self.assertAlmostEqual(abb.bottom, 0.0, places=4)


class TestRichTextUpgrades(unittest.TestCase):
    def test_character_level_cjk_latin_splitting(self):
        res = rich_runs_detailed("SN1 机理 (H2O, -78 °C)")
        xml_str = "<t>" + runs_to_cdxml(res.runs, FONT_ID, 10, greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID) + "</t>"
        t = ET.fromstring(xml_str)
        runs = [(s.text, s.get("font"), s.get("face")) for s in t.findall("s")]
        # Only CJK segment gets CJK_FONT_ID
        cjk_segs = [txt for txt, fid, _ in runs if fid == str(CJK_FONT_ID)]
        self.assertEqual(cjk_segs, ["机理"])
        # No non-CJK run contains CJK, and no CJK run contains Latin/digits
        for txt, fid, _ in runs:
            has_cjk = any("\u4e00" <= c <= "\u9fff" for c in txt)
            has_latin = any(c.isascii() and c.isalnum() for c in txt)
            if fid == str(CJK_FONT_ID):
                self.assertTrue(has_cjk)
                self.assertFalse(has_latin, f"CJK run dragged Latin/digits: {txt!r}")
            else:
                self.assertFalse(has_cjk)
        # Typographic minus applied to -78 °C
        full = "".join(txt for txt, _, _ in runs)
        self.assertIn("\u221278 °C", full)

    def test_mechanism_codes_isotopes_hapticity_and_exceptions(self):
        # SN1 / SN2 / S_N1 / SN₁ -> S + sub(N) + base(1/2), NEVER sub(1/2)!
        for raw, digit in (("SN1", "1"), ("SN2", "2"), ("S_N1", "1"), ("S_N2", "2"), ("SN\u2081", "1")):
            rr = rich_runs_detailed(raw, base_face=FACE_BOLD)
            self.assertEqual(
                rr.runs,
                [("S", FACE_BOLD), ("N", FACE_BOLD | FACE_SUBSCRIPT), (digit, FACE_BOLD)],
                raw,
            )

        # SEAr -> S + sub(E) + base(Ar)
        self.assertEqual(
            rich_runs_detailed("SEAr").runs,
            [("S", 0), ("E", FACE_SUBSCRIPT), ("Ar", 0)],
        )

        # E1 / E2 / E1cb: NEVER subscript digits!
        for raw in ("E1", "E2", "E1cb"):
            rr = rich_runs_detailed(raw)
            self.assertFalse(rr.has_formula, f"{raw} should not be subscripted: {rr.runs}")
            self.assertEqual(rr.runs, [(raw, 0)])

        # Isotopes: 13C, 15N, 2H, 31P, 1H, 18O
        for raw, mass, elem in (("13C", "13", "C"), ("15N", "15", "N"), ("2H", "2", "H"), ("31P", "31", "P"), ("18O", "18", "O")):
            rr = rich_runs_detailed(f"{raw} NMR")
            self.assertEqual(rr.runs[0], (mass, FACE_SUPERSCRIPT), raw)
            self.assertTrue(rr.runs[1][0].startswith(elem) and rr.runs[1][1] == 0, raw)

        # Hapticity η5 / bridging μ2
        rr_eta = rich_runs_detailed("\u03b75-Cp")
        self.assertEqual(rr_eta.runs, [("\u03b7", 0), ("5", FACE_SUPERSCRIPT), ("-Cp", 0)])
        rr_mu = rich_runs_detailed("\u03bc2-O")
        self.assertEqual(rr_mu.runs, [("\u03bc", 0), ("2", FACE_SUBSCRIPT), ("-O", 0)])

    def test_unified_hv_times_new_roman_italic(self):
        for raw in ("hv", "h\u03bd", "h\u03bd (450 nm)"):
            rr = rich_runs_detailed(raw)
            t = ET.fromstring("<t>" + runs_to_cdxml(rr.runs, FONT_ID, 10, greek_font_id=GREEK_FONT_ID) + "</t>")
            runs = t.findall("s")
            hv_s = next(s for s in runs if "h\u03bd" in (s.text or ""))
            self.assertEqual(hv_s.get("font"), str(GREEK_FONT_ID))
            self.assertEqual(int(hv_s.get("face")) & FACE_ITALIC, FACE_ITALIC)

    def test_typographic_minus_and_hyphen_safety(self):
        self.assertEqual(normalize_typographic_minus("-78 °C"), "\u221278 °C")
        self.assertEqual(normalize_typographic_minus("- Br-"), "\u2212 Br-")
        self.assertEqual(normalize_typographic_minus("- H+"), "\u2212 H+")
        # Hyphenated names untouched
        for safe in ("2-bromobutane", "tert-Bu", "N-methyl", "Ar-Br", "20-30 °C"):
            self.assertEqual(normalize_typographic_minus(safe), safe)

        rr_br = rich_runs_detailed("- Br-")
        self.assertIn(("\u2212", FACE_SUPERSCRIPT), rr_br.runs)
        self.assertTrue(rr_br.runs[0][0].startswith("\u2212"))

    def test_expanded_acs_italics_without_false_positives(self):
        for text, expected_italic in (
            ("sec-BuLi", "sec"),
            ("tert-BuOK", "tert"),
            ("meso-tartaric acid", "meso"),
            ("rac-BINAP", "rac"),
            ("syn-aldol", "syn"),
            ("anti-Markovnikov", "anti"),
            ("exo-norbornyl", "exo"),
            ("endo-product", "endo"),
            ("erythro-isomer", "erythro"),
            ("threo-isomer", "threo"),
            ("fac-Ir(ppy)3", "fac"),
            ("mer-isomer", "mer"),
            ("generated in situ", "in situ"),
            ("proceeds via radical", "via"),
            ("96% ee", "ee"),
            ("12:1 dr", "dr"),
            ("1H-indole", "H"),
            ("S-methyl", "S"),
            ("P-phenyl", "P"),
            ("C-acylation", "C"),
        ):
            runs = italicize_descriptors(text)
            self.assertIsNotNone(runs, f"expected italic in {text!r}")
            italics = [seg for seg, f in runs if f & FACE_ITALIC]
            self.assertIn(expected_italic, italics, f"{text!r} -> {runs}")

        for neg in ("need", "tree", "dry", "seen", "free", "Dr. Smith", "O-H", "N-H", "C-H", "C-Br", "Ph-O-Me"):
            self.assertIsNone(italicize_descriptors(neg), f"false positive italic in {neg!r}")


class TestCdxmlXmlEmitAndStyleApply(unittest.TestCase):
    def test_isotope_radical_and_root_attrs_across_emitters(self):
        # Deuterated + 13C + radical fragment in cdxml.py
        dep_d = depict("[2H]C([2H])([2H])O", name="甲醇-d3")
        dep_rad = depict("[CH3]", name="甲基自由基")
        dep_c13 = depict("[13CH3]I", name="13C-MeI")
        xml, _ = build_cdxml([dep_d.mol2d, dep_rad.mol2d, dep_c13.mol2d], style="acs")
        self.assertTrue(xml.startswith("<?xml"))
        self.assertIn("<!DOCTYPE CDXML", xml)
        root = ET.fromstring(xml)
        self.assertEqual(root.get("BondSpacing"), "18")
        self.assertEqual(root.get("ChainAngle"), "120")
        self.assertEqual(root.get("LabelFace"), "96")
        self.assertEqual(root.get("FractionalWidths"), "yes")
        self.assertEqual(root.get("InterpretChemically"), "yes")

        # Isotope and Radical attributes present with explicit NumHydrogens
        iso_nodes = [n for n in root.iter("n") if n.get("Isotope")]
        self.assertGreaterEqual(len(iso_nodes), 4)  # three 2H + one 13C
        self.assertTrue(any(n.get("Isotope") == "2" and n.get("Element") == "1" for n in iso_nodes))
        self.assertTrue(any(n.get("Isotope") == "13" for n in iso_nodes))

        rad_nodes = [n for n in root.iter("n") if n.get("Radical") == "Doublet"]
        self.assertEqual(len(rad_nodes), 1)
        self.assertEqual(rad_nodes[0].get("NumHydrogens"), "3")

        # CJK font declared automatically and bound only to CJK chars
        fonts = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
        self.assertEqual(fonts.get(str(CJK_FONT_ID)), CJK_FONT_NAME)

        # Reaction and Scope emitters include XML/DOCTYPE, BondSpacing, ChainAngle, CJK font
        u1 = Unit(mol=dep_d.mol2d, smiles="[2H]C([2H])([2H])O", query="甲醇-d3")
        u2 = Unit(mol=dep_c13.mol2d, smiles="[13CH3]I", query="碘甲烷")
        _, rxn_xml, _ = plan_reaction_layout(ReactionScheme([u1], [u2], reagents="hν"), style="acs")
        self.assertTrue(rxn_xml.startswith("<?xml"))
        self.assertIn("<!DOCTYPE CDXML", rxn_xml)
        rroot = ET.fromstring(rxn_xml)
        self.assertEqual(rroot.get("BondSpacing"), "18")
        self.assertEqual(rroot.get("ChainAngle"), "120")
        rfonts = {f.get("id"): f.get("name") for f in rroot.findall("./fonttable/font")}
        self.assertEqual(rfonts.get(str(CJK_FONT_ID)), CJK_FONT_NAME)
        self.assertEqual(rfonts.get(str(GREEK_FONT_ID)), GREEK_FONT_NAME)

        scope_xml, _ = build_scope_cdxml([u1, u2], style="adv_synth_catal", title="底物拓展表")
        sroot = ET.fromstring(scope_xml)
        self.assertEqual(sroot.get("BondSpacing"), "18")
        self.assertEqual(sroot.get("ChainAngle"), "120")
        self.assertEqual(sroot.get("LabelFont"), str(FONT_ID))
        self.assertEqual(sroot.get("CaptionFont"), str(CAPTION_FONT_ID))
        sfonts = {f.get("id"): f.get("name") for f in sroot.findall("./fonttable/font")}
        self.assertEqual(sfonts.get(str(FONT_ID)), "Arial")
        self.assertEqual(sfonts.get(str(CAPTION_FONT_ID)), "Times New Roman")
        self.assertEqual(sfonts.get(str(CJK_FONT_ID)), CJK_FONT_NAME)

    def test_xml_emit_arrows_and_curved_arrow(self):
        ids = itertools.count(1)
        preset = get_style("acs")
        failed = build_reaction_arrow_xml(10, 82, 50, "failed", ids, preset=preset)
        self.assertEqual(len(failed), 1)
        self.assertIn('NoGo="Cross"', failed[0])
        self.assertIn('HeadSize="1000"', failed[0])

        eq = build_reaction_arrow_xml(10, 82, 50, "equilibrium", ids, preset=preset)
        self.assertEqual(len(eq), 2)

        curved = build_curved_arrow_xml(
            next(ids), (10, 50), (30, 50), (20, 60), -90.0, preset=preset, electrons=2
        )
        self.assertIn('HeadSize="650"', curved)
        self.assertIn('ArrowheadHead="Full"', curved)

    def test_style_apply_five_journal_matrix_mixed_colors_bbox_and_brackets(self):
        base_cdxml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="14.4" LineWidth="0.6" BoldWidth="2.0" BondSpacing="18" '
            'HashSpacing="2.5" MarginWidth="1.6" LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10">\n'
            '<colortable><color r="1" g="1" b="1"/><color r="0" g="0" b="0"/><color r="1" g="0" b="0"/><color r="0" g="0" b="1"/></colortable>\n'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
            '<page id="10" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">\n'
            '  <fragment id="20" BoundingBox="50 100 78.8 100">\n'
            '    <n id="21" p="50.00 100.00"/>\n'
            '    <n id="22" p="64.40 100.00" Element="8" NumHydrogens="1">\n'
            '      <t id="23" p="64.40 103.60" LabelJustification="Left"><s font="3" size="10" face="96">OH</s></t>\n'
            '    </n>\n'
            '    <b id="24" B="21" E="22" Order="1"/>\n'
            '  </fragment>\n'
            '  <t id="30" p="120.00 130.00" BoundingBox="80.00 122.00 160.00 132.50" Justification="Center">'
            '<s font="3" size="10" face="1" color="2">催化体系: </s>'
            '<s font="3" size="10" face="0" color="3">Pd(PPh3)4, (R)-BINAP</s></t>\n'
            '</page>\n'
            '</CDXML>\n'
        )

        # 5-journal full-canvas matrix
        for pid in ("acs", "rsc", "wiley", "nature", "adv_synth_catal"):
            preset = get_style(pid)
            rep = apply_style_to_cdxml(base_cdxml, pid, scope="all")
            root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
            self.assertAlmostEqual(float(root.get("BondLength")), preset.bond_length, places=3, msg=pid)
            self.assertAlmostEqual(float(root.get("LineWidth")), preset.line_width, places=3, msg=pid)
            self.assertAlmostEqual(float(root.get("BondSpacing")), preset.bond_spacing, places=3, msg=pid)
            self.assertAlmostEqual(float(root.get("ChainAngle")), 120.0, places=3, msg=pid)
            self.assertEqual(root.get("LabelFace"), str(preset.label_face), pid)
            self.assertEqual(root.get("LabelJustification"), preset.label_justification, pid)
            self.assertEqual(root.get("CaptionJustification"), preset.caption_justification, pid)
            if preset.caption_face:
                self.assertEqual(root.get("CaptionFace"), str(preset.caption_face), pid)

            fonts = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
            self.assertEqual(fonts[root.get("LabelFont")], preset.label_font, pid)
            self.assertEqual(fonts[root.get("CaptionFont")], preset.caption_font, pid)

            # Atom label vs caption font separation verified for adv_synth_catal
            t_atom = root.find(".//n[@id='22']/t")
            t_cap = root.find(".//t[@id='30']")
            self.assertEqual(fonts[t_atom.find("s").get("font")], preset.label_font, pid)
            non_cjk_cap = [s for s in t_cap.findall("s") if fonts.get(s.get("font")) != CJK_FONT_NAME]
            self.assertTrue(all(fonts[s.get("font")] == preset.caption_font for s in non_cjk_cap), pid)

            # Mixed colors & partial bold preserved!
            s_runs = t_cap.findall("s")
            cjk_runs = [s for s in s_runs if any("\u4e00" <= c <= "\u9fff" for c in (s.text or ""))]
            self.assertEqual([s.text for s in cjk_runs], ["催化体系"])
            self.assertEqual(cjk_runs[0].get("color"), "2")
            self.assertTrue(int(cjk_runs[0].get("face")) & FACE_BOLD)
            pd_runs = [s for s in s_runs if "Pd" in (s.text or "")]
            self.assertTrue(pd_runs)
            self.assertEqual(pd_runs[0].get("color"), "3")
            self.assertFalse(int(pd_runs[0].get("face")) & FACE_BOLD)

            # Nature palette preserves existing color index 2 (red) & 3 (blue) while adding palette entries
            if pid == "nature":
                cols = root.findall("./colortable/color")
                self.assertGreaterEqual(len(cols), 17)
                self.assertEqual((cols[2].get("r"), cols[2].get("g"), cols[2].get("b")), ("1", "0", "0"))

            # Idempotency on second pass
            rep2 = apply_style_to_cdxml(rep.cdxml, pid, scope="all")
            r2 = ET.fromstring(extract_xml_header(rep2.cdxml)[1])
            sig1 = [(s.text, s.get("font"), s.get("face"), s.get("color")) for s in t_cap.findall("s")]
            sig2 = [(s.text, s.get("font"), s.get("face"), s.get("color")) for s in r2.find(".//t[@id='30']").findall("s")]
            self.assertEqual(sig1, sig2, pid)

        # BoundingBox refresh: Wiley 12pt bbox strictly wider than Nature 6pt bbox
        rep_w = apply_style_to_cdxml(base_cdxml, "wiley", scope="all")
        rep_n = apply_style_to_cdxml(base_cdxml, "nature", scope="all")
        bb_w = [float(x) for x in ET.fromstring(extract_xml_header(rep_w.cdxml)[1]).find(".//t[@id='30']").get("BoundingBox").split()]
        bb_n = [float(x) for x in ET.fromstring(extract_xml_header(rep_n.cdxml)[1]).find(".//t[@id='30']").get("BoundingBox").split()]
        self.assertGreater(bb_w[2] - bb_w[0], (bb_n[2] - bb_n[0]) * 1.5)

        # Selection-mode root isolation
        sel_xml = '<CDXML><page><t id="30" p="120.00 130.00"/></page></CDXML>'
        rep_sel = apply_style_to_cdxml(base_cdxml, "adv_synth_catal", selection_cdxml=sel_xml, scope="selection")
        r_sel = ET.fromstring(extract_xml_header(rep_sel.cdxml)[1])
        self.assertEqual(r_sel.get("BondLength"), "14.4")
        self.assertEqual(r_sel.get("CaptionFont"), "3")
        self.assertEqual(r_sel.get("CaptionSize"), "10")

    def test_style_apply_ts_bracket_and_resonance_bracket_ratio_sync(self):
        # Nested mech group triggers lines 1499-1543 bracket re-padding from preset.geometry_ratios!
        nested_mech = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="14.4" LineWidth="0.6" BoldWidth="2" LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10">\n'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
            '<page id="1" BoundingBox="0 0 540 720">\n'
            '  <group id="5">\n'
            '    <group id="10">\n'
            '      <objecttag id="11" Name="ChemChat_Mech" Value="ts_group"/>\n'
            '      <fragment id="20" BoundingBox="100.00 100.00 150.00 140.00">\n'
            '        <n id="21" p="100.00 100.00"/><n id="22" p="114.40 100.00"/>\n'
            '        <n id="23" p="150.00 140.00"/><b id="24" B="21" E="22" Order="1"/>\n'
            '      </fragment>\n'
            '      <graphic id="30" BoundingBox="90.00 91.00 160.00 149.00" GraphicType="Bracket" BracketType="SquarePair">\n'
            '        <objecttag id="31" Name="ChemChat_Mech" Value="ts_bracket"/>\n'
            '      </graphic>\n'
            '      <t id="40" p="163.00 95.00" Justification="Left"><s font="3" size="10" face="64">\u2021</s>'
            '        <objecttag id="41" Name="ChemChat_Mech" Value="ts_mark"/>\n'
            '      </t>\n'
            '    </group>\n'
            '  </group>\n'
            '</page></CDXML>\n'
        )
        wiley = get_style("wiley")
        rep_w = apply_style_to_cdxml(nested_mech, "wiley", scope="all", align=False)
        rw = ET.fromstring(extract_xml_header(rep_w.cdxml)[1])
        frag_bb = [float(v) for v in rw.find(".//fragment[@id='20']").get("BoundingBox").split()]
        br_bb = [float(v) for v in rw.find(".//graphic[@id='30']").get("BoundingBox").split()]
        expected_pad_x = wiley.ratio("ts_bracket_pad_x_bl") * wiley.bond_length
        expected_pad_y = wiley.ratio("ts_bracket_pad_y_bl") * wiley.bond_length
        self.assertAlmostEqual(frag_bb[0] - br_bb[0], expected_pad_x, delta=0.1)
        self.assertAlmostEqual(br_bb[2] - frag_bb[2], expected_pad_x, delta=0.1)
        self.assertAlmostEqual(frag_bb[1] - br_bb[1], expected_pad_y, delta=0.1)
        self.assertAlmostEqual(br_bb[3] - frag_bb[3], expected_pad_y, delta=0.1)

        # Also verify Radical="Triplet" (carbene) emission in cdxml.py
        dep_carbene = depict("[CH2]", name="Methylene")
        xml_c, _ = build_cdxml([dep_carbene.mol2d], style="acs")
        rc = ET.fromstring(xml_c)
        trip_nodes = [n for n in rc.iter("n") if n.get("Radical") == "Triplet"]
        self.assertEqual(len(trip_nodes), 1)
        self.assertEqual(trip_nodes[0].get("NumHydrogens"), "2")

        # Also verify 1H isotope vs 1H-indole indicated H
        rr_1h = rich_runs_detailed("1H NMR")
        self.assertEqual(rr_1h.runs[0], ("1", FACE_SUPERSCRIPT))
        rr_ind = rich_runs_detailed("1H-indole")
        self.assertIn(("H", FACE_ITALIC), rr_ind.runs)
        self.assertFalse(any(f & FACE_SUPERSCRIPT for _, f in rr_ind.runs))

        # Verify pKa formatting
        rr_pka = rich_runs_detailed("pKa")
        self.assertEqual(rr_pka.runs, [("p", 0), ("K", FACE_ITALIC), ("a", FACE_SUBSCRIPT)])

    def test_upscale_acs_to_wiley_and_asc_no_text_overlap_and_left_clamp(self):
        from golden_auditor import audit_pairwise_text_overlaps, audit_page_and_bounds

        u1 = Unit(
            mol=depict("O=Cc1ccc(Br)cc1", name="4-bromobenzaldehyde").mol2d,
            smiles="O=Cc1ccc(Br)cc1",
            query="4-bromobenzaldehyde",
        )
        u2 = Unit(
            mol=depict("OB(O)c1ccccc1", name="phenylboronic acid").mol2d,
            smiles="OB(O)c1ccccc1",
            query="phenylboronic acid",
        )
        u3 = Unit(
            mol=depict("O=Cc1ccc(-c2ccccc2)cc1", name="4-phenylbenzaldehyde").mol2d,
            smiles="O=Cc1ccc(-c2ccccc2)cc1",
            query="4-phenylbenzaldehyde",
        )
        _, acs_xml, _ = plan_reaction_layout(
            ReactionScheme(
                [u1, u2],
                [u3],
                reagents="Pd(PPh3)4 (5 mol%), hν",
                conditions="THF/H2O, 室温\n2 h, −78 °C\n产率 85%",
            ),
            style="acs",
        )
        for target_style in ("wiley", "adv_synth_catal"):
            rep = apply_style_to_cdxml(acs_xml, target_style, scope="all", align=True)
            overlaps = audit_pairwise_text_overlaps(rep.cdxml, min_area_pt2=0.1)
            self.assertTrue(
                overlaps.passed,
                f"{target_style} upscale produced text overlaps: {overlaps}",
            )
            self.assertEqual(overlaps.overlaps, [])
            bounds = audit_page_and_bounds(rep.cdxml, max_width_pt=700.0, min_left_pt=36.0)
            self.assertGreaterEqual(
                bounds.min_x,
                35.9,
                f"{target_style} upscale violated left margin >= 36pt: {bounds}",
            )


if __name__ == "__main__":
    unittest.main()

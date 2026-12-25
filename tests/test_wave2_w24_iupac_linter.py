"""ChemChat Wave 2.4 (W2.4) 26+ 规则 IUPAC 2008 / 出版商 Linter 与步级质量-同位素-电荷守恒全量回归测试。

覆盖：
  - style_pub (PUB-01 ~ PUB-06)：正例/负例/自动修复 + Adv. Synth. Catal. 双字体豁免 + Okabe–Ito 重映射 + 弯箭头合法降重豁免
  - bond_geom (GR1-01 ~ GR1-08)：正例/负例/自动修复 + Br—Br 可见键长饥饿 + 60° 季碳锐角 + 芳环双键翻转
  - label_iupac (GR2-01 ~ GR2-07)：正例/负例/自动修复 + 共线碳自动补 C + CJK 字体自动分片 + SN₁→S_N1 自动修正
  - valence_iupac (GR8-01 ~ GR8-02)：五价硝基/叠氮 + ChemChat_Coord 豁免
  - charge_stereo (GR5-01 ~ GR5-03, GR11-01 ~ GR11-02, STEP-01 ~ STEP-02) + check_step_balance（平衡 SN2、缺副产物只报告不改图、氘同位素失衡、净电荷失衡、空间回退）
  - mech_cycle (MECH-01 ~ MECH-05)：弯箭头碰撞、TS 括号裁剪/箭距不对称自动修复、SN2 共线、循环/文本重叠、弯箭头电子源合法性
  - 全量零误报扫荡：GF-01 ~ GF-08 × 5 期刊样式（ACS/RSC/Wiley/Nature/Adv. Synth. Catal.）+ 6 类配位模板
  - LinterIR / format_lint_report / agent.TOOLS 与紧凑协议预算验证
"""
from __future__ import annotations

import json
import math
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.coord_templates import build_coord_template
from chemchat.ir import DEFAULT_LINT_RULES, IRValidationError, LINT_RULES, LinterIR
from chemchat.linter import (
    StepBalanceResult,
    apply_safe_fixes,
    check_step_balance,
    format_lint_report,
    lint_cdxml,
)
from chemchat.mechanism import (
    MechArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.prepare import Unit
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from tests import golden_auditor as ga
from tests import test_golden_benchmark as gb

ALL_FIVE_JOURNALS = ("acs", "rsc", "wiley", "nature", "adv_synth_catal")


def _doc(
    body: str,
    *,
    root_attrs: str = (
        'BondLength="14.4" LineWidth="0.6" BoldWidth="2" BondSpacing="18" '
        'HashSpacing="2.5" MarginWidth="1.6" ChainAngle="120" '
        'LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10"'
    ),
    fonts: str = (
        '<font id="3" charset="iso-8859-1" name="Arial"/>'
        '<font id="4" charset="iso-8859-1" name="Times New Roman"/>'
        '<font id="5" charset="gb2312" name="Microsoft YaHei"/>'
    ),
    colors: str = (
        '<color r="1" g="1" b="1"/>'
        '<color r="0" g="0" b="0"/>'
        '<color r="1" g="0" b="0"/>'
        '<color r="1" g="1" b="0"/>'
        '<color r="0" g="1" b="0"/>'
        '<color r="0" g="1" b="1"/>'
        '<color r="0" g="0" b="1"/>'
        '<color r="1" g="0" b="1"/>'
    ),
) -> str:
    ft = f"<fonttable>{fonts}</fonttable>" if fonts else ""
    ct = f"<colortable>{colors}</colortable>" if colors else ""
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
        f"<CDXML {root_attrs}>{ct}{ft}"
        f'<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">{body}</page>'
        "</CDXML>"
    )


def _rule_ids(rep) -> set[str]:
    return {i.rule_id for i in rep.issues if i.rule_id}


def _codes(rep) -> set[str]:
    return {i.code for i in rep.issues}


# ================================================================== 1. style_pub (PUB-01 ~ PUB-06)

class TestStylePubRules(unittest.TestCase):
    def test_pub01_font_below_floor_and_autofix(self):
        # ACS: S_pub=0.75, floor=5.0 -> 5.0 pt * 0.75 = 3.75 < 5.0 (Error); subscript 5.5*0.75=4.125 >= 3.75 (OK)
        bad_xml = _doc(
            '<t id="10" p="100 100"><s font="3" size="5" face="0">Tiny</s></t>'
            '<t id="11" p="160 100"><s font="3" size="10" face="0">H</s><s font="3" size="5.5" face="32">2</s></t>'
        )
        rep = lint_cdxml(bad_xml, rules=["style_pub"], style="acs")
        pub01 = [i for i in rep.issues if i.rule_id == "PUB-01"]
        self.assertEqual(len(pub01), 1)
        self.assertEqual(pub01[0].element_ids, ["10"])
        self.assertEqual(pub01[0].severity, "error")
        self.assertTrue(pub01[0].fixable)

        fixed = apply_safe_fixes(bad_xml, rep, rules=["style_pub"], style="acs")
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("PUB-01", _rule_ids(fixed))
        # Idempotent
        fixed2 = apply_safe_fixes(fixed.cdxml, rules=["style_pub"], style="acs")
        self.assertEqual(fixed2.fixed, 0)

    def test_pub02_line_below_floor_curved_arrow_exception_and_autofix(self):
        # ACS: 0.42 pt curved_arrow is intentional W2.2 de-weighting (exempt); 0.15 pt hairline curved_arrow & 0.2 pt bond fail
        xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/>'
            '<b id="20" B="10" E="11" LineWidth="0.2"/></fragment>'
            '<arrow id="30" AngularSize="-90" LineWidth="0.42" Tail3D="100 90 0" Head3D="114 90 0" Center3D="107 97 0">'
            '<objecttag id="31" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
            '<arrow id="32" AngularSize="-90" LineWidth="0.15" Tail3D="130 90 0" Head3D="144 90 0" Center3D="137 97 0">'
            '<objecttag id="33" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        rep = lint_cdxml(xml, rules=["style_pub"], style="acs")
        pub02 = [i for i in rep.issues if i.rule_id == "PUB-02"]
        ids = {eid for i in pub02 for eid in i.element_ids}
        self.assertEqual(ids, {"20", "32"})
        self.assertNotIn("30", ids)

        fixed = apply_safe_fixes(xml, rep, rules=["style_pub"], style="acs")
        self.assertEqual(fixed.fixed, 2)
        self.assertNotIn("PUB-02", _rule_ids(fixed))

    def test_pub03_exceeds_column_width(self):
        wide_xml = _doc(
            '<fragment id="2"><n id="10" p="40 100"/><n id="11" p="580 100"/><b id="20" B="10" E="11"/></fragment>'
        )
        rep = lint_cdxml(wide_xml, rules=["style_pub"], style="acs")
        self.assertIn("PUB-03", _rule_ids(rep))
        p3 = next(i for i in rep.issues if i.rule_id == "PUB-03")
        self.assertEqual(p3.severity, "warning")
        self.assertFalse(p3.fixable)

        ok_xml = _doc(
            '<fragment id="2"><n id="10" p="40 100"/><n id="11" p="400 100"/><b id="20" B="10" E="11"/></fragment>'
        )
        self.assertNotIn("PUB-03", _rule_ids(lint_cdxml(ok_xml, rules=["style_pub"], style="acs")))

    def test_pub04_mixed_font_families_asc_exception_and_autofix(self):
        fonts = (
            '<font id="3" charset="iso-8859-1" name="Arial"/>'
            '<font id="4" charset="iso-8859-1" name="Times New Roman"/>'
            '<font id="6" charset="iso-8859-1" name="Helvetica"/>'
        )
        mixed_xml = _doc(
            '<t id="10" p="100 100"><s font="3" size="10">Aspirin</s></t>'
            '<t id="11" p="200 100"><s font="6" size="10">Yield 92%</s></t>'
            '<t id="12" p="300 100"><s font="4" size="10" face="2">h\u03bd</s></t>',
            fonts=fonts,
        )
        # ACS: Arial + Helvetica -> flagged; Times New Roman hν is exempt
        rep = lint_cdxml(mixed_xml, rules=["style_pub"], style="acs")
        self.assertIn("PUB-04", _rule_ids(rep))
        fixed = apply_safe_fixes(mixed_xml, rep, rules=["style_pub"], style="acs")
        self.assertNotIn("PUB-04", _rule_ids(fixed))
        # Verify hν kept font="4" (Times New Roman)
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        hv_s = root_f.find(".//t[@id='12']/s")
        self.assertEqual(hv_s.get("font"), "4")

        # Adv. Synth. Catal.: intentional Arial (label) + Times New Roman (caption) -> ZERO PUB-04
        asc_xml = _doc(
            '<t id="10" p="100 100"><s font="3" size="10">Ph</s></t>'
            '<t id="11" p="200 100"><s font="4" size="12">Scheme 1</s></t>',
            root_attrs=(
                'BondLength="17" LineWidth="1" BoldWidth="2" BondSpacing="18" '
                'HashSpacing="2.5" MarginWidth="1.6" ChainAngle="120" '
                'LabelFont="3" LabelSize="10" CaptionFont="4" CaptionSize="12"'
            ),
            fonts=fonts,
        )
        self.assertNotIn("PUB-04", _rule_ids(lint_cdxml(asc_xml, rules=["style_pub"], style="adv_synth_catal")))

    def test_pub05_red_green_colorblind_clash_and_okabe_ito_autofix(self):
        # standard_8: color=4 is red (1,0,0), color=6 is green (0,1,0)
        clash_xml = _doc(
            '<t id="10" p="100 100"><s font="3" size="10" color="4">Red</s></t>'
            '<t id="11" p="180 100"><s font="3" size="10" color="6">Green</s></t>'
        )
        rep = lint_cdxml(clash_xml, rules=["style_pub"], style="acs")
        self.assertIn("PUB-05", _rule_ids(rep))
        fixed = apply_safe_fixes(clash_xml, rep, rules=["style_pub"], style="acs")
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("PUB-05", _rule_ids(fixed))
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        cols = root_f.findall("./colortable/color")
        self.assertAlmostEqual(float(cols[2].get("r")), 0.8353, places=3)
        self.assertAlmostEqual(float(cols[4].get("b")), 0.698, places=3)

        # Okabe-Ito vermilion + bluish green -> clean
        okabe_xml = _doc(
            '<t id="10" p="100 100"><s font="3" size="10" color="2">Vermilion</s></t>'
            '<t id="11" p="180 100"><s font="3" size="10" color="4">Teal</s></t>',
            colors=(
                '<color r="1" g="1" b="1"/><color r="0" g="0" b="0"/>'
                '<color r="0.8353" g="0.3686" b="0"/><color r="0" g="0.4471" b="0.698"/>'
                '<color r="0" g="0.6196" b="0.451"/>'
            ),
        )
        self.assertNotIn("PUB-05", _rule_ids(lint_cdxml(okabe_xml, rules=["style_pub"], style="acs")))

    def test_pub06_root_missing_style_attrs_autofix_and_selection_isolation(self):
        missing_xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>',
            root_attrs='BondLength="14.4" LineWidth="0.6" LabelFont="3" CaptionFont="3"',
        )
        rep = lint_cdxml(missing_xml, rules=["style_pub"], style="acs")
        self.assertIn("PUB-06", _rule_ids(rep))
        fixed = apply_safe_fixes(missing_xml, rep, rules=["style_pub"], style="acs")
        self.assertNotIn("PUB-06", _rule_ids(fixed))
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        for attr in ("BondLength", "LineWidth", "BoldWidth", "BondSpacing", "HashSpacing", "MarginWidth", "ChainAngle"):
            self.assertIsNotNone(root_f.get(attr), attr)

        # Selection mode must NEVER trigger or modify <CDXML> root
        sel_rep = lint_cdxml(missing_xml, selection_cdxml=missing_xml, scope="selection", rules=["style_pub"])
        self.assertNotIn("PUB-06", _rule_ids(sel_rep))


# ================================================================== 2. bond_geom (GR1-01 ~ GR1-08)

class TestBondGeomRules(unittest.TestCase):
    def test_gr1_01_bond_length_inconsistent(self):
        bad_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="114.4 100"/>'
            '<n id="12" p="126.9 92.8"/><n id="13" p="139.4 100"/>'
            '<n id="14" p="175.0 100"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="11" E="12"/>'
            '<b id="22" B="12" E="13"/><b id="23" B="13" E="14"/>'
            '</fragment>'
        )
        rep = lint_cdxml(bad_xml, rules=["bond_geom"])
        self.assertIn("GR1-01", _rule_ids(rep))

        ok_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="112.47 107.2"/>'
            '<n id="12" p="124.94 100"/><n id="13" p="137.41 107.2"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="11" E="12"/><b id="22" B="12" E="13"/>'
            '</fragment>'
        )
        self.assertNotIn("GR1-01", _rule_ids(lint_cdxml(ok_xml, rules=["bond_geom"])))

    def test_gr1_02_bond_width_font_mismatch_and_autofix(self):
        bad_xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>',
            root_attrs=(
                'BondLength="14.4" LineWidth="4.5" BoldWidth="2" BondSpacing="18" '
                'HashSpacing="2.5" MarginWidth="1.6" ChainAngle="120" LabelSize="10" CaptionSize="10"'
            ),
        )
        rep = lint_cdxml(bad_xml, rules=["bond_geom"], style="acs")
        self.assertIn("GR1-02", _rule_ids(rep))
        fixed = apply_safe_fixes(bad_xml, rep, rules=["bond_geom"], style="acs")
        self.assertNotIn("GR1-02", _rule_ids(fixed))

    def test_gr1_03_short_terminal_bond(self):
        bad_xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="105 100"/><b id="20" B="10" E="11"/></fragment>'
        )
        self.assertIn("GR1-03", _rule_ids(lint_cdxml(bad_xml, rules=["bond_geom"])))
        ok_xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
        )
        self.assertNotIn("GR1-03", _rule_ids(lint_cdxml(ok_xml, rules=["bond_geom"])))

    def test_gr1_04_double_bond_spacing_wide_and_autofix(self):
        bad_xml = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/>'
            '<b id="20" B="10" E="11" Order="2" BondSpacing="45"/></fragment>'
        )
        rep = lint_cdxml(bad_xml, rules=["bond_geom"], style="acs")
        self.assertIn("GR1-04", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)
        fixed = apply_safe_fixes(bad_xml, rep, rules=["bond_geom"], style="acs")
        self.assertNotIn("GR1-04", _rule_ids(fixed))

    def test_gr1_05_partial_bond_too_short(self):
        bad_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="106 100"/>'
            '<b id="20" B="10" E="11" Order="1" Display="Dash"/>'
            '</fragment>'
        )
        self.assertIn("GR1-05", _rule_ids(lint_cdxml(bad_xml, rules=["bond_geom"])))
        ok_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="116 100"/>'
            '<b id="20" B="10" E="11" Order="1" Display="Dash"/>'
            '</fragment>'
        )
        self.assertNotIn("GR1-05", _rule_ids(lint_cdxml(ok_xml, rules=["bond_geom"])))

    def test_gr1_06_ring_double_bond_outside_and_autofix(self):
        # Regular hexagon (centroid ~ (100, 114.4)); top-right edge 10(100,100) -> 11(112.47,107.2)
        # B->E goes (+12.47, +7.2); screen Left normal = (+7.2, -12.47) points UP-RIGHT (OUTSIDE!)
        bad_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100.00 100.00"/><n id="11" p="112.47 107.20"/>'
            '<n id="12" p="112.47 121.60"/><n id="13" p="100.00 128.80"/>'
            '<n id="14" p="87.53 121.60"/><n id="15" p="87.53 107.20"/>'
            '<b id="20" B="10" E="11" Order="2" DoublePosition="Left"/>'
            '<b id="21" B="11" E="12" Order="1"/>'
            '<b id="22" B="12" E="13" Order="2" DoublePosition="Right"/>'
            '<b id="23" B="13" E="14" Order="1"/>'
            '<b id="24" B="14" E="15" Order="2" DoublePosition="Right"/>'
            '<b id="25" B="15" E="10" Order="1"/>'
            '</fragment>'
        )
        rep = lint_cdxml(bad_xml, rules=["bond_geom"])
        g6 = [i for i in rep.issues if i.rule_id == "GR1-06"]
        self.assertEqual(len(g6), 1)
        self.assertEqual(g6[0].element_ids, ["20"])

        fixed = apply_safe_fixes(bad_xml, rep, rules=["bond_geom"])
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("GR1-06", _rule_ids(fixed))
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        self.assertEqual(root_f.find(".//b[@id='20']").get("DoublePosition"), "Right")

    def test_gr1_07_visible_bond_starved(self):
        # 14.4 pt Br—Br is starved (vis < 10 pt)
        starved = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="35"/><n id="11" p="114.4 100" Element="35"/>'
            '<b id="20" B="10" E="11" Order="1"/>'
            '</fragment>'
        )
        rep = lint_cdxml(starved, rules=["bond_geom"])
        self.assertIn("GR1-07", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)

        ok_br2 = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="35"/><n id="11" p="126.0 100" Element="35"/>'
            '<b id="20" B="10" E="11" Order="1"/>'
            '</fragment>'
        )
        self.assertNotIn("GR1-07", _rule_ids(lint_cdxml(ok_br2, rules=["bond_geom"])))

    def test_gr1_08_quat_carbon_acute_angle(self):
        # 60° acute angle between two bonds on acyclic degree-4 carbon
        acute_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100.00 100.00"/>'
            '<n id="11" p="114.40 100.00"/>'
            '<n id="12" p="107.20 87.53"/>'
            '<n id="13" p="85.60 100.00"/>'
            '<n id="14" p="100.00 114.40"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/><b id="23" B="10" E="14"/>'
            '</fragment>'
        )
        rep = lint_cdxml(acute_xml, rules=["bond_geom"])
        self.assertIn("GR1-08", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)

        ortho_xml = _doc(
            '<fragment id="2">'
            '<n id="10" p="100.00 100.00"/>'
            '<n id="11" p="114.40 100.00"/><n id="12" p="100.00 85.60"/>'
            '<n id="13" p="85.60 100.00"/><n id="14" p="100.00 114.40"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/><b id="23" B="10" E="14"/>'
            '</fragment>'
        )
        self.assertNotIn("GR1-08", _rule_ids(lint_cdxml(ortho_xml, rules=["bond_geom"])))


# ================================================================== 3. label_iupac (GR2-01 ~ GR2-07)

class TestLabelIupacRules(unittest.TestCase):
    def test_gr2_01_collinear_unlabeled_carbon_and_autofix(self):
        # Unlabeled allene C=C=C at 180°
        allene = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="114.4 100"/><n id="12" p="128.8 100"/>'
            '<b id="20" B="10" E="11" Order="2"/><b id="21" B="11" E="12" Order="2"/>'
            '</fragment>'
        )
        rep = lint_cdxml(allene, rules=["label_iupac"])
        self.assertIn("GR2-01", _rule_ids(rep))
        fixed = apply_safe_fixes(allene, rep, rules=["label_iupac"])
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("GR2-01", _rule_ids(fixed))
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        self.assertEqual("".join(root_f.find(".//n[@id='11']/t").itertext()), "C")

        # Alkyne C-C≡C (Order 1 + Order 3) is exempt
        alkyne = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="114.4 100"/><n id="12" p="128.8 100"/>'
            '<b id="20" B="10" E="11" Order="1"/><b id="21" B="11" E="12" Order="3"/>'
            '</fragment>'
        )
        self.assertNotIn("GR2-01", _rule_ids(lint_cdxml(alkyne, rules=["label_iupac"])))

    def test_gr2_02_terminal_bare_C_label(self):
        bad = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114.4 100"><t id="30" p="114.4 103.6"><s font="3" size="10">C</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        rep = lint_cdxml(bad, rules=["label_iupac"])
        self.assertIn("GR2-02", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)

        ok_rad = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114.4 100" Radical="Doublet"><t id="30" p="114.4 103.6"><s font="3" size="10">C</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        self.assertNotIn("GR2-02", _rule_ids(lint_cdxml(ok_rad, rules=["label_iupac"])))

    def test_gr2_03_mixed_ch3_and_me(self):
        mixed = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="120 100"><t id="30" p="120 103.6"><s font="3" size="10">CH3</s></t></n>'
            '<n id="12" p="80 100"><t id="31" p="80 103.6" Justification="Right"><s font="3" size="10">Me</s></t></n>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '</fragment>'
        )
        self.assertIn("GR2-03", _rule_ids(lint_cdxml(mixed, rules=["label_iupac"])))

    def test_gr2_04_multiline_terminal_label_and_autofix(self):
        bad = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="120 100"><t id="30" p="120 103.6"><s font="3" size="10">CO\nOH</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        rep = lint_cdxml(bad, rules=["label_iupac"])
        self.assertIn("GR2-04", _rule_ids(rep))
        fixed = apply_safe_fixes(bad, rep, rules=["label_iupac"])
        self.assertNotIn("GR2-04", _rule_ids(fixed))
        root_f = ET.fromstring(extract_xml_header(fixed.cdxml)[1])
        self.assertEqual("".join(root_f.find(".//n[@id='11']/t").itertext()), "COOH")

    def test_gr2_05_label_obscures_bond(self):
        # Left-aligned wide label starting at (100,100) extends rightward right across neighbor (114.4,100)
        bad = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"><t id="30" p="98 103.6" Justification="Left"><s font="3" size="10">TBDMSO</s></t></n>'
            '<n id="11" p="114.4 100"/>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        rep = lint_cdxml(bad, rules=["label_iupac"])
        self.assertIn("GR2-05", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)

    def test_gr2_06_cjk_missing_font_decl_and_autofix(self):
        bad_cjk = _doc(
            '<t id="10" p="100 100"><s font="3" size="10">氧化加成 (OA) 92%</s></t>',
            fonts='<font id="3" charset="iso-8859-1" name="Arial"/>',
        )
        rep = lint_cdxml(bad_cjk, rules=["label_iupac"])
        self.assertIn("GR2-06", _rule_ids(rep))
        fixed = apply_safe_fixes(bad_cjk, rep, rules=["label_iupac"])
        self.assertNotIn("GR2-06", _rule_ids(fixed))
        cjk_audit = ga.audit_cjk_font_hygiene(fixed.cdxml)
        self.assertTrue(cjk_audit.has_cjk)
        self.assertTrue(cjk_audit.passed, cjk_audit.violations)

    def test_gr2_07_bad_mech_subscript_and_autofix(self):
        bad_uni = _doc('<t id="10" p="100 100"><s font="3" size="10">SN\u2082 反应</s></t>')
        rep1 = lint_cdxml(bad_uni, rules=["label_iupac"])
        self.assertIn("GR2-07", _rule_ids(rep1))
        fix1 = apply_safe_fixes(bad_uni, rep1, rules=["label_iupac"])
        self.assertNotIn("GR2-07", _rule_ids(fix1))
        self.assertTrue(ga.audit_chemical_notation(fix1.cdxml).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(fix1.cdxml).passed)

        bad_runs = _doc(
            '<t id="10" p="100 100"><s font="3" size="10" face="0">SN</s><s font="3" size="10" face="32">1</s></t>'
        )
        rep2 = lint_cdxml(bad_runs, rules=["label_iupac"])
        self.assertIn("GR2-07", _rule_ids(rep2))
        fix2 = apply_safe_fixes(bad_runs, rep2, rules=["label_iupac"])
        self.assertNotIn("GR2-07", _rule_ids(fix2))
        self.assertTrue(ga.audit_chemical_notation(fix2.cdxml).passed)


# ================================================================== 4. valence_iupac (GR8-01 ~ GR8-02)

class TestValenceIupacRules(unittest.TestCase):
    def test_gr8_01_pentavalent_nitro_and_azide_vs_charge_separated(self):
        nitro_bad = _doc(
            '<fragment id="2">'
            '<n id="10" p="85.6 100"/>'
            '<n id="11" p="100 100" Element="7"/>'
            '<n id="12" p="112.5 92.8" Element="8"/>'
            '<n id="13" p="112.5 107.2" Element="8"/>'
            '<b id="20" B="10" E="11" Order="1"/>'
            '<b id="21" B="11" E="12" Order="2"/>'
            '<b id="22" B="11" E="13" Order="2"/>'
            '</fragment>'
        )
        rep = lint_cdxml(nitro_bad, rules=["valence", "valence_iupac"])
        self.assertEqual([i.rule_id for i in rep.issues], ["GR8-01"])

        azide_bad = _doc(
            '<fragment id="2">'
            '<n id="10" p="85.6 100" Element="7"/>'
            '<n id="11" p="100 100" Element="7"/>'
            '<n id="12" p="114.4 100" Element="7"/>'
            '<b id="20" B="10" E="11" Order="2"/>'
            '<b id="21" B="11" E="12" Order="3"/>'
            '</fragment>'
        )
        self.assertIn("GR8-01", _rule_ids(lint_cdxml(azide_bad, rules=["valence_iupac"])))

        nitro_ok = _doc(
            '<fragment id="2">'
            '<n id="10" p="85.6 100"/>'
            '<n id="11" p="100 100" Element="7" Charge="1"/>'
            '<n id="12" p="112.5 92.8" Element="8"/>'
            '<n id="13" p="112.5 107.2" Element="8" Charge="-1"/>'
            '<b id="20" B="10" E="11" Order="1"/>'
            '<b id="21" B="11" E="12" Order="2"/>'
            '<b id="22" B="11" E="13" Order="1"/>'
            '</fragment>'
        )
        self.assertEqual(lint_cdxml(nitro_ok, rules=["valence", "valence_iupac"]).issues, [])

    def test_gr8_02_dative_coordination_bond_and_coord_tag_exemption(self):
        for bond_xml in (
            '<b id="20" B="10" E="11" Order="dative"/>',
            '<b id="20" B="10" E="11" Order="1" Display="Dative"/>',
        ):
            untagged = _doc(
                '<fragment id="2">'
                '<n id="10" p="100 100" Element="46"/><n id="11" p="120 100" Element="15"/>'
                f'{bond_xml}'
                '</fragment>'
            )
            rep = lint_cdxml(untagged, rules=["valence_iupac"])
            self.assertIn("GR8-02", _rule_ids(rep), bond_xml)

        # All 6 ISSUE-016 coord templates are tagged with ChemChat_Coord -> ZERO GR8-02 warnings
        for tpl, params in (
            ("square_planar", {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"}),
            ("octahedral", {"metal": "Ru", "ligands": ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"], "dative": [0, 2]}),
            ("metalloporphyrin", {"metal": "Fe", "meso_substituent": "Ph"}),
        ):
            xml, _ = build_cdxml([build_coord_template(tpl, params)], style="ACS 1996")
            self.assertNotIn("GR8-02", _rule_ids(lint_cdxml(xml, rules=["valence_iupac"])), tpl)


# ================================================================== 5. charge_stereo & STEP-01/02

class TestChargeStereoAndStepBalance(unittest.TestCase):
    def test_gr5_01_circled_multicharge_graphic_and_text_autofix(self):
        bad_g = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="29" Charge="2"/>'
            '<graphic id="20" BoundingBox="104 90 112 98" GraphicType="Symbol" SymbolType="CirclePlus" Represents="10"/>'
            '</fragment>'
        )
        rep_g = lint_cdxml(bad_g, rules=["charge_stereo"])
        self.assertIn("GR5-01", _rule_ids(rep_g))
        fix_g = apply_safe_fixes(bad_g, rep_g, rules=["charge_stereo"])
        self.assertNotIn("GR5-01", _rule_ids(fix_g))
        self.assertNotIn("CirclePlus", fix_g.cdxml)

        bad_t = _doc('<t id="10" p="100 100"><s font="3" size="10">Cu2\u2295</s></t>')
        rep_t = lint_cdxml(bad_t, rules=["charge_stereo"])
        self.assertIn("GR5-01", _rule_ids(rep_t))
        fix_t = apply_safe_fixes(bad_t, rep_t, rules=["charge_stereo"])
        self.assertNotIn("GR5-01", _rule_ids(fix_t))
        self.assertIn("2+", fix_t.cdxml)

    def test_gr5_02_unbalanced_partial_charge(self):
        unbal = _doc(
            '<group id="2">'
            '<fragment id="3"><n id="10" p="100 100"/><n id="11" p="120 100" Element="35"/><b id="20" B="10" E="11"/></fragment>'
            '<t id="30" p="100 88"><s font="3" size="10">\u03b4+</s><objecttag id="31" Name="ChemChat_Mech" Value="delta:delta_plus"/></t>'
            '</group>'
        )
        self.assertIn("GR5-02", _rule_ids(lint_cdxml(unbal, rules=["charge_stereo"])))

        bal = _doc(
            '<group id="2">'
            '<fragment id="3"><n id="10" p="100 100"/><n id="11" p="120 100" Element="35"/><b id="20" B="10" E="11"/></fragment>'
            '<t id="30" p="100 88"><s font="3" size="10">\u03b4+</s><objecttag id="31" Name="ChemChat_Mech" Value="delta:delta_plus"/></t>'
            '<t id="32" p="120 88"><s font="3" size="10">\u03b4\u2212</s><objecttag id="33" Name="ChemChat_Mech" Value="delta:delta_minus"/></t>'
            '</group>'
        )
        self.assertNotIn("GR5-02", _rule_ids(lint_cdxml(bal, rules=["charge_stereo"])))

    def test_gr5_03_mixed_formal_and_partial_charge(self):
        mixed = _doc(
            '<group id="2">'
            '<fragment id="3"><n id="10" p="100 100" Element="8" Charge="-1"/></fragment>'
            '<graphic id="20" BoundingBox="85 85 115 115" GraphicType="Bracket" BracketType="SquarePair">'
            '<objecttag id="21" Name="ChemChat_Mech" Value="resonance_bracket"/></graphic>'
            '<t id="30" p="100 90"><s font="3" size="10">\u03b4\u2212</s><objecttag id="31" Name="ChemChat_Mech" Value="delta:delta_minus"/></t>'
            '</group>'
        )
        self.assertIn("GR5-03", _rule_ids(lint_cdxml(mixed, rules=["charge_stereo"])))

    def test_gr11_01_struct_annotation_distance_and_autofix(self):
        # Gap = 50 pt (> 2.2 * 14.4 = 31.68 pt)
        too_far = _doc(
            '<group id="2">'
            '<fragment id="3"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
            '<t id="30" p="107.2 160" Justification="Center"><s font="3" size="10">3a</s></t>'
            '</group>'
        )
        rep = lint_cdxml(too_far, rules=["charge_stereo"])
        self.assertIn("GR11-01", _rule_ids(rep))
        fixed = apply_safe_fixes(too_far, rep, rules=["charge_stereo"])
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("GR11-01", _rule_ids(fixed))

    def test_gr11_02_unexplained_asterisk(self):
        no_legend = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
            '<t id="30" p="102 90"><s font="3" size="10">*</s></t>'
        )
        self.assertIn("GR11-02", _rule_ids(lint_cdxml(no_legend, rules=["charge_stereo"])))

        with_legend = _doc(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
            '<t id="30" p="102 90"><s font="3" size="10">*</s></t>'
            '<t id="31" p="100 150"><s font="3" size="10">* denotes chiral center</s></t>'
        )
        self.assertNotIn("GR11-02", _rule_ids(lint_cdxml(with_legend, rules=["charge_stereo"])))

    def test_step02_mixed_charge_style(self):
        mixed = _doc(
            '<fragment id="2"><n id="10" p="100 100" Element="8" Charge="-1"/>'
            '<graphic id="20" BoundingBox="104 90 112 98" GraphicType="Symbol" SymbolType="CircleMinus" Represents="10"/></fragment>'
            '<fragment id="3"><n id="11" p="200 100" Element="35" Charge="-1">'
            '<t id="30" p="196 103.6"><s font="3" size="10" face="96">Br</s><s font="3" size="10" face="64">\u2212</s></t></n></fragment>'
        )
        rep = lint_cdxml(mixed, rules=["charge_stereo"])
        self.assertIn("STEP-02", _rule_ids(rep))
        self.assertEqual(rep.error_count, 1)

        # Circled unit charge + bare multicharge (2+ MUST be bare per GR5-01) -> NOT a STEP-02 violation!
        ok_multi = _doc(
            '<fragment id="2"><n id="10" p="100 100" Element="8" Charge="-1"/>'
            '<graphic id="20" BoundingBox="104 90 112 98" GraphicType="Symbol" SymbolType="CircleMinus" Represents="10"/></fragment>'
            '<fragment id="3"><n id="11" p="200 100" Element="29" Charge="2"/></fragment>'
        )
        self.assertNotIn("STEP-02", _rule_ids(lint_cdxml(ok_multi, rules=["charge_stereo"])))

    def test_step01_balance_check_balanced_missing_byproduct_isotope_charge_and_never_mutates(self):
        def _u(smi: str, name: str = "") -> Unit:
            return Unit(depict(smi, name=name).mol2d, smiles=smi, source="test", query=name)

        # 1. Balanced SN2: HO- + CH3Br -> CH3OH + Br-
        sc_ok = MechanismScheme(
            stages=[
                MechStageSpec("r", "species", [_u("[OH-]", "OH-"), _u("CBr", "CH3Br")]),
                MechStageSpec("p", "species", [_u("CO", "CH3OH"), _u("[Br-]", "Br-")]),
            ],
            arrows=[MechArrowSpec("r", "p")],
        )
        xml_ok = plan_mechanism_layout(sc_ok, style="ACS 1996").cdxml
        res_ok = check_step_balance(xml_ok)
        self.assertEqual(len(res_ok), 1)
        self.assertIsInstance(res_ok[0], StepBalanceResult)
        self.assertTrue(res_ok[0].balanced, res_ok[0])
        self.assertEqual(res_ok[0].charge_delta, 0)
        self.assertEqual(res_ok[0].missing_products, {})
        self.assertNotIn("STEP-01", _rule_ids(lint_cdxml(xml_ok, check_balance=True)))

        # 2. Missing byproduct Br- (HO- + CH3Br -> CH3OH): reported, NEVER silently drawn
        sc_miss = MechanismScheme(
            stages=[
                MechStageSpec("r", "species", [_u("[OH-]", "OH-"), _u("CBr", "CH3Br")]),
                MechStageSpec("p", "species", [_u("CO", "CH3OH")]),
            ],
            arrows=[MechArrowSpec("r", "p")],
        )
        xml_miss = plan_mechanism_layout(sc_miss, style="ACS 1996").cdxml
        res_miss = check_step_balance(xml_miss)
        self.assertEqual(len(res_miss), 1)
        self.assertFalse(res_miss[0].balanced)
        self.assertEqual(res_miss[0].missing_products, {"Br": 1})
        self.assertEqual(res_miss[0].charge_delta, 1)

        rep_miss = lint_cdxml(xml_miss, rules=["step_balance"])
        self.assertIn("STEP-01", _rule_ids(rep_miss))
        s01 = next(i for i in rep_miss.issues if i.rule_id == "STEP-01")
        self.assertFalse(s01.fixable)
        fixed_miss = apply_safe_fixes(xml_miss, rep_miss, rules=["step_balance"])
        self.assertEqual(fixed_miss.fixed, 0)
        self.assertEqual(fixed_miss.cdxml, xml_miss)

        # 3. Deuterium isotope mismatch: [2H]CH2Br + OH- -> CH3OH + Br- (D lost -> H)
        sc_iso = MechanismScheme(
            stages=[
                MechStageSpec("r", "species", [_u("[OH-]", "OH-"), _u("[2H]CBr", "CDH2Br")]),
                MechStageSpec("p", "species", [_u("CO", "CH3OH"), _u("[Br-]", "Br-")]),
            ],
            arrows=[MechArrowSpec("r", "p")],
        )
        xml_iso = plan_mechanism_layout(sc_iso, style="ACS 1996").cdxml
        res_iso = check_step_balance(xml_iso)
        self.assertEqual(len(res_iso), 1)
        self.assertFalse(res_iso[0].balanced)
        self.assertEqual(res_iso[0].isotope_delta, {"2H": -1})

        # 4. Spatial fallback (Tier 2 without <scheme><step>) + charge mismatch
        spatial_chg = _doc(
            '<fragment id="2"><n id="10" p="80 100" Element="8" NumHydrogens="2"/></fragment>'
            '<arrow id="20" ArrowheadType="Solid" ArrowheadHead="Full" Tail3D="120 100 0" Head3D="180 100 0"/>'
            '<fragment id="3"><n id="11" p="220 100" Element="8" NumHydrogens="2" Charge="1"/></fragment>'
        )
        res_sp = check_step_balance(spatial_chg)
        self.assertEqual(len(res_sp), 1)
        self.assertFalse(res_sp[0].balanced)
        self.assertEqual(res_sp[0].missing_products, {})
        self.assertEqual(res_sp[0].charge_delta, 1)


# ================================================================== 6. mech_cycle (MECH-01 ~ MECH-05)

class TestMechCycleRules(unittest.TestCase):
    def test_mech01_curved_arrow_endpoint_and_arc_collision(self):
        # Endpoint lands strictly inside non-endpoint text box "Label"
        hit_label = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="8" Charge="-1"/>'
            '<n id="11" p="140 100"/>'
            '</fragment>'
            '<t id="30" p="135 103.6" Justification="Left"><s font="3" size="10">TargetLabel</s></t>'
            '<arrow id="40" AngularSize="-90" Tail3D="104 98 0" Head3D="145 100 0" Center3D="125 118 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertIn("MECH-01", _rule_ids(lint_cdxml(hit_label, rules=["mech_cycle"])))

        # Arc cuts directly across an unrelated covalent bond
        hit_bond = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="8" Charge="-1"/>'
            '<n id="11" p="140 100"/>'
            '<n id="12" p="120 75"/><n id="13" p="120 110"/>'
            '<b id="20" B="12" E="13" Order="1"/>'
            '</fragment>'
            '<arrow id="40" AngularSize="-90" Tail3D="104 98 0" Head3D="136 98 0" Center3D="120 114 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertIn("MECH-01", _rule_ids(lint_cdxml(hit_bond, rules=["mech_cycle"])))

    def test_mech02_ts_bracket_clipping_and_asymmetry_autofix(self):
        # Bracket clips fragment AND is severely asymmetric between left (x1=150) & right (x0=280) arrows
        bad = _doc(
            '<arrow id="50" ArrowheadType="Solid" ArrowheadHead="Full" Tail3D="90 100 0" Head3D="150 100 0"/>'
            '<group id="2">'
            '<fragment id="3">'
            '<n id="10" p="180 100"/><n id="11" p="200 100"/><b id="20" B="10" E="11"/>'
            '</fragment>'
            '<graphic id="30" BoundingBox="179 99 201 101" GraphicType="Bracket" BracketType="SquarePair">'
            '<objecttag id="31" Name="ChemChat_Mech" Value="ts_bracket"/></graphic>'
            '<t id="32" p="204 105"><s font="3" size="10" face="64">\u2021</s>'
            '<objecttag id="33" Name="ChemChat_Mech" Value="ts_mark"/></t>'
            '</group>'
            '<arrow id="51" ArrowheadType="Solid" ArrowheadHead="Full" Tail3D="280 100 0" Head3D="340 100 0"/>'
        )
        rep = lint_cdxml(bad, rules=["mech_cycle"], style="acs")
        self.assertIn("MECH-02", _rule_ids(rep))
        fixed = apply_safe_fixes(bad, rep, rules=["mech_cycle"], style="acs")
        self.assertEqual(fixed.fixed, 1)
        self.assertNotIn("MECH-02", _rule_ids(fixed))
        self.assertTrue(ga.audit_bracket_arrow_symmetry(fixed.cdxml, max_ratio=1.35).passed)

    def test_mech03_partial_bond_noncollinear_sn2(self):
        # 120° non-collinear partial bonds at acyclic carbon
        bent = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="120 100" Element="35"/>'
            '<n id="12" p="90 82.68" Element="8"/>'
            '<b id="20" B="10" E="11" Order="1" Display="Dash"/>'
            '<b id="21" B="10" E="12" Order="1" Display="Dash"/>'
            '</fragment>'
        )
        self.assertIn("MECH-03", _rule_ids(lint_cdxml(bent, rules=["mech_cycle"])))

        linear = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="122 100" Element="35"/>'
            '<n id="12" p="78 100" Element="8"/>'
            '<b id="20" B="10" E="11" Order="1" Display="Dash"/>'
            '<b id="21" B="10" E="12" Order="1" Display="Dash"/>'
            '</fragment>'
        )
        self.assertNotIn("MECH-03", _rule_ids(lint_cdxml(linear, rules=["mech_cycle"])))

    def test_mech04_cycle_and_text_pairwise_overlap_dedup(self):
        ov_xml = _doc(
            '<group id="2">'
            '<objecttag id="9" Name="ChemChat_Mech" Value="cycle_block"/>'
            '<t id="10" p="120 120"><s font="3" size="10">OA Step</s></t>'
            '<t id="11" p="124 120"><s font="3" size="10">RE Step</s></t>'
            '</group>'
        )
        rep = lint_cdxml(ov_xml, rules=["overlap", "mech_cycle"])
        self.assertIn("MECH-04", _rule_ids(rep))
        # Deduplicated: text_text_overlap should NOT double-report the exact same pair
        self.assertNotIn("text_text_overlap", _codes(rep))

    def test_mech05_curved_arrow_electron_source_validation(self):
        # 1. Launching from carbocation [C+] -> MECH-05 Error!
        from_cation = _doc(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="6" Charge="1" NumHydrogens="0"/>'
            '<n id="11" p="85.6 100"/><n id="12" p="107.2 87.5"/><n id="13" p="107.2 112.5"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/><b id="22" B="10" E="13"/>'
            '</fragment>'
            '<arrow id="40" AngularSize="-80" Tail3D="101 97 0" Head3D="140 97 0" Center3D="120 115 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertIn("MECH-05", _rule_ids(lint_cdxml(from_cation, rules=["mech_cycle"])))

        # 2. Launching from empty whitespace > 1.5 * BL away -> MECH-05 Error!
        from_void = _doc(
            '<fragment id="2"><n id="10" p="100 100" Element="8" Charge="-1"/></fragment>'
            '<arrow id="40" AngularSize="-80" Tail3D="300 300 0" Head3D="330 300 0" Center3D="315 315 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertIn("MECH-05", _rule_ids(lint_cdxml(from_void, rules=["mech_cycle"])))

        # 3. Launching from saturated neutral CH4 carbon -> MECH-05 Error!
        from_ch4 = _doc(
            '<fragment id="2"><n id="10" p="100 100" Element="6" NumHydrogens="4"/></fragment>'
            '<arrow id="40" AngularSize="-80" Tail3D="104 96 0" Head3D="140 96 0" Center3D="122 114 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertIn("MECH-05", _rule_ids(lint_cdxml(from_ch4, rules=["mech_cycle"])))

        # 4. Launching from neutral water lone pair (H2O) -> VALID!
        from_h2o = _doc(
            '<fragment id="2"><n id="10" p="100 100" Element="8" NumHydrogens="2"/></fragment>'
            '<arrow id="40" AngularSize="-80" Tail3D="105 96 0" Head3D="140 96 0" Center3D="122 114 0">'
            '<objecttag id="41" Name="ChemChat_Mech" Value="curved_arrow:2e:Full"/></arrow>'
        )
        self.assertNotIn("MECH-05", _rule_ids(lint_cdxml(from_h2o, rules=["mech_cycle"])))


# ================================================================== 7. Zero-False-Positive Sweep & IR/Budget

class TestGoldenZeroFalsePositivesAndWiring(unittest.TestCase):
    def test_zero_false_positives_across_all_8_golden_fixtures_and_5_journals(self):
        fixtures = {
            "GF-01": gb._make_gf01_cdxml(),
            "GF-02": gb._make_gf02_cdxml()[0],
            "GF-03": gb._make_gf03_cdxml(),
            "GF-04-hom": gb._make_gf04_homolysis_cdxml(),
            "GF-04-res": gb._make_gf04_resonance_cdxml(),
            "GF-05": gb._make_gf05_cdxml(),
            "GF-06": gb._make_gf06_cdxml(),
            "GF-07": gb._make_gf07_cdxml(),
        }
        # ACS baseline: 0 errors AND 0 warnings on every single fixture
        for name, xml in fixtures.items():
            with self.subTest(fixture=name, journal="acs"):
                rep = lint_cdxml(xml)
                self.assertEqual(rep.issues, [], f"{name}/acs unexpected issues: {rep.issues}")

        # 5-journal matrix across all 8 fixtures: 0 errors everywhere
        for jid in ALL_FIVE_JOURNALS:
            for name, base_xml in fixtures.items():
                with self.subTest(fixture=name, journal=jid):
                    styled = apply_style_to_cdxml(base_xml, jid, scope="all").cdxml
                    rep = lint_cdxml(styled, style=jid)
                    self.assertEqual(rep.error_count, 0, f"{name}/{jid} errors: {rep.issues}")

    def test_zero_false_positives_across_all_6_coord_templates(self):
        cases = (
            ("square_planar", {"metal": "Pd", "ligands": ["PPh3", "Cl", "Cl", "PPh3"], "dative": "auto"}),
            ("octahedral", {"metal": "Ru", "ligands": ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"], "dative": [0, 2]}),
            ("tetrahedral", {"center": "C", "ligands": ["Me", "H", "Cl", "Br"], "bond_displays": ["", "Wavy", "WedgeBegin", "WedgedHashBegin"]}),
            ("sn2_tbp", {"center": "C", "ligands": ["HO", "Br", "H", "H", "H"]}),
            ("chair", {"c1_ax": "H", "c1_eq": "Me", "show_ax_eq": True}),
            ("metalloporphyrin", {"metal": "Fe", "meso_substituent": "Ph"}),
        )
        for tpl, params in cases:
            with self.subTest(template=tpl):
                xml, _ = build_cdxml([build_coord_template(tpl, params)], style="ACS 1996")
                rep = lint_cdxml(xml)
                self.assertEqual(rep.issues, [], f"{tpl}: {rep.issues}")

    def test_ir_rule_groups_report_format_and_tool_budget(self):
        for g in ("valence", "topology", "label", "overlap", "style_pub", "bond_geom",
                  "label_iupac", "valence_iupac", "charge_stereo", "mech_cycle", "step_balance", "all"):
            self.assertIn(g, LINT_RULES)

        ir = LinterIR.from_dict({"rules": ["style_pub", "mech_cycle", "balance"], "check_balance": True, "style": "acs"})
        self.assertEqual(ir.rules, ["style_pub", "mech_cycle", "step_balance"])
        self.assertTrue(ir.check_balance)
        self.assertEqual(ir.style, "acs")

        with self.assertRaises(IRValidationError):
            LinterIR.from_dict({"rules": ["nonexistent_rule"]})

        # format_lint_report displays [RULE_ID]
        bad_xml = _doc('<t id="10" p="100 100"><s font="3" size="10">SN\u2082</s></t>')
        rep = lint_cdxml(bad_xml, rules=["label_iupac"])
        txt = format_lint_report(rep)
        self.assertIn("[GR2-07]", txt)

        # Tool limit & compact budget redlines
        self.assertLessEqual(len(agent.TOOLS), 15)
        full_chars = len(agent.SYSTEM) + len(json.dumps(agent._tools_openai(compact=False), ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(agent._tools_openai(compact=True), ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


if __name__ == "__main__":
    unittest.main()

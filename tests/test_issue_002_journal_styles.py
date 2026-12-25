"""ISSUE-002 回归测试：一键期刊样式规范化（Journal Style Presets）。

覆盖：
  1. 标准库 JSON 样式配置加载、用户扩展覆盖与严格/兼容查询接口；
  2. StyleFormatIR 校验与 agent.format_style 工具路由；
  3. CDXML DOM 局部/全局样式规范化：
     - 选区模式严禁修改 <CDXML> 根节点属性（根节点隔离）；
     - 质心锚定键长缩放 + 立体键/连接拓扑保护 + 内嵌原子标签 <t> 坐标与 BoundingBox 同步；
     - 化学式上下标（face="96" / 电荷 face="64"）及非化学式文本反例保护；
     - 自定义大字号标题保护、同行基线居中对齐与箭头 >= 8pt 安全间距；
     - 真实 ChemDraw 风格 CDXML（XML/DOCTYPE 头、未知属性、objecttag、max_id+1）Round-trip；
  4. ComPort.restore_snapshot 剥离 XML/DOCTYPE 头边界；
  5. Runner + DrawSession + ComPort + FakeApp + PanelController 单步 Undo 与空画布/未知期刊异常拦截。
"""
import json
import math
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.ir import IRValidationError, StyleFormatIR, style_format_from_plan
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header, max_numeric_id
from chemchat.styles import (
    STYLE_PRESETS,
    get_style,
    reload_styles,
    resolve_style,
    supported_style_names,
)
from chemchat.ui.controller import PanelController
from fakecom import FakeApp


SAMPLE_ROUNDTRIP_CDXML = (
    '<?xml version="1.0" encoding="UTF-8" ?>\n'
    '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
    '<CDXML CreationProgram="ChemDraw 22.2" BondLength="14.4" LineWidth="0.6" BoldWidth="2.0" '
    'BondSpacing="18.0" HashSpacing="2.5" MarginWidth="1.6" LabelFont="3" LabelSize="10" '
    'CaptionFont="3" CaptionSize="10" CustomAttr="keep_me">\n'
    '<colortable><color id="2" r="1" g="0" b="0"/></colortable>\n'
    '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
    '<page id="10" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">\n'
    '  <t id="15" p="270.00 32.00" Justification="Center"><s font="3" size="16" face="1">Synthesis of Target 1</s></t>\n'
    '  <group id="20">\n'
    '    <fragment id="21" BoundingBox="50.00 100.00 80.00 120.00" Z="1">\n'
    '      <n id="22" p="50.00 100.00" Z="2"/>\n'
    '      <n id="23" p="64.40 100.00" Element="7" NumHydrogens="2" LabelDisplay="Auto" Z="3">\n'
    '        <t id="24" p="64.40 103.60" BoundingBox="60.40 96.60 72.40 106.60" LabelJustification="Left">'
    '<s font="3" size="10" face="96">NH2</s></t>\n'
    '      </n>\n'
    '      <n id="25" p="50.00 114.40" Element="8" NumHydrogens="1" Z="4"/>\n'
    '      <b id="26" B="22" E="23" Order="1" Display="WedgeBegin" Z="5"/>\n'
    '      <b id="27" B="22" E="25" Order="1" Display="WedgedHashBegin" Z="6"/>\n'
    '      <objecttag id="28" Name="CustomTag" Value="keep"/>\n'
    '    </fragment>\n'
    '    <t id="29" p="57.20 132.00" Justification="Center"><s font="3" size="10" face="1">Compound A</s></t>\n'
    '  </group>\n'
    '  <arrow id="30" BoundingBox="85.00 112.00 155.00 112.00" Head3D="155.00 112.00 0" Tail3D="85.00 112.00 0" '
    'ArrowheadType="Solid" ArrowheadHead="Full"/>\n'
    '  <t id="31" p="120.00 96.00" Justification="Center"><s font="3" size="10" face="0">CH2Cl2, 20 °C, 2 h, 88%</s></t>\n'
    '  <t id="32" p="120.00 128.00" Justification="Center"><s font="3" size="10" face="0">SO4^2-, Fe3+, Step 1, 3a</s></t>\n'
    '  <group id="40">\n'
    '    <fragment id="41" BoundingBox="180.00 118.00 194.40 118.00">\n'
    '      <n id="42" p="180.00 118.00"/>\n'
    '      <n id="43" p="194.40 118.00"/>\n'
    '      <b id="44" B="42" E="43" Order="1"/>\n'
    '    </fragment>\n'
    '    <t id="45" p="187.20 140.00" Justification="Center"><s font="3" size="10" face="1">Product B</s></t>\n'
    '  </group>\n'
    '</page>\n'
    '</CDXML>\n'
)


def _bond_len(frag: ET.Element, b_idx: int = 0) -> float:
    nodes = {n.get("id"): [float(v) for v in n.get("p").split()[:2]] for n in frag.findall("n")}
    b = frag.findall("b")[b_idx]
    p1, p2 = nodes[b.get("B")], nodes[b.get("E")]
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


class TestStyleConfigAndIR(unittest.TestCase):
    def tearDown(self):
        reload_styles(include_user=False)

    def test_json_presets_and_user_override(self):
        reload_styles(include_user=False)
        self.assertIn("acs", STYLE_PRESETS)
        self.assertIn("rsc", STYLE_PRESETS)
        self.assertIn("wiley", STYLE_PRESETS)
        self.assertIn("nature", STYLE_PRESETS)
        self.assertEqual(resolve_style("ACS Document 1996").id, "acs")
        self.assertEqual(resolve_style("Angewandte").id, "wiley")
        self.assertIsNone(resolve_style("Unknown Journal XYZ"))
        self.assertEqual(get_style("Unknown Journal XYZ").id, "acs")

        with tempfile.TemporaryDirectory() as tmp:
            custom_path = pathlib.Path(tmp) / "styles.json"
            custom_path.write_text(
                json.dumps({
                    "presets": [
                        {
                            "id": "orglett_custom",
                            "name": "OrgLett Custom",
                            "aliases": ["orglett2"],
                            "bond_length": 16.5,
                            "line_width": 0.65,
                            "bold_width": 2.1,
                            "bond_spacing": 18.0,
                            "hash_spacing": 2.6,
                            "margin_width": 1.7,
                            "font_name": "Helvetica",
                            "label_size": 9.5,
                            "caption_size": 9.5,
                        }
                    ]
                }),
                encoding="utf-8",
            )
            reload_styles(extra_paths=[custom_path], include_user=False)
            custom = resolve_style("orglett2")
            self.assertIsNotNone(custom)
            self.assertEqual(custom.name, "OrgLett Custom")
            self.assertEqual(custom.bond_length, 16.5)
            self.assertEqual(custom.font_name, "Helvetica")
            self.assertIn("OrgLett Custom", supported_style_names())

    def test_style_format_ir_and_agent_routing(self):
        ir = StyleFormatIR.from_dict({"style": "RSC", "scope": "selection", "align": True, "format_formulas": True})
        ir.validate()
        self.assertEqual(ir.to_dict()["scope"], "selection")

        with self.assertRaises(IRValidationError):
            StyleFormatIR.from_dict({"style": "", "scope": "auto"})
        with self.assertRaises(IRValidationError):
            StyleFormatIR.from_dict({"style": "RSC", "scope": "invalid_scope"})

        tool_names = [t["name"] for t in agent.TOOLS]
        self.assertIn("format_style", tool_names)

        def fake_chat(msgs, api_key, model, tools):
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_style_1",
                            "function": {
                                "name": "format_style",
                                "arguments": json.dumps({"style": "Wiley", "scope": "auto"}),
                            },
                        }],
                    }
                }]
            }

        res = agent.plan("按 Wiley 规范整理画布", api_key="sk-test", chat_fn=fake_chat)
        parsed = style_format_from_plan(res["plan"])
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.style, "Wiley")
        self.assertEqual(parsed.scope, "auto")


class TestStyleApplyDOM(unittest.TestCase):
    def test_full_canvas_roundtrip_scaling_and_embedded_label_sync(self):
        report = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "rsc")
        self.assertEqual(report.scope_applied, "all")

        # 保留 XML/DOCTYPE 头
        header, body = extract_xml_header(report.cdxml)
        self.assertIn("<?xml", header)
        self.assertIn("<!DOCTYPE CDXML", header)

        root = ET.fromstring(body)
        # 全画布模式同步更新 <CDXML> 根节点属性（RSC 原生 .cds 基准：12.2pt / 0.45pt）
        self.assertEqual(root.get("BondLength"), "12.2")
        self.assertEqual(root.get("LineWidth"), "0.45")
        self.assertEqual(root.get("CustomAttr"), "keep_me")

        # 保留未知属性与 <objecttag>
        frag1 = next(f for f in root.iter("fragment") if f.get("id") == "21")
        self.assertEqual(frag1.get("Z"), "1")
        self.assertIsNotNone(frag1.find("objecttag"))
        self.assertAlmostEqual(_bond_len(frag1, 0), 12.2, places=2)
        self.assertAlmostEqual(_bond_len(frag1, 1), 12.2, places=2)

        # 立体键与拓扑完全保留
        bonds = frag1.findall("b")
        self.assertEqual(bonds[0].get("Display"), "WedgeBegin")
        self.assertEqual(bonds[1].get("Display"), "WedgedHashBegin")

        # 质心锚定验证（关闭同行对齐时，三个原子 x/y 质心严格不变）
        rep_no_align = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "rsc", align=False)
        root_na = ET.fromstring(extract_xml_header(rep_no_align.cdxml)[1])
        frag1_na = next(f for f in root_na.iter("fragment") if f.get("id") == "21")
        orig_root = ET.fromstring(extract_xml_header(SAMPLE_ROUNDTRIP_CDXML)[1])
        orig_frag1 = next(f for f in orig_root.iter("fragment") if f.get("id") == "21")
        orig_pts = [[float(v) for v in n.get("p").split()[:2]] for n in orig_frag1.findall("n")]
        new_pts = [[float(v) for v in n.get("p").split()[:2]] for n in frag1_na.findall("n")]
        self.assertAlmostEqual(sum(p[0] for p in orig_pts) / 3, sum(p[0] for p in new_pts) / 3, places=1)
        self.assertAlmostEqual(sum(p[1] for p in orig_pts) / 3, sum(p[1] for p in new_pts) / 3, places=1)

        # 细节防坑 #3：缩放 <n> 坐标时同步平移内嵌原子标签 <t> 的 p 与 BoundingBox
        n23_orig = next(n for n in orig_frag1.findall("n") if n.get("id") == "23")
        n23_new = next(n for n in frag1_na.findall("n") if n.get("id") == "23")
        t24_orig = n23_orig.find("t")
        t24_new = n23_new.find("t")
        n_dx = float(n23_new.get("p").split()[0]) - float(n23_orig.get("p").split()[0])
        n_dy = float(n23_new.get("p").split()[1]) - float(n23_orig.get("p").split()[1])
        t_dx = float(t24_new.get("p").split()[0]) - float(t24_orig.get("p").split()[0])
        t_dy = float(t24_new.get("p").split()[1]) - float(t24_orig.get("p").split()[1])
        self.assertAlmostEqual(n_dx, t_dx, places=2)
        self.assertAlmostEqual(n_dy, t_dy, places=2)
        bb_orig = [float(v) for v in t24_orig.get("BoundingBox").split()]
        bb_new = [float(v) for v in t24_new.get("BoundingBox").split()]
        self.assertAlmostEqual(bb_new[0] - bb_orig[0], n_dx, places=2)
        self.assertAlmostEqual(bb_new[1] - bb_orig[1], n_dy, places=2)

    def test_selection_mode_root_isolation_and_non_target_untouched(self):
        # 仅选中 group id="40" (Product B)，对它应用 Adv. Synth. Catal. (17.0pt, Times New Roman 标题)
        sel_xml = (
            '<CDXML><page>'
            '<group id="40"><fragment id="41"><n id="42" p="180.00 118.00"/>'
            '<n id="43" p="194.40 118.00"/><b id="44" B="42" E="43" Order="1"/></fragment></group>'
            '</page></CDXML>'
        )
        orig_max_id = max_numeric_id(ET.fromstring(extract_xml_header(SAMPLE_ROUNDTRIP_CDXML)[1]))
        report = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "adv_synth_catal", selection_cdxml=sel_xml, scope="selection")
        self.assertEqual(report.scope_applied, "selection")

        root = ET.fromstring(extract_xml_header(report.cdxml)[1])
        # 细节防坑 #1：选区模式严禁修改 <CDXML> 根节点属性
        self.assertEqual(root.get("BondLength"), "14.4")
        self.assertEqual(root.get("LabelFont"), "3")
        self.assertEqual(root.get("CaptionSize"), "10")

        # 新增 <font>（Times New Roman）必须使用 max_id + 1
        asc_cap_font = next(f for f in root.find("fonttable").findall("font") if f.get("name") == "Times New Roman")
        self.assertGreater(int(asc_cap_font.get("id")), orig_max_id)

        # 未选中的 fragment id="21" 保持原键长 14.4pt 与原属性，零改动
        frag1 = next(f for f in root.iter("fragment") if f.get("id") == "21")
        self.assertAlmostEqual(_bond_len(frag1, 0), 14.4, places=2)

        # 选中的 fragment id="41" 变为 17.0pt 且标题文本字体变为 Times New Roman
        frag2 = next(f for f in root.iter("fragment") if f.get("id") == "41")
        self.assertAlmostEqual(_bond_len(frag2, 0), 17.0, places=2)
        t45 = next(t for t in root.iter("t") if t.get("id") == "45")
        self.assertEqual(t45.find("s").get("font"), asc_cap_font.get("id"))

    def test_formula_formatting_and_negative_exclusions(self):
        # 细节防坑 #2：化学式上下标 + 非化学式反例保护
        report = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "acs", format_formulas=True)
        root = ET.fromstring(extract_xml_header(report.cdxml)[1])

        t31 = next(t for t in root.iter("t") if t.get("id") == "31")
        runs31 = [(s.text, s.get("face")) for s in t31.findall("s")]
        # CH2Cl2 的数字 2 显式标为 face="32" 下标，其余 ", 20 °C, 2 h, 88%" 均为 face="0"
        self.assertEqual(
            runs31,
            [("CH", "0"), ("2", "32"), ("Cl", "0"), ("2", "32"), (", 20 °C, 2 h, 88%", "0")],
        )

        t32 = next(t for t in root.iter("t") if t.get("id") == "32")
        runs32 = [(s.text, s.get("face")) for s in t32.findall("s")]
        self.assertIn(("SO", "0"), runs32)
        self.assertIn(("4", "32"), runs32)
        self.assertIn(("2\u2212", "64"), runs32)
        self.assertTrue(any("Fe" in txt and fc == "0" for txt, fc in runs32))
        self.assertIn(("3+", "64"), runs32)
        # Step 1 与 3a 严禁被误标为 face="32" / "64" / "96"
        tail_non_formula = "".join(txt for txt, fc in runs32 if fc == "0")
        self.assertIn("Step 1", tail_non_formula)
        self.assertIn("3a", tail_non_formula)
        for txt, fc in runs32:
            if "Step" in txt or "3a" in txt:
                self.assertEqual(fc, "0")

        # 额外反例集合测试：10%、1.5 equiv、Scheme 1、1,2-Dibromoethane
        neg_cdxml = (
            '<CDXML CaptionSize="10"><fonttable><font id="3" name="Arial"/></fonttable><page>'
            '<t id="2" p="50 50"><s font="3" size="10" face="0">10%, 1.5 equiv, Scheme 1, 1,2-Dibromoethane</s></t>'
            '</page></CDXML>'
        )
        neg_rep = apply_style_to_cdxml(neg_cdxml, "acs", format_formulas=True)
        self.assertEqual(neg_rep.formulas_formatted, 0)
        neg_root = ET.fromstring(extract_xml_header(neg_rep.cdxml)[1])
        neg_s = neg_root.find(".//t/s")
        self.assertEqual(neg_s.get("face"), "0")

        # 括号内有机示性式（含 (ClCH2CH2COCl)、(CH3)3COK、(i-Pr)2NEt、Pd(PPh3)4、CH2=CHCN）下标全识别为 face="32"
        condensed_cdxml = (
            '<CDXML CaptionSize="10"><fonttable><font id="3" name="Arial"/></fonttable><page>'
            '<t id="2" p="50 50"><s font="3" size="10">(ClCH2CH2COCl), (CH3)3COK, (i-Pr)2NEt, Pd(PPh3)4, CH2=CHCN, 0 °C, 96% ee, 2.0 equiv</s></t>'
            '</page></CDXML>'
        )
        cond_rep = apply_style_to_cdxml(condensed_cdxml, "acs", format_formulas=True)
        cond_root = ET.fromstring(extract_xml_header(cond_rep.cdxml)[1])
        cond_runs = [(s.text, s.get("face")) for s in cond_root.find(".//t").findall("s")]
        subscripts = [txt for txt, fc in cond_runs if fc == "32"]
        self.assertEqual(subscripts, ["2", "2", "3", "3", "2", "3", "4", "2"])
        self.assertIn(("ee", "2"), cond_runs)
        non_formula_tail = "".join(txt for txt, fc in cond_runs[-3:] if fc in ("0", "2"))
        self.assertIn("0 °C, 96% ee, 2.0 equiv", non_formula_tail)

    def test_title_protection_and_row_alignment_with_arrow_clearance(self):
        # 默认保留大字号标题 16pt；对齐同行并确保箭头左右 >= 8pt 间距
        rep_keep = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "nature", reset_all_text=False)
        root_keep = ET.fromstring(extract_xml_header(rep_keep.cdxml)[1])
        title_t = next(t for t in root_keep.iter("t") if t.get("id") == "15")
        self.assertEqual(title_t.find("s").get("size"), "16")
        self.assertGreaterEqual(rep_keep.titles_preserved, 1)

        # 验证箭头与左右相邻对象间距 >= 8pt 且同行居中对齐
        arrow = next(a for a in root_keep.iter("arrow") if a.get("id") == "30")
        arrow_left = float(arrow.get("Tail3D").split()[0])
        arrow_right = float(arrow.get("Head3D").split()[0])
        arrow_cy = float(arrow.get("Head3D").split()[1])
        frag1 = next(f for f in root_keep.iter("fragment") if f.get("id") == "21")
        frag1_right = max(float(n.get("p").split()[0]) for n in frag1.findall("n"))
        frag2 = next(f for f in root_keep.iter("fragment") if f.get("id") == "41")
        frag2_left = min(float(n.get("p").split()[0]) for n in frag2.findall("n"))
        frag2_cy = sum(float(n.get("p").split()[1]) for n in frag2.findall("n")) / 2.0
        self.assertGreaterEqual(arrow_left - frag1_right, 7.9)
        self.assertGreaterEqual(frag2_left - arrow_right, 7.9)
        self.assertAlmostEqual(frag2_cy, arrow_cy, places=1)

        # reset_all_text=True 时覆盖大字号标题（Nature Research 原生基准 6pt）
        rep_reset = apply_style_to_cdxml(SAMPLE_ROUNDTRIP_CDXML, "nature", reset_all_text=True)
        root_reset = ET.fromstring(extract_xml_header(rep_reset.cdxml)[1])
        title_reset = next(t for t in root_reset.iter("t") if t.get("id") == "15")
        self.assertEqual(title_reset.find("s").get("size"), "6")

    def test_multistep_reaction_group_preserves_rows_and_excludes_mol_percent(self):
        # 复现真实 ChemDraw 23 导出的 5 步反应路线（单 <group> 内含多行 <fragment>/<arrow>/<graphic>/<t>）
        rxn_cdxml = (
            '<?xml version="1.0" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "https://static.chemistry.revvitycloud.com/cdxml/CDXML.dtd" >\n'
            '<CDXML BondLength="14.40" LineWidth="0.60" BoldWidth="2" LabelFont="3" LabelSize="10" '
            'CaptionFont="3" CaptionSize="10">\n'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
            '<page id="600" BoundingBox="0 0 1080 1440" WidthPages="2" HeightPages="2">\n'
            '<group id="404" BoundingBox="92 500 480 1200">\n'
            '  <fragment id="405" BoundingBox="100 513 125 543"><n id="406" p="100 520"/><n id="407" p="114.4 520"/><b id="408" B="406" E="407" Order="1"/></fragment>\n'
            '  <t id="576" p="112 575" Justification="Center"><s font="3" size="10" face="1">Benzene</s></t>\n'
            '  <graphic id="318" SupersededBy="604" BoundingBox="340 528 150 528" GraphicType="Line" ArrowType="FullHead"/>\n'
            '  <arrow id="604" BoundingBox="150 526 340 530" Head3D="340 528 0" Tail3D="150 528 0" Center3D="380 710 0" MajorAxisEnd3D="570 710 0" MinorAxisEnd3D="380 800 0"/>\n'
            '  <t id="319" p="245 512" Justification="Center"><s font="3" size="10">3-chloropropionyl chloride (ClCH2CH2COCl)</s></t>\n'
            '  <t id="577" p="245 522" Justification="Center"><s font="3" size="10">AlCl3</s></t>\n'
            '  <t id="578" p="245 540" Justification="Center"><s font="3" size="10">CH2Cl2, 0 °C, 2 h</s></t>\n'
            '  <fragment id="418" BoundingBox="361 502 444 550"><n id="419" p="365 520"/><n id="420" p="379.4 520"/><b id="421" B="419" E="420" Order="1"/></fragment>\n'
            '  <t id="348" p="406 575" Justification="Center"><s font="3" size="10" face="1">3-chloropropiophenone</s></t>\n'
            '  <graphic id="595" SupersededBy="605" BoundingBox="186 677 100 677" GraphicType="Line" ArrowType="FullHead"/>\n'
            '  <arrow id="605" BoundingBox="100 674 186 678" Head3D="186 677 0" Tail3D="100 677 0" Center3D="204 934 0"/>\n'
            '  <t id="352" p="143 661" Justification="Center"><s font="3" size="10">(S)-CBS (5 mol%)</s></t>\n'
            '  <t id="353" p="143 670" Justification="Center"><s font="3" size="10">BH3·THF</s></t>\n'
            '  <t id="581" p="143 698" Justification="Center"><s font="3" size="10">94%, 96% ee</s></t>\n'
            '  <fragment id="440" BoundingBox="233 650 317 699"><n id="441" p="235 677"/><n id="442" p="249.4 677"/><b id="443" B="441" E="442" Order="1"/></fragment>\n'
            '  <t id="582" p="278 724" Justification="Center"><s font="3" size="10" face="1">(S)-3-chloro-1-phenylpropan-1-ol</s></t>\n'
            '  <arrow id="608" BoundingBox="245 1120 352 1124" Head3D="352 1122 0" Tail3D="245 1122 0"/>\n'
            '  <t id="587" p="298 1110" Justification="Center"><s font="3" size="10">MeNH2 (40% aq.)</s></t>\n'
            '  <t id="592" p="298 1132" Justification="Center"><s font="3" size="10">NaH (1.5 equiv)</s></t>\n'
            '  <t id="593" p="298 1142" Justification="Center"><s font="3" size="10">DMSO, 80 °C, 4 h, 82%</s></t>\n'
            '  <fragment id="530" BoundingBox="376 1076 479 1165"><n id="531" p="380 1122"/><n id="532" p="394.4 1122"/><b id="533" B="531" E="532" Order="1"/></fragment>\n'
            '  <t id="594" p="426 1190" Justification="Center"><s font="3" size="10" face="1">(S)-fluoxetine</s></t>\n'
            '</group>\n'
            '</page>\n'
            '</CDXML>\n'
        )
        rep = apply_style_to_cdxml(rxn_cdxml, "ACS 1996")
        orig_root = ET.fromstring(extract_xml_header(rxn_cdxml)[1])
        new_root = ET.fromstring(extract_xml_header(rep.cdxml)[1])

        orig_ts = {t.get("id"): float(t.get("p").split()[1]) for t in orig_root.iter("t")}
        new_ts = {t.get("id"): t for t in new_root.iter("t")}

        # 所有文本必须留在各自反应行内（严禁坍缩堆叠到底部）
        for tid, y0 in orig_ts.items():
            y1 = float(new_ts[tid].get("p").split()[1])
            self.assertLess(abs(y1 - y0), 10.0, f"text id={tid} drifted from y={y0} to y={y1}")

        # "(S)-CBS (5 mol%)" 严禁被误标为下标/上标
        t352_runs = [(s.text, s.get("face")) for s in new_ts["352"].findall("s")]
        self.assertTrue(all(fc not in ("32", "64", "96") for _, fc in t352_runs), f"unexpected formula face in {t352_runs}")

        # "(ClCH2CH2COCl)", "AlCl3", "CH2Cl2", "BH3", "MeNH2" 数字下标正确标为 face="32"
        t319_runs = [(s.text, s.get("face")) for s in new_ts["319"].findall("s")]
        self.assertEqual(
            [txt for txt, fc in t319_runs if fc == "32"],
            ["2", "2"],
        )
        self.assertEqual(t319_runs[0][1], "0")  # "3-chloropropionyl chloride (" 里的 3 保持 face="0"
        self.assertEqual([(s.text, s.get("face")) for s in new_ts["577"].findall("s")], [("AlCl", "0"), ("3", "32")])
        t578_runs = [(s.text, s.get("face")) for s in new_ts["578"].findall("s")]
        self.assertEqual(t578_runs, [("CH", "0"), ("2", "32"), ("Cl", "0"), ("2", "32"), (", 0 °C, 2 h", "0")])
        t353_runs = [(s.text, s.get("face")) for s in new_ts["353"].findall("s")]
        self.assertEqual(t353_runs, [("BH", "0"), ("3", "32"), ("·THF", "0")])
        t587_runs = [(s.text, s.get("face")) for s in new_ts["587"].findall("s")]
        self.assertEqual(t587_runs, [("MeNH", "0"), ("2", "32"), (" (40% aq.)", "0")])
        # NaH (1.5 equiv), 94%, 96% ee, DMSO 80 °C 4 h 82% 保持普通文本
        for tid in ("581", "592", "593"):
            self.assertTrue(all(s.get("face") not in ("32", "64", "96") for s in new_ts[tid].findall("s")))


class TestComPortAndEndToEndUndo(unittest.TestCase):
    def test_com_port_restore_snapshot_strips_xml_header(self):
        fake_app = FakeApp()
        worker = ComWorker()
        port = ComPort(worker=worker, app_factory=lambda: fake_app, settle=0.0)
        try:
            port.attach()
            port.ensure_document()
            mock_data_put = MagicMock()
            orig_put = fake_app.docs[0].Objects._put

            def spy_put(mime, payload):
                mock_data_put(mime, payload)
                return orig_put(mime, payload)

            fake_app.docs[0].Objects._put = spy_put
            port.restore_snapshot(SAMPLE_ROUNDTRIP_CDXML)
            mock_data_put.assert_called_once()
            sent_mime, sent_payload = mock_data_put.call_args[0]
            self.assertEqual(sent_mime, "text/xml")
            self.assertTrue(sent_payload.startswith("<CDXML"))
            self.assertNotIn("<?xml", sent_payload)
            self.assertNotIn("<!DOCTYPE", sent_payload)
        finally:
            port.close()

    def test_com_port_restore_snapshot_compensates_recentering(self):
        from chemchat.cdxml_read import content_bounds
        fake_app = FakeApp(recenter=(540, 720))
        worker = ComWorker()
        port = ComPort(worker=worker, app_factory=lambda: fake_app, settle=0.0)
        try:
            port.attach()
            port.ensure_document()
            expected = content_bounds(SAMPLE_ROUNDTRIP_CDXML)
            port.restore_snapshot(SAMPLE_ROUNDTRIP_CDXML)
            actual = content_bounds(port.export_cdxml())
            self.assertIsNotNone(expected)
            self.assertIsNotNone(actual)
            self.assertAlmostEqual(actual.cx, expected.cx, delta=1.5)
            self.assertAlmostEqual(actual.cy, expected.cy, delta=1.5)
        finally:
            port.close()

    def test_runner_and_controller_single_step_undo_and_errors(self):
        fake_app = FakeApp(preload_cdxml=SAMPLE_ROUNDTRIP_CDXML)
        before_export = fake_app.docs[0]._export()

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=True):
                self._t, self._a = target, args

            def start(self):
                self._t(*self._a)

        class FakeView:
            def __init__(self):
                self.messages = []
                self.status = ""

            def set_status(self, s): self.status = s
            def set_busy(self, b): pass
            def show_message(self, m, level="info"): self.messages.append((m, level))
            def clear_input(self): pass
            def get_input(self): return ""
            def focus_input(self): pass
            def open_settings(self): pass
            def after(self, ms, fn): pass

        def make_port():
            return ComPort(worker=ComWorker(), app_factory=lambda: fake_app, settle=0.0)

        def fake_plan_rsc(req, api_key, model, log=None, **kw):
            return {
                "text": "",
                "plan": {
                    "action": "format_style",
                    "format_style": {"style": "RSC", "scope": "auto"},
                    "notes": "已按 RSC 规范整理",
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            view = FakeView()
            ctrl = PanelController(
                view,
                {"out_dir": tmp},
                runner_factory=lambda cfg, emit: Runner(cfg, port_factory=make_port, plan_fn=fake_plan_rsc, emit=emit),
                thread_factory=SyncThread,
            )
            ctrl.api_key = "sk-test"
            self.assertTrue(ctrl.submit("按 RSC 规范整理当前画布"))
            ctrl.pump()

            self.assertTrue(ctrl.last_result.ok)
            self.assertIn("已应用于全画布", ctrl.last_result.summary)
            self.assertEqual(len(ctrl.undo_stack), 1)
            styled_export = fake_app.docs[0]._export()
            self.assertIn('BondLength="12.2"', styled_export)

            # 单步 Undo 完整恢复到规范化前状态
            self.assertTrue(ctrl.undo())
            ctrl.pump()
            self.assertTrue(ctrl.last_result.ok)
            self.assertEqual(len(ctrl.undo_stack), 0)
            restored_export = fake_app.docs[0]._export()
            self.assertEqual(
                ET.fromstring(restored_export).get("BondLength"),
                ET.fromstring(before_export).get("BondLength"),
            )

            # 未知期刊名：友好报错并询问是否改用 ACS 1996，且不入撤销栈
            def fake_plan_unknown(req, api_key, model, log=None, **kw):
                return {"text": "", "plan": {"action": "format_style", "format_style": {"style": "Cell Press"}}}

            ctrl_bad = PanelController(
                view,
                {"out_dir": tmp},
                runner_factory=lambda cfg, emit: Runner(cfg, port_factory=make_port, plan_fn=fake_plan_unknown, emit=emit),
                thread_factory=SyncThread,
            )
            ctrl_bad.api_key = "sk-test"
            ctrl_bad.submit("按 Cell Press 格式化")
            ctrl_bad.pump()
            self.assertFalse(ctrl_bad.last_result.ok)
            self.assertIn("ACS 1996", ctrl_bad.last_result.summary)
            self.assertEqual(len(ctrl_bad.undo_stack), 0)

            # 空画布：友好报错，不写入撤销栈
            empty_app = FakeApp()
            ctrl_empty = PanelController(
                view,
                {"out_dir": tmp},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    port_factory=lambda: ComPort(worker=ComWorker(), app_factory=lambda: empty_app, settle=0.0),
                    plan_fn=fake_plan_rsc,
                    emit=emit,
                ),
                thread_factory=SyncThread,
            )
            ctrl_empty.api_key = "sk-test"
            ctrl_empty.submit("按 RSC 格式化")
            ctrl_empty.pump()
            self.assertFalse(ctrl_empty.last_result.ok)
            self.assertIn("为空", ctrl_empty.last_result.summary)
            self.assertEqual(len(ctrl_empty.undo_stack), 0)


class TestStereochemistryPreservationAndCIPGuard(unittest.TestCase):
    def test_describe_reports_cip_and_resolve_autocorrects_inverted_enantiomer(self):
        from rdkit import Chem
        from chemchat.chem2d import RefPool, cip_labels, depict, describe
        from chemchat.cdxml import build_cdxml
        from chemchat.compounds import Compound, resolve
        from chemchat.selfcheck import cdxml_to_molblocks

        self.assertEqual(describe("O[C@@H](CCCl)c1ccccc1")["cip"], "S")
        self.assertEqual(describe("O[C@H](CCCl)c1ccccc1")["cip"], "R")

        # 离线模式：LLM 若写反手性 (R) 的 SMILES 但名称标明 (S)-，resolve 自动纠正为 (S)
        c_cl = resolve(
            Compound(query="(S)-3-chloro-1-phenylpropan-1-ol", smiles="O[C@H](CCCl)c1ccccc1"),
            use_pubchem=False,
        )
        self.assertEqual(cip_labels(c_cl.smiles), "S")
        self.assertTrue(any("自动纠正" in w for w in c_cl.warnings))

        c_i = resolve(
            Compound(query="(S)-3-iodo-1-phenylpropan-1-ol", smiles="O[C@H](CCI)c1ccccc1"),
            use_pubchem=False,
        )
        self.assertEqual(cip_labels(c_i.smiles), "S")

        # 在线交叉验证模式：若 PubChem 预取有正确 (S) 构型，优先采纳 PubChem 构型
        prefetched = {
            "(s)-3-chloro-1-phenylpropan-1-ol": ("C1=CC=C(C=C1)[C@H](CCCl)O", 2777894),
        }
        c_pub = resolve(
            Compound(query="(S)-3-chloro-1-phenylpropan-1-ol", smiles="O[C@H](CCCl)c1ccccc1"),
            use_pubchem=True,
            prefetched=prefetched,
        )
        self.assertEqual(cip_labels(c_pub.smiles), "S")
        self.assertIn("PubChem CID 2777894", c_pub.source)

        # 端到端出图 + ACS 1996 样式规范化 + 回读校验：全部 4 个 (S) 手性中间体/产物保持精确 (S) 与立体键
        pool = RefPool()
        chiral_specs = [
            ("(S)-3-chloro-1-phenylpropan-1-ol", c_cl.smiles),
            ("(S)-3-iodo-1-phenylpropan-1-ol", c_i.smiles),
            ("(S)-3-(methylamino)-1-phenylpropan-1-ol", "CNCC[C@H](O)c1ccccc1"),
            ("(S)-fluoxetine", "CNCC[C@H](Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
        ]
        mols = []
        for qname, smi in chiral_specs:
            dep = depict(smi, name=qname, ref=pool.pick(smi))
            pool.add(dep)
            mols.append(dep.mol2d)

        cdxml_raw, _ = build_cdxml(mols, style="acs")
        styled = apply_style_to_cdxml(cdxml_raw, "ACS 1996")
        blocks = cdxml_to_molblocks(extract_xml_header(styled.cdxml)[1])
        self.assertEqual(len(blocks), 4)
        for (qname, _), mb in zip(chiral_specs, blocks):
            m = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=True)
            self.assertIsNotNone(m, qname)
            self.assertEqual(cip_labels(Chem.MolToSmiles(m, isomericSmiles=True)), "S", qname)

    def test_wrong_formula_smiles_replaced_by_pubchem_and_5step_fluoxetine_all_S(self):
        from rdkit import Chem
        from chemchat.chem2d import cip_labels
        from chemchat.compounds import Compound, resolve
        from chemchat.options import RenderOptions
        from chemchat.prepare import prepare_units
        from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
        from chemchat.selfcheck import cdxml_to_molblocks

        # 模拟 LLM 手写错分子式 (C9H13NO 少一个 CH2) 但给出正确名称：应自动采用 PubChem C10H15NO (S) 结构
        prefetched = {
            "(s)-3-chloro-1-phenylpropan-1-ol": ("C1=CC=C(C=C1)[C@H](CCCl)O", 2777894),
            "(s)-3-iodo-1-phenylpropan-1-ol": ("C1=CC=C(C=C1)[C@H](CCI)O", 14476876),
            "(s)-3-(methylamino)-1-phenylpropan-1-ol": ("CNCC[C@@H](C1=CC=CC=C1)O", 7439089),
            "(s)-fluoxetine": ("CNCC[C@@H](C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F", 1548968),
        }
        c4 = resolve(
            Compound(query="(S)-3-(methylamino)-1-phenylpropan-1-ol", smiles="CNC[C@H](O)c1ccccc1"),
            use_pubchem=True,
            prefetched=prefetched,
        )
        self.assertEqual(c4.info["formula"], "C10H15NO")
        self.assertEqual(cip_labels(c4.smiles), "S")
        self.assertIn("PubChem CID 7439089", c4.source)

        # 完整 5 步 (S)-Fluoxetine 路线经 prepare_units + plan_reaction_layout + ACS 1996 后全手性中心必须为 (S)
        # 故意给第 2、3 步传入写反的 (R) SMILES，验证自动纠正 + MCS 对齐 + ACS 1996 后全部保持 (S)
        cmps = [
            Compound(query="Benzene", smiles="c1ccccc1"),
            Compound(query="3-chloropropionyl chloride", smiles="O=C(Cl)CCCl"),
            Compound(query="3-chloropropiophenone", smiles="O=C(CCCl)c1ccccc1"),
            Compound(query="(S)-3-chloro-1-phenylpropan-1-ol", smiles="O[C@H](CCCl)c1ccccc1"),
            Compound(query="(S)-3-iodo-1-phenylpropan-1-ol", smiles="O[C@H](CCI)c1ccccc1"),
            Compound(query="(S)-3-(methylamino)-1-phenylpropan-1-ol", smiles="CNCC[C@H](O)c1ccccc1"),
            Compound(query="4-chlorobenzotrifluoride", smiles="FC(F)(F)c1ccc(Cl)cc1"),
            Compound(query="(S)-fluoxetine", smiles="CNCC[C@H](Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
        ]
        units, errs = prepare_units(cmps, RenderOptions(use_pubchem=False, style="ACS 1996"))
        self.assertEqual(errs, [])
        u_map = {u.query: u for u in units}
        pw = ReactionPathwayScheme(steps=[
            ReactionStepSpec([u_map["Benzene"], u_map["3-chloropropionyl chloride"]], [u_map["3-chloropropiophenone"]], ["AlCl3"], ["CH2Cl2, 0 °C, 2 h"], "90%"),
            ReactionStepSpec([u_map["3-chloropropiophenone"]], [u_map["(S)-3-chloro-1-phenylpropan-1-ol"]], ["(S)-CBS (5 mol%)", "BH3·THF"], ["THF, 0 °C, 1 h"], "94%, 96% ee"),
            ReactionStepSpec([u_map["(S)-3-chloro-1-phenylpropan-1-ol"]], [u_map["(S)-3-iodo-1-phenylpropan-1-ol"]], ["NaI (2.0 equiv)"], ["acetone, reflux, 6 h"], "92%"),
            ReactionStepSpec([u_map["(S)-3-iodo-1-phenylpropan-1-ol"]], [u_map["(S)-3-(methylamino)-1-phenylpropan-1-ol"]], ["MeNH2 (40% aq.)"], ["EtOH, 60 °C, 8 h"], "86%"),
            ReactionStepSpec([u_map["(S)-3-(methylamino)-1-phenylpropan-1-ol"], u_map["4-chlorobenzotrifluoride"]], [u_map["(S)-fluoxetine"]], ["NaH (1.5 equiv)"], ["DMSO, 80 °C, 4 h"], "82%"),
        ])
        _, raw_cdxml, _ = plan_reaction_layout(pw, style="ACS 1996")
        styled = apply_style_to_cdxml(raw_cdxml, "ACS 1996")
        root = ET.fromstring(extract_xml_header(styled.cdxml)[1])
        blocks = cdxml_to_molblocks(extract_xml_header(styled.cdxml)[1])
        chiral_blocks = []
        for b in blocks:
            m = Chem.MolFromMolBlock(b, sanitize=True, removeHs=True)
            centers = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
            if centers:
                chiral_blocks.append((Chem.MolToSmiles(m, isomericSmiles=True), centers))
        self.assertEqual(len(chiral_blocks), 4)
        for smi, centers in chiral_blocks:
            self.assertEqual(len(centers), 1, smi)
            self.assertEqual(centers[0][1], "S", f"Expected (S) for {smi}, got {centers}")
        # 第 2、3、4、5 步的手性键均应为 WedgedHashBegin（虚线楔形键）
        displays = [b.get("Display") for b in root.iter("b") if b.get("Display")]
        self.assertEqual(displays, ["WedgedHashBegin"] * 4)


class TestSmilesDisplayNameSeparation(unittest.TestCase):
    def test_raw_smiles_never_printed_as_canvas_caption(self):
        from unittest.mock import patch
        from chemchat.cdxml import build_cdxml
        from chemchat.compounds import Compound, is_raw_smiles_label, name_lines, resolve
        from chemchat.options import RenderOptions
        from chemchat.prepare import prepare_units

        smi = "O[C@@H](CCCl)c1ccccc1"
        self.assertTrue(is_raw_smiles_label(smi, smi))
        self.assertFalse(is_raw_smiles_label("(S)-3-chloro-1-phenylpropan-1-ol", smi))

        # 1. 仅传入 smiles 且离线：不把 SMILES 印到画布上
        c_only = resolve(Compound(smiles=smi), use_pubchem=False)
        self.assertEqual(c_only.display, "")
        self.assertEqual(name_lines(c_only), ("", ""))

        # 2. LLM 误把 SMILES 填进 query/display：自动剥离，绝不在画布打印 SMILES
        c_leak = resolve(Compound(query=smi, display=smi, smiles=smi), use_pubchem=False)
        self.assertEqual(c_leak.display, "")
        units, errs = prepare_units([c_leak], RenderOptions(use_pubchem=False))
        self.assertEqual(errs, [])
        xml, _ = build_cdxml([units[0].mol])
        self.assertNotIn(smi, xml)

        # 3. 同时传入 smiles 与可读 display：解析用 smiles，展示用可读名称
        c_named = resolve(
            Compound(display="(S)-3-chloro-1-phenylpropan-1-ol", smiles=smi),
            use_pubchem=False,
        )
        self.assertEqual(name_lines(c_named), ("(S)-3-chloro-1-phenylpropan-1-ol", ""))

        # 4. 在线模式仅给 smiles 时，通过 PubChem 反查填充可读名称
        with patch("chemchat.pubchem.fetch_name_by_smiles", return_value="(S)-3-chloro-1-phenylpropan-1-ol"):
            c_rev = resolve(Compound(smiles=smi), use_pubchem=True)
            self.assertEqual(c_rev.display, "(S)-3-chloro-1-phenylpropan-1-ol")


_LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML = (
    '<?xml version="1.0"  ?>\n'
    '<!DOCTYPE CDXML SYSTEM "https://static.chemistry.revvitycloud.com/cdxml/CDXML.dtd" >\n'
    '<CDXML CreationProgram="ChemDraw 23.1.1.3" BoundingBox="41.23 44.45 513 137.35" '
    'LabelFont="3" LabelSize="10" LabelFace="96" CaptionFont="3" CaptionSize="10" '
    'HashSpacing="2.50" MarginWidth="1.60" LineWidth="0.60" BoldWidth="2" '
    'BondLength="14.40" BondSpacing="18" ChainAngle="120" LabelJustification="Auto" '
    'CaptionJustification="Left" FractionalWidths="yes" InterpretChemically="yes">\n'
    '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
    '<page id="436" BoundingBox="0 0 627 769.80" Width="627" Height="769.80" '
    'HeightPages="1" WidthPages="2" DrawingSpace="poster">\n'
    '<group id="300" BoundingBox="41.23 44.45 513 137.35">\n'
    '  <fragment id="302" BoundingBox="46.30 50.63 107.59 98.80">'
    '<n id="303" p="50.00 76.85"/><n id="304" p="64.40 76.85"/>'
    '<n id="305" p="78.80 76.85"/><n id="306" p="93.20 76.85"/>'
    '<b id="313" B="303" E="304" Order="1"/><b id="314" B="304" E="305" Order="1"/>'
    '<b id="315" B="305" E="306" Order="1"/></fragment>\n'
    '  <fragment id="333" BoundingBox="163.89 44.45 241.26 109.60">'
    '<n id="334" p="170.00 76.85"/><n id="335" p="184.40 76.85"/>'
    '<n id="336" p="198.80 76.85"/><n id="337" p="213.20 76.85"/>'
    '<n id="338" p="227.60 76.85"/>'
    '<b id="347" B="334" E="335" Order="1"/><b id="348" B="335" E="336" Order="1"/>'
    '<b id="349" B="336" E="337" Order="1"/><b id="350" B="337" E="338" Order="1"/></fragment>\n'
    '  <fragment id="369" BoundingBox="297.46 44.45 369.54 109.60">'
    '<n id="370" p="304.00 76.85"/><n id="371" p="318.40 76.85"/>'
    '<n id="372" p="332.80 76.85"/><n id="373" p="347.20 76.85"/>'
    '<n id="374" p="361.60 76.85"/>'
    '<b id="383" B="370" E="371" Order="1"/><b id="384" B="371" E="372" Order="1"/>'
    '<b id="385" B="372" E="373" Order="1"/><b id="386" B="373" E="374" Order="1"/></fragment>\n'
    '  <fragment id="405" BoundingBox="434.12 44.45 513.00 109.60">'
    '<n id="406" p="440.00 76.85"/><n id="407" p="454.40 76.85"/>'
    '<n id="408" p="468.80 76.85"/><n id="409" p="483.20 76.85"/>'
    '<n id="410" p="497.60 76.85"/><n id="411" p="512.00 76.85"/>'
    '<b id="420" B="406" E="407" Order="1"/><b id="421" B="407" E="408" Order="1"/>'
    '<b id="422" B="408" E="409" Order="1"/><b id="423" B="409" E="410" Order="1"/>'
    '<b id="424" B="410" E="411" Order="1"/></fragment>\n'
    '  <t id="323" p="72.64 135.25" BoundingBox="41.23 126.74 104.05 137.35" Justification="Center">'
    '<s font="3" size="10" face="1">Salicylic acid</s></t>\n'
    '  <t id="327" p="133.23 66.85" BoundingBox="122.60 59.21 143.86 68.80" Justification="Center">'
    '<s font="3" size="9" face="96">Ac2O</s></t>\n'
    '  <t id="330" p="133.23 92.85" BoundingBox="124.22 85.21 142.24 94.10" Justification="Center">'
    '<s font="3" size="9">92%</s></t>\n'
    '  <t id="360" p="200.06 135.25" BoundingBox="182.84 126.91 217.29 137.20" Justification="Center">'
    '<s font="3" size="10" face="1">Aspirin</s></t>\n'
    '  <t id="365" p="266.85 66.85" BoundingBox="254.22 59.21 279.47 68.80" Justification="Center">'
    '<s font="3" size="9" face="96">SOCl2</s></t>\n'
    '  <t id="366" p="266.85 92.85" BoundingBox="247.09 85.21 286.61 94.10" Justification="Center">'
    '<s font="3" size="9">reflux, 2 h</s></t>\n'
    '  <t id="396" p="333.63 135.25" BoundingBox="302.23 126.91 365.03 137.35" Justification="Center">'
    '<s font="3" size="10" face="1">Acyl chloride</s></t>\n'
    '  <t id="400" p="401.96 66.85" BoundingBox="387.33 59.32 416.59 68.80" Justification="Center">'
    '<s font="3" size="9" face="96">MeNH2</s></t>\n'
    '  <t id="434" p="475.43 135.25" BoundingBox="460.14 126.91 490.71 135.35" Justification="Center">'
    '<s font="3" size="10" face="1">Amide</s></t>\n'
    '  <graphic id="326" SupersededBy="437" BoundingBox="155.28 76.85 111.18 76.85" GraphicType="Line" ArrowType="FullHead" HeadSize="1000"/>\n'
    '  <graphic id="363" SupersededBy="438" BoundingBox="288.85 74.65 244.85 74.65" GraphicType="Line" ArrowType="HalfHead" HeadSize="1000"/>\n'
    '  <graphic id="364" SupersededBy="439" BoundingBox="244.85 79.05 288.85 79.05" GraphicType="Line" ArrowType="HalfHead" HeadSize="1000"/>\n'
    '  <graphic id="399" SupersededBy="440" BoundingBox="425.51 76.85 378.41 76.85" GraphicType="Line" ArrowType="FullHead" HeadSize="1000"/>\n'
    '  <arrow id="437" BoundingBox="111.18 74.84 155.28 78.35" FillType="None" ArrowheadHead="Full" ArrowheadType="Solid" HeadSize="1000" '
    'Head3D="155.28 76.85 0" Tail3D="111.18 76.85 0" Center3D="209.57 117.55 0" MajorAxisEnd3D="253.68 117.55 0" MinorAxisEnd3D="209.57 161.65 0"/>\n'
    '  <arrow id="438" BoundingBox="244.85 72.64 288.85 74.95" FillType="None" ArrowheadHead="HalfLeft" ArrowheadType="Solid" HeadSize="1000" '
    'Head3D="288.85 74.65 0" Tail3D="244.85 74.65 0" Center3D="409.97 114.25 0" MajorAxisEnd3D="453.97 114.25 0" MinorAxisEnd3D="409.97 158.25 0"/>\n'
    '  <arrow id="439" BoundingBox="244.85 78.75 288.85 80.55" FillType="None" ArrowheadHead="HalfLeft" ArrowheadType="Solid" HeadSize="1000" '
    'Head3D="244.85 79.05 0" Tail3D="288.85 79.05 0" Center3D="387.97 120.85 0" MajorAxisEnd3D="431.97 120.85 0" MinorAxisEnd3D="387.97 164.85 0"/>\n'
    '  <arrow id="440" BoundingBox="378.41 74.84 425.51 78.35" FillType="None" ArrowheadHead="Full" ArrowheadType="Solid" HeadSize="1000" '
    'Head3D="425.51 76.85 0" Tail3D="378.41 76.85 0" Center3D="613.42 117.55 0" MajorAxisEnd3D="660.52 117.55 0" MinorAxisEnd3D="613.42 164.65 0"/>\n'
    '</group>\n'
    '</page></CDXML>\n'
)


class TestWave3EquilibriumArrowAndPageNormalization(unittest.TestCase):
    @staticmethod
    def _arrow_x_span(ar: ET.Element) -> tuple[float, float, float]:
        h = [float(v) for v in ar.get("Head3D").split()[:2]]
        t = [float(v) for v in ar.get("Tail3D").split()[:2]]
        return min(h[0], t[0]), max(h[0], t[0]), (h[1] + t[1]) / 2.0

    def test_equilibrium_arrow_pair_never_splits_and_conditions_align_on_nature_and_wiley(self):
        import golden_auditor as ga

        orig_pb = ga.audit_page_and_bounds(_LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML, max_width_pt=540.0)

        # 1. Nature 缩小样式切换：双半箭严禁水平裂开，条件严格居中，整图总宽合理收缩且 WidthPages="1"
        nat = apply_style_to_cdxml(_LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML, resolve_style("nature"), align=True)
        root = ET.fromstring(extract_xml_header(nat.cdxml)[1])
        a438 = next(a for a in root.iter("arrow") if a.get("id") == "438")
        a439 = next(a for a in root.iter("arrow") if a.get("id") == "439")
        x0_1, x1_1, y1 = self._arrow_x_span(a438)
        x0_2, x1_2, y2 = self._arrow_x_span(a439)
        w1, w2 = x1_1 - x0_1, x1_2 - x0_2
        overlap_ratio = (min(x1_1, x1_2) - max(x0_1, x0_2)) / min(w1, w2)
        cx1, cx2 = (x0_1 + x1_1) / 2.0, (x0_2 + x1_2) / 2.0
        eq_cx = (cx1 + cx2) / 2.0

        self.assertGreaterEqual(overlap_ratio, 0.90)
        self.assertLessEqual(abs(cx1 - cx2), 1.0)
        self.assertGreaterEqual(abs(y2 - y1), 2.5)
        self.assertLess(y1, y2)

        t_socl2 = next(t for t in root.iter("t") if t.get("id") == "365")
        t_reflux = next(t for t in root.iter("t") if t.get("id") == "366")
        self.assertLessEqual(abs(float(t_socl2.get("p").split()[0]) - eq_cx), 2.0)
        self.assertLessEqual(abs(float(t_reflux.get("p").split()[0]) - eq_cx), 2.0)

        nat_pb = ga.audit_page_and_bounds(nat.cdxml, max_width_pt=540.0, min_left_pt=36.0)
        self.assertTrue(nat_pb.passed, nat_pb.violations)
        self.assertEqual(root.find("page").get("WidthPages"), "1")
        self.assertLess(nat_pb.content_width, orig_pb.content_width)

        # 2. Wiley 放大触发横向推进 + 初始偏移条件文本：两支半箭、SupersededBy graphic 与条件同步平移居中
        shifted_src = _LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML.replace('p="266.85 66.85"', 'p="273.50 66.85"')
        wil = apply_style_to_cdxml(shifted_src, resolve_style("wiley"), align=True)
        wroot = ET.fromstring(extract_xml_header(wil.cdxml)[1])
        wa438 = next(a for a in wroot.iter("arrow") if a.get("id") == "438")
        wa439 = next(a for a in wroot.iter("arrow") if a.get("id") == "439")
        wg363 = next(g for g in wroot.iter("graphic") if g.get("id") == "363")
        wg364 = next(g for g in wroot.iter("graphic") if g.get("id") == "364")
        wx0_1, wx1_1, wy1 = self._arrow_x_span(wa438)
        wx0_2, wx1_2, wy2 = self._arrow_x_span(wa439)
        w_ov = (min(wx1_1, wx1_2) - max(wx0_1, wx0_2)) / min(wx1_1 - wx0_1, wx1_2 - wx0_2)
        w_cx1, w_cx2 = (wx0_1 + wx1_1) / 2.0, (wx0_2 + wx1_2) / 2.0
        w_eq_cx = (w_cx1 + w_cx2) / 2.0

        self.assertGreaterEqual(w_ov, 0.90)
        self.assertLessEqual(abs(w_cx1 - w_cx2), 1.0)
        self.assertGreaterEqual(abs(wy2 - wy1), 2.5)
        g363_bb = [float(v) for v in wg363.get("BoundingBox").split()]
        g364_bb = [float(v) for v in wg364.get("BoundingBox").split()]
        self.assertAlmostEqual((g363_bb[0] + g363_bb[2]) / 2.0, w_cx1, delta=1.0)
        self.assertAlmostEqual((g364_bb[0] + g364_bb[2]) / 2.0, w_cx2, delta=1.0)

        wt_socl2 = next(t for t in wroot.iter("t") if t.get("id") == "365")
        wt_reflux = next(t for t in wroot.iter("t") if t.get("id") == "366")
        self.assertLessEqual(abs(float(wt_socl2.get("p").split()[0]) - w_eq_cx), 2.0)
        self.assertLessEqual(abs(float(wt_reflux.get("p").split()[0]) - w_eq_cx), 2.0)

    def test_bloated_width_pages_normalized_by_style_apply_and_patcher(self):
        import golden_auditor as ga
        from chemchat.ir import EditCanvasIR, PatchOperationIR
        from chemchat.patcher import apply_patch_to_cdxml

        # 1. 同键长 ACS -> ACS 也会将虚胖 WidthPages="2" 归一化为 "1"
        acs_rep = apply_style_to_cdxml(_LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML, resolve_style("acs"), align=True)
        acs_root = ET.fromstring(extract_xml_header(acs_rep.cdxml)[1])
        self.assertEqual(acs_root.find("page").get("WidthPages"), "1")
        acs_pb = ga.audit_page_and_bounds(acs_rep.cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(acs_pb.passed, acs_pb.violations)

        # 2. Patcher 差量微调同样归一化虚胖 WidthPages="2" -> "1" 且不触碰 <CDXML> 根属性
        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(op="update_text", target_text="reflux, 2 h", old_text="reflux, 2 h", new_text="80 °C, 3 h"),
                PatchOperationIR(op="update_text", target_text="92%", old_text="92%", new_text="96%"),
            ],
            use_selection=False,
        )
        pat = apply_patch_to_cdxml(_LIVE_GF01_EQUILIBRIUM_BLOATED_CDXML, edit_ir)
        self.assertEqual(pat.applied, 2)
        pat_root = ET.fromstring(extract_xml_header(pat.cdxml)[1])
        self.assertEqual(pat_root.find("page").get("WidthPages"), "1")
        self.assertEqual(pat_root.get("BondLength"), "14.40")
        pat_pb = ga.audit_page_and_bounds(pat.cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pat_pb.passed, pat_pb.violations)


if __name__ == "__main__":
    unittest.main()

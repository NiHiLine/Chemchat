"""ISSUE-004 化学合理性自检与一键修复（Chemistry Linter & Quick Fix）离线回归测试。"""
from __future__ import annotations

import json
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.driver.session import DrawSession
from chemchat.ir import IRValidationError, LinterIR, lint_from_plan
from chemchat.linter import (
    LintIssue,
    LintReport,
    _merge_close_endpoints,
    apply_safe_fixes,
    format_lint_report,
    lint_cdxml,
)
from chemchat.runner import Runner
from chemchat.style_apply import STANDARD_CDXML_HEADER, extract_xml_header
from chemchat.ui.controller import PanelController, format_result
from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, make_fake_port


def _wrap_cdxml(
    inner: str,
    *,
    header: str = STANDARD_CDXML_HEADER,
    root_attrs: str = 'BondLength="14.4" LabelFont="3" CaptionFont="3"',
) -> str:
    return f'{header}<CDXML {root_attrs}><page id="1" BoundingBox="0 0 540 720">{inner}</page></CDXML>'


class TestValenceAndWhitelist(unittest.TestCase):
    def test_pentavalent_carbon_error_and_not_autofixed(self):
        cdxml = _wrap_cdxml(
            '<group id="2"><fragment id="3">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114 100"/>'
            '<n id="12" p="86 100"/>'
            '<n id="13" p="100 86"/>'
            '<n id="14" p="100 114"/>'
            '<n id="15" p="110 110"/>'
            '<b id="20" B="10" E="11"/>'
            '<b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/>'
            '<b id="23" B="10" E="14"/>'
            '<b id="24" B="10" E="15"/>'
            '</fragment></group>'
        )
        rep = lint_cdxml(cdxml, rules=["valence"])
        self.assertEqual(rep.error_count, 1)
        self.assertEqual(rep.issues[0].code, "pentavalent_carbon")
        self.assertFalse(rep.issues[0].fixable)

        fixed = apply_safe_fixes(cdxml, rep, rules=["valence"])
        self.assertEqual(fixed.fixed, 0)
        self.assertEqual(fixed.cdxml, cdxml)
        self.assertEqual(fixed.error_count, 1)

    def test_neutral_tetravalent_nitrogen_vs_quaternary_ammonium(self):
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="7"/>'
            '<n id="11" p="114 100"/><n id="12" p="86 100"/>'
            '<n id="13" p="100 86"/><n id="14" p="100 114"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/><b id="23" B="10" E="14"/>'
            '</fragment>'
            '<fragment id="3">'
            '<n id="30" p="200 100" Element="7" Charge="1"/>'
            '<n id="31" p="214 100"/><n id="32" p="186 100"/>'
            '<n id="33" p="200 86"/><n id="34" p="200 114"/>'
            '<b id="40" B="30" E="31"/><b id="41" B="30" E="32"/>'
            '<b id="42" B="30" E="33"/><b id="43" B="30" E="34"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["valence"])
        self.assertEqual(rep.error_count, 1)
        self.assertEqual(rep.issues[0].code, "neutral_tetravalent_nitrogen")
        self.assertEqual(rep.issues[0].element_ids, ["10"])

    def test_divalent_hydrogen_error(self):
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="1"/>'
            '<n id="11" p="86 100"/><n id="12" p="114 100"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["valence"])
        self.assertEqual(rep.error_count, 1)
        self.assertEqual(rep.issues[0].code, "divalent_hydrogen")

    def test_whitelist_metal_complex_hypervalent_and_monoatomic_ions(self):
        # Pd(PPh3)4 类配合物、硫酸酯 S(VI)、磷酸酯 P(V)、高价碘 I(III)、Na+ / Cl- 单原子离子
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100 100" Element="46"/>'
            '<n id="11" p="114 100" Element="15"/>'
            '<n id="12" p="86 100" Element="15"/>'
            '<n id="13" p="100 86" Element="15"/>'
            '<n id="14" p="100 114" Element="15"/>'
            '<n id="15" p="128 100"/><n id="16" p="114 86"/><n id="17" p="114 114"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/><b id="23" B="10" E="14"/>'
            '<b id="24" B="11" E="15"/><b id="25" B="11" E="16"/><b id="26" B="11" E="17"/>'
            '</fragment>'
            '<fragment id="3">'
            '<n id="30" p="200 100" Element="16"/>'
            '<n id="31" p="200 86" Element="8"/><n id="32" p="200 114" Element="8"/>'
            '<n id="33" p="186 100" Element="8"/><n id="34" p="214 100" Element="8"/>'
            '<b id="40" B="30" E="31" Order="2"/><b id="41" B="30" E="32" Order="2"/>'
            '<b id="42" B="30" E="33"/><b id="43" B="30" E="34"/>'
            '</fragment>'
            '<fragment id="4">'
            '<n id="50" p="260 100" Element="15"/>'
            '<n id="51" p="260 86" Element="8"/><n id="52" p="260 114" Element="8"/>'
            '<n id="53" p="246 100" Element="8"/><n id="54" p="274 100" Element="8"/>'
            '<b id="60" B="50" E="51" Order="2"/><b id="61" B="50" E="52"/>'
            '<b id="62" B="50" E="53"/><b id="63" B="50" E="54"/>'
            '</fragment>'
            '<fragment id="5">'
            '<n id="70" p="320 100" Element="53"/>'
            '<n id="71" p="306 100"/><n id="72" p="334 100" Element="8"/><n id="73" p="320 86" Element="8"/>'
            '<b id="80" B="70" E="71"/><b id="81" B="70" E="72"/><b id="82" B="70" E="73"/>'
            '</fragment>'
            '<fragment id="6"><n id="90" p="380 100" Element="11" Charge="1"/></fragment>'
            '<fragment id="7"><n id="91" p="400 100" Element="17" Charge="-1"/></fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["valence"])
        self.assertEqual(rep.error_count, 0, rep.issues)


class TestTopologyRulesAndFixes(unittest.TestCase):
    def test_close_endpoints_threshold_and_cross_fragment_merge(self):
        # 3.4 pt 应合并，4.0 pt 不合并
        cdxml_close = _wrap_cdxml(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
            '<fragment id="3"><n id="12" p="117.8 100"/><n id="13" p="132.2 100"/><b id="21" B="12" E="13"/></fragment>'
        )
        rep_close = lint_cdxml(cdxml_close, rules=["topology"], close_tol=3.5)
        self.assertEqual([i.code for i in rep_close.issues], ["close_endpoints"])
        fixed = apply_safe_fixes(cdxml_close, rep_close, rules=["topology"], close_tol=3.5)
        self.assertEqual(fixed.fixed, 1)
        self.assertEqual(len(fixed.issues), 0)
        _, body = extract_xml_header(fixed.cdxml)
        root = ET.fromstring(body)
        self.assertEqual(len(root.findall(".//fragment")), 1)
        self.assertEqual(len(root.findall(".//n")), 3)
        self.assertEqual(len(root.findall(".//b")), 2)

        cdxml_far = _wrap_cdxml(
            '<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/><b id="20" B="10" E="11"/></fragment>'
            '<fragment id="3"><n id="12" p="118.4 100"/><n id="13" p="132.8 100"/><b id="21" B="12" E="13"/></fragment>'
        )
        rep_far = lint_cdxml(cdxml_far, rules=["topology"], close_tol=3.5)
        self.assertEqual(len(rep_far.issues), 0)

    def test_isolated_dot_and_dangling_bond_deleted_with_empty_frag_cleanup(self):
        cdxml = _wrap_cdxml(
            '<fragment id="2"><n id="10" p="50 50"/></fragment>'
            '<fragment id="3">'
            '<n id="11" p="100 100"/><n id="12" p="114.4 100"/>'
            '<b id="20" B="11" E="12"/>'
            '<b id="21" B="11" E="999"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["topology"])
        codes = sorted(i.code for i in rep.issues)
        self.assertEqual(codes, ["dangling_bond", "isolated_dot"])
        fixed = apply_safe_fixes(cdxml, rep, rules=["topology"])
        self.assertEqual(fixed.fixed, 2)
        self.assertEqual(len(fixed.issues), 0)
        _, body = fixed.cdxml.split("<!DOCTYPE CDXML SYSTEM \"http://www.cambridgesoft.com/xml/cdxml.dtd\" >\n", 1)
        root = ET.fromstring(body)
        self.assertEqual(len(root.findall(".//fragment")), 1)
        self.assertIsNone(root.find(".//b[@id='21']"))
        self.assertIsNone(root.find(".//n[@id='10']"))

    def test_unclosed_six_membered_ring_warning_only(self):
        # 近似正六边形 6 个碳，首尾差 14.4 pt 且路径长 5
        pts = [
            (100.0, 100.0),
            (112.5, 92.8),
            (125.0, 100.0),
            (125.0, 114.4),
            (112.5, 121.6),
            (100.0, 114.4),
        ]
        nodes = "".join(f'<n id="{10+i}" p="{x} {y}"/>' for i, (x, y) in enumerate(pts))
        bonds = "".join(f'<b id="{20+i}" B="{10+i}" E="{11+i}"/>' for i in range(5))
        cdxml = _wrap_cdxml(f'<fragment id="2">{nodes}{bonds}</fragment>')
        rep = lint_cdxml(cdxml, rules=["topology"])
        self.assertEqual([i.code for i in rep.issues], ["unclosed_ring"])
        self.assertFalse(rep.issues[0].fixable)
        fixed = apply_safe_fixes(cdxml, rep, rules=["topology"])
        self.assertEqual(fixed.fixed, 0)
        self.assertEqual(fixed.cdxml, cdxml)

    @staticmethod
    def _benzene_frag_xml(
        frag_id: int,
        start_nid: int,
        start_bid: int,
        cx: float,
        cy: float,
        r: float = 14.4,
        *,
        aromatic_alt: bool = True,
    ) -> str:
        import math

        pts = [
            (cx + r * math.cos(math.radians(60 * k)), cy + r * math.sin(math.radians(60 * k)))
            for k in range(6)
        ]
        nodes = "".join(
            f'<n id="{start_nid + k}" p="{x:.2f} {y:.2f}"/>' for k, (x, y) in enumerate(pts)
        )
        bonds = []
        for k in range(6):
            a = start_nid + k
            b = start_nid + ((k + 1) % 6)
            order_attr = ' Order="2"' if (aromatic_alt and k % 2 == 0) else ""
            bonds.append(f'<b id="{start_bid + k}" B="{a}" E="{b}"{order_attr}/>')
        return f'<fragment id="{frag_id}">{nodes}{"".join(bonds)}</fragment>'

    def test_overlapping_benzene_rings_not_welded_and_zero_valence_errors(self):
        # 两个独立苯环（各 6 碳、交替单双键），右顶点 (114.4, 100.0) 与另一苯环左顶点 (115.6, 100.0) 相距 1.2 pt (< 2.0 pt)
        frag1 = self._benzene_frag_xml(2, 10, 20, cx=100.0, cy=100.0, r=14.4, aromatic_alt=True)
        frag2 = self._benzene_frag_xml(3, 30, 40, cx=130.0, cy=100.0, r=14.4, aromatic_alt=True)
        cdxml = _wrap_cdxml(frag1 + frag2)

        rep = lint_cdxml(cdxml, rules=["valence", "topology"])
        self.assertEqual(rep.error_count, 0)
        fixable_close = [i for i in rep.issues if i.code == "close_endpoints" and i.fixable]
        self.assertEqual(fixable_close, [], f"重叠苯环不应产生可自动修复的 close_endpoints: {rep.issues}")

        # 即使调用 apply_safe_fixes，两苯环也必须保持独立（2 fragment、12 原子、0 价态 Error）
        fixed = apply_safe_fixes(cdxml, rep, rules=["valence", "topology"])
        self.assertEqual(fixed.fixed, 0)
        _, body = extract_xml_header(fixed.cdxml)
        root = ET.fromstring(body)
        self.assertEqual(len(root.findall(".//fragment")), 2)
        self.assertEqual(len(root.findall(".//n")), 12)
        self.assertEqual(lint_cdxml(fixed.cdxml, rules=["valence"]).error_count, 0)

        # 防御纵深：即便伪造 fixable=True 的 close_endpoints 报告，执行期守卫与沙盒回滚也必须拦截
        forged_issue = LintIssue(
            rule="topology",
            code="close_endpoints",
            severity="warning",
            message="forged overlap",
            element_ids=["10", "33"],
            fixable=True,
            fix_data={"keep_id": "10", "drop_id": "33"},
        )
        forged_report = LintReport(cdxml=cdxml, issues=[forged_issue], scope_applied="all")
        self.assertFalse(_merge_close_endpoints(ET.fromstring(body), "10", "33"))
        safe_res = apply_safe_fixes(cdxml, forged_report, rules=["valence", "topology"])
        self.assertEqual(safe_res.fixed, 0)
        self.assertEqual(safe_res.cdxml, cdxml)
        self.assertEqual(lint_cdxml(safe_res.cdxml, rules=["valence"]).error_count, 0)

    def test_overlapping_cyclohexane_rings_blocked_by_ring_topology_guard(self):
        # 两个独立环己烷（各自单键 deg=2, bos=2.0，合并总键级虽为 4，但同属双闭环，严禁焊合为螺环）
        frag1 = self._benzene_frag_xml(2, 10, 20, cx=100.0, cy=100.0, r=14.4, aromatic_alt=False)
        frag2 = self._benzene_frag_xml(3, 30, 40, cx=130.0, cy=100.0, r=14.4, aromatic_alt=False)
        cdxml = _wrap_cdxml(frag1 + frag2)

        rep = lint_cdxml(cdxml, rules=["valence", "topology"])
        self.assertEqual([i for i in rep.issues if i.code == "close_endpoints" and i.fixable], [])
        fixed = apply_safe_fixes(cdxml, rep, rules=["valence", "topology"])
        self.assertEqual(fixed.fixed, 0)
        _, body = extract_xml_header(fixed.cdxml)
        root = ET.fromstring(body)
        self.assertEqual(len(root.findall(".//fragment")), 2)
        self.assertEqual(len(root.findall(".//n")), 12)
        self.assertEqual(lint_cdxml(fixed.cdxml, rules=["valence"]).error_count, 0)

    def test_terminal_single_bond_and_full_valence_tertiary_carbon_blocked(self):
        # 片段 2：异丁烯型满价双键叔碳 #10（deg=3，1 个双键 + 2 个单键，共价键级和 = 4.0）
        # 片段 3：末端单键碳 #20（deg=1，共价键级和 = 1.0），与 #10 仅相距 1.5 pt（合并将成 5 价碳）
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100.0 100.0"/>'
            '<n id="11" p="114.4 100.0"/>'
            '<n id="12" p="92.8 87.5"/>'
            '<n id="13" p="92.8 112.5"/>'
            '<b id="30" B="10" E="11" Order="2"/>'
            '<b id="31" B="10" E="12"/>'
            '<b id="32" B="10" E="13"/>'
            '</fragment>'
            '<fragment id="3">'
            '<n id="20" p="101.5 100.0"/>'
            '<n id="21" p="101.5 114.4"/>'
            '<b id="33" B="20" E="21"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["valence", "topology"])
        self.assertEqual(rep.error_count, 0)
        self.assertEqual([i for i in rep.issues if i.code == "close_endpoints" and i.fixable], [])

        fixed = apply_safe_fixes(cdxml, rep, rules=["valence", "topology"])
        self.assertEqual(fixed.fixed, 0)
        self.assertEqual(fixed.cdxml, cdxml)
        self.assertEqual(lint_cdxml(fixed.cdxml, rules=["valence"]).error_count, 0)

        # 额外验证显式 NumHydrogens 满价拦截：#10 为单键碳带 NumHydrogens="3"（总价 4），#20 为末端单键碳（合并总价 5 > 4）
        cdxml_nh = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100.0 100.0" NumHydrogens="3"/>'
            '<n id="11" p="85.6 100.0"/>'
            '<b id="30" B="10" E="11"/>'
            '</fragment>'
            '<fragment id="3">'
            '<n id="20" p="101.2 100.0"/>'
            '<n id="21" p="115.6 100.0"/>'
            '<b id="31" B="20" E="21"/>'
            '</fragment>'
        )
        rep_nh = lint_cdxml(cdxml_nh, rules=["valence", "topology"])
        self.assertEqual([i for i in rep_nh.issues if i.code == "close_endpoints" and i.fixable], [])
        fixed_nh = apply_safe_fixes(cdxml_nh, rep_nh, rules=["valence", "topology"])
        self.assertEqual(fixed_nh.fixed, 0)
        self.assertEqual(lint_cdxml(fixed_nh.cdxml, rules=["valence"]).error_count, 0)

    def test_apply_safe_fixes_sandbox_rollback_blocks_new_valence_error(self):
        # 模拟即使底层合并函数绕过静态守卫强行焊合，apply_safe_fixes 的 deepcopy + _check_valence 沙盒仍必须回滚
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100.0 100.0"/>'
            '<n id="11" p="114.4 100.0"/>'
            '<n id="12" p="92.8 87.5"/>'
            '<n id="13" p="92.8 112.5"/>'
            '<b id="30" B="10" E="11" Order="2"/>'
            '<b id="31" B="10" E="12"/>'
            '<b id="32" B="10" E="13"/>'
            '</fragment>'
            '<fragment id="3">'
            '<n id="20" p="101.5 100.0"/>'
            '<n id="21" p="101.5 114.4"/>'
            '<b id="33" B="20" E="21"/>'
            '</fragment>'
        )
        forged = LintReport(
            cdxml=cdxml,
            issues=[
                LintIssue(
                    rule="topology",
                    code="close_endpoints",
                    severity="warning",
                    message="forced merge",
                    element_ids=["10", "20"],
                    fixable=True,
                    fix_data={"keep_id": "10", "drop_id": "20"},
                )
            ],
            scope_applied="all",
        )
        with mock.patch("chemchat.linter._evaluate_endpoint_merge_safety", return_value=(True, "")):
            res = apply_safe_fixes(cdxml, forged, rules=["valence", "topology"])
        self.assertEqual(res.fixed, 0)
        self.assertEqual(res.cdxml, cdxml)
        self.assertEqual(lint_cdxml(res.cdxml, rules=["valence"]).error_count, 0)

    def test_valid_broken_ring_gap_endpoints_still_autofixed(self):
        # 合法断键场景：同片段未闭合六元环，首尾两个 deg=1 单键端点相距 1.5 pt，应正常合并为合法六元环
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100.0 100.0"/>'
            '<n id="11" p="112.5 92.8"/>'
            '<n id="12" p="125.0 100.0"/>'
            '<n id="13" p="125.0 114.4"/>'
            '<n id="14" p="112.5 121.6"/>'
            '<n id="15" p="100.0 114.4"/>'
            '<n id="16" p="101.2 100.6"/>'
            '<b id="20" B="10" E="11"/>'
            '<b id="21" B="11" E="12"/>'
            '<b id="22" B="12" E="13"/>'
            '<b id="23" B="13" E="14"/>'
            '<b id="24" B="14" E="15"/>'
            '<b id="25" B="15" E="16"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["valence", "topology"])
        fixable_close = [i for i in rep.issues if i.code == "close_endpoints" and i.fixable]
        self.assertEqual(len(fixable_close), 1)
        fixed = apply_safe_fixes(cdxml, rep, rules=["valence", "topology"])
        self.assertEqual(fixed.fixed, 1)
        self.assertEqual(lint_cdxml(fixed.cdxml, rules=["valence", "topology"]).issues, [])
        _, body = extract_xml_header(fixed.cdxml)
        root = ET.fromstring(body)
        self.assertEqual(len(root.findall(".//n")), 6)
        self.assertEqual(len(root.findall(".//b")), 6)


class TestLabelAndOverlapRules(unittest.TestCase):
    def test_label_typo_preserves_subscript_face_and_skips_ambiguous(self):
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114.4 100" Element="6"><t id="30" p="114.4 100">'
            '<s font="3" size="10" face="0" color="2">COOh</s></t></n>'
            '<n id="12" p="85.6 100" Element="6"><t id="31" p="85.6 100">'
            '<s font="3" size="10" face="0">cH</s><s font="3" size="10" face="32">3</s></t></n>'
            '<n id="13" p="100 85.6" Element="27"><t id="32" p="100 85.6">'
            '<s font="3" size="10" face="0">Co</s></t></n>'
            '<n id="14" p="100 114.4" Element="6"><t id="33" p="100 114.4">'
            '<s font="3" size="10" face="0">cO</s></t></n>'
            '<b id="20" B="10" E="11"/><b id="21" B="10" E="12"/>'
            '<b id="22" B="10" E="13"/><b id="23" B="10" E="14"/>'
            '</fragment>'
        )
        rep = lint_cdxml(cdxml, rules=["label"])
        codes = {i.element_ids[0]: i.code for i in rep.issues}
        self.assertEqual(codes.get("11"), "label_typo")
        self.assertEqual(codes.get("12"), "label_typo")
        self.assertNotIn("13", codes)  # 合法 Co 不误报
        self.assertEqual(codes.get("14"), "label_ambiguous")

        fixed = apply_safe_fixes(cdxml, rep, rules=["label"])
        self.assertEqual(fixed.fixed, 2)
        _, body = fixed.cdxml.split("<!DOCTYPE CDXML SYSTEM \"http://www.cambridgesoft.com/xml/cdxml.dtd\" >\n", 1)
        root = ET.fromstring(body)
        n11_s = root.find(".//n[@id='11']/t/s")
        self.assertEqual(n11_s.text, "COOH")
        self.assertEqual(n11_s.get("color"), "2")
        n12_runs = root.findall(".//n[@id='12']/t/s")
        self.assertEqual([r.text for r in n12_runs], ["CH", "3"])
        self.assertEqual(n12_runs[1].get("face"), "32")
        self.assertEqual(root.find(".//n[@id='14']/t/s").text, "cO")

    def test_label_direction_warning(self):
        # 键从右侧 (120, 100) 连向左侧端点 (100, 100)，写 OMe 应警告建议 MeO
        cdxml_bad = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="120 100"/>'
            '<n id="11" p="100 100" Element="8"><t id="30" p="100 100"><s font="3" size="10">OMe</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        rep_bad = lint_cdxml(cdxml_bad, rules=["label"])
        self.assertEqual([i.code for i in rep_bad.issues], ["label_direction"])
        self.assertFalse(rep_bad.issues[0].fixable)

        cdxml_ok = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="120 100"/>'
            '<n id="11" p="100 100" Element="8"><t id="30" p="100 100"><s font="3" size="10">MeO</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
        )
        rep_ok = lint_cdxml(cdxml_ok, rules=["label"])
        self.assertEqual(len(rep_ok.issues), 0)

    def test_bond_crossing_and_text_overlap(self):
        cdxml = _wrap_cdxml(
            '<fragment id="2">'
            '<n id="10" p="100 100"/><n id="11" p="120 120"/>'
            '<n id="12" p="120 100"/><n id="13" p="100 120"/>'
            '<b id="20" B="10" E="11"/><b id="21" B="12" E="13"/>'
            '</fragment>'
            '<t id="30" p="110 110" BoundingBox="102 105 118 115"><s font="3" size="10">Note</s></t>'
        )
        rep = lint_cdxml(cdxml, rules=["overlap"])
        codes = sorted(i.code for i in rep.issues)
        self.assertEqual(codes, ["bond_crossing", "text_bond_overlap"])


class TestDOMRedlinesAndIdempotency(unittest.TestCase):
    def test_preserves_header_objecttag_unknown_attrs_root_and_selection_isolation(self):
        custom_header = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
        )
        cdxml = _wrap_cdxml(
            '<fragment id="2" CustomFragAttr="keep-me">'
            '<objecttag id="90" Name="CustomTag" TagType="String"><t id="91" p="10 10"><s>tag</s></t></objecttag>'
            '<n id="10" p="100 100" CustomNodeAttr="x"/>'
            '<n id="11" p="114.4 100" Element="6"><t id="30" p="114.4 100"><s font="3" size="10">cH3</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment>'
            '<fragment id="4"><n id="50" p="300 300"/></fragment>',
            header=custom_header,
            root_attrs='BondLength="14.4" CustomRoot="preserved"',
        )
        # 仅选中 fragment 2，则 fragment 4 的孤立残点 #50 不得被删除
        sel_cdxml = _wrap_cdxml('<fragment id="2"><n id="10" p="100 100"/><n id="11" p="114.4 100"/></fragment>')
        rep1 = apply_safe_fixes(cdxml, selection_cdxml=sel_cdxml, scope="selection")
        self.assertEqual(rep1.scope_applied, "selection")
        self.assertEqual(rep1.fixed, 1)
        self.assertTrue(rep1.cdxml.startswith(custom_header))
        self.assertIn('CustomRoot="preserved"', rep1.cdxml)
        self.assertIn('CustomFragAttr="keep-me"', rep1.cdxml)
        self.assertIn('CustomNodeAttr="x"', rep1.cdxml)
        self.assertIn('<objecttag id="90"', rep1.cdxml)
        self.assertIn('<n id="50"', rep1.cdxml)

        # 幂等性：第二次运行 fixed == 0
        rep2 = apply_safe_fixes(rep1.cdxml, selection_cdxml=sel_cdxml, scope="selection")
        self.assertEqual(rep2.fixed, 0)
        self.assertEqual(rep2.cdxml, rep1.cdxml)


class TestIRAndAgentIntegration(unittest.TestCase):
    def test_linter_ir_validation_and_plan_extraction(self):
        ir = LinterIR.from_dict({"scope": "selection", "fix": True, "rules": ["valence", "label", "valence"], "close_tol": 4})
        self.assertEqual(ir.scope, "selection")
        self.assertTrue(ir.fix)
        self.assertEqual(ir.rules, ["valence", "label"])
        self.assertEqual(ir.close_tol, 4.0)
        self.assertEqual(ir.to_dict()["close_tol"], 4.0)

        with self.assertRaises(IRValidationError):
            LinterIR.from_dict({"rules": ["unknown_rule"]})
        with self.assertRaises(IRValidationError):
            LinterIR.from_dict({"close_tol": True})
        with self.assertRaises(IRValidationError):
            LinterIR.from_dict({"close_tol": 12.0})

        plan_dict = {"action": "lint_chemistry", "lint_chemistry": {"fix": True, "scope": "all"}}
        extracted = lint_from_plan(plan_dict)
        self.assertIsNotNone(extracted)
        self.assertTrue(extracted.fix)

    def test_agent_tools_and_plan_dispatch(self):
        tool_names = [t["name"] for t in agent.TOOLS]
        self.assertIn("lint_chemistry", tool_names)

        def fake_chat(msgs, key, model, tools):
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "function": {
                                "name": "lint_chemistry",
                                "arguments": json.dumps({"scope": "all", "fix": False}),
                            },
                        }],
                    }
                }]
            }

        res = agent.plan("检查一下当前结构", api_key="sk-test", chat_fn=fake_chat)
        self.assertEqual(res["plan"]["action"], "lint_chemistry")
        self.assertEqual(res["plan"]["lint_chemistry"]["fix"], False)


class TestSessionRunnerAndControllerUndo(unittest.TestCase):
    def _bad_and_fixable_cdxml(self) -> str:
        return _wrap_cdxml(
            '<group id="2"><fragment id="3">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114.4 100" Element="6"><t id="30" p="114.4 100"><s font="3" size="10">cH3</s></t></n>'
            '<b id="20" B="10" E="11"/>'
            '</fragment></group>'
        )

    def test_session_report_only_does_not_restore_snapshot(self):
        app = FakeApp(preload_cdxml=self._bad_and_fixable_cdxml())
        port = make_fake_port(app)
        session = DrawSession(port)
        puts_before = len(app.ActiveDocument.puts)

        rep = session.lint_chemistry(LinterIR(scope="all", fix=False))
        self.assertIsNone(rep.snapshot)
        self.assertEqual(rep.drawn, 0)
        self.assertEqual(len(app.ActiveDocument.puts), puts_before)
        self.assertEqual(rep.meta["fixed"], 0)
        self.assertEqual(rep.meta["fixable_count"], 1)

    def test_session_fix_restores_snapshot_once_and_empty_canvas_warns(self):
        empty_app = FakeApp()
        empty_port = make_fake_port(empty_app)
        empty_rep = DrawSession(empty_port).lint_chemistry(LinterIR(scope="all", fix=True))
        self.assertIsNone(empty_rep.snapshot)
        self.assertTrue(empty_rep.warnings)

        app = FakeApp(preload_cdxml=self._bad_and_fixable_cdxml())
        port = make_fake_port(app)
        session = DrawSession(port)
        puts_before = len(app.ActiveDocument.puts)

        rep = session.lint_chemistry(LinterIR(scope="all", fix=True))
        self.assertIsNotNone(rep.snapshot)
        self.assertEqual(rep.drawn, 1)
        self.assertEqual(len(app.ActiveDocument.puts), puts_before + 1)
        self.assertEqual(rep.meta["fixed"], 1)
        self.assertIn("CH", app.ActiveDocument._export())

    def test_controller_undo_atomicity_report_vs_fix(self):
        app = FakeApp(preload_cdxml=self._bad_and_fixable_cdxml())

        def runner_factory(cfg, emit):
            return Runner(
                cfg,
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, key, model, log=None, **kw: {
                    "text": "",
                    "plan": {
                        "action": "lint_chemistry",
                        "lint_chemistry": {"scope": "all", "fix": "修复" in req},
                    },
                },
                emit=emit,
            )

        view = FakeView()
        ctrl = PanelController(view, {"api_key": "sk-test"}, runner_factory=runner_factory, thread_factory=SyncThread)

        # 1. 仅报告：不入撤销栈
        ctrl.submit("检查结构")
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 0)
        self.assertEqual(view.messages[-1][1], "warn")

        # 2. 一键修复：压栈 1 条，单次 undo 完整回滚
        before_export = app.ActiveDocument._export()
        self.assertIn("cH3", before_export)
        ctrl.submit("修复拼写")
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertIn("CH", app.ActiveDocument._export())
        self.assertNotIn("cH3", app.ActiveDocument._export())

        ctrl.undo()
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 0)
        restored_export = app.ActiveDocument._export()
        self.assertIn("cH3", restored_export)


if __name__ == "__main__":
    unittest.main()

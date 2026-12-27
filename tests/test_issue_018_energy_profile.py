"""ISSUE-018 专项测试：机理自由能剖面图（DFT ΔG 矢量台阶图）IR、6 维兼容矩阵、20 步 Undo/Redo 与增量修订。"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict
from chemchat.driver.port import NotAvailable
from chemchat.driver.session import LiveUnavailable
from chemchat.energy_profile import (
    ENERGY_TAG_NAME,
    check_energy_profile_geometry,
    plan_energy_profile_layout,
)
from chemchat.ir import EnergyProfileIR, IRValidationError, energy_profile_from_plan
from chemchat.linter import lint_cdxml
from chemchat.memory import SessionMemory
from chemchat.prepare import Unit
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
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


def _typical_five_profiles() -> list[tuple[str, dict]]:
    """5 类典型自由能剖面图测试矩阵。"""
    return [
        (
            "single_multistep",
            {
                "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "INT1", "energy": -4.5},
                    {"label": "TS1", "energy": 16.8},
                    {"label": "INT2", "energy": -8.2},
                    {"label": "TS2", "energy": 11.4},
                    {"label": "P", "energy": -22.6},
                ],
                "unit": "kcal/mol",
            },
        ),
        (
            "exergonic_negative",
            {
                "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "TS1", "energy": 12.3},
                    {"label": "INT1", "energy": -15.7},
                    {"label": "TS2", "energy": -3.2},
                    {"label": "P", "energy": -28.4},
                ],
                "unit": "kcal/mol",
            },
        ),
        (
            "dual_selectivity",
            {
                "paths": [
                    {
                        "name": "Catalyzed",
                        "states": [
                            {"label": "R", "energy": 0.0},
                            {"label": "INT1", "energy": -5.2},
                            {"label": "TS1", "energy": 12.4},
                            {"label": "P", "energy": -14.8},
                        ],
                    },
                    {
                        "name": "Uncatalyzed",
                        "states": [
                            {"label": "R", "energy": 0.0},
                            {"label": "TS1'", "energy": 26.5},
                            {"label": "P", "energy": -14.8},
                        ],
                    },
                ],
                "unit": "kcal/mol",
            },
        ),
        (
            "kj_per_mol",
            {
                "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "TS1", "energy": 75.4},
                    {"label": "P", "energy": -42.8},
                ],
                "unit": "kJ/mol",
            },
        ),
        (
            "bilingual_complex",
            {
                "states": [
                    {"label": "反应物 [Pd(PPh3)2]", "energy": 0.0},
                    {"label": "氧化加成 TS1", "energy": 14.2},
                    {"label": "中间体 INT1", "energy": -6.5},
                    {"label": "还原消除 TS2", "energy": 11.8},
                    {"label": "产物", "energy": -19.4},
                ],
                "unit": "kcal/mol",
            },
        ),
    ]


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


def _assert_all_golden_and_lint(
    tc: unittest.TestCase,
    cdxml: str,
    *,
    style_name: str = "ACS 1996",
    ctx: str = "",
) -> None:
    lrep_scope = lint_cdxml(cdxml, scope="all")
    tc.assertEqual(lrep_scope.error_count, 0, f"{ctx} lint(scope=all) errors: {lrep_scope.issues}")
    tc.assertEqual(lrep_scope.warning_count, 0, f"{ctx} lint(scope=all) warnings: {lrep_scope.issues}")

    lrep_rules = lint_cdxml(cdxml, rules=["all"])
    tc.assertEqual(lrep_rules.error_count, 0, f"{ctx} lint(rules=['all']) errors: {lrep_rules.issues}")
    tc.assertEqual(lrep_rules.warning_count, 0, f"{ctx} lint(rules=['all']) warnings: {lrep_rules.issues}")

    ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
    tc.assertTrue(ov.passed, f"{ctx} text overlaps: {ov.overlaps}")

    pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
    tc.assertTrue(pb.passed, f"{ctx} page bounds: {pb}")
    tc.assertEqual(pb.width_pages, 1, f"{ctx} WidthPages != 1: {pb.width_pages}")

    cjk = ga.audit_cjk_font_hygiene(cdxml)
    tc.assertTrue(cjk.passed, f"{ctx} CJK font hygiene: {cjk.violations}")

    chem = ga.audit_chemical_notation(cdxml)
    tc.assertTrue(chem.passed, f"{ctx} chemical notation: {chem.violations}")

    tac = ga.audit_text_arrow_clearance(cdxml, pad=1.5)
    tc.assertTrue(tac.passed, f"{ctx} text-arrow clearance: {tac.violations}")

    tilt = ga.audit_straight_arrow_tilt(cdxml)
    tc.assertTrue(tilt.passed, f"{ctx} straight arrow tilt: {tilt.violations}")

    ra = ga.audit_root_style_attrs(cdxml, style_name)
    tc.assertTrue(ra.passed, f"{ctx} root style attrs ({style_name}): {ra.mismatches}")

    ep_geo = check_energy_profile_geometry(cdxml)
    tc.assertEqual(ep_geo, [], f"{ctx} check_energy_profile_geometry: {ep_geo}")


class TestEnergyProfileIRAndGuards(unittest.TestCase):
    """A. IR 校验、别名归一化、预提交守卫与上下文/代码预算硬断言。"""

    def test_shorthand_multipath_aliases_signed_energies_and_auto_kind(self):
        # 1. 单路径 states 简写 + 字符串负值/真减号/短横能量 + kind="auto" 自动识别
        ir_single = EnergyProfileIR.from_dict({
            "states": [
                {"label": "R", "energy": "0.0"},
                {"label": "INT1", "energy": "−4.5"},
                {"label": "TS1", "energy": "16.8", "kind": "auto"},
                {"label": "过渡态 2", "energy": 11.4},
                {"label": "TS‡", "energy": "9.2"},
                {"label": "ROTs", "energy": "–2.0"},
                {"label": "OTs", "energy": "－3.5"},
                {"label": "P", "energy": "-22.6"},
            ]
        })
        self.assertEqual(len(ir_single.paths), 1)
        self.assertEqual(ir_single.unit, "kcal/mol")
        kinds = [st.kind for st in ir_single.paths[0].states]
        self.assertEqual(kinds, ["minimum", "minimum", "ts", "ts", "ts", "minimum", "minimum", "minimum"])
        energies = [st.energy for st in ir_single.paths[0].states]
        self.assertEqual(energies, [0.0, -4.5, 16.8, 11.4, 9.2, -2.0, -3.5, -22.6])

        # 2. 多路径 + normalize_tool_args 别名归一化（levels/steps/pathways/units/ylabel/xlabel/journal）
        norm = agent.normalize_tool_args(
            "draw_energy_profile",
            {
                "pathways": json.dumps([
                    {
                        "name": "Path A",
                        "levels": [
                            {"label": "R", "energy": 0.0},
                            {"label": "TS1", "energy": 15.2},
                            {"label": "P", "energy": -11.0},
                        ],
                    },
                    {
                        "name": "Path B",
                        "steps": [
                            {"label": "R", "energy": 0.0},
                            {"label": "TS1'", "energy": 24.1},
                            {"label": "P", "energy": -11.0},
                        ],
                    },
                ]),
                "units": "kJ/mol",
                "show_barriers": "false",
                "color_paths": "true",
                "ylabel": "ΔG (kJ/mol)",
                "xlabel": "Reaction Coordinate",
                "journal": "RSC",
                "revision_of": "#ir-2",
            },
        )
        self.assertEqual(norm["unit"], "kJ/mol")
        self.assertIs(norm["show_barriers"], False)
        self.assertIs(norm["color_paths"], True)
        self.assertEqual(norm["y_label"], "ΔG (kJ/mol)")
        self.assertEqual(norm["x_label"], "Reaction Coordinate")
        self.assertEqual(norm["style"], "RSC")
        self.assertEqual(norm["revision_of"], "ir-2")
        self.assertEqual(len(norm["paths"]), 2)
        self.assertIn("states", norm["paths"][0])
        self.assertIn("states", norm["paths"][1])

        ir_multi = energy_profile_from_plan({"action": "draw_energy_profile", "draw_energy_profile": norm})
        self.assertIsNotNone(ir_multi)
        self.assertEqual(len(ir_multi.paths), 2)
        self.assertEqual(ir_multi.unit, "kJ/mol")
        self.assertFalse(ir_multi.show_barriers)
        self.assertIs(ir_multi.color_paths, True)
        self.assertEqual(ir_multi.revision_of, "ir-2")

        # 3. 顶层 levels / steps 别名也通过 normalize_tool_args 与 IR 解析
        for alias_key in ("levels", "steps"):
            n_alias = agent.normalize_tool_args(
                "draw_energy_profile",
                {
                    alias_key: [
                        {"label": "R", "energy": 0.0},
                        {"label": "P", "energy": -10.0},
                    ],
                    "units": "千焦/摩尔",
                },
            )
            self.assertIn("states", n_alias)
            self.assertEqual(n_alias["unit"], "kJ/mol" if n_alias["unit"] == "kJ/mol" else "千焦/摩尔")
            ir_a = EnergyProfileIR.from_dict(n_alias)
            self.assertEqual(ir_a.unit, "kJ/mol")
            self.assertEqual(ir_a.total_states, 2)

    def test_reject_invalid_states_energies_units_and_labels(self):
        invalid_payloads: list[tuple[str, dict]] = [
            ("empty_dict", {}),
            ("empty_states", {"states": []}),
            ("empty_paths", {"paths": []}),
            ("single_state", {"states": [{"label": "R", "energy": 0.0}]}),
            ("nan_float", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": float("nan")}]}),
            ("nan_str", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": "NaN"}]}),
            ("inf_float", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": float("inf")}]}),
            ("neg_inf_str", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": "-inf"}]}),
            ("bool_true", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": True}]}),
            ("bool_false", {"states": [{"label": "R", "energy": False}, {"label": "P", "energy": -5.0}]}),
            ("non_numeric", {"states": [{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": "high"}]}),
            ("none_energy", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": None}]}),
            ("bad_unit_eV", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": -1.2}], "unit": "eV"}),
            ("bad_unit_hartree", {"states": [{"label": "R", "energy": 0.0}, {"label": "P", "energy": -0.1}], "unit": "Hartree"}),
            ("empty_label", {"states": [{"label": "", "energy": 0.0}, {"label": "P", "energy": -5.0}]}),
            ("whitespace_label", {"states": [{"label": "   ", "energy": 0.0}, {"label": "P", "energy": -5.0}]}),
        ]
        for case_name, payload in invalid_payloads:
            with self.subTest(case=case_name):
                with self.assertRaises(IRValidationError):
                    EnergyProfileIR.from_dict(payload)
                errs = agent._find_tool_validation_errors("draw_energy_profile", payload)
                self.assertTrue(errs, f"expected guard rejection for {case_name}: {payload}")

        # revision_of 增量指令无 states/paths 时放行；但携带非法 unit 必须拒绝
        self.assertEqual(
            agent._find_tool_validation_errors("draw_energy_profile", {"revision_of": "ir-1", "unit": "kJ/mol"}),
            [],
        )
        rev_bad_unit = agent._find_tool_validation_errors("draw_energy_profile", {"revision_of": "ir-1", "unit": "eV"})
        self.assertTrue(rev_bad_unit)
        self.assertIn("eV", rev_bad_unit[0])

    def test_tool_and_prompt_budgets_and_module_loc(self):
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        self.assertLessEqual(len(agent.SYSTEM), 6000)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars, 0.5 * full_chars)

        ep_path = REPO_ROOT / "chemchat" / "energy_profile.py"
        loc = len(ep_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1200, f"chemchat/energy_profile.py LOC={loc} > 1200")


class TestEnergyProfileFiveTypesAndCompatibilityMatrix(unittest.TestCase):
    """B + C (维度 ① ② ③): 5 类典型自由能图矩阵、期刊换样式隔离、混合画布 lint 与 golden_auditor。"""

    def test_five_typical_profiles_features_lint_and_golden_auditor(self):
        for name, payload in _typical_five_profiles():
            with self.subTest(profile=name):
                ir = EnergyProfileIR.from_dict(payload)
                layout = plan_energy_profile_layout(ir, style="ACS 1996")
                xml = layout.full_cdxml

                _assert_all_golden_and_lint(self, xml, style_name="ACS 1996", ctx=name)

                root = _parse_body(xml)
                tags = [ot for ot in root.iter("objecttag") if ot.get("Name") == ENERGY_TAG_NAME]
                self.assertEqual(len(tags), 1, f"{name}: expected single ChemChat_Energy tag")

                plain = _plain_text(xml)
                if name == "single_multistep":
                    # 默认单路径 100% 纯黑白
                    self.assertIs(layout.meta.get("use_color"), False)
                    colored_els = [
                        el for el in root.iter()
                        if el.tag in ("graphic", "arrow", "s") and el.get("color") is not None
                    ]
                    self.assertEqual(colored_els, [], f"single_multistep should be B&W, got colored={colored_els}")
                    # 含 ΔG‡ 能垒双箭头标注
                    self.assertGreaterEqual(layout.meta.get("barriers_drawn", 0), 1)
                    barrier_arrows = [ar for ar in root.iter("arrow") if ar.get("ArrowheadTail") == "Full"]
                    self.assertGreaterEqual(len(barrier_arrows), 1)
                    self.assertIn("\u0394G", plain)
                    self.assertIn("\u2021", plain)

                elif name == "exergonic_negative":
                    # 真减号 − (U+2212)，无裸 ASCII '-' 负号
                    for expected_neg in ("\u221215.7", "\u22123.2", "\u221228.4"):
                        self.assertIn(expected_neg, plain)
                    for t in root.iter("t"):
                        raw_t = "".join(t.itertext()).strip()
                        self.assertIsNone(
                            re.fullmatch(r"-\d+(?:\.\d+)?", raw_t),
                            f"bare ASCII minus found in <t>: {raw_t!r}",
                        )

                elif name == "dual_selectivity":
                    # 默认 100% 纯黑白灰阶（monochrome_gray）+ 共享起终态去重 + 实虚线与图例同源
                    self.assertIs(layout.meta.get("use_color"), False)
                    self.assertEqual(layout.meta.get("palette_id"), "monochrome_gray")
                    self.assertEqual(layout.state_count, 5)
                    self.assertEqual(layout.meta.get("total_state_count"), 7)
                    ct = root.find("colortable")
                    self.assertIsNotNone(ct)
                    ct_rgbs = [
                        (float(c.get("r") or 0), float(c.get("g") or 0), float(c.get("b") or 0))
                        for c in ct.findall("color")
                    ]
                    used_cols = {el.get("color") for el in root.iter() if el.get("color") is not None}
                    self.assertEqual(used_cols, {"4"})
                    for cidx in used_cols:
                        r, g, b = ct_rgbs[int(cidx) - 2]
                        self.assertAlmostEqual(r, g, places=3, msg="B&W default must have zero chroma")
                        self.assertAlmostEqual(g, b, places=3, msg="B&W default must have zero chroma")
                    self.assertIn("Catalyzed", plain)
                    self.assertIn("Uncatalyzed", plain)
                    # 共享 R(0.0) 和 P(-14.8) + Path 0 独立能级均为纯黑粗线（color=None, LineType="Bold"）
                    bold_levels = [
                        g for g in root.iter("graphic")
                        if g.get("GraphicType") == "Line" and g.get("LineType") == "Bold"
                    ]
                    self.assertEqual(len(bold_levels), 5)
                    neutral_levels = [g for g in bold_levels if g.get("color") is None]
                    gray_levels = [g for g in bold_levels if g.get("color") == "4"]
                    self.assertEqual(len(neutral_levels), 4)
                    self.assertEqual(len(gray_levels), 1)

                elif name == "kj_per_mol":
                    self.assertIn("kJ/mol", plain)

                elif name == "bilingual_complex":
                    ft = root.find("fonttable")
                    self.assertIsNotNone(ft)
                    cjk_fonts = [
                        f for f in ft.findall("font")
                        if "yahei" in (f.get("name") or "").lower() or f.get("id") == "5"
                    ]
                    self.assertTrue(cjk_fonts, "missing CJK sans-serif font declaration in <fonttable>")
                    self.assertIn("反应坐标", plain)
                    self.assertIn("[Pd(PPh", plain)
                    lrep = lint_cdxml(xml, scope="all")
                    self.assertFalse(
                        any(iss.rule_id == "GR8-03" for iss in lrep.issues),
                        f"unexpected GR8-03 on complex label: {lrep.issues}",
                    )

    def test_dual_path_explicit_color_paths_true_okabe_ito(self):
        _, payload = next(item for item in _typical_five_profiles() if item[0] == "dual_selectivity")
        col_payload = copy.deepcopy(payload)
        col_payload["color_paths"] = True
        ir = EnergyProfileIR.from_dict(col_payload)
        layout = plan_energy_profile_layout(ir, style="ACS 1996")
        xml = layout.full_cdxml

        self.assertIs(layout.meta.get("use_color"), True)
        self.assertEqual(layout.meta.get("palette_id"), "okabe_ito_8")
        self.assertEqual(layout.state_count, 5)
        root = _parse_body(xml)
        used_cols = {el.get("color") for el in root.iter() if el.get("color") is not None}
        self.assertIn("5", used_cols)
        self.assertIn("4", used_cols)
        # 色彩 + 线型双编码：Path 0 (color=5) 实线连接，Path 1 (color=4) 虚线连接
        conns = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") != "Bold"
            and abs(float(g.get("BoundingBox").split()[3]) - float(g.get("BoundingBox").split()[1])) > 1.0
        ]
        p0_conns = [g for g in conns if g.get("color") == "5"]
        p1_conns = [g for g in conns if g.get("color") == "4"]
        self.assertTrue(p0_conns and all(g.get("LineType") != "Dashed" for g in p0_conns))
        self.assertTrue(p1_conns and all(g.get("LineType") == "Dashed" for g in p1_conns))
        # 共享 R & P 保持中性纯黑粗线（color=None）
        neutral_bold = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") == "Bold" and g.get("color") is None
        ]
        self.assertEqual(len(neutral_bold), 2)
        _assert_all_golden_and_lint(self, xml, style_name="ACS 1996", ctx="dual_okabe_ito")

    def test_dim1_chemchat_energy_isolation_and_style_switching(self):
        styles = ("ACS 1996", "RSC", "Wiley", "Nature")
        for name, payload in _typical_five_profiles():
            ir = EnergyProfileIR.from_dict(payload)
            orig_xml = plan_energy_profile_layout(ir, style="ACS 1996").full_cdxml
            orig_root = _parse_body(orig_xml)
            orig_level_count = sum(
                1 for g in orig_root.iter("graphic")
                if g.get("GraphicType") == "Line"
                and g.get("LineType") != "Dashed"
                and float(g.get("LineWidth") or "0") >= 1.75
            )
            orig_ct = orig_root.find("colortable")
            orig_colors_rgbs = [
                (c.get("r"), c.get("g"), c.get("b"))
                for c in (orig_ct if orig_ct is not None else [])
            ]

            for st_name in styles:
                with self.subTest(profile=name, style=st_name):
                    srep = apply_style_to_cdxml(orig_xml, st_name, scope="all")
                    styled_xml = srep.cdxml
                    sroot = _parse_body(styled_xml)

                    # 1. ChemChat_Energy <objecttag> 保留
                    tags = [ot for ot in sroot.iter("objecttag") if ot.get("Name") == ENERGY_TAG_NAME]
                    self.assertEqual(len(tags), 1, f"{name}/{st_name}: lost ChemChat_Energy tag")

                    # 2. 坐标轴与台阶相对结构不被反应式行对齐破坏
                    styled_level_bars = [
                        g for g in sroot.iter("graphic")
                        if g.get("GraphicType") == "Line"
                        and g.get("LineType") != "Dashed"
                        and float(g.get("LineWidth") or "0") >= 1.75
                    ]
                    self.assertEqual(len(styled_level_bars), orig_level_count)
                    for bar in styled_level_bars:
                        x0, y0, x1, y1 = (float(v) for v in bar.get("BoundingBox").split()[:4])
                        self.assertLess(abs(y1 - y0), 0.05, f"{name}/{st_name}: level bar tilted")
                        self.assertGreater(abs(x1 - x0), 5.0, f"{name}/{st_name}: level bar collapsed")

                    axis_arrows = [ar for ar in sroot.iter("arrow") if not ar.get("ArrowheadTail")]
                    self.assertEqual(len(axis_arrows), 2, f"{name}/{st_name}: expected X & Y axis arrows")

                    # 3. 多路径单色灰阶 <colortable>（含 #666666）与 color="4" 无损
                    if name == "dual_selectivity":
                        s_ct = sroot.find("colortable")
                        styled_colors = [
                            (c.get("r"), c.get("g"), c.get("b"))
                            for c in (s_ct if s_ct is not None else [])
                        ]
                        self.assertGreaterEqual(len(styled_colors), len(orig_colors_rgbs))
                        self.assertEqual(styled_colors[:len(orig_colors_rgbs)], orig_colors_rgbs)
                        used_cols = {el.get("color") for el in sroot.iter() if el.get("color") is not None}
                        self.assertIn("4", used_cols)

                    # 4. 换样式后全量 lint & golden_auditor 仍 0 误报/0 重叠/页宽达标
                    _assert_all_golden_and_lint(
                        self, styled_xml, style_name=st_name, ctx=f"{name}/{st_name}"
                    )

    def test_dim2_mixed_canvas_exemption_boundary(self):
        # 构造同一文档同时含常规反应式与 ChemChat_Energy 自由能图的混合画布
        rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    [Unit(depict("c1ccccc1", name="Benzene").mol2d, smiles="c1ccccc1", source="test", query="Benzene")],
                    [Unit(depict("Cc1ccccc1", name="Toluene").mol2d, smiles="Cc1ccccc1", source="test", query="Toluene")],
                    reagents_above=["CH3Cl"],
                    conditions_below=["AlCl3"],
                )
            ]
        )
        _, rxn_xml, rxn_rect = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
        ep_ir = EnergyProfileIR.from_dict(_typical_five_profiles()[0][1])
        ep_xml = plan_energy_profile_layout(ep_ir, origin_y=rxn_rect.bottom + 30.0, style="ACS 1996").full_cdxml

        hdr, rxn_body = extract_xml_header(rxn_xml)
        rxn_root = ET.fromstring(rxn_body)
        ep_root = _parse_body(ep_xml)
        rxn_page = rxn_root.find("page")
        ep_page = ep_root.find("page")
        self.assertIsNotNone(rxn_page)
        self.assertIsNotNone(ep_page)

        # 重编号并把自由能 <group> 插入混合画布
        max_id = max((int(el.get("id")) for el in rxn_root.iter() if (el.get("id") or "").isdigit()), default=100)
        ep_grp = copy.deepcopy(ep_page.find("group"))
        self.assertIsNotNone(ep_grp)
        for el in ep_grp.iter():
            if el.get("id"):
                max_id += 1
                el.set("id", str(max_id))
        rxn_page.append(ep_grp)
        mixed_ok_xml = hdr + ET.tostring(rxn_root, encoding="unicode")

        # 自由能图横轴不被 STEP-01 误判（注意常规反应式 Benzene -> Toluene 含 CH3Cl 含碳，可能或不会触发 STEP-01；
        # 重点验证没有任何 STEP-01 指向 ChemChat_Energy 组内部箭头，且单独对能量图/等效平衡反应式零误报）
        rep_mixed = lint_cdxml(mixed_ok_xml, scope="all", check_balance=True)
        ep_ids = {el.get("id") for el in ep_grp.iter() if el.get("id")}
        step01_on_ep = [
            iss for iss in rep_mixed.issues
            if iss.rule_id == "STEP-01" and any(eid in ep_ids for eid in iss.element_ids)
        ]
        self.assertEqual(step01_on_ep, [], f"STEP-01 falsely flagged ChemChat_Energy axis: {step01_on_ep}")

        # 验证仅在平衡反应式 + ChemChat_Energy 混合画布时 0 error / 0 warning
        bal_rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    [Unit(depict("CC=O", name="Acetaldehyde").mol2d, smiles="CC=O", source="test", query="Acetaldehyde")],
                    [Unit(depict("CC(=O)O", name="Acetic acid").mol2d, smiles="CC(=O)O", source="test", query="Acetic acid")],
                    conditions_below=["[O]"],
                )
            ]
        )
        _, bal_xml, bal_rect = plan_reaction_layout(bal_rxn, page_w=540.0, style="ACS 1996")
        bal_hdr, bal_body = extract_xml_header(bal_xml)
        bal_root = ET.fromstring(bal_body)
        bal_page = bal_root.find("page")
        ep_xml2 = plan_energy_profile_layout(ep_ir, origin_y=bal_rect.bottom + 30.0, style="ACS 1996").full_cdxml
        ep_grp2 = copy.deepcopy(_parse_body(ep_xml2).find(".//group"))
        self.assertIsNotNone(ep_grp2)
        max_id2 = max((int(el.get("id")) for el in bal_root.iter() if (el.get("id") or "").isdigit()), default=100)
        for el in ep_grp2.iter():
            if el.get("id"):
                max_id2 += 1
                el.set("id", str(max_id2))
        bal_page.append(ep_grp2)
        mixed_clean_xml = bal_hdr + ET.tostring(bal_root, encoding="unicode")
        rep_clean = lint_cdxml(mixed_clean_xml, scope="all")
        self.assertEqual(rep_clean.error_count, 0, rep_clean.issues)
        self.assertEqual(rep_clean.warning_count, 0, rep_clean.issues)

        # 在同一混合画布的常规区域故意插入五价碳错误，必须被 valence 准确检出
        bad_root = ET.fromstring(extract_xml_header(mixed_clean_xml)[1])
        bad_page = bad_root.find("page")
        frag = ET.SubElement(bad_page, "fragment", {"id": "9500"})
        ET.SubElement(frag, "n", {"id": "9501", "p": "120.00 320.00"})
        for idx, (nx, ny) in enumerate(
            ((134.4, 320.0), (105.6, 320.0), (120.0, 305.6), (120.0, 334.4), (130.0, 330.0)),
            start=9502,
        ):
            ET.SubElement(frag, "n", {"id": str(idx), "p": f"{nx:.2f} {ny:.2f}"})
            ET.SubElement(frag, "b", {"id": str(idx + 20), "B": "9501", "E": str(idx), "Order": "1"})
        mixed_bad_xml = bal_hdr + ET.tostring(bad_root, encoding="unicode")
        rep_bad = lint_cdxml(mixed_bad_xml, scope="all")
        valence_hits = [iss for iss in rep_bad.issues if iss.rule == "valence" and "9501" in iss.element_ids]
        self.assertTrue(valence_hits, f"expected valence error for pentavalent carbon #9501, got {rep_bad.issues}")


class TestEnergyProfilePanelUndoRedoAndOfflineFileMode(unittest.TestCase):
    """C (维度 ④ ⑤): PanelController 20 步 Undo/Redo 完整原子回滚 & 离线 filemode 降级。"""

    def test_dim4_panel_controller_20_step_undo_redo_and_failed_calls_no_push(self):
        self.assertEqual(MAX_UNDO, 20)

        def _ep_plan(states, *, title="", unit="kcal/mol", rev="", style=""):
            dm: dict = {"states": states, "unit": unit}
            if title:
                dm["title"] = title
            if rev:
                dm["revision_of"] = rev
            if style:
                dm["style"] = style
            pl: dict = {"action": "draw_energy_profile", "draw_energy_profile": dm}
            if rev:
                pl["revision_of"] = rev
            return pl

        base_states = [
            {"label": "R", "energy": 0.0},
            {"label": "TS1", "energy": 15.0},
            {"label": "P", "energy": -10.0},
        ]

        # 构造 20 步合法操作（含初次绘制、多轮修订、format_style 换样式与多图绘制）
        # 并在第 6 步与第 13 步后穿插 2 次故意失败的请求
        scripted_plans: list[tuple[bool, str, dict]] = [
            (True, "绘制自由能图 Step-01", _ep_plan(base_states, title="EP-01")),
            (True, "修订 Step-02 提高 TS1", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 18.2}, {"label": "P", "energy": -10.0}], title="EP-02", rev="ir-1")),
            (True, "切换为 RSC 样式 Step-03", {"action": "format_style", "format_style": {"style": "RSC", "scope": "all"}}),
            (True, "修订 Step-04 改单位 kJ/mol", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 76.1}, {"label": "P", "energy": -41.8}], title="EP-04", unit="kJ/mol", rev="ir-1")),
            (True, "切换为 Wiley 样式 Step-05", {"action": "format_style", "format_style": {"style": "Wiley", "scope": "all"}}),
            (True, "修订 Step-06 改双路径", {
                "action": "draw_energy_profile",
                "revision_of": "ir-1",
                "draw_energy_profile": {
                    "revision_of": "ir-1",
                    "title": "EP-06",
                    "unit": "kcal/mol",
                    "paths": [
                        {"name": "Cat", "states": [{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 12.0}, {"label": "P", "energy": -14.0}]},
                        {"name": "Uncat", "states": [{"label": "R", "energy": 0.0}, {"label": "TS1'", "energy": 24.5}, {"label": "P", "energy": -14.0}]},
                    ],
                },
            }),
            # 故意失败 #1：非法单位 eV
            (False, "故意失败：非法单位 eV", _ep_plan(base_states, title="BAD-UNIT", unit="eV")),
            (True, "绘制第二张图 Step-07", _ep_plan(base_states, title="EP-07")),
            (True, "修订 Step-08 改标题", _ep_plan(base_states, title="EP-08", rev="ir-2")),
            (True, "切换为 Nature 样式 Step-09", {"action": "format_style", "format_style": {"style": "Nature", "scope": "all"}}),
            (True, "修订 Step-10 调整能量", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "INT1", "energy": -3.5}, {"label": "TS1", "energy": 14.2}, {"label": "P", "energy": -18.0}], title="EP-10", rev="ir-2")),
            (True, "切换为 ACS 1996 样式 Step-11", {"action": "format_style", "format_style": {"style": "ACS 1996", "scope": "all"}}),
            (True, "修订 Step-12 改 kJ/mol", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 64.0}, {"label": "P", "energy": -32.0}], title="EP-12", unit="kJ/mol", rev="ir-2")),
            (True, "绘制第三张图 Step-13", _ep_plan(base_states, title="EP-13")),
            # 故意失败 #2：未知期刊样式
            (False, "故意失败：未知期刊样式", {"action": "format_style", "format_style": {"style": "NoSuchJournal999", "scope": "all"}}),
            (True, "修订 Step-14", _ep_plan(base_states, title="EP-14", rev="ir-3")),
            (True, "切换为 RSC 样式 Step-15", {"action": "format_style", "format_style": {"style": "RSC", "scope": "all"}}),
            (True, "修订 Step-16", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 19.5}, {"label": "P", "energy": -8.5}], title="EP-16", rev="ir-3")),
            (True, "修订 Step-17", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 20.1}, {"label": "P", "energy": -9.0}], title="EP-17", rev="ir-3")),
            (True, "切换为 Wiley 样式 Step-18", {"action": "format_style", "format_style": {"style": "Wiley", "scope": "all"}}),
            (True, "修订 Step-19", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 21.3}, {"label": "P", "energy": -11.2}], title="EP-19", rev="ir-3")),
            (True, "修订 Step-20", _ep_plan([{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 22.0}, {"label": "P", "energy": -12.5}], title="EP-20", rev="ir-3")),
        ]
        self.assertEqual(sum(1 for ok, _, _ in scripted_plans if ok), 20)
        self.assertEqual(sum(1 for ok, _, _ in scripted_plans if not ok), 2)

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
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(scripted_plans[0][2])},
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )

                ver0 = ctrl.memory.current_version
                xml0 = app.docs[0]._export() if app.docs else ""
                # snapshots[0] 为初始空画布，snapshots[1..20] 为每步执行后的 (memory_version, group_count, canvas_xml)
                snapshots: list[tuple[int, int, str]] = [(ver0, 0, xml0)]
                valid_done = 0

                while scripted_plans:
                    expect_ok, prompt, _ = scripted_plans[0]
                    ctrl.submit(prompt)
                    scripted_plans.pop(0)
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
                        # 失败不入栈，画布与 SessionMemory 版本均保持不变
                        self.assertEqual(len(ctrl.undo_stack), valid_done)
                        self.assertEqual(ctrl.memory.current_version, snapshots[-1][0])
                        self.assertEqual(len(app.docs[0].groups), snapshots[-1][1])
                        self.assertEqual(app.docs[0]._export(), snapshots[-1][2])

                self.assertEqual(valid_done, 20)
                self.assertEqual(len(ctrl.undo_stack), 20)

                # 完整逐级 Undo 20 步，验证每步画布内容与 SessionMemory 版本精确一致
                for k in range(19, -1, -1):
                    ctrl.undo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"undo to step {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver, f"undo step {k} memory version mismatch")
                    self.assertEqual(len(app.docs[0].groups), exp_groups, f"undo step {k} group count mismatch")
                    if k == 0:
                        self.assertEqual(len(app.docs[0].groups), 0)
                    else:
                        self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

                # 完整逐级 Redo 20 步，验证每步画布内容与 SessionMemory 版本精确一致
                for k in range(1, 21):
                    ctrl.redo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"redo to step {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver, f"redo step {k} memory version mismatch")
                    self.assertEqual(len(app.docs[0].groups), exp_groups, f"redo step {k} group count mismatch")
                    self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

    def test_dim5_offline_filemode_fallback_liveunavailable_and_notavailable(self):
        _, payload = _typical_five_profiles()[2]  # dual_selectivity
        plan = {"action": "draw_energy_profile", "draw_energy_profile": payload}

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for label, pf in (("NotAvailable", _no_port_not_available), ("LiveUnavailable", _no_port_live_unavailable)):
                    with self.subTest(err=label):
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=pf,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": _p},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run("画双路径自由能剖面图", "")
                        self.assertTrue(res.ok, f"{label}: {res.summary}")
                        self.assertEqual(res.mode, "file")
                        self.assertIsNotNone(res.report)
                        self.assertIs(res.report.meta.get("unrendered_draft"), True)
                        self.assertIs(res.report.meta.get("rendered_by_chemdraw"), False)
                        self.assertTrue(res.file and pathlib.Path(res.file).exists())

                        xml = pathlib.Path(res.file).read_text(encoding="utf-8")
                        self.assertIn("<?xml", xml)
                        self.assertIn("<!DOCTYPE", xml)
                        self.assertIn(ENERGY_TAG_NAME, xml)
                        _assert_all_golden_and_lint(self, xml, style_name="ACS 1996", ctx=f"filemode_{label}")


class TestEnergyProfileSessionMemoryIncrementalRevision(unittest.TestCase):
    """C (维度 ⑥): SessionMemory 多轮 revision_of 原地增量修订（改单位/改能级/新增对比路径）。"""

    def test_dim6_multiturn_inplace_revision_and_upgrade_to_colored_multipath(self):
        app = FakeApp()
        mem = SessionMemory()
        turns = [
            (
                "绘制一条单路径自由能图：R (0.0) -> TS1 (14.5) -> P (-10.2) kcal/mol",
                {
                    "action": "draw_energy_profile",
                    "draw_energy_profile": {
                        "states": [
                            {"label": "R", "energy": 0.0},
                            {"label": "TS1", "energy": 14.5},
                            {"label": "P", "energy": -10.2},
                        ],
                        "unit": "kcal/mol",
                    },
                },
            ),
            (
                "把刚才的自由能图单位改为 kJ/mol，并把 TS1 能量提高到 78.6",
                {
                    "action": "draw_energy_profile",
                    "revision_of": "ir-1",
                    "draw_energy_profile": {
                        "revision_of": "ir-1",
                        "unit": "kJ/mol",
                        "states": [
                            {"label": "TS1", "energy": 78.6},
                        ],
                    },
                },
            ),
            (
                "再在原图上增加第二条对比路径 Path B（使用彩色区分）：R (0.0) -> TS1' (95.2) -> P (-10.2)",
                {
                    "action": "draw_energy_profile",
                    "revision_of": "ir-1",
                    "draw_energy_profile": {
                        "revision_of": "ir-1",
                        "color_paths": True,
                        "paths": [
                            {
                                "name": "Path B",
                                "states": [
                                    {"label": "R", "energy": 0.0},
                                    {"label": "TS1'", "energy": 95.2},
                                    {"label": "P", "energy": -10.2},
                                ],
                            }
                        ],
                    },
                },
            ),
        ]
        plan_queue = [copy.deepcopy(pl) for _, pl in turns]

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, _pq=plan_queue, **kw: {"text": "", "plan": _pq.pop(0)},
                    session_memory=mem,
                )

                # Turn 1: 单路径黑白图 -> ir-1
                r1 = runner.run(turns[0][0], "")
                self.assertTrue(r1.ok, r1.summary)
                self.assertEqual(len(app.docs[0].groups), 1)
                snap1 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap1)
                self.assertEqual(snap1.kind, "energy_profile")
                xml1 = app.docs[0]._export()
                self.assertIn("kcal/mol", _plain_text(xml1))
                root1 = _parse_body(xml1)
                self.assertEqual(
                    [el for el in root1.iter() if el.tag in ("graphic", "arrow", "s") and el.get("color") is not None],
                    [],
                )

                # Turn 2: 原地增量改单位为 kJ/mol 且提高 TS1 能量至 78.6
                r2 = runner.run(turns[1][0], "")
                self.assertTrue(r2.ok, r2.summary)
                self.assertIs(r2.report.meta.get("replaced_in_place"), True)
                self.assertEqual(len(app.docs[0].groups), 1, "turn 2 should replace in-place, not stack 2 groups")
                snap2 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap2)
                self.assertEqual(snap2.ir_dict["unit"], "kJ/mol")
                ts1_st = next(st for st in snap2.ir_dict["paths"][0]["states"] if st["label"] == "TS1")
                self.assertAlmostEqual(ts1_st["energy"], 78.6, places=2)
                xml2 = app.docs[0]._export()
                plain2 = _plain_text(xml2)
                self.assertIn("kJ/mol", plain2)
                self.assertIn("78.6", plain2)
                self.assertIn("\u221210.2", plain2)

                # Turn 3: 原地升级为双路径 Okabe–Ito 彩色（<colortable> 同步生效，全绿）
                r3 = runner.run(turns[2][0], "")
                self.assertTrue(r3.ok, r3.summary)
                self.assertIs(r3.report.meta.get("replaced_in_place"), True)
                self.assertEqual(len(app.docs[0].groups), 1, "turn 3 should replace in-place, still 1 <group>")
                snap3 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap3)
                self.assertEqual(len(snap3.ir_dict["paths"]), 2)

                # 检查写入 COM 的完整 CDXML（含同步后的 Okabe–Ito <colortable>）与导出画布 XML
                raw_put = app.docs[0].recorded_put_payloads[-1][1]
                last_put_cdxml = (
                    raw_put.tobytes().decode("utf-8")
                    if isinstance(raw_put, memoryview)
                    else (raw_put.decode("utf-8") if isinstance(raw_put, (bytes, bytearray)) else str(raw_put))
                )
                put_root = _parse_body(last_put_cdxml)
                ct = put_root.find("colortable")
                self.assertIsNotNone(ct, "replaced CDXML must include synchronized <colortable>")
                self.assertGreaterEqual(len(ct.findall("color")), 6)
                used_cols = {el.get("color") for el in put_root.iter() if el.get("color") is not None}
                self.assertIn("5", used_cols)
                self.assertIn("4", used_cols)
                _assert_all_golden_and_lint(self, last_put_cdxml, style_name="ACS 1996", ctx="turn3_put_cdxml")

                xml3 = app.docs[0]._export()
                self.assertIn("95.2", _plain_text(xml3))
                self.assertIn("Path B", _plain_text(xml3))
                _assert_all_golden_and_lint(self, xml3, style_name="ACS 1996", ctx="turn3_exported")

    def test_auto_inferred_revision_without_explicit_uid(self):
        app = FakeApp()
        mem = SessionMemory()
        plans = [
            {
                "action": "draw_energy_profile",
                "draw_energy_profile": {
                    "states": [
                        {"label": "R", "energy": 0.0},
                        {"label": "TS1", "energy": 14.0},
                        {"label": "P", "energy": -8.0},
                    ],
                    "unit": "kcal/mol",
                },
            },
            {
                # 模型省略 revision_of，仅传新单位，由 backfill_energy_profile_plan 自动回填 ir-1
                "action": "draw_energy_profile",
                "draw_energy_profile": {
                    "unit": "kJ/mol",
                },
            },
        ]
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plans.pop(0))},
                    session_memory=mem,
                )
                r1 = runner.run("画自由能图 R -> TS1 -> P", "")
                self.assertTrue(r1.ok, r1.summary)
                self.assertEqual(len(app.docs[0].groups), 1)

                r2 = runner.run("把刚才的自由能图单位换成 kJ/mol", "")
                self.assertTrue(r2.ok, r2.summary)
                self.assertIs(r2.report.meta.get("replaced_in_place"), True)
                self.assertEqual(len(app.docs[0].groups), 1)
                self.assertIn("kJ/mol", _plain_text(app.docs[0]._export()))

    def test_round2_bold_bars_complex_subscript_and_roundtrip_headless_arrow(self):
        from chemchat.energy_profile import _profile_runs, build_energy_profile_cdxml, check_energy_profile_geometry

        runs = _profile_runs("反应物 [Pd(PPh3)2]")
        sub_digits = [txt for txt, face in runs if face & 32]
        self.assertEqual(sub_digits, ["3", "2"])
        self.assertEqual(_profile_runs("氧化加成 TS1"), [("氧化加成 TS1", 0)])

        ir = EnergyProfileIR.from_dict(
            {
                "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "TS1", "energy": 18.0},
                    {"label": "P", "energy": -12.0},
                ],
                "unit": "kcal/mol",
            }
        )
        cdxml = build_energy_profile_cdxml(ir)
        root = _parse_body(cdxml)
        bold_bars = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") == "Bold"
        ]
        self.assertEqual(len(bold_bars), 3)

        # 模拟 ChemDraw 23.1.1 回读导出：将斜向虚线 <graphic GraphicType="Line"> 转为无箭尖 <arrow>
        sim_xml = cdxml
        sim_root = _parse_body(sim_xml)
        page = sim_root.find("page")
        grp = page.find("group")
        for gr in list(grp.findall("graphic")):
            if gr.get("LineType") == "Dashed":
                bb = (gr.get("BoundingBox") or "").split()
                if len(bb) == 4:
                    ar = ET.Element(
                        "arrow",
                        {
                            "id": gr.get("id") or "999",
                            "BoundingBox": gr.get("BoundingBox") or "",
                            "FillType": "None",
                            "ArrowheadType": "Solid",
                            "LineType": "Dashed",
                            "Tail3D": f"{bb[0]} {bb[1]} 0.0",
                            "Head3D": f"{bb[2]} {bb[3]} 0.0",
                        },
                    )
                    grp.remove(gr)
                    grp.append(ar)
        sim_out = ET.tostring(sim_root, encoding="unicode")
        self.assertEqual(check_energy_profile_geometry(sim_out), [])

    def test_user_feedback_catalyzed_uncatalyzed_wiley_regression(self):
        """第 3 轮用户真实场景回归：双路径 kJ/mol 默认纯黑白灰阶 + 切换 Wiley + RDS 必标 + 斜体 G + 紧凑 Y 轴。"""
        from chemchat.energy_profile import ENERGY_META_TAG_NAME

        payload = {
            "paths": [
                {
                    "name": "Catalyzed",
                    "states": [
                        {"label": "R", "energy": 0.0},
                        {"label": "INT1", "energy": -18.8},
                        {"label": "TS1", "energy": 70.3},
                        {"label": "INT2", "energy": -34.3},
                        {"label": "TS2", "energy": 47.7},
                        {"label": "P", "energy": -94.6},
                    ],
                },
                {
                    "name": "Uncatalyzed",
                    "states": [
                        {"label": "R", "energy": 0.0},
                        {"label": "TS1'", "energy": 110.9},
                        {"label": "P", "energy": -94.6},
                    ],
                },
            ],
            "unit": "kJ/mol",
        }
        ir = EnergyProfileIR.from_dict(payload)
        lay_acs = plan_energy_profile_layout(ir, style="ACS 1996")

        # 1. 严格保持输入态序
        self.assertEqual([st.label for st in ir.paths[0].states], ["R", "INT1", "TS1", "INT2", "TS2", "P"])
        self.assertEqual([st.label for st in ir.paths[1].states], ["R", "TS1'", "P"])

        # 2. Y 轴紧缩，杜绝 -150 过度留白
        y_lo, y_hi = lay_acs.meta["y_range"]
        self.assertGreaterEqual(y_lo, -125.0, f"Y-axis bottom too wasteful: y_lo={y_lo}")
        self.assertLessEqual(y_hi, 145.0, f"Y-axis top too wasteful: y_hi={y_hi}")

        # 3. 两条路径决速步 RDS (89.1 与 110.9) 均必标
        drawn = lay_acs.meta["drawn_barriers"]
        drawn_dgs = [round(d["dg"], 1) for d in drawn]
        self.assertIn(89.1, drawn_dgs, f"Missing Catalyzed RDS 89.1 in {drawn}")
        self.assertIn(110.9, drawn_dgs, f"Missing Uncatalyzed RDS 110.9 in {drawn}")

        # 4. 默认纯黑白灰阶，切换 Wiley 样式后零失真且纵轴转为 ΔG [kJ mol−1]（含斜体 G 与上标 −1）
        wiley_xml = apply_style_to_cdxml(lay_acs.full_cdxml, "Wiley", scope="all").cdxml
        _assert_all_golden_and_lint(self, lay_acs.full_cdxml, style_name="ACS 1996", ctx="user_feedback_acs")
        _assert_all_golden_and_lint(self, wiley_xml, style_name="Wiley", ctx="user_feedback_wiley")

        wroot = _parse_body(wiley_xml)
        meta_ot = next(ot for ot in wroot.iter("objecttag") if ot.get("Name") == ENERGY_META_TAG_NAME)
        meta_obj = json.loads(meta_ot.get("Value"))
        self.assertEqual([s["label"] for s in meta_obj["paths"][0]["states"]], ["R", "INT1", "TS1", "INT2", "TS2", "P"])

        # 零彩色色相：所有被引用色板条目均满足 r == g == b
        ct = wroot.find("colortable")
        self.assertIsNotNone(ct)
        ct_rgbs = [
            (float(c.get("r") or 0), float(c.get("g") or 0), float(c.get("b") or 0))
            for c in ct.findall("color")
        ]
        used_cols = {el.get("color") for el in wroot.iter() if el.get("color") is not None}
        self.assertEqual(used_cols, {"4"})
        r4, g4, b4 = ct_rgbs[2]
        self.assertAlmostEqual(r4, 0.4, places=3)
        self.assertAlmostEqual(g4, 0.4, places=3)
        self.assertAlmostEqual(b4, 0.4, places=3)

        # 图例样本与连接线 100% 同源（Path 0 纯黑实线，Path 1 深灰虚线）
        sloped_conns = [
            g for g in wroot.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") != "Bold"
            and abs(float(g.get("BoundingBox").split()[3]) - float(g.get("BoundingBox").split()[1])) > 1.0
        ]
        p0_conns = [g for g in sloped_conns if g.get("color") is None]
        p1_conns = [g for g in sloped_conns if g.get("color") == "4"]
        self.assertTrue(p0_conns and all(g.get("LineType") != "Dashed" for g in p0_conns))
        self.assertTrue(p1_conns and all(g.get("LineType") == "Dashed" for g in p1_conns))

        # 杜绝超长水平辅助虚线（所有水平虚线均 <= 60 pt）
        horiz_dashed = [
            abs(float(g.get("BoundingBox").split()[2]) - float(g.get("BoundingBox").split()[0]))
            for g in wroot.iter("graphic")
            if g.get("GraphicType") == "Line" and g.get("LineType") == "Dashed"
            and abs(float(g.get("BoundingBox").split()[3]) - float(g.get("BoundingBox").split()[1])) < 0.1
        ]
        self.assertTrue(horiz_dashed)
        self.assertLessEqual(max(horiz_dashed), 60.0, f"Found overly long horizontal dashed line: {horiz_dashed}")

        # 纵轴为 ΔG [kJ mol−1]，Δ 正体、G 斜体、−1 上标；ΔG‡ 标注同样斜体 G
        y_axis_t = next(t for t in wroot.iter("t") if "mol" in "".join(t.itertext()))
        self.assertEqual("".join(y_axis_t.itertext()).strip(), "\u0394G [kJ mol\u22121]")
        y_runs = [(s.text, int(s.get("face") or "0")) for s in y_axis_t.findall("s")]
        self.assertTrue(any(txt == "\u0394" and (fc & 2) == 0 for txt, fc in y_runs), f"Δ should be upright: {y_runs}")
        self.assertTrue(any(txt == "G" and (fc & 2) != 0 for txt, fc in y_runs), f"G should be italic: {y_runs}")
        self.assertTrue(any(txt == "\u22121" and (fc & 64) != 0 for txt, fc in y_runs), f"−1 should be superscript: {y_runs}")

        barrier_ts = [t for t in wroot.iter("t") if "\u2021" in "".join(t.itertext())]
        self.assertGreaterEqual(len(barrier_ts), 2)
        for bt in barrier_ts:
            bruns = [(s.text, int(s.get("face") or "0")) for s in bt.findall("s")]
            self.assertTrue(any(txt == "G" and (fc & 2) != 0 for txt, fc in bruns), f"Barrier G not italic: {bruns}")

        # 切回 ACS 1996 后纵轴自动恢复为 ΔG (kJ/mol)（仍保持斜体 G）
        back_acs = apply_style_to_cdxml(wiley_xml, "ACS 1996", scope="all").cdxml
        _assert_all_golden_and_lint(self, back_acs, style_name="ACS 1996", ctx="user_feedback_back_acs")
        aroot = _parse_body(back_acs)
        y_acs_t = next(t for t in aroot.iter("t") if "kJ/mol" in "".join(t.itertext()))
        self.assertEqual("".join(y_acs_t.itertext()).strip(), "\u0394G (kJ/mol)")
        self.assertTrue(any(s.text == "G" and (int(s.get("face") or "0") & 2) != 0 for s in y_acs_t.findall("s")))

    def test_pes_topology_guard_linter_and_memory_order_protection(self):
        """势能面拓扑硬门禁（PES-01/02/03）、Linter 真实审计（PES-01..05）与多轮修订防颠倒恢复。"""
        from chemchat.ir import validate_energy_profile_topology
        from chemchat.memory import backfill_energy_profile_plan

        # 1. 颠倒非法拓扑 R -> TS1 -> INT1 -> INT2 -> TS2 -> P（INT1 -> INT2 内部极小值直连）
        swapped_payload = {
            "states": [
                {"label": "R", "energy": 0.0},
                {"label": "TS1", "energy": 70.3},
                {"label": "INT1", "energy": -18.8},
                {"label": "INT2", "energy": -34.3},
                {"label": "TS2", "energy": 47.7},
                {"label": "P", "energy": -94.6},
            ],
            "unit": "kJ/mol",
        }
        guard_errs = agent._find_tool_validation_errors("draw_energy_profile", swapped_payload)
        self.assertTrue(any("PES-01" in e for e in guard_errs), f"Expected PES-01 guard error, got {guard_errs}")

        # 若绕过守卫强行落盘，lint_cdxml 必须捕获 PES-01 (pes_adjacent_minima)
        bad_cdxml = plan_energy_profile_layout(EnergyProfileIR.from_dict(swapped_payload)).full_cdxml
        bad_lint = lint_cdxml(bad_cdxml, rules=["all"])
        pes01_hits = [iss for iss in bad_lint.issues if iss.rule_id == "PES-01" and iss.code == "pes_adjacent_minima"]
        self.assertTrue(pes01_hits, f"Expected PES-01 lint hit, got {bad_lint.issues}")
        self.assertEqual(pes01_hits[0].severity, "error")

        # 2. PES-02 相邻 TS 直连 & PES-03 非局部极大值 TS
        adj_ts_payload = {
            "states": [
                {"label": "R", "energy": 0.0},
                {"label": "TS1", "energy": 18.0},
                {"label": "TS2", "energy": 22.0},
                {"label": "P", "energy": -10.0},
            ],
        }
        self.assertTrue(any("PES-02" in e for e in agent._find_tool_validation_errors("draw_energy_profile", adj_ts_payload)))
        adj_lint = lint_cdxml(plan_energy_profile_layout(EnergyProfileIR.from_dict(adj_ts_payload)).full_cdxml, rules=["all"])
        self.assertTrue(any(iss.rule_id == "PES-02" for iss in adj_lint.issues))

        low_ts_payload = {
            "states": [
                {"label": "R", "energy": 0.0},
                {"label": "TS1", "energy": -5.0},
                {"label": "P", "energy": -12.0},
            ],
        }
        self.assertTrue(any("PES-03" in e for e in agent._find_tool_validation_errors("draw_energy_profile", low_ts_payload)))
        low_lint = lint_cdxml(plan_energy_profile_layout(EnergyProfileIR.from_dict(low_ts_payload)).full_cdxml, rules=["all"])
        self.assertTrue(any(iss.rule_id == "PES-03" for iss in low_lint.issues))

        # 3. PES-04 漏标 RDS 与 PES-05 压线/撞字被 lint_cdxml 真实捕获
        ok_ir = EnergyProfileIR.from_dict({
            "states": [
                {"label": "R", "energy": 0.0},
                {"label": "TS1", "energy": 18.0},
                {"label": "P", "energy": -12.0},
            ],
        })
        ok_cdxml = plan_energy_profile_layout(ok_ir).full_cdxml
        hdr, body = extract_xml_header(ok_cdxml)
        r_no_rds = ET.fromstring(body)
        grp = r_no_rds.find(".//group")
        for ar in list(grp.findall("arrow")):
            if ar.get("ArrowheadTail") == "Full":
                grp.remove(ar)
        no_rds_lint = lint_cdxml(hdr + ET.tostring(r_no_rds, encoding="unicode"), rules=["all"])
        self.assertTrue(any(iss.rule_id == "PES-04" for iss in no_rds_lint.issues), f"Expected PES-04, got {no_rds_lint.issues}")

        # 故意将某文本移到能级粗线上制造真压线碰撞，验证 PES-05 必抓
        r_coll = ET.fromstring(body)
        grp_c = r_coll.find(".//group")
        bar_g = next(g for g in grp_c.findall("graphic") if g.get("LineType") == "Bold")
        bx0, by0, bx1, _ = [float(v) for v in bar_g.get("BoundingBox").split()]
        t_hit = next(t for t in grp_c.findall("t") if "TS1" in "".join(t.itertext()))
        t_hit.set("p", f"{0.5 * (bx0 + bx1):.2f} {by0 + 2.0:.2f}")
        coll_lint = lint_cdxml(hdr + ET.tostring(r_coll, encoding="unicode"), rules=["all"])
        self.assertTrue(any(iss.rule_id == "PES-05" for iss in coll_lint.issues), f"Expected PES-05, got {coll_lint.issues}")

        # 4. 首步无垒 R -> INT1 -> TS1 -> P 与末步无垒 R -> TS1 -> INT1 -> P 均合法放行
        for valid_name, valid_states in (
            ("barrierless_first", [{"label": "R", "energy": 0.0}, {"label": "INT1", "energy": -5.0}, {"label": "TS1", "energy": 14.0}, {"label": "P", "energy": -18.0}]),
            ("barrierless_last", [{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 15.0}, {"label": "INT1", "energy": -6.0}, {"label": "P", "energy": -16.0}]),
        ):
            with self.subTest(case=valid_name):
                self.assertEqual(agent._find_tool_validation_errors("draw_energy_profile", {"states": valid_states}), [])
                self.assertEqual(validate_energy_profile_topology(EnergyProfileIR.from_dict({"states": valid_states})), [])
                v_xml = plan_energy_profile_layout(EnergyProfileIR.from_dict({"states": valid_states})).full_cdxml
                _assert_all_golden_and_lint(self, v_xml, style_name="ACS 1996", ctx=valid_name)

        # 5. backfill_energy_profile_plan 多轮修订防意外颠倒顺序恢复
        from chemchat.memory import IRSnapshot

        mem = SessionMemory()
        base_ir = EnergyProfileIR.from_dict({
            "states": [
                {"label": "R", "energy": 0.0},
                {"label": "INT1", "energy": -4.5},
                {"label": "TS1", "energy": 16.8},
                {"label": "INT2", "energy": -8.2},
                {"label": "TS2", "energy": 11.4},
                {"label": "P", "energy": -22.6},
            ],
            "unit": "kcal/mol",
        })
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="energy_profile", ir_dict=base_ir.to_dict(), summary="base"))
        bad_rev_plan = {
            "action": "draw_energy_profile",
            "revision_of": "ir-1",
            "draw_energy_profile": {
                "revision_of": "ir-1",
                "unit": "kJ/mol",
                "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "TS1", "energy": 70.3},
                    {"label": "INT1", "energy": -18.8},
                    {"label": "INT2", "energy": -34.3},
                    {"label": "TS2", "energy": 47.7},
                    {"label": "P", "energy": -94.6},
                ],
            },
        }
        fixed_plan, snap = backfill_energy_profile_plan(bad_rev_plan, mem, "把刚才的自由能图单位换成 kJ/mol")
        self.assertIsNotNone(snap)
        fixed_states = fixed_plan["draw_energy_profile"]["paths"][0]["states"]
        self.assertEqual([s["label"] for s in fixed_states], ["R", "INT1", "TS1", "INT2", "TS2", "P"])
        self.assertAlmostEqual(fixed_states[1]["energy"], -18.8, places=2)
        self.assertAlmostEqual(fixed_states[2]["energy"], 70.3, places=2)

    def test_round4_stereo_subscript_ascending_barriers_and_dual_slot_avoidance(self):
        """第 4 轮精修回归：P_endo/P_exo 真下标斜体、(endo)/(exo) 图例斜体、能垒上升侧优先与双路径防斜穿。"""
        from chemchat.energy_profile import _assign_x_slots, _profile_runs

        # 1. P_endo / P_exo 去除字面下划线并渲染为斜体下标；Major (endo) / Minor (exo) 括号内斜体
        self.assertEqual(_profile_runs("P_endo", base_face=1), [("P", 1), ("endo", 35)])
        self.assertEqual(_profile_runs("P_exo", base_face=1), [("P", 1), ("exo", 35)])
        self.assertEqual(_profile_runs("Major (endo)", base_face=0), [("Major (", 0), ("endo", 2), (")", 0)])
        self.assertEqual(_profile_runs("Minor (exo)", base_face=0), [("Minor (", 0), ("exo", 2), (")", 0)])

        ep4_ir = EnergyProfileIR.from_dict(
            {
                "paths": [
                    {"name": "Major (endo)", "states": [{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 72.5}, {"label": "P_endo", "energy": -38.6}]},
                    {"name": "Minor (exo)", "states": [{"label": "R", "energy": 0.0}, {"label": "TS2", "energy": 89.4}, {"label": "P_exo", "energy": -24.1}]},
                ],
                "unit": "kJ/mol",
                "style": "Wiley",
            }
        )
        ep4_xml = plan_energy_profile_layout(ep4_ir).full_cdxml
        _assert_all_golden_and_lint(self, ep4_xml, style_name="Wiley", ctx="round4_ep04_stereo")
        self.assertNotIn("P_endo", _plain_text(ep4_xml))
        self.assertNotIn("P_exo", _plain_text(ep4_xml))
        ep4_root = _parse_body(ep4_xml)
        self.assertTrue(any(s.text == "endo" and (int(s.get("face") or "0") & 34) == 34 for s in ep4_root.iter("s")))
        self.assertTrue(any(s.text == "exo" and (int(s.get("face") or "0") & 34) == 34 for s in ep4_root.iter("s")))

        # 2. EP-01 / EP-02 单路径全部能垒双箭头默认位于上升侧（箭头 x 位于对应 TS 横杠左侧或中心内）
        for name, states in (
            ("EP-01", [{"label": "R", "energy": 0.0}, {"label": "INT1", "energy": -4.5}, {"label": "TS1", "energy": 16.8}, {"label": "INT2", "energy": -8.2}, {"label": "TS2", "energy": 11.4}, {"label": "P", "energy": -22.6}]),
            ("EP-02", [{"label": "R", "energy": 0.0}, {"label": "TS1", "energy": 12.3}, {"label": "INT1", "energy": -15.7}, {"label": "TS2", "energy": -3.2}, {"label": "P", "energy": -28.4}]),
        ):
            xml = plan_energy_profile_layout(EnergyProfileIR.from_dict({"states": states, "unit": "kcal/mol"})).full_cdxml
            _assert_all_golden_and_lint(self, xml, style_name="ACS 1996", ctx=f"round4_{name}")
            root = _parse_body(xml)
            bar_xs = sorted(
                (float(g.get("BoundingBox").split()[0]), float(g.get("BoundingBox").split()[2]))
                for g in root.iter("graphic")
                if g.get("GraphicType") == "Line" and g.get("LineType") == "Bold"
            )
            ts_idxs = [i for i, st in enumerate(states) if "TS" in st["label"]]
            barrier_xs = sorted(
                float(ar.get("Head3D").split()[0])
                for ar in root.iter("arrow")
                if ar.get("ArrowheadTail")
            )
            self.assertEqual(len(barrier_xs), len(ts_idxs), f"{name} missing barriers")
            for bx, ti in zip(barrier_xs, ts_idxs):
                ts_cx = 0.5 * (bar_xs[ti][0] + bar_xs[ti][1])
                self.assertLessEqual(bx, ts_cx + 1.0, f"{name} TS index {ti} barrier landed on descending side: bx={bx}, ts_cx={ts_cx}")

        # 3. EP-03 双路径插值 TS1' 自动错位，避免 TS1' -> P 斜虚线斜穿 TS1 横杠
        ep3_ir = EnergyProfileIR.from_dict(
            {
                "paths": [
                    {"name": "Catalyzed", "states": [{"label": "R", "energy": 0.0}, {"label": "INT1", "energy": -5.2}, {"label": "TS1", "energy": 12.4}, {"label": "P", "energy": -14.8}]},
                    {"name": "Uncatalyzed", "states": [{"label": "R", "energy": 0.0}, {"label": "TS1'", "energy": 26.5}, {"label": "P", "energy": -14.8}]},
                ],
                "unit": "kcal/mol",
            }
        )
        slots, _ = _assign_x_slots(ep3_ir.paths)
        self.assertNotAlmostEqual(slots[1][1], 1.5, places=2)
        ep3_xml = plan_energy_profile_layout(ep3_ir).full_cdxml
        _assert_all_golden_and_lint(self, ep3_xml, style_name="ACS 1996", ctx="round4_ep03_avoid")


if __name__ == "__main__":
    unittest.main()

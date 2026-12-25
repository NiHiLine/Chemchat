"""ISSUE-009 回归测试：出版级排版精修与统一富文本引擎。

覆盖：
  1. chemchat/richtext.py 单元测试（预留机理符号、化学式上下标双模式、ACS 1996 斜体构型正反例）；
  2. 多行反应紧凑行距与按行自适应行高（5 步 (S)-fluoxetine 稳居单页 540×720 pt 内）；
  3. 宽共反应物单步防超宽三级压缩（苯 + 3-氯丙酰氯单页不超宽；极端 3 大反应物 Tier 3 断行）；
  4. 折行串联行首 '+' 视觉对齐（紧贴左边距 block_origin_x 且无孤立漂浮感）；
  5. 离线 file-mode 回归与跨模块兼容性矩阵（style_apply 幂等性、linter 零假阳性、PanelController Undo/Redo）。
"""
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat.chem2d import depict
from chemchat.compounds import Compound
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.filemode import write_reaction_file_mode
from chemchat.linter import lint_cdxml
from chemchat.options import RenderOptions
from chemchat.prepare import Unit, prepare_units
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionScheme,
    ReactionStepSpec,
    plan_reaction_layout,
)
from chemchat.richtext import (
    FACE_BOLD,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    MECH_SYMBOLS,
    italicize_descriptors,
    mech_symbol_runs,
    rich_runs,
    rich_runs_detailed,
    tokenize_formula,
)
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import PanelController
from fakecom import FakeApp


def _unit(smiles: str, name: str, query: str = "") -> Unit:
    return Unit(mol=depict(smiles, name=name).mol2d, smiles=smiles, query=query or name)


def _fluoxetine_pathway() -> tuple[ReactionPathwayScheme, list[Unit]]:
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
    assert errs == [], errs
    m = {u.query: u for u in units}
    pw = ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [m["Benzene"], m["3-chloropropionyl chloride"]],
                [m["3-chloropropiophenone"]],
                ["AlCl3"],
                ["CH2Cl2, 0 °C, 2 h"],
                "90%",
            ),
            ReactionStepSpec(
                [m["3-chloropropiophenone"]],
                [m["(S)-3-chloro-1-phenylpropan-1-ol"]],
                ["(S)-CBS (5 mol%)", "BH3·THF"],
                ["THF, 0 °C, 1 h"],
                "94%, 96% ee",
            ),
            ReactionStepSpec(
                [m["(S)-3-chloro-1-phenylpropan-1-ol"]],
                [m["(S)-3-iodo-1-phenylpropan-1-ol"]],
                ["NaI (2.0 equiv)"],
                ["acetone, reflux, 6 h"],
                "92%",
            ),
            ReactionStepSpec(
                [m["(S)-3-iodo-1-phenylpropan-1-ol"]],
                [m["(S)-3-(methylamino)-1-phenylpropan-1-ol"]],
                ["MeNH2 (40% aq.)"],
                ["EtOH, 60 °C, 8 h"],
                "86%",
            ),
            ReactionStepSpec(
                [m["(S)-3-(methylamino)-1-phenylpropan-1-ol"], m["4-chlorobenzotrifluoride"]],
                [m["(S)-fluoxetine"]],
                ["NaH (1.5 equiv)"],
                ["DMSO, 80 °C, 4 h"],
                "82%",
            ),
        ]
    )
    return pw, units


class TestRichTextEngine(unittest.TestCase):
    def test_reserved_mechanism_symbols(self):
        self.assertEqual(
            set(MECH_SYMBOLS.keys()),
            {"plus_circle", "minus_circle", "delta_plus", "delta_minus", "radical", "ts"},
        )
        self.assertEqual(mech_symbol_runs("plus_circle"), [("\u2295", FACE_PLAIN)])
        self.assertEqual(mech_symbol_runs("minus_circle"), [("\u2296", FACE_PLAIN)])
        self.assertEqual(
            mech_symbol_runs("delta_plus"),
            [("\u03b4", FACE_PLAIN), ("+", FACE_SUPERSCRIPT)],
        )
        self.assertEqual(
            mech_symbol_runs("delta_minus"),
            [("\u03b4", FACE_PLAIN), ("\u2212", FACE_SUPERSCRIPT)],
        )
        self.assertEqual(mech_symbol_runs("radical"), [("\u2022", FACE_BOLD)])
        self.assertEqual(mech_symbol_runs("ts"), [("\u2021", FACE_SUPERSCRIPT)])
        with self.assertRaises(ValueError):
            mech_symbol_runs("unknown_mech_sym")

    def test_formula_dual_modes_and_mixed_solvent(self):
        exp = tokenize_formula("SO4^2-, Fe3+, Pd(PPh3)4", formula_mode="explicit")
        self.assertIsNotNone(exp)
        self.assertIn(("4", FACE_SUBSCRIPT), exp)
        self.assertIn(("2\u2212", FACE_SUPERSCRIPT), exp)
        self.assertIn(("3+", FACE_SUPERSCRIPT), exp)

        fm = tokenize_formula("H2O/AcOH, CH2Cl2", formula_mode="formula")
        self.assertIsNotNone(fm)
        self.assertEqual(fm[0], ("H2O/AcOH", 96))
        self.assertIn(("CH2Cl2", 96), fm)

    def test_acs_italic_descriptors_positives_and_negatives(self):
        positives = [
            ("(R)-limonene", [("(", 0), ("R", 2), (")-limonene", 0)]),
            ("(S)-fluoxetine", [("(", 0), ("S", 2), (")-fluoxetine", 0)]),
            ("(E)-stilbene", [("(", 0), ("E", 2), (")-stilbene", 0)]),
            ("(Z)-2-butene", [("(", 0), ("Z", 2), (")-2-butene", 0)]),
            ("(1R,2S)-indanol", [("(1", 0), ("R", 2), (",2", 0), ("S", 2), (")-indanol", 0)]),
            ("cis-2-butene", [("cis", 2), ("-2-butene", 0)]),
            ("trans-stilbene", [("trans", 2), ("-stilbene", 0)]),
            ("o-xylene", [("o", 2), ("-xylene", 0)]),
            ("m-CPBA", [("m", 2), ("-CPBA", 0)]),
            ("p-TsOH", [("p", 2), ("-TsOH", 0)]),
            ("N-methylaniline", [("N", 2), ("-methylaniline", 0)]),
            ("N,N-dimethylformamide", [("N", 2), (",", 0), ("N", 2), ("-dimethylformamide", 0)]),
            ("O-acetylsalicylic acid", [("O", 2), ("-acetylsalicylic acid", 0)]),
            (
                "(R)-2-Chloro-N-methyl-N-phenylpropanamide",
                [
                    ("(", 0),
                    ("R", 2),
                    (")-2-Chloro-", 0),
                    ("N", 2),
                    ("-methyl-", 0),
                    ("N", 2),
                    ("-phenylpropanamide", 0),
                ],
            ),
            (
                'only one stereocenter (C1); "(1R,2S)" not defined',
                [
                    ('only one stereocenter (C1); "(1', 0),
                    ("R", 2),
                    (",2", 0),
                    ("S", 2),
                    (')" not defined', 0),
                ],
            ),
        ]
        for text, expected in positives:
            self.assertEqual(italicize_descriptors(text), expected, text)

        from chemchat.compounds import _pretty
        self.assertEqual(_pretty("p-toluenesulfonic acid monohydrate"), "p-Toluenesulfonic acid monohydrate")
        self.assertEqual(_pretty("cis-2-butene"), "cis-2-Butene")

        # 粗体标题应保留 FACE_BOLD -> face=3 (1 | 2)
        bold_runs = rich_runs("(S)-fluoxetine", base_face=FACE_BOLD, formulas=False, italics=True)
        self.assertEqual(bold_runs, [("(", 1), ("S", 3), (")-fluoxetine", 1)])

        # 混合化学式 + 斜体前缀：p-TsOH·H2O
        mixed = rich_runs_detailed("p-TsOH·H2O", formula_mode="explicit")
        self.assertTrue(mixed.has_formula)
        self.assertTrue(mixed.has_italic)
        self.assertEqual(
            mixed.runs,
            [("p", 2), ("-TsOH·H", 0), ("2", 32), ("O", 0)],
        )

        # 反例不得误伤
        negatives = [
            "rt",
            "2 h",
            "20 °C",
            "88%",
            "5 mol%",
            "Step 1",
            "Scheme 2",
            "3a",
            "Francis",
            "transition",
            "NaOH",
            "O-H",
            "N-H",
            "2-bromo-propene",
            "(s)",
            "Ph-O-Me",
        ]
        for text in negatives:
            res = rich_runs_detailed(text)
            self.assertFalse(res.has_formula, f"unexpected formula in {text!r}: {res.runs}")
            self.assertFalse(res.has_italic, f"unexpected italic in {text!r}: {res.runs}")


class TestPublicationLayoutRefinements(unittest.TestCase):
    def test_five_step_fluoxetine_fits_single_page_with_compact_rows(self):
        pw, _ = _fluoxetine_pathway()
        steps, xml, rect = plan_reaction_layout(pw, style="ACS 1996")
        root = ET.fromstring(xml)
        pg = root.find("page")
        self.assertEqual(pg.get("WidthPages"), "1")
        self.assertEqual(pg.get("HeightPages"), "1")
        self.assertLessEqual(rect.right, 504.0)
        self.assertLessEqual(rect.bottom, 684.0)

        # 默认紧凑行距显著矮于关闭紧凑行距版本
        _, _, rect_loose = plan_reaction_layout(pw, style="ACS 1996", compact_rows=False)
        self.assertLess(rect.bottom, rect_loose.bottom - 50.0)

        # 所有步骤矩形零重叠
        for i in range(len(steps)):
            for j in range(i + 1, len(steps)):
                self.assertEqual(steps[i].target_rect.overlap_area(steps[j].target_rect), 0.0)

        # (S)- 化合物名称保持构型斜体（长名 regular+italic face="2"，短名 bold+italic face="3"）
        s_runs = [s for s in root.findall(".//t/s") if s.text == "S" and s.get("face") in ("2", "3")]
        self.assertGreaterEqual(len(s_runs), 4)
        self.assertTrue(any(s.get("face") == "3" for s in s_runs))

    def test_fluoxetine_stacked_arrows_product_columns_and_plus_centering(self):
        pw, _ = _fluoxetine_pathway()
        _, xml, _ = plan_reaction_layout(pw, style="ACS 1996")
        root = ET.fromstring(xml)
        arrows = root.findall(".//arrow")
        self.assertEqual(len(arrows), 5)

        # 第 2、3、4 步纯箭头串联行：箭头 Tail3D.x / Head3D.x 完全一致
        tails_x = [float(arrows[i].get("Tail3D").split()[0]) for i in (1, 2, 3)]
        heads_x = [float(arrows[i].get("Head3D").split()[0]) for i in (1, 2, 3)]
        self.assertAlmostEqual(tails_x[0], tails_x[1], places=2)
        self.assertAlmostEqual(tails_x[1], tails_x[2], places=2)
        self.assertAlmostEqual(heads_x[0], heads_x[1], places=2)
        self.assertAlmostEqual(heads_x[1], heads_x[2], places=2)

        # 第 2、3、4 步产物片段中心 X 坐标严格垂直对齐（误差 <= 0.5 pt）
        frags = root.findall(".//fragment")
        self.assertEqual(len(frags), 8)

        def _frag_x_bounds(frag_el: ET.Element) -> tuple[float, float, float]:
            bb = [float(v) for v in frag_el.get("BoundingBox").split()]
            return bb[0], bb[2], (bb[0] + bb[2]) / 2.0

        mid_cxs = [_frag_x_bounds(frags[i])[2] for i in (3, 4, 5)]
        self.assertLessEqual(max(mid_cxs) - min(mid_cxs), 0.5)

        # 第 1 行 '+' 居中于 Benzene 与 3-chloropropionyl chloride 实际结构边缘中点（误差 <= 1.0 pt）
        plus_nodes = [
            t for t in root.findall(".//t") if t.find("s") is not None and t.find("s").text == "+"
        ]
        self.assertEqual(len(plus_nodes), 2)
        _, bnz_right, _ = _frag_x_bounds(frags[0])
        chlor_left, _, _ = _frag_x_bounds(frags[1])
        plus1_x = float(plus_nodes[0].get("p").split()[0])
        self.assertLessEqual(abs(plus1_x - (bnz_right + chlor_left) / 2.0), 1.0)

        # 第 5 行折行行首 '+' 紧贴 4-chlorobenzotrifluoride 分子结构左缘（间距 <= 14.0 pt 且无重叠）
        cf3_left, _, _ = _frag_x_bounds(frags[6])
        plus5_x = float(plus_nodes[1].get("p").split()[0])
        self.assertGreater(cf3_left, plus5_x)
        self.assertLessEqual(cf3_left - plus5_x, 14.0)

    def test_amide_two_step_with_long_name_stays_two_rows_and_italicizes_mid_N(self):
        u_an = _unit("Nc1ccccc1", "Aniline")
        u_nman = _unit("CNc1ccccc1", "N-Methylaniline")
        u_acid = _unit("C[C@H](Cl)C(=O)O", "(R)-2-Chloropropanoic acid")
        u_amide = _unit("C[C@H](Cl)C(=O)N(C)c1ccccc1", "(R)-2-Chloro-N-methyl-N-phenylpropanamide")
        pw = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([u_an], [u_nman], ["CH3I, K2CO3"], ["DMF, rt"], ""),
                ReactionStepSpec(
                    [u_nman, u_acid],
                    [u_amide],
                    ["p-TsOH·H2O", "cis-2-butene"],
                    [],
                    "",
                ),
            ]
        )
        steps, xml, rect = plan_reaction_layout(pw, style="ACS 1996")
        root = ET.fromstring(xml)
        pg = root.find("page")
        self.assertEqual(pg.get("WidthPages"), "1")
        self.assertLessEqual(rect.right, 504.0)
        arrow_ys = {round(float(a.get("Head3D").split()[1]), 1) for a in root.findall(".//arrow")}
        self.assertEqual(len(arrow_ys), 2)
        n_italic = [s for s in root.findall(".//t/s") if s.text == "N" and s.get("face") in ("2", "3")]
        self.assertGreaterEqual(len(n_italic), 3)
        self.assertTrue(any(s.get("face") == "3" for s in n_italic))
        for i in range(len(steps)):
            for j in range(i + 1, len(steps)):
                self.assertEqual(steps[i].target_rect.overlap_area(steps[j].target_rect), 0.0)

    def test_wide_single_step_fits_page_width_and_extreme_step_splits(self):
        pw, _ = _fluoxetine_pathway()
        single_pw = ReactionPathwayScheme(steps=[pw.steps[0]])
        steps, xml, rect = plan_reaction_layout(single_pw, style="ACS 1996")
        pg = ET.fromstring(xml).find("page")
        self.assertEqual(pg.get("WidthPages"), "1")
        self.assertGreaterEqual(rect.left, 36.0)
        self.assertLessEqual(rect.right, 504.0)

        arrow_step = [s for s in steps if "反应箭头" in s.name][0]
        r_steps = [s for s in steps if s.name.startswith("反应物")]
        p_steps = [s for s in steps if s.name.startswith("产物")]
        self.assertGreaterEqual(arrow_step.target_rect.left - r_steps[-1].target_rect.right, 8.0 - 1e-6)
        self.assertGreaterEqual(p_steps[0].target_rect.left - arrow_step.target_rect.right, 8.0 - 1e-6)

        # 极端 3 大反应物单步触发 Tier 3 断行，仍保持 WidthPages="1" 且零重叠
        big1 = _unit("c1ccc2cc3ccccc3cc2c1", "Anthracene")
        big2 = _unit("O=C(Cl)c1ccc2ccccc2c1", "Naphthoyl chloride")
        big3 = _unit("c1ccc(P(c2ccccc2)c2ccccc2)cc1", "Triphenylphosphine")
        prod = _unit("O=C(c1ccc2ccccc2c1)c1ccc2cc3ccccc3cc2c1", "Acylanthracene")
        extreme = ReactionScheme(
            reactants=[big1, big2, big3],
            products=[prod],
            reagents_above=["AlCl3"],
            conditions_below=["CH2Cl2, rt, 12 h"],
        )
        ex_steps, ex_xml, ex_rect = plan_reaction_layout(extreme, style="ACS 1996")
        ex_pg = ET.fromstring(ex_xml).find("page")
        self.assertEqual(ex_pg.get("WidthPages"), "1")
        self.assertLessEqual(ex_rect.right, 504.0)
        for i in range(len(ex_steps)):
            for j in range(i + 1, len(ex_steps)):
                self.assertEqual(ex_steps[i].target_rect.overlap_area(ex_steps[j].target_rect), 0.0)

    def test_wrapped_leading_plus_visual_alignment(self):
        u1 = _unit("c1ccccc1", "Benzene")
        u2 = _unit("C1=CC=C(C=C1)C=O", "Benzaldehyde")
        u_co = _unit("Nc1ccccc1", "Aniline")
        u3 = _unit("c1ccc(/C=N/c2ccccc2)cc1", "Imine")
        pw = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([u1], [u2], ["CO, HCl", "AlCl3/CuCl"], ["25 °C"], "80%"),
                ReactionStepSpec([u2, u_co], [u3], ["AcOH"], ["EtOH, rt"], "90%"),
            ]
        )
        steps, xml, rect = plan_reaction_layout(pw, page_w=280.0, page_h=720.0)
        root = ET.fromstring(xml)
        plus_nodes = [t for t in root.findall(".//t") if t.find("s") is not None and t.find("s").text == "+"]
        self.assertEqual(len(plus_nodes), 1)
        plus_cx = float(plus_nodes[0].get("p").split()[0])
        # 行首 '+' 左缘紧贴 block_origin_x（plus_cx ≈ rect.left + plus_w / 2）
        self.assertLessEqual(abs((plus_cx - 3.5) - rect.left), 2.5)
        # '+' 右侧紧跟共反应物 Aniline，不与其他步骤重叠
        aniline_step = [s for s in steps if "Aniline" in s.name][0]
        self.assertGreater(aniline_step.target_rect.left, plus_cx)
        self.assertLessEqual(aniline_step.target_rect.left - plus_cx, 16.0)

    def test_offline_filemode_generates_single_page_cdxml(self):
        pw, _ = _fluoxetine_pathway()
        with tempfile.TemporaryDirectory() as tmp:
            path, xml = write_reaction_file_mode(
                pw, RenderOptions(use_pubchem=False, style="ACS 1996"), tmp
            )
            self.assertTrue(os.path.exists(path))
            self.assertTrue(xml.lstrip().startswith("<?xml"))
            root = ET.fromstring(extract_xml_header(xml)[1])
            pg = root.find("page")
            self.assertEqual(pg.get("WidthPages"), "1")
            self.assertEqual(pg.get("HeightPages"), "1")
            self.assertTrue(
                any(s.text == "S" and s.get("face") == "3" for s in root.findall(".//t/s"))
            )

    def test_grid_write_cdxml_renders_richtext_italics_and_subscripts(self):
        from chemchat.cdxml import build_cdxml
        from chemchat.compounds import Compound, name_lines

        specs = [
            ("Cc1ccc(S(=O)(=O)O)cc1.O", "p-TsOH·H2O", "p-toluenesulfonic acid monohydrate"),
            ("C/C=C\\C", "cis-2-Butene", ""),
            ("CN(C)C=O", "N,N-Dimethylformamide", "solvent"),
            ("OC1CCc2ccccc21", "1-Indanol", 'only one stereocenter (C1); "(1R,2S)" not defined'),
        ]
        mols = []
        for smi, disp, sub_q in specs:
            c = Compound(query=disp, display=disp, sub=sub_q, smiles=smi)
            n1, n2 = name_lines(c, show_english=False)
            m = depict(smi, name=n1, sub=n2).mol2d
            mols.append(m)

        xml, _ = build_cdxml(mols, cols=2, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(xml)[1])
        runs = [(s.text, s.get("face")) for s in root.findall(".//t/s")]
        self.assertIn(("p", "3"), runs)
        self.assertIn(("2", "33"), runs)
        self.assertIn(("cis", "3"), runs)
        self.assertIn(("N", "3"), runs)
        self.assertIn(("R", "2"), runs)
        self.assertIn(("S", "2"), runs)
        self.assertTrue(any(txt == "p" and fc == "2" for txt, fc in runs))


class TestCrossModuleCompatibilityMatrix(unittest.TestCase):
    def test_style_apply_idempotency_and_linter_zero_false_positives(self):
        pw, _ = _fluoxetine_pathway()
        _, raw_cdxml, _ = plan_reaction_layout(pw, style="ACS 1996")

        # 1. linter 对反应式原文零假阳性
        raw_lint = lint_cdxml(raw_cdxml)
        self.assertEqual(raw_lint.issues, [], f"unexpected lint issues: {raw_lint.issues}")

        # 2. apply_style_to_cdxml 连跑两次严格幂等（不丢失粗体、不重复加斜体）
        rep1 = apply_style_to_cdxml(raw_cdxml, "ACS 1996")
        rep2 = apply_style_to_cdxml(rep1.cdxml, "ACS 1996")
        self.assertGreater(rep1.descriptors_italicized, 0)

        def _text_runs_sig(cdxml_str: str):
            r = ET.fromstring(extract_xml_header(cdxml_str)[1])
            return [[(s.text, s.get("face")) for s in t.findall("s")] for t in r.iter("t")]

        self.assertEqual(_text_runs_sig(rep1.cdxml), _text_runs_sig(rep2.cdxml))

        # 3. linter 对样式规范化后 CDXML 零假阳性
        styled_lint = lint_cdxml(rep1.cdxml)
        self.assertEqual(styled_lint.issues, [], f"unexpected styled lint issues: {styled_lint.issues}")

    def test_controller_draw_style_undo_redo_atomicity(self):
        app = FakeApp()
        fluox_plan = {
            "reaction_steps": [
                {
                    "reactants": [
                        {"name": "Benzene", "smiles": "c1ccccc1"},
                        {"name": "3-chloropropionyl chloride", "smiles": "O=C(Cl)CCCl"},
                    ],
                    "products": [{"name": "3-chloropropiophenone", "smiles": "O=C(CCCl)c1ccccc1"}],
                    "reagents_above": ["AlCl3"],
                    "conditions_below": ["CH2Cl2, 0 °C, 2 h"],
                    "yield": "90%",
                },
                {
                    "reactants": [{"name": "3-chloropropiophenone"}],
                    "products": [
                        {"name": "(S)-3-chloro-1-phenylpropan-1-ol", "smiles": "O[C@@H](CCCl)c1ccccc1"}
                    ],
                    "reagents_above": ["(S)-CBS (5 mol%)", "BH3·THF"],
                    "conditions_below": ["THF, 0 °C, 1 h"],
                    "yield": "94%, 96% ee",
                },
            ]
        }
        style_plan = {"action": "format_style", "format_style": {"style": "RSC", "scope": "auto"}}
        plans = [fluox_plan, style_plan]

        class FakeView:
            def __init__(self): self.msgs = []
            def get_input(self): return ""
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level="info"): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
            def start(self): self.t(*self.a)

        def make_port():
            return ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            r = Runner(
                {"out_dir": tmp, "style": "ACS 1996"},
                port_factory=make_port,
                plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=plans.pop(0)),
            )
            c = PanelController(
                FakeView(),
                {"api_key": "sk", "out_dir": tmp},
                runner_factory=lambda cfg, emit: r,
                thread_factory=SyncThread,
            )

            # 1. 绘制反应式
            c.submit("画两步反应")
            c.pump()
            self.assertTrue(c.last_result.ok)
            self.assertEqual(len(c.undo_stack), 1)
            drawn_xml = app.docs[0]._export()
            self.assertIn("face=\"2\"", drawn_xml)

            # 2. 应用 RSC 样式
            c.submit("应用 RSC 样式")
            c.pump()
            self.assertTrue(c.last_result.ok)
            self.assertEqual(len(c.undo_stack), 2)
            styled_xml = app.docs[0]._export()
            self.assertIn('BondLength="12.2"', styled_xml)

            # 3. 逐步 Undo 回滚到样式前 -> 空画布
            self.assertTrue(c.undo())
            c.pump()
            self.assertEqual(len(c.undo_stack), 1)
            self.assertNotIn('BondLength="12.2"', app.docs[0]._export())

            self.assertTrue(c.undo())
            c.pump()
            self.assertEqual(len(c.undo_stack), 0)
            self.assertEqual(len(app.docs[0].groups), 0)

            # 4. Redo 完整恢复
            self.assertTrue(c.redo())
            c.pump()
            self.assertEqual(len(app.docs[0].groups), 1)
            self.assertTrue(c.redo())
            c.pump()
            self.assertIn('BondLength="12.2"', app.docs[0]._export())


if __name__ == "__main__":
    unittest.main()

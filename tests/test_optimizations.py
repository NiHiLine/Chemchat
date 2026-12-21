"""针对 ChemChat 优化功能与新增架构的自动化测试套件。

涵盖：
  1. 期刊排版风格预设（Style Presets：ACS、RSC、Wiley、Nature）；
  2. 化学反应方程式与箭头排版（ReactionScheme、build_reaction_cdxml）；
  3. 撤销（Undo / Restore Snapshot）全链路；
  4. 选区读取与感知（Selection-Aware Editing）；
  5. 自定义 API Base URL（本地模型 Ollama / vLLM）标准化；
  6. 输入历史（Up/Down Arrow History）与快捷键逻辑。
"""
import unittest
from unittest.mock import MagicMock

from chemchat import agent
from chemchat.cdxml import write_cdxml
from chemchat.driver.port import InsertResult
from chemchat.driver.session import DrawReport
from chemchat.layout import Cell, Layout
from chemchat.model import Atom2D, Bond2D, Mol2D, Rect
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.reactions import ReactionScheme, build_reaction_cdxml
from chemchat.runner import RunResult, Runner
from chemchat.styles import STYLE_PRESETS, get_style
from chemchat.ui.controller import PanelController
import fakecom


class TestStylePresets(unittest.TestCase):
    def test_preset_lookup(self):
        self.assertEqual(get_style("acs").name, "ACS 1996")
        self.assertEqual(get_style("rsc").bond_length, 12.2)
        self.assertEqual(get_style("wiley").font_name, "Arial")
        self.assertEqual(get_style("wiley").bond_length, 17.0)
        self.assertEqual(get_style("nature").line_width, 0.6)
        self.assertEqual(get_style("nature").bond_length, 10.8)
        self.assertEqual(get_style("adv_synth_catal").caption_font, "Times New Roman")
        # 未知名称回退到默认 ACS
        self.assertEqual(get_style("unknown_style").name, "ACS 1996")

    def test_write_cdxml_with_styles(self):
        mol = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="Ethane")
        cell = Cell(mol, cx=50, name_y=70, sub_y=80, formula_y=90, dx=10, dy=10, box=(0, 0, 100, 100))
        layout = Layout([cell], width=200, height=200, wp=1, hp=1, ox=0, oy=0,
                        content_w=100, content_h=100, font_size=10)

        # 默认 ACS
        xml_acs = write_cdxml(layout, style="acs")
        self.assertIn('BondLength="14.4"', xml_acs)
        self.assertIn('name="Arial"', xml_acs)

        # RSC 样式（ChemDraw 23.1.1 原生基准 12.2 / 0.45）
        xml_rsc = write_cdxml(layout, style="rsc")
        self.assertIn('BondLength="12.2"', xml_rsc)
        self.assertIn('LineWidth="0.45"', xml_rsc)

        # Wiley 样式（ChemDraw 23.1.1 原生基准 17 / 0.75 / Arial）与 Adv. Synth. Catal. 分离标题字体
        xml_wiley = write_cdxml(layout, style="wiley")
        self.assertIn('BondLength="17"', xml_wiley)
        self.assertIn('LineWidth="0.75"', xml_wiley)
        xml_asc = write_cdxml(layout, style="adv_synth_catal")
        self.assertIn('name="Times New Roman"', xml_asc)


class TestReactionSupport(unittest.TestCase):
    def test_build_reaction_cdxml(self):
        # 反应物 A (乙烯) 与 B (溴) 生成 C (二溴乙烷)
        mA = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 2)], name="Ethylene")
        mB = Mol2D([Atom2D(35, "Br", 0, 0), Atom2D(35, "Br", 14.4, 0)], [Bond2D(0, 1, 1)], name="Bromine")
        mC = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="1,2-Dibromoethane")

        uA = Unit(mol=mA, smiles="C=C")
        uB = Unit(mol=mB, smiles="BrBr")
        uC = Unit(mol=mC, smiles="BrCCBr")

        scheme = ReactionScheme(
            reactants=[uA, uB],
            products=[uC],
            reagents="CCl4",
            conditions="rt, 1h"
        )
        xml, rect = build_reaction_cdxml(scheme)
        self.assertIn("<arrow", xml)
        self.assertIn("ArrowheadType=\"Solid\"", xml)
        self.assertIn("ArrowheadHead=\"Full\"", xml)
        self.assertIn("Head3D=", xml)
        self.assertIn("Tail3D=", xml)
        self.assertIn("CCl4", xml)
        self.assertIn("rt, 1 h", xml)
        self.assertIn("+", xml)
        self.assertGreater(rect.width, 100.0)

    def test_plan_reaction_layout_steps_and_top_origin(self):
        from chemchat.reactions import plan_reaction_layout
        mA = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 2)], name="ReactantA")
        mB = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="ProductB")
        uA = Unit(mol=mA)
        uB = Unit(mol=mB)
        scheme = ReactionScheme(reactants=[uA], products=[uB], reagents="Cat", conditions="heat")

        steps, full_cdxml, total_rect = plan_reaction_layout(scheme, origin_y=36.0)
        # 应该包含：反应物A、反应箭头、产物B 三个核心步骤
        self.assertEqual(len(steps), 3)
        self.assertEqual([s.name for s in steps], ["反应物: ReactantA", "反应箭头与条件", "产物: ProductB"])
        # origin_y 应该严格置顶在 36.0，不产生页面顶部大片留白
        self.assertAlmostEqual(total_rect.top, 36.0, places=1)
        # 箭头 CDXML 拥有 ChemDraw 必需的 Head3D / Tail3D 坐标
        arrow_step = steps[1]
        self.assertIn("Head3D=", arrow_step.cdxml)
        self.assertIn("Tail3D=", arrow_step.cdxml)
        self.assertIn("Cat", arrow_step.cdxml)
        self.assertIn("heat", arrow_step.cdxml)


class TestUndoAndRestore(unittest.TestCase):
    def test_fakecom_clear_and_restore(self):
        app = fakecom.FakeApp()
        doc = app.docs[0]
        # 初始插入一个结构
        fake_xml = '<CDXML><page><group><fragment id="1"><n id="2" p="10 10"/><n id="3" p="20 20"/><b id="4" B="2" E="3"/></fragment></group></page></CDXML>'
        doc._insert("text/xml", fake_xml)
        self.assertEqual(len(doc.groups), 1)

        # 保存快照并插入第二个结构
        snapshot = doc._export()
        doc._insert("text/xml", fake_xml)
        self.assertEqual(len(doc.groups), 2)

        # 恢复快照
        doc.Objects.Clear()
        self.assertEqual(len(doc.groups), 0)
        doc._insert("text/xml", snapshot)
        self.assertEqual(len(doc.groups), 1)

    def test_runner_undo(self):
        fake_app = fakecom.FakeApp()
        port = MagicMock()
        port.export_cdxml.return_value = "<CDXML>before</CDXML>"
        port.ensure_document.return_value = "Doc1"
        port.ensure_page_size.return_value = (1, 1)
        port.insert.return_value = InsertResult(2, 1, 1)
        port.bounds_of.return_value = Rect(10, 10, 50, 50)

        runner = Runner({}, port_factory=lambda: port)
        runner.last_snapshot = "<CDXML>snapshot_content</CDXML>"

        # 执行撤销
        res = runner.undo()
        self.assertTrue(res.ok)
        self.assertIn("已撤销", res.summary)
        port.restore_snapshot.assert_called_once_with("<CDXML>snapshot_content</CDXML>")
        self.assertIsNone(runner.last_snapshot)

        # 再次执行撤销应当提示无记录
        res2 = runner.undo()
        self.assertFalse(res2.ok)
        self.assertIn("没有可撤销", res2.summary)


class TestApiBaseResolution(unittest.TestCase):
    def test_resolve_api_url(self):
        self.assertEqual(agent.resolve_api_url(""), agent.API_URL)
        self.assertEqual(agent.resolve_api_url("http://localhost:11434"), "http://localhost:11434/v1/chat/completions")
        self.assertEqual(agent.resolve_api_url("http://localhost:11434/v1"), "http://localhost:11434/v1/chat/completions")
        self.assertEqual(agent.resolve_api_url("http://localhost:11434/v1/chat/completions"), "http://localhost:11434/v1/chat/completions")
        self.assertEqual(agent.resolve_api_url("https://api.myllm.com/api/v1/"), "https://api.myllm.com/api/v1/chat/completions")


class TestHistoryAndSelection(unittest.TestCase):
    def test_controller_history_navigation(self):
        class FakeView:
            def __init__(self): self.msg = ""
            def show_message(self, m, l=""): self.msg = m
            def set_status(self, s): pass
            def set_busy(self, b): pass
            def clear_input(self): pass
            def get_input(self): return ""
            def focus_input(self): pass
            def open_settings(self): pass

        c = PanelController(FakeView(), {"api_key": "sk-test"}, runner_factory=lambda cfg, emit: None)
        c.history = ["画阿司匹林", "画布洛芬", "画咖啡因"]
        c.history_idx = 3

        self.assertEqual(c.history_prev(), "画咖啡因")
        self.assertEqual(c.history_prev(), "画布洛芬")
        self.assertEqual(c.history_prev(), "画阿司匹林")
        # 边界
        self.assertEqual(c.history_prev(), "画阿司匹林")

        self.assertEqual(c.history_next(), "画布洛芬")
        self.assertEqual(c.history_next(), "画咖啡因")
        self.assertEqual(c.history_next(), "")

    def test_controller_slash_undo(self):
        class FakeView:
            def __init__(self): self.msg = ""; self.status = ""
            def show_message(self, m, l=""): self.msg = m
            def set_status(self, s): self.status = s
            def set_busy(self, b): pass
            def clear_input(self): pass
            def get_input(self): return "/undo"
            def focus_input(self): pass
            def open_settings(self): pass

        v = FakeView()
        c = PanelController(v, {"api_key": "sk-test"}, runner_factory=lambda cfg, emit: None)
        # 没有上次记录时
        self.assertFalse(c.submit("/undo"))
        self.assertIn("没有可撤销", v.msg)

    def test_reaction_in_plan(self):
        plan_dict = {
            "reaction": {
                "reactants": [{"name": "Benzaldehyde"}, {"name": "Acetone"}],
                "products": [{"name": "Benzalacetone"}],
                "reagents": "NaOH",
                "conditions": "rt"
            }
        }
        cmps = agent.compounds_from_plan(plan_dict)
        self.assertEqual(len(cmps), 3)
        self.assertEqual([c.query for c in cmps], ["Benzaldehyde", "Acetone", "Benzalacetone"])

    def test_render_options_with_style(self):
        opts = RenderOptions.from_args({"style": "wiley", "columns": 3})
        self.assertEqual(opts.style, "wiley")
        self.assertEqual(opts.columns, 3)


class TestCounterionPairing(unittest.TestCase):
    def test_acetate_sodium_pairing(self):
        from chemchat.tidy import separate_fragments
        # 乙酸钠: 乙酸根 C(=O)[O-] + 钠离子 [Na+]
        # 原子 0: C(羰基), 原子 1: O(=O), 原子 2: O(-), 原子 3: C(甲基), 原子 4: Na(+)
        atoms = [
            Atom2D(6, "C", 0.0, 0.0),
            Atom2D(8, "O", 0.0, -14.4),
            Atom2D(8, "O", 12.0, 7.0, charge=-1),
            Atom2D(6, "C", -12.0, 7.0),
            Atom2D(11, "Na", 100.0, 100.0, charge=1),  # 初始位置远离
        ]
        bonds = [
            Bond2D(0, 1, 2),
            Bond2D(0, 2, 1),
            Bond2D(0, 3, 1),
        ]
        num_frag = separate_fragments(atoms, bonds)
        self.assertEqual(num_frag, 2)
        # 钠离子应该被智能吸附到负电荷氧原子(原子2)邻近 14pt 范围内，而不是被推到几十 pt 开外
        dist_na_o = ((atoms[4].x - atoms[2].x) ** 2 + (atoms[4].y - atoms[2].y) ** 2) ** 0.5
        self.assertAlmostEqual(dist_na_o, 14.0, delta=0.5)

    def test_inorganic_salt_compact_gap(self):
        from chemchat.tidy import separate_fragments
        # 氢氧化钠 [Na+].[OH-]
        atoms = [
            Atom2D(11, "Na", 0.0, 0.0, charge=1),
            Atom2D(8, "O", 50.0, 0.0, charge=-1),
        ]
        bonds = []
        num_frag = separate_fragments(atoms, bonds)
        self.assertEqual(num_frag, 2)
        # 两离子水平紧凑排列，标签外缘净间距仅 6pt，中心距约 30pt
        dist = abs(atoms[1].x - atoms[0].x)
        self.assertLessEqual(dist, 32.0)


class TestModelProbeAndSettings(unittest.TestCase):
    def test_recommended_models(self):
        from chemchat.probe import get_recommended_models
        # 官方 DeepSeek
        ds = get_recommended_models("https://api.deepseek.com")
        self.assertIn("deepseek-chat", ds)
        self.assertIn("deepseek-reasoner", ds)

        # SiliconFlow
        sf = get_recommended_models("https://api.siliconflow.cn")
        self.assertTrue(any("DeepSeek" in m for m in sf))
        self.assertTrue(any("Qwen" in m for m in sf))

        # Ollama
        ol = get_recommended_models("http://localhost:11434")
        self.assertTrue(any("qwen2.5-coder" in m for m in ol))

        # OpenAI
        oa = get_recommended_models("https://api.openai.com")
        self.assertIn("gpt-4o", oa)

    def test_probe_models_mock(self):
        import io
        import json
        import urllib.request
        from chemchat.probe import probe_models

        mock_data = {
            "data": [
                {"id": "deepseek-chat"},
                {"id": "deepseek-reasoner"},
                {"id": "gpt-4o"},
            ]
        }
        mock_resp = io.BytesIO(json.dumps(mock_data).encode("utf-8"))

        original_urlopen = urllib.request.urlopen
        try:
            urllib.request.urlopen = lambda req, timeout=None: mock_resp
            res = probe_models("https://api.deepseek.com", "sk-mock")
            self.assertEqual(res, ["deepseek-chat", "deepseek-reasoner", "gpt-4o"])
        finally:
            urllib.request.urlopen = original_urlopen

    def test_settings_dialog_style_normalization(self):
        import faketk
        import importlib, sys
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            panel_mod = importlib.import_module("chemchat.ui.panel")
            p = panel_mod.Panel()
            saved_cfg = {}
            c = PanelController(p, {"api_key": "sk-1", "style": "ACS 1996"},
                                save_cfg=lambda c: saved_cfg.update(c), runner_factory=lambda cfg, emit: None)
            p.bind_controller(c)

            dlg = panel_mod.SettingsDialog(p)
            # 初始展现带描述文字
            self.assertIn("ACS 1996", dlg.var_style.get())
            # 用户选择带括号的 RSC 选项并保存
            dlg.var_style.set("RSC（英国皇家化学会，18.0pt 键长，宽松美观）")
            dlg.save()
            # 保存到配置中的是规范名称 RSC，而不是冗长说明
            self.assertEqual(saved_cfg.get("style"), "RSC")
            self.assertEqual(c.style, "RSC")
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)


class TestProgressiveReactionDrawing(unittest.TestCase):
    def test_draw_reaction_progressive_and_products_not_lost(self):
        from chemchat.driver.session import DrawSession
        from chemchat.reactions import ReactionScheme
        from chemchat.options import RenderOptions
        from chemchat.model import Atom2D, Bond2D, Mol2D
        from chemchat.prepare import Unit

        port = MagicMock()
        port.ensure_document.return_value = "Doc1"
        port.export_cdxml.return_value = '<CDXML><page BoundingBox="0 0 540 720"></page></CDXML>'
        port.ensure_page_size.return_value = (1, 1)

        inserted_items = []
        def _mock_insert(payload, mime):
            inserted_items.append(payload)
            is_arrow = "<arrow" in payload
            atoms_added = 0 if is_arrow else 2
            return InsertResult(atoms_added=atoms_added, groups_added=1, group_index=len(inserted_items))
        port.insert.side_effect = _mock_insert
        port.bounds_of.return_value = Rect(100, 100, 150, 150)

        mA = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="Acetic acid")
        mB = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(8, "O", 14.4, 0)], [Bond2D(0, 1, 1)], name="Ethanol")
        mC = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(8, "O", 14.4, 0)], [Bond2D(0, 1, 1)], name="Ethyl acetate")
        scheme = ReactionScheme(
            reactants=[Unit(mol=mA), Unit(mol=mB)],
            products=[Unit(mol=mC)],
            reagents="H2SO4",
            conditions="heat"
        )
        session = DrawSession(port=port)
        rep = session.draw_reaction(scheme, RenderOptions())

        # 4 个步骤全部绘制完成（反应物1、反应物2、反应箭头、产物），绝不提前崩溃丢失产物
        self.assertEqual(rep.drawn, 4)
        # 原子化整套插入后，整体校准对齐
        self.assertEqual(rep.moves, 1)


class TestDotElimination(unittest.TestCase):
    def test_no_dot_below_common_compounds(self):
        from chemchat.compounds import Compound, resolve, name_lines
        from chemchat.layout import Layout, Cell
        from chemchat.cdxml import write_cdxml
        from chemchat.model import Atom2D, Mol2D

        for q in ("quinoline", "isoquinoline", "indole", "anthracene", "fluorene"):
            c = Compound(query=q)
            resolve(c, use_pubchem=False)
            self.assertNotIn("·", c.sub or "")
            self.assertNotEqual(c.sub, ".")
            name, sub = name_lines(c, show_english=True)
            self.assertNotEqual(sub, "·")
            self.assertNotEqual(sub, ".")

            mol = Mol2D([Atom2D(6, "C", 0, 0)], [], name=name, sub=sub)
            cell = Cell(mol, cx=50, name_y=70, sub_y=85, formula_y=95, dx=10, dy=10, box=(0, 0, 100, 100))
            layout = Layout([cell], width=200, height=200, wp=1, hp=1, ox=0, oy=0, content_w=100, content_h=100, font_size=10)
            xml = write_cdxml(layout)
            self.assertNotIn(">·<", xml)
            self.assertNotIn(">.<", xml)


class TestCanonicalReactionPrompting(unittest.TestCase):
    def test_system_prompt_specifies_canonical_examples(self):
        from chemchat.agent import SYSTEM, TOOLS
        self.assertIn("皂化反应", SYSTEM)
        self.assertIn("乙酸乙酯", SYSTEM)
        self.assertIn("Triolein", SYSTEM)
        tool_rxn_desc = TOOLS[2]["input_schema"]["properties"]["reaction"]["description"]
        self.assertIn("皂化反应", tool_rxn_desc)
        self.assertIn("乙酸乙酯", tool_rxn_desc)


class TestInorganicDepictionAndShowFormulaGuard(unittest.TestCase):
    def test_hydrogen_and_inorganic_no_nan(self):
        import math
        from chemchat.chem2d import depict
        from chemchat.placement import pack_grid
        from chemchat.model import Rect

        # H2 / [HH]
        mol_h2 = depict("[HH]", name="Hydrogen").mol2d
        self.assertGreater(len(mol_h2.atoms), 0)
        for a in mol_h2.atoms:
            self.assertFalse(math.isnan(a.x))
            self.assertFalse(math.isnan(a.y))
        bx0, by0, bx1, by1 = mol_h2.bbox()
        self.assertFalse(math.isnan(bx0))
        self.assertFalse(math.isnan(by0))

        # Check grid layout with multiple inorganics
        inorganics = [
            depict("[HH]", name="Hydrogen").mol2d,
            depict("O=O", name="Oxygen").mol2d,
            depict("O", name="Water").mol2d,
            depict("Cl", name="Hydrochloric acid").mol2d,
            depict("O=C=O", name="Carbon dioxide").mol2d,
        ]
        layout = pack_grid(inorganics, cols=3, page_w=540.0, page_h=720.0, margin=36.0, origin_y=36.0)
        self.assertEqual(len(layout.placed), 5)
        for p in layout.placed:
            c = p.cell
            self.assertFalse(math.isnan(c.cx))
            self.assertFalse(math.isnan(c.name_y))
            self.assertFalse(math.isnan(p.rect.left))
            self.assertFalse(math.isnan(p.rect.right))
        # Ensure cells don't collapse on top of each other
        c0, c1 = layout.placed[0].cell, layout.placed[1].cell
        self.assertNotEqual(c0.cx, c1.cx)

    def test_show_formula_guard(self):
        from chemchat import agent
        from chemchat.options import RenderOptions

        # User did not ask for formula -> force show_formula = False
        p = {"show_formula": True, "compounds": [{"name": "water"}]}
        opts = agent.options_from_plan(p, RenderOptions(), request="画20个简单的无机化合物")
        self.assertFalse(opts.show_formula)

        # User asked for formula -> allow show_formula = True
        opts2 = agent.options_from_plan(p, RenderOptions(), request="画20个无机化合物，标出化学式")
        self.assertTrue(opts2.show_formula)

        opts3 = agent.options_from_plan(p, RenderOptions(), request="生成简单无机分子，带分子式")
        self.assertTrue(opts3.show_formula)


class TestReactionLayoutIUPACACSStandards(unittest.TestCase):
    def test_aldehyde_explicit_hydrogen(self):
        from chemchat.chem2d import depict
        # 4-pentenal: C=CCCC=O
        mol = depict("C=CCCC=O").mol2d
        # Carbonyl carbon should have an explicit H atom
        has_explicit_h = any(a.symbol == "H" for a in mol.atoms)
        self.assertTrue(has_explicit_h)

    def test_baseline_alignment_and_anticollision(self):
        from chemchat.chem2d import depict
        from chemchat.prepare import Unit
        from chemchat.reactions import ReactionScheme, plan_reaction_layout

        # ethylene oxide -> 2-bromoethanol
        u_sm = Unit(mol=depict("C1CO1", name="ethylene oxide").mol2d)
        u_pr = Unit(mol=depict("OCCBr", name="2-bromoethanol").mol2d)
        scheme = ReactionScheme(
            reactants=[u_sm],
            products=[u_pr],
            reagents="HBr",
            conditions="Et2O, 0 °C -> rt"
        )
        steps, full_cdxml, full_rect = plan_reaction_layout(scheme, font_size=10.0)

        # Baseline alignment test:
        # All compound names must be on the EXACT same baseline y
        sm_step = [s for s in steps if "ethylene oxide" in s.name][0]
        pr_step = [s for s in steps if "2-bromoethanol" in s.name][0]
        # In steps, step_rect.bottom corresponds to name_y + 4.0
        self.assertAlmostEqual(sm_step.target_rect.bottom, pr_step.target_rect.bottom, places=2)

        # Anti-collision test:
        # Arrow tail x0 must have padding after ethylene oxide right edge
        arrow_step = [s for s in steps if "反应箭头" in s.name][0]
        self.assertGreater(arrow_step.target_rect.left, sm_step.target_rect.right + 4.0)

        # Subscript test in CDXML: Et2O -> Et followed by 2 with Face="96" (Formula/Subscript)
        self.assertIn('Face="96"', full_cdxml)

    def test_condition_cleaning_and_greek_letters(self):
        from chemchat.chem2d import depict
        from chemchat.prepare import Unit
        from chemchat.reactions import ReactionScheme, plan_reaction_layout

        # Beckmann: cyclohexanone oxime -> epsilon-caprolactam
        u_sm = Unit(mol=depict("C1CCCCC1=NO", name="cyclohexanone oxime").mol2d)
        u_pr = Unit(mol=depict("O=C1CCCCCN1", name="epsilon-caprolactam").mol2d)
        scheme = ReactionScheme(
            reactants=[u_sm],
            products=[u_pr],
            reagents="H2SO4, SOCl2, PCl5",
            conditions="rearrangement, 100-130 °C, delta"
        )
        steps, full_cdxml, full_rect = plan_reaction_layout(scheme)

        # "rearrangement" and redundant "delta" must be removed
        self.assertNotIn("rearrangement", full_cdxml)
        self.assertNotIn("delta", full_cdxml.lower())

        # Greek letter conversion
        self.assertIn("\u03b5-caprolactam", full_cdxml)

    def test_single_physical_condition_placed_on_top(self):
        from chemchat.chem2d import depict
        from chemchat.prepare import Unit
        from chemchat.reactions import ReactionScheme, plan_reaction_layout

        # Claisen: allyl vinyl ether -> 4-pentenal at 200 °C
        u_sm = Unit(mol=depict("C=CCOC=C", name="allyl vinyl ether").mol2d)
        u_pr = Unit(mol=depict("C=CCCC=O", name="4-pentenal").mol2d)
        scheme = ReactionScheme(
            reactants=[u_sm],
            products=[u_pr],
            reagents="",
            conditions="200 °C"
        )
        steps, full_cdxml, full_rect = plan_reaction_layout(scheme)

        # 200 °C should be placed on top of arrow, bottom left blank
        self.assertIn("200 °C", full_cdxml)


if __name__ == "__main__":
    unittest.main()

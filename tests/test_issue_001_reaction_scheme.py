"""ISSUE-001 回归测试：自然语言生成规范化多步反应式（Reaction Scheme Generator）。

覆盖：
  1. IR 数据模型（ReactionStepIR / ReactionPathwayIR）、校验与旧版 reaction 转换器；
  2. agent.TOOLS / SYSTEM / compounds_from_plan 对 reaction_steps 的支持；
  3. 单步反应（中英文混排、分层条件、收率、自适应箭头宽度 >= 8pt 留白、零元素重叠）；
  4. 多行条件自动换行（保护 Pd/C、1,4-dioxane）与垂直间距重算（防压箭头线）；
  5. 5 种箭头类型（single / equilibrium / resonance / dashed / retrosynthesis）CDXML 生成；
  6. 2 步与 4 步连续反应中间体去重与超宽自动折行（等距行间距与零纵向重叠）；
  7. 严格未知化合物报错拦截（中止写入且不破坏现有画布与撤销栈）及 placeholder=True 占位符支持；
  8. PanelController + Runner + FakeApp 原子写入、单步 Undo 与多步离线反应式 .cdxml 降级。
"""
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict
from chemchat.compounds import Compound
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.ir import (
    ARROW_TYPES,
    IRValidationError,
    ReactionPathwayIR,
    ReactionStepIR,
    SpeciesIR,
    legacy_reaction_to_ir,
    normalize_arrow_type,
    normalize_yield,
    pathway_from_plan,
    split_condition_items,
)
from chemchat.options import RenderOptions
from chemchat.prepare import Unit, prepare_units
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionScheme,
    ReactionStepSpec,
    deduplicate_steps,
    plan_reaction_layout,
    reaction_drawn_units,
)
from chemchat.runner import Runner
from chemchat.ui.controller import PanelController
from fakecom import FakeApp


def _unit(smiles: str, name: str, query: str = "") -> Unit:
    return Unit(mol=depict(smiles, name=name).mol2d, smiles=smiles, query=query or name)


class TestIRModelsAndValidation(unittest.TestCase):
    def test_arrow_yield_and_condition_normalization(self):
        for t in ARROW_TYPES:
            self.assertEqual(normalize_arrow_type(t), t)
        self.assertEqual(normalize_arrow_type("reversible"), "equilibrium")
        self.assertEqual(normalize_arrow_type("<=>"), "equilibrium")
        self.assertEqual(normalize_arrow_type("<->"), "resonance")
        self.assertEqual(normalize_arrow_type("=>"), "retrosynthesis")
        self.assertEqual(normalize_arrow_type("dotted"), "dashed")
        with self.assertRaises(IRValidationError):
            normalize_arrow_type("zigzag_unknown")

        self.assertEqual(normalize_yield(88), "88%")
        self.assertEqual(normalize_yield("95 %"), "95%")
        self.assertEqual(normalize_yield("88% (brsm)"), "88% (brsm)")

        items = split_condition_items("1,4-dioxane, 80 °C; 2 h")
        self.assertEqual(items, ["1,4-dioxane", "80 °C", "2 h"])

    def test_pathway_ir_validation_and_legacy_conversion(self):
        legacy = {
            "reactants": [{"name": "benzaldehyde", "label": "苯甲醛"}],
            "products": [{"name": "chalcone", "label": "查尔酮"}],
            "reagents": "NaOH",
            "conditions": "EtOH, rt, 2 h",
            "yield": "88",
        }
        pw = legacy_reaction_to_ir(legacy)
        pw.validate()
        self.assertEqual(len(pw.steps), 1)
        self.assertEqual(pw.steps[0].reagents_above, ["NaOH"])
        self.assertEqual(pw.steps[0].conditions_below, ["EtOH", "rt", "2 h"])
        self.assertEqual(pw.steps[0].yield_text, "88%")

        # 第 2 步允许隐式反应物，但第 1 步不能为空
        bad_pw = ReactionPathwayIR(steps=[ReactionStepIR(reactants=[], products=[SpeciesIR(name="chalcone")])])
        with self.assertRaises(IRValidationError):
            bad_pw.validate()

        # 缺乏产物报错
        bad_pw2 = ReactionPathwayIR(steps=[ReactionStepIR(reactants=[SpeciesIR(name="acetone")], products=[])])
        with self.assertRaises(IRValidationError):
            bad_pw2.validate()

        # pathway_from_plan 优先读取 reaction_steps
        plan_dict = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "benzaldehyde"}, {"name": "acetone"}],
                    "products": [{"name": "chalcone"}],
                    "reagents_above": ["NaOH"],
                    "conditions_below": ["EtOH", "rt", "2 h"],
                    "yield": "88%",
                },
                {
                    "reactants": [],
                    "products": [{"name": "dihydrochalcone"}],
                    "reagents_above": ["Pd/C", "H2"],
                    "conditions_below": ["4 h"],
                    "yield": "95%",
                },
            ]
        }
        pw2 = pathway_from_plan(plan_dict)
        self.assertIsNotNone(pw2)
        pw2.validate()
        self.assertEqual(len(pw2.steps), 2)
        self.assertEqual(pw2.steps[1].yield_pct, "95%")


class TestAgentReactionStepsSchema(unittest.TestCase):
    def test_tools_and_system_support_reaction_steps(self):
        props = agent.TOOLS[2]["input_schema"]["properties"]
        self.assertIn("reaction_steps", props)
        step_props = props["reaction_steps"]["items"]["properties"]
        for k in ("reactants", "products", "reagents_above", "conditions_below", "yield", "arrow_type"):
            self.assertIn(k, step_props)
        self.assertEqual(
            step_props["arrow_type"]["enum"],
            ["single", "equilibrium", "resonance", "dashed", "retrosynthesis", "failed"],
        )
        self.assertIn("reaction_steps", agent.SYSTEM)
        json.dumps(agent._tools_openai())

        cmps = agent.compounds_from_plan({
            "reaction_steps": [
                {
                    "reactants": [{"name": "benzaldehyde"}, {"name": "X_unknown", "placeholder": True}],
                    "products": [{"name": "chalcone"}],
                }
            ]
        })
        self.assertEqual([c.query for c in cmps], ["benzaldehyde", "X_unknown", "chalcone"])
        self.assertTrue(cmps[1].placeholder)


class TestReactionLayoutAndArrows(unittest.TestCase):
    def test_single_step_layering_yield_and_margin(self):
        u_ba = _unit("C1=CC=C(C=C1)C=O", "苯甲醛", "benzaldehyde")
        u_ac = _unit("CC(=O)C", "丙酮", "acetone")
        u_ch = _unit("O=C(/C=C/c1ccccc1)c1ccccc1", "查尔酮", "chalcone")
        scheme = ReactionScheme(
            reactants=[u_ba, u_ac],
            products=[u_ch],
            reagents_above=["NaOH"],
            conditions_below=["EtOH", "rt", "2 h"],
            yield_text="88%",
        )
        steps, xml, rect = plan_reaction_layout(scheme)
        self.assertIn("NaOH", xml)
        self.assertIn("EtOH, rt, 2 h, 88%", xml)
        self.assertIn("查尔酮", xml)

        arrow_step = [s for s in steps if "反应箭头" in s.name][0]
        r_steps = [s for s in steps if s.name.startswith("反应物")]
        p_steps = [s for s in steps if s.name.startswith("产物")]
        self.assertGreaterEqual(arrow_step.target_rect.left - r_steps[-1].target_rect.right, 8.0 - 1e-6)
        self.assertGreaterEqual(p_steps[0].target_rect.left - arrow_step.target_rect.right, 8.0 - 1e-6)

        root = ET.fromstring(xml)
        arrows = root.findall(".//arrow")
        self.assertEqual(len(arrows), 1)
        texts = root.findall(".//t")
        above_t = [t for t in texts if t.find("s") is not None and "NaOH" in (t.find("s").text or "")]
        below_t = [t for t in texts if t.find("s") is not None and "88%" in (t.find("s").text or "")]
        self.assertTrue(above_t and below_t)
        ay = float(arrows[0].get("Head3D").split()[1])
        self.assertLess(float(above_t[0].get("p").split()[1]), ay)
        self.assertGreater(float(below_t[0].get("p").split()[1]), ay)

    def test_multiline_condition_wrapping_protects_pdc_and_dioxane(self):
        u_sm = _unit("O=C(/C=C/c1ccccc1)c1ccccc1", "Chalcone")
        u_pr = _unit("O=C(CCc1ccccc1)c1ccccc1", "Dihydrochalcone")
        scheme = ReactionScheme(
            reactants=[u_sm],
            products=[u_pr],
            reagents_above=["Pd/C", "H2 (1 atm)", "AcOH"],
            conditions_below=["1,4-dioxane", "MeOH", "rt", "12 h", "95%"],
        )
        steps, xml, _ = plan_reaction_layout(scheme)
        root = ET.fromstring(xml)
        text_strings = [s.text for s in root.findall(".//t/s") if s.text]
        joined = "\n".join(text_strings)
        self.assertIn("Pd/C", joined)
        self.assertIn("1,4-dioxane", joined)

        # 多行条件时上方最底行和下方最顶行都不应压在箭头线上
        arrow_y = float(root.find(".//arrow").get("Head3D").split()[1])
        above_ys = [
            float(t.get("p").split()[1])
            for t in root.findall(".//t")
            if t.find("s") is not None and any(k in (t.find("s").text or "") for k in ("Pd/C", "AcOH"))
        ]
        below_ys = [
            float(t.get("p").split()[1])
            for t in root.findall(".//t")
            if t.find("s") is not None and any(k in (t.find("s").text or "") for k in ("1,4-dioxane", "95%"))
        ]
        self.assertTrue(len(above_ys) >= 1 and all(y <= arrow_y - 7.5 for y in above_ys))
        self.assertTrue(len(below_ys) >= 1 and all(y >= arrow_y + 13.5 for y in below_ys))

    def test_all_five_arrow_types_cdxml(self):
        u_a = _unit("CC=O", "Acetaldehyde")
        u_b = _unit("CCO", "Ethanol")
        for arrow_type in ARROW_TYPES:
            scheme = ReactionScheme(reactants=[u_a], products=[u_b], reagents="cat.", arrow_type=arrow_type)
            _, xml, _ = plan_reaction_layout(scheme)
            root = ET.fromstring(xml)
            arrows = root.findall(".//arrow")
            if arrow_type == "equilibrium":
                self.assertEqual(len(arrows), 2)
                self.assertTrue(all(a.get("ArrowheadHead") == "HalfLeft" for a in arrows))
            elif arrow_type == "resonance":
                self.assertEqual(arrows[0].get("ArrowheadHead"), "Full")
                self.assertEqual(arrows[0].get("ArrowheadTail"), "Full")
            elif arrow_type == "dashed":
                self.assertEqual(arrows[0].get("LineType"), "Dashed")
            elif arrow_type == "retrosynthesis":
                self.assertEqual(arrows[0].get("ArrowheadType"), "Hollow")
                self.assertEqual(arrows[0].get("ArrowShaftSpacing"), "300")
            elif arrow_type == "failed":
                self.assertEqual(arrows[0].get("ArrowheadType"), "Solid")
                self.assertEqual(arrows[0].get("ArrowheadHead"), "Full")
                self.assertEqual(arrows[0].get("NoGo"), "Cross")
            else:
                self.assertEqual(arrows[0].get("ArrowheadType"), "Solid")
                self.assertEqual(arrows[0].get("ArrowheadHead"), "Full")

    def test_multistep_dedup_and_row_wrapping(self):
        u_ba = _unit("C1=CC=C(C=C1)C=O", "苯甲醛", "benzaldehyde")
        u_ac = _unit("CC(=O)C", "丙酮", "acetone")
        u_ch1 = _unit("O=C(/C=C/c1ccccc1)c1ccccc1", "查尔酮", "chalcone")
        # 用不同 SMILES 写法但 Canonical 等价的查尔酮测试去重
        u_ch2 = _unit("c1ccc(/C=C/C(=O)c2ccccc2)cc1", "Chalcone", "chalcone")
        u_dh = _unit("O=C(CCc1ccccc1)c1ccccc1", "二氢查尔酮", "dihydrochalcone")

        pw = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([u_ba, u_ac], [u_ch1], ["NaOH"], ["EtOH", "rt", "2 h"], "88%", "single"),
                ReactionStepSpec([u_ch2], [u_dh], ["Pd/C", "H2"], ["4 h"], "95%", "single"),
            ]
        )
        dedup = deduplicate_steps(pw.steps)
        self.assertTrue(dedup[1].chained)
        self.assertEqual(dedup[1].drawn_reactants, [])
        self.assertEqual(len(reaction_drawn_units(pw)), 4)

        # 4 步超宽路线在窄页面宽度下应自动折行且各行不重叠
        u1 = _unit("c1ccccc1", "Step1")
        u2 = _unit("Cc1ccccc1", "Step2")
        u3 = _unit("CCc1ccccc1", "Step3")
        u4 = _unit("CCCc1ccccc1", "Step4")
        u5 = _unit("CCCCc1ccccc1", "Step5")
        pw4 = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([u1], [u2], ["R1"], ["C1"], "90%"),
                ReactionStepSpec([u2], [u3], ["R2"], ["C2"], "85%"),
                ReactionStepSpec([u3], [u4], ["R3"], ["C3"], "80%"),
                ReactionStepSpec([u4], [u5], ["R4"], ["C4"], "75%"),
            ]
        )
        steps, xml, rect = plan_reaction_layout(pw4, page_w=420.0, page_h=720.0)
        root = ET.fromstring(xml)
        self.assertEqual(len(root.findall(".//fragment")), 5)
        self.assertEqual(len(root.findall(".//arrow")), 4)
        arrow_ys = sorted({round(float(a.get("Head3D").split()[1]), 2) for a in root.findall(".//arrow")})
        self.assertGreaterEqual(len(arrow_ys), 2)
        if len(arrow_ys) >= 3:
            pitches = [arrow_ys[i + 1] - arrow_ys[i] for i in range(len(arrow_ys) - 1)]
            self.assertAlmostEqual(pitches[0], pitches[1], places=1)
        # 所有步矩形在同行或跨行间均无非法重叠
        for i in range(len(steps)):
            for j in range(i + 1, len(steps)):
                self.assertEqual(steps[i].target_rect.overlap_area(steps[j].target_rect), 0.0)


class TestRunnerControllerIntegration(unittest.TestCase):
    def test_strict_unknown_compound_interception_and_placeholder_mode(self):
        app = FakeApp()
        app.docs[0]._insert("text/xml", '<CDXML><page><group><fragment id="1"><n id="2" p="10 10"/></fragment></group></page></CDXML>')
        initial_groups = len(app.docs[0].groups)

        bad_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "definitely_nonexistent_chem_xyz_123"}],
                    "products": [{"name": "ethanol"}],
                }
            ]
        }

        class FakeView:
            def __init__(self): self.msgs = []
            def get_input(self): return "test"
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
            def start(self): self.t(*self.a)

        out_dir = tempfile.mkdtemp()
        r = Runner(
            {"out_dir": out_dir},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=bad_plan),
            prepare_fn=lambda cmps, opts: (
                [], [{"name": "definitely_nonexistent_chem_xyz_123", "error": "无法解析"}]
            ),
        )
        c = PanelController(FakeView(), {"api_key": "sk"}, runner_factory=lambda cfg, emit: r, thread_factory=SyncThread)
        c.submit("画未知物反应")
        c.pump()
        self.assertFalse(c.last_result.ok)
        self.assertIn("definitely_nonexistent_chem_xyz_123", c.last_result.summary)
        self.assertEqual(len(app.docs[0].groups), initial_groups)
        self.assertEqual(len(c.undo_stack), 0)

        # placeholder=True 时允许以文本占位符继续生成
        ph_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "Substrate X", "placeholder": True}],
                    "products": [{"name": "ethanol"}],
                    "reagents_above": ["Cat"],
                }
            ]
        }
        r_ph = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=ph_plan),
            checker=lambda u, x, n: [dict(status="ok") for _ in u],
        )
        res_ph = r_ph.run("画占位符反应", "sk")
        self.assertTrue(res_ph.ok)
        exported = app.docs[0]._export()
        self.assertIn("[Substrate X]", exported)

    def test_multistep_atomic_undo_and_filemode_fallback(self):
        app = FakeApp()
        two_step_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "benzaldehyde", "label": "苯甲醛"}, {"name": "acetone", "label": "丙酮"}],
                    "products": [{"name": "chalcone", "label": "查尔酮"}],
                    "reagents_above": ["NaOH"],
                    "conditions_below": ["EtOH", "rt", "2h"],
                    "yield": "88%",
                },
                {
                    "reactants": [{"name": "chalcone"}],
                    "products": [{"name": "dihydrochalcone", "label": "二氢查尔酮"}],
                    "reagents_above": ["Pd/C", "H2"],
                    "conditions_below": ["4h"],
                    "yield": "95%",
                },
            ],
            "notes": "两步串联反应",
        }

        class FakeView:
            def __init__(self): self.msgs = []
            def get_input(self): return "test"
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
            def start(self): self.t(*self.a)

        r = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=two_step_plan),
        )
        c = PanelController(FakeView(), {"api_key": "sk"}, runner_factory=lambda cfg, emit: r, thread_factory=SyncThread)
        c.submit("画两步串联反应")
        c.pump()
        self.assertTrue(c.last_result.ok)
        self.assertEqual(c.last_result.mode, "live")
        # 原子化单次写入：FakeApp 中只有 1 个顶层组，内部包含 4 个去重后分子片段和 2 个箭头
        self.assertEqual(len(app.docs[0].groups), 1)
        exported = app.docs[0]._export()
        root = ET.fromstring(exported)
        self.assertEqual(len(root.findall(".//fragment")), 4)
        self.assertEqual(len(root.findall(".//arrow")), 2)
        self.assertEqual((c.last_result.checks_ok, c.last_result.checked), (4, 4))

        # 单步 Undo 完整撤回整套多步反应式
        self.assertTrue(c.undo())
        c.pump()
        self.assertEqual(len(app.docs[0].groups), 0)

        # 离线反应式文件降级
        app_no_mime = FakeApp(supported_mimes=())
        r_file = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app_no_mime, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=two_step_plan),
        )
        res_file = r_file.run("画两步串联反应", "sk")
        self.assertTrue(res_file.ok)
        self.assertEqual(res_file.mode, "file")
        self.assertTrue(res_file.file and os.path.exists(res_file.file))
        with open(res_file.file, encoding="utf-8") as fh:
            f_xml = fh.read()
        self.assertEqual(len(ET.fromstring(f_xml).findall(".//arrow")), 2)

    def test_acetaminophen_three_step_com_cdxml_header_and_poisoned_config_healing(self):
        """复现并回归：
        1. 传给 COM Objects.Data 的反应式 CDXML 必须以 <CDXML 开头（严禁带 <?xml / <!DOCTYPE 头）；
        2. 即使 config.json 已被历史污染为 insert_format=['chemical/x-mdl-molfile', 'molfile']，
           反应式通道也绝不退化为单分子 molfile（否则 ChemDraw 只画出一个苯酚），而应走 CDXML 并自动自愈配置；
        3. 若 COM 仅支持 molfile 不支持 CDXML，反应式应触发 LiveUnavailable 并降级为完整多步 .cdxml 文件；
        4. '10% Pd/C' 与 'H2O/AcOH' 不被错误拆碎。
        """
        acetaminophen_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "phenol", "label": "苯酚", "smiles": "Oc1ccccc1"}],
                    "products": [{"name": "4-nitrophenol", "label": "对硝基苯酚", "smiles": "O=[N+]([O-])c1ccc(O)cc1"}],
                    "reagents_above": ["dil. HNO3", "H2SO4"],
                    "conditions_below": ["H2O", "20 °C", "2 h"],
                    "yield": "45%",
                },
                {
                    "reactants": [{"name": "4-nitrophenol", "label": "对硝基苯酚", "smiles": "O=[N+]([O-])c1ccc(O)cc1"}],
                    "products": [{"name": "4-aminophenol", "label": "对氨基苯酚", "smiles": "Nc1ccc(O)cc1"}],
                    "reagents_above": ["H2", "10% Pd/C"],
                    "conditions_below": ["EtOH", "rt", "4 h"],
                    "yield": "92%",
                },
                {
                    "reactants": [{"name": "4-aminophenol", "label": "对氨基苯酚", "smiles": "Nc1ccc(O)cc1"}],
                    "products": [{"name": "acetaminophen", "label": "对乙酰氨基酚", "smiles": "CC(=O)Nc1ccc(O)cc1"}],
                    "reagents_above": ["Ac2O"],
                    "conditions_below": ["H2O/AcOH", "60 °C", "1 h"],
                    "yield": "88%",
                },
            ]
        }

        # 模拟真实 ChemDraw：拒绝带 <?xml 或 <!DOCTYPE 的 CDXML，同时支持 text/xml 和 molfile
        app = FakeApp(supported_mimes=("text/xml", "chemical/x-mdl-molfile"))
        orig_put = app.docs[0].Objects._put
        seen_cdxml_payloads = []

        def strict_put(mime, payload):
            if mime in ("text/xml", "chemical/x-cdxml"):
                seen_cdxml_payloads.append(payload)
                if payload.lstrip().startswith(("<?xml", "<!DOCTYPE")):
                    return None  # 模拟真实 ChemDraw 静默丢弃带 XML 声明的 CDXML
            return orig_put(mime, payload)

        app.docs[0].Objects._put = strict_put
        saved_cfgs = []
        poisoned_cfg = {
            "out_dir": tempfile.mkdtemp(),
            "style": "RSC",
            "insert_format": ["chemical/x-mdl-molfile", "molfile"],
        }
        r = Runner(
            poisoned_cfg,
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=acetaminophen_plan),
            save_cfg=lambda c: saved_cfgs.append(dict(c)),
        )
        res = r.run("绘制对乙酰氨基酚的三步合成路线", "sk")
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "live")
        self.assertTrue(seen_cdxml_payloads)
        self.assertTrue(seen_cdxml_payloads[0].startswith("<CDXML"))
        self.assertEqual(poisoned_cfg["insert_format"], ["text/xml", "cdxml"])
        self.assertTrue(saved_cfgs and saved_cfgs[-1]["insert_format"] == ["text/xml", "cdxml"])

        exported = app.docs[0]._export()
        root = ET.fromstring(exported)
        self.assertEqual(len(root.findall(".//fragment")), 4)
        self.assertEqual(len(root.findall(".//arrow")), 3)
        texts = [s.text for s in root.findall(".//t/s") if s.text]
        joined = "\n".join(texts)
        self.assertIn("10% Pd/C", joined)
        self.assertIn("H2O/AcOH", joined)
        for name in ("苯酚", "对硝基苯酚", "对氨基苯酚", "对乙酰氨基酚", "45%", "92%", "88%"):
            self.assertIn(name, joined)

        # 若 COM 仅支持 molfile 而完全不支持 CDXML，反应式绝不能只画 1 个苯酚，必须降级为完整多步 .cdxml 文件
        app_mol_only = FakeApp(supported_mimes=("chemical/x-mdl-molfile",))
        mol_cfg = {"out_dir": tempfile.mkdtemp(), "style": "RSC"}
        r_fallback = Runner(
            mol_cfg,
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app_mol_only, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=acetaminophen_plan),
        )
        res_fb = r_fallback.run("绘制对乙酰氨基酚的三步合成路线", "sk")
        self.assertTrue(res_fb.ok)
        self.assertEqual(res_fb.mode, "file")
        self.assertEqual(len(app_mol_only.docs[0].groups), 0)
        with open(res_fb.file, encoding="utf-8") as fh:
            fb_xml = fh.read()
        self.assertTrue(fb_xml.startswith("<?xml"))
        fb_root = ET.fromstring(fb_xml)
        self.assertEqual(len(fb_root.findall(".//fragment")), 4)
        self.assertEqual(len(fb_root.findall(".//arrow")), 3)

    def test_scaffold_orientation_consistency_on_acetaminophen_pathway(self):
        """苯酚 -> 对硝基苯酚 -> 对氨基苯酚 -> 对乙酰氨基酚 全程酚羟基保持同侧朝向，不发生 180° 翻转。"""
        cmps = [
            Compound(query="phenol", display="phenol", smiles="Oc1ccccc1"),
            Compound(query="4-nitrophenol", display="4-nitrophenol", smiles="O=[N+]([O-])c1ccc(O)cc1"),
            Compound(query="4-aminophenol", display="4-aminophenol", smiles="Nc1ccc(O)cc1"),
            Compound(query="acetaminophen", display="acetaminophen", smiles="CC(=O)Nc1ccc(O)cc1"),
        ]
        units, errs = prepare_units(cmps, RenderOptions(style="RSC", use_pubchem=False))
        self.assertEqual(errs, [])
        self.assertEqual(len(units), 4)
        oh_sides = []
        for u in units:
            m = u.mol
            mean_x = sum(a.x for a in m.atoms) / len(m.atoms)
            # 酚羟基氧：与碳相连的 -OH（只连 1 个 C 且带 H）
            phenolic_ox = [a.x for a in m.atoms if a.z == 8 and a.h == 1]
            self.assertEqual(len(phenolic_ox), 1, u.name)
            oh_sides.append(phenolic_ox[0] < mean_x)
        # 4 个分子酚羟基必须在同一侧（全 True 或全 False）
        self.assertEqual(len(set(oh_sides)), 1, f"OH 朝向不一致: {oh_sides}")

    def test_multistep_duplicate_reagent_elimination_and_promotion(self):
        """多步反应中自动将多余小分子试剂（如 nitric acid）提升到箭头上方，并剔除已在 reagents_above 重复的反应物（如 acetic anhydride vs Ac2O）。"""
        flawed_plan = {
            "reaction_steps": [
                {
                    "reactants": [
                        {"name": "phenol", "smiles": "Oc1ccccc1"},
                        {"name": "nitric acid", "smiles": "O=[N+]([O-])O"},
                    ],
                    "products": [{"name": "4-nitrophenol", "smiles": "O=[N+]([O-])c1ccc(O)cc1"}],
                    "reagents_above": ["H2SO4"],
                    "conditions_below": ["H2O", "20 °C", "2 h"],
                    "yield": "45%",
                },
                {
                    "reactants": [{"name": "4-nitrophenol", "smiles": "O=[N+]([O-])c1ccc(O)cc1"}],
                    "products": [{"name": "4-aminophenol", "smiles": "Nc1ccc(O)cc1"}],
                    "reagents_above": ["H2", "10% Pd/C"],
                    "conditions_below": ["EtOH", "rt", "4 h"],
                    "yield": "92%",
                },
                {
                    "reactants": [
                        {"name": "4-aminophenol", "smiles": "Nc1ccc(O)cc1"},
                        {"name": "acetic anhydride", "smiles": "CC(=O)OC(C)=O"},
                    ],
                    "products": [{"name": "acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1"}],
                    "reagents_above": ["Ac2O"],
                    "conditions_below": ["H2O/AcOH", "60 °C", "1 h"],
                    "yield": "88%",
                },
            ]
        }
        app = FakeApp(page=(640, 720))
        r = Runner(
            {"out_dir": tempfile.mkdtemp(), "style": "RSC"},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=flawed_plan),
        )
        res = r.run("绘制对乙酰氨基酚的三步合成路线", "sk")
        self.assertTrue(res.ok)
        exported = app.docs[0]._export()
        root = ET.fromstring(exported)
        # 只应画出 4 个主链有机分子，绝不画出 nitric acid 或 acetic anhydride 结构
        self.assertEqual(len(root.findall(".//fragment")), 4)
        self.assertEqual(len(root.findall(".//arrow")), 3)
        texts = "\n".join(s.text for s in root.findall(".//t/s") if s.text)
        self.assertIn("HNO3", texts)
        self.assertIn("H2SO4", texts)
        self.assertNotIn("nitric acid", texts.lower())
        self.assertNotIn("acetic anhydride", texts.lower())
        # ACS 1996 下在 540pt 页面宽度内紧凑排成 <= 2 行（而非 3 行）
        arrow_ys = sorted({round(float(a.get("Head3D").split()[1]), 1) for a in root.findall(".//arrow")})
        self.assertLessEqual(len(arrow_ys), 2)

    def test_wrapped_chained_coreactant_keeps_leading_plus(self):
        """串联步若有真实有机共反应物且折行到下一行，必须保留前置 '+' 号。"""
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
        # 强制窄页面使第 2 步折行到第 2 行
        _, xml, _ = plan_reaction_layout(pw, page_w=280.0, page_h=720.0)
        root = ET.fromstring(xml)
        plus_nodes = [t for t in root.findall(".//t") if t.find("s") is not None and t.find("s").text == "+"]
        self.assertEqual(len(plus_nodes), 1)


if __name__ == "__main__":
    unittest.main()

"""ISSUE-013 专项测试：机理出版级原语、基元步排版引擎与前置工程优化。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.driver.port import NotAvailable
from chemchat.ir import (
    IRValidationError,
    MechAnnotationIR,
    MechArrowIR,
    MechanismIR,
    MechStageIR,
    PartialBondIR,
    mechanism_from_plan,
)
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MECH_TAG_NAME,
    MechAnnotationSpec,
    MechArrowSpec,
    MechanismScheme,
    MechStageSpec,
    plan_mechanism_layout,
)
from chemchat.memory import SessionMemory
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.richtext import FACE_PLAIN, mech_symbol_runs
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import PanelController
from fakecom import FakeApp
from helpers import FakeView, SyncThread, assert_valid_layout_cdxml, chain, make_fake_port


def _mech_unit(smiles: str, name: str = "", *, partial_bonds=None) -> Unit:
    dep = depict_mechanism_smiles(smiles, partial_bonds=partial_bonds, name=name)
    return Unit(dep.mol2d, smiles=smiles, source="test", query=name)


def _sn2_scheme() -> MechanismScheme:
    u1 = _mech_unit("[OH-:1].[CH3:2][Br:3]", "Reactants")
    u_ts = _mech_unit(
        "[OH-:1].[CH3:2][Br:3]",
        "TS",
        partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
    )
    u2 = _mech_unit("[CH3:2][OH:1].[Br-:3]", "Products")
    return MechanismScheme(
        stages=[
            MechStageSpec(
                id="s1",
                kind="species",
                units=[u1],
                label="Reactants",
                annotations=[
                    MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                    MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                ],
            ),
            MechStageSpec(
                id="ts1",
                kind="ts",
                units=[u_ts],
                label="TS-1",
                bracket_charge="-",
                annotations=[
                    MechAnnotationSpec(symbol="delta_minus", atom_map=1),
                    MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                ],
            ),
            MechStageSpec(id="s2", kind="species", units=[u2], label="Products"),
        ],
        arrows=[
            MechArrowSpec(from_stage="s1", to_stage="ts1", reagents_above=["SN2"]),
            MechArrowSpec(from_stage="ts1", to_stage="s2"),
        ],
        layout="linear",
        title="SN2 Mechanism",
    )


class TestPreworkOptimizations(unittest.TestCase):
    def test_check_gate_helpers_pass_without_running_subtests(self):
        import sys

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import check_gate

        ok_docs, _ = check_gate.check_docs_untracked()
        ok_tools, msg_tools = check_gate.check_tools_limit(15)
        ok_compact, msg_compact = check_gate.check_compact_budget(15000)
        ok_handoff, _ = check_gate.check_handoff_lines()
        self.assertTrue(ok_docs)
        self.assertTrue(ok_tools, msg_tools)
        self.assertTrue(ok_compact, msg_compact)
        self.assertTrue(ok_handoff)
        self.assertEqual(check_gate.main(["--skip-tests"]), 0)

    def test_assert_valid_layout_cdxml_positive_and_negative(self):
        res = plan_mechanism_layout(_sn2_scheme(), style="ACS 1996")
        info = assert_valid_layout_cdxml(self, res.cdxml, style="RSC", expected_tags=(MECH_TAG_NAME,))
        self.assertGreaterEqual(info["bounds"].left, 36.0)

        # 负向校验：左边界违规 < 36pt
        bad_left = res.cdxml.replace('p="', 'p="-100 ', 1)
        bad_left = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="14.40"><page id="1" BoundingBox="0 0 540 720">'
            '<fragment id="2"><n id="3" p="10.00 80.00"/><n id="4" p="24.40 80.00"/><b id="5" B="3" E="4" Order="1"/></fragment>'
            '</page></CDXML>'
        )
        with self.assertRaises(AssertionError):
            assert_valid_layout_cdxml(self, bad_left)

        # 负向校验：包含 NaN 坐标
        bad_nan = bad_left.replace('p="10.00 80.00"', 'p="nan 80.00"')
        with self.assertRaises(AssertionError):
            assert_valid_layout_cdxml(self, bad_nan)


class TestMechanismIRAndValidation(unittest.TestCase):
    def test_mechanism_ir_roundtrip_and_auto_chain(self):
        plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {"id": "r", "kind": "species", "species": [{"name": "CH3Br", "smiles": "[CH3:1][Br:2]"}]},
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "species": [{"name": "SN2 TS", "smiles": "[OH-:3][CH3:1][Br:2]"}],
                        "partial_bonds": [[3, 1, "forming"], [1, 2, "breaking"]],
                        "annotations": [{"symbol": "δ-", "atom_map": 3}],
                    },
                ],
                "layout": "linear",
                "revision_of": "ir-2",
            },
        }
        ir = mechanism_from_plan(plan)
        self.assertIsNotNone(ir)
        self.assertEqual(len(ir.arrows), 1)
        self.assertEqual((ir.arrows[0].from_stage, ir.arrows[0].to_stage), ("r", "ts1"))
        self.assertEqual(ir.stages[1].partial_bonds[0].kind, "forming")
        self.assertEqual(ir.stages[1].annotations[0].symbol, "delta_minus")
        self.assertEqual(ir.revision_of, "ir-2")
        rebuilt = MechanismIR.from_dict(ir.to_dict())
        self.assertEqual(rebuilt.to_dict(), ir.to_dict())

    def test_mechanism_ir_validation_errors(self):
        with self.assertRaises(IRValidationError):
            MechanismIR.from_dict({"stages": []})
        with self.assertRaises(IRValidationError):
            MechStageIR.from_dict({"kind": "resonance", "species": [{"name": "A", "smiles": "CC"}]})
        with self.assertRaises(IRValidationError):
            PartialBondIR.from_any([1, 1, "forming"])
        with self.assertRaises(IRValidationError):
            MechAnnotationIR.from_any({"symbol": "bad_sym"})
        with self.assertRaises(IRValidationError):
            MechanismIR.from_dict({
                "stages": [{"id": "s1", "species": [{"name": "A", "smiles": "C"}]}],
                "arrows": [{"from_stage": "s1", "to_stage": "missing"}],
            })

    def test_normalize_tool_args_for_draw_mechanism(self):
        norm = agent.normalize_tool_args(
            "draw_mechanism",
            {
                "stages": json.dumps({
                    "id": "ts1",
                    "kind": "ts",
                    "species": {"name": "TS", "smiles": "[OH-:1][CH3:2][Br:3]"},
                    "partial_bonds": '{"a_map": 1, "b_map": 2, "kind": "forming"}',
                    "annotations": "delta_minus",
                }),
                "arrows": {"from_stage": "s1", "to_stage": "s2", "reagents_above": "base"},
                "revision_of": " #ir-4 ",
            },
        )
        self.assertIsInstance(norm["stages"], list)
        self.assertIsInstance(norm["stages"][0]["species"], list)
        self.assertIsInstance(norm["stages"][0]["partial_bonds"], list)
        self.assertIsInstance(norm["stages"][0]["annotations"], list)
        self.assertIsInstance(norm["arrows"], list)
        self.assertEqual(norm["arrows"][0]["reagents_above"], ["base"])
        self.assertEqual(norm["revision_of"], "ir-4")


class TestMechanismPrimitivesAndLayouts(unittest.TestCase):
    def test_ts_brackets_partial_bonds_charges_dipoles_and_radicals_reuse_richtext(self):
        # 1. 连接态五价 SN2 过渡态 + 自由基 + 偶极 + 形式电荷圆圈
        u_ts_conn = _mech_unit(
            "[OH-:1][CH3:2][Br:3]",
            "SN2 TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_rad = _mech_unit("[CH3]", "Methyl radical")
        u_cat = _mech_unit("C[CH2+]", "Ethyl cation")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="ts1",
                    kind="ts",
                    units=[u_ts_conn],
                    label="TS-1",
                    annotations=[
                        MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                        MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                    ],
                ),
                MechStageSpec(id="rad", kind="species", units=[u_rad], label="Me•"),
                MechStageSpec(id="cat", kind="species", units=[u_cat], label="Et+"),
            ],
            arrows=[
                MechArrowSpec(from_stage="ts1", to_stage="rad", arrow_type="dashed"),
                MechArrowSpec(from_stage="rad", to_stage="cat", reagents_above=["-e-"]),
            ],
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)

        # 验证自适应方括号 <graphic GraphicType="Bracket" BracketType="SquarePair">
        brackets = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Bracket" and g.get("BracketType") == "SquarePair"
        ]
        self.assertEqual(len(brackets), 1)
        # 验证虚线部分键 Display="Dash"
        dash_bonds = [b for b in root.iter("b") if b.get("Display") == "Dash"]
        self.assertEqual(len(dash_bonds), 2)

        # 验证各原语符号均严格匹配 richtext.mech_symbol_runs() 且带 ChemChat_Mech 标签
        tagged_texts = {}
        for t in root.iter("t"):
            for ot in t.findall("objecttag"):
                if ot.get("Name") == MECH_TAG_NAME:
                    runs = [(s.text or "", int(s.get("face") or "0")) for s in t.findall("s")]
                    tagged_texts.setdefault(ot.get("Value"), []).append(runs)

        self.assertIn("ts_mark", tagged_texts)
        self.assertEqual(tagged_texts["ts_mark"][0], mech_symbol_runs("ts", base_face=FACE_PLAIN))
        self.assertIn("radical", tagged_texts)
        self.assertEqual(tagged_texts["radical"][0], mech_symbol_runs("radical", base_face=FACE_PLAIN))
        self.assertIn("charge:plus_circle", tagged_texts)
        self.assertEqual(tagged_texts["charge:plus_circle"][0], mech_symbol_runs("plus_circle"))
        self.assertIn("charge:minus_circle", tagged_texts)
        self.assertEqual(tagged_texts["charge:minus_circle"][0], mech_symbol_runs("minus_circle"))
        self.assertIn("delta:delta_plus", tagged_texts)
        self.assertEqual(tagged_texts["delta:delta_plus"][0], mech_symbol_runs("delta_plus"))
        self.assertIn("delta:delta_minus", tagged_texts)
        self.assertEqual(tagged_texts["delta:delta_minus"][0], mech_symbol_runs("delta_minus"))

        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_diels_alder_cyclic_ts_and_resonance_hybrid(self):
        u_da = _mech_unit(
            "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
            "DA TS",
            partial_bonds=[(1, 5, "forming"), (4, 6, "forming")],
        )
        u_res1 = _mech_unit("CC(=O)[O-]", "")
        u_res2 = _mech_unit("CC([O-])=O", "")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="da", kind="ts", units=[u_da], label="Diels-Alder TS"),
                MechStageSpec(
                    id="res",
                    kind="resonance",
                    units=[u_res1, u_res2],
                    label="Carboxylate",
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec(from_stage="da", to_stage="res", reagents_above=["H2O"])],
        )
        res = plan_mechanism_layout(scheme, style="RSC")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        res_arrows = [
            ar for ar in root.iter("arrow")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "resonance_arrow" for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(res_arrows), 1)
        self.assertEqual(res_arrows[0].get("ArrowheadTail"), "Full")
        brackets = [g for g in root.iter("graphic") if g.get("BracketType") == "SquarePair"]
        self.assertEqual(len(brackets), 2)
        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_linear_wrapping_and_branched_mechanism_non_overlapping(self):
        # 1. 窄页宽线性折行
        linear_res = plan_mechanism_layout(_sn2_scheme(), page_w=320.0, style="ACS 1996")
        self.assertEqual(linear_res.layout_mode, "linear")
        assert_valid_layout_cdxml(self, linear_res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 2. 分支机理分叉排版（SN1/E1 竞争路径）
        u_sub = _mech_unit("CC(C)(C)Br", "t-BuBr")
        u_cat = _mech_unit("C[C+](C)C", "t-Bu+")
        u_sn1 = _mech_unit("CC(C)(C)O", "t-BuOH")
        u_e1 = _mech_unit("CC(=C)C", "Isobutene")
        branched_scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u_sub], label="t-BuBr"),
                MechStageSpec(id="s2", kind="species", units=[u_cat], label="INT-1"),
                MechStageSpec(id="s3", kind="species", units=[u_sn1], label="SN1 Product"),
                MechStageSpec(id="s4", kind="species", units=[u_e1], label="E1 Product"),
            ],
            arrows=[
                MechArrowSpec(from_stage="s1", to_stage="s2", conditions_below=["slow"]),
                MechArrowSpec(from_stage="s2", to_stage="s3", reagents_above=["H2O"], branch="upper"),
                MechArrowSpec(from_stage="s2", to_stage="s4", reagents_above=["-H+"], branch="lower"),
            ],
            layout="branched",
        )
        br_res = plan_mechanism_layout(branched_scheme, style="Wiley")
        self.assertEqual(br_res.layout_mode, "branched")
        # 校验上/下分支外框绝不重叠
        self.assertEqual(br_res.stage_boxes["s3"].overlap_area(br_res.stage_boxes["s4"]), 0.0)
        self.assertGreater(br_res.stage_boxes["s4"].top, br_res.stage_boxes["s3"].bottom)
        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, br_res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_mixed_canvas_linter_exempts_mech_ts_but_flags_broken_molecule(self):
        # 在同一画布内混合合法的 ChemChat_Mech 五价 TS 与未打标签的错误五价碳分子
        ts_res = plan_mechanism_layout(_sn2_scheme(), style="ACS 1996")
        _, body = extract_xml_header(ts_res.cdxml)
        root = ET.fromstring(body)
        page = root.find("page")
        broken_frag = ET.fromstring(
            '<fragment id="9001" BoundingBox="40.00 220.00 80.00 260.00">'
            '<n id="9002" p="60.00 240.00"/>'
            '<n id="9003" p="46.00 240.00"/><n id="9004" p="74.00 240.00"/>'
            '<n id="9005" p="60.00 226.00"/><n id="9006" p="60.00 254.00"/>'
            '<n id="9007" p="70.00 250.00"/>'
            '<b id="9010" B="9002" E="9003" Order="1"/>'
            '<b id="9011" B="9002" E="9004" Order="1"/>'
            '<b id="9012" B="9002" E="9005" Order="1"/>'
            '<b id="9013" B="9002" E="9006" Order="1"/>'
            '<b id="9014" B="9002" E="9007" Order="1"/>'
            '</fragment>'
        )
        page.append(broken_frag)
        mixed_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + ET.tostring(root, encoding="unicode")
        )
        rep = lint_cdxml(mixed_xml)
        valence_issues = [i for i in rep.issues if i.rule == "valence"]
        self.assertEqual(len(valence_issues), 1)
        self.assertEqual(valence_issues[0].code, "pentavalent_carbon")
        self.assertEqual(valence_issues[0].element_ids, ["9002"])


class TestMechanismEndToEndAndCompatibility(unittest.TestCase):
    def _make_mech_plan(self, *, title: str = "SN2"):
        return {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "label": "Substrates",
                        "species": [
                            {"name": "hydroxide", "smiles": "[OH-:1]"},
                            {"name": "bromomethane", "smiles": "[CH3:2][Br:3]"},
                        ],
                    },
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "label": "TS-1",
                        "bracket_charge": "-",
                        "species": [{"name": "SN2 TS", "smiles": "[OH-:1][CH3:2][Br:3]"}],
                        "partial_bonds": [
                            {"a_map": 1, "b_map": 2, "kind": "forming"},
                            {"a_map": 2, "b_map": 3, "kind": "breaking"},
                        ],
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "label": "Methanol",
                        "species": [{"name": "methanol", "smiles": "CO"}],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "ts1", "reagents_above": ["SN2"]},
                    {"from_stage": "ts1", "to_stage": "s2", "conditions_below": ["25 °C"]},
                ],
                "title": title,
            },
            "notes": "SN2 baseline",
        }

    def test_runner_live_filemode_revision_and_controller_undo_redo(self):
        # 1. 离线 file-mode 降级
        with tempfile.TemporaryDirectory() as td:
            def _no_port():
                raise NotAvailable("no chemdraw")

            runner_file = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=_no_port,
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": self._make_mech_plan()},
            )
            res_f = runner_file.run("画 SN2 机理", "")
            self.assertTrue(res_f.ok)
            self.assertEqual(res_f.mode, "file")
            self.assertTrue(Path(res_f.file).exists())
            file_xml = Path(res_f.file).read_text(encoding="utf-8")
            self.assertIn(MECH_TAG_NAME, file_xml)
            self.assertIn("ChemChat_Entity", file_xml)
            assert_valid_layout_cdxml(self, file_xml, style="RSC", expected_tags=(MECH_TAG_NAME,))

        # 2. Live FakeApp + 旁观者分子 + revision_of 原地替换 + PanelController Undo/Redo 原子回滚
        from chemchat.driver.payload import unit_cdxml
        from chemchat.placement import pack_grid

        bystander_u = Unit(chain(4, "Bystander"), smiles="CCCC")
        bystander_xml = unit_cdxml(pack_grid([bystander_u.mol], 1, page_w=540, page_h=720).placed[0])
        app = FakeApp(preload_cdxml=bystander_xml)
        self.assertEqual(len(app.docs[0].groups), 1)

        plans = [self._make_mech_plan(title="SN2 v1")]
        revised_plan = self._make_mech_plan(title="SN2 v2")
        revised_plan["revision_of"] = "ir-1"
        revised_plan["draw_mechanism"]["arrows"][1]["conditions_below"] = ["80 °C"]
        plans.append(revised_plan)

        with tempfile.TemporaryDirectory() as td:
            view = FakeView()
            ctrl = PanelController(
                view,
                cfg={
                    "out_dir": td,
                    "api_key": "",
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:7b",
                    "confidential_mode": True,
                },
                runner_factory=lambda cfg, on_event=None: Runner(
                    cfg,
                    emit=on_event,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw2: {"text": "", "plan": plans.pop(0)},
                ),
                thread_factory=SyncThread,
                save_cfg=lambda c: None,
            )
            ver0 = ctrl.memory.current_version
            ctrl.submit("画 SN2 反应机理")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 1)
            ver1 = ctrl.memory.current_version
            self.assertGreater(ver1, ver0)
            snap1 = ctrl.memory.get_active_snapshot("mechanism")
            self.assertIsNotNone(snap1)
            self.assertEqual(snap1.uid, "ir-1")

            def _plain_text(xml_str: str) -> str:
                return "".join(ET.fromstring(extract_xml_header(xml_str)[1]).itertext())

            exported1 = app.docs[0]._export()
            plain1 = _plain_text(exported1)
            self.assertIn("Bystander", plain1)
            self.assertIn("SN2 v1", plain1)
            self.assertIn(">+<", exported1)
            assert_valid_layout_cdxml(self, exported1, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

            # 第二轮：基于 ir-1 原地替换机理块
            ctrl.submit("把第二步温度改成 80 °C")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 2)
            ver2 = ctrl.memory.current_version
            exported2 = app.docs[0]._export()
            plain2 = _plain_text(exported2)
            self.assertIn("Bystander", plain2)
            self.assertIn("SN2 v2", plain2)
            self.assertNotIn("SN2 v1", plain2)
            self.assertIn("80 °C", plain2)

            # Undo 1 步 → 回到 SN2 v1 + ver1
            ctrl.undo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver1)
            plain_u1 = _plain_text(app.docs[0]._export())
            self.assertIn("SN2 v1", plain_u1)
            self.assertNotIn("SN2 v2", plain_u1)

            # Redo 1 步 → 恢复 SN2 v2 + ver2
            ctrl.redo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver2)
            self.assertIn("SN2 v2", _plain_text(app.docs[0]._export()))

            # 再 Undo 2 步 → 回到初始仅含 Bystander 画布与 ver0
            ctrl.undo(2)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver0)
            plain0 = _plain_text(app.docs[0]._export())
            self.assertIn("Bystander", plain0)
            self.assertNotIn("SN2 v1", plain0)

    def test_local_compact_protocol_and_confidential_mode_e2e(self):
        app = FakeApp()
        seen_payloads: list[dict] = []

        def fake_chat(messages, api_key, model, tools=None):
            seen_payloads.append({
                "system": messages[0]["content"],
                "compact_tools": agent._tools_openai(tools, compact=True),
            })
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "draw_mechanism",
                                "arguments": json.dumps(self._make_mech_plan()["draw_mechanism"], ensure_ascii=False),
                            },
                        }],
                    }
                }]
            }

        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {
                    "out_dir": td,
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:7b",
                    "confidential_mode": True,
                },
                port_factory=lambda: make_fake_port(app),
                chat_fn=fake_chat,
            )
            res = runner.run("画 SN2 过渡态机理", "")
            self.assertTrue(res.ok, res.summary)
            self.assertEqual(len(seen_payloads), 1)
            self.assertIn("draw_mechanism", seen_payloads[0]["system"])
            compact_chars = len(seen_payloads[0]["system"]) + len(
                json.dumps(seen_payloads[0]["compact_tools"], ensure_ascii=False)
            )
            self.assertLess(compact_chars, 15000)


if __name__ == "__main__":
    unittest.main()

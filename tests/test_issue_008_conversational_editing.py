"""ISSUE-008 专项回归测试：富选区采集、差量 DOM Patch、多候选反问确认、UndoEntry 与多步历史控制。"""
from __future__ import annotations

import importlib
import sys
import unittest
import xml.etree.ElementTree as ET

import fakecom
import faketk
from helpers import FakeView, SyncThread, chain, make_fake_port

from chemchat import agent
from chemchat.driver.session import DrawSession
from chemchat.ir import (
    EditCanvasIR,
    HistoryControlIR,
    IRValidationError,
    PatchOperationIR,
    edit_canvas_from_plan,
    history_control_from_plan,
)
from chemchat.patcher import apply_patch_to_cdxml
from chemchat.runner import RunResult, Runner
from chemchat.selection import format_selection_context, inspect_canvas_objects, inspect_selection
from chemchat.style_apply import _fragment_centroid, extract_xml_header, max_numeric_id, parse_floats
from chemchat.ui.controller import PanelController, UndoEntry, parse_history_command


_SAMPLE_CDXML = """<?xml version="1.0" encoding="UTF-8" ?>
<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >
<CDXML CreationProgram="ChemDraw" BoundingBox="0 0 540 720" BondLength="14.4" CustomRootAttr="keep_me">
<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>
<page id="10" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">
  <group id="11" BoundingBox="50.00 80.00 130.00 140.00">
    <fragment id="12" BoundingBox="60.00 90.00 120.00 120.00" CustomFragAttr="frag_keep">
      <n id="13" p="70.00 100.00"/>
      <n id="14" p="90.00 100.00"/>
      <n id="15" p="90.00 120.00" Element="8" NumHydrogens="1"/>
      <b id="16" B="13" E="14" Order="1"/>
      <b id="17" B="14" E="15" Order="1"/>
      <objecttag id="18" Name="keep_tag"/>
    </fragment>
    <t id="19" p="90.00 136.00" Justification="Center" WordWrapWidth="80" InterpretChemically="no"><s font="3" size="10" face="1">Ethanol</s></t>
  </group>
  <arrow id="20" BoundingBox="150.00 101.00 230.00 109.00" Head3D="230.00 105.00 0" Tail3D="150.00 105.00 0" FillType="None"/>
  <graphic id="21" BoundingBox="150.00 101.00 230.00 109.00" SupersededBy="20" GraphicType="Line"/>
  <t id="22" p="190.00 92.00" Justification="Center" WordWrapWidth="120" CustomTextAttr="txt_keep"><s font="3" size="9" face="0" color="2">20 °C, 2 h</s><objecttag id="23" Name="text_tag"/></t>
  <group id="30" BoundingBox="250.00 80.00 330.00 140.00">
    <fragment id="31" BoundingBox="260.00 90.00 320.00 120.00">
      <n id="32" p="270.00 100.00"/>
      <n id="33" p="290.00 100.00"/>
      <n id="34" p="310.00 100.00"/>
      <b id="35" B="32" E="33" Order="1"/>
      <b id="36" B="33" E="34" Order="1"/>
    </fragment>
    <t id="37" p="290.00 136.00" Justification="Center" WordWrapWidth="80"><s font="3" size="10" face="1">Propane</s></t>
  </group>
</page>
</CDXML>
"""


def _snapshot_coords(cdxml: str) -> dict[str, dict[str, str]]:
    """记录每个有 id 元素的坐标类属性，用于验证非目标对象零位移。"""
    _, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)
    out: dict[str, dict[str, str]] = {}
    for el in root.iter():
        eid = el.get("id")
        if not eid:
            continue
        coords = {
            k: el.get(k)
            for k in ("p", "BoundingBox", "Head3D", "Tail3D", "Center3D")
            if el.get(k) is not None
        }
        if coords:
            out[eid] = coords
    return out


class TestSelectionInspector(unittest.TestCase):
    def test_inspect_canvas_and_selection_by_id_and_geometry_fallback(self):
        objs = inspect_canvas_objects(_SAMPLE_CDXML)
        kinds = [o.kind for o in objs]
        self.assertEqual(kinds, ["fragment", "text", "arrow", "text", "fragment", "text"])
        self.assertEqual(objs[0].id, "12")
        self.assertEqual(objs[0].label, "Ethanol")
        self.assertTrue(objs[0].smiles)
        self.assertEqual(objs[2].id, "20")
        self.assertAlmostEqual(objs[2].length, 80.0, places=2)

        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        doc = app.ActiveDocument
        # 1. 按 ID 匹配选区（选中片段 12 所在组与箭头 20）
        sel_xml = doc.select_ids(["12", "20"])
        snap = inspect_selection(_SAMPLE_CDXML, sel_xml)
        self.assertEqual(snap.matched_by, "id")
        self.assertEqual([o.id for o in snap.objects], ["12", "19", "20"])
        ctx = format_selection_context(snap)
        self.assertIn("fragment#12", ctx)
        self.assertIn("arrow#20", ctx)

        # 2. 模拟 ChemDraw 重编号（+500），触发几何坐标回退
        sel_renum = doc.select_ids(["22"], renumber_offset=500)
        snap_geo = inspect_selection(_SAMPLE_CDXML, sel_renum)
        self.assertEqual(snap_geo.matched_by, "geometry")
        self.assertEqual([o.id for o in snap_geo.objects], ["22"])
        self.assertEqual(snap_geo.texts[0].text, "20 °C, 2 h")

    def test_empty_selection_returns_empty_snapshot(self):
        snap = inspect_selection(_SAMPLE_CDXML, None)
        self.assertTrue(snap.is_empty)
        self.assertEqual(format_selection_context(snap), "")


class TestPatcherEngine(unittest.TestCase):
    def test_replace_fragment_centroid_anchored_and_zero_displacement_for_others(self):
        before_coords = _snapshot_coords(_SAMPLE_CDXML)
        _, before_body = extract_xml_header(_SAMPLE_CDXML)
        before_root = ET.fromstring(before_body)
        old_max_id = max_numeric_id(before_root)
        old_frag = next(f for f in before_root.iter("fragment") if f.get("id") == "12")
        old_cx, old_cy = _fragment_centroid(old_frag)

        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        sel_xml = app.ActiveDocument.select_ids(["12"])

        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(
                    op="replace_fragment",
                    new_smiles="c1ccccc1",
                    new_name="Benzene",
                    new_label="Benzene",
                )
            ]
        )
        rep = apply_patch_to_cdxml(
            _SAMPLE_CDXML,
            edit_ir,
            selection_cdxml=sel_xml,
            resolver=lambda smi, nm: chain(4, nm or "Benzene"),
        )
        self.assertEqual(rep.applied, 1)
        self.assertFalse(rep.needs_confirmation)

        # 红线 1：保留 XML 头与 DOCTYPE
        hdr, body = extract_xml_header(rep.cdxml)
        self.assertIn("<?xml", hdr)
        self.assertIn("<!DOCTYPE CDXML", hdr)

        root = ET.fromstring(body)
        # 红线 3：严禁触碰 <CDXML> 根节点属性
        self.assertEqual(root.get("CustomRootAttr"), "keep_me")

        # 找到替换后的新片段（位于 group 11 下）
        grp11 = next(g for g in root.iter("group") if g.get("id") == "11")
        new_frag = grp11.find("fragment")
        self.assertIsNotNone(new_frag)
        # 红线 2：新节点 ID 严格 > 原文档 max_id
        self.assertGreater(int(new_frag.get("id")), old_max_id)
        for sub in new_frag.iter():
            if sub.tag in ("n", "b"):
                self.assertGreater(int(sub.get("id")), old_max_id)
        # 保留 <objecttag>
        self.assertIsNotNone(new_frag.find("objecttag"))

        # 质心严格重合
        new_cx, new_cy = _fragment_centroid(new_frag)
        self.assertAlmostEqual(new_cx, old_cx, places=1)
        self.assertAlmostEqual(new_cy, old_cy, places=1)

        # 非目标对象（箭头 20、文本 22、第二组 30/31/32/33/34/37）坐标位移严格为 0.0
        after_coords = _snapshot_coords(rep.cdxml)
        for untouched_id in ("20", "21", "22", "30", "31", "32", "33", "34", "37"):
            self.assertEqual(after_coords[untouched_id], before_coords[untouched_id])

    def test_update_text_in_place_with_formula_subscripts_and_zero_displacement(self):
        before_coords = _snapshot_coords(_SAMPLE_CDXML)
        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        sel_xml = app.ActiveDocument.select_ids(["22"])

        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(
                    op="update_text",
                    old_text="20 °C",
                    new_text="H2SO4, 80 °C",
                    format_formulas=True,
                )
            ]
        )
        rep = apply_patch_to_cdxml(_SAMPLE_CDXML, edit_ir, selection_cdxml=sel_xml)
        self.assertEqual(rep.applied, 1)

        _, body = extract_xml_header(rep.cdxml)
        root = ET.fromstring(body)
        t22 = next(t for t in root.iter("t") if t.get("id") == "22")
        self.assertEqual("".join(t22.itertext()), "H2SO4, 80 °C, 2 h")
        self.assertEqual(t22.get("CustomTextAttr"), "txt_keep")
        self.assertIsNotNone(t22.find("objecttag"))
        # H2SO4 中数字 2、4 应被标记为下标 face="32"，保留 color="2"
        sub_runs = [s for s in t22.findall("s") if s.get("face") == "32"]
        self.assertTrue(any(s.text == "2" for s in sub_runs))
        self.assertTrue(any(s.text == "4" for s in sub_runs))
        self.assertTrue(all(s.get("color") == "2" for s in t22.findall("s")))

        # 非目标对象坐标零位移
        after_coords = _snapshot_coords(rep.cdxml)
        for untouched_id in ("11", "12", "13", "14", "15", "20", "30", "31"):
            self.assertEqual(after_coords[untouched_id], before_coords[untouched_id])

    def test_resize_arrow_anchors_and_graphic_sync(self):
        before_coords = _snapshot_coords(_SAMPLE_CDXML)
        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        sel_xml = app.ActiveDocument.select_ids(["20"])

        # 固定箭尾将长度从 80 pt 拉长到 120 pt
        edit_ir = EditCanvasIR(
            operations=[PatchOperationIR(op="resize_arrow", length_pt=120.0, anchor="tail")]
        )
        rep = apply_patch_to_cdxml(_SAMPLE_CDXML, edit_ir, selection_cdxml=sel_xml)
        self.assertEqual(rep.applied, 1)

        _, body = extract_xml_header(rep.cdxml)
        root = ET.fromstring(body)
        arr = next(a for a in root.iter("arrow") if a.get("id") == "20")
        t_pt = parse_floats(arr.get("Tail3D"), 2)
        h_pt = parse_floats(arr.get("Head3D"), 2)
        self.assertAlmostEqual(t_pt[0], 150.0, places=2)
        self.assertAlmostEqual(h_pt[0], 270.0, places=2)

        # SupersededBy="20" 的 graphic 同步更新外框
        gr = next(g for g in root.iter("graphic") if g.get("id") == "21")
        g_bb = parse_floats(gr.get("BoundingBox"), 4)
        self.assertAlmostEqual(g_bb[2], 270.0, places=2)

        # 绑定在箭头正上方的条件文本 22 随箭头中心同步平移 +20.0 pt（190 -> 210）
        t22 = next(t for t in root.iter("t") if t.get("id") == "22")
        t22_pt = parse_floats(t22.get("p"), 2)
        self.assertAlmostEqual(t22_pt[0], 210.0, places=2)
        self.assertAlmostEqual(t22_pt[1], 92.0, places=2)

        # 非目标对象零位移
        after_coords = _snapshot_coords(rep.cdxml)
        for untouched_id in ("11", "12", "19", "30", "31", "37"):
            self.assertEqual(after_coords[untouched_id], before_coords[untouched_id])

    def test_multi_candidate_triggers_confirmation_without_mutating_cdxml(self):
        # 无选区且画布存在 2 个 fragment（12 和 31）
        edit_ir = EditCanvasIR(
            operations=[PatchOperationIR(op="replace_fragment", new_smiles="c1ccccc1", new_name="Benzene")]
        )
        rep = apply_patch_to_cdxml(
            _SAMPLE_CDXML,
            edit_ir,
            selection_cdxml=None,
            resolver=lambda smi, nm: chain(4, nm or "Benzene"),
        )
        self.assertTrue(rep.needs_confirmation)
        self.assertEqual(rep.applied, 0)
        self.assertEqual(len(rep.candidates), 2)
        self.assertEqual(rep.cdxml, _SAMPLE_CDXML)
        self.assertIn("1.", rep.confirmation_prompt)
        self.assertIn("2.", rep.confirmation_prompt)

        # 用户指定 target_index=2 确认后执行替换
        edit_ir2 = EditCanvasIR(
            operations=[PatchOperationIR(op="replace_fragment", target_index=2, new_smiles="c1ccccc1", new_name="Benzene")]
        )
        rep2 = apply_patch_to_cdxml(
            _SAMPLE_CDXML,
            edit_ir2,
            selection_cdxml=None,
            resolver=lambda smi, nm: chain(4, nm or "Benzene"),
        )
        self.assertFalse(rep2.needs_confirmation)
        self.assertEqual(rep2.applied, 1)

    def test_replace_fragment_with_real_depict_resolver(self):
        before_coords = _snapshot_coords(_SAMPLE_CDXML)
        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        sel_xml = app.ActiveDocument.select_ids(["12"])

        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(
                    op="replace_fragment",
                    new_smiles="Cc1ccccc1",
                    new_name="Toluene",
                    new_label="Toluene",
                )
            ]
        )
        # 不传入 mock resolver，直接走真实 chem2d.depict -> Depiction.mol2d
        rep = apply_patch_to_cdxml(_SAMPLE_CDXML, edit_ir, selection_cdxml=sel_xml)
        self.assertEqual(rep.applied, 1)
        self.assertFalse(rep.needs_confirmation)

        _, body = extract_xml_header(rep.cdxml)
        root = ET.fromstring(body)
        t19 = next(t for t in root.iter("t") if t.get("id") == "19")
        self.assertEqual("".join(t19.itertext()), "Toluene")

        after_coords = _snapshot_coords(rep.cdxml)
        for untouched_id in ("20", "21", "22", "30", "31", "37"):
            self.assertEqual(after_coords[untouched_id], before_coords[untouched_id])

    def test_reaction_group_caption_discovery_and_update(self):
        rxn_cdxml = """<?xml version="1.0" encoding="UTF-8" ?>
<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >
<CDXML CreationProgram="ChemDraw" BoundingBox="0 0 540 720" BondLength="14.4">
<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>
<page id="10" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">
  <group id="100" BoundingBox="50.00 70.00 350.00 150.00">
    <fragment id="101" BoundingBox="60.00 80.00 110.00 120.00">
      <n id="102" p="70.00 90.00"/><n id="103" p="100.00 90.00"/><n id="104" p="85.00 115.00"/>
      <b id="105" B="102" E="103" Order="1"/><b id="106" B="103" E="104" Order="1"/><b id="107" B="104" E="102" Order="1"/>
    </fragment>
    <t id="108" p="85.00 135.00" Justification="Center" WordWrapWidth="80"><s font="3" size="10" face="1">Benzene</s></t>
    <arrow id="109" BoundingBox="140.00 96.00 220.00 104.00" Head3D="220.00 100.00 0" Tail3D="140.00 100.00 0"/>
    <t id="110" p="180.00 86.00" Justification="Center" WordWrapWidth="80"><s font="3" size="9" face="0">AlCl3</s></t>
    <fragment id="111" BoundingBox="250.00 80.00 310.00 120.00">
      <n id="112" p="260.00 90.00"/><n id="113" p="290.00 90.00"/><n id="114" p="275.00 115.00"/>
      <b id="115" B="112" E="113" Order="1"/><b id="116" B="113" E="114" Order="1"/><b id="117" B="114" E="112" Order="1"/>
    </fragment>
    <t id="118" p="280.00 135.00" Justification="Center" WordWrapWidth="90"><s font="3" size="10" face="1">Acetophenone</s></t>
  </group>
</page>
</CDXML>
"""
        objs = inspect_canvas_objects(rxn_cdxml)
        frags = [o for o in objs if o.kind == "fragment"]
        self.assertEqual([f.label for f in frags], ["Benzene", "Acetophenone"])

        # 无选区且不指定目标时，应反问确认并列出 Benzene 与 Acetophenone
        rep_confirm = apply_patch_to_cdxml(
            rxn_cdxml,
            EditCanvasIR(operations=[PatchOperationIR(op="replace_fragment", new_smiles="c1ccc2ccccc2c1", new_name="Naphthalene")]),
            selection_cdxml=None,
        )
        self.assertTrue(rep_confirm.needs_confirmation)
        self.assertEqual(len(rep_confirm.candidates), 2)
        self.assertIn("Benzene", rep_confirm.confirmation_prompt)
        self.assertIn("Acetophenone", rep_confirm.confirmation_prompt)

        # 指定 target_id="101" 并传 new_label="Toluene"，只替换第一个片段及对应标题，其余零位移
        before_coords = _snapshot_coords(rxn_cdxml)
        rep_ok = apply_patch_to_cdxml(
            rxn_cdxml,
            EditCanvasIR(
                operations=[
                    PatchOperationIR(
                        op="replace_fragment",
                        target_id="101",
                        new_smiles="Cc1ccccc1",
                        new_name="Toluene",
                        new_label="Toluene",
                    )
                ]
            ),
        )
        self.assertEqual(rep_ok.applied, 1)
        _, body = extract_xml_header(rep_ok.cdxml)
        root = ET.fromstring(body)
        t108 = next(t for t in root.iter("t") if t.get("id") == "108")
        self.assertEqual("".join(t108.itertext()), "Toluene")
        after_coords = _snapshot_coords(rep_ok.cdxml)
        for untouched_id in ("109", "110", "111", "112", "113", "114", "118"):
            self.assertEqual(after_coords[untouched_id], before_coords[untouched_id])


class TestIRAgentSessionRunner(unittest.TestCase):
    def test_ir_validation_and_plan_extractors(self):
        with self.assertRaises(IRValidationError):
            PatchOperationIR(op="replace_fragment").validate()
        with self.assertRaises(IRValidationError):
            PatchOperationIR(op="resize_arrow", scale=-1.0).validate()
        with self.assertRaises(IRValidationError):
            HistoryControlIR(action="undo", steps=0).validate()

        plan_dict = {
            "action": "edit_canvas",
            "edit_canvas": {
                "operations": [{"op": "resize_arrow", "scale": 1.5}],
                "use_selection": True,
            },
        }
        eir = edit_canvas_from_plan(plan_dict)
        self.assertIsNotNone(eir)
        self.assertEqual(eir.operations[0].scale, 1.5)

        hc = history_control_from_plan({"action": "history_control", "history_control": {"action": "undo", "steps": 2}})
        self.assertIsNotNone(hc)
        self.assertEqual((hc.action, hc.steps), ("undo", 2))

    def test_agent_plan_routes_edit_canvas_and_history_control(self):
        def fake_chat(msgs, key, model, tools, **kw):
            tool_names = {t["name"] for t in tools}
            self.assertIn("edit_canvas", tool_names)
            self.assertIn("history_control", tool_names)
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "c1",
                            "function": {
                                "name": "edit_canvas",
                                "arguments": '{"operations": [{"op": "update_text", "target_id": "22", "new_text": "100 °C"}]}',
                            },
                        }],
                    }
                }]
            }

        res = agent.plan("把温度改成 100 °C", "sk-test", chat_fn=fake_chat)
        self.assertEqual(res["plan"]["action"], "edit_canvas")

    def test_runner_edit_canvas_and_confirmation_roundtrip(self):
        app = fakecom.FakeApp(preload_cdxml=_SAMPLE_CDXML)
        # 无选区触发多候选反问，不写回画布且 last_snapshot 为空
        runner = Runner(
            {"api_key": "sk"},
            port_factory=lambda: make_fake_port(app),
            plan_fn=lambda req, key, model, **kw: {
                "text": "",
                "plan": {"action": "edit_canvas", "edit_canvas": {"operations": [{"op": "resize_arrow", "scale": 1.2}]}},
            },
        )
        # 只有一个箭头时直接成功
        res_ok = runner.run("把箭头拉长 20%", "sk")
        self.assertTrue(res_ok.ok)
        self.assertEqual(res_ok.drawn, 1)
        self.assertIsNotNone(runner.last_snapshot)

        # 两个文本节点无选区触发反问确认
        runner2 = Runner(
            {"api_key": "sk"},
            port_factory=lambda: make_fake_port(app),
            plan_fn=lambda req, key, model, **kw: {
                "text": "",
                "plan": {"action": "edit_canvas", "edit_canvas": {"operations": [{"op": "update_text", "new_text": "80 °C"}]}},
            },
        )
        res_confirm = runner2.run("把文字改成 80 °C", "sk")
        self.assertTrue(res_confirm.ok)
        self.assertTrue(res_confirm.report.meta.get("needs_confirmation"))
        self.assertIsNone(runner2.last_snapshot)


class TestHistoryAndController(unittest.TestCase):
    def test_parse_history_command(self):
        self.assertEqual(parse_history_command("/undo"), ("undo", 1))
        self.assertEqual(parse_history_command("/undo 3"), ("undo", 3))
        self.assertEqual(parse_history_command("撤销两步"), ("undo", 2))
        self.assertEqual(parse_history_command("退回上 3 步"), ("undo", 3))
        self.assertEqual(parse_history_command("重做两步"), ("redo", 2))
        self.assertEqual(parse_history_command("/history"), ("list", 0))
        self.assertIsNone(parse_history_command("画一个阿司匹林"))

    def test_undo_entry_tuple_compatibility(self):
        e = UndoEntry(runner="r1", snapshot="S0", label="画苯", action="draw")
        r, s = e
        self.assertEqual((r, s), ("r1", "S0"))
        self.assertEqual(len(e), 2)

    def test_multistep_undo_redo_preserves_intermediate_states(self):
        state = {"xml": "S0"}
        view = FakeView()

        class StatefulRunner:
            def __init__(self, target_xml: str):
                self.target_xml = target_xml
                self.last_snapshot: str | None = None

            def run(self, text, key):
                self.last_snapshot = state["xml"]
                state["xml"] = self.target_xml
                return RunResult(True, f"-> {self.target_xml}", elapsed=0.2)

            def export_snapshot(self):
                return state["xml"]

            def undo(self, snapshot=None):
                snap = snapshot if snapshot is not None else self.last_snapshot
                state["xml"] = snap
                return RunResult(True, f"undo -> {snap}")

            def restore(self, snapshot, *, message="已重做"):
                state["xml"] = snapshot
                return RunResult(True, message)

        seq = iter(["S1", "S2", "S3"])
        ctrl = PanelController(
            view,
            {"api_key": "sk"},
            runner_factory=lambda cfg, emit: StatefulRunner(next(seq)),
            thread_factory=SyncThread,
        )

        # S0 -> S1 -> S2 -> S3
        for cmd in ("画乙醇", "替换成苯", "把箭头拉长"):
            ctrl.submit(cmd)
            ctrl.pump()
        self.assertEqual(state["xml"], "S3")
        self.assertEqual(len(ctrl.undo_stack), 3)

        # 自然语言连续撤销两步：S3 -> S1
        ctrl.submit("撤销两步")
        ctrl.pump()
        self.assertEqual(state["xml"], "S1")
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertEqual(len(ctrl.redo_stack), 2)

        # 逐级重做：S1 -> S2 -> S3
        ctrl.submit("重做")
        ctrl.pump()
        self.assertEqual(state["xml"], "S2")
        ctrl.submit("重做")
        ctrl.pump()
        self.assertEqual(state["xml"], "S3")
        self.assertEqual(len(ctrl.undo_stack), 3)
        self.assertEqual(len(ctrl.redo_stack), 0)

        # 超界步数截断：请求撤销 5 步，实际撤销 3 步回到 S0
        ctrl.submit("撤销 5 步")
        ctrl.pump()
        self.assertEqual(state["xml"], "S0")
        self.assertEqual(len(ctrl.undo_stack), 0)
        self.assertIn("已按上限撤销 3 步", view.messages[-1][0])

    def test_panel_menu_shows_history_when_nonempty(self):
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            mod = importlib.import_module("chemchat.ui.panel")
            panel = mod.Panel()
            ctrl = PanelController(
                panel,
                {"api_key": "sk"},
                runner_factory=lambda cfg, emit: None,
                thread_factory=SyncThread,
            )
            panel.bind_controller(ctrl)
            ctrl.undo_stack.append(UndoEntry(runner=None, snapshot="<CDXML/>", label="画苯", action="draw"))
            panel.open_menu()
            menus = [w for w in faketk.Widget.registry if isinstance(w, faketk.Menu)]
            labels = [lbl for lbl, _ in menus[-1].items]
            self.assertTrue(any(lbl.startswith("查看操作历史 (撤销 1 / 重做 0)") for lbl in labels))
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)


if __name__ == "__main__":
    unittest.main()

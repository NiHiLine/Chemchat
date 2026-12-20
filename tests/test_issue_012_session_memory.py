"""ISSUE-012 专项单元测试：会话化学记忆、口头缩写、IR 级多轮增量编辑与原子替换回归。

覆盖：
  1. SessionMemory 实体账本（1a / INT-2 / TS-1 ↔ SMILES ↔ 画布 ID）、口头缩写解析与离线拼接、上限淘汰；
  2. 上下文注入（[会话记忆]...[/会话记忆]）、本地模型紧凑预算（<= 1150 字符）、防 show_formula 误触与上下文剥离；
  3. IR 回填引擎（backfill_reaction_plan / backfill_cycle_plan）：保留未改动参数、追加温度与替代室温、金属切换防 SMILES 串台；
  4. CDXML ChemChat_Entity <objecttag> 标记与 3 层原子原地替换（tag / group_id / bbox），非目标对象零位移；
  5. PanelController + Runner + FakeApp 端到端多轮对话、20 步 Undo/Redo 记忆同步、保密离线模式、file-mode 降级及
     style_apply / linter / Undo 跨模块兼容矩阵断言。
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import fakecom
from helpers import FakeView, SyncThread, make_fake_port

from chemchat import agent, config
from chemchat.cdxml_read import content_bounds
from chemchat.ir import CatalyticCycleIR, ReactionPathwayIR, cycle_from_plan, pathway_from_plan
from chemchat.linter import lint_cdxml
from chemchat.memory import (
    DEFAULT_CONTEXT_BUDGET_LOCAL,
    ENTITY_TAG_NAME,
    MAX_ALIASES,
    MAX_ENTITIES,
    MAX_SNAPSHOTS,
    EntityRecord,
    IRSnapshot,
    SessionMemory,
    backfill_cycle_plan,
    backfill_reaction_plan,
    detect_revision_intent,
    expand_formula_with_alias,
    extract_alias_declarations,
    extract_canvas_ids,
    replace_ir_block_in_cdxml,
    resolve_alias_locally,
    strip_injected_context,
    tag_cdxml_entities,
)
from chemchat.options import RenderOptions
from chemchat.prepare import prepare_units
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
from chemchat.runner import RunResult, Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header, max_numeric_id, parse_floats
from chemchat.ui.controller import PanelController, UndoEntry


def _forbid_urlopen(*args, **kwargs):
    raise AssertionError(f"保密离线模式下严禁发起真实网络请求: args={args!r}")


def _make_sample_3step_plan() -> dict:
    return {
        "reaction_steps": [
            {
                "reactants": [{"name": "phenol", "smiles": "Oc1ccccc1", "label": "1a"}],
                "products": [{"name": "4-nitrophenol", "smiles": "O=[N+]([O-])c1ccc(O)cc1", "label": "INT-1"}],
                "reagents_above": ["dil. HNO3", "H2SO4"],
                "conditions_below": ["H2O", "20 °C", "2 h"],
                "yield": "45%",
                "arrow_type": "single",
            },
            {
                "reactants": [{"name": "4-nitrophenol", "smiles": "O=[N+]([O-])c1ccc(O)cc1", "label": "INT-1"}],
                "products": [{"name": "4-aminophenol", "smiles": "Nc1ccc(O)cc1", "label": "INT-2"}],
                "reagents_above": ["H2", "10% Pd/C"],
                "conditions_below": ["EtOH", "rt", "4 h"],
                "yield": "92%",
                "arrow_type": "single",
            },
            {
                "reactants": [{"name": "4-aminophenol", "smiles": "Nc1ccc(O)cc1", "label": "INT-2"}],
                "products": [{"name": "acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1", "label": "2a"}],
                "reagents_above": ["Ac2O"],
                "conditions_below": ["H2O/AcOH", "60 °C", "1 h"],
                "yield": "88%",
                "arrow_type": "single",
            },
        ],
        "notes": "三步合成对乙酰氨基酚",
    }


def _make_sample_pd_cycle_plan() -> dict:
    return {
        "action": "draw_catalytic_cycle",
        "draw_catalytic_cycle": {
            "direction": "cw",
            "center_label": "Cross-Coupling",
            "nodes": [
                {"name": "Pd(0)L2", "label": "I", "placeholder": True},
                {"name": "Ar-Pd(II)-Br", "label": "II", "sublabel": "Pd(II)", "placeholder": True},
                {"name": "Ar-Pd(II)-Ar'", "label": "III", "sublabel": "Pd(II)", "placeholder": True},
            ],
            "edges": [
                {
                    "label": "Oxidative addition",
                    "entering": [{"species": [{"name": "bromobenzene", "smiles": "Brc1ccccc1"}], "text": "Ar-Br"}],
                },
                {
                    "label": "Transmetalation",
                    "entering": [{"text": "Ar'-B(OH)2, base"}],
                    "leaving": [{"text": "B(OH)2Br"}],
                },
                {
                    "label": "Reductive elimination",
                    "leaving": [{"species": [{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}], "text": "Ar-Ar'"}],
                },
            ],
        },
        "notes": "Pd 催化交叉偶联循环",
    }


class TestSessionMemoryAndAliases(unittest.TestCase):
    def test_entity_ledger_and_capacity_limits(self):
        mem = SessionMemory()
        self.assertTrue(mem.is_empty)

        mem.upsert_entity(EntityRecord(code="1a", name="phenol", label="1a", smiles="Oc1ccccc1", canvas_ids=["12"], ir_uid="ir-1"))
        mem.upsert_entity(EntityRecord(code="INT-2", name="4-aminophenol", label="INT-2", smiles="Nc1ccc(O)cc1", canvas_ids=["24"], ir_uid="ir-1"))
        mem.upsert_entity(EntityRecord(code="TS-1", name="TS-1", label="TS-1", placeholder=True, ir_uid="ir-1"))

        self.assertFalse(mem.is_empty)
        self.assertEqual(mem.lookup_entity("1a").smiles, "Oc1ccccc1")
        self.assertEqual(mem.lookup_entity("int-2").canvas_ids, ["24"])
        self.assertEqual(mem.lookup_entity("4-aminophenol").code, "INT-2")
        self.assertTrue(mem.lookup_entity("TS-1").placeholder)

        # 上限淘汰验证
        for i in range(MAX_ENTITIES + 10):
            mem.upsert_entity(EntityRecord(code=f"E{i}", name=f"mol{i}"))
        self.assertEqual(len(mem.entities), MAX_ENTITIES)

        for i in range(MAX_ALIASES + 5):
            mem.set_alias(f"X{i}", "Ph")
        self.assertEqual(len(mem.aliases), MAX_ALIASES)

        for i in range(MAX_SNAPSHOTS + 4):
            mem.record_snapshot(IRSnapshot(uid=f"ir-{i+1}", kind="reaction", ir_dict={"steps": []}))
        self.assertEqual(len(mem.snapshots), MAX_SNAPSHOTS)

    def test_alias_declarations_positive_and_negative_guards(self):
        self.assertEqual(extract_alias_declarations("Ar 统一指 4-MeOC6H4"), ([("Ar", "4-MeOC6H4")], ""))
        self.assertEqual(extract_alias_declarations("这里 R1 代表 t-Bu；L 表示 PPh3"), ([("R1", "t-Bu"), ("L", "PPh3")], ""))
        self.assertEqual(extract_alias_declarations("Let Ar = 4-MeOC6H4"), ([("Ar", "4-MeOC6H4")], ""))
        self.assertEqual(extract_alias_declarations("Define Ar as 4-methoxyphenyl"), ([("Ar", "4-methoxyphenyl")], ""))

        decls, rem = extract_alias_declarations("Ar 统一指 4-MeOC6H4，画 Ar-Br 和 Ph-B(OH)2 的 Suzuki 反应")
        self.assertEqual(decls, [("Ar", "4-MeOC6H4")])
        self.assertEqual(rem, "画 Ar-Br 和 Ph-B(OH)2 的 Suzuki 反应")

        # 负面守护：底物拓展列表、编辑动词、普通画图不误判为会话缩写
        for neg in (
            "R = Me, Et, Ph 生成底物拓展表",
            "把循环里的 Pd 换成 Ni",
            "把第 2 步加上加热",
            "画乙酸乙酯和 NaOH 的皂化反应",
        ):
            d, r = extract_alias_declarations(neg)
            self.assertEqual(d, [], neg)
            self.assertEqual(r, neg)

    def test_offline_alias_resolution_and_formula_expansion(self):
        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
            smi, is_sub = resolve_alias_locally("4-MeOC6H4")
            self.assertTrue(is_sub)
            self.assertEqual(smi, "[*:1]c1ccc(OC)cc1")

            smi_zh, is_sub_zh = resolve_alias_locally("对甲氧基苯基")
            self.assertTrue(is_sub_zh)
            self.assertEqual(smi_zh, "[*:1]c1ccc(OC)cc1")

            mem = SessionMemory()
            rec = mem.set_alias("Ar", "4-MeOC6H4")
            self.assertEqual(expand_formula_with_alias("Ar-Br", rec), "COc1ccc(Br)cc1")
            self.assertEqual(expand_formula_with_alias("Ar-B(OH)2", rec), "COc1ccc(B(O)O)cc1")
            self.assertEqual(expand_formula_with_alias("HO-Ar", rec), "COc1ccc(O)cc1")
            self.assertEqual(expand_formula_with_alias("Ar-H", rec), "COc1ccccc1")

    def test_context_injection_budget_and_safe_stripping(self):
        mem = SessionMemory()
        self.assertEqual(mem.format_context("画苯"), "")

        mem.set_alias("Ar", "4-MeOC6H4")
        p = _make_sample_3step_plan()
        ir = pathway_from_plan(p)
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="reaction", ir_dict=ir.to_dict(), canvas_group_ids=["10"]))
        mem.upsert_entity(EntityRecord(code="1a", name="phenol", smiles="Oc1ccccc1", canvas_ids=["12"], ir_uid="ir-1"))
        mem.upsert_entity(EntityRecord(code="INT-1", name="4-nitrophenol", smiles="O=[N+]([O-])c1ccc(O)cc1", ir_uid="ir-1"))

        # 非修改意图：不注入完整 IR JSON，只带缩写和账本
        ctx_new = mem.format_context("画咖啡因", compact=True)
        self.assertIn("自定义缩写: Ar=4-MeOC6H4", ctx_new)
        self.assertIn("实体账本:", ctx_new)
        self.assertNotIn("最近IR[ir-1", ctx_new)
        self.assertFalse(detect_revision_intent("新画一个乙酸乙酯皂化反应", mem))

        # 修改意图：注入 IR 快照并严格控制在本地紧凑预算内，且不含任何触发分子式开关的词语
        ctx_rev = mem.format_context("把第 2 步加上加热", compact=True)
        self.assertIn("最近IR[ir-1|reaction]", ctx_rev)
        self.assertIn('revision_of="ir-1"', ctx_rev)
        self.assertLessEqual(len(ctx_rev), DEFAULT_CONTEXT_BUDGET_LOCAL)
        for forbidden_word in ("分子式", "化学式", "formula"):
            self.assertNotIn(forbidden_word, ctx_rev.lower())

        # strip_injected_context 必须能安全剥离包含 SMILES 方括号的 [会话记忆]...[/会话记忆]
        wrapped = f"{ctx_rev}\n[ChemDraw 选区: fragment#12] 用户要求：把第 2 步加上加热"
        self.assertEqual(strip_injected_context(wrapped), "把第 2 步加上加热")


class TestIRBackfillAndAgentProtocol(unittest.TestCase):
    def test_ir_revision_of_roundtrip(self):
        p = _make_sample_3step_plan()
        p["revision_of"] = "ir-1"
        rxn_ir = pathway_from_plan(p)
        self.assertEqual(rxn_ir.revision_of, "ir-1")
        self.assertEqual(ReactionPathwayIR.from_dict(rxn_ir.to_dict()).revision_of, "ir-1")

        cp = _make_sample_pd_cycle_plan()
        cp["revision_of"] = "ir-2"
        cyc_ir = cycle_from_plan(cp)
        self.assertEqual(cyc_ir.revision_of, "ir-2")
        self.assertEqual(CatalyticCycleIR.from_dict(cyc_ir.to_dict()).revision_of, "ir-2")

    def test_backfill_reaction_preserves_step_details_and_merges_heat(self):
        mem = SessionMemory()
        base_plan = _make_sample_3step_plan()
        base_ir = pathway_from_plan(base_plan)
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="reaction", ir_dict=base_ir.to_dict(), canvas_group_ids=["50"]))

        # 模拟模型只回传改动处，省略了原有 SMILES、label、收率、第 2 步试剂及原有溶剂/时间
        partial_llm_plan = {
            "revision_of": "ir-1",
            "reaction_steps": [
                {"reactants": [{"name": "phenol"}], "products": [{"name": "4-nitrophenol"}]},
                {
                    "reactants": [{"name": "4-nitrophenol"}],
                    "products": [{"name": "4-aminophenol"}],
                    "conditions_below": ["Δ"],
                },
                {"reactants": [{"name": "4-aminophenol"}], "products": [{"name": "acetaminophen"}]},
            ],
        }
        filled, target = backfill_reaction_plan(partial_llm_plan, mem, "把第 2 步加上加热")
        self.assertIsNotNone(target)
        self.assertEqual(target.uid, "ir-1")
        self.assertEqual(filled["revision_of"], "ir-1")

        steps = filled["reaction_steps"]
        self.assertEqual(steps[0]["reactants"][0]["smiles"], "Oc1ccccc1")
        self.assertEqual(steps[0]["reactants"][0]["label"], "1a")
        self.assertEqual(steps[0]["yield"], "45%")
        self.assertEqual(steps[1]["reagents_above"], ["H2", "10% Pd/C"])
        self.assertEqual(steps[1]["yield"], "92%")
        # 原有 rt 被加热 Δ 替代，同时保留 EtOH 与 4 h
        self.assertEqual(steps[1]["conditions_below"], ["EtOH", "4 h", "Δ"])

        # 显式替换条件时应完全覆盖而非合并
        replace_plan = {
            "reaction_steps": [
                {"reactants": [{"name": "phenol"}], "products": [{"name": "4-nitrophenol"}]},
                {
                    "reactants": [{"name": "4-nitrophenol"}],
                    "products": [{"name": "4-aminophenol"}],
                    "conditions_below": ["DMSO", "100 °C"],
                },
                {"reactants": [{"name": "4-aminophenol"}], "products": [{"name": "acetaminophen"}]},
            ],
        }
        filled2, _ = backfill_reaction_plan(replace_plan, mem, "把第 2 步条件改成 DMSO, 100 °C")
        self.assertEqual(filled2["reaction_steps"][1]["conditions_below"], ["DMSO", "100 °C"])

    def test_backfill_cycle_preserves_branches_and_switches_metal_safely(self):
        mem = SessionMemory()
        base_cyc = cycle_from_plan(_make_sample_pd_cycle_plan())
        # 给第 1 个节点人工设一个非占位符 SMILES，验证金属更换时不会错误沿用旧 SMILES
        base_dict = base_cyc.to_dict()
        base_dict["nodes"][0]["species"]["smiles"] = "[Pd]"
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="cycle", ir_dict=base_dict, canvas_group_ids=["90"]))

        partial_cycle_plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "direction": "ccw",
                "nodes": [
                    {"name": "Ni(0)L2", "placeholder": True},
                    {"name": "Ar-Ni(II)-Br", "placeholder": True},
                    {"name": "Ar-Ni(II)-Ar'", "placeholder": True},
                ],
                "edges": [
                    {"label": "Oxidative addition"},
                    {"label": "Transmetalation"},
                    {"label": "Reductive elimination"},
                ],
            },
        }
        filled, target = backfill_cycle_plan(partial_cycle_plan, mem, "把循环里的 Pd 换成 Ni 并改逆时针")
        self.assertIsNotNone(target)
        self.assertEqual(filled["revision_of"], "ir-1")
        cyc = cycle_from_plan(filled)
        self.assertEqual(cyc.direction, "ccw")
        self.assertEqual(cyc.center_label, "Cross-Coupling")
        self.assertEqual([n.label for n in cyc.nodes], ["I", "II", "III"])
        # 金属切换时绝不能沿用旧 Pd SMILES 或 Pd(II) sublabel
        self.assertEqual(cyc.nodes[0].species.smiles, "")
        self.assertEqual(cyc.nodes[1].sublabel, "")
        # 原有的外切支路与 SMILES 完整回填保留
        self.assertEqual(cyc.edges[0].entering[0].species[0].smiles, "Brc1ccccc1")
        self.assertEqual(cyc.edges[1].entering[0].text, "Ar'-B(OH)2, base")
        self.assertEqual(cyc.edges[2].leaving[0].species[0].name, "biphenyl")

    def test_agent_tool_count_and_compact_budget_preserved(self):
        self.assertEqual(len(agent.TOOLS), 13)
        draw_props = next(t for t in agent.TOOLS if t["name"] == "draw")["input_schema"]["properties"]
        cyc_props = next(t for t in agent.TOOLS if t["name"] == "draw_catalytic_cycle")["input_schema"]["properties"]
        self.assertIn("revision_of", draw_props)
        self.assertIn("revision_of", cyc_props)

        full_tools = agent._tools_openai()
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

        norm = agent.normalize_tool_args("draw", {"revision_of": " #ir-1 ", "compounds": [{"name": "water"}]})
        self.assertEqual(norm["revision_of"], "ir-1")


class TestCDXMLTaggingAndAtomicReplacement(unittest.TestCase):
    def _build_two_block_canvas(self) -> tuple[str, str, list[str], tuple[float, float, float, float]]:
        # 先构造一个带独立旁观分子 + 带标记反应式的画布
        ir1 = pathway_from_plan(_make_sample_3step_plan())
        units, errs = prepare_units(
            [
                type("C", (), {"query": s.name, "display": s.label, "sub": s.sublabel, "smiles": s.smiles, "placeholder": s.placeholder})()
                for st in ir1.steps
                for s in (st.reactants + st.products)
            ],
            RenderOptions(use_pubchem=False),
        )
        # 直接使用 ReactionPathwayScheme 构造完整 CDXML
        from chemchat.compounds import Compound
        u_map = {}
        for st in ir1.steps:
            for sp in st.reactants + st.products:
                k = sp.name.lower()
                if k not in u_map:
                    ul, er = prepare_units(
                        [Compound(query=sp.name, display=sp.label, smiles=sp.smiles, placeholder=sp.placeholder)],
                        RenderOptions(use_pubchem=False),
                    )
                    self.assertFalse(er)
                    u_map[k] = ul[0]
        scheme1 = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    reactants=[u_map[s.name.lower()] for s in st.reactants],
                    products=[u_map[s.name.lower()] for s in st.products],
                    reagents_above=list(st.reagents_above),
                    conditions_below=list(st.conditions_below),
                    yield_text=st.yield_text,
                    arrow_type=st.arrow_type,
                )
                for st in ir1.steps
            ]
        )
        _, rxn1_xml, _ = plan_reaction_layout(scheme1, origin_y=120.0)
        tagged_rxn1 = tag_cdxml_entities(rxn1_xml, ir_uid="ir-1", kind="reaction", entity_codes=["1a", "INT-1", "INT-2", "2a"])

        # 插入到一个已含旁观分子（id="11"）和自定义根属性的文档
        _, rxn_body = extract_xml_header(tagged_rxn1)
        rxn_root = ET.fromstring(rxn_body)
        rxn_grp = rxn_root.find("page/group")
        bystander_doc = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML CreationProgram="ChemDraw" BoundingBox="0 0 800 900" BondLength="14.4" CustomRootAttr="keep_me">\n'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
            '<page id="10" BoundingBox="0 0 800 900" WidthPages="2" HeightPages="2">\n'
            '  <group id="11" BoundingBox="40.00 36.00 100.00 86.00">\n'
            '    <fragment id="12" BoundingBox="50.00 40.00 90.00 70.00">\n'
            '      <n id="13" p="50.00 55.00"/><n id="14" p="64.40 55.00"/><b id="15" B="13" E="14" Order="1"/>\n'
            '    </fragment>\n'
            '    <t id="16" p="70.00 84.00" Justification="Center" WordWrapWidth="80"><s font="3" size="10" face="1">Bystander</s></t>\n'
            '  </group>\n'
            '</page>\n</CDXML>\n'
        )
        doc_hdr, doc_body = extract_xml_header(bystander_doc)
        doc_root = ET.fromstring(doc_body)
        doc_page = doc_root.find("page")
        # 重编号并插入反应式组
        nxt = max_numeric_id(doc_root) + 1
        id_map = {}
        for el in rxn_grp.iter():
            if el.get("id"):
                id_map[el.get("id")] = str(nxt)
                el.set("id", str(nxt))
                nxt += 1
        for el in rxn_grp.iter():
            if el.tag == "b":
                for ep in ("B", "E"):
                    if el.get(ep) in id_map:
                        el.set(ep, id_map[el.get(ep)])
            elif el.tag == "graphic" and el.get("SupersededBy") in id_map:
                el.set("SupersededBy", id_map[el.get("SupersededBy")])
        doc_page.append(rxn_grp)
        full_doc = doc_hdr + ET.tostring(doc_root, encoding="unicode")

        # 构造新版反应式（第 2 步加上 Δ）
        p2 = _make_sample_3step_plan()
        p2["reaction_steps"][1]["conditions_below"] = ["EtOH", "4 h", "Δ"]
        ir2 = pathway_from_plan(p2)
        scheme2 = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    reactants=[u_map[s.name.lower()] for s in st.reactants],
                    products=[u_map[s.name.lower()] for s in st.products],
                    reagents_above=list(st.reagents_above),
                    conditions_below=list(st.conditions_below),
                    yield_text=st.yield_text,
                    arrow_type=st.arrow_type,
                )
                for st in ir2.steps
            ]
        )
        _, rxn2_xml, _ = plan_reaction_layout(scheme2, origin_y=36.0)
        tagged_rxn2 = tag_cdxml_entities(rxn2_xml, ir_uid="ir-1", kind="reaction", entity_codes=["1a", "INT-1", "INT-2", "2a"])
        grp_ids, _, bbox = extract_canvas_ids(full_doc, ir_uid="ir-1")
        return full_doc, tagged_rxn2, grp_ids, bbox

    def test_replace_ir_block_three_tier_matching_and_bystander_zero_displacement(self):
        doc_xml, new_block, grp_ids, bbox = self._build_two_block_canvas()
        _, before_body = extract_xml_header(doc_xml)
        before_root = ET.fromstring(before_body)
        old_max_id = max_numeric_id(before_root)
        bystander_n13_before = next(n for n in before_root.iter("n") if n.get("id") == "13").get("p")

        # Tier 1: ChemChat_Entity <objecttag>
        res_tag = replace_ir_block_in_cdxml(doc_xml, new_block, target_ir_uid="ir-1")
        self.assertTrue(res_tag.replaced)
        self.assertEqual(res_tag.matched_by, "tag")
        hdr, body = extract_xml_header(res_tag.cdxml)
        self.assertIn("<?xml", hdr)
        self.assertIn("<!DOCTYPE CDXML", hdr)
        root = ET.fromstring(body)
        self.assertEqual(root.get("CustomRootAttr"), "keep_me")
        self.assertEqual(next(n for n in root.iter("n") if n.get("id") == "13").get("p"), bystander_n13_before)
        self.assertEqual(len([c for c in root.find("page") if c.tag == "group"]), 2)
        self.assertIn("Δ", "".join(root.itertext()))
        self.assertGreaterEqual(content_bounds(res_tag.cdxml).left, 36.0 - 0.1)
        for gid in res_tag.new_group_ids:
            self.assertGreater(int(gid), old_max_id)

        # Tier 2: 当 ChemChat_Entity 标签被剥离（模拟 Risk B）时回退 group_id 命中
        no_tag_root = ET.fromstring(before_body)
        for parent in no_tag_root.iter():
            for ot in list(parent.findall("objecttag")):
                if ot.get("Name") == ENTITY_TAG_NAME:
                    parent.remove(ot)
        no_tag_doc = hdr + ET.tostring(no_tag_root, encoding="unicode")
        res_gid = replace_ir_block_in_cdxml(no_tag_doc, new_block, target_ir_uid="ir-1", fallback_group_ids=grp_ids)
        self.assertTrue(res_gid.replaced)
        self.assertEqual(res_gid.matched_by, "group_id")

        # Tier 3: 当标签与 group_id 均失效时回退 bbox 命中
        res_bbox = replace_ir_block_in_cdxml(
            no_tag_doc, new_block, target_ir_uid="ir-1", fallback_group_ids=["999999"], fallback_bbox=bbox
        )
        self.assertTrue(res_bbox.replaced)
        self.assertEqual(res_bbox.matched_by, "bbox")

        # 未命中时安全退出
        res_miss = replace_ir_block_in_cdxml(no_tag_doc, new_block, target_ir_uid="ir-99")
        self.assertFalse(res_miss.replaced)
        self.assertEqual(res_miss.matched_by, "none")


class TestEndToEndMultiTurnAndUndoRedo(unittest.TestCase):
    def test_multiturn_reaction_incremental_edit_and_undo_redo_memory_sync(self):
        app = fakecom.FakeApp()
        view = FakeView()
        seen_prompts: list[str] = []

        plans = [
            _make_sample_3step_plan(),
            {
                "revision_of": "ir-1",
                "reaction_steps": [
                    {"reactants": [{"name": "phenol"}], "products": [{"name": "4-nitrophenol"}]},
                    {
                        "reactants": [{"name": "4-nitrophenol"}],
                        "products": [{"name": "4-aminophenol"}],
                        "conditions_below": ["Δ"],
                    },
                    {"reactants": [{"name": "4-aminophenol"}], "products": [{"name": "acetaminophen"}]},
                ],
                "notes": "已为第 2 步加上加热",
            },
        ]

        def fake_plan(req, key, model, log=None, **kw):
            seen_prompts.append(req)
            return {"text": "", "plan": plans.pop(0)}

        out_dir = tempfile.mkdtemp()
        ctrl = PanelController(
            view,
            {"api_key": "sk-test", "out_dir": out_dir},
            runner_factory=lambda cfg, emit: Runner(
                cfg,
                port_factory=lambda: make_fake_port(app),
                plan_fn=fake_plan,
                emit=emit,
                checker=lambda u, x, n: [dict(status="ok") for _ in u],
            ),
            thread_factory=SyncThread,
        )

        # Turn 1: 绘制 3 步反应
        ctrl.submit("画对乙酰氨基酚三步合成路线")
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(len(app.docs[0].groups), 1)
        self.assertEqual(len(ctrl.undo_stack), 1)
        snap1 = ctrl.memory.get_snapshot("ir-1")
        self.assertIsNotNone(snap1)
        self.assertEqual(snap1.ir_dict["steps"][1]["conditions_below"], ["EtOH", "rt", "4 h"])
        self.assertIsNotNone(ctrl.memory.lookup_entity("1a"))

        # Turn 2: 增量修改第 2 步加上加热 -> 原地替换、仍仅 1 个 reaction group
        ctrl.submit("把第 2 步加上加热")
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertIn("[会话记忆]", seen_prompts[1])
        self.assertIn("最近IR[ir-1|reaction]", seen_prompts[1])
        self.assertEqual(len(app.docs[0].groups), 1)
        self.assertIn("Δ", app.docs[0]._export())
        self.assertNotIn(">rt<", app.docs[0]._export())
        self.assertEqual(len(ctrl.undo_stack), 2)
        snap2 = ctrl.memory.get_snapshot("ir-1")
        self.assertEqual(snap2.ir_dict["steps"][1]["conditions_below"], ["EtOH", "4 h", "Δ"])

        # Undo 1 步：画布与记忆同步回退到 Turn 1
        ctrl.undo(1)
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertEqual(len(ctrl.redo_stack), 1)
        self.assertNotIn("Δ", app.docs[0]._export())
        self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["steps"][1]["conditions_below"], ["EtOH", "rt", "4 h"])

        # Redo 1 步：画布与记忆同步恢复到 Turn 2
        ctrl.redo(1)
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 2)
        self.assertEqual(len(ctrl.redo_stack), 0)
        self.assertIn("Δ", app.docs[0]._export())
        self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["steps"][1]["conditions_below"], ["EtOH", "4 h", "Δ"])

        # UndoEntry 仍保持 2 元组向后兼容
        r_obj, s_xml = ctrl.undo_stack[0]
        self.assertEqual(len(ctrl.undo_stack[0]), 2)
        self.assertIsNotNone(r_obj)
        self.assertIsInstance(s_xml, str)

    def test_multiturn_cycle_metal_swap_direction_flip_and_undo(self):
        app = fakecom.FakeApp()
        view = FakeView()
        plans = [
            _make_sample_pd_cycle_plan(),
            {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": {
                    "direction": "ccw",
                    "nodes": [
                        {"name": "Ni(0)L2", "placeholder": True},
                        {"name": "Ar-Ni(II)-Br", "placeholder": True},
                        {"name": "Ar-Ni(II)-Ar'", "placeholder": True},
                    ],
                    "edges": [
                        {"label": "Oxidative addition"},
                        {"label": "Transmetalation"},
                        {"label": "Reductive elimination"},
                    ],
                },
                "notes": "已更换为 Ni 催化并改为逆时针",
            },
        ]

        out_dir = tempfile.mkdtemp()
        ctrl = PanelController(
            view,
            {"api_key": "sk-test", "out_dir": out_dir},
            runner_factory=lambda cfg, emit: Runner(
                cfg,
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, key, model, log=None, **kw: {"text": "", "plan": plans.pop(0)},
                emit=emit,
                checker=lambda u, x, n: [dict(status="ok") for _ in u],
            ),
            thread_factory=SyncThread,
        )

        ctrl.submit("画 Pd 催化的交叉偶联催化循环")
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 1)
        xml1 = app.docs[0]._export()
        self.assertIn("Pd(0)L", xml1)
        self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["direction"], "cw")

        # Turn 2: 即使模型省略 revision_of，也通过意图启发式命中并原地替换
        ctrl.submit("把循环里的 Pd 换成 Ni 并改逆时针")
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 1)
        xml2 = app.docs[0]._export()
        self.assertIn("Ni(0)L", xml2)
        self.assertNotIn("Pd(0)L", xml2)
        # 逆时针主弧形箭头 AngularSize 为正数
        _, body2 = extract_xml_header(xml2)
        root2 = ET.fromstring(body2)
        ang_vals = [float(a.get("AngularSize")) for a in root2.iter("arrow") if a.get("AngularSize")]
        self.assertTrue(any(v > 0 for v in ang_vals))
        self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["direction"], "ccw")

        # Undo 恢复 Pd + cw
        ctrl.undo(1)
        ctrl.pump()
        self.assertIn("Pd(0)L", app.docs[0]._export())
        self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["direction"], "cw")

    def test_pure_alias_declaration_offline_and_failed_run_isolation(self):
        app = fakecom.FakeApp()
        view = FakeView()
        calls = 0

        def fake_plan(req, key, model, log=None, **kw):
            nonlocal calls
            calls += 1
            if "失败测试" in req:
                raise agent.LLMError("模拟模型失败")
            return {
                "text": "",
                "plan": {
                    "reaction_steps": [
                        {
                            "reactants": [{"name": "Ar-Br"}],
                            "products": [{"name": "Ar-H"}],
                            "reagents_above": ["Pd/C", "H2"],
                        }
                    ]
                },
            }

        out_dir = tempfile.mkdtemp()
        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
            ctrl = PanelController(
                view,
                {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "confidential_mode": True, "out_dir": out_dir},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=fake_plan,
                    emit=emit,
                    checker=lambda u, x, n: [dict(status="ok") for _ in u],
                ),
                thread_factory=SyncThread,
            )

            # 1. 纯口头缩写声明：不触发 LLM/Runner、不入 Undo 栈
            self.assertTrue(ctrl.submit("Ar 统一指 4-MeOC6H4"))
            self.assertEqual(calls, 0)
            self.assertEqual(len(ctrl.undo_stack), 0)
            self.assertIn("已记住会话缩写", view.messages[-1][0])
            self.assertEqual(ctrl.memory.get_alias("Ar").smiles, "[*:1]c1ccc(OC)cc1")

            # 2. 失败请求不得污染 memory 或压入 Undo 栈
            ctrl.submit("失败测试")
            ctrl.pump()
            self.assertFalse(ctrl.last_result.ok)
            self.assertEqual(len(ctrl.undo_stack), 0)
            self.assertIsNone(ctrl.memory.get_latest_snapshot())

            # 3. 后续请求在完全断网的保密模式下基于 Ar 缩写自动解析 Ar-Br / Ar-H 并绘制成功
            ctrl.submit("画 Ar-Br 脱溴还原生成 Ar-H")
            ctrl.pump()
            self.assertTrue(ctrl.last_result.ok)
            snap = ctrl.memory.get_latest_snapshot("reaction")
            self.assertIsNotNone(snap)
            self.assertEqual(snap.ir_dict["steps"][0]["reactants"][0]["smiles"], "COc1ccc(Br)cc1")
            self.assertEqual(snap.ir_dict["steps"][0]["products"][0]["smiles"], "COc1ccccc1")


class TestCrossModuleCompatibilityAndOffline(unittest.TestCase):
    def test_style_apply_linter_and_undo_matrix_on_replaced_diagrams(self):
        app = fakecom.FakeApp()
        view = FakeView()
        out_dir = tempfile.mkdtemp()

        # 先验证反应式原地替换后的 CDXML 兼容 RSC 样式 + Linter 零误报 + Undo
        rxn_plans = [
            _make_sample_3step_plan(),
            {
                "revision_of": "ir-1",
                "reaction_steps": [
                    {"reactants": [{"name": "phenol"}], "products": [{"name": "4-nitrophenol"}]},
                    {
                        "reactants": [{"name": "4-nitrophenol"}],
                        "products": [{"name": "4-aminophenol"}],
                        "conditions_below": ["Δ"],
                    },
                    {"reactants": [{"name": "4-aminophenol"}], "products": [{"name": "acetaminophen"}]},
                ],
            },
        ]
        ctrl = PanelController(
            view,
            {"api_key": "sk", "out_dir": out_dir},
            runner_factory=lambda cfg, emit: Runner(
                cfg,
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, key, model, log=None, **kw: {"text": "", "plan": rxn_plans.pop(0)},
                emit=emit,
                checker=lambda u, x, n: [dict(status="ok") for _ in u],
            ),
            thread_factory=SyncThread,
        )
        ctrl.submit("画三步反应")
        ctrl.pump()
        ctrl.submit("把第 2 步加上加热")
        ctrl.pump()

        replaced_rxn_xml = app.docs[0]._export()
        # 1) style_apply 安全处理并完整保留 ChemChat_Entity <objecttag>
        styled_rxn = apply_style_to_cdxml(replaced_rxn_xml, "RSC", scope="all")
        self.assertGreater(styled_rxn.fragments_styled, 0)
        self.assertIn(ENTITY_TAG_NAME, styled_rxn.cdxml)
        # 2) linter 无假阳性误报
        lint_rxn = lint_cdxml(replaced_rxn_xml, scope="all")
        self.assertEqual(lint_rxn.error_count, 0)
        self.assertEqual(lint_rxn.warning_count, 0)
        # 3) Undo/Redo 完整回滚
        ctrl.undo(1)
        ctrl.pump()
        self.assertNotIn("Δ", app.docs[0]._export())

        # 再验证催化循环原地替换后的 CDXML 兼容 RSC 样式 + Linter 零误报
        app2 = fakecom.FakeApp()
        cyc_plans = [
            _make_sample_pd_cycle_plan(),
            {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": {
                    "direction": "ccw",
                    "nodes": [
                        {"name": "Ni(0)L2", "placeholder": True},
                        {"name": "Ar-Ni(II)-Br", "placeholder": True},
                        {"name": "Ar-Ni(II)-Ar'", "placeholder": True},
                    ],
                },
            },
        ]
        ctrl2 = PanelController(
            FakeView(),
            {"api_key": "sk", "out_dir": out_dir},
            runner_factory=lambda cfg, emit: Runner(
                cfg,
                port_factory=lambda: make_fake_port(app2),
                plan_fn=lambda req, key, model, log=None, **kw: {"text": "", "plan": cyc_plans.pop(0)},
                emit=emit,
                checker=lambda u, x, n: [dict(status="ok") for _ in u],
            ),
            thread_factory=SyncThread,
        )
        ctrl2.submit("画 Pd 催化循环")
        ctrl2.pump()
        ctrl2.submit("把循环里的 Pd 换成 Ni 并改逆时针")
        ctrl2.pump()

        replaced_cyc_xml = app2.docs[0]._export()
        styled_cyc = apply_style_to_cdxml(replaced_cyc_xml, "RSC", scope="all")
        self.assertGreater(styled_cyc.fragments_styled, 0)
        self.assertIn(ENTITY_TAG_NAME, styled_cyc.cdxml)
        lint_cyc = lint_cdxml(replaced_cyc_xml, scope="all")
        self.assertEqual(lint_cyc.error_count, 0)
        self.assertEqual(lint_cyc.warning_count, 0)

    def test_file_mode_fallback_and_confidential_local_protocol_regression(self):
        from chemchat.driver.port import NotAvailable

        mem = SessionMemory()
        out_dir = tempfile.mkdtemp()

        def no_port():
            raise NotAvailable("模拟无 COM 环境")

        plans = [
            _make_sample_3step_plan(),
            {
                "revision_of": "ir-1",
                "reaction_steps": [
                    {"reactants": [{"name": "phenol"}], "products": [{"name": "4-nitrophenol"}]},
                    {
                        "reactants": [{"name": "4-nitrophenol"}],
                        "products": [{"name": "4-aminophenol"}],
                        "conditions_below": ["Δ"],
                    },
                    {"reactants": [{"name": "4-aminophenol"}], "products": [{"name": "acetaminophen"}]},
                ],
            },
        ]
        seen_sys: list[str] = []

        def local_chat(msgs, key, model, tools=None):
            seen_sys.append(msgs[0]["content"])
            pl = plans.pop(0)
            return {
                "choices": [{
                    "message": {
                        "content": "<think>本地模型推理</think>",
                        "tool_calls": [{
                            "id": f"call_{len(seen_sys)}",
                            "type": "function",
                            "function": {"name": "draw", "arguments": json.dumps(pl, ensure_ascii=False)},
                        }],
                    }
                }]
            }

        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
            runner = Runner(
                {
                    "api_key": "",
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5-coder",
                    "confidential_mode": True,
                    "out_dir": out_dir,
                },
                port_factory=no_port,
                chat_fn=local_chat,
                open_file_fn=lambda p: True,
                session_memory=mem,
            )
            res1 = runner.run("画对乙酰氨基酚三步合成路线", "")
            self.assertTrue(res1.ok)
            self.assertEqual(res1.mode, "file")
            self.assertTrue(os.path.exists(res1.file))
            self.assertIn(ENTITY_TAG_NAME, pathlib.Path(res1.file).read_text(encoding="utf-8"))

            res2 = runner.run("把第 2 步加上加热", "")
            self.assertTrue(res2.ok)
            self.assertEqual(res2.mode, "file")
            self.assertTrue(any("无法原地替换原画布" in w for w in res2.warnings))
            self.assertIn("Δ", pathlib.Path(res2.file).read_text(encoding="utf-8"))
            self.assertTrue(all(s.startswith(agent.LOCAL_SYSTEM) for s in seen_sys))


if __name__ == "__main__":
    unittest.main()

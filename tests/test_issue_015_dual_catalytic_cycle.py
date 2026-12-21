"""ISSUE-015 催化循环 v2（双循环协同与复杂拓扑）专项单元测试。

覆盖：
  1. TestDualCycleIR：OffCycleBranchIR / CycleEdgeIR / CycleBridgeIR / CatalyticCycleIR 校验、
     别名规范化、向下兼容与 agent.normalize_tool_args 容错及工具预算守卫；
  2. TestDualCycleLayoutAndGeometry：Photoredox/Ni 双循环、环外静息态/失活分支、双层中心标签、
     沿弧步名、Trim Angle 零刺入、多桥分离、shared_node 2D 公共中间体 1:1 匹配及 2 节点子环角跨度；
  3. TestCycleRichTextAndPrimitives：化学式下标、光量子 hν Times New Roman 斜体、激发态/电荷/自由基
     上标与占位符防误加粗；
  4. TestCrossModuleGuardrailsAndFileMode：apply_style_to_cdxml（ACS 1996/RSC/Wiley/Nature）、
     lint_cdxml 零误报、SessionMemory 多轮 revision_of 回填与压缩预算、PanelController 20 步
     Undo/Redo 原子回滚，以及离线 file-mode 降级回归。
"""
from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import CJK_FONT_ID, CJK_FONT_NAME, GREEK_FONT_ID, GREEK_FONT_NAME
from chemchat.cdxml_read import content_bounds
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    OffCycleBranchSpec,
    _cycle_rich_runs,
    _rect_clears_polylines,
    _segment_clears_polylines,
    _text_rect,
    plan_catalytic_cycle,
)
from chemchat.driver.port import NotAvailable
from chemchat.filemode import write_cycle_file_mode
from chemchat.ir import (
    CatalyticCycleIR,
    CycleBridgeIR,
    CycleEdgeIR,
    IRValidationError,
    OffCycleBranchIR,
    cycle_from_plan,
)
from chemchat.linter import lint_cdxml
from chemchat.memory import (
    DEFAULT_CONTEXT_BUDGET_LOCAL,
    ENTITY_TAG_NAME,
    IRSnapshot,
    SessionMemory,
    backfill_cycle_plan,
    detect_revision_intent,
)
from chemchat.model import Mol2D, Rect
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.richtext import FACE_BOLD, FACE_FORMULA, FACE_ITALIC, FACE_PLAIN, FACE_SUPERSCRIPT
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import MAX_UNDO, PanelController

from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, assert_valid_layout_cdxml, chain, make_fake_port


def _struct_unit(n_carbons: int, name: str, smiles: str = "CC") -> Unit:
    return Unit(mol=chain(n_carbons, name), smiles=smiles, source="test", is_placeholder=False, query=name)


def _ph_unit(name: str) -> Unit:
    return Unit(mol=Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _rects_overlap(a: Rect, b: Rect, pad: float = 0.0) -> bool:
    return not (
        a.right + pad <= b.left
        or b.right + pad <= a.left
        or a.bottom + pad <= b.top
        or b.bottom + pad <= a.top
    )


def _sample_arc_points(arrow_el: ET.Element, steps: int = 16) -> list[tuple[float, float]]:
    cx, cy = (float(v) for v in arrow_el.get("Center3D", "0 0 0").split()[:2])
    tx, ty = (float(v) for v in arrow_el.get("Tail3D", "0 0 0").split()[:2])
    r = math.hypot(tx - cx, ty - cy)
    start_ang = math.atan2(ty - cy, tx - cx)
    sweep_rad = -math.radians(float(arrow_el.get("AngularSize", "0")))
    return [
        (
            cx + r * math.cos(start_ang + sweep_rad * (k / steps)),
            cy + r * math.sin(start_ang + sweep_rad * (k / steps)),
        )
        for k in range(steps + 1)
    ]


def _sample_arrow_points(arrow_el: ET.Element, steps: int = 16) -> list[tuple[float, float]]:
    if arrow_el.get("AngularSize"):
        return _sample_arc_points(arrow_el, steps=steps)
    tx, ty = (float(v) for v in arrow_el.get("Tail3D", "0 0 0").split()[:2])
    hx, hy = (float(v) for v in arrow_el.get("Head3D", "0 0 0").split()[:2])
    return [
        (tx + (hx - tx) * (k / steps), ty + (hy - ty) * (k / steps))
        for k in range(steps + 1)
    ]


def _min_dist_point_to_rect(px: float, py: float, r: Rect) -> float:
    dx = max(r.left - px, 0.0, px - r.right)
    dy = max(r.top - py, 0.0, py - r.bottom)
    return math.hypot(dx, dy)


def _photoredox_ni_dual_plan(
    *,
    right_dir: str = "cw",
    bridge_label: str = "SET",
    title: str = "Photoredox/Ni Dual Catalysis",
    extra_resting: bool = False,
) -> dict:
    ni_off = [
        {
            "at_node": "Ar-Ni(II)-Br",
            "kind": "resting",
            "label": "Ni(II) dimer",
            "reagents": ["L"],
        },
        {
            "at_node": "III",
            "kind": "deactivation",
            "label": "Ni black",
            "sublabel": "inactive",
        },
    ]
    if extra_resting:
        ni_off.append(
            {
                "at_node": 0,
                "kind": "resting_state",
                "label": "Ni(0)L3",
                "side": "left",
            }
        )
    return {
        "action": "draw_catalytic_cycle",
        "draw_catalytic_cycle": {
            "title": title,
            "cycles": [
                {
                    "id": "photoredox",
                    "direction": "cw",
                    "center_label": "Photoredox",
                    "center_sublabel": "[Ir(ppy)2(dtbbpy)]+",
                    "nodes": [
                        {"name": "Ir(III)", "placeholder": True},
                        {"name": "*Ir(III)", "placeholder": True},
                        {"name": "Ir(II)", "placeholder": True},
                    ],
                    "edges": [
                        {"step_name": "Excitation", "reagents": ["hν"]},
                        {"step_name": "SET", "reagents": ["R-BF3K"], "leaving": [{"text": "R•"}]},
                        {"step_name": "Reduction"},
                    ],
                },
                {
                    "id": "nickel",
                    "direction": right_dir,
                    "center_label": "Ni Cycle",
                    "center_sublabel": "Ni(0)/Ni(II)",
                    "nodes": [
                        {"name": "Ni(0)L2", "label": "I", "placeholder": True},
                        {"name": "Ar-Ni(II)-Br", "label": "II", "placeholder": True},
                        {"name": "Ar-Ni(III)(R)-Br", "label": "III", "placeholder": True},
                        {"name": "Ni(I)-Br", "label": "IV", "placeholder": True},
                    ],
                    "edges": [
                        {
                            "step_name": "OA",
                            "entering": [{"name": "bromobenzene", "smiles": "Brc1ccccc1"}],
                        },
                        {"step_name": "MI", "entering": [{"text": "R•"}]},
                        {
                            "step_name": "RE",
                            "leaving": [{"name": "toluene", "smiles": "Cc1ccccc1"}],
                        },
                        {"step_name": "β-HE"},
                    ],
                    "off_cycle": ni_off,
                },
            ],
            "bridges": [
                {
                    "kind": "set",
                    "from_cycle": "photoredox",
                    "from_node": 1,
                    "to_cycle": "nickel",
                    "to_node": 3,
                    "label": bridge_label,
                    "reagents": ["e-"],
                },
                {
                    "kind": "set",
                    "from_cycle": "nickel",
                    "from_node": 0,
                    "to_cycle": "photoredox",
                    "to_node": 0,
                    "label": "SET",
                },
            ],
        },
        "notes": "Photoredox/Ni 双循环",
    }


def _photoredox_ni_dual_scheme() -> CatalyticCycleScheme:
    from chemchat.cycle import CycleSubLoopSpec

    return CatalyticCycleScheme(
        title="Photoredox/Ni Dual Catalysis",
        cycles=[
            CycleSubLoopSpec(
                id="photoredox",
                direction="cw",
                center_label="Photoredox",
                center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                nodes=[
                    CycleNodeSpec(_ph_unit("Ir(III)")),
                    CycleNodeSpec(_ph_unit("*Ir(III)")),
                    CycleNodeSpec(_ph_unit("Ir(II)")),
                ],
                edges=[
                    CycleEdgeSpec(label="Excitation", reagents=["hν"]),
                    CycleEdgeSpec(label="SET", leaving=[CycleBranchSpec("out", text="R•")]),
                    CycleEdgeSpec(label="Oxidation"),
                ],
            ),
            CycleSubLoopSpec(
                id="nickel",
                direction="cw",
                center_label="Ni Cycle",
                center_sublabel="Ni(0)/Ni(II)",
                nodes=[
                    CycleNodeSpec(_ph_unit("Ni(0)L2"), outer_label="I"),
                    CycleNodeSpec(_ph_unit("Ar-Ni(II)-Br"), outer_label="II"),
                    CycleNodeSpec(_ph_unit("Ar-Ni(III)(R)-Br"), outer_label="III"),
                    CycleNodeSpec(_ph_unit("Ni(I)-Br"), outer_label="IV"),
                ],
                edges=[
                    CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", [_struct_unit(4, "Ar-Br", "Brc1ccccc1")])]),
                    CycleEdgeSpec(label="MI", entering=[CycleBranchSpec("in", text="R•")]),
                    CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", [_struct_unit(5, "Ar-R", "c1ccccc1C")])]),
                    CycleEdgeSpec(label="β-HE"),
                ],
                off_cycle=[
                    OffCycleBranchSpec(
                        node_index=1,
                        label="Resting state",
                        sublabel="Ni(II) dimer",
                        arrow_type="equilibrium",
                        reagents=["L"],
                        kind="resting",
                    ),
                    OffCycleBranchSpec(
                        node_index=2,
                        label="Deactivation",
                        sublabel="Ni black",
                        arrow_type="single",
                        kind="deactivation",
                    ),
                ],
            ),
        ],
        bridges=[
            CycleBridgeSpec(
                kind="transfer",
                from_cycle=0,
                from_node=1,
                to_cycle=1,
                to_node=3,
                label="SET",
                reagents=["e-"],
            ),
            CycleBridgeSpec(
                kind="transfer",
                from_cycle=1,
                from_node=0,
                to_cycle=0,
                to_node=0,
                label="SET",
            ),
        ],
    )


class TestDualCycleIR(unittest.TestCase):
    def test_off_cycle_branch_ir_aliases_defaults_inline_and_errors(self):
        # 1. at_node（数字与节点名解析）+ kind 默认箭头类型
        oc_deact = OffCycleBranchIR.from_dict({"at_node": 1, "kind": "deactivation", "label": "Ni black"})
        self.assertEqual(oc_deact.node_index, 1)
        self.assertEqual(oc_deact.kind, "deactivation")
        self.assertEqual(oc_deact.arrow_type, "single")

        oc_rest = OffCycleBranchIR.from_dict({"node_index": "2", "kind": "resting_state", "label": "Dimer"})
        self.assertEqual(oc_rest.node_index, 2)
        self.assertEqual(oc_rest.kind, "resting")
        self.assertEqual(oc_rest.arrow_type, "equilibrium")

        # 2. 节点内联 off_cycle 自动收集 + at_node 节点名解析
        ir = CatalyticCycleIR.from_dict(
            {
                "nodes": [
                    {"name": "Pd(0)L2", "label": "I", "placeholder": True},
                    {
                        "name": "Ar-Pd(II)-Br",
                        "label": "II",
                        "placeholder": True,
                        "off_cycle": {"kind": "resting", "label": "Pd(II) dimer"},
                    },
                    {"name": "Ar-Pd(II)-Ar'", "label": "III", "placeholder": True},
                ],
                "off_cycle": [
                    {"at_node": "Pd(0)L2", "kind": "deactivation", "label": "Pd black"},
                ],
            }
        )
        self.assertEqual(len(ir.off_cycle), 2)
        self.assertEqual(ir.off_cycle[0].node_index, 1)
        self.assertEqual(ir.off_cycle[0].arrow_type, "equilibrium")
        self.assertEqual(ir.off_cycle[1].node_index, 0)
        self.assertEqual(ir.off_cycle[1].arrow_type, "single")

        # 3. 空 species 且空 label 抛 IRValidationError
        with self.assertRaises(IRValidationError):
            OffCycleBranchIR.from_dict({"node_index": 0, "kind": "resting"})
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict(
                {
                    "nodes": ["Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-R"],
                    "off_cycle": [{"at_node": "MissingNode", "label": "X"}],
                }
            )

    def test_cycle_edge_ir_step_name_alias(self):
        e1 = CycleEdgeIR.from_dict({"step_name": "OA", "reagents": ["hν"]})
        self.assertEqual(e1.label, "OA")
        self.assertEqual(e1.reagents, ["hν"])
        e2 = CycleEdgeIR.from_dict({"step": "RE"})
        self.assertEqual(e2.label, "RE")

    def test_cycle_bridge_ir_normalization_and_endpoint_conflict(self):
        expected_map = {
            "set": ("transfer", "SET"),
            "transmetallation": ("transfer", "Transmetallation"),
            "hat": ("transfer", "HAT"),
            "ent": ("transfer", "EnT"),
            "shared_intermediate": ("shared_node", ""),
            "common_intermediate": ("shared_node", ""),
        }
        for raw_kind, (norm_kind, norm_lbl) in expected_map.items():
            br = CycleBridgeIR.from_dict({"kind": raw_kind, "from_cycle": 0, "to_cycle": 1})
            self.assertEqual(br.kind, norm_kind)
            self.assertEqual(br.label, norm_lbl)

        with self.assertRaises(IRValidationError):
            CycleBridgeIR.from_dict({"from_cycle": 0, "to_cycle": 1, "from_node": 0, "from_edge": 1})
        with self.assertRaises(IRValidationError):
            CycleBridgeIR.from_dict({"from_cycle": 0, "to_cycle": 1, "to_node": 1, "to_edge": 0})

    def test_catalytic_cycle_ir_topology_rules_and_backward_compat(self):
        # 单环 <3 报错
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict({"nodes": ["Pd(0)L2", "Ar-Pd(II)-Br"]})

        # 单子环 len(cycles)==1 自动提升并要求 >=3 节点
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict({"cycles": [{"id": "only", "nodes": ["A", "B"]}]})
        promoted = CatalyticCycleIR.from_dict(
            {
                "cycles": [
                    {
                        "id": "only",
                        "direction": "逆时针",
                        "center_label": "Suzuki",
                        "center_sublabel": "Pd(0)/Pd(II)",
                        "nodes": ["Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-R"],
                    }
                ]
            }
        )
        self.assertFalse(promoted.is_dual)
        self.assertEqual(promoted.cycles, [])
        self.assertEqual(len(promoted.nodes), 3)
        self.assertEqual(promoted.direction, "ccw")
        self.assertEqual(promoted.center_label, "Suzuki")
        self.assertEqual(promoted.center_sublabel, "Pd(0)/Pd(II)")

        # 双循环 len(cycles)==2 允许 2 节点子环
        dual_2n = CatalyticCycleIR.from_dict(
            {
                "cycles": [
                    {"id": "pc", "nodes": ["Ir(III)", "*Ir(III)"]},
                    {"id": "ni", "nodes": ["Ni(0)", "Ar-Ni(II)-Br"]},
                ],
                "bridges": [
                    {"kind": "set", "from_cycle": "pc", "from_node": "*Ir(III)", "to_cycle": "ni", "to_node": "Ni(0)"}
                ],
            }
        )
        self.assertTrue(dual_2n.is_dual)
        self.assertEqual(dual_2n.bridges[0].from_cycle, 0)
        self.assertEqual(dual_2n.bridges[0].from_node, 1)
        self.assertEqual(dual_2n.bridges[0].to_cycle, 1)
        self.assertEqual(dual_2n.bridges[0].to_node, 0)
        self.assertEqual(dual_2n.bridges[0].label, "SET")

        # len(cycles) > 2 报错
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict(
                {
                    "cycles": [
                        {"nodes": ["A", "B"]},
                        {"nodes": ["C", "D"]},
                        {"nodes": ["E", "F"]},
                    ]
                }
            )

        # 同环自桥报错
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict(
                {
                    "cycles": [
                        {"id": "pc", "nodes": ["Ir(III)", "*Ir(III)"]},
                        {"id": "ni", "nodes": ["Ni(0)", "Ni(II)"]},
                    ],
                    "bridges": [{"kind": "set", "from_cycle": "pc", "to_cycle": "pc"}],
                }
            )

        # 单环传 bridges 报错
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict(
                {
                    "nodes": ["A", "B", "C"],
                    "bridges": [{"kind": "set", "from_cycle": 0, "to_cycle": 1}],
                }
            )

        # 单环无新字段时 to_dict() 与旧版结构完全兼容
        legacy_ir = CatalyticCycleIR.from_dict(
            {
                "direction": "cw",
                "center_label": "Suzuki Cycle",
                "nodes": ["Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-R"],
            }
        )
        legacy_dict = legacy_ir.to_dict()
        self.assertEqual(set(legacy_dict.keys()), {"nodes", "edges", "direction", "center_label"})
        for forbidden_k in ("cycles", "bridges", "off_cycle", "center_sublabel"):
            self.assertNotIn(forbidden_k, legacy_dict)

    def test_agent_normalize_tool_args_and_budget_guardrails(self):
        norm = agent.normalize_tool_args(
            "draw_catalytic_cycle",
            {
                "nodes": json.dumps({"name": "Pd(0)L2", "placeholder": True}),
                "edges": '{"step_name": "OA"}',
                "off_cycle": '{"node_index": 0, "kind": "deactivation", "label": "Pd black"}',
                "cycles": json.dumps(
                    {
                        "id": "pc",
                        "nodes": json.dumps({"name": "Ir(III)", "placeholder": True}),
                        "edges": '{"step_name": "Excitation"}',
                        "off_cycle": '{"node_index": 0, "label": "Quenched"}',
                    }
                ),
                "bridges": json.dumps(
                    {
                        "kind": "set",
                        "from_cycle": 0,
                        "to_cycle": 1,
                        "reagents": "e-",
                        "species": '{"name": "R•", "placeholder": true}',
                    }
                ),
                "revision_of": " #ir-2 ",
            },
        )
        self.assertIsInstance(norm["nodes"], list)
        self.assertIsInstance(norm["edges"], list)
        self.assertIsInstance(norm["off_cycle"], list)
        self.assertIsInstance(norm["cycles"], list)
        self.assertIsInstance(norm["cycles"][0]["nodes"], list)
        self.assertIsInstance(norm["cycles"][0]["edges"], list)
        self.assertIsInstance(norm["cycles"][0]["off_cycle"], list)
        self.assertIsInstance(norm["bridges"], list)
        self.assertEqual(norm["bridges"][0]["reagents"], ["e-"])
        self.assertIsInstance(norm["bridges"][0]["species"], list)
        self.assertEqual(norm["revision_of"], "ir-2")

        # 工具数量与本地紧凑协议预算守卫
        self.assertEqual(len(agent.TOOLS), 13)
        self.assertLessEqual(len(agent.TOOLS), 15)
        full_chars = len(agent.SYSTEM) + len(json.dumps(agent._tools_openai(compact=False), ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(agent._tools_openai(compact=True), ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


class TestDualCycleLayoutAndGeometry(unittest.TestCase):
    def test_photoredox_ni_dual_cycle_geometry_invariants(self):
        scheme = _photoredox_ni_dual_scheme()
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)

        # 1. 双循环外框严格零重叠
        self.assertEqual(len(res.cycle_bounds), 2)
        self.assertLess(res.cycle_bounds[0].right, res.cycle_bounds[1].left)

        # 2. 单顶层 <group> 含 ChemChat_Mech=cycle_block，左缘 >= 36.0，超宽自动扩展 WidthPages
        pages = root.findall("page")
        self.assertEqual(len(pages), 1)
        top_groups = [c for c in pages[0] if c.tag == "group"]
        self.assertEqual(len(top_groups), 1)
        self.assertTrue(
            any(
                ot.get("Name") == "ChemChat_Mech" and ot.get("Value") == "cycle_block"
                for ot in top_groups[0].findall("objecttag")
            )
        )
        self.assertGreaterEqual(res.rect.left, 36.0 - 1e-6)
        self.assertLessEqual(res.rect.right, 540.0 - 36.0 + 0.5)
        bounds = content_bounds(body)
        self.assertIsNotNone(bounds)
        self.assertGreaterEqual(bounds.left, 36.0 - 0.5)
        self.assertEqual(int(pages[0].get("WidthPages") or "1"), 1)
        self.assertEqual(int(pages[0].get("HeightPages") or "1"), 1)

        # 极端窄页（page_w=320，所需缩放 < 0.58）不强行缩糊，自动扩展 WidthPages >= 2
        res_narrow = plan_catalytic_cycle(scheme, page_w=320.0, style="ACS 1996")
        root_narrow = ET.fromstring(extract_xml_header(res_narrow.cdxml)[1])
        self.assertGreaterEqual(int(root_narrow.find("page").get("WidthPages") or "1"), 2)
        self.assertEqual(res_narrow.fit_scale, 1.0)

        # 3. 双层中心标签 center_label + center_sublabel 渲染且不与节点碰撞
        text_rects: dict[str, list[Rect]] = {}
        for t in root.findall(".//t"):
            txt = "".join(t.itertext()).strip()
            if not txt:
                continue
            px, py = (float(v) for v in t.get("p", "0 0").split()[:2])
            fs = max((float(s.get("size") or "10") for s in t.findall("s")), default=10.0)
            just = t.get("Justification", "Center")
            text_rects.setdefault(txt, []).append(_text_rect(px, py, txt, fs, just))

        for lbl in ("Photoredox", "[Ir(ppy)2(dtbbpy)]+", "Ni Cycle", "Ni(0)/Ni(II)"):
            self.assertIn(lbl, text_rects, f"缺少中心标签 {lbl!r}")
            for tr in text_rects[lbl]:
                for nb in res.node_boxes:
                    self.assertFalse(_rects_overlap(tr, nb, pad=2.0), f"中心标签 {lbl!r} 与节点重叠")

        # 4. 节点级 Trim Angle 零刺入所有子环节点包围盒
        main_arcs = []
        for arr in root.findall(".//arrow"):
            if not arr.get("AngularSize"):
                continue
            acx, acy = (float(v) for v in arr.get("Center3D", "0 0 0").split()[:2])
            tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
            ar = math.hypot(tx - acx, ty - acy)
            for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii):
                if math.hypot(acx - lcx, acy - lcy) < 0.5 and abs(ar - lcr) < 3.0:
                    main_arcs.append(arr)
                    break
        self.assertEqual(len(main_arcs), 7)
        trim_check_pad = 3.0 * res.fit_scale
        for arr in main_arcs:
            for px, py in _sample_arc_points(arr):
                for nb in res.node_boxes:
                    inside = (
                        (nb.left - trim_check_pad) <= px <= (nb.right + trim_check_pad)
                        and (nb.top - trim_check_pad) <= py <= (nb.bottom + trim_check_pad)
                    )
                    self.assertFalse(inside, f"主环弧形箭头点 ({px:.1f}, {py:.1f}) 刺入节点框 {nb}")

        # 5. 多条桥接箭头自动分离零重叠，且起止点距节点包围盒留有清晰安全净空
        self.assertEqual(len(res.bridge_boxes), 2)
        self.assertFalse(_rects_overlap(res.bridge_boxes[0], res.bridge_boxes[1], pad=1.0))
        ch_mid = 0.5 * (res.cycle_bounds[0].right + res.cycle_bounds[1].left)
        bridge_arrows = []
        for arr in root.findall(".//arrow"):
            tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
            hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
            if min(tx, hx) <= ch_mid <= max(tx, hx) and abs(hx - tx) > 30.0 * res.fit_scale:
                if arr not in main_arcs:
                    bridge_arrows.append(arr)
        self.assertEqual(len(bridge_arrows), 2)
        pts0 = _sample_arrow_points(bridge_arrows[0], steps=20)
        pts1 = _sample_arrow_points(bridge_arrows[1], steps=20)
        min_bridge_sep = min(math.hypot(p0[0] - p1[0], p0[1] - p1[1]) for p0 in pts0 for p1 in pts1)
        self.assertGreater(min_bridge_sep, 6.0, f"双桥接箭头间距过近: {min_bridge_sep:.2f}")
        min_ep_clear = 6.0 * res.fit_scale
        for arr in bridge_arrows:
            tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
            hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
            for nb in res.node_boxes:
                self.assertGreaterEqual(_min_dist_point_to_rect(tx, ty, nb), min_ep_clear)
                self.assertGreaterEqual(_min_dist_point_to_rect(hx, hy, nb), min_ep_clear)

        # 6. off_cycle 分支避开桥接扇区、不与主环节点/外标签/进出支路重叠、off_cycle_boxes 非空
        self.assertEqual(len(res.off_cycle_boxes), 2)
        for oc_box in res.off_cycle_boxes:
            for nb in res.node_boxes:
                self.assertFalse(_rects_overlap(oc_box, nb, pad=2.0), f"off_cycle {oc_box} 与节点 {nb} 重叠")
            for b_box in res.bridge_boxes:
                self.assertFalse(_rects_overlap(oc_box, b_box, pad=2.0), f"off_cycle {oc_box} 与桥接 {b_box} 重叠")
            for lbl in ("I", "II", "III", "IV", "R•"):
                for tr in text_rects.get(lbl, []):
                    self.assertFalse(_rects_overlap(oc_box, tr, pad=2.0), f"off_cycle {oc_box} 与 {lbl!r} ({tr}) 重叠")
            for frag in root.findall(".//fragment"):
                fx0, fy0, fx1, fy1 = (float(v) for v in frag.get("BoundingBox", "0 0 0 0").split()[:4])
                fbox = Rect(fx0, fy0, fx1, fy1)
                self.assertFalse(_rects_overlap(oc_box, fbox, pad=2.0), f"off_cycle {oc_box} 与 2D 支路 {fbox} 重叠")
        self.assertFalse(_rects_overlap(res.off_cycle_boxes[0], res.off_cycle_boxes[1], pad=2.0))

        # 挂载在面向桥接通道的节点 (右环 node_index=3) 上时，off_cycle 严格在主环外部且与桥接及所有环节点零重叠
        scheme_facing = _photoredox_ni_dual_scheme()
        scheme_facing.cycles[1].off_cycle.append(
            OffCycleBranchSpec(node_index=3, label="Ni(I) dimer", kind="resting")
        )
        res_facing = plan_catalytic_cycle(scheme_facing, page_w=540.0, style="ACS 1996")
        self.assertEqual(len(res_facing.off_cycle_boxes), 3)
        facing_oc = res_facing.off_cycle_boxes[2]
        for b_box in res_facing.bridge_boxes:
            self.assertFalse(_rects_overlap(facing_oc, b_box, pad=2.0))
        for nb in res_facing.node_boxes:
            self.assertFalse(_rects_overlap(facing_oc, nb, pad=2.0))
        ni_cx, ni_cy = res_facing.cycle_centers[1]
        ni_r = res_facing.cycle_radii[1]
        for px in (facing_oc.left, facing_oc.right):
            for py in (facing_oc.top, facing_oc.bottom):
                self.assertGreater(math.hypot(px - ni_cx, py - ni_cy), ni_r, "off_cycle 角点落入主环内部")

    def test_shared_node_dual_cycle_with_2d_fragment_and_1to1_units(self):
        from chemchat.cycle import CycleSubLoopSpec

        shared_u = _struct_unit(4, "Ar-Pd(II)-R", "c1ccccc1CC")
        scheme = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="left",
                    direction="cw",
                    center_label="Cycle A",
                    nodes=[CycleNodeSpec(_ph_unit("Cat-A1")), CycleNodeSpec(_ph_unit("Cat-A2"))],
                    edges=[CycleEdgeSpec(label="Step A1"), CycleEdgeSpec(label="Step A2")],
                ),
                CycleSubLoopSpec(
                    id="right",
                    direction="cw",
                    center_label="Cycle B",
                    nodes=[CycleNodeSpec(_ph_unit("Cat-B1")), CycleNodeSpec(_ph_unit("Cat-B2"))],
                    edges=[CycleEdgeSpec(label="Step B1"), CycleEdgeSpec(label="Step B2")],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="shared_node",
                    from_cycle=0,
                    from_node=0,
                    to_cycle=1,
                    to_node=0,
                    label="Shared Int.",
                    units=[shared_u],
                )
            ],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)

        frags = root.findall(".//fragment")
        self.assertEqual(len(frags), len(res.drawn_units))
        self.assertEqual(len(frags), 1)

        fx0, fy0, fx1, fy1 = (float(v) for v in frags[0].get("BoundingBox").split()[:4])
        fbox = Rect(fx0, fy0, fx1, fy1)
        self.assertGreater(fbox.cx, res.cycle_centers[0][0])
        self.assertLess(fbox.cx, res.cycle_centers[1][0])
        self.assertGreater(fbox.left, res.cycle_bounds[0].right)
        self.assertLess(fbox.right, res.cycle_bounds[1].left)

        # 左右桥接直箭头零刺入公共中间体与节点包围盒
        straight_arrows = [arr for arr in root.findall(".//arrow") if not arr.get("AngularSize")]
        self.assertEqual(len(straight_arrows), 2)
        for arr in straight_arrows:
            for px, py in _sample_arrow_points(arr, steps=16):
                inside_shared = (fbox.left - 3.0) <= px <= (fbox.right + 3.0) and (fbox.top - 3.0) <= py <= (fbox.bottom + 3.0)
                self.assertFalse(inside_shared, f"桥接箭头采样点 ({px:.1f}, {py:.1f}) 刺入公共中间体 {fbox}")
                for nb in res.node_boxes:
                    inside_node = (nb.left - 3.0) <= px <= (nb.right + 3.0) and (nb.top - 3.0) <= py <= (nb.bottom + 3.0)
                    self.assertFalse(inside_node, f"桥接箭头刺入节点 {nb}")

    def test_two_node_subloop_angular_size_in_valid_range(self):
        from chemchat.cycle import CycleSubLoopSpec

        scheme = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="c1",
                    direction="cw",
                    nodes=[CycleNodeSpec(_ph_unit("Ir(III)")), CycleNodeSpec(_ph_unit("*Ir(III)"))],
                    edges=[CycleEdgeSpec(label="hν"), CycleEdgeSpec(label="SET")],
                ),
                CycleSubLoopSpec(
                    id="c2",
                    direction="ccw",
                    nodes=[CycleNodeSpec(_ph_unit("Ni(0)")), CycleNodeSpec(_ph_unit("Ni(II)"))],
                    edges=[CycleEdgeSpec(label="OA"), CycleEdgeSpec(label="RE")],
                ),
            ],
            bridges=[CycleBridgeSpec(kind="transfer", from_cycle=0, to_cycle=1, label="SET")],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        arc_arrows = [arr for arr in root.findall(".//arrow") if arr.get("AngularSize")]
        self.assertEqual(len(arc_arrows), 4)
        for arr in arc_arrows:
            ang = float(arr.get("AngularSize"))
            self.assertGreater(abs(ang), 0.0)
            self.assertLess(abs(ang), 180.0)
            pts = _sample_arc_points(arr)
            hx, hy = (float(v) for v in arr.get("Head3D").split()[:2])
            self.assertLess(math.hypot(pts[-1][0] - hx, pts[-1][1] - hy), 0.5)

    def test_same_height_dual_bridges_bow_apart_with_zero_overlap(self):
        from chemchat.cycle import CycleSubLoopSpec

        scheme = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="left",
                    direction="cw",
                    center_label="Photoredox",
                    nodes=[CycleNodeSpec(_ph_unit(f"A{i}")) for i in range(4)],
                    edges=[CycleEdgeSpec(label=f"E{i}") for i in range(4)],
                ),
                CycleSubLoopSpec(
                    id="right",
                    direction="cw",
                    center_label="Ni Cycle",
                    nodes=[CycleNodeSpec(_ph_unit(f"B{i}")) for i in range(4)],
                    edges=[CycleEdgeSpec(label=f"F{i}") for i in range(4)],
                ),
            ],
            bridges=[
                CycleBridgeSpec(kind="transfer", from_cycle=0, from_node=1, to_cycle=1, to_node=3, label="SET 1"),
                CycleBridgeSpec(kind="transfer", from_cycle=1, from_node=3, to_cycle=0, to_node=1, label="SET 2"),
            ],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        self.assertEqual(len(res.bridge_boxes), 2)
        self.assertFalse(_rects_overlap(res.bridge_boxes[0], res.bridge_boxes[1], pad=1.0))

        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        bowed = [
            arr
            for arr in root.findall(".//arrow")
            if arr.get("AngularSize")
            and abs(float(arr.get("Head3D").split()[0]) - float(arr.get("Tail3D").split()[0])) > 30.0
            and all(math.hypot(float(arr.get("Center3D").split()[0]) - lcx, float(arr.get("Center3D").split()[1]) - lcy) > 5.0 for lcx, lcy in res.cycle_centers)
        ]
        self.assertEqual(len(bowed), 2)
        pts0 = _sample_arc_points(bowed[0], steps=20)
        pts1 = _sample_arc_points(bowed[1], steps=20)
        min_sep = min(math.hypot(p0[0] - p1[0], p0[1] - p1[1]) for p0 in pts0 for p1 in pts1)
        self.assertGreater(min_sep, 10.0)
        for arr in bowed:
            tx, ty = (float(v) for v in arr.get("Tail3D").split()[:2])
            hx, hy = (float(v) for v in arr.get("Head3D").split()[:2])
            for nb in res.node_boxes:
                self.assertGreaterEqual(_min_dist_point_to_rect(tx, ty, nb), 6.0)
                self.assertGreaterEqual(_min_dist_point_to_rect(hx, hy, nb), 6.0)

    def test_dual_bridges_outer_placement_and_zero_text_overlap(self):
        """Defect-01 回归：双桥接上桥带 SET+e-、下桥带 SET 时，上桥全置上方外侧、下桥全置下方外侧，零重叠。"""
        # 场景 A：相近反向双桥（上桥带 label='SET-up' + reagents=['e-']，下桥带 label='SET-down'）
        scheme = _photoredox_ni_dual_scheme()
        scheme.bridges = [
            CycleBridgeSpec(
                kind="transfer",
                from_cycle=0,
                from_node=1,
                to_cycle=1,
                to_node=3,
                label="SET-up",
                reagents=["e-"],
            ),
            CycleBridgeSpec(
                kind="transfer",
                from_cycle=1,
                from_node=3,
                to_cycle=0,
                to_node=2,
                label="SET-down",
            ),
        ]
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        self.assertEqual(len(res.bridge_boxes), 2)
        self.assertFalse(_rects_overlap(res.bridge_boxes[0], res.bridge_boxes[1], pad=1.0))

        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        by_text = {}
        for t in root.findall(".//t"):
            txt = "".join(t.itertext()).strip()
            bb = Rect(*(float(v) for v in t.get("BoundingBox", "0 0 0 0").split()[:4]))
            by_text.setdefault(txt, []).append(bb)

        set_up = by_text["SET-up"][0]
        e_minus = by_text["e-"][0]
        set_down = by_text["SET-down"][0]
        # 上桥 SET-up 在 e- 上方且均位于桥上方外侧；下桥 SET-down 位于下方外侧，三者两两零重叠且间距充足
        self.assertLess(set_up.bottom, e_minus.top)
        self.assertGreaterEqual(e_minus.top - set_up.bottom, 1.0)
        self.assertFalse(_rects_overlap(e_minus, set_down, pad=8.0))
        self.assertFalse(_rects_overlap(set_up, set_down, pad=8.0))
        # 所有桥接文本均不与任意子环节点包围盒重叠
        for tr in (set_up, e_minus, set_down):
            for nb in res.node_boxes:
                self.assertFalse(_rects_overlap(tr, nb, pad=2.0))

        # 场景 B：同高双桥 + 3 桥接 + 含物种桥混合时，所有 <t> 静态包围盒与桥接包围盒零重叠
        scheme_3 = _photoredox_ni_dual_scheme()
        scheme_3.bridges = [
            CycleBridgeSpec(kind="transfer", from_cycle=0, from_node=0, to_cycle=1, to_node=0, label="SET-1", reagents=["e-"]),
            CycleBridgeSpec(kind="transfer", from_cycle=0, from_node=1, to_cycle=1, to_node=3, label="Radical", units=[_struct_unit(4, "R•")]),
            CycleBridgeSpec(kind="transfer", from_cycle=1, from_node=2, to_cycle=0, to_node=2, label="SET-2", reagents=["e-"]),
        ]
        res3 = plan_catalytic_cycle(scheme_3, page_w=540.0, style="ACS 1996")
        self.assertEqual(len(res3.bridge_boxes), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(_rects_overlap(res3.bridge_boxes[i], res3.bridge_boxes[j], pad=1.0))

    def test_off_cycle_deactivation_arrow_clears_branch_and_main_arcs(self):
        """Defect-02 回归：Case 1 同构场景中 9 点钟节点 Ni(I)-Br 的失活直箭头不穿过左下 RE 外切支路弧线。"""
        scheme = _photoredox_ni_dual_scheme()
        scheme.cycles[1].off_cycle = [
            OffCycleBranchSpec(
                node_index=1,
                label="Resting state",
                sublabel="Ni(II) dimer",
                arrow_type="equilibrium",
                reagents=["L"],
                kind="resting",
            ),
            OffCycleBranchSpec(
                node_index=3,
                label="Deactivation",
                sublabel="Ni black",
                arrow_type="single",
                reagents=["-L"],
                kind="deactivation",
            ),
        ]
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])

        main_arcs: list[list[tuple[float, float]]] = []
        branch_arcs: list[list[tuple[float, float]]] = []
        off_cycle_arrows: list[tuple[tuple[float, float], tuple[float, float]]] = []
        ch_mid = 0.5 * (res.cycle_bounds[0].right + res.cycle_bounds[1].left)

        for arr in root.findall(".//arrow"):
            if arr.get("AngularSize"):
                acx, acy = (float(v) for v in arr.get("Center3D", "0 0 0").split()[:2])
                tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
                ar = math.hypot(tx - acx, ty - acy)
                pts = _sample_arc_points(arr, steps=24)
                is_main = any(
                    math.hypot(acx - lcx, acy - lcy) < 0.5 and abs(ar - lcr) < 3.0
                    for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii)
                )
                if is_main:
                    main_arcs.append(pts)
                elif all(ar < lcr * 0.7 for lcr in res.cycle_radii):
                    branch_arcs.append(pts)
            else:
                tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
                hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
                in_bridge = min(tx, hx) <= ch_mid <= max(tx, hx)
                if not in_bridge:
                    off_cycle_arrows.append(((tx, ty), (hx, hy)))

        self.assertGreaterEqual(len(branch_arcs), 3)
        # 1 个 equilibrium (2 条半箭头) + 1 个 single (1 条直箭头) = 3 条环外直箭头
        self.assertEqual(len(off_cycle_arrows), 3)
        scaled_arc_min_dist = 8.0 * res.fit_scale
        for p0, p1 in off_cycle_arrows:
            self.assertTrue(
                _segment_clears_polylines(p0, p1, branch_arcs, min_dist=scaled_arc_min_dist),
                f"off_cycle 箭杆 {p0}->{p1} 穿过或过于接近外切支路弧线",
            )
            self.assertTrue(
                _segment_clears_polylines(p0, p1, main_arcs, min_dist=scaled_arc_min_dist),
                f"off_cycle 箭杆 {p0}->{p1} 穿过或过于接近主环弧线",
            )
            for frac in (0.25, 0.50, 0.75, 1.0):
                sx = p0[0] + (p1[0] - p0[0]) * frac
                sy = p0[1] + (p1[1] - p0[1]) * frac
                for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii):
                    self.assertGreater(math.hypot(sx - lcx, sy - lcy), lcr, f"off_cycle 箭杆点 ({sx:.1f}, {sy:.1f}) 落入主环内部")
        oc_arc_pad = 6.0 * res.fit_scale
        for oc_box in res.off_cycle_boxes:
            self.assertTrue(_rect_clears_polylines(oc_box, branch_arcs, pad=oc_arc_pad))
            self.assertTrue(_rect_clears_polylines(oc_box, main_arcs, pad=oc_arc_pad))
            for px in (oc_box.left, oc_box.right):
                for py in (oc_box.top, oc_box.bottom):
                    for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii):
                        self.assertGreater(math.hypot(px - lcx, py - lcy), lcr, f"off_cycle 角点 ({px:.1f}, {py:.1f}) 落入主环内部")

    def test_multiline_static_text_bboxes_have_positive_clearance(self):
        """Defect-04 回归：pre-COM 多行 <t> 静态 BoundingBox（含 Excitation+hν 等）零重叠且间隙 >= 1.0 pt。"""
        scheme = _photoredox_ni_dual_scheme()
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])

        t_items: list[tuple[str, Rect]] = []
        for t in root.findall(".//t"):
            txt = "".join(t.itertext()).strip()
            bb_attr = t.get("BoundingBox")
            self.assertIsNotNone(bb_attr)
            r = Rect(*(float(v) for v in bb_attr.split()[:4]))
            t_items.append((txt, r))

        for i in range(len(t_items)):
            for j in range(i + 1, len(t_items)):
                t1, r1 = t_items[i]
                t2, r2 = t_items[j]
                self.assertFalse(
                    _rects_overlap(r1, r2),
                    f"pre-COM 静态文本框重叠: {t1!r} ({r1}) vs {t2!r} ({r2})",
                )

        exc_rect = next(r for txt, r in t_items if txt == "Excitation")
        hv_rect = next(r for txt, r in t_items if txt == "hν")
        self.assertGreaterEqual(hv_rect.top - exc_rect.bottom, 1.0)


class TestCycleRichTextAndPrimitives(unittest.TestCase):
    def test_formula_subscripts_b_oh_3_pd0l2_ni0l2(self):
        scheme = CatalyticCycleScheme(
            nodes=[
                CycleNodeSpec(_ph_unit("Pd(0)L2")),
                CycleNodeSpec(_ph_unit("Ni(0)L2")),
                CycleNodeSpec(_ph_unit("Ar-Pd(II)-Br")),
            ],
            edges=[
                CycleEdgeSpec(label="OA"),
                CycleEdgeSpec(label="TM", leaving=[CycleBranchSpec("out", text="B(OH)3")]),
                CycleEdgeSpec(label="RE"),
            ],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        for formula in ("Pd(0)L2", "Ni(0)L2", "B(OH)3"):
            faces = [
                s.get("face")
                for t in root.findall(".//t")
                for s in t.findall("s")
                if s.text == formula
            ]
            self.assertEqual(faces, ["96"], f"{formula} 未正确渲染下标 face='96': {faces}")

    def test_photon_hv_registers_times_new_roman_and_italic_h_nu(self):
        for token in ("hν", "hv"):
            scheme = CatalyticCycleScheme(
                nodes=[CycleNodeSpec(_ph_unit("Ir(III)")), CycleNodeSpec(_ph_unit("*Ir(III)")), CycleNodeSpec(_ph_unit("Ir(II)"))],
                edges=[
                    CycleEdgeSpec(label="Excitation", reagents=[token]),
                    CycleEdgeSpec(label="SET"),
                    CycleEdgeSpec(label="Oxidation"),
                ],
            )
            res = plan_catalytic_cycle(scheme, style="ACS 1996")
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            fonts = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
            self.assertEqual(fonts.get(str(GREEK_FONT_ID)), GREEK_FONT_NAME)

            hv_t = next(
                (t for t in root.findall(".//t") if "".join(t.itertext()).strip() == "hν"),
                None,
            )
            self.assertIsNotNone(hv_t, f"输入 {token!r} 未渲染为 hν")
            runs = hv_t.findall("s")
            h_run = next((s for s in runs if s.text == "h"), None)
            nu_run = next((s for s in runs if s.text == "\u03bd"), None)
            self.assertIsNotNone(h_run)
            self.assertIsNotNone(nu_run)
            self.assertTrue(int(h_run.get("face") or "0") & FACE_ITALIC)
            self.assertEqual(nu_run.get("font"), str(GREEK_FONT_ID))
            self.assertTrue(int(nu_run.get("face") or "0") & FACE_ITALIC)

    def test_excited_states_charges_radicals_and_electron_runs(self):
        self.assertEqual(_cycle_rich_runs("*PC"), [("*", FACE_SUPERSCRIPT), ("PC", FACE_PLAIN)])
        self.assertEqual(_cycle_rich_runs("Ir(III)*"), [("Ir(III)", FACE_PLAIN), ("*", FACE_SUPERSCRIPT)])
        self.assertEqual(
            _cycle_rich_runs("[Ir(ppy)2(dtbbpy)]+"),
            [("[Ir(ppy)2(dtbbpy)]", FACE_FORMULA), ("+", FACE_SUPERSCRIPT)],
        )
        self.assertEqual(_cycle_rich_runs("R•"), [("R", FACE_PLAIN), ("•", FACE_BOLD)])
        self.assertEqual(
            _cycle_rich_runs("PC•-"),
            [("PC", FACE_PLAIN), ("•", FACE_BOLD), ("-", FACE_SUPERSCRIPT)],
        )
        self.assertEqual(_cycle_rich_runs("e-"), [("e", FACE_PLAIN), ("-", FACE_SUPERSCRIPT)])

        # 端到端渲染检查 CDXML 中存在对应 face="64" 上标和自由基点
        scheme = CatalyticCycleScheme(
            center_label="Photoredox",
            center_sublabel="[Ir(ppy)2(dtbbpy)]+",
            nodes=[
                CycleNodeSpec(_ph_unit("*PC")),
                CycleNodeSpec(_ph_unit("Ir(III)*")),
                CycleNodeSpec(_ph_unit("PC•-")),
            ],
            edges=[
                CycleEdgeSpec(label="SET", reagents=["e-"], leaving=[CycleBranchSpec("out", text="R•")]),
                CycleEdgeSpec(label="Step 2"),
                CycleEdgeSpec(label="Step 3"),
            ],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        sup_texts = [s.text for s in root.findall(".//t/s") if s.get("face") == str(FACE_SUPERSCRIPT)]
        self.assertIn("*", sup_texts)
        self.assertIn("+", sup_texts)
        self.assertIn("-", sup_texts)
        dot_faces = [s.get("face") for s in root.findall(".//t/s") if s.text == "•"]
        self.assertTrue(dot_faces and all(int(f) & FACE_BOLD for f in dot_faces))

    def test_placeholder_nodes_not_bolded(self):
        res = plan_catalytic_cycle(_photoredox_ni_dual_scheme(), style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        for ph_name in ("Ir(III)", "*Ir(III)", "Ir(II)", "Ni(0)L2", "Ar-Ni(II)-Br", "Ar-Ni(III)(R)-Br", "Ni(I)-Br"):
            matched_t = [t for t in root.findall(".//t") if "".join(t.itertext()).strip() == ph_name]
            self.assertTrue(matched_t, f"未找到占位符节点 {ph_name!r}")
            for t in matched_t:
                for s in t.findall("s"):
                    self.assertNotEqual(s.get("face"), str(FACE_BOLD), f"占位符节点 {ph_name!r} 误加粗: {ET.tostring(t, encoding='unicode')}")

    def test_metal_complex_alkyl_r_ligand_not_italicized_while_cip_r_preserved(self):
        """Defect-03 回归：金属配合物中的烷基配体 (R) 保持正体，而手性构型 (R)-BINAP / (S)-2-butanol 仍斜体。"""
        for complex_txt in ("Ar-Ni(III)(R)-Br", "Pd(II)(R)", "M(R)", "Rh(III)(H)(R)L2", "[Ni(III)(R)L2]+"):
            runs = _cycle_rich_runs(complex_txt)
            for seg, face in runs:
                self.assertFalse(
                    bool(face & FACE_ITALIC),
                    f"金属配合物 {complex_txt!r} 的配体 (R) 不应斜体化: {runs}",
                )

        # 端到端渲染检查 Ar-Ni(III)(R)-Br 无斜体 run
        res = plan_catalytic_cycle(_photoredox_ni_dual_scheme(), style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        ni_t = next((t for t in root.findall(".//t") if "".join(t.itertext()).strip() == "Ar-Ni(III)(R)-Br"), None)
        self.assertIsNotNone(ni_t)
        for s in ni_t.findall("s"):
            self.assertFalse(int(s.get("face") or "0") & FACE_ITALIC, ET.tostring(ni_t, encoding="unicode"))

        # 真正的 CIP 手性构型仍保持斜体
        for chiral_txt, expected_letter in (
            ("(R)-BINAP", "R"),
            ("(S)-2-butanol", "S"),
            ("Pd(0)[(R)-BINAP]", "R"),
        ):
            runs = _cycle_rich_runs(chiral_txt)
            self.assertTrue(
                any(seg == expected_letter and bool(face & FACE_ITALIC) for seg, face in runs),
                f"手性底物/配体 {chiral_txt!r} 应保持 CIP 斜体: {runs}",
            )


class TestCrossModuleGuardrailsAndFileMode(unittest.TestCase):
    def test_apply_style_to_cdxml_across_journal_presets(self):
        res = plan_catalytic_cycle(_photoredox_ni_dual_scheme(), style="ACS 1996")
        for preset_name in ("ACS 1996", "RSC", "Wiley", "Nature"):
            styled = apply_style_to_cdxml(res.cdxml, preset_name, scope="all")
            _, body = extract_xml_header(styled.cdxml)
            root = ET.fromstring(body)

            # ① 保持合法 XML 与单顶层 cycle_block 组
            pages = root.findall("page")
            self.assertEqual(len(pages), 1, preset_name)
            top_groups = [c for c in pages[0] if c.tag == "group"]
            self.assertEqual(len(top_groups), 1, preset_name)
            self.assertTrue(
                any(
                    ot.get("Name") == "ChemChat_Mech" and ot.get("Value") == "cycle_block"
                    for ot in top_groups[0].findall("objecttag")
                ),
                preset_name,
            )

            # ② 样式缩放后 Times New Roman 斜体 ν 仍完好保留
            fonts = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
            tnr_ids = {fid for fid, fname in fonts.items() if fname == GREEK_FONT_NAME}
            self.assertTrue(tnr_ids, f"{preset_name}: 缺少 Times New Roman 字体表项")
            nu_runs = [s for s in root.findall(".//t/s") if "\u03bd" in (s.text or "")]
            self.assertTrue(nu_runs, f"{preset_name}: 缺少 ν 文本 run")
            for nr in nu_runs:
                self.assertIn(nr.get("font"), tnr_ids, preset_name)
                self.assertTrue(int(nr.get("face") or "0") & FACE_ITALIC, preset_name)

            # ③ cycle_block 左缘 >= 36.0 pt 且双环片段包围盒零重叠
            grp_bb = [float(v) for v in top_groups[0].get("BoundingBox", "0 0 0 0").split()[:4]]
            self.assertGreaterEqual(grp_bb[0], 36.0 - 0.5, preset_name)
            cb = content_bounds(body)
            self.assertIsNotNone(cb)
            self.assertGreaterEqual(cb.left, 36.0 - 0.5, preset_name)

            frag_boxes = [
                Rect(*(float(v) for v in f.get("BoundingBox", "0 0 0 0").split()[:4]))
                for f in root.findall(".//fragment")
                if f.get("BoundingBox")
            ]
            for i in range(len(frag_boxes)):
                for j in range(i + 1, len(frag_boxes)):
                    self.assertFalse(_rects_overlap(frag_boxes[i], frag_boxes[j]), (preset_name, frag_boxes[i], frag_boxes[j]))

            node_names = ("Ir(III)", "*Ir(III)", "Ir(II)", "Ni(0)L2", "Ar-Ni(II)-Br", "Ar-Ni(III)(R)-Br", "Ni(I)-Br")
            styled_node_boxes = [
                Rect(*(float(v) for v in t.get("BoundingBox", "0 0 0 0").split()[:4]))
                for t in root.findall(".//t")
                if "".join(t.itertext()).strip() in node_names and t.get("BoundingBox")
            ]
            self.assertEqual(len(styled_node_boxes), 7, preset_name)
            for i in range(len(styled_node_boxes)):
                for j in range(i + 1, len(styled_node_boxes)):
                    self.assertFalse(_rects_overlap(styled_node_boxes[i], styled_node_boxes[j]), (preset_name, styled_node_boxes[i], styled_node_boxes[j]))

    def test_lint_cdxml_zero_false_positives_on_single_dual_and_shared_node(self):
        from chemchat.cycle import CycleSubLoopSpec

        single_with_deact = CatalyticCycleScheme(
            nodes=[
                CycleNodeSpec(_ph_unit("Pd(0)L2"), outer_label="I"),
                CycleNodeSpec(_ph_unit("Ar-Pd(II)-Br"), outer_label="II"),
                CycleNodeSpec(_ph_unit("Ar-Pd(II)-R"), outer_label="III"),
            ],
            edges=[
                CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", [_struct_unit(4, "Ar-Br", "Brc1ccccc1")])]),
                CycleEdgeSpec(label="TM", entering=[CycleBranchSpec("in", text="R-B(OH)2")], leaving=[CycleBranchSpec("out", text="B(OH)3")]),
                CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", [_struct_unit(5, "Ar-R", "c1ccccc1C")])]),
            ],
            off_cycle=[
                OffCycleBranchSpec(node_index=0, label="Pd black", kind="deactivation", arrow_type="single"),
            ],
        )
        shared_dual = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="left",
                    nodes=[CycleNodeSpec(_ph_unit("A1")), CycleNodeSpec(_ph_unit("A2"))],
                    edges=[CycleEdgeSpec(label="S1"), CycleEdgeSpec(label="S2")],
                ),
                CycleSubLoopSpec(
                    id="right",
                    nodes=[CycleNodeSpec(_ph_unit("B1")), CycleNodeSpec(_ph_unit("B2"))],
                    edges=[CycleEdgeSpec(label="S3"), CycleEdgeSpec(label="S4")],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="shared_node",
                    from_cycle=0,
                    to_cycle=1,
                    label="Shared Int.",
                    units=[_struct_unit(4, "Ar-Pd-R", "c1ccccc1CC")],
                )
            ],
        )
        dual_scheme = _photoredox_ni_dual_scheme()

        for label, cdxml in (
            ("single_deact", plan_catalytic_cycle(single_with_deact).cdxml),
            ("dual_photoredox_ni", plan_catalytic_cycle(dual_scheme).cdxml),
            ("dual_shared_node", plan_catalytic_cycle(shared_dual).cdxml),
            ("dual_styled_rsc", apply_style_to_cdxml(plan_catalytic_cycle(dual_scheme).cdxml, "RSC").cdxml),
        ):
            rep = lint_cdxml(cdxml, scope="all")
            self.assertEqual(rep.error_count, 0, f"{label} lint errors: {rep.issues}")
            self.assertEqual(rep.warning_count, 0, f"{label} lint warnings: {rep.issues}")

    def test_memory_backfill_dual_cycle_revision_and_compact_budget(self):
        mem = SessionMemory()
        mem.set_alias("Ar", "4-MeOC6H4")
        base_plan = _photoredox_ni_dual_plan()
        base_ir = cycle_from_plan(base_plan)
        self.assertIsNotNone(base_ir)
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="cycle", ir_dict=base_ir.to_dict(), canvas_group_ids=["400"]))

        # 本地模型紧凑上下文预算检查
        ctx = mem.format_context("把双循环右环改成逆时针并加上静息态", compact=True)
        self.assertIn("最近IR[ir-1|cycle]", ctx)
        self.assertLessEqual(len(ctx), DEFAULT_CONTEXT_BUDGET_LOCAL)

        # Round 1: 右环改 ccw + 新增环外静息态 + 节点中使用会话缩写 Ar-Br
        rev1 = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "revision_of": "ir-1",
                "cycles": [
                    {
                        "id": "photoredox",
                        "direction": "cw",
                        "nodes": [
                            {"name": "Ir(III)", "placeholder": True},
                            {"name": "*Ir(III)", "placeholder": True},
                            {"name": "Ir(II)", "placeholder": True},
                        ],
                    },
                    {
                        "id": "nickel",
                        "direction": "ccw",
                        "nodes": [
                            {"name": "Ni(0)L2", "placeholder": True},
                            {"name": "Ar-Ni(II)-Br", "placeholder": True},
                            {"name": "Ar-Ni(III)(R)-Br", "placeholder": True},
                            {"name": "Ni(I)-Br", "placeholder": True},
                        ],
                        "edges": [
                            {"step_name": "OA", "entering": [{"name": "Ar-Br"}]},
                            {"step_name": "MI"},
                            {"step_name": "RE"},
                            {"step_name": "β-HE"},
                        ],
                        "off_cycle": [
                            {"at_node": 0, "kind": "resting", "label": "Ni(0)L3"},
                        ],
                    },
                ],
            },
        }
        filled1, snap1 = backfill_cycle_plan(rev1, mem, "把右环改成逆时针并给 Ni(0) 加上静息态")
        self.assertIsNotNone(snap1)
        self.assertEqual(filled1["revision_of"], "ir-1")
        ir1 = cycle_from_plan(filled1)
        self.assertTrue(ir1.is_dual)
        self.assertEqual(ir1.cycles[1].direction, "ccw")
        # 继承左环标题、双桥接、以及 Ar 缩写展开后的 SMILES
        self.assertEqual(ir1.cycles[0].center_label, "Photoredox")
        self.assertEqual(len(ir1.bridges), 2)
        self.assertEqual(ir1.cycles[1].edges[0].entering[0].species[0].smiles, "COc1ccc(Br)cc1")
        self.assertEqual(ir1.cycles[1].edges[2].leaving[0].species[0].smiles, "Cc1ccccc1")
        self.assertEqual(ir1.cycles[1].off_cycle[0].label, "Ni(0)L3")

        # Round 2: 修改桥接标签，同时保留左右环与 off_cycle
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="cycle", ir_dict=ir1.to_dict(), canvas_group_ids=["400"]))
        rev2 = copy_plan = json.loads(json.dumps(filled1))
        copy_plan["draw_catalytic_cycle"]["bridges"][0]["label"] = "EnT"
        filled2, _ = backfill_cycle_plan(rev2, mem, "把第一条桥接标签改成 EnT")
        ir2 = cycle_from_plan(filled2)
        self.assertEqual(ir2.bridges[0].label, "EnT")
        self.assertEqual(ir2.cycles[1].direction, "ccw")
        self.assertEqual(ir2.cycles[1].off_cycle[0].label, "Ni(0)L3")

    def test_controller_20_step_undo_redo_and_dual_cycle_revisions(self):
        # 1. 绘制双循环 -> 多轮 revision_of 原地增量修订 -> Undo/Redo 原子回滚画布与 SessionMemory
        app = FakeApp()
        plans = [
            _photoredox_ni_dual_plan(right_dir="cw", bridge_label="SET", title="Dual v1"),
            {
                "action": "draw_catalytic_cycle",
                "revision_of": "ir-1",
                "draw_catalytic_cycle": _photoredox_ni_dual_plan(
                    right_dir="ccw", bridge_label="SET", title="Dual v2", extra_resting=True
                )["draw_catalytic_cycle"],
            },
            {
                "action": "draw_catalytic_cycle",
                "revision_of": "ir-1",
                "draw_catalytic_cycle": _photoredox_ni_dual_plan(
                    right_dir="ccw", bridge_label="EnT", title="Dual v3", extra_resting=True
                )["draw_catalytic_cycle"],
            },
        ]
        for idx in (1, 2):
            plans[idx]["draw_catalytic_cycle"]["revision_of"] = "ir-1"

        with tempfile.TemporaryDirectory() as td:
            ctrl = PanelController(
                FakeView(),
                {"api_key": "sk-test", "use_pubchem": False, "out_dir": td},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    emit=emit,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                    checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
                ),
                thread_factory=SyncThread,
            )

            ver0 = ctrl.memory.current_version
            ctrl.submit("画 Photoredox/Ni 双循环")
            ctrl.pump()
            ver1 = ctrl.memory.current_version
            self.assertEqual(len(ctrl.undo_stack), 1)
            self.assertEqual(len(app.docs[0].groups), 1)
            self.assertIn("Dual v1", app.docs[0]._export())

            ctrl.submit("把右环改成逆时针并加上 Ni(0)L3 静息态")
            ctrl.pump()
            ver2 = ctrl.memory.current_version
            self.assertEqual(len(ctrl.undo_stack), 2)
            self.assertEqual(len(app.docs[0].groups), 1)
            xml2 = app.docs[0]._export()
            self.assertIn("Dual v2", xml2)
            self.assertIn("Ni(0)L3", xml2)
            self.assertEqual(ctrl.memory.get_snapshot("ir-1").ir_dict["cycles"][1]["direction"], "ccw")

            ctrl.submit("把第一条桥接标签改成 EnT")
            ctrl.pump()
            ver3 = ctrl.memory.current_version
            self.assertEqual(len(ctrl.undo_stack), 3)
            xml3 = app.docs[0]._export()
            self.assertIn("Dual v3", xml3)
            self.assertIn("EnT", xml3)

            # Undo 1 -> Dual v2 + ver2
            ctrl.undo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver2)
            self.assertIn("Dual v2", app.docs[0]._export())
            self.assertNotIn("Dual v3", app.docs[0]._export())

            # Redo 1 -> Dual v3 + ver3
            ctrl.redo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver3)
            self.assertIn("Dual v3", app.docs[0]._export())

            # Undo 3 -> 空画布 + ver0
            ctrl.undo(3)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver0)
            self.assertEqual(len(app.docs[0].groups), 0)

        # 2. 连续操作栈深上限 20 步截断与全栈回滚/重做验证（执行 22 轮）
        self.assertEqual(MAX_UNDO, 20)
        app2 = FakeApp()
        seq_plans = []
        for step_idx in range(1, 23):
            p = _photoredox_ni_dual_plan(title=f"DualStep-{step_idx:02d}")
            if step_idx > 1:
                p["revision_of"] = "ir-1"
                p["draw_catalytic_cycle"]["revision_of"] = "ir-1"
            seq_plans.append(p)

        with tempfile.TemporaryDirectory() as td2:
            ctrl2 = PanelController(
                FakeView(),
                {"api_key": "sk-test", "use_pubchem": False, "out_dir": td2},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    emit=emit,
                    port_factory=lambda: make_fake_port(app2),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": seq_plans.pop(0)},
                    checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
                ),
                thread_factory=SyncThread,
            )
            vers: list[int] = []
            for step_idx in range(1, 23):
                ctrl2.submit(f"更新双循环标题为 DualStep-{step_idx:02d}")
                ctrl2.pump()
                vers.append(ctrl2.memory.current_version)

            self.assertEqual(len(ctrl2.undo_stack), MAX_UNDO)
            self.assertIn("DualStep-22", app2.docs[0]._export())

            # 连续撤销超过上限（请求 25 步，实际按上限 20 步回到第 2 步状态 DualStep-02）
            ctrl2.undo(25)
            ctrl2.pump()
            self.assertEqual(len(ctrl2.undo_stack), 0)
            self.assertEqual(len(ctrl2.redo_stack), MAX_UNDO)
            self.assertEqual(ctrl2.memory.current_version, vers[1])
            self.assertIn("DualStep-02", app2.docs[0]._export())

            # 完整重做 20 步恢复到 DualStep-22
            ctrl2.redo(20)
            ctrl2.pump()
            self.assertEqual(len(ctrl2.undo_stack), MAX_UNDO)
            self.assertEqual(len(ctrl2.redo_stack), 0)
            self.assertEqual(ctrl2.memory.current_version, vers[-1])
            self.assertIn("DualStep-22", app2.docs[0]._export())

    def test_offline_file_mode_dual_cycle_regression(self):
        scheme = _photoredox_ni_dual_scheme()
        with tempfile.TemporaryDirectory() as tmp:
            path, xml = write_cycle_file_mode(scheme, RenderOptions(), tmp)
            self.assertTrue(pathlib.Path(path).exists())
            self.assertTrue(xml.startswith("<?xml"))
            self.assertIn("<!DOCTYPE CDXML", xml)
            self.assertIn("ChemChat_Mech", xml)
            assert_valid_layout_cdxml(self, xml, style="ACS 1996", expected_tags=("ChemChat_Mech",))

        def _unavailable_port():
            raise NotAvailable("no com")

        with tempfile.TemporaryDirectory() as tmp2:
            runner = Runner(
                {"use_pubchem": False, "out_dir": tmp2},
                port_factory=_unavailable_port,
                plan_fn=lambda req, k, m, **kw: {"text": "ok", "plan": _photoredox_ni_dual_plan()},
                open_file_fn=lambda p: False,
            )
            res = runner.run("画 Photoredox/Ni 双催化循环", "sk-test")
            self.assertTrue(res.ok, res.summary)
            self.assertEqual(res.mode, "file")
            self.assertGreater(res.checked, 0)
            self.assertEqual(res.checks_ok, res.checked)
            self.assertTrue(pathlib.Path(res.file).exists())
            file_xml = pathlib.Path(res.file).read_text(encoding="utf-8")
            self.assertTrue(file_xml.startswith("<?xml"))
            self.assertIn("<!DOCTYPE CDXML", file_xml)
            self.assertIn(ENTITY_TAG_NAME, file_xml)
            assert_valid_layout_cdxml(self, file_xml, style="ACS 1996", expected_tags=(ENTITY_TAG_NAME, "ChemChat_Mech"))


class TestDualCycleRefactorRegressions(unittest.TestCase):
    """P0/P1/P2 重构专项回归：防记忆串台、双循环耦合原语/面对面拓扑/单页紧凑、电荷上标、连字符与中文字体。"""

    def test_p0_anti_cross_contamination_memory_guardrails(self):
        mem = SessionMemory()
        ir_ni_plan = _photoredox_ni_dual_plan(bridge_label="SET (e-)")
        ir_ni_ir = cycle_from_plan(ir_ni_plan)
        self.assertIsNotNone(ir_ni_ir)
        mem.record_snapshot(
            IRSnapshot(uid="ir-1", kind="cycle", ir_dict=ir_ni_ir.to_dict(), canvas_group_ids=["400"])
        )

        # 1. 全新绘图动词开头（即便句中含“加上/增加/挂一个”等词）且无回指词 -> 不判定为修订旧快照
        for fresh_req in (
            "画一个 Pd/Cu Sonogashira 双催化循环，顶部加上 Pd(0)L4 静息态",
            "绘制一个 Pd/Cu 偶联双循环并增加碱 Et3N 与离去盐 Et3NH+ I-",
            "做一个 Suzuki 催化循环，给 Pd(0)L2 挂一个静息态",
            "draw a Pd/Cu Sonogashira dual cycle and add Pd(0)L4 resting state",
            "plot a Rh/Cu dual catalytic cycle with deactivation branch",
        ):
            self.assertFalse(
                detect_revision_intent(fresh_req, mem),
                f"全新绘图请求不应误判为修订: {fresh_req!r}",
            )
            self.assertNotIn("最近IR[ir-1|cycle]", mem.format_context(fresh_req))

        # 显式回指词或 ir-N 仍正确识别为修订
        self.assertTrue(detect_revision_intent("把刚才那个双循环右环改成逆时针并加上静息态", mem))
        self.assertTrue(detect_revision_intent("修改 ir-1 并增加失活分支", mem))
        self.assertTrue(detect_revision_intent("update the previous cycle and add resting state", mem))

        # 2. 即使启发式被触发（无显式 revision_of），核心过渡金属集合 {Ir, Ni} vs {Pd, Cu} 完全无交集时必须放弃回填，绝不污染 SET (e-)
        pd_cu_plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "title": "Pd/Cu Sonogashira 双催化循环",
                "cycles": [
                    {
                        "id": "pd",
                        "direction": "cw",
                        "center_label": "Pd(0)/Pd(II) 循环",
                        "nodes": [
                            {"name": "Pd(0)L2", "placeholder": True},
                            {"name": "Ph-Pd(II)(I)L2", "placeholder": True},
                            {"name": "Ph-Pd(II)(C≡CPh)L2", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "氧化加成"},
                            {"label": "金属转移"},
                            {"label": "还原消除"},
                        ],
                    },
                    {
                        "id": "cu",
                        "direction": "cw",
                        "center_label": "Cu(I) 循环",
                        "nodes": [
                            {"name": "CuI", "placeholder": True},
                            {"name": "Ph-C≡C-Cu", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "去质子化"},
                            {"label": "金属转移"},
                        ],
                    },
                ],
                "bridges": [],
            },
        }
        # 故意传入含修订词的句子以直击金属交集守卫
        filled, snap = backfill_cycle_plan(pd_cu_plan, mem, "把循环里的 Pd/Cu 加上静息态")
        self.assertIsNone(snap)
        self.assertNotIn("revision_of", filled)
        filled_ir = cycle_from_plan(filled)
        self.assertEqual(filled_ir.bridges, [])
        self.assertNotIn("SET", json.dumps(filled, ensure_ascii=False))

        # 3. 合法修订模式下，若新快照提供 group_exchange/transmetallation 桥接，或目标为金属转移体系，绝不被旧 SET 桥接覆盖
        pd_cu_ge = json.loads(json.dumps(pd_cu_plan))
        pd_cu_ge["draw_catalytic_cycle"]["revision_of"] = "ir-1"
        pd_cu_ge["draw_catalytic_cycle"]["bridges"] = [
            {
                "kind": "group_exchange",
                "from_cycle": 1,
                "from_edge": 1,
                "to_cycle": 0,
                "to_edge": 1,
                "label": "金属转移",
                "reagents": ["I-"],
            }
        ]
        filled_ge, snap_ge = backfill_cycle_plan(pd_cu_ge, mem, "改 ir-1 桥接为金属转移")
        self.assertIsNotNone(snap_ge)
        ge_ir = cycle_from_plan(filled_ge)
        self.assertEqual(len(ge_ir.bridges), 1)
        self.assertEqual(ge_ir.bridges[0].coupling_mode, "group_exchange")
        self.assertEqual(ge_ir.bridges[0].label, "金属转移")

        # 合法修订但新快照未传 bridges 且请求为 Sonogashira/金属转移，也不继承旧 SET 桥接
        pd_cu_no_br = json.loads(json.dumps(pd_cu_plan))
        pd_cu_no_br["draw_catalytic_cycle"]["revision_of"] = "ir-1"
        filled_no_set, _ = backfill_cycle_plan(pd_cu_no_br, mem, "修改 ir-1 为 Sonogashira 金属转移")
        no_set_ir = cycle_from_plan(filled_no_set)
        self.assertEqual(no_set_ir.bridges, [])

    def test_p1_ir_ni_and_pd_cu_coupling_primitives_alignment_and_single_page(self):
        from chemchat.cycle import CycleSubLoopSpec
        from chemchat.driver.session import DrawSession

        # 1. IR 原语扩展：electron_transfer / group_exchange / precatalyst
        br_et = CycleBridgeIR.from_dict({"kind": "electron_transfer", "from_cycle": 0, "to_cycle": 1})
        self.assertEqual(br_et.kind, "transfer")
        self.assertEqual(br_et.coupling_mode, "electron_transfer")
        self.assertEqual(br_et.label, "SET")

        br_ge = CycleBridgeIR.from_dict({"kind": "group_exchange", "from_cycle": 1, "to_cycle": 0})
        self.assertEqual(br_ge.kind, "transfer")
        self.assertEqual(br_ge.coupling_mode, "group_exchange")
        self.assertEqual(br_ge.label, "Transmetallation")

        oc_pre = OffCycleBranchIR.from_dict({"node_index": 0, "kind": "precatalyst", "label": "Ni(II)Br2"})
        self.assertEqual(oc_pre.kind, "precatalyst")
        self.assertEqual(oc_pre.arrow_type, "single")

        # 2. Ir/Ni（左 ccw + 右 cw + electron_transfer SET + precatalyst 单向活化 + off_cycle 严禁侵入中央通道）
        ir_ni = CatalyticCycleScheme(
            title="Ir/Ni 光氧化还原双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Ir(III)")),
                        CycleNodeSpec(_ph_unit("*Ir(III)")),
                        CycleNodeSpec(_ph_unit("Ir(II)")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(
                            label="还原猝灭",
                            entering=[CycleBranchSpec("in", text="D")],
                            leaving=[CycleBranchSpec("out", text="R•")],
                        ),
                        CycleEdgeSpec(label="SET 再生"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="Ni 催化循环",
                    center_sublabel="Ni(0)/Ni(II)/Ni(III)",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Ni(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(II)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(III)(R)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ni(I)(Br)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", text="Ph-Br")]),
                        CycleEdgeSpec(label="自由基加成", entering=[CycleBranchSpec("in", text="R•")]),
                        CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", text="Ph-R")]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- Br-")]),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="precatalyst",
                            arrow_type="single",
                            label="Ni(II)Br2",
                            sublabel="预催化剂",
                            reagents=["+ 2 L, - 2 Br-"],
                        ),
                        OffCycleBranchSpec(
                            node_index=3,
                            kind="deactivation",
                            arrow_type="single",
                            label="Ni(I) 二聚体",
                            sublabel="失活途径",
                        ),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="electron_transfer",
                    from_cycle=0,
                    from_edge=2,
                    to_cycle=1,
                    to_edge=3,
                    label="SET (e-)",
                ),
            ],
        )
        res_ir = plan_catalytic_cycle(ir_ni, page_w=540.0, page_h=720.0, style="ACS 1996")
        root_ir = ET.fromstring(extract_xml_header(res_ir.cdxml)[1])
        pg_ir = root_ir.find("page")
        self.assertEqual(pg_ir.get("WidthPages"), "1")
        self.assertEqual(pg_ir.get("HeightPages"), "1")
        self.assertLessEqual(res_ir.rect.right, 540.0 - 36.0 + 0.5)
        self.assertLess(abs(res_ir.cycle_centers[0][1] - res_ir.cycle_centers[1][1]), 1e-6)
        # off_cycle 严格在主环外部，且与中央桥接及所有主环节点零重叠
        for oc_box in res_ir.off_cycle_boxes:
            for b_box in res_ir.bridge_boxes:
                self.assertFalse(_rects_overlap(oc_box, b_box, pad=4.0))
            for nb in res_ir.node_boxes:
                self.assertFalse(_rects_overlap(oc_box, nb, pad=2.0))
            for (lcx, lcy), lcr in zip(res_ir.cycle_centers, res_ir.cycle_radii):
                for px in (oc_box.left, oc_box.right):
                    for py in (oc_box.top, oc_box.bottom):
                        self.assertGreater(math.hypot(px - lcx, py - lcy), lcr)
        # precatalyst 单向箭头指向主环节点（Head3D 比 Tail3D 更靠近 Ni(0)L2 节点中心）
        ni_top_box = res_ir.node_boxes[3]
        pre_box = res_ir.off_cycle_boxes[0]
        pre_arrows = [
            arr
            for arr in root_ir.findall(".//arrow")
            if not arr.get("AngularSize")
            and abs(float(arr.get("Tail3D").split()[0]) - pre_box.cx) < 12.0
            and abs(float(arr.get("Head3D").split()[0]) - ni_top_box.cx) < 12.0
        ]
        self.assertEqual(len(pre_arrows), 1)
        ty_p = float(pre_arrows[0].get("Tail3D").split()[1])
        hy_p = float(pre_arrows[0].get("Head3D").split()[1])
        self.assertLess(ty_p, hy_p, "预催化剂活化单向箭头应由环外预催化剂指向环上活性催化剂节点")

        # 3. Pd/Cu Sonogashira（左 cw + 右 cw + group_exchange 金属转移 + 去重 Ph-C≡C-Cu + 2节点环 <= 3节点环 + 单页）
        pd_cu = CatalyticCycleScheme(
            title="Pd/Cu Sonogashira 双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="pd",
                    direction="cw",
                    center_label="Pd(0)/Pd(II) 循环",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Pd(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(I)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(C≡CPh)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", text="Ph-I")]),
                        CycleEdgeSpec(label="金属转移"),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", text="Ph-C≡C-Ph")]),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="resting",
                            arrow_type="equilibrium",
                            label="Pd(0)L4",
                            sublabel="静息态",
                            reagents=["- 2 L / + 2 L"],
                        )
                    ],
                ),
                CycleSubLoopSpec(
                    id="cu",
                    direction="cw",
                    center_label="Cu(I) 循环",
                    nodes=[
                        CycleNodeSpec(_ph_unit("CuI")),
                        CycleNodeSpec(_ph_unit("Ph-C≡C-Cu")),
                    ],
                    edges=[
                        CycleEdgeSpec(
                            label="去质子化",
                            entering=[CycleBranchSpec("in", text="PhC≡CH, Et3N")],
                            leaving=[CycleBranchSpec("out", text="Et3NH+ I-")],
                        ),
                        CycleEdgeSpec(label="金属转移"),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="group_exchange",
                    from_cycle=1,
                    from_edge=1,
                    to_cycle=0,
                    to_edge=1,
                    label="金属转移",
                    reagents=["I-"],
                    units=[_ph_unit("Ph-C≡C-Cu")],
                ),
            ],
        )
        res_pd = plan_catalytic_cycle(pd_cu, page_w=540.0, page_h=720.0, style="ACS 1996")
        root_pd = ET.fromstring(extract_xml_header(res_pd.cdxml)[1])
        pg_pd = root_pd.find("page")
        self.assertEqual(pg_pd.get("WidthPages"), "1")
        self.assertEqual(pg_pd.get("HeightPages"), "1")
        self.assertLessEqual(res_pd.rect.right, 540.0 - 36.0 + 0.5)
        self.assertLess(abs(res_pd.cycle_centers[0][1] - res_pd.cycle_centers[1][1]), 1e-6)
        self.assertLessEqual(res_pd.cycle_radii[1], res_pd.cycle_radii[0])
        pd_texts = ["".join(t.itertext()).strip() for t in root_pd.findall(".//t")]
        self.assertEqual(sum(1 for x in pd_texts if x == "Ph-C≡C-Cu"), 1, "Ph-C≡C-Cu 不得在 Cu 环和桥接处重复绘制两次")
        self.assertEqual(lint_cdxml(res_pd.cdxml, scope="all").error_count, 0)
        self.assertEqual(lint_cdxml(res_ir.cdxml, scope="all").error_count, 0)

        # 4. 多图追加防横跨单页水平分页线（DrawSession.draw_cycle）
        app = FakeApp()
        port = make_fake_port(app)
        session = DrawSession(port, native_labels=True, checker=lambda u, x, fb: [{"status": "ok"} for _ in u])
        session.draw_cycle(ir_ni, RenderOptions())
        session.draw_cycle(pd_cu, RenderOptions())
        # 第二张图（若紧接第一张会横跨 720 pt 或仍在首页内）绝不能横跨 720 pt 水平分页线
        doc_xml = app.docs[0]._export()
        doc_root = ET.fromstring(extract_xml_header(doc_xml)[1])
        top_groups = [c for c in doc_root.find("page") if c.tag == "group"]
        self.assertEqual(len(top_groups), 2)
        for grp in top_groups:
            gb = [float(v) for v in grp.get("BoundingBox", "0 0 0 0").split()[:4]]
            # 同一图块不得横跨 720.0 pt 水平分页边界，且左缘/上缘 >= 36.0 pt
            self.assertEqual(int(gb[1] // 720.0), int(gb[3] // 720.0), f"图块横跨水平分页线: {gb}")
            self.assertGreaterEqual(gb[0], 36.0 - 0.5)
            self.assertGreaterEqual(gb[1], 36.0 - 0.5)

        # 5. 上边界 Clamp 守卫：即使 COM 插入后实测 top < 36.0，DrawSession.draw_cycle 也会自动向下平移防裁剪
        app_clamp = FakeApp()
        port_clamp = make_fake_port(app_clamp)
        orig_bounds_of = port_clamp.bounds_of
        shift_calls = {"n": 0}

        def _fake_top_clipped_bounds(idx):
            b = orig_bounds_of(idx)
            if b is None:
                return None
            # 仅在首次居中定位后的复核阶段模拟 ChemDraw 实机上缘漂移到 28.0 pt（< 36.0）
            if shift_calls["n"] == 1:
                shift_calls["n"] += 1
                return Rect(b.left, 28.0, b.right, 28.0 + b.height)
            shift_calls["n"] += 1
            return b

        port_clamp.bounds_of = _fake_top_clipped_bounds
        session_clamp = DrawSession(port_clamp, native_labels=True, checker=lambda u, x, fb: [{"status": "ok"} for _ in u])
        rep_clamp = session_clamp.draw_cycle(pd_cu, RenderOptions())
        self.assertGreaterEqual(rep_clamp.moves, 1)
        clamp_bounds = content_bounds(app_clamp.docs[0]._export())
        self.assertIsNotNone(clamp_bounds)
        self.assertGreaterEqual(clamp_bounds.left, 36.0 - 0.5)
        self.assertGreaterEqual(clamp_bounds.top, 36.0 - 0.5)

    def test_p2_ion_superscripts_hyphen_normalization_and_cjk_font_preservation(self):
        # 1. 所有带电荷离子与括号电子 e- 均渲染为真正的 FACE_SUPERSCRIPT (64) 上标
        for text, expected_sup in (
            ("Et3NH+ I-", ["+", "-"]),
            ("Et₃NH+ I-", ["+", "-"]),
            ("SET (e-)", ["-"]),
            ("- 2 Br-", ["-"]),
            ("- Br-", ["-"]),
            ("- I-", ["-"]),
            ("+ 2 L, - 2 Br-", ["-"]),
            ("NH4+", ["+"]),
        ):
            runs = _cycle_rich_runs(text)
            sups = [seg for seg, face in runs if (face & FACE_FORMULA) == FACE_SUPERSCRIPT]
            self.assertEqual(sups, expected_sup, f"{text!r} 电荷上标异常: {runs}")

        # 2. 长连接号 en-dash 自动统一规范为标准短连字符 '-'
        for raw, norm in (("Ar–Br", "Ar-Br"), ("Ar–R", "Ar-R"), ("Ph–Ni(II)–Br", "Ph-Ni(II)-Br")):
            runs = _cycle_rich_runs(raw)
            joined = "".join(seg for seg, _ in runs)
            self.assertEqual(joined, norm)
            self.assertNotIn("\u2013", joined)

        # 3. 含中文标题/步骤名与 hν 的催化循环自动注册 Microsoft YaHei，且经 apply_style_to_cdxml("RSC") 后完整保留
        scheme = CatalyticCycleScheme(
            title="Ir/Ni 光氧化还原双循环",
            center_label="光氧化还原循环",
            center_sublabel="[Ir(ppy)2(dtbbpy)]+",
            nodes=[
                CycleNodeSpec(_ph_unit("Ir(III)")),
                CycleNodeSpec(_ph_unit("*Ir(III)")),
                CycleNodeSpec(_ph_unit("Ir(II)")),
            ],
            edges=[
                CycleEdgeSpec(label="光激发", reagents=["hν"]),
                CycleEdgeSpec(label="去质子化", leaving=[CycleBranchSpec("out", text="Et₃NH+ I-")]),
                CycleEdgeSpec(label="SET (e-)"),
            ],
        )
        res = plan_catalytic_cycle(scheme, style="ACS 1996")
        for tag_label, cdxml in (
            ("raw", res.cdxml),
            ("rsc_styled", apply_style_to_cdxml(res.cdxml, "RSC", scope="all").cdxml),
        ):
            root = ET.fromstring(extract_xml_header(cdxml)[1])
            fonts = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
            cjk_ids = {fid for fid, fname in fonts.items() if fname == CJK_FONT_NAME}
            tnr_ids = {fid for fid, fname in fonts.items() if fname == GREEK_FONT_NAME}
            self.assertTrue(cjk_ids, f"{tag_label}: fonttable 缺少 {CJK_FONT_NAME}")
            self.assertTrue(tnr_ids, f"{tag_label}: fonttable 缺少 {GREEK_FONT_NAME}")
            if tag_label == "raw":
                self.assertIn(str(CJK_FONT_ID), cjk_ids)

            cjk_runs = [s for s in root.findall(".//t/s") if any("\u4e00" <= ch <= "\u9fff" for ch in (s.text or ""))]
            self.assertTrue(cjk_runs, f"{tag_label}: 缺少中文 run")
            for cr in cjk_runs:
                self.assertIn(cr.get("font"), cjk_ids, f"{tag_label}: 中文 run {cr.text!r} 未绑定 {CJK_FONT_NAME}")

            nu_runs = [s for s in root.findall(".//t/s") if "\u03bd" in (s.text or "")]
            self.assertTrue(nu_runs, f"{tag_label}: 缺少 ν run")
            for nr in nu_runs:
                self.assertIn(nr.get("font"), tnr_ids, f"{tag_label}: ν 未绑定 {GREEK_FONT_NAME}")
                self.assertTrue(int(nr.get("face") or "0") & FACE_ITALIC, f"{tag_label}: ν 未斜体")

    def test_round4_case1_ir_ni_and_case2_pd_cu_single_page_and_zero_in_ring(self):
        """Gate 2 第 4 轮终验回归：Case 1 (Ir/Ni 全环 L2 + 2D 底物 + 预催化剂 + 9点失活) 与 Case 2 (Pd/Cu 2D 底物 + 静息态 + Et3N) 稳落单页、零重叠、零入环内。"""
        from chemchat.cycle import CycleSubLoopSpec

        case1_ir_ni = CatalyticCycleScheme(
            title="Ir/Ni 光氧化还原双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                    nodes=[
                        CycleNodeSpec(_ph_unit("[Ir(ppy)2(dtbbpy)]+"), outer_label="Ir(III)"),
                        CycleNodeSpec(_ph_unit("*[Ir(ppy)2(dtbbpy)]+"), outer_label="*Ir(III)"),
                        CycleNodeSpec(_ph_unit("[Ir(ppy)2(dtbbpy)]"), outer_label="Ir(II)"),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(
                            label="还原猝灭",
                            entering=[CycleBranchSpec("in", [_struct_unit(5, "R-BF3K", "CCCCC")])],
                            leaving=[CycleBranchSpec("out", text="R•")],
                        ),
                        CycleEdgeSpec(label="SET 再生"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="Ni 催化循环",
                    center_sublabel="Ni(0)/Ni(II)/Ni(III)",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Ni(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(II)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(III)(R)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ni(I)(Br)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", [_struct_unit(6, "Ph-Br", "Brc1ccccc1")])]),
                        CycleEdgeSpec(label="自由基加成", entering=[CycleBranchSpec("in", text="R•")]),
                        CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", [_struct_unit(7, "Ph-R", "Cc1ccccc1")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- Br-")]),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="precatalyst",
                            arrow_type="single",
                            label="Ni(II)Br2",
                            sublabel="预催化剂",
                            reagents=["+ 2 L, - 2 Br-"],
                        ),
                        OffCycleBranchSpec(
                            node_index=3,
                            kind="deactivation",
                            arrow_type="single",
                            label="Ni(I) 二聚体",
                            sublabel="失活途径",
                        ),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="electron_transfer",
                    from_cycle=0,
                    from_edge=2,
                    to_cycle=1,
                    to_edge=3,
                    label="SET (e-)",
                ),
            ],
        )

        case2_pd_cu = CatalyticCycleScheme(
            title="Pd/Cu Sonogashira 双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="pd",
                    direction="cw",
                    center_label="Pd(0)/Pd(II) 循环",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Pd(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(I)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(C≡CPh)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_struct_unit(6, "碘苯", "Ic1ccccc1")])]),
                        CycleEdgeSpec(label="金属转移"),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_struct_unit(8, "二苯乙炔", "c1ccc(C#Cc2ccccc2)cc1")])]),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="resting",
                            arrow_type="equilibrium",
                            label="Pd(0)L4",
                            sublabel="静息态",
                            reagents=["- 2 L / + 2 L"],
                        ),
                    ],
                ),
                CycleSubLoopSpec(
                    id="cu",
                    direction="cw",
                    center_label="Cu(I) 循环",
                    nodes=[
                        CycleNodeSpec(_ph_unit("CuI")),
                        CycleNodeSpec(_ph_unit("Ph-C≡C-Cu")),
                    ],
                    edges=[
                        CycleEdgeSpec(
                            label="去质子化",
                            entering=[
                                CycleBranchSpec("in", [_struct_unit(6, "苯乙炔", "C#Cc1ccccc1")]),
                                CycleBranchSpec("in", text="Et3N"),
                            ],
                            leaving=[CycleBranchSpec("out", text="Et3NH+ I-")],
                        ),
                        CycleEdgeSpec(label="金属转移"),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="group_exchange",
                    from_cycle=1,
                    from_edge=1,
                    to_cycle=0,
                    to_edge=1,
                    label="金属转移",
                    reagents=["I-"],
                    units=[_ph_unit("Ph-C≡C-Cu")],
                ),
            ],
        )

        for label, scheme in (("Case1_Ir_Ni", case1_ir_ni), ("Case2_Pd_Cu", case2_pd_cu)):
            res = plan_catalytic_cycle(scheme, page_w=540.0, page_h=720.0, style="ACS 1996")
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            pg = root.find("page")
            self.assertEqual(pg.get("WidthPages"), "1", label)
            self.assertEqual(pg.get("HeightPages"), "1", label)
            self.assertGreaterEqual(res.rect.left, 36.0 - 1e-6, label)
            self.assertLessEqual(res.rect.right, 504.0 + 1e-6, label)
            self.assertEqual(res.fit_scale, 1.0, f"{label} 必须保持原生 BondLength=14.40 pt（fit_scale == 1.0）")

            # 所有 <t> 静态包围盒两两零重叠，且字号保底 >= 6.5 pt
            t_boxes: list[tuple[str, Rect]] = []
            for t in root.findall(".//t"):
                txt = "".join(t.itertext()).strip()
                bb = Rect(*(float(v) for v in t.get("BoundingBox", "0 0 0 0").split()[:4]))
                t_boxes.append((txt, bb))
                for s_el in t.findall("s"):
                    if s_el.get("size"):
                        self.assertGreaterEqual(float(s_el.get("size")), 6.5 - 1e-6, (label, txt))
            for i in range(len(t_boxes)):
                for j in range(i + 1, len(t_boxes)):
                    self.assertFalse(
                        _rects_overlap(t_boxes[i][1], t_boxes[j][1]),
                        f"{label} 静态文本重叠: {t_boxes[i][0]!r} vs {t_boxes[j][0]!r}",
                    )

            # 所有 off_cycle 箭杆采样点与末端四角严格在所有主环外部，且与全部节点、桥接、2D 片段零重叠
            ch_mid = 0.5 * (res.cycle_bounds[0].right + res.cycle_bounds[1].left)
            for arr in root.findall(".//arrow"):
                if arr.get("AngularSize"):
                    continue
                tx, ty = (float(v) for v in arr.get("Tail3D").split()[:2])
                hx, hy = (float(v) for v in arr.get("Head3D").split()[:2])
                if min(tx, hx) <= ch_mid <= max(tx, hx):
                    continue
                for frac in (0.25, 0.50, 0.75, 1.0):
                    sx = tx + (hx - tx) * frac
                    sy = ty + (hy - ty) * frac
                    for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii):
                        self.assertGreater(
                            math.hypot(sx - lcx, sy - lcy),
                            lcr,
                            f"{label} off_cycle 箭杆采样点 ({sx:.1f}, {sy:.1f}) 落入主环内部",
                        )

            frag_boxes = [
                Rect(*(float(v) for v in f.get("BoundingBox").split()[:4]))
                for f in root.findall(".//fragment")
                if f.get("BoundingBox")
            ]
            for oc_box in res.off_cycle_boxes:
                for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii):
                    for px in (oc_box.left, oc_box.right):
                        for py in (oc_box.top, oc_box.bottom):
                            self.assertGreater(
                                math.hypot(px - lcx, py - lcy),
                                lcr,
                                f"{label} off_cycle 角点 ({px:.1f}, {py:.1f}) 落入主环内部",
                            )
                for nb in res.node_boxes:
                    self.assertFalse(_rects_overlap(oc_box, nb, pad=1.0), (label, oc_box, nb))
                for bb in res.bridge_boxes:
                    self.assertFalse(_rects_overlap(oc_box, bb, pad=1.0), (label, oc_box, bb))
                for fb in frag_boxes:
                    self.assertFalse(_rects_overlap(oc_box, fb, pad=1.0), (label, oc_box, fb))

            # Case 1 残余项 A 回归：右环 9 点钟 Ni(I) 二聚体必须位于下半区（远离上方 SET (e-) 桥接象限），垂直分离清晰且箭尖直指目标弧
            if label == "Case1_Ir_Ni":
                ni_cx, ni_cy = res.cycle_centers[1]
                ni_r = res.cycle_radii[1]
                dimer_box = res.off_cycle_boxes[1]
                set_bridge_box = res.bridge_boxes[0]
                self.assertGreater(dimer_box.cy, ni_cy, f"Ni(I) 二聚体应位于右环下半区: dimer={dimer_box}, ni_cy={ni_cy}")
                self.assertLess(set_bridge_box.bottom, dimer_box.top - 20.0, f"Ni(I) 二聚体与上方 SET 桥接垂直分离不足: {set_bridge_box} vs {dimer_box}")
                bridge_arrs = [
                    arr
                    for arr in root.findall(".//arrow")
                    if not arr.get("AngularSize")
                    and min(float(arr.get("Tail3D").split()[0]), float(arr.get("Head3D").split()[0])) <= ch_mid <= max(float(arr.get("Tail3D").split()[0]), float(arr.get("Head3D").split()[0]))
                ]
                self.assertEqual(len(bridge_arrs), 1)
                hx_b, hy_b = (float(v) for v in bridge_arrs[0].get("Head3D").split()[:2])
                # 箭尖紧贴右环左上 SET 还原弧外缘（距圆心距离在 r + [6, 22] pt 范围内，而非悬停半空）
                tip_dist_to_arc = math.hypot(hx_b - ni_cx, hy_b - ni_cy) - ni_r
                self.assertGreaterEqual(tip_dist_to_arc, 5.0, f"SET 箭尖刺入右环弧: {tip_dist_to_arc:.1f}")
                self.assertLessEqual(tip_dist_to_arc, 24.0, f"SET 箭尖距右环目标弧过远（悬空）: {tip_dist_to_arc:.1f}")

            rep = lint_cdxml(res.cdxml, scope="all")
            self.assertEqual(rep.error_count, 0, f"{label} lint errors: {rep.issues}")
            self.assertEqual(rep.warning_count, 0, f"{label} lint warnings: {rep.issues}")

    def test_final_8_bugfixes_prefix_radical_meta_clean_antiparallel_and_tight_branches(self):
        """终轮 8 项精准修复回归：前缀自由基 •CH3、元说明清洗、Pd/Cu 去重+反向平行双箭+弧净空+紧贴支路、Ir/Ni 还原活化+自由基产物一致+紧贴支路。"""
        from chemchat import chem2d
        from chemchat.cycle import CycleSubLoopSpec, _canonical_coupling_label, _clean_cycle_meta_label

        def _rdkit_unit(name: str, smi: str) -> Unit:
            dep = chem2d.depict(smi)
            return Unit(
                mol=Mol2D(dep.mol2d.atoms, dep.mol2d.bonds, name=name),
                smiles=smi,
                source="rdkit",
                is_placeholder=False,
                query=name,
            )

        def _rect_min_dist_to_pts(r: Rect, pts: list[tuple[float, float]]) -> float:
            return min((_min_dist_point_to_rect(px, py, r) for px, py in pts), default=999.0)

        # 1. 前缀自由基点 •CH3 / •Me / •R / •CF3 与预催化剂还原条件上标
        self.assertEqual(_cycle_rich_runs("•CH3"), [("•", FACE_BOLD), ("CH3", FACE_FORMULA)])
        self.assertEqual(_cycle_rich_runs("•Me"), [("•", FACE_BOLD), ("Me", FACE_PLAIN)])
        self.assertEqual(_cycle_rich_runs("•R"), [("•", FACE_BOLD), ("R", FACE_PLAIN)])
        self.assertEqual(_cycle_rich_runs("•CF3"), [("•", FACE_BOLD), ("CF3", FACE_FORMULA)])
        e_runs = _cycle_rich_runs("+ 2 e-, 还原活化")
        self.assertIn(("-", FACE_SUPERSCRIPT), e_runs)
        br_runs = _cycle_rich_runs("+ 2 L, - 2 Br-")
        self.assertIn(("-", FACE_SUPERSCRIPT), br_runs)

        # 2. 中心标题提示词元注释自动清洗（IR 层与排版层均生效，保留合法化学式括号）
        self.assertEqual(_clean_cycle_meta_label("Pd 催化循环（全环统一 L2）"), "Pd 催化循环")
        self.assertEqual(_clean_cycle_meta_label("Pd(0)/Pd(II) 循环 (含 2D 底物)"), "Pd(0)/Pd(II) 循环")
        self.assertEqual(_clean_cycle_meta_label("[Ir(ppy)2(dtbbpy)]+"), "[Ir(ppy)2(dtbbpy)]+")
        ir_clean = CatalyticCycleIR.from_dict(
            {
                "title": "Pd/Cu 双循环（全图统一中文）",
                "cycles": [
                    {
                        "id": "pd",
                        "center_label": "Pd 催化循环（全环统一 L2）",
                        "center_sublabel": "Sonogashira 偶联 (结构一致)",
                        "nodes": ["Pd(0)L2", "Ph-Pd(II)(I)L2"],
                    },
                    {
                        "id": "cu",
                        "center_label": "Cu(I) 循环",
                        "nodes": ["CuI", "Ph-C≡C-Cu"],
                    },
                ],
            }
        )
        self.assertEqual(ir_clean.title, "Pd/Cu 双循环")
        self.assertEqual(ir_clean.cycles[0].center_label, "Pd 催化循环")
        self.assertEqual(ir_clean.cycles[0].center_sublabel, "Sonogashira 偶联")
        self.assertEqual(_canonical_coupling_label("转金属"), "transmetallation")
        self.assertEqual(_canonical_coupling_label("金属转移"), "transmetallation")
        self.assertEqual(_canonical_coupling_label("Transmetallation"), "transmetallation")
        self.assertEqual(_canonical_coupling_label("SET (e-)"), "set")

        # 3. Pd/Cu 双循环：去重内侧转金属/金属转移 + 上下反向平行双箭 + 中央文字弧净空 >= 6 pt + 支路紧贴 <= 22 pt
        pd_cu = CatalyticCycleScheme(
            title="Pd/Cu Sonogashira 双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="pd",
                    direction="cw",
                    center_label="Pd 催化循环（全环统一 L2）",
                    center_sublabel="Sonogashira 偶联",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Pd(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(I)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Pd(II)(C≡CPh)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_rdkit_unit("碘苯", "Ic1ccccc1")])]),
                        CycleEdgeSpec(label="转金属"),
                        CycleEdgeSpec(
                            label="还原消除",
                            leaving=[CycleBranchSpec("out", [_rdkit_unit("二苯乙炔", "c1ccc(C#Cc2ccccc2)cc1")])],
                        ),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="resting",
                            arrow_type="equilibrium",
                            label="Pd(0)L4",
                            sublabel="静息态",
                            reagents=["- 2 L / + 2 L"],
                        )
                    ],
                ),
                CycleSubLoopSpec(
                    id="cu",
                    direction="cw",
                    center_label="Cu(I) 循环",
                    nodes=[CycleNodeSpec(_ph_unit("CuI")), CycleNodeSpec(_ph_unit("Ph-C≡C-Cu"))],
                    edges=[
                        CycleEdgeSpec(
                            label="去质子化",
                            entering=[
                                CycleBranchSpec("in", [_rdkit_unit("苯乙炔", "C#Cc1ccccc1")]),
                                CycleBranchSpec("in", text="Et3N"),
                            ],
                            leaving=[CycleBranchSpec("out", text="Et3NH+ I-")],
                        ),
                        CycleEdgeSpec(label="金属转移"),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="group_exchange",
                    from_cycle=1,
                    from_edge=1,
                    to_cycle=0,
                    to_edge=1,
                    label="金属转移",
                    reagents=["I- 返回 CuI"],
                    units=[_ph_unit("Ph-C≡C-Cu")],
                )
            ],
        )
        res_pd = plan_catalytic_cycle(pd_cu, page_w=540.0, page_h=720.0, style="ACS 1996")
        root_pd = ET.fromstring(extract_xml_header(res_pd.cdxml)[1])
        pg_pd = root_pd.find("page")
        self.assertEqual(pg_pd.get("WidthPages"), "1")
        self.assertEqual(pg_pd.get("HeightPages"), "1")
        self.assertEqual(res_pd.fit_scale, 1.0)
        self.assertGreaterEqual(res_pd.rect.left, 36.0 - 1e-6)
        self.assertLessEqual(res_pd.rect.right, 504.0 + 1e-6)

        pd_t_items = [
            ("".join(t.itertext()).strip(), Rect(*(float(v) for v in t.get("BoundingBox", "0 0 0 0").split()[:4])))
            for t in root_pd.findall(".//t")
        ]
        pd_texts = [txt for txt, _ in pd_t_items]
        self.assertNotIn("Pd 催化循环（全环统一 L2）", pd_texts)
        self.assertIn("Pd 催化循环", pd_texts)
        # 内侧重复的 转金属 / 金属转移 自动去重隐藏，仅中央桥接出现 1 次
        self.assertEqual(pd_texts.count("转金属"), 0)
        self.assertEqual(pd_texts.count("金属转移"), 1)
        # 静态文本框零重叠
        for i in range(len(pd_t_items)):
            for j in range(i + 1, len(pd_t_items)):
                self.assertFalse(
                    _rects_overlap(pd_t_items[i][1], pd_t_items[j][1]),
                    f"Pd/Cu 静态文本重叠: {pd_t_items[i][0]!r} vs {pd_t_items[j][0]!r}",
                )

        # 中央上下反向平行双箭头（1 条向左 + 1 条向右）
        ch_mid_pd = 0.5 * (res_pd.cycle_bounds[0].right + res_pd.cycle_bounds[1].left)
        pd_bridge_arrs = []
        pd_branch_ends: list[tuple[float, float]] = []
        for arr in root_pd.findall(".//arrow"):
            tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
            hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
            if arr.get("AngularSize"):
                acx, acy = (float(v) for v in arr.get("Center3D", "0 0 0").split()[:2])
                ar = math.hypot(tx - acx, ty - acy)
                is_main = any(
                    math.hypot(acx - lcx, acy - lcy) < 0.5 and abs(ar - lcr) < 3.0
                    for (lcx, lcy), lcr in zip(res_pd.cycle_centers, res_pd.cycle_radii)
                )
                if not is_main and all(ar < lcr * 0.7 for lcr in res_pd.cycle_radii):
                    pd_branch_ends.extend([(tx, ty), (hx, hy)])
            elif min(tx, hx) <= ch_mid_pd <= max(tx, hx):
                pd_bridge_arrs.append((tx, ty, hx, hy))
        self.assertEqual(len(pd_bridge_arrs), 2, f"Pd/Cu 中央应渲染上下反向平行双箭头: {pd_bridge_arrs}")
        self.assertTrue(any(hx < tx for tx, _, hx, _ in pd_bridge_arrs), "缺少 Cu->Pd 向左箭头")
        self.assertTrue(any(hx > tx for tx, _, hx, _ in pd_bridge_arrs), "缺少 Pd->Cu 向右箭头")
        self.assertGreaterEqual(abs(pd_bridge_arrs[0][1] - pd_bridge_arrs[1][1]), 12.0)

        # 中央文字距左右环弧线水平净空 >= 6.0 pt
        left_arc_r = res_pd.cycle_centers[0][0] + res_pd.cycle_radii[0]
        right_arc_l = res_pd.cycle_centers[1][0] - res_pd.cycle_radii[1]
        for lbl_c in ("金属转移", "I- 返回 CuI"):
            bb_c = next(bb for txt, bb in pd_t_items if txt == lbl_c)
            self.assertGreaterEqual(bb_c.left - left_arc_r, 6.0, f"{lbl_c} 距左环弧净空不足")
            self.assertGreaterEqual(right_arc_l - bb_c.right, 6.0, f"{lbl_c} 距右环弧净空不足")

        # 右上 苯乙炔/Et3N 与左下 二苯乙炔 距各自支路弧端点紧凑 <= 22 pt
        et3n_bb = next(bb for txt, bb in pd_t_items if txt == "Et3N")
        self.assertLessEqual(_rect_min_dist_to_pts(et3n_bb, pd_branch_ends), 22.0)
        pd_frags = [Rect(*(float(v) for v in f.get("BoundingBox").split()[:4])) for f in root_pd.findall(".//fragment")]
        diphen_frag = min(pd_frags, key=lambda r: r.left)
        self.assertLessEqual(_rect_min_dist_to_pts(diphen_frag, pd_branch_ends), 22.0)
        phen_frag = max(pd_frags, key=lambda r: r.right)
        phen_lbl = next(bb for txt, bb in pd_t_items if txt == "苯乙炔")
        self.assertLessEqual(_rect_min_dist_to_pts(phen_frag.union(phen_lbl), pd_branch_ends), 22.0)
        rep_pd = lint_cdxml(res_pd.cdxml, scope="all")
        self.assertEqual((rep_pd.error_count, rep_pd.warning_count), (0, 0), rep_pd.issues)

        # 4. Ir/Ni 双循环：•CH3 + Ph-Ni(III)(Me)(Br)L2 + Ph-Me + 还原活化两行试剂 + Ni(0)/Ni(I)/Ni(II)/Ni(III) + 紧贴支路 <= 20 pt
        ir_ni = CatalyticCycleScheme(
            title="Ir/Ni 光氧化还原双催化循环",
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Ir(III)")),
                        CycleNodeSpec(_ph_unit("*Ir(III)")),
                        CycleNodeSpec(_ph_unit("Ir(II)")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(
                            label="还原猝灭",
                            entering=[CycleBranchSpec("in", text="D")],
                            leaving=[CycleBranchSpec("out", text="•CH3")],
                        ),
                        CycleEdgeSpec(label="SET 再生"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="Ni 催化循环",
                    center_sublabel="Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                    nodes=[
                        CycleNodeSpec(_ph_unit("Ni(0)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(II)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ph-Ni(III)(Me)(Br)L2")),
                        CycleNodeSpec(_ph_unit("Ni(I)(Br)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", [_rdkit_unit("Ph-Br", "Brc1ccccc1")])]),
                        CycleEdgeSpec(label="自由基加成", entering=[CycleBranchSpec("in", text="•CH3")]),
                        CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", [_rdkit_unit("Ph-Me", "Cc1ccccc1")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- Br-")]),
                    ],
                    off_cycle=[
                        OffCycleBranchSpec(
                            node_index=0,
                            kind="precatalyst",
                            arrow_type="single",
                            label="Ni(II)Br2",
                            sublabel="预催化剂",
                            reagents=["+ 2 e-, 还原活化", "+ 2 L, - 2 Br-"],
                        ),
                        OffCycleBranchSpec(
                            node_index=3,
                            kind="deactivation",
                            arrow_type="single",
                            label="Ni(I) 二聚体",
                            sublabel="失活途径",
                        ),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    coupling_mode="electron_transfer",
                    from_cycle=0,
                    from_edge=2,
                    to_cycle=1,
                    to_edge=3,
                    label="SET (e-)",
                )
            ],
        )
        res_ir = plan_catalytic_cycle(ir_ni, page_w=540.0, page_h=720.0, style="ACS 1996")
        root_ir = ET.fromstring(extract_xml_header(res_ir.cdxml)[1])
        pg_ir = root_ir.find("page")
        self.assertEqual(pg_ir.get("WidthPages"), "1")
        self.assertEqual(pg_ir.get("HeightPages"), "1")
        self.assertEqual(res_ir.fit_scale, 1.0)
        self.assertGreaterEqual(res_ir.rect.left, 36.0 - 1e-6)
        self.assertLessEqual(res_ir.rect.right, 504.0 + 1e-6)

        ir_t_items = [
            ("".join(t.itertext()).strip(), Rect(*(float(v) for v in t.get("BoundingBox", "0 0 0 0").split()[:4])))
            for t in root_ir.findall(".//t")
        ]
        for i in range(len(ir_t_items)):
            for j in range(i + 1, len(ir_t_items)):
                self.assertFalse(
                    _rects_overlap(ir_t_items[i][1], ir_t_items[j][1]),
                    f"Ir/Ni 静态文本重叠: {ir_t_items[i][0]!r} vs {ir_t_items[j][0]!r}",
                )

        # 验证 •CH3 在 CDXML 中渲染为 bold '•' + formula 'CH3'
        ch3_ts = [t for t in root_ir.findall(".//t") if "".join(t.itertext()).strip() == "•CH3"]
        self.assertEqual(len(ch3_ts), 2)
        for ch3_t in ch3_ts:
            runs_xml = [(s.text, s.get("face")) for s in ch3_t.findall("s")]
            self.assertIn(("•", str(FACE_BOLD)), runs_xml)
            self.assertIn(("CH3", str(FACE_FORMULA)), runs_xml)

        ir_branch_ends: list[tuple[float, float]] = []
        for arr in root_ir.findall(".//arrow"):
            if not arr.get("AngularSize"):
                continue
            tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
            hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
            acx, acy = (float(v) for v in arr.get("Center3D", "0 0 0").split()[:2])
            ar = math.hypot(tx - acx, ty - acy)
            is_main = any(
                math.hypot(acx - lcx, acy - lcy) < 0.5 and abs(ar - lcr) < 3.0
                for (lcx, lcy), lcr in zip(res_ir.cycle_centers, res_ir.cycle_radii)
            )
            if not is_main and all(ar < lcr * 0.7 for lcr in res_ir.cycle_radii):
                ir_branch_ends.extend([(tx, ty), (hx, hy)])

        for br_txt in ("D", "•CH3", "- Br-"):
            for txt, bb in ir_t_items:
                if txt == br_txt:
                    self.assertLessEqual(_rect_min_dist_to_pts(bb, ir_branch_ends), 20.0, f"Ir/Ni {br_txt} 距弧端过远")
        ir_frags = [Rect(*(float(v) for v in f.get("BoundingBox").split()[:4])) for f in root_ir.findall(".//fragment")]
        ph_me_frag = max(ir_frags, key=lambda r: r.bottom)
        self.assertLessEqual(_rect_min_dist_to_pts(ph_me_frag, ir_branch_ends), 20.0)
        rep_ir = lint_cdxml(res_ir.cdxml, scope="all")
        self.assertEqual((rep_ir.error_count, rep_ir.warning_count), (0, 0), rep_ir.issues)


if __name__ == "__main__":
    unittest.main()

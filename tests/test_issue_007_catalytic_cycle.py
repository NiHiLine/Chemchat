"""ISSUE-007 催化循环与反应机理模板（Catalytic Cycle Builder）专项回归测试。"""
import json
import math
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml_read import content_bounds
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    plan_catalytic_cycle,
)
from chemchat.driver.port import NotAvailable
from chemchat.driver.session import DrawSession, LiveUnavailable
from chemchat.filemode import write_cycle_file_mode
from chemchat.ir import CatalyticCycleIR, IRValidationError, cycle_from_plan
from chemchat.model import Mol2D, Rect
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.runner import Runner
from chemchat.ui.controller import PanelController

from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, chain, make_fake_port


def _struct_unit(n_carbons: int, name: str, smiles: str = "CC") -> Unit:
    return Unit(mol=chain(n_carbons, name), smiles=smiles, source="test", is_placeholder=False, query=name)


def _ph_unit(name: str) -> Unit:
    return Unit(mol=Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _sample_arc_points(arrow_el: ET.Element, steps: int = 16) -> list[tuple[float, float]]:
    cx, cy = (float(v) for v in arrow_el.get("Center3D", "0 0 0").split()[:2])
    tx, ty = (float(v) for v in arrow_el.get("Tail3D", "0 0 0").split()[:2])
    r = math.hypot(tx - cx, ty - cy)
    start_ang = math.atan2(ty - cy, tx - cx)
    sweep_rad = math.radians(float(arrow_el.get("AngularSize", "0")) / 10.0)
    return [
        (
            cx + r * math.cos(start_ang + sweep_rad * (k / steps)),
            cy + r * math.sin(start_ang + sweep_rad * (k / steps)),
        )
        for k in range(steps + 1)
    ]


class TestCatalyticCycleIR(unittest.TestCase):
    def test_valid_3_to_8_nodes_and_default_edges(self):
        ir = CatalyticCycleIR.from_dict(
            {
                "nodes": ["Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-R"],
                "direction": "顺时针",
                "center_label": "Suzuki Cycle",
            }
        )
        self.assertEqual(ir.direction, "cw")
        self.assertEqual(len(ir.nodes), 3)
        self.assertEqual(len(ir.edges), 3)
        self.assertTrue(ir.nodes[0].species.placeholder)

    def test_fewer_than_3_nodes_raises(self):
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict({"nodes": ["A", "B"]})

    def test_mismatched_edges_raises(self):
        with self.assertRaises(IRValidationError):
            CatalyticCycleIR.from_dict({"nodes": ["A", "B", "C"], "edges": [{"label": "step1"}]})

    def test_ccw_aliases_and_branches_parsing(self):
        plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "direction": "逆时针",
                "nodes": [
                    {"name": "Pd(0)L2", "placeholder": True, "label": "I"},
                    {"name": "Ar-Pd(II)-Br", "placeholder": True, "label": "II"},
                    {"name": "Ar-Pd(II)-Ar'", "placeholder": True, "label": "III"},
                ],
                "edges": [
                    {
                        "label": "Oxidative addition",
                        "entering": [{"name": "bromobenzene", "smiles": "Brc1ccccc1"}],
                    },
                    {
                        "label": "Transmetalation",
                        "branches": [
                            {"direction": "in", "text": "Ar'B(OH)2"},
                            {"direction": "out", "text": "B(OH)3"},
                        ],
                    },
                    {
                        "label": "Reductive elimination",
                        "leaving": [{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}],
                    },
                ],
            },
        }
        ir = cycle_from_plan(plan)
        self.assertIsNotNone(ir)
        self.assertEqual(ir.direction, "ccw")
        self.assertEqual(len(ir.edges[0].entering), 1)
        self.assertEqual(len(ir.edges[1].entering), 1)
        self.assertEqual(len(ir.edges[1].leaving), 1)
        self.assertEqual(len(ir.edges[2].leaving), 1)


class TestCatalyticCycleLayout(unittest.TestCase):
    def test_cw_and_ccw_angular_order_and_zero_overlap(self):
        for n in (3, 4, 5, 6, 8):
            nodes = [CycleNodeSpec(_struct_unit(4 + (i % 3), f"Int-{i + 1}")) for i in range(n)]
            res_cw = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, direction="cw"))
            res_ccw = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, direction="ccw"))

            # CW 角度递增，CCW 角度递减（CDXML y 轴向下）
            for i in range(n - 1):
                self.assertGreater(res_cw.node_angles[i + 1], res_cw.node_angles[i])
                self.assertLess(res_ccw.node_angles[i + 1], res_ccw.node_angles[i])

            # 任意两节点核心包围盒零重叠
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = res_cw.node_boxes[i], res_cw.node_boxes[j]
                    overlap = not (a.right <= b.left or b.right <= a.left or a.bottom <= b.top or b.bottom <= a.top)
                    self.assertFalse(overlap, f"n={n} 时节点 {i} 与 {j} 重叠: {a} vs {b}")

            self.assertGreaterEqual(res_cw.rect.left, 36.0 - 1e-6)
            self.assertEqual(res_cw.warnings, [])

    def test_trim_angle_prevents_arrow_piercing_asymmetric_structures(self):
        nodes = [
            CycleNodeSpec(_struct_unit(10, "Long-Chain-A")),
            CycleNodeSpec(_ph_unit("Pd(0)L2")),
            CycleNodeSpec(_struct_unit(8, "Long-Chain-B")),
            CycleNodeSpec(_ph_unit("Ar-Pd-X")),
        ]
        res = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, direction="cw"))
        root = ET.fromstring(res.cdxml)
        pages = root.findall("page")
        self.assertEqual(len(pages), 1)
        top_groups = [c for c in pages[0] if c.tag == "group"]
        self.assertEqual(len(top_groups), 1)

        # 前 4 个 <arrow> 为环上主弧形箭头
        arrows = root.findall(".//arrow")
        self.assertEqual(len(arrows), 4)
        for arr in arrows:
            pts = _sample_arc_points(arr)
            for px, py in pts:
                for nbox in res.node_boxes:
                    inside = (nbox.left - 4.0) <= px <= (nbox.right + 4.0) and (nbox.top - 4.0) <= py <= (nbox.bottom + 4.0)
                    self.assertFalse(inside, f"弧形箭头采样点 ({px:.1f}, {py:.1f}) 刺入节点包围盒 {nbox}")

    def test_outward_branches_and_outward_labels(self):
        nodes = [
            CycleNodeSpec(_ph_unit("Pd(0)L2"), outer_label="I"),
            CycleNodeSpec(_struct_unit(4, "Intermediate-II")),
            CycleNodeSpec(_ph_unit("Ar-Pd(II)-R"), outer_label="III"),
            CycleNodeSpec(_struct_unit(3, "Intermediate-IV")),
        ]
        edges = [
            CycleEdgeSpec(
                label="Oxidative addition",
                entering=[CycleBranchSpec("in", [_struct_unit(4, "Ar-Br", "Brc1ccccc1")])],
            ),
            CycleEdgeSpec(
                label="Transmetalation",
                entering=[CycleBranchSpec("in", text="R-B(OH)2")],
                leaving=[CycleBranchSpec("out", text="B(OH)3")],
            ),
            CycleEdgeSpec(
                label="Reductive elimination",
                leaving=[CycleBranchSpec("out", [_struct_unit(5, "Ar-R", "c1ccccc1C")])],
            ),
            CycleEdgeSpec(label="Regeneration", arrow_type="equilibrium"),
        ]
        res = plan_catalytic_cycle(
            CatalyticCycleScheme(
                nodes=nodes,
                edges=edges,
                direction="cw",
                title="Suzuki Coupling",
                center_label="Pd Cycle",
            )
        )
        root = ET.fromstring(res.cdxml)
        # 4 个主弧（含 1 个 equilibrium 双弧 -> 5 个）+ 3 条边有支路 -> 共 8 个 <arrow>
        arrows = root.findall(".//arrow")
        self.assertEqual(len(arrows), 8)
        # 非占位符结构：2 个环上节点 + 2 个支路物种 = 4 个 <fragment>
        frags = root.findall(".//fragment")
        self.assertEqual(len(frags), len(res.drawn_units))
        self.assertEqual(len(res.drawn_units), 4)

    def test_gt_8_nodes_auto_expands_radius_and_emits_warning(self):
        nodes_8 = [CycleNodeSpec(_ph_unit(f"Cat-{i}")) for i in range(8)]
        nodes_10 = [CycleNodeSpec(_ph_unit(f"Cat-{i}")) for i in range(10)]
        res8 = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes_8))
        res10 = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes_10))

        self.assertGreater(res10.radius, res8.radius)
        self.assertTrue(any("10" in w and "半径" in w for w in res10.warnings))


class TestCatalyticCycleSessionAndRunner(unittest.TestCase):
    def _build_scheme(self, n: int = 4) -> CatalyticCycleScheme:
        nodes = [
            CycleNodeSpec(_struct_unit(4, f"S-{i}") if i % 2 == 0 else _ph_unit(f"Pd-{i}"))
            for i in range(n)
        ]
        edges = [
            CycleEdgeSpec(
                label=f"Step {i + 1}",
                entering=[CycleBranchSpec("in", text="Sub")] if i == 0 else [],
            )
            for i in range(n)
        ]
        return CatalyticCycleScheme(nodes=nodes, edges=edges, direction="cw")

    def test_single_transaction_insert_clamp_and_pages_poster_expansion(self):
        for drawing_space in (0, 1):
            app = FakeApp(recenter=(270.0, 360.0), drawing_space=drawing_space)
            port = make_fake_port(app)
            session = DrawSession(port, checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units])
            scheme = self._build_scheme(9)
            rep = session.draw_cycle(scheme, RenderOptions())

            doc = app.ActiveDocument
            self.assertEqual(len(doc.puts), 1)
            self.assertEqual(rep.drawn, 9)
            self.assertTrue(any("9" in w for w in rep.warnings))
            exported = port.export_cdxml()
            bounds = content_bounds(exported)
            self.assertIsNotNone(bounds)
            self.assertGreaterEqual(bounds.left, 35.0)
            self.assertGreaterEqual(doc.Width, bounds.right)
            self.assertGreaterEqual(doc.Height, bounds.bottom)
            port.close()

    def test_one_step_undo_restores_previous_canvas(self):
        app = FakeApp()
        port = make_fake_port(app)
        port.attach()
        baseline_xml = (
            '<CDXML><page id="1" BoundingBox="0 0 540 720">'
            '<group id="2"><t id="3" p="100 100" BoundingBox="90 90 140 110">'
            '<s font="3" size="10" face="0">Existing</s></t></group></page></CDXML>'
        )
        port.restore_snapshot(baseline_xml)
        before_export = port.export_cdxml()
        port.close()

        def _fake_plan(req, api_key, model, log=None, **kw):
            return {
                "text": "ok",
                "plan": {
                    "action": "draw_catalytic_cycle",
                    "draw_catalytic_cycle": {
                        "direction": "cw",
                        "nodes": ["Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-R"],
                    },
                    "notes": "催化循环测试",
                },
            }

        cfg = {"api_key": "sk-test", "use_pubchem": False}
        runner = Runner(
            cfg,
            port_factory=lambda: make_fake_port(app),
            plan_fn=_fake_plan,
            checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
        )
        view = FakeView()
        ctrl = PanelController(
            view,
            cfg,
            runner_factory=lambda _cfg, _emit: runner,
            thread_factory=SyncThread,
        )
        ctrl.submit("画一个三步催化循环")
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertGreater(len(app.ActiveDocument.groups), 1)

        ctrl.undo()
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 0)
        restored = make_fake_port(app)
        restored.attach()
        after_undo = restored.export_cdxml()
        restored.close()
        self.assertEqual(len(ET.fromstring(after_undo).findall(".//group")), len(ET.fromstring(before_export).findall(".//group")))

    def test_offline_file_fallback_has_full_xml_header(self):
        scheme = self._build_scheme(4)
        with tempfile.TemporaryDirectory() as tmp:
            path, xml = write_cycle_file_mode(scheme, RenderOptions(), tmp)
            self.assertTrue(pathlib.Path(path).exists())
            self.assertTrue(xml.startswith("<?xml"))
            self.assertIn("<!DOCTYPE CDXML", xml)
            root = ET.fromstring(xml.split("<!DOCTYPE CDXML SYSTEM \"http://www.cambridgesoft.com/xml/cdxml.dtd\" >\n", 1)[1])
            self.assertEqual(len(root.findall(".//arrow")), 5)

        def _unavailable_port():
            raise NotAvailable("no com")

        def _fake_plan(req, api_key, model, log=None, **kw):
            return {
                "text": "ok",
                "plan": {
                    "action": "draw_catalytic_cycle",
                    "draw_catalytic_cycle": {
                        "direction": "ccw",
                        "nodes": ["Cat-A", "Cat-B", "Cat-C", "Cat-D"],
                    },
                },
            }

        with tempfile.TemporaryDirectory() as tmp2:
            runner = Runner(
                {"use_pubchem": False, "out_dir": tmp2},
                port_factory=_unavailable_port,
                plan_fn=_fake_plan,
                checker=lambda units, cdxml, fb: [],
                open_file_fn=lambda p: False,
            )
            res = runner.run("逆时针四步催化循环", "sk-test")
            self.assertTrue(res.ok)
            self.assertEqual(res.mode, "file")
            self.assertTrue(pathlib.Path(res.file).exists())

    def test_agent_plan_tool_dispatch(self):
        calls = []

        def _fake_chat(msgs, k, m, tools, **kw):
            calls.append(len(msgs))
            return {
                "choices": [
                    {
                        "message": {
                            "content": "已规划 Suzuki 催化循环",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "draw_catalytic_cycle",
                                        "arguments": json.dumps(
                                            {
                                                "direction": "cw",
                                                "nodes": [
                                                    {"name": "Pd(0)L2", "placeholder": True},
                                                    {"name": "Ar-Pd(II)-Br", "placeholder": True},
                                                    {"name": "Ar-Pd(II)-Ar'", "placeholder": True},
                                                ],
                                                "notes": "Suzuki cycle",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

        out = agent.plan("画一个 Suzuki 催化循环", "sk-test", chat_fn=_fake_chat)
        self.assertEqual(out["plan"]["action"], "draw_catalytic_cycle")
        self.assertEqual(len(out["plan"]["draw_catalytic_cycle"]["nodes"]), 3)


if __name__ == "__main__":
    unittest.main()

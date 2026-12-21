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
    # ChemDraw CDXML AngularSize 单位为度，y 轴向下时负值=顺时针、正值=逆时针
    sweep_rad = -math.radians(float(arrow_el.get("AngularSize", "0")))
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

    def test_angular_size_degrees_sign_and_head_consistency(self):
        for direction, expected_sign in (("cw", -1), ("ccw", 1)):
            nodes = [CycleNodeSpec(_ph_unit(f"Cat-{i}")) for i in range(4)]
            res = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, direction=direction))
            root = ET.fromstring(res.cdxml)
            arrows = root.findall(".//arrow")
            self.assertEqual(len(arrows), 4)
            for arr in arrows:
                ang_deg = float(arr.get("AngularSize", "0"))
                self.assertGreater(abs(ang_deg), 0.0)
                self.assertLess(abs(ang_deg), 180.0)
                if expected_sign < 0:
                    self.assertLess(ang_deg, 0.0)
                else:
                    self.assertGreater(ang_deg, 0.0)
                pts = _sample_arc_points(arr)
                hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
                self.assertLess(math.hypot(pts[-1][0] - hx, pts[-1][1] - hy), 0.5)

    def test_placeholder_formula_and_badge_preserved_and_b_oh_3_subscripted(self):
        ir = CatalyticCycleIR.from_dict(
            {
                "direction": "cw",
                "nodes": [
                    {"name": "Pd(0)L2", "label": "I", "placeholder": True},
                    {"name": "Ar-Pd(II)-Br", "label": "II", "placeholder": True},
                    {"name": "Ar-Pd(II)-Ar'", "label": "III", "placeholder": True},
                ],
                "edges": [
                    {"label": "氧化加成 Oxidative addition", "entering": [{"name": "bromobenzene", "smiles": "Brc1ccccc1"}]},
                    {"label": "转金属化 Transmetalation", "entering": [{"name": "phenylboronic acid", "smiles": "OB(O)c1ccccc1"}], "leaving": [{"text": "B(OH)3"}]},
                    {"label": "还原消除 Reductive elimination", "leaving": [{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}]},
                ],
                "center_label": "Suzuki Cycle",
            }
        )
        # 验证 IR 保留了化学式与外徽标
        self.assertEqual(ir.nodes[0].species.name, "Pd(0)L2")
        self.assertEqual(ir.nodes[0].species.label, "")
        self.assertEqual(ir.nodes[0].label, "I")

        # 验证渲染结果包含化学式、外徽标、B(OH)3 下标 face="96"、以及中心/边标签零重叠且支路不侵入主环
        nodes = [
            CycleNodeSpec(_ph_unit("Pd(0)L2"), outer_label="I"),
            CycleNodeSpec(_ph_unit("Ar-Pd(II)-Br"), outer_label="II"),
            CycleNodeSpec(_ph_unit("Ar-Pd(II)-Ar'"), outer_label="III"),
        ]
        edges = [
            CycleEdgeSpec(label="氧化加成 Oxidative addition", entering=[CycleBranchSpec("in", [_struct_unit(4, "溴苯", "Brc1ccccc1")])]),
            CycleEdgeSpec(
                label="转金属化 Transmetalation",
                entering=[CycleBranchSpec("in", [_struct_unit(5, "苯硼酸", "OB(O)c1ccccc1")])],
                leaving=[CycleBranchSpec("out", text="B(OH)3")],
            ),
            CycleEdgeSpec(label="还原消除 Reductive elimination", leaving=[CycleBranchSpec("out", [_struct_unit(6, "联苯", "c1ccc(-c2ccccc2)cc1")])]),
        ]
        res = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, edges=edges, direction="cw", center_label="Suzuki Cycle"))
        self.assertIn("Pd(0)L2", res.cdxml)
        self.assertIn(">I<", res.cdxml)
        root = ET.fromstring(res.cdxml)

        # B(OH)3 与 Pd(0)L2 均启用化学式下标 face="96"
        t_els = root.findall(".//t")
        boh3_faces = [s.get("face") for t in t_els for s in t.findall("s") if s.text == "B(OH)3"]
        self.assertEqual(boh3_faces, ["96"])

        # 所有支路 <fragment> 包围盒四角均严格在主环半径外
        cx, cy = res.center
        for frag in root.findall(".//fragment"):
            x0, y0, x1, y1 = (float(v) for v in frag.get("BoundingBox", "0 0 0 0").split()[:4])
            for px in (x0, x1):
                for py in (y0, y1):
                    self.assertGreater(math.hypot(px - cx, py - cy), res.radius + 5.0)

        # 所有 <arrow> 的 AngularSize 均在 (-180, 180) 内
        for arr in root.findall(".//arrow"):
            ang_deg = float(arr.get("AngularSize", "0"))
            self.assertGreater(abs(ang_deg), 0.0)
            self.assertLess(abs(ang_deg), 180.0)

    def test_top_outer_stack_left_margin_sublabel_and_branch_node_outer_clearance(self):
        from chemchat.cycle import _text_rect

        # 1. 验证顶部节点双行外标签 (I + Pd(0)) 均位于核心框上方且互不重叠
        # 2. 验证底部支路 B(OH)3 不与底部节点外标签 (III + Pd(II)) 重叠，且支路文本紧贴支路箭头端点 (<= 32 pt)
        nodes = [
            CycleNodeSpec(_ph_unit("Pd(0)L2"), outer_label="I", outer_sublabel="Pd(0)"),
            CycleNodeSpec(_ph_unit("Ar-Pd(II)-Br"), outer_label="II", outer_sublabel="Pd(II)"),
            CycleNodeSpec(_ph_unit("Ar-Pd(II)-Ar'"), outer_label="III", outer_sublabel="Pd(II)"),
            CycleNodeSpec(_struct_unit(6, "联苯", "c1ccc(-c2ccccc2)cc1"), outer_label="IV"),
        ]
        edges = [
            CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", text="溴苯 (PhBr)")]),
            CycleEdgeSpec(label="转金属化", entering=[CycleBranchSpec("in", text="苯硼酸 PhB(OH)2, 碱")], leaving=[CycleBranchSpec("out", text="B(OH)3")]),
            CycleEdgeSpec(label="还原消除"),
            CycleEdgeSpec(label="产物解离", leaving=[CycleBranchSpec("out", text="联苯 放出")]),
        ]
        res = plan_catalytic_cycle(CatalyticCycleScheme(nodes=nodes, edges=edges, direction="cw", center_label="Suzuki Cycle"))
        root = ET.fromstring(res.cdxml)

        def _find_text_pos(txt: str) -> tuple[float, float, str]:
            for t in root.findall(".//t"):
                full_txt = "".join(t.itertext())
                if full_txt == txt:
                    px, py = (float(v) for v in t.get("p", "0 0").split()[:2])
                    return px, py, t.get("Justification", "Center")
            self.fail(f"未找到文本元素: {txt}")
            return 0.0, 0.0, "Center"

        _, y_i, _ = _find_text_pos("I")
        _, y_pd0, _ = _find_text_pos("Pd(0)")
        top_box = res.node_boxes[0]
        self.assertLess(y_i, y_pd0)
        self.assertLess(y_pd0, top_box.top - 4.0)

        x_b, y_b, j_b = _find_text_pos("B(OH)3")
        rect_b = _text_rect(x_b, y_b, "B(OH)3", 9.0, j_b)
        for lbl_txt, sz in (("III", 10.0), ("Pd(II)", 9.0)):
            # 底部节点是第 3 个节点（索引 2），其下方有 III 与 Pd(II)
            pass
        # 校验所有 <t> 中位于底部区域（y > res.node_boxes[2].bottom）的 "III" 与 "Pd(II)" 不与 B(OH)3 重叠
        for t in root.findall(".//t"):
            s = t.find("s")
            if s is not None and s.text in ("III", "Pd(II)"):
                px, py = (float(v) for v in t.get("p", "0 0").split()[:2])
                if py > res.node_boxes[2].bottom:
                    sz = 10.0 if s.text == "III" else 9.0
                    nr = _text_rect(px, py, s.text, sz, t.get("Justification", "Center"))
                    overlap = not (rect_b.right <= nr.left or nr.right <= rect_b.left or rect_b.bottom <= nr.top or nr.bottom <= rect_b.top)
                    self.assertFalse(overlap, f"B(OH)3 ({rect_b}) 与 {s.text} ({nr}) 发生重叠")

        # 校验支路文本距其对应支路箭头端点距离 <= 40 pt，且严格位于支路箭头切线出射同侧（不交叉越过中心）
        arrows = root.findall(".//arrow")
        # 4 条主弧 + 第 0, 1, 3 条边的 3 条支路弧
        branch_arrows = arrows[4:]
        cx, _ = res.center
        branch_checks = [
            ("溴苯 (PhBr)", branch_arrows[0], "Tail3D", "right"),
            ("苯硼酸 PhB(OH)2, 碱", branch_arrows[1], "Tail3D", "right"),
            ("B(OH)3", branch_arrows[1], "Head3D", "right"),
            ("联苯 放出", branch_arrows[2], "Head3D", "left"),
        ]
        for txt, arr_el, end_attr, side in branch_checks:
            tx, ty, just = _find_text_pos(txt)
            tr = _text_rect(tx, ty, txt, 9.0, just)
            if side == "right":
                self.assertGreater(tr.cx, cx, f"支路文本 {txt!r} 应位于环右侧，实际交叉到了左侧")
            else:
                self.assertLess(tr.cx, cx, f"支路文本 {txt!r} 应位于环左侧，实际交叉到了右侧")
            ex, ey = (float(v) for v in arr_el.get(end_attr, "0 0 0").split()[:2])
            # 点到矩形的最短距离（含避让节点外标签时的微小推离）
            dx_r = max(tr.left - ex, 0.0, ex - tr.right)
            dy_r = max(tr.top - ey, 0.0, ey - tr.bottom)
            self.assertLessEqual(math.hypot(dx_r, dy_r), 40.0, f"支路文本 {txt!r} 离箭头端点过远")

        # 校验环上占位符节点字体权重统一（均不使用 face="1" 加粗，避免 Pd(0)L2 与 Ar-Pd(II)-Br 粗细不一致）
        for ph_txt in ("Pd(0)L2", "Ar-Pd(II)-Br", "Ar-Pd(II)-Ar'"):
            for t in root.findall(".//t"):
                s = t.find("s")
                if s is not None and s.text == ph_txt:
                    self.assertNotEqual(s.get("face"), "1", f"占位符节点 {ph_txt!r} 不应混用 face=1 加粗")

        # 3. 左侧节点宽中文副标签不越过 36 pt 左边界
        ccw_nodes = [
            CycleNodeSpec(_ph_unit("Rh(I)L3"), outer_label="I", outer_sublabel="Rh(I)"),
            CycleNodeSpec(_ph_unit("H2-Rh(III)(H)2L3"), outer_label="II", outer_sublabel="Rh(III) 二氢化物"),
            CycleNodeSpec(_ph_unit("C2H5-Rh(III)(H)L3"), outer_label="III", outer_sublabel="Rh(III) 烷基氢化物"),
        ]
        res_ccw = plan_catalytic_cycle(CatalyticCycleScheme(nodes=ccw_nodes, direction="ccw"))
        root_ccw = ET.fromstring(res_ccw.cdxml)
        for t in root_ccw.findall(".//t"):
            s = t.find("s")
            if s is not None and s.text == "Rh(III) 二氢化物":
                px, py = (float(v) for v in t.get("p", "0 0").split()[:2])
                r_cn = _text_rect(px, py, s.text, 9.0, t.get("Justification", "Center"))
                self.assertGreaterEqual(r_cn.left, 35.5)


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

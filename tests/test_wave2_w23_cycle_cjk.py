"""Wave 2.3 (W2.3) 专项回归测试：催化循环 v3 全局避障求解器 + 根除全部 6 条中文标签覆盖泄漏路径。"""
from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

try:
    from tests import fakecom
    from tests import golden_auditor as ga
    from tests.helpers import FakeView, SyncThread, make_fake_port
except ImportError:
    import fakecom  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread, make_fake_port  # type: ignore[no-redef]

from chemchat import agent, chem2d, compounds
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
    OffCycleBranchSpec,
    plan_catalytic_cycle,
)
from chemchat.ir import (
    EditCanvasIR,
    PatchOperationIR,
    SpeciesIR,
    cycle_from_plan,
    mechanism_from_plan,
    pathway_from_plan,
)
from chemchat.linter import lint_cdxml
from chemchat.memory import (
    EntityRecord,
    IRSnapshot,
    SessionMemory,
    backfill_compounds_plan,
    backfill_cycle_plan,
    backfill_mechanism_plan,
    backfill_reaction_plan,
    expand_species_with_aliases,
)
from chemchat.model import Mol2D
from chemchat.options import RenderOptions
from chemchat.patcher import apply_patch_to_cdxml
from chemchat.prepare import Unit, prepare_units
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.cdxml import CJK_FONT_NAME
from chemchat.ui.controller import PanelController


def _u_ph(name: str) -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _u_smi(smi: str, name: str = "") -> Unit:
    dep = chem2d.depict(smi, name=name)
    return Unit(dep.mol2d, smiles=smi, source="rdkit", is_placeholder=False, query=name)


def _gf06_scheme(*, with_precatalyst: bool = False) -> CatalyticCycleScheme:
    off_cycle = (
        [
            OffCycleBranchSpec(
                node_index=0,
                kind="precatalyst",
                arrow_type="single",
                label="Pd(OAc)2",
                sublabel="预催化剂",
                reagents=["+ 2 L"],
            )
        ]
        if with_precatalyst
        else []
    )
    return CatalyticCycleScheme(
        nodes=[
            CycleNodeSpec(_u_ph("Pd(0)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(Br)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(R)L2")),
        ],
        edges=[
            CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", text="Ar-Br")]),
            CycleEdgeSpec(label="转金属", entering=[CycleBranchSpec("in", text="R-B(OH)2")]),
            CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", text="Ar-R")]),
        ],
        off_cycle=off_cycle,
        center_label="Suzuki 偶联",
        center_sublabel="Pd(0)/Pd(II)",
    )


def _gf07_scheme(*, with_precatalyst: bool = False) -> CatalyticCycleScheme:
    ni_off = (
        [
            OffCycleBranchSpec(
                node_index=0,
                kind="precatalyst",
                arrow_type="single",
                label="Ni(II)Br2",
                sublabel="预催化剂",
                reagents=["+ 2 L, - 2 Br-"],
            )
        ]
        if with_precatalyst
        else []
    )
    return CatalyticCycleScheme(
        cycles=[
            CycleSubLoopSpec(
                id="ir",
                direction="ccw",
                center_label="光氧化还原循环",
                center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                nodes=[
                    CycleNodeSpec(_u_ph("Ir(III)")),
                    CycleNodeSpec(_u_ph("*Ir(III)")),
                    CycleNodeSpec(_u_ph("Ir(II)")),
                ],
                edges=[
                    CycleEdgeSpec(label="光激发", reagents=["hν"]),
                    CycleEdgeSpec(
                        label="还原猝灭",
                        entering=[CycleBranchSpec("in", text="R-BF3K")],
                        leaving=[CycleBranchSpec("out", text="R•")],
                    ),
                    CycleEdgeSpec(label="SET 再生"),
                ],
            ),
            CycleSubLoopSpec(
                id="ni",
                direction="cw",
                center_label="镍催化循环",
                center_sublabel="Ni(0)/Ni(II)/Ni(III)",
                nodes=[
                    CycleNodeSpec(_u_ph("Ni(0)L2")),
                    CycleNodeSpec(_u_ph("Ar-Ni(II)(Br)L2")),
                    CycleNodeSpec(_u_ph("Ar-Ni(III)(R)(Br)L2")),
                    CycleNodeSpec(_u_ph("Ni(I)(Br)L2")),
                ],
                edges=[
                    CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u_smi("Ic1ccccc1", "碘苯")])]),
                    CycleEdgeSpec(label="自由基加成", entering=[CycleBranchSpec("in", text="R•")]),
                    CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u_smi("Cc1ccccc1", "甲苯")])]),
                    CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- Br-")]),
                ],
                off_cycle=ni_off,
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


def _branch_arrow_metrics(arr: ET.Element) -> dict[str, float]:
    acx, acy = (float(v) for v in arr.get("Center3D", "0 0 0").split()[:2])
    tx, ty = (float(v) for v in arr.get("Tail3D", "0 0 0").split()[:2])
    hx, hy = (float(v) for v in arr.get("Head3D", "0 0 0").split()[:2])
    ang = float(arr.get("AngularSize", "0"))
    r = math.hypot(tx - acx, ty - acy)
    chord = math.hypot(hx - tx, hy - ty)
    sag = 0.5 * chord * math.tan(math.radians(abs(ang)) / 4.0)
    t_ang = math.atan2(ty - acy, tx - acx)
    h_ang = math.atan2(hy - acy, hx - acx)
    d_ang = (h_ang - t_ang + math.pi) % (2.0 * math.pi) - math.pi
    sgn = 1.0 if d_ang > 0.0 else -1.0
    rx, ry = (hx - acx) / (r or 1.0), (hy - acy) / (r or 1.0)
    fwd_x, fwd_y = -sgn * ry, sgn * rx
    return {
        "acx": acx,
        "acy": acy,
        "tx": tx,
        "ty": ty,
        "hx": hx,
        "hy": hy,
        "r": r,
        "ang": ang,
        "chord": chord,
        "sag_ratio": sag / (chord or 1.0),
        "fwd_x": fwd_x,
        "fwd_y": fwd_y,
    }


def _leaving_tip_alignment(tip_x: float, tip_y: float, fwd_x: float, fwd_y: float, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    vx, vy = cx - tip_x, cy - tip_y
    vlen = math.hypot(vx, vy) or 1.0
    cos_a = max(-1.0, min(1.0, (vx * fwd_x + vy * fwd_y) / vlen))
    ang_dev = math.degrees(math.acos(cos_a))
    dx = max(bbox[0] - tip_x, 0.0, tip_x - bbox[2])
    dy = max(bbox[1] - tip_y, 0.0, tip_y - bbox[3])
    return ang_dev, math.hypot(dx, dy)


class TestW23GF07DualCycleClearanceAndPalette(unittest.TestCase):
    """W2.3 GF-07 双催化循环全局避障、正交桥接、Okabe–Ito 配色、硬字号底线与支路贴附。"""

    def test_gf07_orthogonal_bridge_zero_overlap_palette_and_leaving_branch(self):
        res = plan_catalytic_cycle(_gf07_scheme(), page_w=540.0, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        pg = root.find("page")

        # 1. 正交水平桥接（SET (e⁻) |tilt| <= 0.5°）、0.0 pt² 重叠、单页宽 <= 504 pt
        tilt = ga.audit_straight_arrow_tilt(res.cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, f"GF-07 直桥接箭头存在倾斜: {tilt}")
        self.assertLessEqual(tilt.max_tilt_deg, 0.5)

        ov = ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, f"GF-07 存在文本重叠: {ov.overlaps}")
        self.assertEqual(ov.max_overlap_area_pt2, 0.0)

        pb = ga.audit_page_and_bounds(res.cdxml)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pg.get("WidthPages"), "1")
        self.assertLessEqual(res.rect.width, 504.0)
        self.assertLessEqual(res.rect.right, 504.5)
        self.assertGreaterEqual(res.cycle_bounds[1].left - res.cycle_bounds[0].right, 0.35 * 14.4)

        # 2. 卫生与字号硬底线（次级 >= 8.0 pt，物种 >= 9.0 pt）
        self.assertTrue(ga.audit_scheme_hygiene(res.cdxml).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(res.cdxml).passed)
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        self.assertEqual(lint_cdxml(res.cdxml, scope="all").error_count, 0)

        all_sizes = [float(s.get("size")) for s in root.findall(".//t/s") if s.get("size")]
        self.assertGreaterEqual(min(all_sizes), 8.0)
        node_texts = {"Ir(III)", "*Ir(III)", "Ir(II)", "Ni(0)L2", "Ar-Ni(II)(Br)L2", "Ar-Ni(III)(R)(Br)L2", "Ni(I)(Br)L2"}
        for t in root.findall(".//t"):
            txt = "".join(t.itertext()).strip()
            if txt in node_texts:
                for s in t.findall("s"):
                    self.assertGreaterEqual(float(s.get("size") or "0"), 9.0, txt)

        # 真减号 − 且默认无多余 11 pt 顶部标题
        texts = ["".join(t.itertext()).strip() for t in root.findall(".//t")]
        self.assertIn("SET (e\u2212)", texts)
        self.assertIn("\u2212 Br\u2212", texts)
        self.assertIn("碘苯", texts)
        self.assertIn("甲苯", texts)
        self.assertNotIn("Iodobenzene", texts)
        self.assertFalse(any(float(s.get("size") or "0") >= 11.0 for s in root.findall(".//t/s")))

        # 3. 默认严格纯黑白出版模式（standard_8 8 色表，零彩色弧段/标签属性）
        col_els = root.findall("./colortable/color")
        self.assertEqual(len(col_els), 8)
        for el in root.iter():
            if el.tag in ("arrow", "s", "n", "b"):
                self.assertIn(el.get("color"), (None, "1"), f"默认双循环不应输出彩色属性: {el.tag} {el.attrib}")

        branch_arcs: list[tuple[int, dict[str, float]]] = []
        for arr in root.findall(".//arrow"):
            if not arr.get("AngularSize"):
                self.assertIn(arr.get("color"), (None, "1"))
                continue
            m = _branch_arrow_metrics(arr)
            matched_loop = None
            for idx_l, ((lcx, lcy), lcr) in enumerate(zip(res.cycle_centers, res.cycle_radii)):
                if math.hypot(m["acx"] - lcx, m["acy"] - lcy) < 0.5 and abs(m["r"] - lcr) < 3.0:
                    matched_loop = idx_l
                    break
            if matched_loop is None:
                ci = min(range(2), key=lambda k: math.hypot(m["acx"] - res.cycle_centers[k][0], m["acy"] - res.cycle_centers[k][1]))
                branch_arcs.append((ci, m))

        # 4. 全部支路弧切触误差 <= 2.0 pt，弦长 >= 20.0 pt，sagitta/chord ∈ [0.14, 0.22]
        self.assertEqual(len(branch_arcs), 5)
        for ci, m in branch_arcs:
            lcx, lcy = res.cycle_centers[ci]
            lcr = res.cycle_radii[ci]
            tang_r = math.hypot(m["acx"] - lcx, m["acy"] - lcy) - m["r"]
            self.assertLessEqual(abs(tang_r - lcr), 2.0, f"支路弧切触偏离主环超过 2.0 pt: {abs(tang_r - lcr):.2f}")
            self.assertGreaterEqual(m["chord"], 20.0)
            self.assertGreaterEqual(m["sag_ratio"], 0.14)
            self.assertLessEqual(m["sag_ratio"], 0.22)

        # 5. 出射支路 2D 产物「甲苯」方向角 <= ±25°、箭尖外框距离 <= 10.0 pt、视觉中心在 R + 0.42*BL 外侧
        frags = [tuple(float(v) for v in f.get("BoundingBox").split()[:4]) for f in root.findall(".//fragment")]
        tol_lbl = next(
            tuple(float(v) for v in t.get("BoundingBox").split()[:4])
            for t in root.findall(".//t")
            if "".join(t.itertext()).strip() == "甲苯"
        )
        tol_frag = min(
            frags,
            key=lambda f: abs(0.5 * (f[0] + f[2]) - 0.5 * (tol_lbl[0] + tol_lbl[2])) + abs(f[3] - tol_lbl[1]),
        )
        tol_box = (
            min(tol_frag[0], tol_lbl[0]),
            min(tol_frag[1], tol_lbl[1]),
            max(tol_frag[2], tol_lbl[2]),
            max(tol_frag[3], tol_lbl[3]),
        )
        tol_cx, tol_cy = 0.5 * (tol_box[0] + tol_box[2]), 0.5 * (tol_box[1] + tol_box[3])
        ni_cx, ni_cy = res.cycle_centers[1]
        ni_r = res.cycle_radii[1]
        self.assertGreaterEqual(math.hypot(tol_cx - ni_cx, tol_cy - ni_cy), ni_r + 0.42 * 14.4)
        _, tol_br = min(branch_arcs, key=lambda item: math.hypot(item[1]["hx"] - tol_cx, item[1]["hy"] - tol_cy))
        ang_dev, tip_dist = _leaving_tip_alignment(tol_br["hx"], tol_br["hy"], tol_br["fwd_x"], tol_br["fwd_y"], tol_box)
        self.assertLessEqual(ang_dev, 25.0, f"甲苯方向偏差过大: {ang_dev:.2f}°")
        self.assertLessEqual(tip_dist, 10.0, f"甲苯距出射箭尖过远: {tip_dist:.2f} pt")

    def test_gf07_explicit_color_cycles_okabe_ito_palette(self):
        # 显式开启 color_cycles=True 时启用 Okabe–Ito 色盲安全调色板：
        # Cycle 0 = Blue #0072B2 (color="5" -> palette[3]), Cycle 1 = Vermilion #D55E00 (color="4" -> palette[2])
        scheme_colored = _gf07_scheme()
        scheme_colored.color_cycles = True
        for res in (
            plan_catalytic_cycle(scheme_colored, page_w=540.0, style="ACS 1996"),
            plan_catalytic_cycle(_gf07_scheme(), page_w=540.0, style="ACS 1996", color_cycles=True),
        ):
            _, body = extract_xml_header(res.cdxml)
            root = ET.fromstring(body)
            col_els = root.findall("./colortable/color")
            self.assertGreaterEqual(len(col_els), 9)
            self.assertAlmostEqual(float(col_els[5 - 2].get("r")), 0.0, places=3)
            self.assertAlmostEqual(float(col_els[5 - 2].get("g")), 0.4471, places=3)
            self.assertAlmostEqual(float(col_els[5 - 2].get("b")), 0.6980, places=3)
            self.assertAlmostEqual(float(col_els[4 - 2].get("r")), 0.8353, places=3)
            self.assertAlmostEqual(float(col_els[4 - 2].get("g")), 0.3686, places=3)
            self.assertAlmostEqual(float(col_els[4 - 2].get("b")), 0.0, places=3)

            main_arc_colors_by_loop: dict[int, set[str]] = {0: set(), 1: set()}
            for arr in root.findall(".//arrow"):
                if not arr.get("AngularSize"):
                    self.assertIn(arr.get("color"), (None, "1"))
                    continue
                m = _branch_arrow_metrics(arr)
                for idx_l, ((lcx, lcy), lcr) in enumerate(zip(res.cycle_centers, res.cycle_radii)):
                    if math.hypot(m["acx"] - lcx, m["acy"] - lcy) < 0.5 and abs(m["r"] - lcr) < 3.0:
                        main_arc_colors_by_loop[idx_l].add(arr.get("color") or "")
                        break
            self.assertEqual(main_arc_colors_by_loop[0], {"5"})
            self.assertEqual(main_arc_colors_by_loop[1], {"4"})

    def test_gf07_with_precatalyst_orthogonal_activation_arrow(self):
        res = plan_catalytic_cycle(_gf07_scheme(with_precatalyst=True), page_w=540.0, style="ACS 1996")
        tilt = ga.audit_straight_arrow_tilt(res.cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, f"GF-07 含预催化剂存在斜箭头: {tilt}")
        ov = ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        ni_node0 = res.node_boxes[3]
        pre_arrs = [
            arr
            for arr in root.findall(".//arrow")
            if not arr.get("AngularSize") and abs(float(arr.get("Head3D").split()[0]) - ni_node0.cx) <= 1.0
        ]
        self.assertEqual(len(pre_arrs), 1)
        tx = float(pre_arrs[0].get("Tail3D").split()[0])
        hx = float(pre_arrs[0].get("Head3D").split()[0])
        self.assertLessEqual(abs(tx - ni_node0.cx), 1.0)
        self.assertLessEqual(abs(hx - ni_node0.cx), 1.0)


class TestW23GF06SingleCycleAndPrecatalyst(unittest.TestCase):
    """W2.3 GF-06 单栏紧凑单催化循环 + 正交预催化剂活化箭头 + 外侧步骤名 + 支路几何。"""

    def test_gf06_compact_single_column_exterior_steps_and_branch_alignment(self):
        res = plan_catalytic_cycle(_gf06_scheme(), page_w=540.0, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        pg = root.find("page")

        # 1. 单栏紧凑模式 <= 340 pt (70% <= 240 pt)，全部字号 >= 8.0 pt，0.0 pt² 重叠
        self.assertEqual(pg.get("WidthPages"), "1")
        self.assertLessEqual(res.rect.width, 340.0)
        self.assertLessEqual(res.rect.width * 0.70, 240.0)
        ov = ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        self.assertEqual(ov.max_overlap_area_pt2, 0.0)
        all_sizes = [float(s.get("size")) for s in root.findall(".//t/s") if s.get("size")]
        self.assertGreaterEqual(min(all_sizes), 8.0)

        # 单循环保持默认纯黑 standard_8（8 色）且主弧无彩色索引
        self.assertEqual(len(root.findall("./colortable/color")), 8)
        cx, cy = res.cycle_centers[0]
        R = res.cycle_radii[0]

        # 2. 全部步骤名位于主环外侧
        for step_lbl in ("氧化加成", "转金属", "还原消除"):
            t_el = next(t for t in root.findall(".//t") if "".join(t.itertext()).strip() == step_lbl)
            bb = tuple(float(v) for v in t_el.get("BoundingBox").split()[:4])
            r_step = math.hypot(0.5 * (bb[0] + bb[2]) - cx, 0.5 * (bb[1] + bb[3]) - cy)
            self.assertGreater(r_step, R, f"步骤名 {step_lbl} 未位于主弧外侧: r={r_step:.1f} vs R={R:.1f}")

        # 3. 顺时针主弧（AngularSize < 0、缓曲率 [0.06, 0.13]、可见弧长 >= 2.22*BL）与外切支路弧
        main_arcs = []
        branch_arcs = []
        for arr in root.findall(".//arrow"):
            if not arr.get("AngularSize"):
                continue
            m = _branch_arrow_metrics(arr)
            if math.hypot(m["acx"] - cx, m["acy"] - cy) < 0.5:
                self.assertIn(arr.get("color"), (None, "1"))
                self.assertLess(m["ang"], 0.0)
                self.assertGreaterEqual(m["r"] * math.radians(abs(m["ang"])), 2.22 * 14.4)
                self.assertGreaterEqual(m["sag_ratio"], 0.06)
                self.assertLessEqual(m["sag_ratio"], 0.13)
                main_arcs.append(m)
            else:
                tang_r = math.hypot(m["acx"] - cx, m["acy"] - cy) - m["r"]
                self.assertLessEqual(abs(tang_r - R), 2.0)
                self.assertGreaterEqual(m["chord"], 18.0)
                self.assertGreaterEqual(m["sag_ratio"], 0.14)
                self.assertLessEqual(m["sag_ratio"], 0.22)
                branch_arcs.append(m)

        self.assertEqual(len(main_arcs), 3)
        self.assertEqual(len(branch_arcs), 3)

        # 4. 出射支路 Ar-R 方向 <= ±25°、距箭尖 <= 12.0 pt、中心在 R + 0.42*BL 外侧
        arr_el = next(t for t in root.findall(".//t") if "".join(t.itertext()).strip() == "Ar-R")
        arr_bb = tuple(float(v) for v in arr_el.get("BoundingBox").split()[:4])
        arr_cx, arr_cy = 0.5 * (arr_bb[0] + arr_bb[2]), 0.5 * (arr_bb[1] + arr_bb[3])
        self.assertGreaterEqual(math.hypot(arr_cx - cx, arr_cy - cy), R + 0.42 * 14.4)
        closest_br = min(branch_arcs, key=lambda m: math.hypot(m["hx"] - arr_cx, m["hy"] - arr_cy))
        ang_dev, tip_dist = _leaving_tip_alignment(closest_br["hx"], closest_br["hy"], closest_br["fwd_x"], closest_br["fwd_y"], arr_bb)
        self.assertLessEqual(ang_dev, 25.0)
        self.assertLessEqual(tip_dist, 12.0)

    def test_gf06_precatalyst_orthogonal_arrow_aligned_to_node_center(self):
        res = plan_catalytic_cycle(_gf06_scheme(with_precatalyst=True), page_w=540.0, style="ACS 1996")
        tilt = ga.audit_straight_arrow_tilt(res.cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, tilt)
        self.assertLessEqual(tilt.max_tilt_deg, 0.5)
        ov = ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        self.assertLessEqual(res.rect.width, 340.0)

        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        straight_arrs = [a for a in root.findall(".//arrow") if not a.get("AngularSize")]
        self.assertEqual(len(straight_arrs), 1)
        tx, ty = (float(v) for v in straight_arrs[0].get("Tail3D").split()[:2])
        hx, hy = (float(v) for v in straight_arrs[0].get("Head3D").split()[:2])
        node0 = res.node_boxes[0]
        self.assertLessEqual(abs(tx - node0.cx), 1.0)
        self.assertLessEqual(abs(hx - node0.cx), 1.0)
        self.assertLess(ty, hy)


class TestW23SixChineseLabelLeakPaths(unittest.TestCase):
    """端到端回归全部 6 条中文标签覆盖泄漏路径（碘苯 -> Iodobenzene）。"""

    def test_leak_path_1_compounds_resolve_and_prepare_units_preserve_chinese(self):
        # 1a. query 含中文且 show_english=False 时，永远返回纯中文 "碘苯"，绝不覆写为 "Iodobenzene"
        c = compounds.Compound(query="碘苯", smiles="Ic1ccccc1")
        compounds.resolve(c, use_pubchem=False)
        self.assertEqual(c.display, "碘苯")
        self.assertEqual(compounds.name_lines(c, show_english=False), ("碘苯", ""))

        # 1b. display 显式设为中文时，即使 show_english=True，主名仍保留 "碘苯"
        c_explicit = compounds.Compound(query="iodobenzene", smiles="Ic1ccccc1", display="碘苯")
        compounds.resolve(c_explicit, use_pubchem=False)
        self.assertEqual(c_explicit.display, "碘苯")
        main_en, _ = compounds.name_lines(c_explicit, show_english=True)
        self.assertEqual(main_en, "碘苯")

        # 1c. prepare_units 端到端产出名称为 "碘苯"
        units, errs = prepare_units(
            [compounds.Compound(query="碘苯", smiles="Ic1ccccc1")],
            opts=RenderOptions(use_pubchem=False, show_english=False),
        )
        self.assertEqual(errs, [])
        self.assertEqual(units[0].name, "碘苯")
        self.assertNotIn("Iodobenzene", units[0].name)

    def test_leak_path_2_memory_expand_species_preserves_chinese_over_english_entity(self):
        mem = SessionMemory()
        mem.upsert_entity(
            EntityRecord(
                code="碘苯",
                name="iodobenzene",
                smiles="Ic1ccccc1",
                label="Iodobenzene",
            ),
            commit=True,
        )
        sp_zh = SpeciesIR(name="碘苯", smiles="")
        expanded = expand_species_with_aliases(sp_zh, mem)
        self.assertEqual(expanded.name, "碘苯")
        self.assertEqual(expanded.smiles, "Ic1ccccc1")
        self.assertNotEqual(expanded.label, "Iodobenzene")

        # 若实体已存中文 label，代码缩写引用应回填中文 label
        mem2 = SessionMemory()
        mem2.upsert_entity(
            EntityRecord(code="1a", name="碘苯", smiles="Ic1ccccc1", label="碘苯"),
            commit=True,
        )
        sp_code = SpeciesIR(name="1a", smiles="")
        exp_code = expand_species_with_aliases(sp_code, mem2)
        self.assertEqual(exp_code.smiles, "Ic1ccccc1")
        self.assertEqual(exp_code.label, "碘苯")

    def test_leak_path_3_backfill_cycle_mechanism_reaction_compounds_preserve_chinese(self):
        # 3a. 双催化循环修订：底物在 edge.entering/leaving 支路，通过 SMILES/label 匹配且绝不用旧英文覆写新中文
        mem_cyc = SessionMemory()
        base_cycle = cycle_from_plan(
            {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": {
                    "cycles": [
                        {
                            "id": "ir",
                            "direction": "ccw",
                            "nodes": [{"name": "Ir(III)", "placeholder": True}, {"name": "Ir(II)", "placeholder": True}],
                            "edges": [{"label": "光激发"}, {"label": "SET 再生"}],
                        },
                        {
                            "id": "ni",
                            "direction": "cw",
                            "nodes": [
                                {"name": "Ni(0)L2", "placeholder": True},
                                {"name": "Ar-Ni(II)(I)L2", "placeholder": True},
                                {"name": "Ni(I)(I)L2", "placeholder": True},
                            ],
                            "edges": [
                                {
                                    "label": "氧化加成",
                                    "entering": [{"name": "iodobenzene", "label": "Iodobenzene", "smiles": "Ic1ccccc1"}],
                                },
                                {
                                    "label": "还原消除",
                                    "leaving": [{"name": "甲苯", "label": "甲苯", "smiles": "Cc1ccccc1"}],
                                },
                                {"label": "SET 还原"},
                            ],
                        },
                    ],
                    "bridges": [{"kind": "transfer", "from_cycle": 0, "to_cycle": 1, "label": "SET (e-)"}],
                },
            }
        )
        mem_cyc.record_snapshot(IRSnapshot(uid="ir-1", kind="cycle", ir_dict=base_cycle.to_dict(), canvas_group_ids=["400"]))

        rev_plan = {
            "action": "draw_catalytic_cycle",
            "revision_of": "ir-1",
            "draw_catalytic_cycle": {
                "revision_of": "ir-1",
                "cycles": [
                    {
                        "id": "ir",
                        "direction": "ccw",
                        "nodes": [{"name": "Ir(III)", "placeholder": True}, {"name": "Ir(II)", "placeholder": True}],
                        "edges": [{"label": "光激发"}, {"label": "SET 再生"}],
                    },
                    {
                        "id": "ni",
                        "direction": "cw",
                        "nodes": [
                            {"name": "Ni(0)L2", "placeholder": True},
                            {"name": "Ar-Ni(II)(I)L2", "placeholder": True},
                            {"name": "Ni(I)(I)L2", "placeholder": True},
                        ],
                        "edges": [
                            {
                                "label": "氧化加成",
                                # 用户将底物标签改为中文「碘苯」并给出 SMILES -> 绝不可被旧英文 Iodobenzene 覆盖
                                "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}],
                            },
                            {
                                "label": "还原消除",
                                # 只写中文名未重复传 SMILES -> 自动从旧快照边支路回填 SMILES 且保留中文甲苯
                                "leaving": [{"name": "甲苯"}],
                            },
                            {"label": "SET 还原"},
                        ],
                    },
                ],
                "bridges": [{"kind": "transfer", "from_cycle": 0, "to_cycle": 1, "label": "SET (e-)"}],
            },
        }
        filled, snap = backfill_cycle_plan(rev_plan, mem_cyc, "把 ir-1 里的底物标签改成碘苯")
        self.assertIsNotNone(snap)
        ni_edges = filled["draw_catalytic_cycle"]["cycles"][1]["edges"]
        ent0 = ni_edges[0]["entering"][0]["species"][0]
        lv0 = ni_edges[1]["leaving"][0]["species"][0]
        self.assertEqual(ent0["name"], "碘苯")
        self.assertEqual(ent0.get("smiles"), "Ic1ccccc1")
        self.assertNotEqual(ent0.get("label"), "Iodobenzene")
        self.assertEqual(lv0["name"], "甲苯")
        self.assertEqual(lv0.get("smiles"), "Cc1ccccc1")

        # 3b. 机理修订 & 反应修订 & 化合物修订均不以旧英文覆写新中文
        mem_m = SessionMemory()
        base_m = mechanism_from_plan(
            {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "stages": [
                        {"id": "s1", "kind": "species", "species": [{"name": "iodobenzene", "label": "Iodobenzene", "smiles": "Ic1ccccc1"}]},
                        {"id": "s2", "kind": "species", "species": [{"name": "甲苯", "label": "甲苯", "smiles": "Cc1ccccc1"}]},
                    ],
                    "arrows": [{"from": "s1", "to": "s2"}],
                },
            }
        )
        mem_m.record_snapshot(IRSnapshot(uid="ir-1", kind="mechanism", ir_dict=base_m.to_dict(), canvas_group_ids=["1"]))
        rev_m = {
            "action": "draw_mechanism",
            "revision_of": "ir-1",
            "draw_mechanism": {
                "revision_of": "ir-1",
                "stages": [
                    {"id": "s1", "kind": "species", "species": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                    {"id": "s2", "kind": "species", "species": [{"name": "甲苯"}]},
                ],
                "arrows": [{"from": "s1", "to": "s2"}],
            },
        }
        filled_m, _ = backfill_mechanism_plan(rev_m, mem_m, "把 ir-1 底物改成碘苯")
        s1_sp = filled_m["draw_mechanism"]["stages"][0]["species"][0]
        s2_sp = filled_m["draw_mechanism"]["stages"][1]["species"][0]
        self.assertEqual(s1_sp["name"], "碘苯")
        self.assertNotEqual(s1_sp.get("label"), "Iodobenzene")
        self.assertEqual(s2_sp.get("smiles"), "Cc1ccccc1")

        mem_r = SessionMemory()
        base_r = pathway_from_plan(
            {
                "action": "draw_reaction",
                "reaction_steps": [
                    {
                        "reactants": [{"name": "iodobenzene", "label": "Iodobenzene", "smiles": "Ic1ccccc1"}],
                        "products": [{"name": "甲苯", "label": "甲苯", "smiles": "Cc1ccccc1"}],
                    }
                ],
            }
        )
        self.assertIsNotNone(base_r)
        mem_r.record_snapshot(IRSnapshot(uid="ir-1", kind="reaction", ir_dict=base_r.to_dict(), canvas_group_ids=["1"]))
        rev_r = {
            "action": "draw_reaction",
            "revision_of": "ir-1",
            "reaction_steps": [
                {
                    "reactants": [{"name": "碘苯", "smiles": "Ic1ccccc1"}],
                    "products": [{"name": "甲苯"}],
                }
            ],
        }
        filled_r, _ = backfill_reaction_plan(rev_r, mem_r, "修改 ir-1 反应物标签为碘苯")
        self.assertNotEqual(filled_r["reaction_steps"][0]["reactants"][0].get("label"), "Iodobenzene")
        self.assertEqual(filled_r["reaction_steps"][0]["products"][0].get("smiles"), "Cc1ccccc1")

        # 3c. backfill_compounds_plan 同样通过 SMILES/实体账本匹配且不以英文覆写新中文
        mem_c = SessionMemory()
        mem_c.upsert_entity(
            EntityRecord(code="碘苯", name="iodobenzene", label="Iodobenzene", smiles="Ic1ccccc1"),
            commit=True,
        )
        filled_c = backfill_compounds_plan(
            {"action": "draw_compounds", "compounds": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
            mem_c,
        )
        self.assertEqual(filled_c["compounds"][0]["name"], "碘苯")
        self.assertNotEqual(filled_c["compounds"][0].get("display"), "Iodobenzene")
        self.assertNotEqual(filled_c["compounds"][0].get("label"), "Iodobenzene")

    def test_leak_path_4_runner_cycle_and_mechanism_preserve_chinese_labels(self):
        cycle_plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "center_label": "Suzuki 偶联",
                "nodes": [
                    {"name": "Pd(0)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(I)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(Me)L2", "placeholder": True},
                ],
                "edges": [
                    {"label": "氧化加成", "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                    {"label": "转金属", "entering": [{"name": "MeB(OH)2", "placeholder": True}]},
                    {"label": "还原消除", "leaving": [{"name": "甲苯", "smiles": "Cc1ccccc1"}]},
                ],
            },
        }
        mech_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {"id": "s1", "kind": "species", "species": [{"name": "碘苯", "smiles": "Ic1ccccc1"}], "label": "芳基碘"},
                    {"id": "s2", "kind": "species", "species": [{"name": "甲苯", "smiles": "Cc1ccccc1"}], "label": "偶联产物"},
                ],
                "arrows": [{"from": "s1", "to": "s2", "reagents_above": ["Pd(0)"]}],
            },
        }
        app = fakecom.FakeApp()
        mem_run = SessionMemory()
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"use_pubchem": False, "out_dir": td},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "ok", "plan": cycle_plan if "循环" in req else mech_plan},
                checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
                session_memory=mem_run,
            )
            res_cyc = runner.run("画一个含碘苯和甲苯的 Suzuki 催化循环", "sk-test")
            self.assertTrue(res_cyc.ok, res_cyc.summary)
            xml_cyc = app.docs[0]._export()
            self.assertIn("碘苯", xml_cyc)
            self.assertIn("甲苯", xml_cyc)
            self.assertNotIn("Iodobenzene", xml_cyc)
            self.assertNotIn("Toluene", xml_cyc)
            self.assertTrue(ga.audit_cjk_font_hygiene(xml_cyc).passed)

            # IRSnapshot 与 EntityRecord 忠实保留中文标签
            snap_cyc = runner.session_memory.get_latest_snapshot("cycle")
            self.assertIsNotNone(snap_cyc)
            ent_sp0 = snap_cyc.ir_dict["edges"][0]["entering"][0]["species"][0]
            self.assertEqual(ent_sp0["label"], "碘苯")
            ent_ib = runner.session_memory.lookup_entity("碘苯")
            self.assertIsNotNone(ent_ib)
            self.assertEqual(ent_ib.label, "碘苯")

            res_mech = runner.run("画一个碘苯生成甲苯的机理图", "sk-test")
            self.assertTrue(res_mech.ok, res_mech.summary)
            xml_mech = app.docs[0]._export()
            self.assertIn("碘苯", xml_mech)
            self.assertNotIn("Iodobenzene", xml_mech)
            self.assertTrue(ga.audit_cjk_font_hygiene(xml_mech).passed)

    def test_leak_path_5_session_memory_language_preference_across_turns_and_undo(self):
        mem = SessionMemory()
        # Turn 1：显式“只要中文” -> options_from_plan 返回 show_english=False 且写入 SessionMemory
        o1 = agent.options_from_plan(
            {"action": "draw_compounds", "compounds": [{"name": "碘苯"}]},
            RenderOptions(show_english=True),
            request="画碘苯，只要中文标签",
            memory=mem,
        )
        self.assertFalse(o1.show_english)
        self.assertEqual(mem.label_language, "zh")
        self.assertFalse(mem.preferred_show_english)
        ver_zh = mem.apply_update({"label_language": mem.label_language, "preferred_show_english": mem.preferred_show_english})
        self.assertIn("仅中文", mem.format_context("继续加一个甲苯"))

        # Turn 2：省略语言指令的后续追问 -> 继承 SessionMemory 的中文偏好
        o2 = agent.options_from_plan(
            {"action": "draw_compounds", "compounds": [{"name": "甲苯"}]},
            RenderOptions(show_english=True),
            request="再加一个甲苯",
            memory=mem,
        )
        self.assertFalse(o2.show_english)

        # Turn 3：显式切换双语 -> 变为 True；回滚到 ver_zh 后恢复 False
        o3 = agent.options_from_plan(
            {"action": "draw_compounds", "compounds": [{"name": "甲苯"}]},
            RenderOptions(show_english=False),
            request="改成中英文双语标签",
            memory=mem,
        )
        self.assertTrue(o3.show_english)
        self.assertEqual(mem.label_language, "bilingual")
        mem.restore_version(ver_zh)
        self.assertEqual(mem.label_language, "zh")
        self.assertFalse(mem.preferred_show_english)

        # 含中文物种的催化循环默认不附加英文覆盖
        o_cyc = agent.options_from_plan(
            {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": {
                    "nodes": [{"name": "Pd(0)L2", "placeholder": True}],
                    "edges": [{"label": "氧化加成", "entering": [{"name": "碘苯"}]}],
                },
            },
            RenderOptions(show_english=True),
            request="画催化循环",
        )
        self.assertFalse(o_cyc.show_english)

    def test_leak_path_6_patcher_chinese_replace_fragment_font_hygiene_and_snapshot_sync(self):
        # 6a. patcher 替换片段为「碘苯」（未传 new_label 仅传 new_name）时：更新标题为「碘苯」、注册 Microsoft YaHei、通过 CJK 卫生审计
        sample_cdxml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BoundingBox="0 0 540 720" BondLength="14.4" LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10">'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>'
            '<page id="10" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
            '<group id="11" BoundingBox="50.00 80.00 130.00 140.00">'
            '<fragment id="12" BoundingBox="60.00 90.00 120.00 120.00">'
            '<n id="13" p="70.00 100.00"/>'
            '<n id="14" p="90.00 100.00"/>'
            '<b id="15" B="13" E="14" Order="1"/>'
            '</fragment>'
            '<t id="19" p="90.00 136.00" Justification="Center"><s font="3" size="10" face="1">Ethanol</s></t>'
            '</group></page></CDXML>'
        )
        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(
                    op="replace_fragment",
                    target_id="12",
                    new_name="碘苯",
                    new_smiles="Ic1ccccc1",
                )
            ]
        )
        patched = apply_patch_to_cdxml(sample_cdxml, edit_ir)
        self.assertIn("碘苯", patched.cdxml)
        self.assertNotIn("Ethanol", patched.cdxml)
        self.assertNotIn("Iodobenzene", patched.cdxml)
        self.assertTrue(ga.audit_cjk_font_hygiene(patched.cdxml).passed)

        _, pbody = extract_xml_header(patched.cdxml)
        proot = ET.fromstring(pbody)
        font_names = {f.get("id"): f.get("name") for f in proot.findall("./fonttable/font")}
        self.assertIn(CJK_FONT_NAME, font_names.values())
        zh_runs = [s for s in proot.findall(".//t/s") if "碘苯" in (s.text or "")]
        self.assertEqual(len(zh_runs), 1)
        self.assertEqual(font_names.get(zh_runs[0].get("font")), CJK_FONT_NAME)

        # 6b. Runner._run_edit_canvas 同步更新 active IRSnapshot，使后续多轮修订记住「碘苯」
        app = fakecom.FakeApp(preload_cdxml=sample_cdxml)
        mem_edit = SessionMemory()
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"use_pubchem": False, "out_dir": td},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {
                    "text": "ok",
                    "plan": {
                        "action": "edit_canvas",
                        "edit_canvas": {
                            "operations": [
                                {
                                    "op": "replace_fragment",
                                    "target_id": "12",
                                    "new_name": "碘苯",
                                    "new_smiles": "Ic1ccccc1",
                                }
                            ]
                        },
                    },
                },
                session_memory=mem_edit,
            )
            runner.session_memory.record_snapshot(
                IRSnapshot(
                    uid="ir-1",
                    kind="compounds",
                    ir_dict={"compounds": [{"name": "Ethanol", "label": "Ethanol", "smiles": "CCO"}]},
                    canvas_group_ids=["11"],
                    canvas_fragment_ids=["12"],
                )
            )
            res_edit = runner.run("把选中分子替换成碘苯", "sk-test")
            self.assertTrue(res_edit.ok, res_edit.summary)
            snap_after = runner.session_memory.get_snapshot("ir-1")
            self.assertEqual(snap_after.ir_dict["compounds"][0]["label"], "碘苯")
            self.assertEqual(snap_after.ir_dict["compounds"][0]["smiles"], "Ic1ccccc1")


class TestW23CrossModuleCompatibility(unittest.TestCase):
    """跨模块协同验证：5 刊样式预设切换、Linter 零错误、PanelController Undo/Redo 原子性。"""

    def test_five_journals_preserve_okabe_ito_and_cjk_hygiene_on_gf06_and_gf07(self):
        gf06_xml = plan_catalytic_cycle(_gf06_scheme(), page_w=540.0, style="ACS 1996").cdxml
        gf07_mono_xml = plan_catalytic_cycle(_gf07_scheme(), page_w=540.0, style="ACS 1996").cdxml
        gf07_color_xml = plan_catalytic_cycle(_gf07_scheme(), page_w=540.0, style="ACS 1996", color_cycles=True).cdxml
        for journal in ("ACS 1996", "RSC", "Wiley", "Nature", "ASC"):
            s6 = apply_style_to_cdxml(gf06_xml, journal, scope="all").cdxml
            s7_mono = apply_style_to_cdxml(gf07_mono_xml, journal, scope="all").cdxml
            s7_color = apply_style_to_cdxml(gf07_color_xml, journal, scope="all").cdxml
            for sxml in (s6, s7_mono, s7_color):
                self.assertTrue(ga.audit_cjk_font_hygiene(sxml).passed, journal)
                self.assertTrue(ga.audit_chemical_notation(sxml).passed, journal)
                self.assertTrue(ga.audit_root_style_attrs(sxml, journal).passed, journal)
                self.assertEqual(lint_cdxml(sxml, scope="all").error_count, 0, journal)

            # 默认 GF-07 跨 5 刊保持严格纯黑白（零彩色弧段/文字）
            _, b7m = extract_xml_header(s7_mono)
            r7m = ET.fromstring(b7m)
            mono_cols = {
                el.get("color")
                for el in r7m.iter()
                if el.tag in ("arrow", "s") and el.get("color") not in (None, "1")
            }
            self.assertEqual(mono_cols, set(), journal)

            # 显式 color_cycles=True 跨 5 刊保留 Okabe–Ito 2-based 双环配色（color="5" -> Blue, color="4" -> Vermilion）
            _, b7c = extract_xml_header(s7_color)
            r7c = ET.fromstring(b7c)
            cols = r7c.findall("./colortable/color")
            self.assertAlmostEqual(float(cols[5 - 2].get("g")), 0.4471, places=3, msg=journal)
            self.assertAlmostEqual(float(cols[5 - 2].get("b")), 0.6980, places=3, msg=journal)
            self.assertAlmostEqual(float(cols[4 - 2].get("r")), 0.8353, places=3, msg=journal)
            self.assertAlmostEqual(float(cols[4 - 2].get("g")), 0.3686, places=3, msg=journal)
            arc_cols = {a.get("color") for a in r7c.findall(".//arrow") if a.get("AngularSize") and a.get("color")}
            self.assertEqual(arc_cols, {"5", "4"}, journal)

    def test_panel_controller_undo_redo_atomicity_with_chinese_cycle(self):
        app = fakecom.FakeApp()
        plan_v1 = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "center_label": "Suzuki 偶联",
                "nodes": [
                    {"name": "Pd(0)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(I)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(Me)L2", "placeholder": True},
                ],
                "edges": [
                    {"label": "氧化加成", "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                    {"label": "转金属"},
                    {"label": "还原消除", "leaving": [{"name": "甲苯", "smiles": "Cc1ccccc1"}]},
                ],
            },
        }
        plan_v2 = {
            "action": "draw_catalytic_cycle",
            "revision_of": "ir-1",
            "draw_catalytic_cycle": {
                "revision_of": "ir-1",
                "center_label": "Suzuki 偶联",
                "nodes": [
                    {"name": "Pd(0)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(I)L2", "placeholder": True},
                    {"name": "Ar-Pd(II)(Me)L2", "placeholder": True},
                ],
                "edges": [
                    {"label": "氧化加成", "entering": [{"name": "碘苯"}]},
                    {"label": "转金属", "entering": [{"name": "MeB(OH)2", "placeholder": True}]},
                    {"label": "还原消除", "leaving": [{"name": "甲苯"}]},
                ],
                "off_cycle": [
                    {"node_index": 0, "kind": "precatalyst", "label": "Pd(OAc)2", "sublabel": "预催化剂"}
                ],
            },
        }
        plans = [plan_v1, plan_v2]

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
            ctrl.submit("画含碘苯和甲苯的 Suzuki 催化循环，只要中文标签")
            ctrl.pump()
            ver1 = ctrl.memory.current_version
            xml1 = app.docs[0]._export()
            self.assertIn("碘苯", xml1)
            self.assertNotIn("Iodobenzene", xml1)
            self.assertEqual(ctrl.memory.label_language, "zh")

            ctrl.submit("给刚才的催化循环加上 Pd(OAc)2 预催化剂")
            ctrl.pump()
            ver2 = ctrl.memory.current_version
            xml2 = app.docs[0]._export()
            self.assertIn("Pd(OAc)2", xml2)
            self.assertIn("碘苯", xml2)
            self.assertNotIn("Iodobenzene", xml2)

            # Undo 1 -> 原子恢复 v1 画布与内存版本
            ctrl.undo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver1)
            xml_u1 = app.docs[0]._export()
            self.assertIn("碘苯", xml_u1)
            self.assertNotIn("Pd(OAc)2", xml_u1)

            # Redo 1 -> 原子恢复 v2
            ctrl.redo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver2)
            self.assertIn("Pd(OAc)2", app.docs[0]._export())

            # Undo 2 -> 回到初始空画布与 ver0
            ctrl.undo(2)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver0)
            self.assertEqual(len(app.docs[0].groups), 0)


class TestBatchADualCycleOverhaulAndMonochrome(unittest.TestCase):
    """Batch A 专项回归：全站黑白默认、幽灵 '+' 根除、化学式 nowrap、去重冗余外标、SET 弧对弧耦合、hv -> hν。"""

    def test_1_ir_and_runner_monochrome_default_vs_explicit_color_cycles(self):
        base_plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": {
                "cycles": [
                    {
                        "id": "ir",
                        "direction": "ccw",
                        "nodes": [{"name": "Ir(III)", "placeholder": True}, {"name": "Ir(II)", "placeholder": True}],
                        "edges": [{"label": "光激发", "reagents": ["hv"]}, {"label": "SET 再生"}],
                    },
                    {
                        "id": "ni",
                        "direction": "cw",
                        "nodes": [
                            {"name": "Ni(0)", "placeholder": True},
                            {"name": "Ph-Ni(II)-I", "placeholder": True},
                            {"name": "Ni(I)", "placeholder": True},
                        ],
                        "edges": [{"label": "氧化加成"}, {"label": "还原消除"}, {"label": "SET 还原"}],
                    },
                ],
                "bridges": [{"kind": "transfer", "from_cycle": 0, "from_edge": 1, "to_cycle": 1, "to_edge": 2, "label": "SET"}],
            },
        }
        ir_default = cycle_from_plan(base_plan)
        self.assertIsNotNone(ir_default)
        self.assertFalse(ir_default.color_cycles)
        self.assertNotIn("color_cycles", ir_default.to_dict())

        colored_plan = {
            "action": "draw_catalytic_cycle",
            "draw_catalytic_cycle": dict(base_plan["draw_catalytic_cycle"], color_cycles=True),
        }
        ir_colored = cycle_from_plan(colored_plan)
        self.assertIsNotNone(ir_colored)
        self.assertTrue(ir_colored.color_cycles)
        self.assertTrue(ir_colored.to_dict().get("color_cycles"))

        # Runner 端到端验证：默认严格黑白，显式 color_cycles=True 启用 Okabe–Ito
        for wants_color in (False, True):
            app = fakecom.FakeApp()
            plan_in = colored_plan if wants_color else base_plan
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"use_pubchem": False, "out_dir": td},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "ok", "plan": plan_in},
                    checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
                )
                res = runner.run("画双催化循环", "sk-test")
                self.assertTrue(res.ok, res.summary)
                xml = app.docs[0]._export()
                _, body = extract_xml_header(xml)
                root = ET.fromstring(body)
                arc_cols = {a.get("color") for a in root.findall(".//arrow") if a.get("AngularSize") and a.get("color") not in (None, "1")}
                if wants_color:
                    self.assertEqual(arc_cols, {"5", "4"})
                else:
                    self.assertEqual(arc_cols, set())

        # 全站默认黑白守卫：scope / reactions / mechanism / cdxml / coord_templates 默认均输出零彩色元素
        from chemchat.cdxml import build_cdxml
        from chemchat.coord_templates import build_coord_template
        from chemchat.mechanism import MechArrowSpec, MechStageSpec, MechanismScheme, plan_mechanism_layout
        from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
        from chemchat.scope import build_scope_cdxml

        u_ib = _u_smi("Ic1ccccc1", "碘苯")
        u_tol = _u_smi("Cc1ccccc1", "甲苯")
        scope_xml, _ = build_scope_cdxml([u_ib, u_tol], style="ACS 1996")
        _, rxn_xml, _ = plan_reaction_layout(
            ReactionPathwayScheme(steps=[ReactionStepSpec(reactants=[u_ib], products=[u_tol], reagents_above=["Pd(0)"])]),
            style="ACS 1996",
        )
        mech_xml = plan_mechanism_layout(
            MechanismScheme(
                stages=[MechStageSpec("s1", "species", [u_ib]), MechStageSpec("s2", "species", [u_tol])],
                arrows=[MechArrowSpec("s1", "s2")],
            ),
            style="ACS 1996",
        ).cdxml
        cdxml_basic, _ = build_cdxml([u_ib.mol, u_tol.mol])
        coord_xml, _ = build_cdxml([build_coord_template("square_planar", name="cisplatin")])
        for mod_name, mod_xml in (
            ("scope", scope_xml),
            ("reactions", rxn_xml),
            ("mechanism", mech_xml),
            ("cdxml", cdxml_basic),
            ("coord_templates", coord_xml),
        ):
            _, mod_body = extract_xml_header(mod_xml)
            mod_root = ET.fromstring(mod_body)
            bad_cols = [
                (el.tag, el.get("color"))
                for el in mod_root.iter()
                if el.tag in ("arrow", "s", "n", "b", "graphic") and el.get("color") not in (None, "1")
            ]
            self.assertEqual(bad_cols, [], f"{mod_name} 默认不应输出彩色元素: {bad_cols}")

    def test_2_ghost_plus_eradication_empty_units_multi_unit_alignment_and_orphan_sanitizer(self):
        empty_unit = Unit(Mol2D([], [], name=""), smiles="", source="placeholder", is_placeholder=True, query="")
        real_tol = _u_smi("Cc1ccccc1", "甲苯长标签测试说明")
        real_base = _u_ph("Et3N")

        # 2a. 空 Unit + 真实 Unit -> 严禁发射幽灵 '+'；独立 text="+" / reagents=["+"] 被净化器彻底剥离
        scheme_empty = CatalyticCycleScheme(
            nodes=[CycleNodeSpec(_u_ph("Pd(0)L2")), CycleNodeSpec(_u_ph("Ar-Pd(II)-I")), CycleNodeSpec(_u_ph("Ar-Pd(II)-Me"))],
            edges=[
                CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [empty_unit, _u_smi("Ic1ccccc1", "碘苯")])]),
                CycleEdgeSpec(label="转金属", reagents=["+"], entering=[CycleBranchSpec("in", text="+")]),
                CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [real_tol, empty_unit])]),
            ],
            center_label="Suzuki 偶联",
        )
        res_empty = plan_catalytic_cycle(scheme_empty, page_w=540.0, style="ACS 1996")
        _, b_empty = extract_xml_header(res_empty.cdxml)
        r_empty = ET.fromstring(b_empty)
        standalone_plus = [t for t in r_empty.findall(".//t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(standalone_plus, [], "空 Unit 或孤立 '+' 不应留下任何 '+' 文本元素")
        self.assertTrue(ga.audit_pairwise_text_overlaps(res_empty.cdxml, min_area_pt2=0.0).passed)

        # 2b. 多可见物种行（宽名称 2D 分子 + 占位符）-> '+' 精准居中、face=0（不加粗）、0.0 pt² 重叠
        scheme_multi = CatalyticCycleScheme(
            nodes=[CycleNodeSpec(_u_ph("Pd(0)L2")), CycleNodeSpec(_u_ph("Ar-Pd(II)-I")), CycleNodeSpec(_u_ph("Ar-Pd(II)-Me"))],
            edges=[
                CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [real_tol, real_base])]),
                CycleEdgeSpec(label="转金属"),
                CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", text="Ar-Me")]),
            ],
            center_label="多物种支路",
        )
        res_multi = plan_catalytic_cycle(scheme_multi, page_w=540.0, style="ACS 1996")
        _, b_multi = extract_xml_header(res_multi.cdxml)
        r_multi = ET.fromstring(b_multi)
        plus_els = [t for t in r_multi.findall(".//t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(len(plus_els), 1, "两个可见物种之间应保留恰好 1 个居中 '+'")
        s_plus = plus_els[0].find("s")
        self.assertIsNotNone(s_plus)
        self.assertEqual(s_plus.get("face"), "0", "'+' 应保持光学非加粗 face=0")
        ov = ga.audit_pairwise_text_overlaps(res_multi.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)

    def test_3_formula_nowrap_never_breaks_inside_chemical_formulas(self):
        from chemchat.cycle import _wrap_complex_node_text

        self.assertEqual(
            _wrap_complex_node_text("Ph-Ni(II)-I 氧化加成中间体", 9.0, 70.0),
            ["Ph-Ni(II)-I", "氧化加成中间体"],
        )
        self.assertEqual(
            _wrap_complex_node_text("Ph-Ni(III)(CH3)(I) 甲基捕获中间体", 9.0, 70.0),
            ["Ph-Ni(III)(CH3)(I)", "甲基捕获中间体"],
        )
        self.assertEqual(
            _wrap_complex_node_text("Ph-Ni(II)-I氧化加成", 9.0, 70.0),
            ["Ph-Ni(II)-I", "氧化加成"],
        )
        wrapped_seq = _wrap_complex_node_text("Ni(0) / Ni(II) / Ni(III) / Ni(I)", 9.0, 70.0)
        self.assertEqual(len(wrapped_seq), 2)
        self.assertFalse(wrapped_seq[0].endswith("-"))
        self.assertFalse(wrapped_seq[1].startswith("/"))
        # 纯化学式绝不在 '-' 或配体括号间拆断
        self.assertEqual(_wrap_complex_node_text("Ph-Ni(II)-I", 9.0, 40.0), ["Ph-Ni(II)-I"])
        self.assertEqual(_wrap_complex_node_text("Ph-Ni(III)(CH3)(I)", 9.0, 50.0), ["Ph-Ni(III)(CH3)(I)"])

    def test_4_redundant_outer_valence_labels_suppressed_and_cjk_badges_not_bolded(self):
        from chemchat.ir import CycleNodeIR

        redundant_pairs = [
            ("[Ir(III)] 基态光催化剂", "Ir(III)", "Ir(III) 基态光催化剂"),
            ("[Ir(III)]* 光激发态", "Ir(III)*", "Ir(III)* 光激发态"),
            ("Ni(0) 活性催化剂", "Ni(0)", "Ni(0) 活性催化剂"),
            ("Ph-Ni(II)-I 氧化加成中间体", "Ni(II)", "Ph-Ni(II)-I 氧化加成中间体"),
            ("Ph-Ni(III)(CH3)(I) 甲基捕获中间体", "Ni(III)", "Ph-Ni(III)(CH3)(I) 甲基捕获中间体"),
            ("Ni(I) 碘化物", "Ni(I)", "Ni(I) 碘化物"),
        ]
        for raw_name, dup_lbl, expected_clean in redundant_pairs:
            # Flat dict form
            nd1 = CycleNodeIR.from_dict({"name": raw_name, "label": dup_lbl, "placeholder": True})
            self.assertEqual(nd1.species.name, expected_clean)
            self.assertEqual(nd1.label, "", f"应抑制冗余外标 {dup_lbl!r} on {raw_name!r}")
            # Nested species dict form
            nd2 = CycleNodeIR.from_dict({"species": {"name": raw_name, "placeholder": True}, "label": dup_lbl})
            self.assertEqual(nd2.species.name, expected_clean)
            self.assertEqual(nd2.label, "", f"应抑制冗余外标 {dup_lbl!r} on {raw_name!r}")

        # 独立化合物编号 "A"/"1" 保留；中文外标不加粗
        nd_distinct = CycleNodeIR.from_dict({"name": "Pd(0)L2", "label": "A", "placeholder": True})
        self.assertEqual(nd_distinct.label, "A")

        scheme = CatalyticCycleScheme(
            nodes=[
                CycleNodeSpec(_u_ph("[Ir(III)] 基态光催化剂"), outer_label="Ir(III)"),
                CycleNodeSpec(_u_ph("Ph-Ni(II)-I 氧化加成中间体"), outer_label="Ni(II)"),
                CycleNodeSpec(_u_ph("Ph-Ni(III)(CH3)(I) 甲基捕获中间体"), outer_label="Ni(III)"),
                CycleNodeSpec(_u_ph("Pd(0)L2"), outer_label="催化剂"),
            ],
            edges=[CycleEdgeSpec() for _ in range(4)],
        )
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        texts = ["".join(t.itertext()).strip() for t in root.findall(".//t")]
        for dup in ("Ir(III)", "Ni(II)", "Ni(III)"):
            self.assertNotIn(dup, texts, f"不应再渲染冗余外粗体标签 {dup!r}")
        self.assertIn("Ph-Ni(II)-I", texts)
        self.assertIn("Ph-Ni(III)(CH3)(I)", texts)
        self.assertFalse(any(t.endswith("-") for t in texts), f"存在行尾连字符断行: {texts}")
        # 中文外标「催化剂」保留且不加粗（face 含 FACE_BOLD=1 位为 0）
        cat_t = next(t for t in root.findall(".//t") if "".join(t.itertext()).strip() == "催化剂")
        for s in cat_t.findall("s"):
            self.assertEqual(int(s.get("face") or "0") & 1, 0, "中文外标不应加粗")

    def test_5_set_bridge_from_node_auto_couples_facing_arcs_away_from_ni_node(self):
        # 故意以 LLM 常见的 from_node/to_node 写法传入 SET 桥接（且左环顺时针、需要旋转朝向通道）
        scheme = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="cw",
                    center_label="光氧化还原循环",
                    nodes=[
                        CycleNodeSpec(_u_ph("[Ir(III)] 基态光催化剂"), outer_label="Ir(III)"),
                        CycleNodeSpec(_u_ph("[Ir(III)]* 光激发态"), outer_label="Ir(III)*"),
                        CycleNodeSpec(_u_ph("[Ir(II)] 还原态"), outer_label="Ir(II)"),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hv"]),
                        CycleEdgeSpec(label="还原猝灭", entering=[CycleBranchSpec("in", text="CH3BF3K")], leaving=[CycleBranchSpec("out", text="•CH3")]),
                        CycleEdgeSpec(label="SET 再生"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="镍催化循环",
                    nodes=[
                        CycleNodeSpec(_u_ph("Ni(0) 活性催化剂"), outer_label="Ni(0)"),
                        CycleNodeSpec(_u_ph("Ph-Ni(II)-I 氧化加成中间体"), outer_label="Ni(II)"),
                        CycleNodeSpec(_u_ph("Ph-Ni(III)(CH3)(I) 甲基捕获中间体"), outer_label="Ni(III)"),
                        CycleNodeSpec(_u_ph("Ni(I) 碘化物"), outer_label="Ni(I)"),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u_smi("Ic1ccccc1", "碘苯")])]),
                        CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="•CH3")]),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u_smi("Cc1ccccc1", "甲苯")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- I-")]),
                    ],
                ),
            ],
            bridges=[
                CycleBridgeSpec(
                    kind="transfer",
                    from_cycle=0,
                    from_node=2,  # Ir(II) -> 应自动映射至 Ir(II) -> Ir(III) 氧化还原弧
                    to_cycle=1,
                    to_node=3,    # Ni(I)  -> 应自动映射至 Ni(I) -> Ni(0) 氧化还原弧
                    label="SET (e-)",
                )
            ],
        )
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        # 1. 严格水平桥接（|tilt| == 0.0°）、0.0 pt² 重叠、纯黑白、零冗余外标、零化学式断行
        tilt = ga.audit_straight_arrow_tilt(res.cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, tilt)
        self.assertEqual(tilt.max_tilt_deg, 0.0)
        ov = ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(res.cdxml).passed)

        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        # 找到跨通道 SET 水平直箭头，验证其不指向 Ni(I) 节点盒且与所有面对节点盒垂直净空 >= 10.0 pt
        ch_mid = 0.5 * (res.cycle_bounds[0].right + res.cycle_bounds[1].left)
        bridge_arrs = [
            arr
            for arr in root.findall(".//arrow")
            if not arr.get("AngularSize")
            and min(float(arr.get("Tail3D").split()[0]), float(arr.get("Head3D").split()[0]))
            <= ch_mid
            <= max(float(arr.get("Tail3D").split()[0]), float(arr.get("Head3D").split()[0]))
        ]
        self.assertEqual(len(bridge_arrs), 1)
        ty = float(bridge_arrs[0].get("Tail3D").split()[1])
        hy = float(bridge_arrs[0].get("Head3D").split()[1])
        self.assertAlmostEqual(ty, hy, places=2)
        ni0_box = res.node_boxes[3]  # Ni(0)
        ni1_box = res.node_boxes[6]  # Ni(I)
        v_clear_ni1 = max(ni1_box.top - hy, hy - ni1_box.bottom, 0.0)
        v_clear_ni0 = max(ni0_box.top - hy, hy - ni0_box.bottom, 0.0)
        self.assertGreaterEqual(v_clear_ni1, 10.0, f"SET 箭尖未远离 Ni(I) 节点盒: y={hy:.1f} vs {ni1_box}")
        self.assertGreaterEqual(v_clear_ni0, 10.0, f"SET 箭尖未远离 Ni(0) 节点盒: y={hy:.1f} vs {ni0_box}")

        # 2. 左环原本 CW 时 edge 2 朝西，旋转后应朝东面向中央通道（Ir 弧端点与箭尾紧贴）
        tx = float(bridge_arrs[0].get("Tail3D").split()[0])
        hx = float(bridge_arrs[0].get("Head3D").split()[0])
        ir_cx, ir_cy = res.cycle_centers[0]
        ni_cx, ni_cy = res.cycle_centers[1]
        self.assertGreater(tx, ir_cx, "SET 箭尾应位于左环东侧面对面弧外缘")
        self.assertLess(hx, ni_cx, "SET 箭尖应位于右环西侧面对面弧外缘")

    def test_6_universal_hv_to_greek_h_nu_normalization(self):
        from chemchat.richtext import FACE_ITALIC, FACE_PLAIN, rich_runs_detailed
        from chemchat.xml_emit.doc import GREEK_FONT_ID, GREEK_FONT_NAME

        # 6a. richtext.py：hv / Hv / HV / 2hv 在 italics=True 与 italics=False 下均归一为斜体 hν
        for italics_flag in (True, False):
            for raw in ("hv", "Hv", "HV", "hν"):
                r = rich_runs_detailed(raw, italics=italics_flag)
                self.assertEqual(r.runs, [("h\u03bd", FACE_ITALIC)], (raw, italics_flag))
            r2 = rich_runs_detailed("2hv", italics=italics_flag)
            self.assertEqual(r2.runs, [("2", FACE_PLAIN), ("h\u03bd", FACE_ITALIC)], italics_flag)

        # 6b. 催化循环边试剂与边标签中的 hv / Hv / 2hv 全部输出 Times New Roman 斜体 hν 且通过 audit_chemical_notation
        scheme = CatalyticCycleScheme(
            nodes=[CycleNodeSpec(_u_ph("Ir(III)")), CycleNodeSpec(_u_ph("*Ir(III)")), CycleNodeSpec(_u_ph("Ir(II)"))],
            edges=[
                CycleEdgeSpec(label="光激发 (Hv)", reagents=["hv"]),
                CycleEdgeSpec(label="双光子", reagents=["2hv"]),
                CycleEdgeSpec(label="SET 再生"),
            ],
            center_label="光催化循环",
        )
        res = plan_catalytic_cycle(scheme, page_w=540.0, style="ACS 1996")
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        all_txt = "\n".join("".join(t.itertext()) for t in root.findall(".//t"))
        self.assertNotIn("hv", all_txt)
        self.assertNotIn("Hv", all_txt)
        self.assertNotIn("HV", all_txt)
        self.assertIn("h\u03bd", all_txt)
        font_map = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
        hnu_runs = [s for s in root.findall(".//t/s") if "h\u03bd" in (s.text or "")]
        self.assertGreaterEqual(len(hnu_runs), 3)
        for s in hnu_runs:
            self.assertEqual(font_map.get(s.get("font")), GREEK_FONT_NAME)
            self.assertEqual(s.get("font"), str(GREEK_FONT_ID))
            self.assertTrue(int(s.get("face") or "0") & FACE_ITALIC)


if __name__ == "__main__":
    unittest.main()

"""Batch H Final Acceptance Closure Regression Suite.

Covers all 4 acceptance deliverables:
  1. SN2 TS Anti-Regression:
     - `sn2_tbp` / carbon `trigonal_bipyramid` and 5-solid-bond carbon TS stages
       auto-convert to horizontal 180° Display="Dash" HO···C(H3)···Br TBP.
     - No redundant δ-/δ+ on isolated formal ions (HO-, Br-); automatic δ-/δ+/δ-
       inside collinear SN2 TS when omitted or unmatched.
     - 3D Walden reactant HO- -> C curved arrow has zero crossing (min_dist >= 2.0 pt)
       with all 3 C-H bonds, and C-Br -> Br arrow is crisp.
  2. Coordination & Gallery:
     - Anionic X-type ligands (Cl, Br, I, F, etc.) are always covalent Order="1"
       (never Order="dative"); trans-PdCl2(PPh3)2 has 0 dative on Cl and 2 on PPh3.
     - Mixed CJK+formula captions emit full subscripts/superscripts, clean paren spacing,
       and pass audit_cjk_font_hygiene (without breaking CJK locant italics).
     - 3-structure gallery lays out horizontally 1x3 (cols == 3) with wrapped 2-line
       captions and strict real-font left-edge clamp min_real_x >= 36.0 pt.
  3. Dual Ir/Ni Cycle:
     - Duplicate SET tokens in bridge/edge reagents stripped (0 duplicate isolated SET);
       "SET 生成 CH3•" subscripted to CH₃•.
     - Semantic bridge auto-snap (SET -> 还原消除 snaps to SET 还原; CH3• -> Ni(I)
       snaps to 还原淬灭 -> 自由基捕获) + agent pre-commit guard.
     - Tight leaving 甲苯 tip alignment (|ang_dev| <= 18°, tip_dist <= 8.0 pt, ahead).
  4. Micro-Polishes & Eval:
     - 3-step CN Aspirin Amide below-arrow conditions uniform <= 2 lines on 1 row
       (<= 504 pt, 0.0 pt² overlaps) on both Letter and A4.
     - Br• radical dot tucked at r shoulder (cx_dot = lbl_box.right + 2.4*scale,
       radius = 9.5*scale, standalone_dots == 0, audit_radical_dedup PASS).
     - Offline routing eval 100% pass + strict monochrome & budget gates.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import write_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.compounds import Compound
from chemchat.coord_templates import build_coord_template, infer_coord_template
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
    _normalize_dual_bridges_for_layout,
    plan_catalytic_cycle,
)
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.ir import CycleBridgeIR, CycleEdgeIR, dedupe_cycle_reagents
from chemchat.layout import arrange, wrap_mol_caption
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MECH_TAG_NAME,
    MechAnnotationSpec,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.model import Mol2D
from chemchat.options import RenderOptions
from chemchat.placement import choose_cols, pack_grid
from chemchat.prepare import Unit, prepare_units
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
from chemchat.richtext import (
    FACE_BOLD,
    FACE_FORMULA,
    FACE_PLAIN,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    normalize_parentheses,
    rich_runs_detailed,
)
from chemchat.runner import Runner
from evals.run_routing_eval import run_eval
from fakecom import FakeApp

try:
    from tests import golden_auditor as ga
except ImportError:
    import golden_auditor as ga  # type: ignore[no-redef]


def _u(smi: str, name: str = "", *, partial_bonds=None) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name)
    else:
        dep = depict(smi, name=name)
    return Unit(dep.mol2d, smiles=smi, source="batch_h_test", query=name)


def _ph(name: str) -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _assert_monochrome(tc: unittest.TestCase, xml: str, label: str = "") -> None:
    root = ga.parse_cdxml_root(xml)
    colored = [
        (el.tag, el.get("id"), el.get("color"))
        for el in root.iter()
        if el.tag in ("n", "b", "s", "t", "graphic", "arrow", "curve") and el.get("color") is not None
    ]
    tc.assertEqual(colored, [], f"Expected monochrome black & white {label}, found colors: {colored}")


def _pt_to_seg_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _segs_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    def _orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _sample_cdxml_arc(ar: ET.Element, steps: int = 64) -> list[tuple[float, float]]:
    tx, ty = (float(v) for v in (ar.get("Tail3D") or "0 0").split()[:2])
    hx, hy = (float(v) for v in (ar.get("Head3D") or "0 0").split()[:2])
    cx, cy = (float(v) for v in (ar.get("Center3D") or "0 0").split()[:2])
    ang_deg = float(ar.get("AngularSize") or "0")
    a0 = math.atan2(ty - cy, tx - cx)
    rad = math.hypot(tx - cx, ty - cy)
    end_pos = (cx + rad * math.cos(a0 + math.radians(ang_deg)), cy + rad * math.sin(a0 + math.radians(ang_deg)))
    end_neg = (cx + rad * math.cos(a0 - math.radians(ang_deg)), cy + rad * math.sin(a0 - math.radians(ang_deg)))
    sign = 1.0 if math.hypot(end_pos[0] - hx, end_pos[1] - hy) < math.hypot(end_neg[0] - hx, end_neg[1] - hy) else -1.0
    return [
        (
            cx + rad * math.cos(a0 + sign * math.radians(ang_deg) * (k / steps)),
            cy + rad * math.sin(a0 + sign * math.radians(ang_deg) * (k / steps)),
        )
        for k in range(steps + 1)
    ]


def _branch_arrow_metrics(arr: ET.Element) -> dict[str, float]:
    tx, ty = (float(v) for v in (arr.get("Tail3D") or "0 0").split()[:2])
    hx, hy = (float(v) for v in (arr.get("Head3D") or "0 0").split()[:2])
    acx, acy = (float(v) for v in (arr.get("Center3D") or "0 0").split()[:2])
    mx, my = (float(v) for v in (arr.get("MajorAxisEnd3D") or "0 0").split()[:2])
    ang_deg = float(arr.get("AngularSize") or "0")
    rx, ry = hx - acx, hy - acy
    rlen = math.hypot(rx, ry) or 1.0
    ux, uy = rx / rlen, ry / rlen
    fwd_x, fwd_y = (-uy, ux) if ang_deg < 0 else (uy, -ux)
    return {
        "tx": tx,
        "ty": ty,
        "hx": hx,
        "hy": hy,
        "acx": acx,
        "acy": acy,
        "r": math.hypot(mx - acx, my - acy),
        "fwd_x": fwd_x,
        "fwd_y": fwd_y,
    }


def _point_to_box_dist(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return math.hypot(dx, dy)


class TestDeliverable1SN2TSAntiRegression(unittest.TestCase):
    def test_sn2_tbp_and_carbon_tbp_force_horizontal_180_dash(self) -> None:
        cases = [
            ("sn2_tbp", {}),
            ("trigonal_bipyramid", {"center": "C", "ligands": ["HO", "Br", "H", "H", "H"], "axial": "vertical"}),
            ("trigonal_bipyramid", {"center": "C", "ligands": ["H", "H", "H", "Br", "OH"]}),
        ]
        for alias, params in cases:
            with self.subTest(alias=alias, params=params):
                m = build_coord_template(alias, params)
                self.assertEqual(len(m.atoms), 6)
                c_at = m.atoms[0]
                self.assertEqual(c_at.symbol, "C")
                dash_bonds = [b for b in m.bonds if b.display == "Dash"]
                solid_bonds = [b for b in m.bonds if b.display != "Dash"]
                self.assertEqual(len(dash_bonds), 2)
                self.assertEqual(len(solid_bonds), 3)
                # Horizontal 180° O···C···Br axis
                ax_atoms = [m.atoms[b.b if b.a == 0 else b.a] for b in dash_bonds]
                for a in ax_atoms:
                    self.assertAlmostEqual(a.y, c_at.y, delta=0.05)
                    self.assertGreaterEqual(abs(a.x - c_at.x), 22.0)
                self.assertLess(ax_atoms[0].x, c_at.x)
                self.assertGreater(ax_atoms[1].x, c_at.x)
                self.assertEqual({b.partial for b in dash_bonds}, {"forming", "breaking"})
                self.assertEqual({b.display for b in solid_bonds}, {"", "WedgeBegin", "WedgedHashBegin"})

    def test_agent_guard_rejects_solid_carbon_tbp_and_5bond_carbon_ts(self) -> None:
        base_s1 = {"id": "s1", "kind": "species", "species": [{"name": "OH-", "smiles": "[OH-:1]"}, {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"}]}
        base_s2 = {"id": "s2", "kind": "species", "species": [{"name": "CH3OH", "smiles": "[CH3:2][OH:1]"}, {"name": "Br-", "smiles": "[Br-:3]"}]}
        arrows = [{"from_stage": "s1", "to_stage": "ts"}, {"from_stage": "ts", "to_stage": "s2"}]

        bad_tbp = {
            "stages": [
                base_s1,
                {
                    "id": "ts",
                    "kind": "ts",
                    "bracket_charge": "-",
                    "species": [{"name": "TS", "coord_template": "trigonal_bipyramid", "template_params": {"center": "C", "ligands": ["HO", "Br", "H", "H", "H"]}}],
                },
                base_s2,
            ],
            "arrows": arrows,
        }
        errs_tbp = agent._find_tool_validation_errors("draw_mechanism", bad_tbp)
        self.assertTrue(any("trigonal_bipyramid" in e for e in errs_tbp), errs_tbp)

        bad_5bond = {
            "stages": [
                base_s1,
                {"id": "ts", "kind": "ts", "bracket_charge": "-", "species": [{"name": "TS", "smiles": "[OH:1][CH3:2][Br:3]"}]},
                base_s2,
            ],
            "arrows": arrows,
        }
        errs_5b = agent._find_tool_validation_errors("draw_mechanism", bad_5bond)
        self.assertTrue(any("5 配位实键碳" in e for e in errs_5b), errs_5b)

        good_sn2 = {
            "stages": [
                base_s1,
                {
                    "id": "ts",
                    "kind": "ts",
                    "bracket_charge": "-",
                    "species": [{"name": "TS", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                    "partial_bonds": [
                        {"a_map": 1, "b_map": 2, "kind": "forming"},
                        {"a_map": 2, "b_map": 3, "kind": "breaking"},
                    ],
                },
                base_s2,
            ],
            "arrows": arrows,
        }
        self.assertEqual(agent._find_tool_validation_errors("draw_mechanism", good_sn2), [])

    def test_runner_auto_converts_5bond_carbon_and_tbp_ts_stages(self) -> None:
        ts_variants = [
            ("5bond_mapped", {"name": "TS", "smiles": "[OH:1][CH3:2][Br:3]"}),
            ("5bond_unmapped", {"name": "TS", "smiles": "O[CH3]Br"}),
            ("5bond_explicit_h", {"name": "TS", "smiles": "OC([H])([H])([H])Br"}),
            ("tbp_c_reordered", {"name": "TS", "coord_template": "trigonal_bipyramid", "template_params": {"center": "C", "ligands": ["H", "H", "H", "Br", "OH"]}}),
            ("sn2_tbp_alias", {"name": "TS", "coord_template": "sn2_tbp", "template_params": {}}),
        ]
        for label, ts_sp in ts_variants:
            with self.subTest(variant=label):
                plan = {
                    "action": "draw_mechanism",
                    "draw_mechanism": {
                        "stages": [
                            {"id": "s1", "kind": "species", "species": [{"name": "OH-", "smiles": "[OH-:1]"}, {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"}]},
                            {"id": "ts", "kind": "ts", "bracket_charge": "-", "species": [ts_sp]},
                            {"id": "s2", "kind": "species", "species": [{"name": "CH3OH", "smiles": "[CH3:2][OH:1]"}, {"name": "Br-", "smiles": "[Br-:3]"}]},
                        ],
                        "arrows": [{"from_stage": "s1", "to_stage": "ts"}, {"from_stage": "ts", "to_stage": "s2"}],
                    },
                }
                with tempfile.TemporaryDirectory() as td:
                    app = FakeApp(page=(540, 720), drawing_space=0, recenter=(270, 360))
                    runner = Runner(
                        {"out_dir": td, "style": "ACS 1996"},
                        port_factory=lambda: ComPort(worker=ComWorker(timeout=3, grace=0.2), app_factory=lambda: app, settle=0.0),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan},
                        checker=lambda u, x, n: [{"status": "ok"} for _ in u],
                    )
                    res = runner.run("画 SN2 机理", "sk-test")
                    self.assertTrue(res.ok, f"{label}: {res.summary}")
                    xml = app.docs[0]._export()
                    root = ET.fromstring(xml)
                    ts_frag = next(
                        f for f in root.iter("fragment")
                        if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag"))
                    )
                    nodes = {n.get("id"): (n.get("Element") or "6", tuple(float(v) for v in (n.get("p") or "0 0").split()[:2])) for n in ts_frag.findall("n")}
                    self.assertEqual(len(nodes), 6)
                    dash_bs = [b for b in ts_frag.findall("b") if b.get("Display") == "Dash"]
                    solid_bs = [b for b in ts_frag.findall("b") if b.get("Display") != "Dash"]
                    self.assertEqual(len(dash_bs), 2, f"{label}: expected 2 Dash partial bonds")
                    self.assertEqual(len(solid_bs), 3, f"{label}: expected 3 solid equatorial C-H bonds")
                    for b in dash_bs:
                        (_, (x1, y1)), (_, (x2, y2)) = nodes[b.get("B")], nodes[b.get("E")]
                        self.assertAlmostEqual(y1, y2, delta=0.1, msg=f"{label}: partial bond not horizontal")
                        self.assertGreaterEqual(abs(x2 - x1), 22.0)
                    deltas = ["".join(t.itertext()).strip() for t in root.iter("t") if "\u03b4" in "".join(t.itertext())]
                    self.assertEqual(sorted(deltas), ["\u03b4+", "\u03b4\u2212", "\u03b4\u2212"])
                    self.assertEqual(lint_cdxml(xml).issues, [])
                    _assert_monochrome(self, xml, label)

    def test_no_redundant_delta_on_isolated_ions_and_auto_ts_deltas(self) -> None:
        for ts_annots in ([], [MechAnnotationSpec("delta_minus", 99)]):
            with self.subTest(ts_annots=ts_annots):
                sc = MechanismScheme(
                    stages=[
                        MechStageSpec(
                            "s1",
                            "species",
                            [_u("[OH-:1]", "OH-"), _u("[CH3:2][Br:3]", "CH3Br")],
                            annotations=[MechAnnotationSpec("delta_minus", 1, species_index=0)],
                        ),
                        MechStageSpec(
                            "ts",
                            "ts",
                            [_u("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])],
                            bracket_charge="-",
                            annotations=list(ts_annots),
                        ),
                        MechStageSpec(
                            "s2",
                            "species",
                            [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")],
                            annotations=[MechAnnotationSpec("delta_minus", 3, species_index=1)],
                        ),
                    ],
                    arrows=[MechArrowSpec("s1", "ts", reagents_above=["H2O"]), MechArrowSpec("ts", "s2")],
                    layout="linear",
                    expand_walden_3d=True,
                )
                res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
                root = ET.fromstring(res.cdxml)
                ts_brk = next(g for g in root.iter("graphic") if g.get("GraphicType") == "Bracket")
                bx0, by0, bx1, by1 = (float(v) for v in (ts_brk.get("BoundingBox") or "0 0 0 0").split()[:4])
                delta_ts = [t for t in root.iter("t") if "\u03b4" in "".join(t.itertext())]
                self.assertEqual(len(delta_ts), 3)
                self.assertEqual(sorted("".join(t.itertext()).strip() for t in delta_ts), ["\u03b4+", "\u03b4\u2212", "\u03b4\u2212"])
                # All 3 deltas sit inside TS bracket; 0 on isolated HO- or Br-
                for t in delta_ts:
                    tx, ty = (float(v) for v in (t.get("p") or "0 0").split()[:2])
                    self.assertGreaterEqual(tx, bx0)
                    self.assertLessEqual(tx, bx1)
                self.assertEqual(lint_cdxml(res.cdxml).issues, [])
                _assert_monochrome(self, res.cdxml, "SN2 auto TS deltas")

    def test_walden_3d_curved_arrows_zero_ch_crossing_and_crisp_cbr_arrow(self) -> None:
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "s1",
                    "species",
                    [_u("[OH-:1]", "OH-"), _u("[CH3:2][Br:3]", "CH3Br")],
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                            electrons=2,
                        ),
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=3),
                            electrons=2,
                        ),
                    ],
                ),
                MechStageSpec(
                    "ts",
                    "ts",
                    [_u("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])],
                    bracket_charge="-",
                ),
                MechStageSpec("s2", "species", [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")]),
            ],
            arrows=[MechArrowSpec("s1", "ts", reagents_above=["H2O"]), MechArrowSpec("ts", "s2")],
            layout="linear",
            expand_walden_3d=True,
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res.cdxml)
        frags = list(root.iter("fragment"))
        f_reac = frags[1]
        r_pos = {n.get("id"): tuple(float(v) for v in (n.get("p") or "0 0").split()[:2]) for n in f_reac.findall("n")}
        r_el = {n.get("id"): (n.get("Element") or "6") for n in f_reac.findall("n")}
        ch_bonds = [(r_pos[b.get("B")], r_pos[b.get("E")]) for b in f_reac.findall("b") if "1" in (r_el[b.get("B")], r_el[b.get("E")])]
        self.assertEqual(len(ch_bonds), 3)

        curved = [ar for ar in root.iter("arrow") if ar.get("AngularSize") is not None]
        self.assertEqual(len(curved), 2)

        # Attack arrow HO- -> C: zero crossing and min_dist >= 2.0 pt against all 3 C-H bonds
        pts_atk = _sample_cdxml_arc(curved[0], steps=64)
        for b1, b2 in ch_bonds:
            for k in range(len(pts_atk) - 1):
                self.assertFalse(_segs_intersect(pts_atk[k], pts_atk[k + 1], b1, b2), "HO- -> C crossed a C-H bond!")
        min_d_atk = min(_pt_to_seg_dist(p, b1, b2) for p in pts_atk for b1, b2 in ch_bonds)
        self.assertGreaterEqual(min_d_atk, 2.0, f"HO- -> C came too close to C-H bonds: {min_d_atk:.3f} pt")

        # Cleavage arrow C-Br -> Br: crisp launch from C-Br midpoint, clean arrival at Br, zero C-H crossing
        c_pt = next(p for nid, p in r_pos.items() if r_el[nid] == "6")
        br_pt = next(p for nid, p in r_pos.items() if r_el[nid] == "35")
        mid_cbr = (0.5 * (c_pt[0] + br_pt[0]), 0.5 * (c_pt[1] + br_pt[1]))
        pts_clv = _sample_cdxml_arc(curved[1], steps=48)
        for b1, b2 in ch_bonds:
            for k in range(len(pts_clv) - 1):
                self.assertFalse(_segs_intersect(pts_clv[k], pts_clv[k + 1], b1, b2))
        self.assertLessEqual(math.hypot(pts_clv[0][0] - mid_cbr[0], pts_clv[0][1] - mid_cbr[1]), 5.0)
        self.assertLessEqual(math.hypot(pts_clv[-1][0] - br_pt[0], pts_clv[-1][1] - br_pt[1]), 8.0)
        self.assertGreaterEqual(math.hypot(pts_clv[-1][0] - pts_clv[0][0], pts_clv[-1][1] - pts_clv[0][1]), 9.0)
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "SN2 3D curved arrows")


class TestDeliverable2CoordinationAndGallery(unittest.TestCase):
    def test_anionic_x_ligands_never_dative_and_trans_pdcl2_pph3_2_bonds(self) -> None:
        inferred_tpl, inferred_params = infer_coord_template("反式-PdCl2(PPh3)2(平面四方)")
        self.assertEqual(inferred_tpl, "square_planar")

        pd_variants = [
            ("inferred", inferred_params),
            ("dative_true", {"metal": "Pd", "ligands": ["Cl", "PPh3", "Cl", "PPh3"], "dative": True}),
            ("bond_displays_all_dative", {"metal": "Pd", "ligands": ["Cl", "PPh3", "Cl", "PPh3"], "bond_displays": ["Dative"] * 4}),
            ("dative_auto", {"metal": "Pd", "ligands": ["Cl", "PPh3", "Cl", "PPh3"], "dative": "auto"}),
        ]
        for tag, params in pd_variants:
            with self.subTest(variant=tag):
                m = build_coord_template("square_planar", params)
                xml = write_cdxml(arrange([m], cols=1))
                root = ET.fromstring(xml)
                nodes = {n.get("id"): (n.get("Element") or "6", "".join(n.itertext()).strip()) for n in root.iter("n")}
                cl_dative = 0
                cl_cov = 0
                pph3_dative = 0
                for b in root.iter("b"):
                    e1, t1 = nodes[b.get("B")]
                    e2, t2 = nodes[b.get("E")]
                    is_dat = (b.get("Order") or "").lower() == "dative"
                    if "17" in (e1, e2):
                        if is_dat:
                            cl_dative += 1
                        else:
                            cl_cov += 1
                            self.assertEqual(b.get("Order"), "1")
                    if "15" in (e1, e2) or "PPh3" in (t1, t2):
                        if is_dat:
                            pph3_dative += 1
                self.assertEqual(cl_dative, 0, f"{tag}: Cl must NEVER have dative bond")
                self.assertEqual(cl_cov, 2, f"{tag}: expected 2 covalent Pd-Cl bonds")
                self.assertEqual(pph3_dative, 2, f"{tag}: expected 2 dative PPh3->Pd bonds")
                _assert_monochrome(self, xml, tag)

        # Also verify other halides (Br, I, F) never get dative even under dative=True
        for hal in ("Cl", "Br", "I", "F"):
            m_hal = build_coord_template("square_planar", {"metal": "Pt", "ligands": [hal, "NH3", hal, "NH3"], "dative": True})
            hal_dative = sum(
                1 for b in m_hal.bonds
                if b.display.lower() == "dative"
                and hal in (m_hal.atoms[b.a].symbol, m_hal.atoms[b.b].symbol)
            )
            self.assertEqual(hal_dative, 0, f"{hal} must never be dative")

    def test_mixed_cjk_formula_captions_subscripts_superscripts_and_hygiene(self) -> None:
        # 1. 反式-PdCl2(PPh3)2(平面四方)
        norm1 = normalize_parentheses("反式-PdCl2(PPh3)2(平面四方)")
        self.assertEqual(norm1, "反式-PdCl2(PPh3)2 (平面四方)")
        rr1 = rich_runs_detailed("反式-PdCl2(PPh3)2(平面四方)", base_face=1, formula_mode="explicit")
        self.assertTrue(rr1.has_formula)
        self.assertEqual(
            [txt for txt, face in rr1.runs if face & FACE_SUBSCRIPT],
            ["2", "3", "2"],
        )

        # 2. [Ir(ppy)2Cl2]- (八面体)
        rr2 = rich_runs_detailed("[Ir(ppy)2Cl2]- (八面体)", base_face=1, formula_mode="explicit")
        self.assertTrue(rr2.has_formula)
        self.assertEqual([txt for txt, face in rr2.runs if face & FACE_SUBSCRIPT], ["2", "2"])
        self.assertIn(("\u2212", FACE_SUPERSCRIPT), rr2.runs)

        # 3. SET 生成 CH3•
        rr3 = rich_runs_detailed("SET 生成 CH3\u2022", base_face=FACE_PLAIN, formula_mode="explicit")
        self.assertTrue(rr3.has_formula)
        self.assertIn(("3", FACE_SUBSCRIPT), rr3.runs)
        self.assertIn(("\u2022", FACE_BOLD), rr3.runs)

        # 4. Guard against CJK locant italic regression (N-甲基, 1H-吲哚, 2H-吡喃)
        for loc_txt in ("N-甲基-2-乙酰氧基苯甲酰胺", "O-甲基", "1H-吲哚", "2H-吡喃"):
            rr_loc = rich_runs_detailed(loc_txt, base_face=FACE_PLAIN, formula_mode="explicit")
            self.assertTrue(rr_loc.has_italic, f"Lost locant italic on {loc_txt!r}: {rr_loc.runs}")
            self.assertFalse(any(face & FACE_SUPERSCRIPT for _, face in rr_loc.runs), f"False charge/isotope on {loc_txt!r}: {rr_loc.runs}")

    def test_three_structure_gallery_1x3_wrapped_captions_and_left_clamp(self) -> None:
        specs = [
            ("反式-PdCl2(PPh3)2(平面四方)", *infer_coord_template("反式-PdCl2(PPh3)2(平面四方)")),
            ("[Ir(ppy)2Cl2]- (八面体)", *infer_coord_template("[Ir(ppy)2Cl2]- (八面体)")),
            ("甲基环己烷 椅式构象", *infer_coord_template("甲基环己烷 椅式构象（标 ax/eq）")),
        ]
        mols = [build_coord_template(tpl, params, name=cap) for cap, tpl, params in specs]
        b0 = mols[0].bbox()
        self.assertEqual(wrap_mol_caption(mols[0].name, 10.0, b0[2] - b0[0]), ["反式-PdCl2(PPh3)2", "(平面四方)"])

        for pw in (540.0, 523.2):
            with self.subTest(page_w=pw):
                cols = choose_cols(3, lambda c: pack_grid(mols, c, page_w=pw, page_h=720.0, margin=36.0), pw, 720.0, 36.0)
                self.assertEqual(cols, 3)
                xml = write_cdxml(arrange(mols, cols=cols, page_w=pw))
                pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
                self.assertTrue(pb.passed, pb)
                self.assertGreaterEqual(pb.min_x, 36.0)
                self.assertEqual(pb.width_pages, 1)
                cjk = ga.audit_cjk_font_hygiene(xml)
                self.assertTrue(cjk.passed, cjk.violations)
                self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
                self.assertEqual(lint_cdxml(xml).issues, [])
                _assert_monochrome(self, xml, f"3-gallery pw={pw}")

        # Stress test left-edge real-font clamp on narrow page with extra-long left CJK caption
        m_long = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["Cl", "PPh3", "Cl", "PPh3"], "dative": "auto"},
            name="反式-二氯双(三苯基膦)合钯(II) 平面四方配合物",
        )
        xml_stress = write_cdxml(arrange([m_long, mols[1], mols[2]], cols=3, page_w=460.0))
        pb_s = ga.audit_page_and_bounds(xml_stress, max_width_pt=504.0, min_left_pt=36.0)
        self.assertGreaterEqual(pb_s.min_x, 36.0)
        self.assertTrue(ga.audit_cjk_font_hygiene(xml_stress).passed)


class TestDeliverable3DualIrNiCycle(unittest.TestCase):
    def _miswired_ir_ni_scheme(self) -> CatalyticCycleScheme:
        return CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="Ir(III)/Ir(II)",
                    nodes=[
                        CycleNodeSpec(_ph("Ir(III)")),
                        CycleNodeSpec(_ph("*Ir(III)")),
                        CycleNodeSpec(_ph("Ir(II)")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(label="还原淬灭", reagents=["SET 生成 CH3\u2022"]),
                        CycleEdgeSpec(label="SET 氧化", reagents=["SET"]),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="镍催化循环",
                    center_sublabel="Ni(0)/Ni(II)/Ni(III)/Ni(I)",
                    nodes=[
                        CycleNodeSpec(_ph("Ni(0)L2")),
                        CycleNodeSpec(_ph("Ph-Ni(II)(I)L2")),
                        CycleNodeSpec(_ph("Ph-Ni(III)(Me)(I)L2")),
                        CycleNodeSpec(_ph("Ni(I)(I)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u("Ic1ccccc1", "碘苯")])]),
                        CycleEdgeSpec(label="自由基捕获"),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u("Cc1ccccc1", "甲苯")])]),
                        CycleEdgeSpec(label="SET 还原", reagents=["SET"]),
                    ],
                ),
            ],
            bridges=[
                # Mis-wired SET -> 还原消除 (edge 2) + duplicate SET reagent
                CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=2, label="单电子转移 (SET)", reagents=["SET"]),
                # Mis-wired CH3• -> Ni(I) (node 3) + duplicate SET reagent
                CycleBridgeSpec(from_cycle=0, from_node=1, to_cycle=1, to_node=3, label="SET 生成 CH3\u2022", reagents=["SET"]),
            ],
        )

    def test_duplicate_set_stripped_and_ch3_radical_subscripted(self) -> None:
        self.assertEqual(dedupe_cycle_reagents("单电子转移 (SET)", ["SET", "set"]), [])
        self.assertEqual(dedupe_cycle_reagents("SET 还原", ["SET", "- I-"]), ["- I-"])
        self.assertEqual(dedupe_cycle_reagents("光激发 (Hv)", ["hv"]), ["hv"])
        self.assertEqual(dedupe_cycle_reagents("SET", ["e-"]), ["e-"])

        ed_ir = CycleEdgeIR.from_dict({"label": "SET 还原", "reagents": ["SET"]})
        self.assertEqual(ed_ir.reagents, [])
        br_ir = CycleBridgeIR.from_dict({"from_cycle": 0, "from_edge": 2, "to_cycle": 1, "to_edge": 3, "label": "单电子转移 (SET)", "reagents": ["SET"]})
        self.assertEqual(br_ir.reagents, [])

        res = plan_catalytic_cycle(self._miswired_ir_ni_scheme(), page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res.cdxml)
        all_texts = ["".join(t.itertext()).strip() for t in root.iter("t")]
        self.assertEqual(sum(1 for tx in all_texts if tx == "SET"), 0, f"Duplicate isolated SET found: {all_texts}")

        ch3_ts = [t for t in root.iter("t") if "CH3\u2022" in "".join(t.itertext())]
        self.assertGreaterEqual(len(ch3_ts), 2, "Expected 'CH3•' paired outer branch texts")
        for t in ch3_ts:
            runs = [(s.text or "", int(s.get("face") or "0")) for s in t.findall("s")]
            has_sub = any(("3" in txt and (face & FACE_SUBSCRIPT or face & FACE_FORMULA)) for txt, face in runs)
            has_bold_dot = any(txt == "\u2022" and (face & FACE_BOLD) for txt, face in runs)
            self.assertTrue(has_sub, f"CH3• missing subscript in runs={runs}")
            self.assertTrue(has_bold_dot, f"CH3• missing bold dot in runs={runs}")

        # Central corridor has ONLY 1 clean horizontal SET bridge (0 dead-end mid-air radical arrows)
        straight_arrows = [ar for ar in root.iter("arrow") if abs(float(ar.get("AngularSize") or "0")) <= 1e-3]
        self.assertEqual(len(straight_arrows), 1, f"Expected 1 straight SET bridge, got {len(straight_arrows)}")
        self.assertEqual(len(res.bridge_boxes), 1)
        r0, r1 = res.cycle_radii
        self.assertGreaterEqual(r0 / r1, 0.90, f"Dual radii imbalanced: {res.cycle_radii}")
        self.assertLessEqual(r0 / r1, 1.10, f"Dual radii imbalanced: {res.cycle_radii}")

        self.assertTrue(ga.audit_cjk_font_hygiene(res.cdxml).passed)
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "Dual Ir/Ni cycle dedupe")

    def test_semantic_bridge_auto_snap_and_agent_guard(self) -> None:
        sc = self._miswired_ir_ni_scheme()
        snapped = _normalize_dual_bridges_for_layout(sc.cycles, sc.bridges)
        # Non-facing CH3• radical bridge (targeting outer-flank 自由基捕获) is converted into paired outer branches,
        # leaving ONLY the clean horizontal SET bridge in the central corridor.
        self.assertEqual(len(snapped), 1)
        # Bridge 0 (SET) snapped from to_edge=2 (还原消除) -> to_edge=3 (SET 还原)
        self.assertEqual((snapped[0].from_cycle, snapped[0].from_edge, snapped[0].to_cycle, snapped[0].to_edge), (0, 2, 1, 3))
        self.assertEqual(snapped[0].reagents, [])
        # Paired outer branches added: leaving CH3• on 还原淬灭 (0, edge 1) + entering CH3• on 自由基捕获 (1, edge 1)
        self.assertEqual([b.text for b in sc.cycles[0].edges[1].leaving], ["CH3\u2022"])
        self.assertEqual([b.text for b in sc.cycles[1].edges[1].entering], ["CH3\u2022"])
        # Idempotency: re-normalizing when leaving/entering already exist does not duplicate branches
        sc.cycles[0].edges[1].leaving[0].text = "\u2022CH3"
        snapped_again = _normalize_dual_bridges_for_layout(sc.cycles, sc.bridges)
        self.assertEqual(len(snapped_again), 1)
        self.assertEqual(len(sc.cycles[0].edges[1].leaving), 1)
        self.assertEqual(len(sc.cycles[1].edges[1].entering), 1)

        # Agent pre-commit guard catches both mis-wirings
        bad_dual_args = {
            "cycles": [
                {
                    "id": "ir",
                    "nodes": [{"name": "Ir(III)"}, {"name": "*Ir(III)"}, {"name": "Ir(II)"}],
                    "edges": [{"label": "光激发"}, {"label": "还原淬灭"}, {"label": "SET 氧化"}],
                },
                {
                    "id": "ni",
                    "nodes": [{"name": "Ni(0)L2"}, {"name": "Ni(II)"}, {"name": "Ni(III)"}, {"name": "Ni(I)"}],
                    "edges": [{"label": "氧化加成"}, {"label": "自由基捕获"}, {"label": "还原消除"}, {"label": "SET 还原"}],
                },
            ],
            "bridges": [
                {"from_cycle": 0, "from_edge": 2, "to_cycle": 1, "to_edge": 2, "label": "SET"},
                {"from_cycle": 0, "from_node": 1, "to_cycle": 1, "to_node": 3, "label": "CH3\u2022 转移"},
            ],
        }
        errs = agent._find_tool_validation_errors("draw_catalytic_cycle", bad_dual_args)
        self.assertTrue(any("非氧化还原步骤" in e for e in errs), errs)
        self.assertTrue(any("Ni(I)" in e for e in errs), errs)

        # Cross-node halogen mismatch, incomplete center_sublabel oxidation states, and redundant leading "- " in leaving
        bad_consist_args = {
            "cycles": [
                {
                    "id": "ir",
                    "nodes": [{"name": "Ir(III)"}, {"name": "*Ir(III)"}, {"name": "Ir(II)"}],
                    "edges": [{"label": "光激发"}, {"label": "还原猝灭"}, {"label": "SET 再生"}],
                },
                {
                    "id": "ni",
                    "center_sublabel": "Ni(0)/Ni(II)/Ni(III)",
                    "nodes": [
                        {"name": "Ni(0)L2"},
                        {"name": "Ar-Ni(II)(Br)L2"},
                        {"name": "Ar-Ni(III)(R)(Br)L2"},
                        {"name": "Ni(I)(Br)L2"},
                    ],
                    "edges": [
                        {"label": "氧化加成", "entering": [{"species": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]}]},
                        {"label": "自由基捕获", "entering": [{"text": "Me•"}]},
                        {"label": "还原消除", "leaving": [{"species": [{"name": "甲苯", "smiles": "Cc1ccccc1"}]}]},
                        {"label": "SET 还原", "leaving": [{"text": "- Br-"}]},
                    ],
                },
            ],
            "bridges": [{"from_cycle": 0, "from_edge": 2, "to_cycle": 1, "to_edge": 3, "label": "SET"}],
        }
        c_errs = agent._find_tool_validation_errors("draw_catalytic_cycle", bad_consist_args)
        self.assertTrue(any("卤素不一致" in e for e in c_errs), c_errs)
        self.assertTrue(any("氧化态" in e and "Ni(I)" in e for e in c_errs), c_errs)
        self.assertTrue(any("leaving" in e and "开头" in e for e in c_errs), c_errs)

        # Fully unified Ir/Ni cycle passes cleanly
        good_consist_args = {
            "cycles": [
                bad_consist_args["cycles"][0],
                {
                    "id": "ni",
                    "center_sublabel": "Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                    "nodes": [
                        {"name": "Ni(0)L2"},
                        {"name": "Ph-Ni(II)(I)L2"},
                        {"name": "Ph-Ni(III)(Me)(I)L2"},
                        {"name": "Ni(I)(I)L2"},
                    ],
                    "edges": [
                        {"label": "氧化加成", "entering": [{"species": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]}]},
                        {"label": "自由基捕获", "entering": [{"text": "Me•"}]},
                        {"label": "还原消除", "leaving": [{"species": [{"name": "甲苯", "smiles": "Cc1ccccc1"}]}]},
                        {"label": "SET 还原", "leaving": [{"text": "I-"}]},
                    ],
                },
            ],
            "bridges": [{"from_cycle": 0, "from_edge": 2, "to_cycle": 1, "to_edge": 3, "label": "SET"}],
        }
        self.assertEqual(agent._find_tool_validation_errors("draw_catalytic_cycle", good_consist_args), [])

    def test_leaving_toluene_tight_tip_alignment(self) -> None:
        sc = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="Ir(III)/Ir(II)",
                    nodes=[
                        CycleNodeSpec(_ph("[Ir(ppy)2(dtbbpy)]+")),
                        CycleNodeSpec(_ph("*[Ir(ppy)2(dtbbpy)]+")),
                        CycleNodeSpec(_ph("[Ir(ppy)2(dtbbpy)]")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(
                            label="还原猝灭",
                            entering=[CycleBranchSpec("in", text="R-BF3K")],
                            leaving=[CycleBranchSpec("out", text="R\u2022")],
                        ),
                        CycleEdgeSpec(label="单电子氧化"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="镍催化循环",
                    center_sublabel="Ni(0)/Ni(II)/Ni(III)/Ni(I)",
                    nodes=[
                        CycleNodeSpec(_ph("Ni(0)L2")),
                        CycleNodeSpec(_ph("Ph-Ni(II)(I)L2")),
                        CycleNodeSpec(_ph("Ph-Ni(III)(Me)(I)L2")),
                        CycleNodeSpec(_ph("Ni(I)(I)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u("Ic1ccccc1", "碘苯")])]),
                        CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="Me\u2022")]),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u("Cc1ccccc1", "甲苯")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- I-")]),
                    ],
                ),
            ],
            bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=3, label="SET")],
        )
        res = plan_catalytic_cycle(sc, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res.cdxml)
        branch_arcs = []
        for arr in root.findall(".//arrow"):
            if not arr.get("AngularSize"):
                continue
            m = _branch_arrow_metrics(arr)
            is_main = any(
                math.hypot(m["acx"] - lcx, m["acy"] - lcy) < 0.5 and abs(m["r"] - lcr) < 3.0
                for (lcx, lcy), lcr in zip(res.cycle_centers, res.cycle_radii)
            )
            if not is_main:
                branch_arcs.append(m)

        frags = [tuple(float(v) for v in f.get("BoundingBox").split()[:4]) for f in root.findall(".//fragment")]
        lbl_bb = next(
            tuple(float(v) for v in t.get("BoundingBox").split()[:4])
            for t in root.findall(".//t")
            if "".join(t.itertext()).strip() == "甲苯"
        )
        sp_frag = min(
            frags,
            key=lambda f: abs(0.5 * (f[0] + f[2]) - 0.5 * (lbl_bb[0] + lbl_bb[2])) + abs(f[3] - lbl_bb[1]),
        )
        sp_box = (
            min(sp_frag[0], lbl_bb[0]),
            min(sp_frag[1], lbl_bb[1]),
            max(sp_frag[2], lbl_bb[2]),
            max(sp_frag[3], lbl_bb[3]),
        )
        sp_cx, sp_cy = 0.5 * (sp_box[0] + sp_box[2]), 0.5 * (sp_box[1] + sp_box[3])
        br_m = min(branch_arcs, key=lambda m: math.hypot(m["hx"] - sp_cx, m["hy"] - sp_cy))
        vx, vy = sp_cx - br_m["hx"], sp_cy - br_m["hy"]
        vlen = math.hypot(vx, vy) or 1.0
        dot = (vx * br_m["fwd_x"] + vy * br_m["fwd_y"]) / vlen
        ang_dev = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        tip_dist = _point_to_box_dist(br_m["hx"], br_m["hy"], sp_box)
        self.assertGreater(dot, 0.0, "Leaving 甲苯 must lie strictly ahead of arrow tip")
        self.assertLessEqual(ang_dev, 18.0, f"Leaving 甲苯 angle deviation {ang_dev:.2f}° > 18°")
        self.assertLessEqual(tip_dist, 8.0, f"Leaving 甲苯 tip dist {tip_dist:.2f} pt > 8.0 pt")


class TestDeliverable4MicroPolishesAndEval(unittest.TestCase):
    def test_cn_aspirin_amide_uniform_2line_below_conditions_single_row(self) -> None:
        rxn_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "Salicylic acid", "smiles": "O=C(O)c1ccccc1O"}],
                    "products": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                    "reagents_above": ["Ac2O", "cat. H2SO4"],
                    "conditions_below": ["60 °C, 1 h"],
                    "yield": "92%",
                },
                {
                    "reactants": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                    "products": [{"name": "2-Acetoxybenzoyl chloride", "label": "2-乙酰氧基苯甲酰氯", "smiles": "CC(=O)Oc1ccccc1C(=O)Cl"}],
                    "reagents_above": ["SOCl2"],
                    "conditions_below": ["DCM, reflux"],
                    "yield": "quant.",
                },
                {
                    "reactants": [{"name": "2-Acetoxybenzoyl chloride", "label": "2-乙酰氧基苯甲酰氯", "smiles": "CC(=O)Oc1ccccc1C(=O)Cl"}],
                    "products": [{"name": "N-Methyl-2-acetoxybenzamide", "label": "N-甲基-2-乙酰氧基苯甲酰胺", "smiles": "CC(=O)Oc1ccccc1C(=O)NC"}],
                    "reagents_above": ["MeNH2"],
                    "conditions_below": ["DCM, 0 °C"],
                    "yield": "85%",
                },
            ]
        }
        opts = agent.options_from_plan(
            rxn_plan,
            RenderOptions(use_pubchem=False, style="ACS 1996"),
            request="画水杨酸经阿司匹林、2-乙酰氧基苯甲酰氯合成 N-甲基-2-乙酰氧基苯甲酰胺的三步反应",
        )
        steps = [
            ReactionStepSpec(
                reactants=prepare_units([Compound(query=s["name"], display=s.get("label", ""), smiles=s["smiles"]) for s in st["reactants"]], opts)[0],
                products=prepare_units([Compound(query=s["name"], display=s.get("label", ""), smiles=s["smiles"]) for s in st["products"]], opts)[0],
                reagents_above=list(st["reagents_above"]),
                conditions_below=list(st["conditions_below"]),
                yield_text=st.get("yield", ""),
            )
            for st in rxn_plan["reaction_steps"]
        ]
        scheme = ReactionPathwayScheme(steps=steps)
        for pw, ph in ((540.0, 720.0), (523.2, 769.8)):
            with self.subTest(page_w=pw):
                _, xml, rect = plan_reaction_layout(scheme, page_w=pw, page_h=ph, style="ACS 1996")
                root = ET.fromstring(xml)
                # 1 horizontal row <= 504 pt
                frags = list(root.iter("fragment"))
                self.assertEqual(len(frags), 4)
                cys = [0.5 * (float(f.get("BoundingBox").split()[1]) + float(f.get("BoundingBox").split()[3])) for f in frags]
                self.assertLessEqual(max(cys) - min(cys), 0.5)
                self.assertLessEqual(rect.width, 504.0)

                # Uniform <= 2 below-arrow lines per arrow, matching expected compact 2-line strings
                arrows = list(root.iter("arrow"))
                self.assertEqual(len(arrows), 3)
                texts = ["".join(t.itertext()).strip() for t in root.iter("t")]
                for expected in ("60 °C, 1 h", "92%", "DCM, reflux", "quant.", "DCM, 0 °C", "85%"):
                    self.assertIn(expected, texts)
                for ar in arrows:
                    ax1 = float(ar.get("Tail3D").split()[0])
                    ax2 = float(ar.get("Head3D").split()[0])
                    ay = float(ar.get("Tail3D").split()[1])
                    acx = 0.5 * (ax1 + ax2)
                    below_ts = [
                        "".join(t.itertext()).strip()
                        for t in root.iter("t")
                        if abs(float(t.get("p").split()[0]) - acx) < 12.0
                        and ay < float(t.get("p").split()[1]) < ay + 40.0
                    ]
                    self.assertLessEqual(len(below_ts), 2, f"pw={pw}: below lines > 2: {below_ts}")

                self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
                self.assertTrue(ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0).passed)
                self.assertEqual(lint_cdxml(xml).issues, [])
                _assert_monochrome(self, xml, f"CN Aspirin Amide pw={pw}")

    def test_br_radical_dot_tucked_shoulder_and_dedup(self) -> None:
        rad_u = _u("[Br:1]", "Br radical")
        rad_u.mol.atoms[0].radical = 1
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "br2",
                    "species",
                    [_u("[Br:1][Br:2]", "Br2")],
                    curved_arrows=[
                        MechCurvedArrowSpec(MechCurvedArrowEndpoint("bond", bond_maps=(1, 2)), MechCurvedArrowEndpoint("atom", atom_map=1), electrons=1, side="up"),
                        MechCurvedArrowSpec(MechCurvedArrowEndpoint("bond", bond_maps=(1, 2)), MechCurvedArrowEndpoint("atom", atom_map=2), electrons=1, side="up"),
                    ],
                ),
                MechStageSpec("rad", "species", [rad_u]),
            ],
            arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
            layout="linear",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
        rad = ga.audit_radical_dedup(res.cdxml, radius_pt=15.0)
        self.assertTrue(rad.passed, rad)
        self.assertEqual(rad.standalone_dots, 0)
        self.assertEqual(rad.electron_graphics, 1)

        root = ET.fromstring(res.cdxml)
        el_g = next(g for g in root.iter("graphic") if g.get("SymbolType") == "Electron")
        bb = [float(v) for v in (el_g.get("BoundingBox") or "0 0 0 0").split()[:4]]
        self.assertAlmostEqual(abs(bb[0] - bb[2]), 9.5, delta=0.05)
        br_rad_n = next(n for n in root.iter("n") if n.get("Radical") == "Doublet")
        br_nx = float((br_rad_n.get("p") or "0 0").split()[0])
        # Tightened to 'r' shoulder (cx_dot = lbl_box.right + 1.0*scale == br_nx + 8.0, ~1.34 pt off live 'r' right edge)
        self.assertGreaterEqual(bb[0] - br_nx, 7.5)
        self.assertLessEqual(bb[0] - br_nx, 8.8)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "Br• tucked dot")

    def test_routing_eval_100_percent_and_budgets(self) -> None:
        passed, total, failures = run_eval()
        self.assertEqual(failures, [], f"Routing eval failures: {failures}")
        self.assertGreater(total, 0)
        self.assertEqual(passed, total)

        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.SYSTEM), 6000)
        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


if __name__ == "__main__":
    unittest.main()

"""Batch F Final Polish Regression Suite:
  1. [P1] SN2 True 3D Wedge/Hash Umbrella Walden Inversion (`expand_walden_3d`),
     tighter `‡ −` superscript spacing & regular face=64, tight `HO⁻` curved arrow launch,
     and `Br₂ / hν` generous visible bond (>= 14.0 pt) + bold detached Electron dot (r=10.0 pt).
  2. [P1] Dual Catalytic Cycle strict radius equalization (`0.90 <= R0/R1 <= 1.10`, including tight=True
     and asymmetric node counts), bidirectional redundant node dedupe + compact 2-line wrapping,
     coupled bridge edge labels strictly inside own loop, clean arc-to-arc SET coupling (>= 14 pt
     vertical node clearance, 0.0° tilt), strict leaving 2D (`甲苯`) ±25° tip alignment,
     entering 2D (`碘苯`) proximity & chord >= 22 pt, and unmistakable Georgia Greek `ν`.
  3. [P2] Multi-step reaction Chinese language consistency (`prefer_chinese`, `options_from_plan`,
     `resolve`/`name_lines`), 4-molecule single-row fit <= 504 pt (both `GF-01` & Chinese Aspirin Amide),
     clean CJK/English 2-line caption wrapping, and crisp regular caption weight for CJK / long names.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.compounds import Compound, name_lines, resolve
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
    plan_catalytic_cycle,
)
from chemchat.driver.com_port import ComPort, _coord_paste_ref_bond_length
from chemchat.driver.worker import ComWorker
from chemchat.ir import (
    CycleNodeIR,
    MechanismIR,
    is_redundant_cycle_outer_label,
)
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
from chemchat.prepare import Unit, prepare_units
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionStepSpec,
    _wrap_compound_name,
    plan_reaction_layout,
)
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml
from chemchat.xml_emit.doc import CAPTION_FONT_ID, GREEK_FONT_ID, GREEK_FONT_NAME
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
    return Unit(dep.mol2d, smiles=smi, source="batch_f_test", query=name)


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


def _branch_arrow_metrics(arr: ET.Element) -> dict[str, float]:
    tx, ty = (float(v) for v in (arr.get("Tail3D") or "0 0").split()[:2])
    hx, hy = (float(v) for v in (arr.get("Head3D") or "0 0").split()[:2])
    acx, acy = (float(v) for v in (arr.get("Center3D") or "0 0").split()[:2])
    mx, my = (float(v) for v in (arr.get("MajorAxisEnd3D") or "0 0").split()[:2])
    r = math.hypot(mx - acx, my - acy)
    chord = math.hypot(hx - tx, hy - ty)
    ang_deg = float(arr.get("AngularSize") or "0")
    half_rad = math.radians(abs(ang_deg) * 0.5)
    sag_ratio = 0.5 * math.tan(0.5 * half_rad) if half_rad > 1e-6 else 0.0
    # Forward tangent at arrowhead (Head3D)
    rx, ry = hx - acx, hy - acy
    rlen = math.hypot(rx, ry) or 1.0
    ux, uy = rx / rlen, ry / rlen
    # In CDXML y-down, AngularSize < 0 is clockwise -> tangent is (-uy, ux); AngularSize > 0 is CCW -> (uy, -ux)
    if ang_deg < 0:
        fwd_x, fwd_y = -uy, ux
    else:
        fwd_x, fwd_y = uy, -ux
    return {
        "tx": tx,
        "ty": ty,
        "hx": hx,
        "hy": hy,
        "acx": acx,
        "acy": acy,
        "r": r,
        "chord": chord,
        "sag_ratio": sag_ratio,
        "fwd_x": fwd_x,
        "fwd_y": fwd_y,
    }


def _point_to_box_dist(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return math.hypot(dx, dy)


class TestArea1SN2Walden3DAndBr2Homolysis(unittest.TestCase):
    def _sn2_scheme(self, *, expand_walden_3d: bool) -> MechanismScheme:
        return MechanismScheme(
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
                    [
                        _u(
                            "[OH-:1].[CH3:2][Br:3]",
                            "TS",
                            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                        )
                    ],
                    bracket_charge="-",
                    annotations=[
                        MechAnnotationSpec("delta_minus", 1),
                        MechAnnotationSpec("delta_plus", 2),
                        MechAnnotationSpec("delta_minus", 3),
                    ],
                ),
                MechStageSpec(
                    "s2",
                    "species",
                    [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")],
                ),
            ],
            arrows=[
                MechArrowSpec("s1", "ts", reagents_above=["H2O"]),
                MechArrowSpec("ts", "s2"),
            ],
            layout="linear",
            expand_walden_3d=expand_walden_3d,
        )

    def test_sn2_walden_3d_umbrella_inversion_geometry_ts_and_curved_arrows(self) -> None:
        res = plan_mechanism_layout(self._sn2_scheme(expand_walden_3d=True), page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res.cdxml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 5)

        # Reactant CH3-Br (frag[1]): bare central C + Br at (+14.4, 0) + 3 explicit left-facing H
        f_reac = frags[1]
        r_nodes = {n.get("id"): n for n in f_reac.findall("n")}
        r_pos = {nid: tuple(float(v) for v in (n.get("p") or "0 0").split()[:2]) for nid, n in r_nodes.items()}
        r_c = next(nid for nid, n in r_nodes.items() if (n.get("Element") or "6") == "6")
        r_br = next(nid for nid, n in r_nodes.items() if n.get("Element") == "35")
        r_hs = [nid for nid, n in r_nodes.items() if n.get("Element") == "1"]
        self.assertEqual(len(r_hs), 3)
        self.assertIsNone(r_nodes[r_c].get("NumHydrogens"))
        self.assertAlmostEqual(r_pos[r_br][0] - r_pos[r_c][0], 14.4, delta=0.15)
        self.assertAlmostEqual(r_pos[r_br][1], r_pos[r_c][1], delta=0.15)
        for hid in r_hs:
            self.assertLess(r_pos[hid][0], r_pos[r_c][0] - 2.0, "Reactant H must fan LEFT")
            self.assertAlmostEqual(
                math.hypot(r_pos[hid][0] - r_pos[r_c][0], r_pos[hid][1] - r_pos[r_c][1]), 14.4, delta=0.15
            )
        for i in range(3):
            for j in range(i + 1, 3):
                p1, p2 = r_pos[r_hs[i]], r_pos[r_hs[j]]
                self.assertGreaterEqual(math.hypot(p1[0] - p2[0], p1[1] - p2[1]), 11.0)
        r_displays = {b.get("Display") or "" for b in f_reac.findall("b")}
        self.assertIn("WedgeBegin", r_displays)
        self.assertIn("WedgedHashBegin", r_displays)

        # Product HO-CH3 (frag[3]): exact mirror-inverted 3D umbrella facing RIGHT
        f_prod = frags[3]
        p_nodes = {n.get("id"): n for n in f_prod.findall("n")}
        p_pos = {nid: tuple(float(v) for v in (n.get("p") or "0 0").split()[:2]) for nid, n in p_nodes.items()}
        p_c = next(nid for nid, n in p_nodes.items() if (n.get("Element") or "6") == "6")
        p_o = next(nid for nid, n in p_nodes.items() if n.get("Element") == "8")
        p_hs = [nid for nid, n in p_nodes.items() if n.get("Element") == "1"]
        self.assertEqual(len(p_hs), 3)
        self.assertAlmostEqual(p_pos[p_c][0] - p_pos[p_o][0], 14.4, delta=0.15)
        self.assertAlmostEqual(p_pos[p_c][1], p_pos[p_o][1], delta=0.15)
        self.assertIsNotNone(p_nodes[p_o].find("t"))
        self.assertEqual(p_nodes[p_o].find("t").get("LabelAlignment"), "Right")
        for hid in p_hs:
            self.assertGreater(p_pos[hid][0], p_pos[p_c][0] + 2.0, "Product H must flip RIGHT")
            self.assertAlmostEqual(
                math.hypot(p_pos[hid][0] - p_pos[p_c][0], p_pos[hid][1] - p_pos[p_c][1]), 14.4, delta=0.15
            )
        p_displays = {b.get("Display") or "" for b in f_prod.findall("b")}
        self.assertIn("WedgeBegin", p_displays)
        self.assertIn("WedgedHashBegin", p_displays)

        # Exact horizontal mirror symmetry between reactant H vectors and product H vectors
        r_vecs = sorted((-(r_pos[h][0] - r_pos[r_c][0]), r_pos[h][1] - r_pos[r_c][1]) for h in r_hs)
        p_vecs = sorted((p_pos[h][0] - p_pos[p_c][0], p_pos[h][1] - p_pos[p_c][1]) for h in p_hs)
        self.assertEqual(len(r_vecs), len(p_vecs))
        for (rx, ry), (px, py) in zip(r_vecs, p_vecs):
            self.assertAlmostEqual(rx, px, delta=0.05)
            self.assertAlmostEqual(ry, py, delta=0.05)

        # Tighter ‡ − superscript spacing (dx ~4.6 pt, crisp & zero-overlap across ACS/RSC/Nature/Wiley) & regular face=64, size=10.0
        ts_t = next(
            t for t in root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
        )
        bc_t = next(
            t for t in root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        )
        ts_x = float((ts_t.get("p") or "0 0").split()[0])
        bc_x = float((bc_t.get("p") or "0 0").split()[0])
        self.assertGreaterEqual(bc_x - ts_x, 4.5)
        self.assertLessEqual(bc_x - ts_x, 5.2)
        bc_s = bc_t.find("s")
        self.assertEqual(bc_s.text, "\u2212")
        self.assertEqual(bc_s.get("face"), "64")
        self.assertAlmostEqual(float(bc_s.get("size") or "0"), 10.0, places=1)

        # Curved arrow 1: launches tightly over O of HO-, NOT floating over '+', arches UP onto bare C
        curved = [ar for ar in root.iter("arrow") if ar.get("AngularSize") is not None]
        self.assertEqual(len(curved), 2)
        ho_x = float((frags[0].find("n").get("p") or "0 0").split()[0])
        plus_x = min(
            float((t.get("p") or "0 0").split()[0])
            for t in root.iter("t")
            if "".join(t.itertext()).strip() == "+"
        )
        atk_ar = curved[0]
        atk_tx, atk_ty = (float(v) for v in (atk_ar.get("Tail3D") or "0 0").split()[:2])
        atk_hx, atk_hy = (float(v) for v in (atk_ar.get("Head3D") or "0 0").split()[:2])
        self.assertLess(float(atk_ar.get("AngularSize") or "0"), 0.0, "HO- -> C must arch UP cleanly")
        self.assertLess(atk_tx, plus_x - 12.0, "Attack tail must stay over HO-, well clear of '+'")
        self.assertLess(abs(atk_tx - (ho_x + 8.0)), 4.0)
        self.assertLess(math.hypot(atk_hx - r_pos[r_c][0], atk_hy - r_pos[r_c][1]), 4.0)

        # Zero overlaps, zero lint issues, WidthPages=1, bracket symmetry <= 1.25, monochrome
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        bsym = ga.audit_bracket_arrow_symmetry(res.cdxml, max_ratio=1.25)
        self.assertTrue(bsym.passed, bsym)
        pb = ga.audit_page_and_bounds(res.cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "SN2 3D Walden")

    def test_runner_auto_enables_expand_walden_3d_on_inversion_cues(self) -> None:
        mech_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "species": [
                            {"name": "OH-", "smiles": "[OH-:1]"},
                            {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"},
                        ],
                        "curved_arrows": [
                            {"from": {"atom_map": 1}, "to": {"atom_map": 2}, "electrons": 2},
                            {"from": {"bond_maps": [2, 3]}, "to": {"atom_map": 3}, "electrons": 2},
                        ],
                    },
                    {
                        "id": "ts",
                        "kind": "ts",
                        "species": [{"name": "TS", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                        "partial_bonds": [
                            {"a_map": 1, "b_map": 2, "kind": "forming"},
                            {"a_map": 2, "b_map": 3, "kind": "breaking"},
                        ],
                        "bracket_charge": "-",
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "species": [
                            {"name": "CH3OH", "smiles": "[CH3:2][OH:1]"},
                            {"name": "Br-", "smiles": "[Br-:3]"},
                        ],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "ts", "reagents_above": ["H2O"]},
                    {"from_stage": "ts", "to_stage": "s2"},
                ],
            },
        }
        # Round-trip MechanismIR expand_walden_3d field
        ir_explicit = MechanismIR.from_dict({**mech_plan["draw_mechanism"], "expand_walden_3d": True})
        self.assertTrue(ir_explicit.expand_walden_3d)
        self.assertTrue(ir_explicit.to_dict().get("expand_walden_3d"))

        with tempfile.TemporaryDirectory() as tmp:
            app = FakeApp(page=(540, 720), drawing_space=0, recenter=(270, 360))
            runner = Runner(
                {"out_dir": tmp, "style": "ACS 1996"},
                port_factory=lambda: ComPort(worker=ComWorker(timeout=3, grace=0.2), app_factory=lambda: app, settle=0.0),
                plan_fn=lambda req, key, model, **kw: {"text": "", "plan": mech_plan},
                checker=lambda u, x, n: [{"status": "ok"} for _ in u],
            )
            res = runner.run("画 OH- 与 CH3Br 的 SN2 机理，展示瓦尔登构型翻转", "sk-test")
            self.assertTrue(res.ok, res.summary)
            xml = app.docs[0]._export()
            root = ET.fromstring(xml)
            wedge_count = sum(1 for b in root.iter("b") if b.get("Display") == "WedgeBegin")
            hash_count = sum(1 for b in root.iter("b") if b.get("Display") == "WedgedHashBegin")
            # Reactant + TS + Product all 3 stages carry wedge & hash!
            self.assertEqual(wedge_count, 3)
            self.assertEqual(hash_count, 3)

    def test_br2_homolysis_generous_bond_detached_radical_dot_and_georgia_nu(self) -> None:
        rad_u = _u("[Br:1]", "Br radical")
        rad_u.mol.atoms[0].radical = 1
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "br2",
                    "species",
                    [_u("[Br:1][Br:2]", "Br2")],
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                            electrons=1,
                            side="up",
                        ),
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                            electrons=1,
                            side="up",
                        ),
                    ],
                ),
                MechStageSpec("rad", "species", [rad_u]),
            ],
            arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
            layout="linear",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")

        # 1. Generous Br-Br visible bond >= 14.0 pt (raw ~27.4 pt)
        vis = ga.audit_visible_bond_lengths(res.cdxml, min_visible_pt=14.0)
        self.assertTrue(vis.passed, vis)
        self.assertGreaterEqual(vis.min_visible_pt or 0.0, 14.0)

        # 2. Bold detached native Electron dot (radius == 9.5 pt, cx_dot == lbl_right + 1.0*scale tucked to 'r' shoulder)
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
        # Single isolated Br label right edge in ChemDraw is br_nx + 6.66 -> cx_dot = br_nx + 8.0 (1.34 pt off 'r' shoulder)
        self.assertGreaterEqual(bb[0] - br_nx, 7.5)
        self.assertLessEqual(bb[0] - br_nx, 8.8)

        # 3. Mirror fishhooks ΔR == 0.0, Δchord == 0.0
        half_ars = [ar for ar in root.iter("arrow") if ar.get("AngularSize") is not None]
        self.assertEqual(len(half_ars), 2)
        radii = []
        chords = []
        for ar in half_ars:
            tx, ty = (float(v) for v in (ar.get("Tail3D") or "0 0").split()[:2])
            hx, hy = (float(v) for v in (ar.get("Head3D") or "0 0").split()[:2])
            cx, cy = (float(v) for v in (ar.get("Center3D") or "0 0").split()[:2])
            mx, my = (float(v) for v in (ar.get("MajorAxisEnd3D") or "0 0").split()[:2])
            radii.append(math.hypot(mx - cx, my - cy))
            chords.append(math.hypot(hx - tx, hy - ty))
        self.assertAlmostEqual(radii[0], radii[1], delta=0.05)
        self.assertAlmostEqual(chords[0], chords[1], delta=0.05)

        # 4. Georgia italic Greek hν; Adv. Synth. Catal. keeps CaptionFont = Times New Roman
        self.assertEqual(GREEK_FONT_NAME, "Georgia")
        fmap = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
        self.assertEqual(fmap.get(str(GREEK_FONT_ID)), "Georgia")
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        styled_asc = apply_style_to_cdxml(res.cdxml, "adv_synth_catal", scope="all")
        ra_asc = ga.audit_root_style_attrs(styled_asc.cdxml, "adv_synth_catal")
        self.assertTrue(ra_asc.passed, ra_asc.mismatches)
        self.assertEqual(ra_asc.observed["CaptionFont"][1], "Times New Roman")
        sroot = ET.fromstring(styled_asc.cdxml)
        sfmap = {f.get("id"): f.get("name") for f in sroot.findall("./fonttable/font")}
        hv_t = next(t for t in sroot.iter("t") if "h\u03bd" in "".join(t.itertext()))
        self.assertEqual(sfmap.get(hv_t.find("s").get("font")), "Georgia")

        # 5. Clean hygiene & monochrome
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "Br2/hv")

    def test_com_port_preserves_diatomic_br2_bond_scale_on_paste_and_ignores_dash_partial_bonds(self) -> None:
        rad_u = _u("[Br:1]", "Br radical")
        rad_u.mol.atoms[0].radical = 1
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "br2",
                    "species",
                    [_u("[Br:1][Br:2]", "Br2")],
                    label="均裂起始",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                            electrons=1,
                            side="up",
                        ),
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                            electrons=1,
                            side="down",
                        ),
                    ],
                ),
                MechStageSpec("rad", "species", [rad_u], label="溴自由基"),
            ],
            arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
            layout="linear",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
        ref_bl = _coord_paste_ref_bond_length(res.cdxml, 14.4)
        self.assertIsNotNone(ref_bl)
        self.assertAlmostEqual(ref_bl, 27.4, delta=0.2)

        # SN2 with elongated Dash partial bonds must NOT trigger scaling override (median covalent = 14.4)
        sn2_res = plan_mechanism_layout(self._sn2_scheme(expand_walden_3d=True), page_w=540.0, style="ACS 1996")
        self.assertIsNone(_coord_paste_ref_bond_length(sn2_res.cdxml, 14.4))

        # Live ComPort spy: temporarily sets Settings.BondLength ~= 27.4 during data_put, then restores 14.4
        app = FakeApp(page=(523.2, 769.8), drawing_space=0)
        doc = app.docs[0]

        class _MockSettings:
            def __init__(self) -> None:
                self.BondLength = 14.4

        doc.Settings = _MockSettings()
        seen_bl: list[float] = []
        orig_put = doc.Objects._put

        def _spy_put(mime, data):
            seen_bl.append(float(doc.Settings.BondLength))
            return orig_put(mime, data)

        doc.Objects._put = _spy_put
        port = ComPort(worker=ComWorker(timeout=3, grace=0.2), app_factory=lambda: app, settle=0.0)
        port.attach()
        port.ensure_document()
        port.insert(res.cdxml, "text/xml")
        self.assertEqual(len(seen_bl), 1)
        self.assertAlmostEqual(seen_bl[0], 27.4, delta=0.2)
        self.assertAlmostEqual(doc.Settings.BondLength, 14.4, places=3)
        self.assertEqual(doc.DrawingSpace, 1)
        self.assertAlmostEqual(doc.Width, 523.2, places=2)

    def test_wave3_batch_b_gf04b_enolate_gf05_plus_delta_and_gf03_fork_isolation(self) -> None:
        # 1. GF-04b enolate carbanion minus tightly tucked (4.2-4.8 pt) & curved arrow launches cleanly (1.8-2.4 pt)
        sc_eno = MechanismScheme(
            stages=[
                MechStageSpec(
                    "res",
                    "resonance",
                    [_u("[CH2-:1][C:2](=[O:3])C", "Enolate A"), _u("[CH2:1]=[C:2]([O-:3])C", "Enolate B")],
                    label="烯醇负离子共振",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2), species_index=0),
                            electrons=2,
                        ),
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=0),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=3, species_index=0),
                            electrons=2,
                        ),
                    ],
                )
            ],
            layout="linear",
        )
        res_eno = plan_mechanism_layout(sc_eno, page_w=540.0, style="ACS 1996")
        r_eno = ga.parse_cdxml_root(res_eno.cdxml)
        f0 = next(r_eno.iter("fragment"))
        c_neg = next(n for n in f0.findall("n") if n.get("Charge") == "-1")
        cx, cy = (float(v) for v in (c_neg.get("p") or "0 0").split()[:2])
        mg = f0.find("graphic")
        mx, my = (float(v) for v in (mg.get("BoundingBox") or "0 0 0 0").split()[:2])
        d_cm = math.hypot(mx - cx, my - cy)
        self.assertGreaterEqual(d_cm, 4.1)
        self.assertLessEqual(d_cm, 4.9)
        self.assertLess(my, cy, "Carbanion minus should sit on upper-outer shoulder, not drift below vertex")
        c_arrows = [a for a in r_eno.iter("arrow") if a.get("AngularSize") is not None]
        tx0, ty0 = (float(v) for v in (c_arrows[0].get("Tail3D") or "0 0").split()[:2])
        d_tm = math.hypot(tx0 - mx, ty0 - my)
        self.assertGreaterEqual(d_tm, 1.7)
        self.assertLessEqual(d_tm, 2.5)
        self.assertEqual(lint_cdxml(res_eno.cdxml).issues, [])
        self.assertTrue(ga.audit_pairwise_text_overlaps(res_eno.cdxml, min_area_pt2=0.0).passed)

        # 2. GF-05 3D Walden '+' optical baseline (+3.60 pt) & symmetry (<= 0.5 pt), TS δ+ >= 4.0 pt below H
        res_sn2 = plan_mechanism_layout(self._sn2_scheme(expand_walden_3d=True), page_w=540.0, style="ACS 1996")
        r_sn2 = ga.parse_cdxml_root(res_sn2.cdxml)
        fmap5 = {f.get("id"): f.get("name") for f in r_sn2.findall("./fonttable/font")}
        ts_frag = next(f for f in r_sn2.iter("fragment") if any(ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag")))
        max_h_y = max(float(n.get("p").split()[1]) for n in ts_frag.findall("n") if n.get("Element") == "1")
        dp_t = next(t for t in r_sn2.iter("t") if any(ot.get("Value") == "delta:delta_plus" for ot in t.findall("objecttag")))
        dp_bb = ga.measure_text_element_bbox(dp_t, fmap5)
        self.assertGreaterEqual(dp_bb.top - (max_h_y + 4.75), 4.0)
        frags5 = list(r_sn2.iter("fragment"))
        plus_ts = [t for t in r_sn2.iter("t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(len(plus_ts), 2)
        for idx_p, (pt, fl, fr) in enumerate(((plus_ts[0], frags5[0], frags5[1]), (plus_ts[1], frags5[3], frags5[4]))):
            px, py = (float(v) for v in (pt.get("p") or "0 0").split()[:2])
            ny_ref = float((fl.find("n") if idx_p == 0 else fr.find("n")).get("p").split()[1])
            self.assertAlmostEqual(py - ny_ref, 3.60, delta=0.15)
            bbl = [float(v) for v in fl.get("BoundingBox").split()[:4]]
            bbr = [float(v) for v in fr.get("BoundingBox").split()[:4]]
            gl = fl.find("graphic")
            left_r = max(bbl[2], float(gl.get("BoundingBox").split()[0]) + 1.6) if gl is not None else bbl[2]
            self.assertLessEqual(abs((px - left_r) - (bbr[0] - px)), 0.5)

        # 3. GF-03 branched fork label clearance >= 12.0 pt & half-plane attribution isolation (even with upper -H+)
        for upper_reags in (["H2O"], ["H2O", "- H+"]):
            sc_br = MechanismScheme(
                stages=[
                    MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "叔丁基溴")], label="SN1 / E1 起始底物"),
                    MechStageSpec("cat", "species", [_u("C[C+](C)C", "碳正离子")], label="SN1 碳正离子中间体"),
                    MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "叔丁醇")], label="SN1 产物 (H2O)"),
                    MechStageSpec("p_e1", "species", [_u("CC(=C)C", "异丁烯")], label="E1 消除产物"),
                ],
                arrows=[
                    MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["慢 (RDS)"]),
                    MechArrowSpec("cat", "p_sn1", reagents_above=upper_reags, conditions_below=["SN1 路径"], branch="SN1"),
                    MechArrowSpec("cat", "p_e1", reagents_above=["- H+"], conditions_below=["E1 路径"], branch="E1"),
                ],
                layout="branched",
            )
            xml_br = plan_mechanism_layout(sc_br, page_w=540.0, style="ACS 1996").cdxml
            self.assertTrue(ga.audit_pairwise_text_overlaps(xml_br, min_area_pt2=0.0).passed)
            self.assertEqual(lint_cdxml(xml_br).issues, [])
            r3 = ga.parse_cdxml_root(xml_br)
            fmap3 = {f.get("id"): f.get("name") for f in r3.findall("./fonttable/font")}
            ars3 = sorted([a for a in r3.iter("arrow") if a.get("AngularSize") is None], key=lambda a: float(a.get("Tail3D").split()[0]))[1:]
            mid_y = 0.5 * sum(float(a.get("Tail3D").split()[1]) for a in ars3)
            sn1_path_bb = next(ga.measure_text_element_bbox(t, fmap3) for t in r3.iter("t") if "".join(t.itertext()).strip() == "SN1 路径")
            sn1_prod_bb = next(ga.measure_text_element_bbox(t, fmap3) for t in r3.iter("t") if "".join(t.itertext()).strip() == "SN1 产物 (H2O)")
            self.assertGreaterEqual(sn1_prod_bb.left - sn1_path_bb.right, 12.0)
            self.assertLess(sn1_path_bb.bottom, mid_y)
            e1_h_bbs = [ga.measure_text_element_bbox(t, fmap3) for t in r3.iter("t") if "".join(t.itertext()).strip() == "\u2212 H+"]
            self.assertTrue(any(bb.top > mid_y for bb in e1_h_bbs))


class TestArea2DualCycleSymmetrySETAndLeavingBranch(unittest.TestCase):
    def test_bidirectional_redundant_outer_label_dedupe(self) -> None:
        self.assertTrue(is_redundant_cycle_outer_label("Ni(0)L2 催化物种", "Ni(0)L2"))
        self.assertTrue(is_redundant_cycle_outer_label("Ni(0)L2", "Ni(0)L2 催化物种"))
        self.assertTrue(is_redundant_cycle_outer_label("激发态 *Ir(III)", "*[Ir(ppy)2(dtbbpy)]+"))
        self.assertTrue(is_redundant_cycle_outer_label("基态 Ir(III)", "[Ir(ppy)2(dtbbpy)]+"))
        # Preserve independent badges & short oxidation state badges
        self.assertFalse(is_redundant_cycle_outer_label("I", "Pd(0)L2"))
        self.assertFalse(is_redundant_cycle_outer_label("A", "Ni(0)L2"))
        self.assertFalse(is_redundant_cycle_outer_label("催化剂", "Pd(0)L2"))
        self.assertFalse(is_redundant_cycle_outer_label("Ir(III)", "[Ir(ppy)2(dtbbpy)]+"))

        # IR-level promotion: outer="Ni(0)L2 催化物种" promoted to species.name, outer cleared
        nd = CycleNodeIR.from_dict({"name": "Ni(0)L2", "label": "Ni(0)L2 催化物种", "placeholder": True})
        self.assertEqual(nd.species.name, "Ni(0)L2 催化物种")
        self.assertEqual(nd.label, "")

    def test_messy_ir_ni_dual_cycle_symmetry_set_corridor_and_leaving_toluene(self) -> None:
        sc = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    center_label="光氧化还原循环",
                    center_sublabel="Ir(III)/Ir(II)",
                    nodes=[
                        CycleNodeSpec(_ph("[Ir(ppy)2(dtbbpy)]+"), outer_label="基态 Ir(III)"),
                        CycleNodeSpec(_ph("*[Ir(ppy)2(dtbbpy)]+"), outer_label="激发态 *Ir(III)"),
                        CycleNodeSpec(_ph("[Ir(ppy)2(dtbbpy)]"), outer_label="还原态 Ir(II)"),
                    ],
                    edges=[
                        CycleEdgeSpec(label="光激发", reagents=["hν"]),
                        CycleEdgeSpec(
                            label="还原猝灭",
                            entering=[CycleBranchSpec("in", text="R-BF3K")],
                            leaving=[CycleBranchSpec("out", text="R•")],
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
                        CycleNodeSpec(_ph("Ni(0)L2"), outer_label="Ni(0)L2 催化物种"),
                        CycleNodeSpec(_ph("Ph-Ni(II)(I)L2")),
                        CycleNodeSpec(_ph("Ph-Ni(III)(Me)(I)L2")),
                        CycleNodeSpec(_ph("Ni(I)(I)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u("Ic1ccccc1", "碘苯")])]),
                        CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="Me•")]),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u("Cc1ccccc1", "甲苯")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="- I-")]),
                    ],
                ),
            ],
            bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=3, label="SET")],
        )
        res = plan_catalytic_cycle(sc, page_w=540.0, style="ACS 1996")

        # 1. Strict dual-loop radius symmetry: 0.90 <= R0/R1 <= 1.10
        r0, r1 = res.cycle_radii
        ratio = r0 / r1
        self.assertGreaterEqual(ratio, 0.90, f"Dual radii imbalanced: {res.cycle_radii}")
        self.assertLessEqual(ratio, 1.10, f"Dual radii imbalanced: {res.cycle_radii}")

        root = ET.fromstring(res.cdxml)
        texts = ["".join(t.itertext()).strip() for t in root.iter("t")]

        # 2. Zero duplicate Ni(0)L2 & zero redundant 激发态 *Ir(III) outer badge
        self.assertEqual(sum(1 for tx in texts if "Ni(0)L2" in tx), 1, f"Duplicate Ni(0)L2: {texts}")
        self.assertIn("催化物种", texts)
        self.assertNotIn("激发态 *Ir(III)", texts)
        self.assertNotIn("基态 Ir(III)", texts)

        # 3. Coupled edge label '单电子氧化' stays strictly INSIDE Loop 0 (not in central corridor under SET arrow)
        ox_t = next(t for t in root.iter("t") if "".join(t.itertext()).strip() == "单电子氧化")
        ox_bb = [float(v) for v in (ox_t.get("BoundingBox") or "0 0 0 0").split()[:4]]
        self.assertLess(ox_bb[2], res.cycle_centers[0][0] + r0, f"单电子氧化 spilled out of Loop 0: {ox_bb}")

        # 4. Horizontal SET bridge: |tilt| == 0.0°, >= 14 pt vertical clearance from ALL facing nodes
        tilt = ga.audit_straight_arrow_tilt(res.cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, tilt)
        self.assertEqual(tilt.max_tilt_deg, 0.0)
        set_ar = next(ar for ar in root.iter("arrow") if ar.get("AngularSize") is None)
        set_y = float((set_ar.get("Tail3D") or "0 0").split()[1])
        for t in root.iter("t"):
            tx = "".join(t.itertext()).strip()
            if tx in ("Ni(I)(I)L2", "Ni(0)L2", "催化物种", "[Ir(ppy)2(dtbbpy)]+", "[Ir(ppy)2(dtbbpy)]"):
                bb = [float(v) for v in (t.get("BoundingBox") or "0 0 0 0").split()[:4]]
                v_clear = max(bb[1] - set_y, set_y - bb[3], 0.0)
                self.assertGreaterEqual(v_clear, 14.0, f"SET y={set_y} too close to {tx} {bb} (v_clear={v_clear:.2f})")

        # 5. Leaving 2D '甲苯' strictly within ±25° and <= 10 pt of leaving tip; entering '碘苯' <= 10 pt & chord >= 22 pt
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
        for m in branch_arcs:
            self.assertGreaterEqual(m["chord"], 22.0, f"Branch arc chord < 22 pt: {m}")
            self.assertGreaterEqual(m["sag_ratio"], 0.14)
            self.assertLessEqual(m["sag_ratio"], 0.22)

        frags = [tuple(float(v) for v in f.get("BoundingBox").split()[:4]) for f in root.findall(".//fragment")]
        for sp_name, is_leaving in (("甲苯", True), ("碘苯", False)):
            lbl_bb = next(
                tuple(float(v) for v in t.get("BoundingBox").split()[:4])
                for t in root.findall(".//t")
                if "".join(t.itertext()).strip() == sp_name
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
            if is_leaving:
                br_m = min(branch_arcs, key=lambda m: math.hypot(m["hx"] - sp_cx, m["hy"] - sp_cy))
                vx, vy = sp_cx - br_m["hx"], sp_cy - br_m["hy"]
                vlen = math.hypot(vx, vy) or 1.0
                ang_dev = math.degrees(math.acos(max(-1.0, min(1.0, (vx * br_m["fwd_x"] + vy * br_m["fwd_y"]) / vlen))))
                tip_dist = _point_to_box_dist(br_m["hx"], br_m["hy"], sp_box)
                self.assertLessEqual(ang_dev, 25.0, f"Leaving {sp_name} angle deviation {ang_dev:.2f}° > 25°")
                self.assertLessEqual(tip_dist, 10.0, f"Leaving {sp_name} tip dist {tip_dist:.2f} > 10 pt")
            else:
                br_m = min(branch_arcs, key=lambda m: math.hypot(m["tx"] - sp_cx, m["ty"] - sp_cy))
                tail_dist = _point_to_box_dist(br_m["tx"], br_m["ty"], sp_box)
                self.assertLessEqual(tail_dist, 10.0, f"Entering {sp_name} tail dist {tail_dist:.2f} > 10 pt")

        # 6. Georgia Greek hν, monochrome, 0 overlaps, WidthPages=1, lint == 0
        fmap = {f.get("id"): f.get("name") for f in root.findall("./fonttable/font")}
        self.assertEqual(fmap.get(str(GREEK_FONT_ID)), "Georgia")
        self.assertTrue(ga.audit_chemical_notation(res.cdxml).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(res.cdxml).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        pb = ga.audit_page_and_bounds(res.cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        self.assertEqual(lint_cdxml(res.cdxml).issues, [])
        _assert_monochrome(self, res.cdxml, "Messy Ir/Ni Dual Cycle")

    def test_asymmetric_3_vs_5_node_dual_cycle_enforces_radius_equalization_even_in_tight_mode(self) -> None:
        sc = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="pc",
                    direction="ccw",
                    center_label="PC",
                    nodes=[CycleNodeSpec(_ph("Ir(III)")), CycleNodeSpec(_ph("*Ir(III)")), CycleNodeSpec(_ph("Ir(II)"))],
                    edges=[CycleEdgeSpec(label="hν"), CycleEdgeSpec(label="SET"), CycleEdgeSpec(label="Regen")],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="Ni Cycle",
                    nodes=[
                        CycleNodeSpec(_ph("Ni(0)L2")),
                        CycleNodeSpec(_ph("Ar-Ni(II)(X)L2")),
                        CycleNodeSpec(_ph("Ar-Ni(III)(R)(X)L2")),
                        CycleNodeSpec(_ph("Ar-Ni(III)(R)(L2)")),
                        CycleNodeSpec(_ph("Ni(I)(X)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="OA", entering=[CycleBranchSpec("in", text="Ar-X")]),
                        CycleEdgeSpec(label="Cap", entering=[CycleBranchSpec("in", text="R•")]),
                        CycleEdgeSpec(label="Iso"),
                        CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec("out", text="Ar-R")]),
                        CycleEdgeSpec(label="SET"),
                    ],
                ),
            ],
            bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=4, label="SET")],
        )
        res = plan_catalytic_cycle(sc, page_w=540.0, style="ACS 1996")
        r0, r1 = res.cycle_radii
        self.assertGreaterEqual(r0 / r1, 0.90, f"3-vs-5 dual radii imbalanced: {res.cycle_radii}")
        self.assertLessEqual(r0 / r1, 1.10, f"3-vs-5 dual radii imbalanced: {res.cycle_radii}")
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        self.assertEqual(lint_cdxml(res.cdxml).error_count, 0)


class TestArea3ChineseReactionConsistencyAndSingleRowFit(unittest.TestCase):
    def test_options_from_plan_and_chinese_compound_resolution(self) -> None:
        rxn_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "Salicylic acid"}],
                    "products": [{"name": "Aspirin"}],
                    "reagents_above": ["Ac2O", "H2SO4"],
                }
            ]
        }
        # Chinese prompt without English/bilingual cue -> show_english=False, prefer_chinese=True
        opts_zh = agent.options_from_plan(rxn_plan, RenderOptions(use_pubchem=False), request="画水杨酸合成阿司匹林的反应式")
        self.assertFalse(opts_zh.show_english)
        self.assertTrue(opts_zh.prefer_chinese)

        # English prompt -> default show_english=True, prefer_chinese=False
        opts_en = agent.options_from_plan(rxn_plan, RenderOptions(use_pubchem=False), request="Draw Salicylic acid to Aspirin")
        self.assertTrue(opts_en.show_english)
        self.assertFalse(opts_en.prefer_chinese)

        # Chinese prompt explicitly asking for English/bilingual -> show_english=True, prefer_chinese=False
        opts_bi = agent.options_from_plan(rxn_plan, RenderOptions(use_pubchem=False), request="画水杨酸合成阿司匹林，带英文名")
        self.assertTrue(opts_bi.show_english)
        self.assertFalse(opts_bi.prefer_chinese)

        # Plan explicitly setting show_english=True -> respected
        opts_plan_en = agent.options_from_plan(
            {**rxn_plan, "show_english": True},
            RenderOptions(use_pubchem=False),
            request="画水杨酸合成阿司匹林",
        )
        self.assertTrue(opts_plan_en.show_english)
        self.assertFalse(opts_plan_en.prefer_chinese)

        # Compound resolve & name_lines with prefer_chinese=True vs False
        c_sa_zh = Compound(query="Salicylic acid")
        resolve(c_sa_zh, use_pubchem=False, prefer_chinese=True)
        self.assertEqual(name_lines(c_sa_zh, show_english=False, prefer_chinese=True), ("水杨酸", ""))

        c_sa_en = Compound(query="Salicylic acid")
        resolve(c_sa_en, use_pubchem=False, prefer_chinese=False)
        self.assertEqual(name_lines(c_sa_en, show_english=True, prefer_chinese=False), ("Salicylic acid", ""))

    def test_cjk_and_english_caption_wrapping_and_crisp_weight(self) -> None:
        # CJK functional boundary wrapping (no 1-char orphan)
        w1 = _wrap_compound_name("2-乙酰氧基苯甲酰氯", 10.0, 74.0)
        self.assertEqual(w1, ["2-乙酰氧基", "苯甲酰氯"])
        w2 = _wrap_compound_name("N-甲基-2-乙酰氧基苯甲酰胺", 10.0, 90.0)
        self.assertEqual(w2, ["N-甲基-2-乙酰氧基", "苯甲酰胺"])
        w3 = _wrap_compound_name("2-Acetoxybenzoyl chloride", 10.0, 80.0)
        self.assertEqual(w3, ["2-Acetoxybenzoyl", "chloride"])

        # Crisp caption weights: long English (>16 chars) & CJK -> non-bold; short ASCII (Aspirin, 3a) -> bold
        rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    [_u("O=C(O)c1ccccc1O", "3a")],
                    [_u("CC(=O)Oc1ccccc1C(=O)Cl", "2-Acetoxybenzoyl chloride")],
                    reagents_above=["SOCl2"],
                )
            ]
        )
        _, xml, _ = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(xml)
        for t in root.iter("t"):
            txt = "".join(t.itertext()).strip()
            if txt == "3a":
                self.assertTrue(all((int(s.get("face") or "0") & 1) == 1 for s in t.findall("s")))
            elif txt in ("2-Acetoxybenzoyl", "chloride"):
                self.assertTrue(all((int(s.get("face") or "0") & 1) == 0 for s in t.findall("s")))

    def test_runner_chinese_multistep_reaction_single_row_end_to_end(self) -> None:
        rxn_plan = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "Salicylic acid", "smiles": "O=C(O)c1ccccc1O"}],
                    "products": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                    "reagents_above": ["Ac2O", "H2SO4"],
                    "conditions_below": ["60 °C, 1 h"],
                    "yield": "92%",
                },
                {
                    "reactants": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                    "products": [{"name": "2-Acetoxybenzoyl chloride", "label": "2-乙酰氧基苯甲酰氯", "smiles": "CC(=O)Oc1ccccc1C(=O)Cl"}],
                    "reagents_above": ["SOCl2"],
                    "conditions_below": ["reflux, 2 h"],
                    "arrow_type": "single",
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
        with tempfile.TemporaryDirectory() as tmp:
            app = FakeApp(page=(540, 720), drawing_space=0, recenter=(270, 360))
            runner = Runner(
                {"out_dir": tmp, "style": "ACS 1996"},
                port_factory=lambda: ComPort(worker=ComWorker(timeout=3, grace=0.2), app_factory=lambda: app, settle=0.0),
                plan_fn=lambda req, key, model, **kw: {"text": "", "plan": rxn_plan},
                prepare_fn=lambda cs, o: prepare_units(cs, RenderOptions(use_pubchem=False, show_english=o.show_english, prefer_chinese=o.prefer_chinese, style=o.style)),
                checker=lambda u, x, n: [{"status": "ok"} for _ in u],
            )
            res = runner.run("画水杨酸经阿司匹林、2-乙酰氧基苯甲酰氯合成 N-甲基-2-乙酰氧基苯甲酰胺的三步反应", "sk-test")
            self.assertTrue(res.ok, res.summary)
            xml = app.docs[0]._export()
            root = ET.fromstring(xml)
            full_text = "\n".join("".join(t.itertext()) for t in root.iter("t"))
            self.assertIn("水杨酸", full_text)
            self.assertIn("阿司匹林", full_text)
            self.assertIn("苯甲酰氯", full_text)
            self.assertIn("苯甲酰胺", full_text)
            self.assertNotIn("Salicylic acid", full_text)
            self.assertNotIn("Aspirin", full_text)

            # Single-row fit <= 504 pt, 0 overlaps, WidthPages=1, CJK hygiene, monochrome
            frags = list(root.iter("fragment"))
            self.assertEqual(len(frags), 4)
            cys = [
                (float(f.get("BoundingBox").split()[1]) + float(f.get("BoundingBox").split()[3])) / 2.0
                for f in frags
            ]
            self.assertLessEqual(max(cys) - min(cys), 1.0, f"Expected single row, got cys={cys}")
            self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
            self.assertTrue(ga.audit_cjk_font_hygiene(xml).passed)
            self.assertTrue(ga.audit_scheme_hygiene(xml).passed)
            self.assertEqual(lint_cdxml(xml).issues, [])
            _assert_monochrome(self, xml, "Chinese 3-step reaction")

    def test_chinese_aspirin_amide_cat_h2so4_quant_single_row_letter_and_a4(self) -> None:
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
                    "products": [
                        {
                            "name": "2-Acetoxybenzoyl chloride",
                            "label": "2-乙酰氧基苯甲酰氯",
                            "smiles": "CC(=O)Oc1ccccc1C(=O)Cl",
                        }
                    ],
                    "reagents_above": ["SOCl2"],
                    "conditions_below": ["DCM, reflux"],
                    "yield": "quant.",
                    "arrow_type": "single",
                },
                {
                    "reactants": [
                        {
                            "name": "2-Acetoxybenzoyl chloride",
                            "label": "2-乙酰氧基苯甲酰氯",
                            "smiles": "CC(=O)Oc1ccccc1C(=O)Cl",
                        }
                    ],
                    "products": [
                        {
                            "name": "N-Methyl-2-acetoxybenzamide",
                            "label": "N-甲基-2-乙酰氧基苯甲酰胺",
                            "smiles": "CC(=O)Oc1ccccc1C(=O)NC",
                        }
                    ],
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
                reactants=prepare_units(
                    [Compound(query=s["name"], display=s.get("label", ""), smiles=s["smiles"]) for s in st["reactants"]],
                    opts,
                )[0],
                products=prepare_units(
                    [Compound(query=s["name"], display=s.get("label", ""), smiles=s["smiles"]) for s in st["products"]],
                    opts,
                )[0],
                reagents_above=list(st["reagents_above"]),
                conditions_below=list(st["conditions_below"]),
                yield_text=st.get("yield", ""),
                arrow_type=st.get("arrow_type", "single"),
            )
            for st in rxn_plan["reaction_steps"]
        ]
        scheme = ReactionPathwayScheme(steps=steps)
        for pw, ph in ((540.0, 720.0), (523.2, 769.8)):
            with self.subTest(page_w=pw):
                _, xml, rect = plan_reaction_layout(scheme, page_w=pw, page_h=ph, style="ACS 1996")
                root = ET.fromstring(xml)
                frags = list(root.iter("fragment"))
                self.assertEqual(len(frags), 4)
                cys = [
                    (float(f.get("BoundingBox").split()[1]) + float(f.get("BoundingBox").split()[3])) / 2.0
                    for f in frags
                ]
                self.assertLessEqual(max(cys) - min(cys), 0.5, f"Expected single row, got cys={cys}")
                pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
                self.assertTrue(pb.passed, pb)
                self.assertEqual(pb.width_pages, 1)
                self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
                self.assertEqual(lint_cdxml(xml).issues, [])
                _assert_monochrome(self, xml, f"CN Aspirin Amide pw={pw}")

    def test_agent_system_and_tool_budgets_strictly_within_limits(self) -> None:
        self.assertEqual(len(agent.TOOLS), 13)
        self.assertLessEqual(len(agent.SYSTEM), 6000)
        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


if __name__ == "__main__":
    unittest.main()

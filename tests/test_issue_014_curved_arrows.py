"""ISSUE-014 专项测试：电子推动弯箭头引擎（双电子全箭头 / 单电子鱼钩半箭头）。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict_mechanism_smiles, match_mechanism_endpoint
from chemchat.driver.port import NotAvailable
from chemchat.ir import (
    CurvedArrowEndpointIR,
    CurvedArrowIR,
    IRValidationError,
    MechanismIR,
    MechStageIR,
    mechanism_from_plan,
)
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MECH_TAG_NAME,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechanismScheme,
    MechStageSpec,
    _arc_bbox,
    _build_circular_arc,
    plan_mechanism_layout,
)
from chemchat.memory import SessionMemory, backfill_mechanism_plan
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, parse_floats
from chemchat.ui.controller import PanelController
from fakecom import FakeApp
from helpers import FakeView, SyncThread, assert_valid_layout_cdxml, make_fake_port


def _mech_unit(smiles: str, name: str = "", *, partial_bonds=None) -> Unit:
    dep = depict_mechanism_smiles(smiles, partial_bonds=partial_bonds, name=name)
    return Unit(dep.mol2d, smiles=smiles, source="test", query=name)


def _curved_arrows_in_xml(cdxml: str) -> list[ET.Element]:
    root = ET.fromstring(cdxml)
    out: list[ET.Element] = []
    for ar in root.iter("arrow"):
        tags = [
            (ot.get("Value") or "").strip()
            for ot in ar.findall("objecttag")
            if ot.get("Name") == MECH_TAG_NAME
        ]
        if any(t.startswith("curved_arrow:") for t in tags):
            out.append(ar)
    return out


def _assert_valid_circle_arrow(tc: unittest.TestCase, ar: ET.Element) -> None:
    head = parse_floats(ar.get("Head3D"), 2)
    tail = parse_floats(ar.get("Tail3D"), 2)
    center = parse_floats(ar.get("Center3D"), 2)
    major = parse_floats(ar.get("MajorAxisEnd3D"), 2)
    minor = parse_floats(ar.get("MinorAxisEnd3D"), 2)
    ang = float(ar.get("AngularSize") or "0")
    tc.assertIsNotNone(head)
    tc.assertIsNotNone(tail)
    tc.assertIsNotNone(center)
    tc.assertIsNotNone(major)
    tc.assertIsNotNone(minor)
    tc.assertGreater(abs(ang), 5.0)
    r_head = math.hypot(head[0] - center[0], head[1] - center[1])
    r_tail = math.hypot(tail[0] - center[0], tail[1] - center[1])
    r_maj = math.hypot(major[0] - center[0], major[1] - center[1])
    r_min = math.hypot(minor[0] - center[0], minor[1] - center[1])
    tc.assertAlmostEqual(r_head, r_tail, delta=0.3)
    tc.assertAlmostEqual(r_head, r_maj, delta=0.3)
    tc.assertAlmostEqual(r_head, r_min, delta=0.3)
    # Verify AngularSize sign convention: y-down coordinates -> CW is negative, CCW is positive
    a_t = math.atan2(tail[1] - center[1], tail[0] - center[0])
    a_h = math.atan2(head[1] - center[1], head[0] - center[0])
    if ang < 0:
        # CW in y-down == +angle sweep
        expected_deg = -math.degrees((a_h - a_t) % (2.0 * math.pi))
    else:
        # CCW in y-down == -angle sweep
        expected_deg = math.degrees((a_t - a_h) % (2.0 * math.pi))
    tc.assertAlmostEqual(ang, expected_deg, delta=0.5)


class TestCurvedArrowIR(unittest.TestCase):
    def test_round_trip_and_shorthands(self) -> None:
        raw = {
            "stages": [
                {
                    "id": "s1",
                    "kind": "species",
                    "species": [
                        {"name": "hydroxide", "smiles": "[OH-:1]"},
                        {"name": "methyl bromide", "smiles": "[CH3:2][Br:3]"},
                    ],
                    "curved_arrows": [
                        {"from": 1, "to": 2},
                        {"from": [2, 3], "to": "3", "electrons": 2, "side": "up"},
                        {
                            "from": {"bond_maps": [2, 3]},
                            "to": {"atom_map": 3},
                            "electrons": 1,
                            "arrow_head": "half_right",
                        },
                        {
                            "from": {"site": "anion", "species_index": 0},
                            "to": {"smarts": "[CX4][Br]", "smarts_index": 0, "species_index": 1},
                            "kind": "fishhook",
                            "curvature": 0.35,
                        },
                    ],
                }
            ]
        }
        ir = MechanismIR.from_dict(raw)
        cas = ir.stages[0].curved_arrows
        self.assertEqual(len(cas), 4)
        self.assertEqual(cas[0].from_ep.atom_map, 1)
        self.assertEqual(cas[0].to_ep.atom_map, 2)
        self.assertEqual(cas[0].electrons, 2)
        self.assertEqual(cas[0].arrow_head, "full")
        self.assertEqual(cas[1].from_ep.bond_maps, (2, 3))
        self.assertEqual(cas[1].to_ep.atom_map, 3)
        self.assertEqual(cas[1].side, "up")
        self.assertEqual(cas[2].electrons, 1)
        self.assertEqual(cas[2].arrow_head, "half_right")
        self.assertEqual(cas[3].electrons, 1)
        self.assertEqual(cas[3].arrow_head, "auto")
        self.assertAlmostEqual(cas[3].curvature or 0.0, 0.35)

        d = ir.to_dict()
        ir2 = MechanismIR.from_dict(d)
        self.assertEqual(len(ir2.stages[0].curved_arrows), 4)
        self.assertEqual(ir2.to_dict(), d)

    def test_validation_errors(self) -> None:
        with self.assertRaises(IRValidationError):
            CurvedArrowEndpointIR.from_any({})
        with self.assertRaises(IRValidationError):
            CurvedArrowEndpointIR.from_any({"bond_maps": [2, 2]})
        with self.assertRaises(IRValidationError):
            CurvedArrowIR.from_any({"from": 1, "to": 2, "electrons": 3})
        with self.assertRaises(IRValidationError):
            CurvedArrowIR.from_any({"from": 1, "to": 2, "curvature": 2.5})
        with self.assertRaises(IRValidationError):
            CurvedArrowIR.from_any({"from": 1})

    def test_existing_stage_without_curved_arrows_unchanged(self) -> None:
        st = MechStageIR.from_dict({"id": "s1", "species": [{"name": "water", "smiles": "O"}]})
        self.assertNotIn("curved_arrows", st.to_dict())


class TestEndpointMatching(unittest.TestCase):
    def test_atom_map_bond_maps_and_smarts(self) -> None:
        mol = depict_mechanism_smiles("[CH3:1][C:2](=[O:3])[CH3:4]").mol2d
        self.assertEqual(match_mechanism_endpoint(mol, atom_map=3)[0], "atom")
        idx_o = match_mechanism_endpoint(mol, atom_map=3)[1][0]
        self.assertEqual(mol.atoms[idx_o].z, 8)

        kind, bidxs = match_mechanism_endpoint(mol, bond_maps=(2, 3))
        self.assertEqual(kind, "bond")
        self.assertEqual({mol.atoms[bidxs[0]].z, mol.atoms[bidxs[1]].z}, {6, 8})

        # SMARTS atom & bond matching without atom maps
        mol_unmapped = depict_mechanism_smiles("CC(=O)C").mol2d
        kind_c, idxs_c = match_mechanism_endpoint(mol_unmapped, smarts="[CX3]=[OX1]", smarts_index=0)
        self.assertEqual(kind_c, "atom")
        self.assertEqual(mol_unmapped.atoms[idxs_c[0]].z, 6)

        kind_pi, idxs_pi = match_mechanism_endpoint(
            mol_unmapped, smarts="[CX3]=[OX1]", kind="bond", smarts_index=0, smarts_index2=1
        )
        self.assertEqual(kind_pi, "bond")
        self.assertEqual({mol_unmapped.atoms[idxs_pi[0]].z, mol_unmapped.atoms[idxs_pi[1]].z}, {6, 8})

    def test_semantic_site_keywords(self) -> None:
        sn2_mol = depict_mechanism_smiles("[OH-].CBr").mol2d
        k_nuc, i_nuc = match_mechanism_endpoint(sn2_mol, site="anion")
        self.assertEqual(k_nuc, "atom")
        self.assertEqual(sn2_mol.atoms[i_nuc[0]].z, 8)
        k_el, i_el = match_mechanism_endpoint(sn2_mol, site="electrophile")
        self.assertEqual(k_el, "atom")
        self.assertEqual(sn2_mol.atoms[i_el[0]].z, 6)
        k_lg, i_lg = match_mechanism_endpoint(sn2_mol, site="leaving_group")
        self.assertEqual(k_lg, "atom")
        self.assertEqual(sn2_mol.atoms[i_lg[0]].z, 35)
        k_cx, i_cx = match_mechanism_endpoint(sn2_mol, site="cx_bond")
        self.assertEqual(k_cx, "bond")
        self.assertEqual({sn2_mol.atoms[i_cx[0]].z, sn2_mol.atoms[i_cx[1]].z}, {6, 35})

        rad_mol = depict_mechanism_smiles("[CH3]").mol2d
        k_rad, i_rad = match_mechanism_endpoint(rad_mol, site="radical")
        self.assertEqual(k_rad, "atom")
        self.assertGreater(rad_mol.atoms[i_rad[0]].radical, 0)

        br2 = depict_mechanism_smiles("BrBr").mol2d
        k_hom, i_hom = match_mechanism_endpoint(br2, site="homolytic_bond")
        self.assertEqual(k_hom, "bond")
        self.assertEqual(len(i_hom), 2)


class TestCurvedArrowLayoutAndCDXML(unittest.TestCase):
    def _sn2_curved_scheme(self) -> MechanismScheme:
        u_oh = _mech_unit("[OH-:1]", "HO-")
        u_me_br = _mech_unit("[CH3:2][Br:3]", "CH3Br")
        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_meoh = _mech_unit("[CH3:2][OH:1]", "CH3OH")
        u_br = _mech_unit("[Br-:3]", "Br-")
        return MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u_oh, u_me_br],
                    label="Reactants",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=1),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=2,
                            arrow_head="full",
                            side="up",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=3),
                            electrons=2,
                            arrow_head="full",
                            side="up",
                        ),
                    ],
                ),
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="TS", bracket_charge="-"),
                MechStageSpec(id="p1", kind="species", units=[u_meoh, u_br], label="Products"),
            ],
            arrows=[
                MechArrowSpec(from_stage="s1", to_stage="ts1", reagents_above=["acetone"]),
                MechArrowSpec(from_stage="ts1", to_stage="p1"),
            ],
            title="SN2 Curved Arrows",
        )

    def test_sn2_double_electron_full_arrows_and_cross_module(self) -> None:
        res = plan_mechanism_layout(self._sn2_curved_scheme())
        assert_valid_layout_cdxml(self, res.cdxml)
        self.assertEqual(res.warnings, [])
        c_arrows = _curved_arrows_in_xml(res.cdxml)
        self.assertEqual(len(c_arrows), 2)
        for ar in c_arrows:
            self.assertEqual(ar.get("ArrowheadHead"), "Full")
            self.assertLessEqual(abs(float(ar.get("AngularSize") or "0")), 165.0)
            _assert_valid_circle_arrow(self, ar)

        # Cross-module 1: Linter zero false positives
        lint = lint_cdxml(res.cdxml, scope="all")
        self.assertEqual(lint.error_count, 0, f"unexpected lint errors: {lint.issues}")
        self.assertEqual(lint.warning_count, 0, f"unexpected lint warnings: {lint.issues}")

        # Cross-module 2: style_apply RSC scales curved arrows cleanly and keeps tags/angles
        orig_angs = [float(a.get("AngularSize") or "0") for a in c_arrows]
        orig_radii = [
            math.hypot(
                parse_floats(a.get("Head3D"), 2)[0] - parse_floats(a.get("Center3D"), 2)[0],
                parse_floats(a.get("Head3D"), 2)[1] - parse_floats(a.get("Center3D"), 2)[1],
            )
            for a in c_arrows
        ]
        styled = apply_style_to_cdxml(res.cdxml, "RSC", scope="all")
        s_arrows = _curved_arrows_in_xml(styled.cdxml)
        self.assertEqual(len(s_arrows), 2)
        for a, o_ang, o_r in zip(s_arrows, orig_angs, orig_radii):
            _assert_valid_circle_arrow(self, a)
            self.assertAlmostEqual(float(a.get("AngularSize") or "0"), o_ang, delta=0.5)
            new_r = math.hypot(
                parse_floats(a.get("Head3D"), 2)[0] - parse_floats(a.get("Center3D"), 2)[0],
                parse_floats(a.get("Head3D"), 2)[1] - parse_floats(a.get("Center3D"), 2)[1],
            )
            self.assertAlmostEqual(new_r / o_r, 12.2 / 14.4, delta=0.05)

        # Linter still clean after RSC restyle
        lint_after = lint_cdxml(styled.cdxml, scope="all")
        self.assertEqual(lint_after.error_count, 0, f"post-style lint errors: {lint_after.issues}")

    def test_homolytic_fishhook_half_arrows(self) -> None:
        u_br2 = _mech_unit("[Br:1][Br:2]", "Br2")
        u_r1 = _mech_unit("[Br:1]", "Br•")
        u_r2 = _mech_unit("[Br:2]", "Br•")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u_br2],
                    label="Br2",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=1),
                            electrons=1,
                            arrow_head="auto",
                            side="up",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=1,
                            arrow_head="auto",
                            side="up",
                        ),
                    ],
                ),
                MechStageSpec(id="p1", kind="species", units=[u_r1, u_r2], label="2 Br•"),
            ],
            arrows=[MechArrowSpec(from_stage="s1", to_stage="p1", reagents_above=["hν"])],
        )
        res = plan_mechanism_layout(scheme)
        assert_valid_layout_cdxml(self, res.cdxml)
        self.assertEqual(res.warnings, [])
        c_arrows = _curved_arrows_in_xml(res.cdxml)
        self.assertEqual(len(c_arrows), 2)
        heads = {a.get("ArrowheadHead") for a in c_arrows}
        self.assertTrue(heads.issubset({"HalfLeft", "HalfRight"}))
        # Symmetric left/right upward fishhooks should have opposite outer-side barbs
        self.assertEqual(heads, {"HalfLeft", "HalfRight"})
        for a in c_arrows:
            self.assertLessEqual(abs(float(a.get("AngularSize") or "0")), 165.0)
            _assert_valid_circle_arrow(self, a)
        lint = lint_cdxml(res.cdxml, scope="all")
        self.assertEqual(lint.error_count, 0)
        self.assertEqual(lint.warning_count, 0)

    def test_resonance_curved_arrows_inside_brackets(self) -> None:
        u1 = _mech_unit("[CH2-:1][C:2](=[O:3])[CH3:4]", "enolate")
        u2 = _mech_unit("[CH2:1]=[C:2]([O-:3])[CH3:4]", "enolate-O")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="r1",
                    kind="resonance",
                    units=[u1, u2],
                    label="Enolate Resonance",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=1, species_index=0),
                            to_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2), species_index=0),
                            electrons=2,
                            arrow_head="full",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=0),
                            to_ep=MechCurvedArrowEndpoint(atom_map=3, species_index=0),
                            electrons=2,
                            arrow_head="full",
                        ),
                    ],
                )
            ]
        )
        res = plan_mechanism_layout(scheme)
        assert_valid_layout_cdxml(self, res.cdxml)
        c_arrows = _curved_arrows_in_xml(res.cdxml)
        self.assertEqual(len(c_arrows), 2)
        root = ET.fromstring(res.cdxml)
        brackets = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Bracket"
        ]
        self.assertEqual(len(brackets), 1)
        bb_br = parse_floats(brackets[0].get("BoundingBox"), 4)
        for ar in c_arrows:
            _assert_valid_circle_arrow(self, ar)
            bb_ar = parse_floats(ar.get("BoundingBox"), 4)
            # Bracket must enclose curved arrows without clipping
            self.assertLessEqual(bb_br[0], bb_ar[0] + 0.5)
            self.assertLessEqual(bb_br[1], bb_ar[1] + 0.5)
            self.assertGreaterEqual(bb_br[2], bb_ar[2] - 0.5)
            self.assertGreaterEqual(bb_br[3], bb_ar[3] - 0.5)

    def test_unresolvable_endpoint_warns_without_crash(self) -> None:
        u = _mech_unit("[CH3:1][Br:2]", "CH3Br")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u],
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=99),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                        )
                    ],
                )
            ]
        )
        res = plan_mechanism_layout(scheme)
        self.assertEqual(len(_curved_arrows_in_xml(res.cdxml)), 0)
        self.assertTrue(any("弯箭头" in w for w in res.warnings))

    def test_arc_math_helper_and_bbox(self) -> None:
        arc = _build_circular_arc((0.0, 0.0), (20.0, 0.0), (0.0, -1.0), 10.0, pad=2.0)
        self.assertIsNotNone(arc)
        cx, cy, r, start_rad, sweep_rad, mid, bb, samples = arc
        self.assertAlmostEqual(r, 10.0, delta=1e-4)
        self.assertAlmostEqual(cx, 10.0, delta=1e-4)
        self.assertAlmostEqual(cy, 0.0, delta=1e-4)
        self.assertAlmostEqual(mid[1], -10.0, delta=1e-4)
        self.assertGreater(sweep_rad, 0.0)
        self.assertAlmostEqual(-math.degrees(sweep_rad), -180.0, delta=0.1)
        self.assertAlmostEqual(bb.top, -12.0, delta=1e-4)
        self.assertEqual(len(samples), 15)


class TestAgentRunnerUndoAndMemory(unittest.TestCase):
    def test_tool_budget_and_normalize_curved_arrows(self) -> None:
        self.assertEqual(len(agent.TOOLS), 13)
        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

        raw_args = {
            "stages": [
                {
                    "id": "s1",
                    "species": json.dumps([{"name": "OH-", "smiles": "[OH-:1]"}]),
                    "curved_arrows": json.dumps({"from": {"atom_map": 1}, "to": {"atom_map": 2}}),
                }
            ]
        }
        norm = agent.normalize_tool_args("draw_mechanism", raw_args)
        self.assertIsInstance(norm["stages"][0]["curved_arrows"], list)
        self.assertEqual(len(norm["stages"][0]["curved_arrows"]), 1)

    def test_empty_stages_retry_guard(self) -> None:
        calls = {"n": 0}

        def fake_chat(msgs, k, m, tls):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "draw_mechanism", "arguments": '{"stages": []}'},
                                    }
                                ],
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "已补全",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {
                                        "name": "draw_mechanism",
                                        "arguments": json.dumps(
                                            {
                                                "stages": [
                                                    {
                                                        "id": "s1",
                                                        "species": [{"name": "Br2", "smiles": "[Br:1][Br:2]"}],
                                                        "curved_arrows": [
                                                            {"from": [1, 2], "to": 1, "electrons": 1},
                                                            {"from": [1, 2], "to": 2, "electrons": 1},
                                                        ],
                                                    }
                                                ]
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

        res = agent.plan("画溴均裂鱼钩箭头", api_key="sk-test", chat_fn=fake_chat)
        self.assertEqual(calls["n"], 2)
        self.assertIsNotNone(res["plan"])
        self.assertEqual(len(res["plan"]["draw_mechanism"]["stages"]), 1)

    def test_file_mode_and_memory_preservation(self) -> None:
        plan_dict = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "species": [
                            {"name": "hydroxide", "smiles": "[OH-:1]"},
                            {"name": "methyl bromide", "smiles": "[CH3:2][Br:3]"},
                        ],
                        "label": "Reactants",
                        "curved_arrows": [
                            {"from": {"atom_map": 1}, "to": {"atom_map": 2}, "electrons": 2},
                            {"from": {"bond_maps": [2, 3]}, "to": {"atom_map": 3}, "electrons": 2},
                        ],
                    },
                    {
                        "id": "p1",
                        "kind": "species",
                        "species": [
                            {"name": "methanol", "smiles": "[CH3:2][OH:1]"},
                            {"name": "bromide", "smiles": "[Br-:3]"},
                        ],
                        "label": "Products",
                    },
                ],
                "arrows": [{"from_stage": "s1", "to_stage": "p1", "reagents_above": ["acetone"]}],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            def _no_live():
                raise NotAvailable("no live")

            mem = SessionMemory()
            runner = Runner(
                {"out_dir": tmp, "confidential_mode": True},
                port_factory=_no_live,
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan_dict},
                session_memory=mem,
            )
            rr = runner.run("画 SN2 弯箭头", "")
            self.assertTrue(rr.ok, repr(rr))
            self.assertEqual(rr.mode, "file")
            self.assertTrue(Path(rr.file).exists())
            xml = Path(rr.file).read_text(encoding="utf-8")
            self.assertEqual(len(_curved_arrows_in_xml(xml)), 2)

            snap = mem.get_active_snapshot("mechanism")
            self.assertIsNotNone(snap)
            # Incremental condition edit preserves curved_arrows
            rev_plan = {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "revision_of": snap.uid,
                    "arrows": [{"from_stage": "s1", "to_stage": "p1", "reagents_above": ["DMSO"]}],
                },
            }
            merged, _ = backfill_mechanism_plan(rev_plan, mem, "把溶剂改成DMSO")
            mir = mechanism_from_plan(merged)
            self.assertEqual(len(mir.stages[0].curved_arrows), 2)
            self.assertEqual(mir.arrows[0].reagents_above, ["DMSO"])

    def test_panel_controller_undo_redo_with_curved_arrows(self) -> None:
        plan_dict = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "species": [{"name": "Br2", "smiles": "[Br:1][Br:2]"}],
                        "curved_arrows": [
                            {"from": [1, 2], "to": 1, "electrons": 1, "arrow_head": "half_left"},
                            {"from": [1, 2], "to": 2, "electrons": 1, "arrow_head": "half_right"},
                        ],
                    }
                ]
            },
        }
        app = FakeApp()
        with tempfile.TemporaryDirectory() as tmp:
            view = FakeView()
            ctrl = PanelController(
                view,
                cfg={
                    "out_dir": tmp,
                    "api_key": "",
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:7b",
                    "confidential_mode": True,
                },
                runner_factory=lambda cfg, on_event=None: Runner(
                    cfg,
                    emit=on_event,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw2: {"text": "", "plan": plan_dict},
                ),
                thread_factory=SyncThread,
                save_cfg=lambda c: None,
            )
            ctrl.submit("画Br2均裂弯箭头")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 1)
            exported = app.docs[0]._export()
            self.assertEqual(len(_curved_arrows_in_xml(exported)), 2)

            ctrl.undo()
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 0)
            self.assertEqual(len(ctrl.redo_stack), 1)

            ctrl.redo()
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 1)
            self.assertEqual(len(ctrl.redo_stack), 0)
            exported_after = app.docs[0]._export()
            self.assertEqual(len(_curved_arrows_in_xml(exported_after)), 2)

    def test_auto_side_sn2_and_br2_arch_up_and_suppress_resonance_smiles_sublabel(self) -> None:
        # 1. SN2 with side="auto" must arch UP over OH- and '+' instead of curving underneath
        sn2_auto = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[_mech_unit("[OH-:1]", "HO-"), _mech_unit("[CH3:2][Br:3]", "CH3Br")],
                    label="reactants",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=1),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=2,
                            side="auto",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=3),
                            electrons=2,
                            side="auto",
                        ),
                    ],
                )
            ]
        )
        res_sn2 = plan_mechanism_layout(sn2_auto)
        ars = _curved_arrows_in_xml(res_sn2.cdxml)
        self.assertEqual(len(ars), 2)
        for ar in ars:
            # Left-to-right upward arch in y-down coords has negative AngularSize (CW)
            self.assertLess(float(ar.get("AngularSize") or "0"), 0.0)
            _assert_valid_circle_arrow(self, ar)

        # 2. Br2 homolysis with side="auto" must arch BOTH fishhooks symmetrically UP
        br2_auto = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[_mech_unit("[Br:1][Br:2]", "Br2")],
                    label="Br2",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=1),
                            electrons=1,
                            arrow_head="auto",
                            side="auto",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=1,
                            arrow_head="auto",
                            side="auto",
                        ),
                    ],
                )
            ]
        )
        res_br2 = plan_mechanism_layout(br2_auto)
        br_ars = _curved_arrows_in_xml(res_br2.cdxml)
        self.assertEqual(len(br_ars), 2)
        self.assertEqual({a.get("ArrowheadHead") for a in br_ars}, {"HalfLeft", "HalfRight"})
        for ar in br_ars:
            bb = parse_floats(ar.get("BoundingBox"), 4)
            tail = parse_floats(ar.get("Tail3D"), 2)
            # Arc top must be clearly above the tail (both arching UP)
            self.assertLess(bb[1], tail[1] - 2.0)
            _assert_valid_circle_arrow(self, ar)

        # 3. Resonance pseudo-SMILES sublabel auto-suppressed
        enolate = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="r1",
                    kind="resonance",
                    units=[
                        _mech_unit("[CH2:1]=[C:2]([O-:3])[CH3:4]", "enolate-O"),
                        _mech_unit("[CH2-:1][C:2](=[O:3])[CH3:4]", "enolate-C"),
                    ],
                    label="Acetone enolate",
                    sublabel="[CH2=C(O-)CH3 ↔ -CH2-C(=O)CH3]",
                )
            ]
        )
        res_en = plan_mechanism_layout(enolate)
        plain = "".join(ET.fromstring(res_en.cdxml).itertext())
        self.assertIn("Acetone enolate", plain)
        self.assertNotIn("C(=O)", plain)

    def test_detect_append_corruption_catches_stolen_plus_and_radical_dot(self) -> None:
        from chemchat.driver.session import _detect_append_group_corruption
        from chemchat.memory import append_ir_block_to_cdxml

        br2_scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[_mech_unit("[Br:1][Br:2]", "Br2")], label="Br2"),
                MechStageSpec(
                    id="p1",
                    kind="species",
                    units=[_mech_unit("[Br:1]", "Br•"), _mech_unit("[Br:2]", "Br•")],
                    label="2 Br•",
                ),
            ],
            arrows=[MechArrowSpec(from_stage="s1", to_stage="p1", reagents_above=["hν"])],
        )
        enolate_scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="r1",
                    kind="resonance",
                    units=[
                        _mech_unit("[CH2:1]=[C:2]([O-:3])[CH3:4]", "e1"),
                        _mech_unit("[CH2-:1][C:2](=[O:3])[CH3:4]", "e2"),
                    ],
                    label="Acetone enolate",
                )
            ]
        )
        before_xml = plan_mechanism_layout(br2_scheme, start_id=400).cdxml
        new_xml = plan_mechanism_layout(enolate_scheme, start_id=800).cdxml
        clean_merged = append_ir_block_to_cdxml(before_xml, new_xml, target_top=180.0, target_cx=270.0)
        self.assertTrue(clean_merged.appended)
        self.assertIsNone(_detect_append_group_corruption(before_xml, clean_merged.cdxml, new_xml))

        # Simulate ChemDraw stealing '+' and caption text out of existing Br2 group into the new Enolate group
        corrupted_root = ET.fromstring(clean_merged.cdxml)
        top_groups = [c for c in corrupted_root.find("page") if c.tag == "group"]
        self.assertEqual(len(top_groups), 2)
        g_old, g_new = top_groups[0], top_groups[1]
        stolen = [t for t in g_old.findall("t") if "".join(t.itertext()).strip() in ("+", "Br2", "2 Br•", "hν")]
        self.assertGreaterEqual(len(stolen), 2)
        for t in stolen[:2]:
            g_old.remove(t)
            g_new.append(t)
        corrupted_xml = ET.tostring(corrupted_root, encoding="unicode")
        reason = _detect_append_group_corruption(before_xml, corrupted_xml, new_xml)
        self.assertIsNotNone(reason)
        self.assertIn("existing_group_mutated", reason)

    def test_chemist_review_fixes_ts_charge_ho_orientation_hv_baseline_and_guard(self) -> None:
        from chemchat.richtext import FACE_ITALIC, FACE_PLAIN, rich_runs_detailed

        # 1. TS charge conservation auto-fills bracket_charge="-" when omitted on anionic TS
        u_oh = _mech_unit("[OH-:1]", "HO-")
        u_mebr = _mech_unit("[CH3:2][Br:3]", "CH3Br")
        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "TS-1",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_meoh = _mech_unit("[CH3:2][OH:1]", "CH3OH")
        u_br = _mech_unit("[Br-:3]", "Br-")
        sn2 = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u_oh, u_mebr],
                    label="反应物",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=1),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=2,
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=3),
                            electrons=2,
                        ),
                    ],
                ),
                # Intentionally leave bracket_charge="" to verify automatic charge conservation
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="TS-1", bracket_charge=""),
                MechStageSpec(id="p1", kind="species", units=[u_meoh, u_br], label="产物"),
            ],
            arrows=[
                MechArrowSpec(from_stage="s1", to_stage="ts1"),
                MechArrowSpec(from_stage="ts1", to_stage="p1"),
            ],
        )
        res = plan_mechanism_layout(sn2)
        root = ET.fromstring(res.cdxml)

        # (a) TS bracket charge auto-populated as '−'
        bc_texts = [
            "".join(t.itertext()).strip()
            for t in root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(bc_texts, ["\u2212"])

        # (b) Left attacking [OH-] rendered as explicit "HO" + native bare SymbolType="Minus" (zero ChemDraw label warnings)
        first_frag = next(root.iter("fragment"))
        first_n_t = first_frag.find("n/t")
        self.assertIsNotNone(first_n_t)
        self.assertEqual("".join(first_n_t.itertext()), "HO")
        first_sym = first_frag.find("graphic[@SymbolType='Minus']")
        self.assertIsNotNone(first_sym)

        # (c) All 3 stage captions share the exact same horizontal baseline
        cap_ys = {}
        for t in root.iter("t"):
            txt = "".join(t.itertext()).strip()
            if txt in ("反应物", "TS-1", "产物"):
                cap_ys[txt] = parse_floats(t.get("p"), 2)[1]
        self.assertEqual(set(cap_ys.keys()), {"反应物", "TS-1", "产物"})
        self.assertAlmostEqual(cap_ys["反应物"], cap_ys["TS-1"], delta=0.1)
        self.assertAlmostEqual(cap_ys["TS-1"], cap_ys["产物"], delta=0.1)

        # (d) '+' uses regular weight (face="0") rather than heavy bold
        plus_ts = [t for t in root.iter("t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(len(plus_ts), 2)
        for pt in plus_ts:
            self.assertEqual(pt.find("s").get("face"), "0")

        # (e) Compact SN2 trigonal-bipyramidal TS square bracket height (< 62 pt with 3 explicit equatorial H's)
        ts_br = next(g for g in root.iter("graphic") if g.get("GraphicType") == "Bracket")
        bb_ts = parse_floats(ts_br.get("BoundingBox"), 4)
        self.assertLess(bb_ts[3] - bb_ts[1], 62.0)

        # 2. Mismatched up/down Br2 homolytic fishhooks auto-normalized to symmetric upward fountain
        br2_mismatch = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[_mech_unit("[Br:1][Br:2]", "Br2")],
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=1),
                            electrons=1,
                            side="up",
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                            to_ep=MechCurvedArrowEndpoint(atom_map=2),
                            electrons=1,
                            side="down",
                        ),
                    ],
                )
            ]
        )
        res_br = plan_mechanism_layout(br2_mismatch)
        br_ars = _curved_arrows_in_xml(res_br.cdxml)
        self.assertEqual(len(br_ars), 2)
        self.assertEqual({a.get("ArrowheadHead") for a in br_ars}, {"HalfLeft", "HalfRight"})
        for a in br_ars:
            bb = parse_floats(a.get("BoundingBox"), 4)
            tail = parse_floats(a.get("Tail3D"), 2)
            self.assertLess(bb[1], tail[1] - 2.0)

        # 3. Italic hv -> unified italic hν
        for raw_hv in ("hv", "h\u03bd"):
            rr = rich_runs_detailed(raw_hv, base_face=FACE_PLAIN)
            self.assertTrue(rr.has_italic)
            self.assertEqual(rr.runs, [("h\u03bd", FACE_ITALIC)])

        # 4. co_bond SMARTS matches anionic enolate C-O- bond
        en_mol = depict_mechanism_smiles("[CH2:1]=[C:2]([O-:3])[CH3:4]").mol2d
        co_hit = match_mechanism_endpoint(en_mol, site="co_bond")
        self.assertIsNotNone(co_hit)
        self.assertEqual(co_hit[0], "bond")
        self.assertEqual({en_mol.atoms[co_hit[1][0]].z, en_mol.atoms[co_hit[1][1]].z}, {6, 8})

        # 5. agent chemical guard rejects reverse-pushed hypervalent anion / single-arrow enolate resonance
        bad_enolate = {
            "stages": [
                {
                    "id": "r1",
                    "kind": "resonance",
                    "species": [
                        {"name": "enolate-O", "smiles": "[CH2:1]=[C:2]([O-:3])[CH3:4]"},
                        {"name": "enolate-C", "smiles": "[CH2-:1][C:2](=[O:3])[CH3:4]"},
                    ],
                    "curved_arrows": [
                        {
                            "from": {"bond_maps": [1, 2], "species_index": 0},
                            "to": {"atom_map": 3, "species_index": 0},
                            "electrons": 2,
                        }
                    ],
                }
            ]
        }
        errs = agent._find_mechanism_curved_arrow_errors(bad_enolate)
        self.assertGreaterEqual(len(errs), 2)
        self.assertTrue(any("负电荷" in e for e in errs))
        self.assertTrue(any("2 条" in e for e in errs))

        good_enolate = {
            "stages": [
                {
                    "id": "r1",
                    "kind": "resonance",
                    "species": [
                        {"name": "enolate-O", "smiles": "[CH2:1]=[C:2]([O-:3])[CH3:4]"},
                        {"name": "enolate-C", "smiles": "[CH2-:1][C:2](=[O:3])[CH3:4]"},
                    ],
                    "curved_arrows": [
                        {
                            "from": {"atom_map": 3, "species_index": 0},
                            "to": {"bond_maps": [2, 3], "species_index": 0},
                            "electrons": 2,
                        },
                        {
                            "from": {"bond_maps": [1, 2], "species_index": 0},
                            "to": {"atom_map": 1, "species_index": 0},
                            "electrons": 2,
                        },
                    ],
                }
            ]
        }
        self.assertEqual(agent._find_mechanism_curved_arrow_errors(good_enolate), [])

    def test_final_polish_enolate_arc_ts_mark_greek_nu_and_language_rule(self) -> None:
        from chemchat.cdxml import FONT_ID, GREEK_FONT_ID

        # 1. Enolate resonance: O- -> C-O starts near CircleMinus with clear sweeping arc;
        #    C=C -> CH2 has generous arc; resonance bracket compact & enclosing arrows
        u_en1 = _mech_unit("[CH2:1]=[C:2]([O-:3])[CH3:4]", "enolate-O")
        u_en2 = _mech_unit("[CH2-:1][C:2](=[O:3])[CH3:4]", "enolate-C")
        en_scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="r1",
                    kind="resonance",
                    units=[u_en1, u_en2],
                    label="丙酮烯醇负离子共振",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(atom_map=3, species_index=0),
                            to_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=0),
                            electrons=2,
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2), species_index=0),
                            to_ep=MechCurvedArrowEndpoint(atom_map=1, species_index=0),
                            electrons=2,
                        ),
                    ],
                )
            ]
        )
        # 默认 superscript 模式与显式 circled 模式均生成清晰的 O- -> C-O 与 C=C -> CH2 弯箭头
        res_en_def = plan_mechanism_layout(en_scheme)
        assert_valid_layout_cdxml(self, res_en_def.cdxml)
        self.assertEqual(len(_curved_arrows_in_xml(res_en_def.cdxml)), 2)

        res_en = plan_mechanism_layout(en_scheme, charge_style="circled")
        assert_valid_layout_cdxml(self, res_en.cdxml)
        en_root = ET.fromstring(res_en.cdxml)
        en_ars = _curved_arrows_in_xml(res_en.cdxml)
        self.assertEqual(len(en_ars), 2)
        ar_o, ar_cc = en_ars[0], en_ars[1]
        for ar in en_ars:
            _assert_valid_circle_arrow(self, ar)
            self.assertLessEqual(abs(float(ar.get("AngularSize") or "0")), 165.0)

        # O- -> C-O starts right outside CircleMinus and spans a clear chord (>= 7.0 pt)
        first_frag = next(en_root.iter("fragment"))
        cm_g = next(
            g for g in first_frag.findall("graphic")
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "CircleMinus"
        )
        cm_xy = parse_floats(cm_g.get("BoundingBox"), 2)
        tail_o = parse_floats(ar_o.get("Tail3D"), 2)
        head_o = parse_floats(ar_o.get("Head3D"), 2)
        self.assertLessEqual(math.hypot(tail_o[0] - cm_xy[0], tail_o[1] - cm_xy[1]), 5.2)
        self.assertGreaterEqual(math.hypot(head_o[0] - tail_o[0], head_o[1] - tail_o[1]), 7.0)

        # C=C -> CH2 has clear, readable chord (>= 7.5 pt)
        tail_cc = parse_floats(ar_cc.get("Tail3D"), 2)
        head_cc = parse_floats(ar_cc.get("Head3D"), 2)
        self.assertGreaterEqual(math.hypot(head_cc[0] - tail_cc[0], head_cc[1] - tail_cc[1]), 7.5)

        # Single-char O CircleMinus distance stays tight (< 9.2 pt from O center)
        o_node = next(n for n in first_frag.findall("n") if n.get("Element") == "8")
        o_xy = parse_floats(o_node.get("p"), 2)
        self.assertLess(math.hypot(cm_xy[0] - o_xy[0], cm_xy[1] - o_xy[1]), 9.2)

        # Resonance bracket encloses curved arrows tightly
        br_g = next(g for g in en_root.iter("graphic") if g.get("GraphicType") == "Bracket")
        bb_br = parse_floats(br_g.get("BoundingBox"), 4)
        for ar in en_ars:
            bb_ar = parse_floats(ar.get("BoundingBox"), 4)
            self.assertLessEqual(bb_br[0], bb_ar[0] + 0.5)
            self.assertLessEqual(bb_br[1], bb_ar[1] + 0.5)
            self.assertGreaterEqual(bb_br[2], bb_ar[2] - 0.5)
            self.assertGreaterEqual(bb_br[3], bb_ar[3] - 0.5)

        # 2. TS ‡ and bracket_charge spacing tightened & styled boldly, retaining "\u2212"
        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "过渡态",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        res_ts = plan_mechanism_layout(
            MechanismScheme(stages=[MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="过渡态")])
        )
        ts_root = ET.fromstring(res_ts.cdxml)
        ts_t = next(
            t for t in ts_root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
        )
        bc_t = next(
            t for t in ts_root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        )
        ts_x = parse_floats(ts_t.get("p"), 2)[0]
        bc_x = parse_floats(bc_t.get("p"), 2)[0]
        self.assertGreaterEqual(bc_x - ts_x, 6.5)
        self.assertLessEqual(bc_x - ts_x, 6.8)
        bc_s = bc_t.find("s")
        self.assertEqual(bc_s.text, "\u2212")
        self.assertEqual(bc_s.get("face"), "65")

        # 3. Greek ν in hv uses Times New Roman italic and survives RSC style_apply
        u_br2 = _mech_unit("[Br:1][Br:2]", "Br2")
        u_br = _mech_unit("[Br:1]", "Br•")
        hv_scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u_br2]),
                MechStageSpec(id="p1", kind="species", units=[u_br, _mech_unit("[Br:2]", "Br•")]),
            ],
            arrows=[MechArrowSpec(from_stage="s1", to_stage="p1", reagents_above=["hv"])],
        )
        res_hv = plan_mechanism_layout(hv_scheme)
        hv_root = ET.fromstring(res_hv.cdxml)
        font_map = {f.get("id"): f.get("name") for f in hv_root.findall("./fonttable/font")}
        self.assertEqual(font_map.get(str(GREEK_FONT_ID)), "Times New Roman")
        hv_t = next(t for t in hv_root.iter("t") if "".join(t.itertext()).strip() == "h\u03bd")
        hv_runs = hv_t.findall("s")
        self.assertEqual(len(hv_runs), 1)
        self.assertEqual((hv_runs[0].text, hv_runs[0].get("font"), hv_runs[0].get("face")), ("h\u03bd", str(GREEK_FONT_ID), "2"))

        styled_hv = apply_style_to_cdxml(res_hv.cdxml, "RSC", scope="all")
        shv_root = ET.fromstring(styled_hv.cdxml)
        s_fonts = {f.get("id"): f.get("name") for f in shv_root.findall("./fonttable/font")}
        shv_t = next(t for t in shv_root.iter("t") if "".join(t.itertext()).strip() == "h\u03bd")
        nu_s = next(s for s in shv_t.findall("s") if "\u03bd" in (s.text or ""))
        self.assertEqual(s_fonts.get(nu_s.get("font")), "Times New Roman")
        self.assertEqual(int(nu_s.get("face") or "0") & 2, 2)
        self.assertEqual(lint_cdxml(styled_hv.cdxml, scope="all").error_count, 0)

        # 4. SYSTEM rule 17 enforces consistent stage label language
        self.assertIn("过渡态", agent.SYSTEM)
        self.assertIn("中英混排", agent.SYSTEM)


if __name__ == "__main__":
    unittest.main()

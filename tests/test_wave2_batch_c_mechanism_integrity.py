"""Batch C Regression Suite: SN2 & SN1/E1 Mechanism Chemical Integrity Guards,
Walden Inversion, TS Radical/Curved-Arrow Blockers, Auto-Conserved Bracket Charge,
Dot-SMILES '+' Splitting, Tighter Curved-Arrow Anchors, and Global H3O+ Direction Lock.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml, write_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.labels import isolated_atom_formula
from chemchat.layout import arrange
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
from chemchat.prepare import Unit
from chemchat.runner import Runner
from chemchat.selfcheck import cdxml_to_molblocks, compare
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.styles import get_style
from fakecom import FakeApp
from helpers import make_fake_port

try:
    from tests import golden_auditor as ga
    from tests import test_golden_benchmark as gb
except ImportError:
    import golden_auditor as ga  # type: ignore[no-redef]
    import test_golden_benchmark as gb  # type: ignore[no-redef]

ALL_FIVE_JOURNALS: tuple[str, ...] = (
    "ACS 1996",
    "RSC",
    "Wiley",
    "Nature",
    "Adv. Synth. Catal.",
)


def _u(smi: str, name: str = "", *, partial_bonds=None) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name)
    else:
        dep = depict(smi, name=name)
    return Unit(dep.mol2d, smiles=smi, source="batch_c_test", query=name)


def _assert_monochrome(tc: unittest.TestCase, xml: str, label: str = "") -> None:
    root = ga.parse_cdxml_root(xml)
    colored = [
        (el.tag, el.get("id"), el.get("color"))
        for el in root.iter()
        if el.tag in ("n", "b", "s", "t", "graphic", "arrow", "curve") and el.get("color") is not None
    ]
    tc.assertEqual(colored, [], f"Expected monochrome black & white {label}, found colors: {colored}")


class TestFix1ClosedShellTSNoPhantomRadicalsAndNucleophileHGuard(unittest.TestCase):
    def test_depict_mechanism_smiles_suppresses_phantom_radicals_on_partial_bonds(self):
        for bad_ts_smi in ("[O-:1].[CH3:2].[Br:3]", "[OH:1].[CH3:2].[Br:3]", "[OH:1].[CH3:2][Br:3]"):
            dep = depict_mechanism_smiles(
                bad_ts_smi,
                partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                name="TS",
            )
            rads = [(a.symbol, a.atom_map, a.radical) for a in dep.mol2d.atoms if a.radical > 0]
            self.assertEqual(rads, [], f"Phantom radical on {bad_ts_smi}: {rads}")

            sc = MechanismScheme(
                stages=[
                    MechStageSpec("r", "species", [_u("[OH-:1]"), _u("[CH3:2][Br:3]")]),
                    MechStageSpec(
                        "ts",
                        "ts",
                        [Unit(dep.mol2d, smiles=bad_ts_smi, source="test", query="TS")],
                        annotations=[
                            MechAnnotationSpec("delta_minus", 1),
                            MechAnnotationSpec("delta_plus", 2),
                            MechAnnotationSpec("delta_minus", 3),
                        ],
                    ),
                    MechStageSpec("p", "species", [_u("[CH3:2][OH:1]"), _u("[Br-:3]")]),
                ],
                arrows=[MechArrowSpec("r", "ts"), MechArrowSpec("ts", "p")],
            )
            cdxml = plan_mechanism_layout(sc, style="ACS 1996").cdxml
            root = ga.parse_cdxml_root(cdxml)
            self.assertEqual([n for n in root.iter("n") if n.get("Radical")], [], bad_ts_smi)
            self.assertEqual(
                [g for g in root.iter("graphic") if g.get("SymbolType") == "Electron"],
                [],
                bad_ts_smi,
            )

    def test_collect_atom_overlays_defensively_suppresses_injected_radical_on_closed_shell_ts(self):
        u_ts = _u("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])
        # Simulate external caller injecting phantom radical=1 on partial-bond O and Br
        for a in u_ts.mol.atoms:
            if a.z in (8, 35):
                a.radical = 1
        sc = MechanismScheme(
            stages=[
                MechStageSpec("r", "species", [_u("[OH-:1]"), _u("[CH3:2][Br:3]")]),
                MechStageSpec("ts", "ts", [u_ts], bracket_charge="-"),
                MechStageSpec("p", "species", [_u("[CH3:2][OH:1]"), _u("[Br-:3]")]),
            ],
            arrows=[MechArrowSpec("r", "ts"), MechArrowSpec("ts", "p")],
        )
        cdxml = plan_mechanism_layout(sc, style="ACS 1996").cdxml
        root = ga.parse_cdxml_root(cdxml)
        self.assertEqual([n for n in root.iter("n") if n.get("Radical")], [])
        self.assertEqual([g for g in root.iter("graphic") if g.get("SymbolType") == "Electron"], [])

    def test_agent_guard_rejects_missing_h_nucleophile_and_neutral_unbonded_br_in_sn2_ts(self):
        bad_missing_h = {
            "stages": [
                {
                    "id": "s1",
                    "kind": "species",
                    "species": [
                        {"name": "OH-", "smiles": "[OH-:1]"},
                        {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"},
                    ],
                },
                {
                    "id": "ts1",
                    "kind": "ts",
                    "bracket_charge": "-",
                    "species": [{"name": "TS", "smiles": "[O-:1].[CH3:2][Br:3]"}],
                    "partial_bonds": [
                        {"a_map": 1, "b_map": 2, "kind": "forming"},
                        {"a_map": 2, "b_map": 3, "kind": "breaking"},
                    ],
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
        }
        errs_h = agent._find_tool_validation_errors("draw_mechanism", bad_missing_h)
        self.assertTrue(any("丢失了 H 原子" in e for e in errs_h), errs_h)

        bad_neutral_br = {
            "stages": [
                {
                    "id": "s1",
                    "kind": "species",
                    "species": [
                        {"name": "OH-", "smiles": "[OH-:1]"},
                        {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"},
                    ],
                },
                {
                    "id": "ts1",
                    "kind": "ts",
                    "bracket_charge": "-",
                    "species": [{"name": "TS", "smiles": "[OH-:1].[CH3:2].[Br:3]"}],
                    "partial_bonds": [
                        {"a_map": 1, "b_map": 2, "kind": "forming"},
                        {"a_map": 2, "b_map": 3, "kind": "breaking"},
                    ],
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
        }
        errs_br = agent._find_tool_validation_errors("draw_mechanism", bad_neutral_br)
        self.assertTrue(any("虚假自由基" in e and "[OH-:1].[CH3:2][Br:3]" in e for e in errs_br), errs_br)

        # Good SN2 TS passes cleanly
        good_sn2 = json.loads(json.dumps(bad_missing_h))
        good_sn2["stages"][1]["species"][0]["smiles"] = "[OH-:1].[CH3:2][Br:3]"
        self.assertEqual(agent._find_tool_validation_errors("draw_mechanism", good_sn2), [])


class TestFix2TSBracketChargeAutoConservation(unittest.TestCase):
    def test_gf05_empty_bracket_charge_auto_emits_minus_even_with_delta_annotations(self):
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
                    bracket_charge="",  # intentionally omitted!
                    annotations=[
                        MechAnnotationSpec("delta_minus", 1),
                        MechAnnotationSpec("delta_plus", 2),
                        MechAnnotationSpec("delta_minus", 3),
                    ],
                ),
                MechStageSpec("s2", "species", [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")]),
            ],
            arrows=[MechArrowSpec("s1", "ts", reagents_above=["H2O"]), MechArrowSpec("ts", "s2")],
            layout="linear",
        )
        cdxml = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml
        root = ga.parse_cdxml_root(cdxml)

        ts_marks = [
            "".join(t.itertext()).strip()
            for t in root.iter("t")
            if any(ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
        ]
        bchgs = [
            "".join(t.itertext()).strip()
            for t in root.iter("t")
            if any(ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(ts_marks, ["\u2021"])
        self.assertEqual(bchgs, ["\u2212"])

        self.assertTrue(ga.audit_bracket_arrow_symmetry(cdxml, max_ratio=1.35).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0).passed)
        self.assertEqual(ga.audit_page_and_bounds(cdxml, max_width_pt=504.0).width_pages, 1)
        self.assertEqual(lint_cdxml(cdxml).issues, [])

    def test_neutral_ts_atoms_infer_conserved_charge_from_connected_stages(self):
        # 1. SN2 with neutral TS atoms -> infers '−' from HO- + CH3Br
        sc_neg = MechanismScheme(
            stages=[
                MechStageSpec("r", "species", [_u("[OH-:1]"), _u("[CH3:2][Br:3]")]),
                MechStageSpec(
                    "ts",
                    "ts",
                    [_u("[OH:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])],
                    bracket_charge="",
                    annotations=[MechAnnotationSpec("delta_minus", 1), MechAnnotationSpec("delta_minus", 3)],
                ),
                MechStageSpec("p", "species", [_u("[CH3:2][OH:1]"), _u("[Br-:3]")]),
            ],
            arrows=[MechArrowSpec("r", "ts"), MechArrowSpec("ts", "p")],
        )
        root_neg = ga.parse_cdxml_root(plan_mechanism_layout(sc_neg, style="ACS 1996").cdxml)
        bchg_neg = [
            "".join(t.itertext()).strip()
            for t in root_neg.iter("t")
            if any(ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(bchg_neg, ["\u2212"])

        # 2. SN1 water capture TS2 with neutral TS atoms -> infers '+' from t-Bu+ (+1) + H2O -> TS2 -> t-BuOH2+ (+1)
        sc_pos = MechanismScheme(
            stages=[
                MechStageSpec("cat", "species", [_u("C[C+:1](C)C")]),
                MechStageSpec(
                    "ts2",
                    "ts",
                    [_u("C[C:1](C)C.[OH2:2]", "TS2", partial_bonds=[(1, 2, "forming")])],
                    bracket_charge="",
                    annotations=[MechAnnotationSpec("delta_plus", 1), MechAnnotationSpec("delta_plus", 2)],
                ),
                MechStageSpec("ox", "species", [_u("CC(C)(C)[OH2+]")]),
            ],
            arrows=[
                MechArrowSpec("cat", "ts2", reagents_above=["H2O"]),
                MechArrowSpec("ts2", "ox"),
            ],
        )
        root_pos = ga.parse_cdxml_root(plan_mechanism_layout(sc_pos, style="ACS 1996").cdxml)
        bchg_pos = [
            "".join(t.itertext()).strip()
            for t in root_pos.iter("t")
            if any(ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(bchg_pos, ["+"])


class TestFix3ForbidCurvedArrowsInTSThreeLayers(unittest.TestCase):
    def test_layer1_agent_rejects_curved_arrows_inside_ts_and_self_repairs(self):
        bad_args = {
            "stages": [
                {
                    "id": "s1",
                    "kind": "species",
                    "species": [{"name": "OH-", "smiles": "[OH-:1]"}, {"name": "CH3Br", "smiles": "[CH3:2][Br:3]"}],
                },
                {
                    "id": "ts1",
                    "kind": "ts",
                    "bracket_charge": "-",
                    "species": [{"name": "TS", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                    "partial_bonds": [{"a_map": 1, "b_map": 2, "kind": "forming"}, {"a_map": 2, "b_map": 3, "kind": "breaking"}],
                    "curved_arrows": [{"from": {"atom_map": 1}, "to": {"atom_map": 2}, "electrons": 2}],
                },
                {
                    "id": "s2",
                    "kind": "species",
                    "species": [{"name": "CH3OH", "smiles": "[CH3:2][OH:1]"}, {"name": "Br-", "smiles": "[Br-:3]"}],
                },
            ],
        }
        errs = agent._find_tool_validation_errors("draw_mechanism", bad_args)
        self.assertTrue(any("方括号内严禁绘制弯箭头" in e and "ts1" in e for e in errs), errs)

        good_args = json.loads(json.dumps(bad_args))
        good_args["stages"][0]["curved_arrows"] = good_args["stages"][1].pop("curved_arrows")
        self.assertEqual(agent._find_tool_validation_errors("draw_mechanism", good_args), [])

        # End-to-end agent.plan 2-round LLM self-repair
        seq = [
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "draw_mechanism", "arguments": json.dumps(bad_args, ensure_ascii=False)},
                        }],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "content": "已修正",
                        "tool_calls": [{
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "draw_mechanism", "arguments": json.dumps(good_args, ensure_ascii=False)},
                        }],
                    }
                }]
            },
        ]
        seen = []
        res = agent.plan(
            "画 SN2 机理",
            api_key="",
            api_base="http://127.0.0.1:11434/v1",
            confidential=True,
            chat_fn=lambda msgs, k, m, tls: (seen.append(list(msgs)), seq.pop(0))[1],
        )
        self.assertEqual(len(seen), 2)
        self.assertIn("方括号内严禁绘制弯箭头", seen[1][-1]["content"])
        self.assertIsNotNone(res["plan"])
        self.assertEqual(res["plan"]["action"], "draw_mechanism")

    def test_layer2_mechanism_engine_never_emits_curved_arrows_in_ts_stage(self):
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "ts1",
                    "ts",
                    [_u("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])],
                    bracket_charge="-",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                            MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                            electrons=2,
                        )
                    ],
                )
            ]
        )
        cdxml = plan_mechanism_layout(sc, style="ACS 1996").cdxml
        root = ga.parse_cdxml_root(cdxml)
        curved = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(curved, [], "mechanism.py must defensively drop curved_arrows on kind='ts'")

    def test_layer3_linter_mech06_flags_curved_arrow_in_ts_bracket_but_allows_resonance(self):
        # 1. Positive control: GF-04b enolate resonance has curved arrows inside resonance_bracket -> ZERO MECH-06
        res_xml = gb._make_gf04_resonance_cdxml()
        res_rep = lint_cdxml(res_xml, rules=["mech_cycle"])
        self.assertFalse(any(i.rule_id == "MECH-06" for i in res_rep.issues), res_rep.issues)

        # 2. Seen-red mutation: inject a curved_arrow inside GF-05's ts_bracket -> MECH-06 error
        gf05_xml = gb._make_gf05_cdxml()
        hdr, body = extract_xml_header(gf05_xml)
        root = ET.fromstring(body)
        ts_brk = next(
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Bracket"
            and any(ot.get("Value") == "ts_bracket" for ot in g.findall("objecttag"))
        )
        x0, y0, x1, y1 = [float(v) for v in ts_brk.get("BoundingBox").split()[:4]]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        grp = root.find(".//group")
        bad_ar = ET.SubElement(
            grp,
            "arrow",
            {
                "id": "99901",
                "Tail3D": f"{cx - 8.0:.2f} {cy - 4.0:.2f} 0",
                "Head3D": f"{cx + 8.0:.2f} {cy - 4.0:.2f} 0",
                "Center3D": f"{cx:.2f} {cy + 4.0:.2f} 0",
                "MajorAxisEnd3D": f"{cx + 11.31:.2f} {cy + 4.0:.2f} 0",
                "MinorAxisEnd3D": f"{cx:.2f} {cy + 15.31:.2f} 0",
                "AngularSize": "-90",
                "ArrowheadHead": "Full",
                "FillType": "None",
            },
        )
        ET.SubElement(
            bad_ar,
            "objecttag",
            {"id": "99902", "TagType": "String", "Visible": "no", "Persistent": "yes", "Name": MECH_TAG_NAME, "Value": "curved_arrow:2e:Full"},
        )
        mut_xml = hdr + ET.tostring(root, encoding="unicode")
        rep = lint_cdxml(mut_xml, rules=["mech_cycle"])
        m06 = [i for i in rep.issues if i.rule_id == "MECH-06"]
        self.assertEqual(len(m06), 1, rep.issues)
        self.assertEqual(m06[0].code, "curved_arrow_in_ts_bracket")
        self.assertEqual(m06[0].severity, "error")
        self.assertFalse(m06[0].fixable)


class TestFix4StepLevelMassAndChargeConservationGuard(unittest.TestCase):
    def test_catches_missing_bromide_and_unaccounted_proton_drop_while_passing_valid_mechanisms(self):
        # 1. Missing - Br- on t-BuBr -> t-Bu+
        missing_br = {
            "stages": [
                {"id": "s0", "kind": "species", "species": [{"name": "t-BuBr", "smiles": "CC(C)(C)Br"}]},
                {"id": "cat", "kind": "species", "species": [{"name": "t-Bu+", "smiles": "C[C+](C)C"}]},
            ],
            "arrows": [{"from_stage": "s0", "to_stage": "cat", "conditions_below": ["慢 (RDS)"]}],
        }
        errs_br = agent._find_tool_validation_errors("draw_mechanism", missing_br)
        self.assertTrue(any("缺少离去基团 Br⁻" in e for e in errs_br), errs_br)

        # 2. Missing - H+ / H3O+ on TS2(+1) -> neutral t-BuOH AND t-BuOH2+ -> t-BuOH
        missing_h_from_ts2 = {
            "stages": [
                {"id": "cat", "kind": "species", "species": [{"name": "t-Bu+", "smiles": "C[C+:1](C)C"}]},
                {
                    "id": "ts2",
                    "kind": "ts",
                    "bracket_charge": "+",
                    "species": [{"name": "TS2", "smiles": "C[C+:1](C)C.[OH2:2]"}],
                    "partial_bonds": [{"a_map": 1, "b_map": 2, "kind": "forming"}],
                },
                {"id": "p_sn1", "kind": "species", "species": [{"name": "t-BuOH", "smiles": "CC(C)(C)O"}]},
            ],
            "arrows": [
                {"from_stage": "cat", "to_stage": "ts2", "reagents_above": ["H2O"]},
                {"from_stage": "ts2", "to_stage": "p_sn1"},
            ],
        }
        errs_h1 = agent._find_tool_validation_errors("draw_mechanism", missing_h_from_ts2)
        self.assertTrue(any("电荷/质子不守恒" in e for e in errs_h1), errs_h1)

        missing_h_from_ox = {
            "stages": [
                {"id": "ox", "kind": "species", "species": [{"name": "t-BuOH2+", "smiles": "CC(C)(C)[OH2+]"}]},
                {"id": "p_sn1", "kind": "species", "species": [{"name": "t-BuOH", "smiles": "CC(C)(C)O"}]},
            ],
            "arrows": [{"from_stage": "ox", "to_stage": "p_sn1", "reagents_above": ["H2O"]}],
        }
        errs_h2 = agent._find_tool_validation_errors("draw_mechanism", missing_h_from_ox)
        self.assertTrue(any("电荷/质子不守恒" in e for e in errs_h2), errs_h2)

        # 3. Valid complete SN1/E1 passes cleanly (both '- H+' arrow notation and explicit '[OH3+]' product)
        valid_sn1_e1 = {
            "stages": [
                {"id": "s0", "kind": "species", "species": [{"name": "t-BuBr", "smiles": "CC(C)(C)Br"}]},
                {"id": "cat", "kind": "species", "species": [{"name": "t-Bu+", "smiles": "C[C+](C)C"}]},
                {"id": "ox", "kind": "species", "species": [{"name": "t-BuOH2+", "smiles": "CC(C)(C)[OH2+]"}]},
                {
                    "id": "p_sn1",
                    "kind": "species",
                    "species": [{"name": "t-BuOH", "smiles": "CC(C)(C)O"}, {"name": "H3O+", "smiles": "[OH3+]"}],
                },
                {"id": "p_e1", "kind": "species", "species": [{"name": "isobutene", "smiles": "CC(=C)C"}]},
            ],
            "arrows": [
                {"from_stage": "s0", "to_stage": "cat", "reagents_above": ["- Br-"], "conditions_below": ["慢"]},
                {"from_stage": "cat", "to_stage": "ox", "reagents_above": ["H2O"], "branch": "upper"},
                {"from_stage": "ox", "to_stage": "p_sn1", "reagents_above": ["H2O"], "branch": "upper"},
                {"from_stage": "cat", "to_stage": "p_e1", "reagents_above": ["- H+"], "branch": "lower"},
            ],
            "layout": "branched",
        }
        self.assertEqual(agent._find_tool_validation_errors("draw_mechanism", valid_sn1_e1), [])

        # 4. Homolysis mass conservation: Br2 --(hν)--> Br• (single radical) is rejected; Br2 -> Br• + Br• passes cleanly
        unbalanced_homolysis = {
            "stages": [
                {
                    "id": "br2",
                    "kind": "species",
                    "species": [{"name": "Br2", "smiles": "[Br:1][Br:2]"}],
                    "curved_arrows": [
                        {"from": {"bond_maps": [1, 2]}, "to": {"atom_map": 1}, "electrons": 1},
                        {"from": {"bond_maps": [1, 2]}, "to": {"atom_map": 2}, "electrons": 1},
                    ],
                },
                {"id": "rad", "kind": "species", "species": [{"name": "Br.", "smiles": "[Br]"}]},
            ],
            "arrows": [{"from_stage": "br2", "to_stage": "rad", "reagents_above": ["hν"]}],
        }
        errs_hom = agent._find_tool_validation_errors("draw_mechanism", unbalanced_homolysis)
        self.assertTrue(any("质量不守恒" in e for e in errs_hom), errs_hom)

        valid_homolysis = {
            "stages": [
                unbalanced_homolysis["stages"][0],
                {
                    "id": "rad",
                    "kind": "species",
                    "species": [{"name": "Br.", "smiles": "[Br]"}, {"name": "Br.", "smiles": "[Br]"}],
                },
            ],
            "arrows": [{"from_stage": "br2", "to_stage": "rad", "reagents_above": ["hν"]}],
        }
        self.assertEqual(agent._find_tool_validation_errors("draw_mechanism", valid_homolysis), [])


class TestFix5DotSmilesPlusSplitAndPreservedFields(unittest.TestCase):
    def test_runner_splits_dot_smiles_with_exact_plus_signs_and_preserves_curved_arrows(self):
        app = FakeApp()
        plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "r1",
                        "kind": "species",
                        "species": [{"name": "Reactants", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                        "curved_arrows": [
                            {"from": {"atom_map": 1, "species_index": 0}, "to": {"atom_map": 2, "species_index": 0}, "electrons": 2},
                            {"from": {"bond_maps": [2, 3], "species_index": 0}, "to": {"atom_map": 3, "species_index": 0}, "electrons": 2},
                        ],
                    },
                    {
                        "id": "p1",
                        "kind": "species",
                        "species": [{"name": "Methanol and bromide", "smiles": "CO.[Br-]"}],
                    },
                    {
                        "id": "p2",
                        "kind": "species",
                        "species": [{"name": "Acid byproducts", "smiles": "[OH3+].[Br-]"}],
                    },
                ],
                "arrows": [
                    {"from_stage": "r1", "to_stage": "p1"},
                    {"from_stage": "p1", "to_stage": "p2"},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan},
            )
            res = runner.run("测试点号拆分与弯箭头保留", "")
            self.assertTrue(res.ok, res.summary)

        xml = app.docs[0]._export()
        root = ga.parse_cdxml_root(xml)
        # 3 stages × 2 split species = 6 fragments, 3 '+' separators (N - 1 per stage)
        self.assertEqual(len(list(root.iter("fragment"))), 6)
        plus_signs = [t for t in root.iter("t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(len(plus_signs), 3, ["".join(t.itertext()) for t in root.iter("t")])
        # Curved arrows preserved across dot-SMILES split!
        curved = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(curved), 2, "curved_arrows must NOT be lost when splitting dot-SMILES")
        # [OH3+] split product renders H3O (never OH3)
        all_t_texts = ["".join(t.itertext()).strip() for t in root.iter("t")]
        self.assertIn("H3O", all_t_texts)
        self.assertNotIn("OH3", all_t_texts)


class TestFix6SN2WaldenInversionTBPProportionsAndSchemaBudget(unittest.TestCase):
    def test_gf05_walden_backside_inversion_renders_ho_ch3_plus_br_and_clean_tbp_angles(self):
        # 2D 简写 Walden 翻转模式（expand_walden_3d=False）：产物 HO—CH3（O 在左，C 在右带左对齐 CH3）
        cdxml = gb._make_gf05_cdxml(expand_walden_3d=False)
        root = ga.parse_cdxml_root(cdxml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 5)

        # Product CH3OH (frag 3) must have O on the LEFT (x_O < x_C) and C on the RIGHT with Left-aligned 'CH3'
        prod_frag = frags[3]
        o_node = next(n for n in prod_frag.findall("n") if n.get("Element") == "8")
        c_node = next(n for n in prod_frag.findall("n") if (n.get("Element") or "6") == "6")
        ox = float(o_node.get("p").split()[0])
        cx = float(c_node.get("p").split()[0])
        self.assertLess(ox, cx - 10.0, f"Expected Walden-inverted HO—CH3 (x_O < x_C), got O={ox}, C={cx}")
        c_t = c_node.find("t")
        self.assertIsNotNone(c_t)
        self.assertEqual("".join(c_t.itertext()), "CH3")
        self.assertEqual(c_t.get("LabelAlignment"), "Left")
        self.assertEqual(c_t.get("Justification"), "Left")

        # TBP TS equatorial C-H angles: top -90°, wedge +122°, hash +58°
        ts_frag = frags[2]
        ts_c = next(n for n in ts_frag.findall("n") if (n.get("Element") or "6") == "6")
        tcx, tcy = [float(v) for v in ts_c.get("p").split()[:2]]
        h_angles = sorted(
            round(
                math.degrees(
                    math.atan2(
                        float(n.get("p").split()[1]) - tcy,
                        float(n.get("p").split()[0]) - tcx,
                    )
                ),
                1,
            )
            for n in ts_frag.findall("n")
            if n.get("Element") == "1"
        )
        self.assertEqual(len(h_angles), 3)
        self.assertAlmostEqual(h_angles[0], -90.0, delta=1.5)
        self.assertAlmostEqual(h_angles[1], 58.0, delta=1.5)
        self.assertAlmostEqual(h_angles[2], 122.0, delta=1.5)

        # Quality audits: visible bonds >= 10.0, bracket sym <= 1.35, WidthPages=1, 0 overlaps, 0 lint, monochrome
        for label, xml_cand in (("GF-05 condensed Walden", cdxml), ("GF-05 3D Walden", gb._make_gf05_cdxml())):
            self.assertTrue(ga.audit_visible_bond_lengths(xml_cand, min_visible_pt=10.0).passed, label)
            self.assertTrue(ga.audit_bracket_arrow_symmetry(xml_cand, max_ratio=1.35).passed, label)
            pb = ga.audit_page_and_bounds(xml_cand, max_width_pt=504.0, min_left_pt=36.0)
            self.assertTrue(pb.passed, (label, pb))
            self.assertEqual(pb.width_pages, 1, label)
            self.assertTrue(ga.audit_pairwise_text_overlaps(xml_cand, min_area_pt2=0.0).passed, label)
            self.assertEqual(lint_cdxml(xml_cand).issues, [], label)
            _assert_monochrome(self, xml_cand, label)

    def test_curved_arrow_pad_ratios_and_agent_system_budget(self):
        acs = get_style("ACS 1996")
        self.assertAlmostEqual(acs.ratio("curved_arrow_tail_pad_bl"), 0.14, places=3)
        self.assertAlmostEqual(acs.ratio("curved_arrow_head_pad_bl"), 0.17, places=3)

        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.SYSTEM), 6000)
        self.assertIn("严禁绘制 curved_arrows", agent.SYSTEM)
        self.assertIn("省略「反应物」「过渡态」「产物」", agent.SYSTEM)
        full_chars = len(agent.SYSTEM) + len(json.dumps(agent._tools_openai(compact=False), ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(agent._tools_openai(compact=True), ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


class TestFix7HydroniumH3OPlusDirectionLock(unittest.TestCase):
    def test_isolated_atom_formula_helper_all_common_species(self):
        self.assertEqual(isolated_atom_formula(8, "O", 3), "H3O")
        self.assertEqual(isolated_atom_formula(8, "O", 2), "H2O")
        self.assertEqual(isolated_atom_formula(8, "O", 1), "HO")
        self.assertEqual(isolated_atom_formula(17, "Cl", 1), "HCl")
        self.assertEqual(isolated_atom_formula(35, "Br", 1), "HBr")
        self.assertEqual(isolated_atom_formula(16, "S", 2), "H2S")
        self.assertEqual(isolated_atom_formula(7, "N", 4), "NH4")
        self.assertEqual(isolated_atom_formula(7, "N", 3), "NH3")
        self.assertEqual(isolated_atom_formula(6, "C", 4), "CH4")

    def test_h3o_plus_locks_h_first_with_native_plus_in_mechanism_and_write_cdxml(self):
        dep_h3o = depict("[OH3+]", name="Hydronium")

        # 1. write_cdxml / build_cdxml (standalone draw path)
        for label, xml in (
            ("write_cdxml", write_cdxml(arrange([dep_h3o.mol2d]), native_labels=True, style="ACS 1996")),
            ("build_cdxml", build_cdxml([dep_h3o.mol2d], style="ACS 1996")[0]),
        ):
            with self.subTest(path=label):
                root = ga.parse_cdxml_root(xml)
                o_node = next(n for n in root.iter("n") if n.get("Element") == "8")
                self.assertEqual(o_node.get("Charge"), "1")
                self.assertEqual(o_node.get("NumHydrogens"), "3")
                self.assertEqual(o_node.get("IgnoreWarnings"), "yes")
                t_el = o_node.find("t")
                self.assertIsNotNone(t_el)
                self.assertEqual("".join(t_el.itertext()), "H3O")
                self.assertNotIn("OH3", xml)
                self.assertEqual(t_el.get("Justification"), "Left")
                self.assertEqual(t_el.get("LabelJustification"), "Left")
                self.assertEqual(t_el.get("LabelAlignment"), "Left")
                plus_gs = [g for g in root.iter("graphic") if g.get("SymbolType") == "Plus"]
                self.assertEqual(len(plus_gs), 1)
                self.assertEqual(plus_gs[0].find("represent").get("object"), o_node.get("id"))
                self.assertEqual(lint_cdxml(xml).issues, [])
                mbs = cdxml_to_molblocks(xml)
                self.assertEqual(compare("[OH3+]", mbs[0])["status"], "ok")
                _assert_monochrome(self, xml, label)

        # 2. SN1/E1 branched mechanism with H3O+ products across all 5 journals
        sc = MechanismScheme(
            stages=[
                MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "t-BuBr")]),
                MechStageSpec("cat", "species", [_u("C[C+](C)C", "t-Bu+")]),
                MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "t-BuOH"), _u("[OH3+]", "H3O+")]),
                MechStageSpec("p_e1", "species", [_u("CC(=C)C", "Isobutene"), _u("[OH3+]", "H3O+")]),
            ],
            arrows=[
                MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["慢"]),
                MechArrowSpec("cat", "p_sn1", reagents_above=["2 H2O"], conditions_below=["SN1"], branch="upper"),
                MechArrowSpec("cat", "p_e1", reagents_above=["H2O"], conditions_below=["E1"], branch="lower"),
            ],
            layout="branched",
        )
        mech_xml = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml
        m_root = ga.parse_cdxml_root(mech_xml)
        h3o_nodes = [n for n in m_root.iter("n") if n.get("Element") == "8" and n.get("Charge") == "1" and n.get("NumHydrogens") == "3"]
        self.assertEqual(len(h3o_nodes), 2)
        for hn in h3o_nodes:
            t_el = hn.find("t")
            self.assertIsNotNone(t_el)
            self.assertEqual("".join(t_el.itertext()), "H3O")
            self.assertEqual(t_el.get("Justification"), "Left")
            self.assertEqual(t_el.get("LabelJustification"), "Left")
            self.assertEqual(t_el.get("LabelAlignment"), "Left")
            self.assertEqual(hn.get("IgnoreWarnings"), "yes")
        self.assertNotIn("OH3", mech_xml)
        self.assertEqual(lint_cdxml(mech_xml).issues, [])
        self.assertTrue(ga.audit_pairwise_text_overlaps(mech_xml, min_area_pt2=0.0).passed)
        _assert_monochrome(self, mech_xml, "SN1/E1 H3O+")

        for journal in ALL_FIVE_JOURNALS:
            styled = apply_style_to_cdxml(mech_xml, journal).cdxml
            self.assertNotIn("OH3", styled, journal)
            self.assertIn("H3O", styled, journal)
            self.assertEqual(
                [i for i in lint_cdxml(styled).issues if i.severity == "error"],
                [],
                journal,
            )


if __name__ == "__main__":
    unittest.main()

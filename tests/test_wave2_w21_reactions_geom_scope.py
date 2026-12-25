"""Wave 2.1 (W2.1) comprehensive verification suite:

1. GF-01 Salicylic acid -> Aspirin -> Acyl chloride -> Amide MCS lock (Δθ_MCS <= 2.0°),
   6-membered aromatic ring vertical edges (90° ± 1°), native <scheme><step> emission,
   zero self-references, and scheme hygiene.
2. Single-step Runner._run_reaction shared RefPool MCS alignment.
3. Acyclic degree-4 quaternary carbon protection (min_angle >= 85.0°) + chiral CIP preservation.
4. Multi-char visible bond length protection (>= 10.0 pt @ ACS) for Br—Br, H3C—Br, H3C—OH,
   Cl—Cl, HO—OH, F—F, I—I + H3C left-facing alignment + true Unicode minus (\\u2212).
5. Reaction '+' font size == FS & optical vertical centering, 'failed' (NoGo="Cross") arrow,
   and structures_above / structures_below 2D reagent rendering (zero overlap, synced order,
   <scheme> references, IR/Runner/Agent wiring).
6. Substrate scope (4, 3) column preference, optional header_reaction rendering, and restrained
   monochrome semantic highlighting (<= 15% budget, default off).
7. Cross-module compatibility: apply_style_to_cdxml across 5 journals (ACS/RSC/Wiley/Nature/ASC),
   lint_cdxml (0 errors), and Undo/Redo atomicity via PanelController + FakeApp.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, make_fake_port
from tests import conftest as test_conftest
from tests import golden_auditor as ga
from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import (
    align_mol2d_to_reference,
    cip_labels,
    depict,
    depict_mechanism_smiles,
    expand_starved_labeled_bonds,
)
from chemchat.ir import ReactionStepIR, SpeciesIR, SubstrateScopeIR, normalize_arrow_type
from chemchat.linter import lint_cdxml
from chemchat.prepare import Unit, _rendered_centers, prepare_units
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionScheme,
    ReactionStepSpec,
    plan_reaction_layout,
    reaction_drawn_units,
)
from chemchat.runner import Runner
from chemchat.scope import (
    build_scope_cdxml,
    generate_scope_units,
)
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.styles import get_style
from chemchat.ui.controller import PanelController


def _unit_smi(smi: str, name: str = "", bond_length: float = 14.4) -> Unit:
    dep = depict(smi, name=name, bond_length=bond_length)
    return Unit(mol=dep.mol2d, smiles=smi, source="test", query=name or smi)


def _six_ring_vertical_edge_deviation_deg(frag: ET.Element) -> list[float]:
    """Return minimal angular deviation from 90° (vertical) for every 6-membered ring in a CDXML fragment."""
    nodes = {}
    for n in frag.findall("n"):
        nid = n.get("id")
        p = n.get("p")
        if nid and p:
            parts = p.split()
            nodes[nid] = (float(parts[0]), float(parts[1]))
    adj: dict[str, set[str]] = {nid: set() for nid in nodes}
    for b in frag.findall("b"):
        a, c = b.get("B"), b.get("E")
        if a in adj and c in adj:
            adj[a].add(c)
            adj[c].add(a)

    # Find unique 6-cycles
    cycles: set[tuple[str, ...]] = set()
    for start in nodes:
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            cur, path = stack.pop()
            if len(path) == 6:
                if start in adj[cur]:
                    canon = tuple(sorted(path))
                    if canon not in cycles:
                        cycles.add(canon)
                continue
            for nb in adj[cur]:
                if nb not in path:
                    stack.append((nb, path + [nb]))

    # Reconstruct edge angles for each 6-cycle
    deviations: list[float] = []
    for cyc in cycles:
        cyc_set = set(cyc)
        edge_angles = []
        for b in frag.findall("b"):
            a, c = b.get("B"), b.get("E")
            if a in cyc_set and c in cyc_set:
                x1, y1 = nodes[a]
                x2, y2 = nodes[c]
                ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
                edge_angles.append(ang)
        if edge_angles:
            deviations.append(min(abs(ang - 90.0) for ang in edge_angles))
    return deviations


def _wrap_single_mol_cdxml(
    smi: str,
    *,
    name: str = "",
    style: str = "acs",
    native_labels: bool = True,
    mech: bool = False,
) -> str:
    preset = get_style(style)
    dep = (
        depict_mechanism_smiles(smi, name=name, bond_length=preset.bond_length)
        if mech
        else depict(smi, name=name, bond_length=preset.bond_length)
    )
    xml, _ = build_cdxml([dep.mol2d], style=preset, native_labels=native_labels)
    return xml


class TestW21ReactionsGeomAndScope(unittest.TestCase):
    """Comprehensive Wave 2.1 regression and verification suite."""

    def setUp(self) -> None:
        self._dir_guard = test_conftest.RealDirLeakGuard().start()
        self._net_guard = test_conftest.OfflineSocketGuard().start()

    def tearDown(self) -> None:
        self._net_guard.stop()
        self._dir_guard.assert_clean()

    # ------------------------------------------------------------------ 1. GF-01 MCS & <scheme>
    def test_01_gf01_mcs_lock_pointy_top_and_native_scheme(self) -> None:
        u1 = _unit_smi("O=C(O)c1ccccc1O", "Salicylic acid")
        u2 = _unit_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")
        u3 = _unit_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")
        u4 = _unit_smi("CC(=O)Oc1ccccc1C(=O)NC", "Amide")

        pathway = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([u1], [u2], ["Ac2O"], ["H3PO4", "85 °C"], "86%", "single"),
                ReactionStepSpec([u2], [u3], ["SOCl2"], ["DCM", "reflux"], "92%", "equilibrium"),
                ReactionStepSpec([u3], [u4], ["MeNH2"], ["Et3N", "0 °C"], "95%", "single"),
            ]
        )
        _, cdxml, _ = plan_reaction_layout(pathway, page_w=540.0, style="acs")
        root = ga.parse_cdxml_root(cdxml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 4)

        # Every consecutive pair AND every pair vs anchor locks Δθ_MCS <= 2.0°
        for i in range(len(frags) - 1):
            mcs = ga.audit_mcs_orientation_delta(frags[i], frags[i + 1], max_delta_deg=2.0)
            self.assertTrue(mcs.passed, f"Step {i}->{i+1} MCS drift: {mcs}")
            self.assertLessEqual(mcs.delta_deg, 2.0)
        for i in range(1, len(frags)):
            mcs = ga.audit_mcs_orientation_delta(frags[0], frags[i], max_delta_deg=2.0)
            self.assertTrue(mcs.passed, f"Frag 0->{i} MCS drift: {mcs}")

        # All 6-membered aromatic rings are pointy-top (vertical edge 90° ± 1°)
        for idx, frag in enumerate(frags):
            devs = _six_ring_vertical_edge_deviation_deg(frag)
            self.assertTrue(devs, f"Fragment {idx} missing 6-membered ring")
            for dev in devs:
                self.assertLessEqual(dev, 1.0, f"Fragment {idx} ring not pointy-top: dev={dev:.2f}°")

        # Native <scheme><step .../></scheme> emitted as sibling of <group> inside <page>
        page = root.find("page")
        self.assertIsNotNone(page)
        direct_schemes = page.findall("scheme")
        self.assertEqual(len(direct_schemes), 1)
        steps = direct_schemes[0].findall("step")
        self.assertEqual(len(steps), 3)
        for st in steps:
            r_ids = set((st.get("ReactionStepReactants") or "").split())
            p_ids = set((st.get("ReactionStepProducts") or "").split())
            a_ids = set((st.get("ReactionStepArrows") or "").split())
            self.assertTrue(r_ids and p_ids and a_ids)
            self.assertEqual(r_ids & p_ids, set(), f"Self-reference in step: {st.attrib}")

        # Scheme hygiene & linter PASS
        sch = ga.audit_scheme_hygiene(cdxml)
        self.assertTrue(sch.passed, sch.violations)
        self.assertEqual(lint_cdxml(cdxml).error_count, 0)

    # ------------------------------------------------------------------ 2. Single-step shared RefPool
    def test_02_runner_single_step_shared_refpool_mcs_alignment(self) -> None:
        app = FakeApp()
        prep_calls: list[list[str]] = []

        def _tracking_prepare(compounds, opts=None):
            prep_calls.append([c.query or c.smiles for c in compounds])
            return prepare_units(compounds, opts)

        plan = {
            "action": "draw",
            "reaction": {
                "reactants": [{"name": "Salicylic acid", "smiles": "O=C(O)c1ccccc1O"}],
                "products": [{"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}],
                "reagents_above": ["Ac2O"],
                "conditions_below": ["H3PO4, 85 °C"],
                "yield_text": "86%",
                "arrow_type": "single",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            runner = Runner(
                {"out_dir": tmp, "use_pubchem": False},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan},
                prepare_fn=_tracking_prepare,
                checker=lambda u, x, n: [{"status": "ok"} for _ in u],
            )
            res = runner.run("Draw salicylic acid acetylation", "sk-test")
            self.assertTrue(res.ok, res.summary)
            # Single shared prepare_compounds call (one RefPool)
            self.assertEqual(len(prep_calls), 1, f"Expected single shared RefPool call, got {prep_calls}")
            self.assertEqual(len(prep_calls[0]), 2)

            exported = app.docs[0]._export()
            root = ga.parse_cdxml_root(exported)
            frags = list(root.iter("fragment"))
            self.assertEqual(len(frags), 2)
            mcs = ga.audit_mcs_orientation_delta(frags[0], frags[1], max_delta_deg=2.0)
            self.assertTrue(mcs.passed, f"Single-step shared RefPool MCS drift: {mcs}")

    # ------------------------------------------------------------------ 3. Quaternary carbon & CIP
    def test_03_quaternary_carbon_orthogonal_and_chiral_cip_preservation(self) -> None:
        for smi, nm in (
            ("CC(C)(C)Br", "tert-butyl bromide"),
            ("CC(C)(C)O", "tert-butyl alcohol"),
            ("CC(C)(C)C(=O)O", "pivalic acid"),
            ("CC(C)(C)c1ccccc1", "tert-butylbenzene"),
        ):
            with self.subTest(smiles=smi):
                cdxml = _wrap_single_mol_cdxml(smi, name=nm)
                rep = ga.audit_quaternary_carbon_min_angle(cdxml, min_angle_deg=85.0)
                self.assertTrue(rep.passed, f"{smi}: {rep}")
                self.assertIsNotNone(rep.min_observed_angle_deg)
                self.assertGreaterEqual(rep.min_observed_angle_deg or 0.0, 85.0)
                self.assertEqual(lint_cdxml(cdxml).error_count, 0)

        # Chiral tertiary & chiral acyclic quaternary CIP stereochemistry preserved
        for smi in ("CC[C@@H](C)Br", "CC[C@H](C)Br", "CCC[C@](C)(F)Cl", "CCC[C@@](C)(F)Cl"):
            with self.subTest(chiral=smi):
                exp = cip_labels(smi)
                self.assertTrue(exp)
                dep = depict(smi)
                got = "".join(sorted(c for _, c in _rendered_centers(dep.mol2d) if c in ("R", "S")))
                self.assertEqual(got, exp, f"CIP mismatch for {smi}: expected {exp}, got {got}")

    # ------------------------------------------------------------------ 4. Visible bond lengths & H3C & minus
    def test_04_visible_bond_lengths_left_h3c_and_unicode_minus(self) -> None:
        for smi in ("BrBr", "ClCl", "II", "FF", "OO", "CBr", "CO"):
            for native in (True, False):
                with self.subTest(smiles=smi, native_labels=native):
                    cdxml = _wrap_single_mol_cdxml(smi, native_labels=native)
                    vis = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
                    self.assertTrue(vis.passed, f"{smi} (native={native}): {vis}")
                    self.assertIsNotNone(vis.min_visible_pt)
                    self.assertGreaterEqual(vis.min_visible_pt or 0.0, 10.0)

        # H3C—Br and H3C—OH: carbon on left (x_C < x_X); ChemDraw 23.1.1 renders canonical "CH3" + LabelAlignment="Right" as "H₃C"
        for smi, hetero_z in (("CBr", "35"), ("CO", "8")):
            for native in (True, False):
                with self.subTest(left_h3c=smi, native=native):
                    cdxml = _wrap_single_mol_cdxml(smi, native_labels=native)
                    root = ga.parse_cdxml_root(cdxml)
                    nodes = list(root.iter("n"))
                    c_node = next(n for n in nodes if (n.get("Element") or "6") == "6")
                    x_node = next(n for n in nodes if n.get("Element") == hetero_z)
                    cx = float(c_node.get("p").split()[0])
                    xx = float(x_node.get("p").split()[0])
                    self.assertLess(cx, xx, f"{smi} carbon should be on the left of heteroatom")
                    t_el = c_node.find("t")
                    self.assertIsNotNone(t_el, f"{smi} carbon should carry explicit CH3 <t> with Right alignment")
                    txt = "".join(s.text or "" for s in t_el.findall("s"))
                    self.assertEqual(txt, "CH3")
                    self.assertEqual(t_el.get("Justification"), "Right")
                    self.assertEqual(t_el.get("LabelJustification"), "Right")
                    self.assertEqual(t_el.get("LabelAlignment"), "Right")

        # Negative charge superscript uses true Unicode minus (−, U+2212) when native_labels=False
        for smi in ("[O-]", "CC(=O)[O-]", "[Br-]"):
            with self.subTest(anion=smi):
                cdxml = _wrap_single_mol_cdxml(smi, native_labels=False)
                chem = ga.audit_chemical_notation(cdxml)
                self.assertTrue(chem.passed, f"{smi}: {chem.violations}")
                root = ga.parse_cdxml_root(cdxml)
                sup_texts = [
                    (s.text or "")
                    for s in root.iter("s")
                    if (int(s.get("face") or "0") & 64) != 0
                ]
                self.assertTrue(any("\u2212" in t for t in sup_texts), f"Missing Unicode minus in {sup_texts}")
                self.assertFalse(any("-" in t for t in sup_texts), f"ASCII hyphen found in {sup_texts}")

        # Direct helper export works cleanly on manually built short bond
        dep = depict("BrBr")
        expanded = expand_starved_labeled_bonds(dep.mol2d, bond_length=14.4)
        a, b = expanded.atoms[0], expanded.atoms[1]
        self.assertGreater(math.hypot(b.x - a.x, b.y - a.y), 20.0)

    # ------------------------------------------------------------------ 5. Reaction +, failed arrow, 2D structures above/below
    def test_05_reaction_plus_failed_arrow_and_arrow_structures(self) -> None:
        # 5a. '+' font size == FS, face == 0, optical vertical centering across ACS & Wiley
        for style_id in ("acs", "wiley"):
            preset = get_style(style_id)
            fs = preset.label_size
            rxn = ReactionScheme(
                reactants=[_unit_smi("c1ccccc1O", "Phenol", preset.bond_length), _unit_smi("CC(=O)Cl", "AcCl", preset.bond_length)],
                products=[_unit_smi("CC(=O)Oc1ccccc1", "PhOAc", preset.bond_length)],
                reagents_above=["Et3N"],
                conditions_below=["DCM, rt"],
            )
            _, cdxml, _ = plan_reaction_layout(rxn, style=style_id)
            root = ga.parse_cdxml_root(cdxml)
            arrow = root.find(".//arrow")
            self.assertIsNotNone(arrow)
            y_axis = float(arrow.get("Head3D").split()[1])
            plus_ts = [
                t for t in root.iter("t")
                if "".join(s.text or "" for s in t.findall("s")).strip() == "+"
            ]
            self.assertEqual(len(plus_ts), 1)
            plus_s = plus_ts[0].find("s")
            self.assertAlmostEqual(float(plus_s.get("size")), fs, places=2)
            self.assertEqual(plus_s.get("face"), "0")
            y_plus = float(plus_ts[0].get("p").split()[1])
            expected_y = y_axis + preset.ratio("plus_baseline_factor_fs", 0.36) * fs
            self.assertLessEqual(abs(y_plus - expected_y), 0.8, f"{style_id}: y_plus={y_plus}, expected={expected_y}")

        # 5b. 'failed' arrow type aliases and NoGo="Cross" emission
        for alias in ("failed", "no_go", "no_reaction", "cross"):
            self.assertEqual(normalize_arrow_type(alias), "failed")
            step_ir = ReactionStepIR.from_dict(
                {
                    "reactants": [{"name": "Benzene", "smiles": "c1ccccc1"}],
                    "products": [{"name": "Chlorobenzene", "smiles": "Clc1ccccc1"}],
                    "arrow_type": alias,
                }
            )
            self.assertEqual(step_ir.arrow_type, "failed")
            step_ir.validate()

        failed_rxn = ReactionScheme(
            reactants=[_unit_smi("c1ccccc1", "Benzene")],
            products=[_unit_smi("Clc1ccccc1", "Chlorobenzene")],
            reagents_above=["NaCl"],
            conditions_below=["rt, 24 h"],
            arrow_type="failed",
        )
        _, failed_xml, _ = plan_reaction_layout(failed_rxn, style="acs")
        froot = ga.parse_cdxml_root(failed_xml)
        farrow = froot.find(".//arrow")
        self.assertIsNotNone(farrow)
        self.assertEqual(farrow.get("NoGo"), "Cross")
        self.assertTrue(ga.audit_pairwise_text_overlaps(failed_xml).passed)
        self.assertEqual(lint_cdxml(failed_xml).error_count, 0)

        # 5c. 2D structures above/below arrow: layout, zero overlap, reaction_drawn_units order, <scheme>, IR & Runner
        u_sub = _unit_smi("O=Cc1ccccc1", "Benzaldehyde")
        u_prod = _unit_smi("OCc1ccccc1", "Benzyl alcohol")
        u_above = _unit_smi("CC(=O)O", "AcOH")
        u_below = _unit_smi("CCO", "EtOH")
        rxn_2d = ReactionScheme(
            reactants=[u_sub],
            products=[u_prod],
            reagents_above=["NaBH4"],
            conditions_below=["0 °C, 1 h"],
            structures_above=[u_above],
            structures_below=[u_below],
        )
        drawn = reaction_drawn_units(rxn_2d)
        self.assertEqual([u.mol.name for u in drawn], ["Benzaldehyde", "AcOH", "EtOH", "Benzyl alcohol"])

        _, xml_2d, _ = plan_reaction_layout(rxn_2d, style="acs")
        r2d = ga.parse_cdxml_root(xml_2d)
        frags_2d = list(r2d.iter("fragment"))
        self.assertEqual(len(frags_2d), 4)
        self.assertTrue(ga.audit_pairwise_text_overlaps(xml_2d).passed)
        self.assertTrue(ga.audit_scheme_hygiene(xml_2d).passed)
        self.assertEqual(lint_cdxml(xml_2d).error_count, 0)

        # Verify <step> records above/below structure IDs
        step_el = r2d.find(".//scheme/step")
        self.assertIsNotNone(step_el)
        above_refs = set((step_el.get("ReactionStepObjectsAboveArrow") or "").split())
        below_refs = set((step_el.get("ReactionStepObjectsBelowArrow") or "").split())
        self.assertIn(frags_2d[1].get("id"), above_refs)
        self.assertIn(frags_2d[2].get("id"), below_refs)

        # Verify IR round-trip & Runner wiring for structures_above / structures_below
        step_dict = {
            "reactants": [{"name": "Benzaldehyde", "smiles": "O=Cc1ccccc1"}],
            "products": [{"name": "Benzyl alcohol", "smiles": "OCc1ccccc1"}],
            "reagents_above": ["NaBH4"],
            "structures_above": [{"name": "AcOH", "smiles": "CC(=O)O"}],
            "structures_below": [{"name": "EtOH", "smiles": "CCO"}],
            "conditions_below": ["rt"],
            "arrow_type": "single",
        }
        ir_obj = ReactionStepIR.from_dict(step_dict)
        ir_obj.validate()
        self.assertEqual(len(ir_obj.structures_above), 1)
        self.assertEqual(len(ir_obj.structures_below), 1)
        self.assertEqual(len(ir_obj.to_dict()["structures_above"]), 1)

        # Agent schema & normalize_tool_args accept structures_above/structures_below & failed
        self.assertLessEqual(len(agent.TOOLS), 15)
        norm = agent.normalize_tool_args("draw", {"reaction": dict(step_dict, arrow_type="failed")})
        self.assertEqual(norm["reaction"]["arrow_type"], "failed")
        self.assertEqual(len(norm["reaction"]["structures_above"]), 1)

    # ------------------------------------------------------------------ 6. Substrate scope (4, 3), header_reaction, monochrome highlight
    def test_06_scope_columns_header_reaction_and_monochrome_highlight(self) -> None:
        core = "[*]c1ccccc1"
        r_groups_8 = ["H", "Me", "OMe", "F", "Cl", "Br", "CN", "CF3"]
        yields_8 = ["92%", "90%", "95%", "88%", "85%", "84%", "81%", "79%"]

        # (4, 3) column preference: 6 -> 3 cols (2x3), 8 -> 4 cols (2x4), 3 -> 3 cols, explicit cols=2 respected
        for n_items, exp_cols, expl_cols in ((6, 3, None), (8, 4, None), (3, 3, None), (6, 2, 2)):
            with self.subTest(n=n_items, cols=expl_cols):
                sc_res = generate_scope_units(
                    core_smiles=core,
                    substituents={"*": r_groups_8[:n_items]},
                    label_start="1a",
                    yields=yields_8[:n_items],
                )
                cdxml, plan = build_scope_cdxml(sc_res.units, cols=expl_cols, page_w=540.0, style="acs")
                self.assertEqual(plan.cols, exp_cols)
                self.assertEqual(len(plan.placed), n_items)
                # Same-row name_y / sub_y alignment < 0.01 pt
                for r_start in range(0, len(plan.placed), plan.cols):
                    row_items = plan.placed[r_start : r_start + plan.cols]
                    nys = [p.cell.name_y for p in row_items]
                    sys_ = [p.cell.sub_y for p in row_items]
                    self.assertLess(max(nys) - min(nys), 0.01)
                    self.assertLess(max(sys_) - min(sys_), 0.01)
                self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)
                self.assertEqual(lint_cdxml(cdxml).error_count, 0)

        # Default highlight_substituents=False -> pure black (0 colored atoms/bonds)
        units_6 = generate_scope_units(
            core_smiles=core,
            substituents={"*": r_groups_8[:6]},
            label_start="1a",
            yields=yields_8[:6],
        ).units
        cdxml_bw, _ = build_scope_cdxml(units_6, page_w=540.0, style="acs")
        root_bw = ga.parse_cdxml_root(cdxml_bw)
        colored_bw = [el for el in root_bw.iter() if el.tag in ("n", "b") and el.get("color")]
        self.assertEqual(colored_bw, [])

        # Restrained monochrome semantic highlight (<= 15% budget) even with bulky substituents
        bulky_groups = ["Ph", "n-Bu", "OPh", "CO2Et", "NMe2", "t-Bu"]
        units_bulky = generate_scope_units(
            core_smiles=core,
            substituents={"*": bulky_groups},
            label_start="2a",
            yields=["88%", "86%", "91%", "84%", "90%", "82%"],
        ).units
        cdxml_hl, _ = build_scope_cdxml(
            units_bulky,
            page_w=540.0,
            style="acs",
            highlight_substituents=True,
        )
        root_hl = ga.parse_cdxml_root(cdxml_hl)
        all_elems = [el for el in root_hl.iter() if el.tag in ("n", "b")]
        colored_hl = [el for el in all_elems if el.get("color")]
        self.assertGreater(len(colored_hl), 0, "Expected semantic highlight on variable substituents")
        used_colors = {el.get("color") for el in colored_hl}
        self.assertEqual(len(used_colors), 1, f"Monochrome highlight must use exactly 1 color, got {used_colors}")
        ratio = len(colored_hl) / max(1, len(all_elems))
        self.assertLessEqual(ratio, 0.15 + 1e-9, f"Highlight ratio {ratio:.3f} exceeded 15% cap")
        self.assertEqual(lint_cdxml(cdxml_hl).error_count, 0)

        # Optional generic header_reaction rendered above scope grid (zero overlap + valid <scheme>)
        header_rxn = ReactionScheme(
            reactants=[_unit_smi("Brc1ccccc1", "ArBr"), _unit_smi("OB(O)c1ccccc1", "PhB(OH)2")],
            products=[_unit_smi("c1ccc(-c2ccccc2)cc1", "Biaryl")],
            reagents_above=["Pd(PPh3)4 (5 mol%)"],
            conditions_below=["K2CO3, THF/H2O, 80 °C"],
        )
        cdxml_hdr, plan_hdr = build_scope_cdxml(
            units_6,
            title="Suzuki-Miyaura Substrate Scope",
            page_w=540.0,
            style="acs",
            header_reaction=header_rxn,
            highlight_substituents=True,
        )
        root_hdr = ga.parse_cdxml_root(cdxml_hdr)
        self.assertEqual(len(list(root_hdr.iter("fragment"))), 3 + 6)
        self.assertEqual(len(list(root_hdr.iter("arrow"))), 1)
        self.assertIn("<scheme", cdxml_hdr)
        self.assertTrue(ga.audit_scheme_hygiene(cdxml_hdr).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml_hdr).passed)
        self.assertEqual(lint_cdxml(cdxml_hdr).error_count, 0)

        # Header reaction strictly above scope grid (zero vertical overlap)
        arrow_y = float(root_hdr.find(".//arrow").get("Head3D").split()[1])
        first_cell_top = min(pl.rect.top for pl in plan_hdr.placed)
        self.assertLess(arrow_y, first_cell_top)

        # SubstrateScopeIR + Runner._run_scope end-to-end wiring
        scope_ir = SubstrateScopeIR.from_dict(
            {
                "core_smiles": core,
                "use_selection": False,
                "title": "Scope with Header",
                "highlight_substituents": True,
                "highlight_color": "blue",
                "header_reaction": {
                    "reactants": [{"name": "PhBr", "smiles": "Brc1ccccc1"}],
                    "products": [{"name": "PhOH", "smiles": "Oc1ccccc1"}],
                    "reagents_above": ["KOH"],
                    "conditions_below": ["Pd cat., 100 °C"],
                },
                "substituents": {"*": ["Me", "OMe", "F"]},
                "label_start": "1a",
                "yields": ["91%", "94%", "87%"],
            }
        )
        scope_ir.validate()
        self.assertIsNotNone(scope_ir.header_reaction)
        self.assertTrue(scope_ir.highlight_substituents)

        app = FakeApp()
        with tempfile.TemporaryDirectory() as tmp:
            runner = Runner(
                {"out_dir": tmp, "use_pubchem": False},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {
                    "text": "",
                    "plan": {"action": "generate_scope", "generate_scope": scope_ir.to_dict()},
                },
                checker=lambda u, x, n: [{"status": "ok"} for _ in u],
            )
            res = runner.run("Generate substrate scope with header", "sk-test")
            self.assertTrue(res.ok, res.summary)
            exp_xml = app.docs[0]._export()
            self.assertIn("<arrow", exp_xml)
            self.assertIn("Scope with Header", exp_xml)
            self.assertIn('color="', exp_xml)

    # ------------------------------------------------------------------ 7. Cross-module compatibility
    def test_07_cross_module_style_apply_lint_and_undo_redo_atomicity(self) -> None:
        # 7a. apply_style_to_cdxml across all 5 journals + lint_cdxml 0 errors
        rxn_2d = ReactionScheme(
            reactants=[_unit_smi("O=Cc1ccccc1", "PhCHO")],
            products=[_unit_smi("OCc1ccccc1", "PhCH2OH")],
            reagents_above=["NaBH4"],
            structures_above=[_unit_smi("CC(=O)O", "AcOH")],
            conditions_below=["rt"],
            arrow_type="failed",
        )
        _, rxn_xml, _ = plan_reaction_layout(rxn_2d, style="acs")

        units_4 = generate_scope_units(
            core_smiles="[*]c1ccccc1",
            substituents={"*": ["Me", "OMe", "F", "Cl"]},
            label_start="1a",
            yields=["90%", "94%", "88%", "85%"],
        ).units
        scope_xml, _ = build_scope_cdxml(
            units_4,
            header_reaction=ReactionScheme(
                reactants=[_unit_smi("Brc1ccccc1", "ArBr")],
                products=[_unit_smi("Oc1ccccc1", "ArOH")],
                reagents_above=["KOH"],
            ),
            highlight_substituents=True,
            style="acs",
        )
        br2_xml = _wrap_single_mol_cdxml("BrBr")

        for doc_label, base_xml in (("rxn_2d_failed", rxn_xml), ("scope_hdr_hl", scope_xml), ("br2_vis", br2_xml)):
            for jid in ("acs", "rsc", "wiley", "nature", "adv_synth_catal"):
                with self.subTest(doc=doc_label, journal=jid):
                    styled = apply_style_to_cdxml(base_xml, jid, scope="all")
                    ra = ga.audit_root_style_attrs(styled.cdxml, jid, tol=1e-3)
                    self.assertTrue(ra.passed, f"{doc_label}/{jid}: {ra.mismatches}")
                    lrep = lint_cdxml(styled.cdxml)
                    self.assertEqual(lrep.error_count, 0, f"{doc_label}/{jid}: {lrep.issues}")
                    self.assertTrue(ga.audit_scheme_hygiene(styled.cdxml).passed)

        # 7b. Undo/Redo atomicity via PanelController + FakeApp on W2.1 reaction + scope
        app = FakeApp()
        plans = [
            {
                "action": "draw",
                "reaction": {
                    "reactants": [{"name": "Benzaldehyde", "smiles": "O=Cc1ccccc1"}],
                    "products": [{"name": "Benzyl alcohol", "smiles": "OCc1ccccc1"}],
                    "reagents_above": ["NaBH4"],
                    "structures_above": [{"name": "AcOH", "smiles": "CC(=O)O"}],
                    "conditions_below": ["rt"],
                    "arrow_type": "single",
                },
            },
            {
                "action": "generate_scope",
                "generate_scope": {
                    "core_smiles": "[*]c1ccccc1",
                    "use_selection": False,
                    "title": "W2.1 Scope",
                    "highlight_substituents": True,
                    "header_reaction": {
                        "reactants": [{"name": "PhBr", "smiles": "Brc1ccccc1"}],
                        "products": [{"name": "PhOH", "smiles": "Oc1ccccc1"}],
                        "reagents_above": ["KOH"],
                    },
                    "substituents": {"*": ["Me", "F", "Cl"]},
                    "label_start": "1a",
                    "yields": ["90%", "86%", "84%"],
                },
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            ctrl = PanelController(
                FakeView(),
                {"api_key": "sk-test", "use_pubchem": False, "out_dir": td},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    emit=emit,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                    checker=lambda u, x, n: [{"status": "ok"} for _ in u],
                ),
                thread_factory=SyncThread,
            )
            ver0 = ctrl.memory.current_version

            ctrl.submit("Draw W2.1 reaction with 2D reagent above arrow")
            ctrl.pump()
            ver1 = ctrl.memory.current_version
            xml1 = app.docs[0]._export()
            self.assertIn("Benzaldehyde", xml1)
            self.assertTrue("Acetic acid" in xml1 or "AcOH" in xml1, xml1)

            ctrl.submit("Draw W2.1 scope with header reaction")
            ctrl.pump()
            ver2 = ctrl.memory.current_version
            xml2 = app.docs[0]._export()
            self.assertIn("W2.1 Scope", xml2)

            # Undo 1 -> back to ver1
            ctrl.undo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver1)
            self.assertNotIn("W2.1 Scope", app.docs[0]._export())
            self.assertIn("Benzaldehyde", app.docs[0]._export())

            # Redo 1 -> back to ver2
            ctrl.redo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver2)
            self.assertIn("W2.1 Scope", app.docs[0]._export())

            # Undo 2 -> empty canvas + ver0
            ctrl.undo(2)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver0)
            self.assertEqual(len(app.docs[0].groups), 0)


if __name__ == "__main__":
    unittest.main()

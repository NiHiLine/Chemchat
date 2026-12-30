"""GF benchmark final 3 headless regression suite.

Deterministic anti-regression tests locking down:
  1. GF-04a stoichiometric coefficient `2` (IR, guard, geometry, style/lint).
  2. GF-05 compact spacing, charge style isolation (`superscript` vs `circled`),
     HO- label clearance, TS right-side chain symmetry, and Wiley lint cleanliness.
  3. GF-07 iodine/bromine halogen cross-talk prevention across guards, memory,
     and 2D fragment element assertions (`I == 1, Br == 0`).
  4. `properties.annotate_cdxml` SI `<t>` `LineHeight` regression.
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET

from chemchat.agent import guards
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.coord_templates import build_coord_template
from chemchat.ir import (
    CatalyticCycleIR,
    IRValidationError,
    PropertiesIR,
    SpeciesIR,
)
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MECH_TAG_NAME,
    MechAnnotationSpec,
    MechArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.memory import IRSnapshot, SessionMemory, backfill_cycle_plan
from chemchat.prepare import Unit
from chemchat.properties import SI_TAG_NAME, annotate_cdxml
from chemchat.style_apply import apply_style_to_cdxml

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.test_golden_benchmark import (
        _make_gf04_homolysis_cdxml,
        _make_gf05_cdxml,
        _make_gf07_cdxml,
    )
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from test_golden_benchmark import (  # type: ignore[no-redef]
        _make_gf04_homolysis_cdxml,
        _make_gf05_cdxml,
        _make_gf07_cdxml,
    )


def _mech_unit(smiles: str, name: str = "", *, partial_bonds=None) -> Unit:
    dep = depict_mechanism_smiles(smiles, partial_bonds=partial_bonds, name=name)
    return Unit(dep.mol2d, smiles=smiles, source="test", query=name)


def _parse_floats(raw: str | None, count: int) -> list[float] | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if len(parts) < count:
        return None
    try:
        return [float(parts[i]) for i in range(count)]
    except ValueError:
        return None


def _has_mech_tag(el: ET.Element, value: str) -> bool:
    return any(
        ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == value
        for ot in el.findall("objecttag")
    )


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class TestGF04aStoichiometryCoeffRegression(unittest.TestCase):
    """GF-04a stoichiometric coefficient `2` regression coverage."""

    def test_species_ir_coeff_aliases_validation_and_to_dict(self) -> None:
        default_sp = SpeciesIR(name="Br•", smiles="[Br]")
        self.assertEqual(default_sp.coeff, 1)
        self.assertNotIn("coeff", default_sp.to_dict())

        sp_two = SpeciesIR(name="Br•", smiles="[Br]", coeff=2)
        self.assertEqual(sp_two.to_dict()["coeff"], 2)

        for key, raw in (
            ("coeff", 2),
            ("stoichiometry", 2),
            ("stoich", 2),
            ("count", 2),
            ("coeff", "2"),
            ("stoichiometry", " 3 "),
        ):
            parsed = SpeciesIR.from_dict({"name": "Br•", "smiles": "[Br]", key: raw})
            parsed.validate()
            self.assertEqual(parsed.coeff, int(str(raw).strip()), (key, raw))

        for bad_val in (0, -1):
            sp_bad = SpeciesIR.from_dict({"name": "Br•", "smiles": "[Br]", "coeff": bad_val})
            with self.assertRaises(IRValidationError):
                sp_bad.validate()
            with self.assertRaises(IRValidationError):
                SpeciesIR(name="Br•", smiles="[Br]", coeff=bad_val).validate()

        for bad_raw in (True, "abc", 1.5):
            with self.assertRaises(IRValidationError):
                SpeciesIR.from_dict({"name": "Br•", "smiles": "[Br]", "coeff": bad_raw})

    def test_guards_br2_homolysis_coeff2_allowed_and_coeff1_blocked(self) -> None:
        def _payload(coeff: int) -> dict:
            return {
                "stages": [
                    {
                        "id": "br2",
                        "kind": "species",
                        "species": [{"name": "Br2", "smiles": "[Br:1][Br:2]"}],
                        "curved_arrows": [
                            {
                                "from": {"kind": "bond", "bond_maps": [1, 2]},
                                "to": {"kind": "atom", "atom_map": 1},
                                "electrons": 1,
                                "side": "up",
                            },
                            {
                                "from": {"kind": "bond", "bond_maps": [1, 2]},
                                "to": {"kind": "atom", "atom_map": 2},
                                "electrons": 1,
                                "side": "down",
                            },
                        ],
                    },
                    {
                        "id": "rad",
                        "kind": "species",
                        "species": [{"name": "Br•", "smiles": "[Br]", "coeff": coeff}],
                    },
                ],
                "arrows": [{"from": "br2", "to": "rad", "reagents": ["hν"]}],
            }

        self.assertEqual(guards._find_tool_validation_errors("draw_mechanism", _payload(2)), [])
        errs_1 = guards._find_tool_validation_errors("draw_mechanism", _payload(1))
        self.assertTrue(errs_1)
        self.assertTrue(any("质量不守恒" in e or "coeff=2" in e for e in errs_1), errs_1)

    def test_gf04a_cdxml_stoich_coeff_geometry_and_style_lint(self) -> None:
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = _make_gf04_homolysis_cdxml()
            root = ga.parse_cdxml_root(cdxml)

            coeff_ts = [t for t in root.iter("t") if _has_mech_tag(t, "stoich_coeff")]
            self.assertEqual(len(coeff_ts), 1)
            coeff_t = coeff_ts[0]
            self.assertEqual("".join(coeff_t.itertext()).strip(), "2")
            coeff_pos = _parse_floats(coeff_t.get("p"), 2)
            self.assertIsNotNone(coeff_pos)

            rad_frags = [
                f
                for f in root.iter("fragment")
                if any((n.get("Radical") or "").strip() for n in f.findall("n"))
            ]
            self.assertEqual(len(rad_frags), 1)
            rad_frag = rad_frags[0]
            rad_bb = _parse_floats(rad_frag.get("BoundingBox"), 4)
            self.assertIsNotNone(rad_bb)
            rad_atom = rad_frag.find("n")
            self.assertIsNotNone(rad_atom)
            rad_atom_pos = _parse_floats(rad_atom.get("p"), 2)
            self.assertIsNotNone(rad_atom_pos)
            self.assertLess(coeff_pos[0], rad_bb[0])
            self.assertLess(coeff_pos[0], rad_atom_pos[0])

            ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
            self.assertTrue(ov.passed, ov.overlaps)

            st04 = ga.audit_stoich_and_cycle_consistency(
                cdxml,
                expected_fragment_count=2,
                expected_element_counts={"Br": 3},
                min_radical_fragments=1,
            )
            self.assertTrue(st04.passed, st04)

            plus04 = ga.audit_plus_sign_alignment(cdxml)
            self.assertTrue(plus04.passed, plus04)
            self.assertEqual(plus04.plus_signs_checked, 0)

            for style_name in ("ACS 1996", "RSC", "Wiley"):
                styled = apply_style_to_cdxml(cdxml, style_name)
                self.assertEqual(lint_cdxml(styled.cdxml).issues, [], style_name)
                self.assertTrue(ga.audit_pairwise_text_overlaps(styled.cdxml, min_area_pt2=0.0).passed)


class TestGF05CompactSpacingAndChargeStyleRegression(unittest.TestCase):
    """GF-05 compact spacing, HO- clearance, TS right-chain order, and charge-style isolation."""

    def test_gf05_plus_clearance_ho_non_occlusion_and_ts_right_chain(self) -> None:
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = _make_gf05_cdxml()

            plus05 = ga.audit_plus_sign_alignment(cdxml, min_clearance_pt=7.5)
            self.assertTrue(plus05.passed, plus05)
            self.assertEqual(plus05.plus_signs_checked, 2)
            for fnd in plus05.findings:
                self.assertIsNotNone(fnd.gap_left_pt)
                self.assertIsNotNone(fnd.gap_right_pt)
                self.assertGreaterEqual(min(fnd.gap_left_pt, fnd.gap_right_pt), 7.5)

            chg05 = ga.audit_charge_symbols_and_occlusion(cdxml)
            self.assertTrue(chg05.passed, chg05)
            self.assertEqual(chg05.charged_nodes_checked, 2)

            # Verify HO- minus graphic does not collide with HO atom label bbox
            root = ga.parse_cdxml_root(cdxml)
            fmap = ga._font_table(root)
            label_font = fmap.get(str(root.get("LabelFont") or "3"), "Arial") or "Arial"
            label_size = float(root.get("LabelSize") or 10.0)
            pmap = ga._parent_map(root)
            ho_frag = next(
                f
                for f in ga._top_level_fragments(root, pmap)
                if len(f.findall("n")) == 1
                and f.find("n").get("Element") == "8"
                and f.find("n").get("Charge") == "-1"
            )
            ho_node = ho_frag.find("n")
            ho_pos = _parse_floats(ho_node.get("p"), 2)
            self.assertIsNotNone(ho_pos)
            ho_t = ho_node.find("t")
            if ho_t is not None:
                ho_bb_obj = ga.measure_text_element_bbox(
                    ho_t, fmap, default_font=label_font, default_size=label_size
                )
                self.assertIsNotNone(ho_bb_obj)
                ho_box = (ho_bb_obj.left, ho_bb_obj.top, ho_bb_obj.right, ho_bb_obj.bottom)
            else:
                ho_box = (ho_pos[0] - 11.4, ho_pos[1] - 4.0, ho_pos[0] + 3.9, ho_pos[1] + 4.0)
            ho_minus_gr = next(
                g
                for g in ho_frag.iter("graphic")
                if g.get("SymbolType") == "Minus"
                and any(
                    rep.get("attribute") == "Charge" and rep.get("object") == ho_node.get("id")
                    for rep in g.findall("represent")
                )
            )
            gbb = _parse_floats(ho_minus_gr.get("BoundingBox"), 4)
            self.assertIsNotNone(gbb)
            cx, cy = gbb[0], gbb[1]
            minus_box = (cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0)
            self.assertFalse(_boxes_overlap(ho_box, minus_box), (ho_box, minus_box))
            self.assertGreater(minus_box[0], ho_box[2])

            # Verify TS bracket right chain: ] -> ‡ -> − -> outgoing arrow & symmetry <= 1.35
            bsym = ga.audit_bracket_arrow_symmetry(cdxml, max_ratio=1.35)
            self.assertTrue(bsym.passed, bsym)

            ts_bracket = next(
                g for g in root.iter("graphic") if g.get("GraphicType") == "Bracket"
            )
            ts_bb = _parse_floats(ts_bracket.get("BoundingBox"), 4)
            self.assertIsNotNone(ts_bb)
            bx1 = ts_bb[2]

            ts_mark_t = next(t for t in root.iter("t") if _has_mech_tag(t, "ts_mark"))
            bchg_t = next(t for t in root.iter("t") if _has_mech_tag(t, "bracket_charge"))
            self.assertEqual("".join(ts_mark_t.itertext()).strip(), "‡")
            self.assertEqual("".join(bchg_t.itertext()).strip(), "\u2212")

            ts_x = _parse_floats(ts_mark_t.get("p"), 2)[0]
            bc_x = _parse_floats(bchg_t.get("p"), 2)[0]
            ts_box = ga.measure_text_element_bbox(ts_mark_t, fmap, default_font=label_font, default_size=label_size)
            bc_box = ga.measure_text_element_bbox(bchg_t, fmap, default_font=label_font, default_size=label_size)
            self.assertIsNotNone(ts_box)
            self.assertIsNotNone(bc_box)

            right_arrow = next(
                ar
                for ar in root.iter("arrow")
                if ar.get("AngularSize") is None
                and (_parse_floats(ar.get("Tail3D"), 2) or [0.0])[0] > bx1
            )
            out_tail_x = _parse_floats(right_arrow.get("Tail3D"), 2)[0]

            self.assertLess(bx1, ts_x)
            self.assertLess(ts_x, bc_x)
            self.assertLess(bc_x, out_tail_x)
            self.assertGreaterEqual(ts_x - bx1, 2.0)
            self.assertGreater(bc_x - ts_box.right, 0.0)
            self.assertGreater(out_tail_x - bc_box.right, 4.0)

    def test_superscript_mode_blocks_circled_fallback_even_with_explicit_circled_inputs(self) -> None:
        u_oh = _mech_unit("[OH-:1]", "OH-")
        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_neut = _mech_unit("C", "Methane")

        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "s1",
                    "species",
                    [u_oh, u_neut],
                    annotations=[
                        MechAnnotationSpec("minus_circle", atom_map=0, species_index=1),
                        MechAnnotationSpec("plus_circle", atom_map=0, species_index=1),
                    ],
                ),
                MechStageSpec("ts", "ts", [u_ts], bracket_charge="\u2296"),
            ],
            arrows=[MechArrowSpec("s1", "ts")],
        )
        cdxml = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml
        root = ga.parse_cdxml_root(cdxml)

        circle_graphics = [
            g for g in root.iter("graphic")
            if (g.get("SymbolType") or "") in ("CirclePlus", "CircleMinus")
        ]
        self.assertEqual(circle_graphics, [])

        all_texts = "".join("".join(t.itertext()) for t in root.iter("t"))
        self.assertEqual(all_texts.count("\u2295"), 0)
        self.assertEqual(all_texts.count("\u2296"), 0)

        bchg_t = next(t for t in root.iter("t") if _has_mech_tag(t, "bracket_charge"))
        self.assertEqual("".join(bchg_t.itertext()).strip(), "\u2212")

    def test_circled_mode_coord_template_mol_bchg_and_bracket_charge_plus_wiley_lint(self) -> None:
        pt_mol = build_coord_template(
            "square_planar",
            {"metal": "Pt", "ligands": ["Cl", "Cl", "NH3", "NH3"], "bracket_charge": "-"},
        )
        self.assertEqual(pt_mol.bracket_charge, "\u2212")
        u_pt = Unit(pt_mol, smiles="", source="tpl", query="Pt complex")
        u_oh = _mech_unit("[OH-:1]", "OH-")

        sc = MechanismScheme(
            stages=[
                MechStageSpec("s1", "species", [u_pt, u_oh]),
                MechStageSpec("ts", "ts", [u_pt], bracket_charge="-"),
            ],
            arrows=[MechArrowSpec("s1", "ts")],
            charge_style="circled",
        )
        cdxml = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml
        root = ga.parse_cdxml_root(cdxml)

        coord_bchgs = [
            "".join(t.itertext()).strip()
            for t in root.iter("t")
            if _has_mech_tag(t, "bracket_charge")
            and any(ot.get("Name") == "ChemChat_Coord" and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(coord_bchgs, ["\u2296"])

        stage_bchgs = [
            "".join(t.itertext()).strip()
            for t in root.iter("t")
            if _has_mech_tag(t, "bracket_charge")
            and not any(ot.get("Name") == "ChemChat_Coord" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(stage_bchgs, ["\u2296"])

        circle_minus = [
            g for g in root.iter("graphic")
            if (g.get("SymbolType") or "") == "CircleMinus"
        ]
        self.assertGreaterEqual(len(circle_minus), 1)

        wiley_circled = apply_style_to_cdxml(cdxml, "Wiley")
        circled_codes = [iss.code for iss in lint_cdxml(wiley_circled.cdxml).issues]
        self.assertNotIn("mixed_charge_style", circled_codes)

        wiley_gf05 = apply_style_to_cdxml(_make_gf05_cdxml(), "Wiley")
        gf05_issues = lint_cdxml(wiley_gf05.cdxml).issues
        self.assertNotIn("mixed_charge_style", [iss.code for iss in gf05_issues])
        self.assertEqual(gf05_issues, [])


class TestGF07HalogenCrossTalkGuardRegression(unittest.TestCase):
    """GF-07 iodine/bromine halogen cross-talk guard, memory backfill, and 2D atom checks."""

    @staticmethod
    def _single_cycle_payload(
        *,
        entering_item: dict,
        node_item: dict,
        leaving_item: dict | None = None,
        off_cycle: list[dict] | None = None,
    ) -> dict:
        edges = [
            {"label": "氧化加成", "entering": [entering_item]},
            {"label": "转金属"},
            {"label": "还原消除", "leaving": [leaving_item] if leaving_item else []},
        ]
        payload: dict = {
            "nodes": [
                {"name": "Ni(0)L2", "placeholder": True},
                node_item,
                {"name": "Ph-Ni(II)(Me)L2", "placeholder": True},
            ],
            "edges": edges,
        }
        if off_cycle is not None:
            payload["off_cycle"] = off_cycle
        return payload

    def test_guards_seen_red_halogen_crosstalk_cases(self) -> None:
        # 1. Chinese no-SMILES entering "碘苯" vs node "Ph-Ni(II)(Br)L2"
        p_cjk = self._single_cycle_payload(
            entering_item={"name": "碘苯", "placeholder": True},
            node_item={"name": "Ph-Ni(II)(Br)L2", "placeholder": True},
        )
        errs_cjk = guards._find_cycle_structure_errors(p_cjk)
        self.assertTrue(any("卤素" in e for e in errs_cjk), errs_cjk)

        # 2. Dual-cycle cross-loop crosstalk: Cycle 0 has Br- / Ar-Br, Cycle 1 has Ic1ccccc1 / I-
        for c0_tok in ({"leaving": [{"text": "Br-"}]}, {"entering": [{"text": "Ar-Br"}]}):
            p_dual = {
                "cycles": [
                    {
                        "id": "ir",
                        "nodes": [
                            {"name": "Ir(III)", "placeholder": True},
                            {"name": "Ir(II)", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "光激发", **c0_tok},
                            {"label": "SET"},
                        ],
                    },
                    {
                        "id": "ni",
                        "nodes": [
                            {"name": "Ni(0)L2", "placeholder": True},
                            {"name": "Ph-Ni(II)(I)L2", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "氧化加成", "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                            {"label": "SET 还原", "leaving": [{"text": "I-"}]},
                        ],
                    },
                ],
                "bridges": [{"from_cycle": "ir", "from_edge": 1, "to_cycle": "ni", "to_edge": 1, "label": "SET"}],
            }
            errs_dual = guards._find_cycle_structure_errors(p_dual)
            self.assertTrue(any("卤素" in e for e in errs_dual), (c0_tok, errs_dual))

        # 3. Nested nd["species"] halogen mismatch
        p_nested = self._single_cycle_payload(
            entering_item={"name": "碘苯", "placeholder": True},
            node_item={"species": {"name": "Ph-Ni(II)(Br)L2", "placeholder": True}},
        )
        errs_nested = guards._find_cycle_structure_errors(p_nested)
        self.assertTrue(any("卤素" in e for e in errs_nested), errs_nested)

        # 4. Unparenthesized ligand Ph-Ni(II)BrL2 vs "碘苯"
        p_unparen = self._single_cycle_payload(
            entering_item={"name": "碘苯", "placeholder": True},
            node_item={"name": "Ph-Ni(II)BrL2", "placeholder": True},
        )
        errs_unparen = guards._find_cycle_structure_errors(p_unparen)
        self.assertTrue(any("卤素" in e for e in errs_unparen), errs_unparen)

        # 5. Non-ionic halogenated byproduct B(OH)2Br vs "碘苯"
        p_byprod = self._single_cycle_payload(
            entering_item={"name": "碘苯", "placeholder": True},
            node_item={"name": "Ph-Ni(II)(I)L2", "placeholder": True},
            leaving_item={"text": "B(OH)2Br"},
        )
        errs_byprod = guards._find_cycle_structure_errors(p_byprod)
        self.assertTrue(any("卤素" in e for e in errs_byprod), errs_byprod)

        # 6. bridges halogen conflict
        p_bridge_hal = {
            "cycles": [
                {
                    "id": "ir",
                    "nodes": [
                        {"name": "Ir(III)", "placeholder": True},
                        {"name": "Ir(II)", "placeholder": True},
                    ],
                    "edges": [{"label": "光激发"}, {"label": "SET"}],
                },
                {
                    "id": "ni",
                    "nodes": [
                        {"name": "Ni(0)L2", "placeholder": True},
                        {"name": "Ph-Ni(II)(I)L2", "placeholder": True},
                    ],
                    "edges": [
                        {"label": "氧化加成", "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                        {"label": "SET 还原", "leaving": [{"text": "I-"}]},
                    ],
                },
            ],
            "bridges": [{"from_cycle": "ir", "from_edge": 1, "to_cycle": "ni", "to_edge": 1, "label": "Br- shuttle"}],
        }
        errs_br_hal = guards._find_cycle_structure_errors(p_bridge_hal)
        self.assertTrue(any("卤素" in e for e in errs_br_hal), errs_br_hal)

        # 7. off_cycle (kind="resting") halogen conflict
        p_resting = self._single_cycle_payload(
            entering_item={"name": "碘苯", "placeholder": True},
            node_item={"name": "Ph-Ni(II)(I)L2", "placeholder": True},
            off_cycle=[{"node_index": 0, "kind": "resting", "label": "Ni(II)(Br)L2"}],
        )
        errs_resting = guards._find_cycle_structure_errors(p_resting)
        self.assertTrue(any("卤素" in e for e in errs_resting), errs_resting)

    def test_guards_precatalyst_off_cycle_external_halide_not_false_positive(self) -> None:
        p_precat = self._single_cycle_payload(
            entering_item={"name": "碘苯", "smiles": "Ic1ccccc1"},
            node_item={"name": "Ph-Ni(II)(I)L2", "placeholder": True},
            leaving_item={"text": "I-"},
            off_cycle=[{"node_index": 0, "kind": "precatalyst", "label": "NiBr2(glyme)"}],
        )
        self.assertEqual(guards._find_cycle_structure_errors(p_precat), [])

    def test_memory_backfill_cycle_plan_blocks_br_to_i_cross_turn_pollution(self) -> None:
        mem = SessionMemory()
        br_dual_dict = {
            "cycles": [
                {
                    "id": "ir",
                    "direction": "ccw",
                    "center_label": "光氧化还原循环",
                    "nodes": [
                        {"species": {"name": "Ir(III)", "placeholder": True}},
                        {"species": {"name": "*Ir(III)", "placeholder": True}},
                        {"species": {"name": "Ir(II)", "placeholder": True}},
                    ],
                    "edges": [
                        {"label": "光激发"},
                        {"label": "还原猝灭"},
                        {"label": "SET 再生"},
                    ],
                },
                {
                    "id": "ni",
                    "direction": "cw",
                    "center_label": "镍催化循环",
                    "nodes": [
                        {"species": {"name": "Ni(0)L2", "placeholder": True}},
                        {"species": {"name": "Ph-Ni(II)(Br)L2", "placeholder": True}},
                        {"species": {"name": "Ph-Ni(I)L2", "placeholder": True}},
                    ],
                    "edges": [
                        {"label": "氧化加成", "entering": [{"species": [{"name": "溴苯", "smiles": "Brc1ccccc1"}]}]},
                        {"label": "还原消除"},
                        {"label": "SET 还原", "leaving": [{"text": "Br-"}]},
                    ],
                },
            ],
            "bridges": [{"from_cycle": 0, "to_cycle": 1, "from_edge": 2, "to_edge": 2, "label": "SET"}],
        }
        base_ir = CatalyticCycleIR.from_dict(br_dual_dict)
        mem.record_snapshot(IRSnapshot(uid="ir-1", kind="cycle", ir_dict=base_ir.to_dict(), canvas_group_ids=["100"]))

        # Cross-turn fresh Ir/Ni + 碘苯 request (even with revision cue wording) must not backfill Brc1ccccc1 or Br-
        new_i_plan = {
            "draw_catalytic_cycle": {
                "cycles": [
                    {
                        "id": "ir",
                        "direction": "ccw",
                        "nodes": [
                            {"name": "Ir(III)", "placeholder": True},
                            {"name": "*Ir(III)", "placeholder": True},
                            {"name": "Ir(II)", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "光激发"},
                            {"label": "还原猝灭"},
                            {"label": "SET 再生"},
                        ],
                    },
                    {
                        "id": "ni",
                        "direction": "cw",
                        "nodes": [
                            {"name": "Ni(0)L2", "placeholder": True},
                            {"name": "Ph-Ni(II)(I)L2", "placeholder": True},
                            {"name": "Ph-Ni(I)L2", "placeholder": True},
                        ],
                        "edges": [
                            {"label": "氧化加成", "entering": [{"name": "碘苯"}]},
                            {"label": "还原消除"},
                            {"label": "SET 还原", "leaving": [{"text": "I-"}]},
                        ],
                    },
                ],
                "bridges": [{"from_cycle": 0, "to_cycle": 1, "from_edge": 2, "to_edge": 2, "label": "SET"}],
            }
        }
        filled, snap = backfill_cycle_plan(new_i_plan, mem, "重新画一个 Ir/Ni 双循环，底物改成碘苯")
        self.assertIsNone(snap)
        serialized = json.dumps(filled, ensure_ascii=False)
        self.assertNotIn("Brc1ccccc1", serialized)
        self.assertNotIn("Br-", serialized)

        # Even under explicit revision_of, stale halogenated leaving branch (Br-) must not leak into I-cycle
        explicit_rev_plan = {
            "revision_of": "ir-1",
            "draw_catalytic_cycle": {
                "cycles": [
                    new_i_plan["draw_catalytic_cycle"]["cycles"][0],
                    {
                        "id": "ni",
                        "direction": "cw",
                        "nodes": new_i_plan["draw_catalytic_cycle"]["cycles"][1]["nodes"],
                        "edges": [
                            {"label": "氧化加成", "entering": [{"name": "碘苯", "smiles": "Ic1ccccc1"}]},
                            {"label": "还原消除"},
                            {"label": "SET 还原"},
                        ],
                    },
                ],
                "bridges": [{"from_cycle": 0, "to_cycle": 1, "from_edge": 2, "to_edge": 2, "label": "SET"}],
            },
        }
        filled_rev, snap_rev = backfill_cycle_plan(explicit_rev_plan, mem, "把溴苯改成碘苯")
        self.assertIsNotNone(snap_rev)
        rev_serialized = json.dumps(filled_rev, ensure_ascii=False)
        self.assertNotIn("Brc1ccccc1", rev_serialized)
        self.assertNotIn("Br-", rev_serialized)

    def test_gf07_cdxml_2d_element_counts_iodine_1_bromine_0(self) -> None:
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = _make_gf07_cdxml()
            st = ga.audit_stoich_and_cycle_consistency(
                cdxml,
                expected_element_counts={"I": 1, "Br": 0},
            )
            self.assertTrue(st.passed, st)
            self.assertEqual(st.element_counts.get("I", 0), 1)
            self.assertEqual(st.element_counts.get("Br", 0), 0)

            root = ga.parse_cdxml_root(cdxml)
            i_nodes = [n for n in root.iter("n") if n.get("Element") == "53"]
            br_nodes = [n for n in root.iter("n") if n.get("Element") == "35"]
            self.assertEqual(len(i_nodes), 1)
            self.assertEqual(len(br_nodes), 0)


class TestPropertiesSILineHeightRegression(unittest.TestCase):
    """`properties.annotate_cdxml` SI annotation `<t>` `LineHeight` regression test."""

    def test_annotate_cdxml_si_text_has_line_height_within_115_to_125_font_size(self) -> None:
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            dep = depict("c1ccccc1C(=O)O", name="Benzoic acid")
            cdxml_in, _ = build_cdxml([dep.mol2d], style="ACS 1996")
            rep = annotate_cdxml(cdxml_in, PropertiesIR(scope="all"))
            self.assertEqual(rep.annotated, 1)

            root = ga.parse_cdxml_root(rep.cdxml)
            si_ts = [
                t
                for t in root.iter("t")
                if any(ot.get("Name") == SI_TAG_NAME for ot in t.findall("objecttag"))
            ]
            self.assertEqual(len(si_ts), 1)
            si_t = si_ts[0]
            lh_raw = si_t.get("LineHeight")
            self.assertIsNotNone(lh_raw, "SI <t> must carry LineHeight attribute")
            lh = float(lh_raw)
            first_s = si_t.find("s")
            self.assertIsNotNone(first_s)
            fs = float(first_s.get("size") or "0")
            self.assertGreater(fs, 0.0)
            self.assertGreaterEqual(lh, 1.15 * fs - 1e-6)
            self.assertLessEqual(lh, 1.25 * fs + 1e-6)


if __name__ == "__main__":
    unittest.main()

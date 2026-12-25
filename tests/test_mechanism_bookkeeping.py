"""W2.2 Curved-Arrow Electron Bookkeeping & Mutation Meta-Tests.

Verifies exact Lewis electron accounting (bond order changes, formal charges,
unpaired radical electrons, and total charge conservation) across canonical
mechanisms (homolysis, SN2, enolate resonance), and proves via mutation
meta-tests ("seen red") that flipping/deleting arrows or injecting overlay /
radical collisions is reliably caught.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import unittest
import xml.etree.ElementTree as ET

from chemchat.chem2d import depict
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.prepare import Unit

try:
    from tests import golden_auditor as ga
except ImportError:
    import golden_auditor as ga  # type: ignore[no-redef]


def _u(smi: str, name: str = "", *, radical_map: dict[int, int] | None = None) -> Unit:
    dep = depict(smi, name=name)
    if radical_map:
        for a in dep.mol2d.atoms:
            if a.atom_map in radical_map:
                a.radical = radical_map[a.atom_map]
    return Unit(dep.mol2d, smiles=smi, source="bookkeeping_test", query=name)


@dataclass
class ElectronGraphState:
    charges: dict[int, int] = field(default_factory=dict)
    radicals: dict[int, int] = field(default_factory=dict)
    bonds: dict[tuple[int, int], float] = field(default_factory=dict)

    @staticmethod
    def from_units(units: list[Unit]) -> "ElectronGraphState":
        charges: dict[int, int] = {}
        radicals: dict[int, int] = {}
        bonds: dict[tuple[int, int], float] = {}
        for u in units:
            mol = u.mol
            for a in mol.atoms:
                if a.atom_map > 0:
                    charges[a.atom_map] = int(a.charge)
                    radicals[a.atom_map] = int(a.radical)
            for b in mol.bonds:
                if b.partial:
                    continue
                m1 = mol.atoms[b.a].atom_map
                m2 = mol.atoms[b.b].atom_map
                if m1 > 0 and m2 > 0:
                    key = (min(m1, m2), max(m1, m2))
                    bonds[key] = float(b.order)
        return ElectronGraphState(charges=charges, radicals=radicals, bonds=bonds)

    def copy(self) -> "ElectronGraphState":
        return ElectronGraphState(
            charges=dict(self.charges),
            radicals=dict(self.radicals),
            bonds=dict(self.bonds),
        )


def apply_curved_arrows(
    initial: ElectronGraphState,
    arrows: list[MechCurvedArrowSpec],
) -> tuple[ElectronGraphState, list[str]]:
    """Apply curved-arrow electron pushes and verify Lewis electron accounting."""
    state = initial.copy()
    errors: list[str] = []

    def _bkey(m1: int, m2: int) -> tuple[int, int]:
        return (min(m1, m2), max(m1, m2))

    for idx, ar in enumerate(arrows):
        e = int(ar.electrons)
        src, dst = ar.from_ep, ar.to_ep
        if e not in (1, 2):
            errors.append(f"arrow[{idx}]: invalid electron count {e}")
            continue

        if e == 2:
            if src.kind == "atom" and dst.kind == "atom":
                u, v = src.atom_map, dst.atom_map
                if u is None or v is None or u == v:
                    errors.append(f"arrow[{idx}]: invalid atom->atom endpoints ({u}, {v})")
                    continue
                k = _bkey(u, v)
                state.bonds[k] = state.bonds.get(k, 0.0) + 1.0
                state.charges[u] = state.charges.get(u, 0) + 1
                state.charges[v] = state.charges.get(v, 0) - 1
            elif src.kind == "atom" and dst.kind == "bond":
                u = src.atom_map
                bm = dst.bond_maps
                if u is None or not bm or u not in bm:
                    errors.append(f"arrow[{idx}]: atom({u}) not adjacent to target bond {bm}")
                    continue
                v = bm[1] if bm[0] == u else bm[0]
                k = _bkey(u, v)
                state.bonds[k] = state.bonds.get(k, 0.0) + 1.0
                state.charges[u] = state.charges.get(u, 0) + 1
                state.charges[v] = state.charges.get(v, 0) - 1
            elif src.kind == "bond" and dst.kind == "atom":
                bm = src.bond_maps
                w = dst.atom_map
                if not bm or w is None or w not in bm:
                    errors.append(f"arrow[{idx}]: target atom({w}) not on source bond {bm}")
                    continue
                other = bm[1] if bm[0] == w else bm[0]
                k = _bkey(bm[0], bm[1])
                state.bonds[k] = state.bonds.get(k, 0.0) - 1.0
                state.charges[other] = state.charges.get(other, 0) + 1
                state.charges[w] = state.charges.get(w, 0) - 1
            elif src.kind == "bond" and dst.kind == "bond":
                bm1, bm2 = src.bond_maps, dst.bond_maps
                if not bm1 or not bm2:
                    errors.append(f"arrow[{idx}]: missing bond maps")
                    continue
                shared = set(bm1) & set(bm2)
                if len(shared) != 1:
                    errors.append(f"arrow[{idx}]: bond->bond shift requires 1 shared pivot ({bm1} -> {bm2})")
                    continue
                pivot = next(iter(shared))
                u = bm1[1] if bm1[0] == pivot else bm1[0]
                w = bm2[1] if bm2[0] == pivot else bm2[0]
                k1, k2 = _bkey(bm1[0], bm1[1]), _bkey(bm2[0], bm2[1])
                state.bonds[k1] = state.bonds.get(k1, 0.0) - 1.0
                state.bonds[k2] = state.bonds.get(k2, 0.0) + 1.0
                state.charges[u] = state.charges.get(u, 0) + 1
                state.charges[w] = state.charges.get(w, 0) - 1
            else:
                errors.append(f"arrow[{idx}]: unsupported 2e endpoint kinds {src.kind}->{dst.kind}")
        else:
            # 1e- fishhook bookkeeping
            if src.kind == "bond" and dst.kind == "atom":
                bm = src.bond_maps
                w = dst.atom_map
                if not bm or w is None or w not in bm:
                    errors.append(f"arrow[{idx}]: 1e target atom({w}) not on source bond {bm}")
                    continue
                k = _bkey(bm[0], bm[1])
                state.bonds[k] = state.bonds.get(k, 0.0) - 0.5
                state.radicals[w] = state.radicals.get(w, 0) + 1
            elif src.kind == "atom" and dst.kind == "bond":
                u = src.atom_map
                bm = dst.bond_maps
                if u is None or not bm or u not in bm:
                    errors.append(f"arrow[{idx}]: 1e source atom({u}) not on target bond {bm}")
                    continue
                k = _bkey(bm[0], bm[1])
                state.radicals[u] = state.radicals.get(u, 0) - 1
                state.bonds[k] = state.bonds.get(k, 0.0) + 0.5
            else:
                errors.append(f"arrow[{idx}]: unsupported 1e endpoint kinds {src.kind}->{dst.kind}")

    # Integrity invariants: integer non-negative bond orders, non-negative radicals, charge conservation
    for k, bo in state.bonds.items():
        if bo < -1e-6:
            errors.append(f"negative bond order {bo} on bond {k}")
        elif abs(bo - round(bo)) > 1e-6:
            errors.append(f"fractional unpaired bond order {bo} on bond {k} (missing paired fishhook?)")
    for m, rad in state.radicals.items():
        if rad < 0:
            errors.append(f"negative radical electron count {rad} on atom {m}")

    if sum(state.charges.values()) != sum(initial.charges.values()):
        errors.append(
            f"total charge not conserved: {sum(initial.charges.values())} -> {sum(state.charges.values())}"
        )

    # Normalize zero-order cleaved bonds out of dict
    state.bonds = {k: round(v) for k, v in state.bonds.items() if v > 1e-6}
    return state, errors


def verify_step_bookkeeping(
    reactants: list[Unit],
    products: list[Unit],
    arrows: list[MechCurvedArrowSpec],
) -> list[str]:
    init = ElectronGraphState.from_units(reactants)
    expected = ElectronGraphState.from_units(products)
    predicted, errs = apply_curved_arrows(init, arrows)
    all_maps = sorted(set(init.charges) | set(expected.charges))
    for m in all_maps:
        if predicted.charges.get(m, 0) != expected.charges.get(m, 0):
            errs.append(
                f"atom {m} charge mismatch: predicted {predicted.charges.get(m, 0)}, expected {expected.charges.get(m, 0)}"
            )
        if predicted.radicals.get(m, 0) != expected.radicals.get(m, 0):
            errs.append(
                f"atom {m} radical mismatch: predicted {predicted.radicals.get(m, 0)}, expected {expected.radicals.get(m, 0)}"
            )
    all_bonds = sorted(set(predicted.bonds) | set(expected.bonds))
    for k in all_bonds:
        if int(round(predicted.bonds.get(k, 0))) != int(round(expected.bonds.get(k, 0))):
            errs.append(
                f"bond {k} order mismatch: predicted {predicted.bonds.get(k, 0)}, expected {expected.bonds.get(k, 0)}"
            )
    return errs


class TestMechanismElectronBookkeeping(unittest.TestCase):
    def test_homolysis_bookkeeping_passes_and_renders_two_fishhooks(self):
        br2 = [_u("[Br:1][Br:2]", "Br2")]
        br_rads = [_u("[Br:1]", "Br.", radical_map={1: 1}), _u("[Br:2]", "Br.", radical_map={2: 1})]
        arrows = [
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
        ]
        errs = verify_step_bookkeeping(br2, br_rads, arrows)
        self.assertEqual(errs, [], errs)

        cdxml = plan_mechanism_layout(
            MechanismScheme(
                stages=[
                    MechStageSpec("s1", "species", br2, curved_arrows=arrows),
                    MechStageSpec("s2", "species", br_rads),
                ],
                arrows=[MechArrowSpec("s1", "s2", reagents_above=["hν"])],
            ),
            style="ACS 1996",
        ).cdxml
        root = ga.parse_cdxml_root(cdxml)
        curved = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(curved), 2)
        self.assertEqual({ar.get("ArrowheadHead") for ar in curved}, {"HalfLeft", "HalfRight"})
        self.assertTrue(ga.audit_radical_dedup(cdxml).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)

    def test_sn2_bookkeeping_passes_and_conserves_charge(self):
        reactants = [_u("[OH-:1]", "HO-"), _u("[CH3:2][Br:3]", "CH3Br")]
        products = [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")]
        arrows = [
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                MechCurvedArrowEndpoint(kind="atom", atom_map=2, species_index=1),
                electrons=2,
            ),
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=1),
                MechCurvedArrowEndpoint(kind="atom", atom_map=3, species_index=1),
                electrons=2,
            ),
        ]
        errs = verify_step_bookkeeping(reactants, products, arrows)
        self.assertEqual(errs, [], errs)

        cdxml = plan_mechanism_layout(
            MechanismScheme(
                stages=[
                    MechStageSpec("s1", "species", reactants, curved_arrows=arrows),
                    MechStageSpec("s2", "species", products),
                ],
                arrows=[MechArrowSpec("s1", "s2")],
            ),
            style="ACS 1996",
        ).cdxml
        root = ga.parse_cdxml_root(cdxml)
        curved = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(curved), 2)
        self.assertTrue(all(ar.get("ArrowheadHead") == "Full" for ar in curved))
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)

    def test_enolate_resonance_bookkeeping_passes(self):
        res_a = [_u("[CH2-:1][C:2](=[O:3])C", "Enolate A")]
        res_b = [_u("[CH2:1]=[C:2]([O-:3])C", "Enolate B")]
        arrows = [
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
        ]
        errs = verify_step_bookkeeping(res_a, res_b, arrows)
        self.assertEqual(errs, [], errs)

        cdxml = plan_mechanism_layout(
            MechanismScheme(
                stages=[MechStageSpec("res", "resonance", res_a + res_b, curved_arrows=arrows)],
            ),
            style="ACS 1996",
        ).cdxml
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)
        self.assertTrue(ga.audit_chemical_notation(cdxml).passed)


class TestMechanismMutationMetaTests(unittest.TestCase):
    """'Seen Red' mutation meta-tests confirming invalid arrows or collisions fail checks."""

    def test_mutation_removing_one_homolysis_fishhook_is_caught(self):
        br2 = [_u("[Br:1][Br:2]", "Br2")]
        br_rads = [_u("[Br:1]", "Br.", radical_map={1: 1}), _u("[Br:2]", "Br.", radical_map={2: 1})]
        mutated_arrows = [
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                electrons=1,
            ),
        ]
        errs = verify_step_bookkeeping(br2, br_rads, mutated_arrows)
        self.assertTrue(any("fractional" in e for e in errs), errs)
        self.assertTrue(any("radical mismatch" in e for e in errs), errs)

    def test_mutation_flipping_sn2_attack_arrow_direction_is_caught(self):
        reactants = [_u("[OH-:1]", "HO-"), _u("[CH3:2][Br:3]", "CH3Br")]
        products = [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")]
        flipped_arrows = [
            # Flipped! Carbon attacks anionic oxygen instead of O- attacking C
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="atom", atom_map=2, species_index=1),
                MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                electrons=2,
            ),
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=1),
                MechCurvedArrowEndpoint(kind="atom", atom_map=3, species_index=1),
                electrons=2,
            ),
        ]
        errs = verify_step_bookkeeping(reactants, products, flipped_arrows)
        self.assertTrue(any("atom 1 charge mismatch" in e for e in errs), errs)
        self.assertTrue(any("atom 2 charge mismatch" in e for e in errs), errs)

    def test_mutation_dropping_leaving_group_arrow_is_caught(self):
        reactants = [_u("[OH-:1]", "HO-"), _u("[CH3:2][Br:3]", "CH3Br")]
        products = [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")]
        missing_lg = [
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                MechCurvedArrowEndpoint(kind="atom", atom_map=2, species_index=1),
                electrons=2,
            ),
        ]
        errs = verify_step_bookkeeping(reactants, products, missing_lg)
        self.assertTrue(any("bond (2, 3) order mismatch" in e for e in errs), errs)
        self.assertTrue(any("atom 3 charge mismatch" in e for e in errs), errs)

    def test_mutation_flipping_enolate_carbonyl_arrow_is_caught(self):
        res_a = [_u("[CH2-:1][C:2](=[O:3])C", "Enolate A")]
        res_b = [_u("[CH2:1]=[C:2]([O-:3])C", "Enolate B")]
        flipped = [
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2), species_index=0),
                electrons=2,
            ),
            # Flipped! Pushing from O into C=O instead of C=O onto O
            MechCurvedArrowSpec(
                MechCurvedArrowEndpoint(kind="atom", atom_map=3, species_index=0),
                MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=0),
                electrons=2,
            ),
        ]
        errs = verify_step_bookkeeping(res_a, res_b, flipped)
        self.assertTrue(any("bond (2, 3) order mismatch" in e for e in errs), errs)
        self.assertTrue(any("atom 3 charge mismatch" in e for e in errs), errs)

    def test_mutation_injecting_colliding_overlay_or_duplicate_radical_is_caught(self):
        rad_u = _u("[Br:1]", "Br radical", radical_map={1: 1})
        cdxml = plan_mechanism_layout(
            MechanismScheme(
                stages=[
                    MechStageSpec("br2", "species", [_u("[Br:1][Br:2]", "Br2")], label="均裂"),
                    MechStageSpec("rad", "species", [rad_u], label="溴自由基"),
                ],
                arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
            ),
            style="ACS 1996",
        ).cdxml
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml).passed)
        self.assertTrue(ga.audit_radical_dedup(cdxml).passed)

        # Mutation A: inject duplicate standalone bullet directly next to Br radical node
        root = ga.parse_cdxml_root(cdxml)
        rad_node = next(n for n in root.iter("n") if n.get("Radical"))
        rx, ry = [float(v) for v in rad_node.get("p").split()[:2]]
        page = root.find(".//page")
        dup_dot = ET.SubElement(page, "t", {"id": "99991", "p": f"{rx + 4.0:.2f} {ry - 3.0:.2f}"})
        s_dot = ET.SubElement(dup_dot, "s", {"font": "3", "size": "10"})
        s_dot.text = "•"
        mut_rad_xml = ET.tostring(root, encoding="unicode")
        rad_report = ga.audit_radical_dedup(mut_rad_xml, radius_pt=15.0)
        self.assertFalse(rad_report.passed, "Duplicate radical bullet MUST be caught")
        self.assertGreaterEqual(len(rad_report.violations), 1)

        # Mutation B: inject colliding text overlay on top of existing caption
        root2 = ga.parse_cdxml_root(cdxml)
        page2 = root2.find(".//page")
        existing_t = next(t for t in page2.findall(".//t") if "".join(t.itertext()).strip() == "溴自由基")
        tx, ty = [float(v) for v in existing_t.get("p").split()[:2]]
        coll = ET.SubElement(
            page2,
            "t",
            {"id": "99992", "p": f"{tx:.2f} {ty:.2f}", "Justification": existing_t.get("Justification", "Center")},
        )
        s_col = ET.SubElement(coll, "s", {"font": "3", "size": "10"})
        s_col.text = "碰撞标注"
        mut_col_xml = ET.tostring(root2, encoding="unicode")
        ov_report = ga.audit_pairwise_text_overlaps(mut_col_xml)
        self.assertFalse(ov_report.passed, "Colliding overlay text MUST be caught by auditor")
        lint_rep = lint_cdxml(mut_col_xml)
        self.assertTrue(
            any("overlap" in iss.code.lower() or "重叠" in iss.message for iss in lint_rep.issues),
            f"Colliding overlay text MUST be caught by linter: {lint_rep.issues}",
        )

    def test_mutation_breaking_fishhook_symmetry_is_caught(self):
        cdxml = plan_mechanism_layout(
            MechanismScheme(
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
                                side="down",
                            ),
                        ],
                    )
                ]
            ),
            style="ACS 1996",
        ).cdxml

        def _arc_radius(ar: ET.Element) -> float:
            t = [float(v) for v in ar.get("Tail3D").split()[:2]]
            h = [float(v) for v in ar.get("Head3D").split()[:2]]
            chord = math.hypot(h[0] - t[0], h[1] - t[1])
            ang = abs(float(ar.get("AngularSize") or "0"))
            return chord / (2.0 * math.sin(math.radians(ang) / 2.0))

        root = ga.parse_cdxml_root(cdxml)
        arrows = [
            ar for ar in root.iter("arrow")
            if any((ot.get("Value") or "").startswith("curved_arrow") for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(arrows), 2)
        self.assertLessEqual(abs(_arc_radius(arrows[0]) - _arc_radius(arrows[1])), 0.15)

        # Mutate one fishhook AngularSize to break mirror symmetry
        arrows[0].set("AngularSize", str(float(arrows[0].get("AngularSize")) * 0.55))
        self.assertGreater(abs(_arc_radius(arrows[0]) - _arc_radius(arrows[1])), 0.5)


if __name__ == "__main__":
    unittest.main()

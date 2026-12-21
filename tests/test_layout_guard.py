"""RDKit 2D layout regression guard (Gate 6 companion).

Freezes RDKit 2D depiction geometry (centroid-normalized coordinates, bond lengths,
bond angles, canonical orientation fingerprint, and CIP stereochemistry) for 6 core
benchmark molecules in `tests/fixtures/layout_reference.json`, catching any silent
RDKit depiction flips or stereochemistry regressions across versions.
"""
from __future__ import annotations

import json
import math
import pathlib
import unittest

from chemchat.chem2d import cip_labels, depict
from chemchat.prepare import _rendered_centers

FIXTURE_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "layout_reference.json"

CORE_MOLECULE_KEYS: tuple[str, ...] = (
    "salicylic_acid",
    "aspirin",
    "tert_butyl_bromide",
    "r_2_bromobutane",
    "4_bromobenzaldehyde",
    "bromobenzene",
)

COORD_TOL_PT = 0.05
ANGLE_TOL_DEG = 0.50


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _angle_diff_mod180(a: float, b: float) -> float:
    d = (a - b + 90.0) % 180.0 - 90.0
    return abs(d)


class TestRDKitLayoutGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref_data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        cls.molecules = cls.ref_data["molecules"]

    def test_fixture_contains_all_six_core_benchmark_molecules(self) -> None:
        self.assertEqual(tuple(self.molecules.keys()), CORE_MOLECULE_KEYS)
        self.assertAlmostEqual(float(self.ref_data["bond_length_pt"]), 14.4, places=3)

    def test_depict_matches_frozen_coordinates_angles_and_cip(self) -> None:
        bl = float(self.ref_data["bond_length_pt"])
        for key in CORE_MOLECULE_KEYS:
            ref = self.molecules[key]
            with self.subTest(molecule=key, smiles=ref["smiles"]):
                dep = depict(ref["smiles"], name=ref["name"], bond_length=bl)
                m = dep.mol2d

                # Atom / bond counts and element identities
                self.assertEqual(len(m.atoms), ref["num_atoms"])
                self.assertEqual(len(m.bonds), ref["num_bonds"])

                # Centroid-normalized coordinates within <= 0.05 pt
                cx = sum(a.x for a in m.atoms) / len(m.atoms)
                cy = sum(a.y for a in m.atoms) / len(m.atoms)
                for a, ra in zip(m.atoms, ref["atoms"]):
                    self.assertEqual(a.z, ra["z"])
                    self.assertEqual(a.symbol, ra["symbol"])
                    nx = a.x - cx
                    ny = a.y - cy
                    dist = math.hypot(nx - ra["x"], ny - ra["y"])
                    self.assertLessEqual(
                        dist,
                        COORD_TOL_PT,
                        f"{key} atom #{ra['idx']} ({a.symbol}) drifted {dist:.4f} pt "
                        f"(got=({nx:.4f}, {ny:.4f}), ref=({ra['x']:.4f}, {ra['y']:.4f}))",
                    )

                # Bond topology, stereo tags, lengths, and canonical angles
                got_angles_mod180: list[float] = []
                for b, rb in zip(m.bonds, ref["bonds"]):
                    self.assertEqual((b.a, b.b, b.order), (rb["a"], rb["b"], rb["order"]))
                    self.assertEqual(b.stereo, rb["stereo"])
                    a1, a2 = m.atoms[b.a], m.atoms[b.b]
                    dx, dy = a2.x - a1.x, a2.y - a1.y
                    length = math.hypot(dx, dy)
                    self.assertLessEqual(abs(length - rb["length_pt"]), COORD_TOL_PT)
                    ang = math.degrees(math.atan2(dy, dx))
                    self.assertLessEqual(
                        _angle_diff_deg(ang, rb["angle_deg"]),
                        ANGLE_TOL_DEG,
                        f"{key} bond ({b.a},{b.b}) angle {ang:.3f}° vs ref {rb['angle_deg']:.3f}°",
                    )
                    ang180 = ang % 180.0
                    if abs(ang180 - 180.0) < 1e-6:
                        ang180 = 0.0
                    got_angles_mod180.append(ang180)

                # Canonical orientation fingerprint (sorted bond angles mod 180°)
                got_sorted = sorted(got_angles_mod180)
                ref_sorted = sorted(float(v) for v in ref["sorted_bond_angles_mod180"])
                self.assertEqual(len(got_sorted), len(ref_sorted))
                for g_ang, r_ang in zip(got_sorted, ref_sorted):
                    self.assertLessEqual(_angle_diff_mod180(g_ang, r_ang), ANGLE_TOL_DEG)

                # Bounding box dimensions match within <= 0.10 pt
                xs = [a.x - cx for a in m.atoms]
                ys = [a.y - cy for a in m.atoms]
                got_w = max(xs) - min(xs)
                got_h = max(ys) - min(ys)
                self.assertLessEqual(abs(got_w - ref["bbox_size_pt"][0]), COORD_TOL_PT * 2.0)
                self.assertLessEqual(abs(got_h - ref["bbox_size_pt"][1]), COORD_TOL_PT * 2.0)

                # CIP stereochemistry preservation (input SMILES & round-trip CDXML wedges)
                exp_cip = cip_labels(ref["smiles"])
                self.assertEqual(exp_cip, ref["cip"])
                centers = _rendered_centers(m)
                got_cip = "".join(sorted(c for _, c in centers if c in ("R", "S")))
                self.assertEqual(
                    got_cip,
                    ref["rendered_cip"],
                    f"{key} rendered CIP {got_cip!r} != expected {ref['rendered_cip']!r}",
                )

    def test_chiral_enantiomer_pair_preserves_opposite_cip_roundtrip(self) -> None:
        """Both (S) and (R) 2-bromobutane preserve exact opposite CIP codes after 2D wedge depiction."""
        for smi, expected in (("CC[C@H](C)Br", "S"), ("CC[C@@H](C)Br", "R")):
            dep = depict(smi)
            self.assertEqual(cip_labels(smi), expected)
            centers = _rendered_centers(dep.mol2d)
            got = "".join(sorted(c for _, c in centers if c in ("R", "S")))
            self.assertEqual(got, expected, f"{smi}: got CIP {got!r} != {expected!r}")


if __name__ == "__main__":
    unittest.main()

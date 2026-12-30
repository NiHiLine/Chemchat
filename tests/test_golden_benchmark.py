"""Independent Objective Gate 6 Golden Regression Suite (W1.3).

100% self-contained inside `ChemChat1.0/tests/` (zero external fixture directory
paths, zero ChemDraw COM calls, zero network access, zero real-dir writes).

Structure:
  - Part 0: Auditor independence + conftest guard verification (`RealDirLeakGuard`, `OfflineSocketGuard`)
  - Part 1: Anti-False-Green Meta-Tests ("Seen Red" proof on exact Failed Cases 1-5 defects)
  - Part 2: Live Generator Golden Benchmark (`GF-01` ~ `GF-08`, Wave 1 + Wave 2 hard invariants)
  - Part 3: Wave 2 Red-to-Green Hard Assertions (all 5 Wave 2 geometric criteria enforced)
"""
from __future__ import annotations

import ast
import math
import pathlib
import socket
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat.cdxml import build_cdxml, write_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
    plan_catalytic_cycle,
)
from chemchat.layout import arrange
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MechAnnotationSpec,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.model import Atom2D, Mol2D
from chemchat.prepare import Unit
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionStepSpec,
    plan_reaction_layout,
)
from chemchat.scope import build_scope_cdxml, generate_scope_units
from chemchat.style_apply import apply_style_to_cdxml

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ Local Self-Contained Helpers

def _u_smi(smi: str, name: str = "", sub: str = "", *, partial_bonds=None) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name, sub=sub)
    else:
        dep = depict(smi, name=name, sub=sub)
    return Unit(dep.mol2d, smiles=smi, source="golden_test", query=name)


def _u_ph(name: str) -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _chiral_core_cdxml() -> str:
    """Self-contained chiral aromatic core with para-R site (zero external fixture dependency)."""
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CDXML BoundingBox="0 0 540 720" BondLength="14.4">'
        '<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
        '<fragment id="2">'
        '<n id="10" p="100.00 100.00"/>'
        '<n id="11" p="112.47 107.20"/>'
        '<n id="12" p="112.47 121.60"/>'
        '<n id="13" p="100.00 128.80"/>'
        '<n id="14" p="87.53 121.60"/>'
        '<n id="15" p="87.53 107.20"/>'
        '<n id="16" p="100.00 85.60" NodeType="GenericNickname" GenericNickname="R">'
        '<t id="66" p="100.00 85.60"><s font="3" size="10">R</s></t></n>'
        '<n id="17" p="100.00 143.20"/>'
        '<n id="18" p="112.47 150.40" Element="8" NumHydrogens="1"/>'
        '<n id="19" p="87.53 150.40"/>'
        '<b id="30" B="10" E="11" Order="2"/>'
        '<b id="31" B="11" E="12" Order="1"/>'
        '<b id="32" B="12" E="13" Order="2"/>'
        '<b id="33" B="13" E="14" Order="1"/>'
        '<b id="34" B="14" E="15" Order="2"/>'
        '<b id="35" B="15" E="10" Order="1"/>'
        '<b id="36" B="10" E="16" Order="1"/>'
        '<b id="37" B="13" E="17" Order="1"/>'
        '<b id="38" B="17" E="18" Order="1" Display="WedgeBegin"/>'
        '<b id="39" B="17" E="19" Order="1"/>'
        '</fragment></page></CDXML>'
    )


def _wrap_minimal_cdxml(
    body: str,
    *,
    root_attrs: str = (
        'BondLength="14.4" LineWidth="0.6" BoldWidth="2" BondSpacing="18" '
        'HashSpacing="2.5" MarginWidth="1.6" ChainAngle="120" '
        'LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10"'
    ),
    fonts: str = (
        '<font id="3" charset="iso-8859-1" name="Arial"/>'
        '<font id="4" charset="iso-8859-1" name="Times New Roman"/>'
        '<font id="5" charset="gb2312" name="Microsoft YaHei"/>'
    ),
    width_pages: int = 1,
    page_w: float = 540.0,
    page_h: float = 720.0,
) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
        f'<CDXML {root_attrs}>'
        f'<fonttable>{fonts}</fonttable>'
        f'<page id="1" BoundingBox="0 0 {page_w:.2f} {page_h:.2f}" '
        f'WidthPages="{width_pages}" HeightPages="1">{body}</page>'
        '</CDXML>'
    )


def _make_gf01_cdxml() -> str:
    rxn = ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u_smi("O=C(O)c1ccccc1O", "Salicylic acid")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                reagents_above=["Ac2O", "H2SO4"],
                conditions_below=["60 °C, 1 h"],
                yield_text="92%",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                reagents_above=["SOCl2", "cat. DMF"],
                conditions_below=["reflux, 2 h"],
                arrow_type="normal",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)NC", "Amide")],
                reagents_above=["MeNH2"],
                conditions_below=["DCM, 0 °C"],
                yield_text="85%",
            ),
        ]
    )
    _, full_cdxml, _ = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
    return full_cdxml


def _make_gf08_reversible_cdxml() -> str:
    """GF-08 专用含可逆双箭 `⇌` 的多步反应（与 GF-01 解耦，严守可逆双箭样式切换回归）。"""
    rxn = ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u_smi("O=C(O)c1ccccc1O", "Salicylic acid")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                reagents_above=["Ac2O", "H2SO4"],
                conditions_below=["60 °C, 1 h"],
                yield_text="92%",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                reagents_above=["SOCl2"],
                conditions_below=["reflux, 2 h"],
                arrow_type="reversible",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)NC", "Amide")],
                reagents_above=["MeNH2"],
                conditions_below=["DCM, 0 °C"],
                yield_text="85%",
            ),
        ]
    )
    _, full_cdxml, _ = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
    return full_cdxml


def _make_gf02_cdxml():
    sc_res = generate_scope_units(
        selection_cdxml=_chiral_core_cdxml(),
        substituents={"R": ["H", "Me", "OMe", "F", "Cl", "CF3"]},
        label_start="3a",
        yields=["91%", "88%", "94%", "85%", "82%", "79%"],
        show_ee=True,
    )
    return build_scope_cdxml(sc_res.units, cols=3, style="ACS 1996")


def _make_gf03_cdxml() -> str:
    sc = MechanismScheme(
        stages=[
            MechStageSpec(
                "s0",
                "species",
                [_u_smi("C[C:1](C)(C)[Br:2]", "叔丁基溴")],
                label="SN1 / E1 起始底物",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=2,
                    ),
                ],
            ),
            MechStageSpec("cat", "species", [_u_smi("C[C+](C)C", "碳正离子")], label="碳正离子中间体"),
            MechStageSpec("p_sn1", "species", [_u_smi("CC(C)(C)O", "叔丁醇")], label="SN1 产物 (H2O)"),
            MechStageSpec("p_e1", "species", [_u_smi("CC(=C)C", "异丁烯")], label="E1 消除产物"),
        ],
        arrows=[
            MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["慢 (RDS)"]),
            MechArrowSpec("cat", "p_sn1", reagents_above=["H2O", "- H+"], conditions_below=["SN1 路径"], branch="SN1"),
            MechArrowSpec("cat", "p_e1", reagents_above=["- H+"], conditions_below=["E1 路径"], branch="E1"),
        ],
        layout="branched",
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf04_homolysis_cdxml() -> str:
    rad_u1 = _u_smi("[Br:1]", "Br radical")
    rad_u1.mol.atoms[0].radical = 1
    sc = MechanismScheme(
        stages=[
            MechStageSpec(
                "br2",
                "species",
                [_u_smi("[Br:1][Br:2]", "Br2")],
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
            MechStageSpec("rad", "species", [rad_u1], unit_coeffs=[2], label="溴自由基"),
        ],
        arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
        layout="linear",
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf04_resonance_cdxml() -> str:
    sc = MechanismScheme(
        stages=[
            MechStageSpec(
                "res",
                "resonance",
                [_u_smi("[CH2-:1][C:2](=[O:3])C", "Enolate A"), _u_smi("[CH2:1]=[C:2]([O-:3])C", "Enolate B")],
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
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf05_cdxml(*, expand_walden_3d: bool = True) -> str:
    sc = MechanismScheme(
        stages=[
            MechStageSpec(
                "s1",
                "species",
                [_u_smi("[OH-:1]", "OH-"), _u_smi("[CH3:2][Br:3]", "CH3Br")],
                label="SN2 反应物",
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
                    _u_smi(
                        "[OH-:1].[CH3:2][Br:3]",
                        "TS",
                        partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                    )
                ],
                label="SN2 过渡态",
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
                [_u_smi("[CH3:2][OH:1]", "CH3OH"), _u_smi("[Br-:3]", "Br-")],
                label="SN2 产物",
            ),
        ],
        arrows=[MechArrowSpec("s1", "ts", reagents_above=["H2O"]), MechArrowSpec("ts", "s2")],
        layout="linear",
        expand_walden_3d=expand_walden_3d,
    )
    return plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf06_cdxml() -> str:
    sc = CatalyticCycleScheme(
        nodes=[
            CycleNodeSpec(_u_ph("Pd(0)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(Br)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(R)L2")),
        ],
        edges=[
            CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", text="Ar-Br")]),
            CycleEdgeSpec(
                label="转金属",
                entering=[CycleBranchSpec("in", text="R-B(OH)2, Base")],
                leaving=[CycleBranchSpec("out", text="B(OH)2Br")],
            ),
            CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", text="Ar-R")]),
        ],
        center_label="Suzuki 偶联",
        center_sublabel="Pd(0)/Pd(II)",
    )
    return plan_catalytic_cycle(sc, page_w=540.0, style="ACS 1996").cdxml


def _make_gf07_cdxml() -> str:
    sc = CatalyticCycleScheme(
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
                        entering=[CycleBranchSpec("in", text="Me-BF3K")],
                        leaving=[CycleBranchSpec("out", text="Me•")],
                    ),
                    CycleEdgeSpec(label="SET 再生"),
                ],
            ),
            CycleSubLoopSpec(
                id="ni",
                direction="cw",
                center_label="镍催化循环",
                center_sublabel="Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                nodes=[
                    CycleNodeSpec(_u_ph("Ni(0)L2")),
                    CycleNodeSpec(_u_ph("Ph-Ni(II)(I)L2")),
                    CycleNodeSpec(_u_ph("Ph-Ni(III)(Me)(I)L2")),
                    CycleNodeSpec(_u_ph("Ni(I)(I)L2")),
                ],
                edges=[
                    CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u_smi("Ic1ccccc1", "碘苯")])]),
                    CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="Me•")]),
                    CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u_smi("Cc1ccccc1", "甲苯")])]),
                    CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="I-")]),
                ],
            ),
        ],
        bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=3, label="SET (e-)")],
    )
    return plan_catalytic_cycle(sc, page_w=540.0, style="ACS 1996").cdxml


# ================================================================== Part 0: Guard & Independence

class TestGate6Infrastructure(unittest.TestCase):
    def test_golden_auditor_is_independent_of_layout_engines(self) -> None:
        auditor_path = pathlib.Path(__file__).resolve().parent / "golden_auditor.py"
        tree = ast.parse(auditor_path.read_text(encoding="utf-8"), filename=str(auditor_path))
        forbidden = {
            "chemchat.cycle",
            "chemchat.mechanism",
            "chemchat.reactions",
            "chemchat.scope",
            "chemchat.linter",
            "chemchat.style_apply",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertFalse(alias.name.startswith(bad), f"Forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    self.assertFalse(mod.startswith(bad), f"Forbidden import from {mod}")

    def test_real_dir_leak_guard_detects_writes_and_allows_clean_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            guarded = pathlib.Path(tmp) / "ChemChat"
            guarded.mkdir()
            # Clean run passes
            with test_conftest.RealDirLeakGuard([guarded]):
                _ = list(guarded.iterdir())
            # Unintended write fails immediately
            with self.assertRaises(test_conftest.RealDirLeakError):
                with test_conftest.RealDirLeakGuard([guarded]):
                    (guarded / "leak.json").write_text("{}", encoding="utf-8")

    def test_offline_socket_guard_blocks_network_calls(self) -> None:
        with test_conftest.OfflineSocketGuard() as guard:
            with self.assertRaises(test_conftest.OfflineNetworkBlockedError):
                socket.create_connection(("example.com", 80), timeout=0.1)
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with self.assertRaises(test_conftest.OfflineNetworkBlockedError):
                    s.connect(("192.0.2.1", 443))
            finally:
                s.close()
            self.assertEqual(len(guard.blocked_attempts), 2)


# ================================================================== Part 1: Anti-False-Green ("Seen Red")

class TestAntiFalseGreenSeenRed(unittest.TestCase):
    """Prove every auditor & linter check turns RED on exact reproduced defects from Failed Cases 1-5."""

    def test_case1_90deg_flipped_benzene_rings_caught(self) -> None:
        # Construct Salicylic acid fragment and an identical copy rotated by 90 degrees
        dep = depict("O=C(O)c1ccccc1O")
        m = dep.mol2d

        def _frag_xml(fid: int, rot_deg: float, dx: float) -> ET.Element:
            rad = math.radians(rot_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            nodes = []
            for i, a in enumerate(m.atoms, start=1):
                rx = a.x * ca - a.y * sa + dx
                ry = a.x * sa + a.y * ca + 100.0
                el = f' Element="{a.z}"' if a.z != 6 else ""
                nodes.append(f'<n id="{fid * 100 + i}" p="{rx:.2f} {ry:.2f}"{el}/>')
            bonds = [
                f'<b id="{fid * 100 + 50 + k}" B="{fid * 100 + b.a + 1}" E="{fid * 100 + b.b + 1}" Order="{b.order}"/>'
                for k, b in enumerate(m.bonds, start=1)
            ]
            return ET.fromstring(f'<fragment id="{fid}">{"".join(nodes)}{"".join(bonds)}</fragment>')

        frag_0 = _frag_xml(1, 0.0, 100.0)
        frag_0_copy = _frag_xml(2, 0.0, 220.0)
        frag_90 = _frag_xml(3, 90.0, 220.0)

        rep_same = ga.audit_mcs_orientation_delta(frag_0, frag_0_copy, max_delta_deg=2.0)
        self.assertTrue(rep_same.passed, rep_same)
        self.assertLessEqual(rep_same.delta_deg, 0.5)

        rep_flip = ga.audit_mcs_orientation_delta(frag_0, frag_90, max_delta_deg=2.0)
        self.assertFalse(rep_flip.passed, "Must catch 90° flipped benzene ring!")
        self.assertAlmostEqual(rep_flip.delta_deg, 90.0, delta=1.5)

    def test_case2_text_overlaps_bridge_tilt_and_scheme_explosion_caught(self) -> None:
        # Reproduce Case 2:
        #  - 45.24 pt² overlap (two Mech-tagged labels on top of each other, even with stale tiny XML BoundingBox!)
        #  - 7.31 pt² overlap (partially colliding CJK labels)
        #  - -13.15° tilted straight SET bridge arrow
        #  - broken <group> self-referencing <scheme> with 4 steps for 1 arrow + curved arrow leak
        dy_tilt = -100.0 * math.tan(math.radians(13.15))
        body = (
            '<group id="10">'
            '<objecttag id="11" Name="ChemChat_Mech" Value="cycle_block"/>'
            # Pair A (~45 pt² overlap; fake tiny BoundingBox="0 0 1 1" proves auditor uses real metrics!)
            '<t id="20" p="150.00 100.00" BoundingBox="0 0 1 1" Justification="Center">'
            '<s font="5" size="10">氧化加成</s><s font="3" size="10"> (OA)</s>'
            '<objecttag id="21" Name="ChemChat_Mech" Value="cycle_label"/></t>'
            '<t id="22" p="155.00 103.00" BoundingBox="0 0 1 1" Justification="Center">'
            '<s font="5" size="10">还原消除</s><s font="3" size="10"> (RE)</s>'
            '<objecttag id="23" Name="ChemChat_Mech" Value="cycle_label"/></t>'
            # Pair B (~7.3 pt² overlap: 40pt wide labels overlapping ~3.0 pt x 2.5 pt -> ~7.5 pt²)
            '<t id="24" p="300.00 180.00" Justification="Left"><s font="5" size="9">光氧化</s></t>'
            '<t id="25" p="324.00 186.50" Justification="Left"><s font="5" size="9">还原猝灭</s></t>'
            # Tilted bridge arrow (-13.15°)
            f'<arrow id="30" Tail3D="180.00 200.00 0" Head3D="280.00 {200.0 + dy_tilt:.2f} 0" ArrowheadHead="Full"/>'
            # Curved fishhook arrow leaked into <scheme>
            '<arrow id="31" Tail3D="120 120 0" Head3D="140 120 0" Center3D="130 135 0" AngularSize="-60" ArrowheadHead="HalfLeft"/>'
            # Broken self-referencing <scheme> explosion (3 steps > 1 reaction arrow, self-ref id=10, curved arrow id=31)
            '<scheme id="40">'
            '<step id="41" ReactionStepReactants="10" ReactionStepProducts="10" ReactionStepArrows="30"/>'
            '<step id="42" ReactionStepReactants="20" ReactionStepProducts="22" ReactionStepArrows="31"/>'
            '<step id="43" ReactionStepReactants="24" ReactionStepProducts="25" ReactionStepArrows="30"/>'
            '</scheme>'
            '</group>'
        )
        cdxml = _wrap_minimal_cdxml(body)

        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.5)
        self.assertFalse(ov.passed, "Must catch Case 2 pairwise text overlaps")
        self.assertGreaterEqual(len(ov.overlaps), 2)
        self.assertGreater(ov.max_overlap_area_pt2, 20.0)

        # Un-blinded linter MUST also catch text_text_overlap on ChemChat_Mech labels!
        lint_rep = lint_cdxml(cdxml, rules=["overlap"])
        codes = [i.code for i in lint_rep.issues]
        self.assertIn("text_text_overlap", codes, f"Un-blinded linter must catch ChemChat_Mech text overlap: {lint_rep.issues}")

        tilt = ga.audit_straight_arrow_tilt(cdxml, arrow_ids=["30"], max_tilt_deg=0.5)
        self.assertFalse(tilt.passed)
        self.assertAlmostEqual(tilt.max_tilt_deg, 13.15, delta=0.1)

        sch = ga.audit_scheme_hygiene(cdxml)
        self.assertFalse(sch.passed)
        self.assertGreaterEqual(len(sch.violations), 3)

    def test_case3_60deg_quat_carbon_inverted_sn1_and_missing_cjk_font_caught(self) -> None:
        # 60° acute quaternary carbon (bonds at 0°, 60°, 150°, 240°) + inverted SN₁ + missing CJK font
        bl = 14.4
        angles = (0.0, 60.0, 150.0, 240.0)
        nodes = ['<n id="10" p="100.00 100.00"/>']
        bonds = []
        for idx, deg in enumerate(angles, start=11):
            x = 100.0 + bl * math.cos(math.radians(deg))
            y = 100.0 + bl * math.sin(math.radians(deg))
            el = ' Element="35"' if idx == 14 else ""
            nodes.append(f'<n id="{idx}" p="{x:.2f} {y:.2f}"{el}/>')
            bonds.append(f'<b id="{idx + 20}" B="10" E="{idx}" Order="1"/>')
        body = (
            f'<fragment id="5">{"".join(nodes)}{"".join(bonds)}</fragment>'
            '<t id="50" p="100.00 150.00" Justification="Center">'
            '<s font="3" size="10" face="0">SN</s>'
            '<s font="3" size="10" face="32">1</s>'
            '<s font="3" size="10" face="0"> 机理mixed123</s>'
            '</t>'
        )
        # Deliberately omit CJK font from <fonttable>
        cdxml = _wrap_minimal_cdxml(
            body,
            fonts='<font id="3" charset="iso-8859-1" name="Arial"/>',
        )

        qc = ga.audit_quaternary_carbon_min_angle(cdxml, min_angle_deg=85.0)
        self.assertFalse(qc.passed)
        self.assertAlmostEqual(qc.min_observed_angle_deg or 0.0, 60.0, delta=0.5)

        chem = ga.audit_chemical_notation(cdxml)
        self.assertFalse(chem.passed)
        self.assertTrue(any("inverted SN subscript" in v for v in chem.violations), chem.violations)

        cjk = ga.audit_cjk_font_hygiene(cdxml)
        self.assertFalse(cjk.passed)
        self.assertTrue(cjk.has_cjk)
        self.assertTrue(any("no sans-serif CJK font" in v for v in cjk.violations), cjk.violations)
        self.assertTrue(any("mixes CJK and Latin" in v for v in cjk.violations), cjk.violations)

    def test_case4_dual_radical_dot_starved_br2_bond_and_split_hnu_caught(self) -> None:
        # Br—Br with 14.4 pt distance (starved visible bond < 10 pt),
        # dual radical dot (<n Radical="Doublet"> + SymbolType="Electron" + standalone <t>•</t>),
        # and split Arial 'h' + Times 'ν'
        body = (
            '<fragment id="5">'
            '<n id="10" p="100.00 100.00" Element="35"/>'
            '<n id="11" p="114.40 100.00" Element="35"/>'
            '<b id="12" B="10" E="11" Order="1"/>'
            '</fragment>'
            '<fragment id="6">'
            '<n id="20" p="220.00 100.00" Element="35" Radical="Doublet"/>'
            '</fragment>'
            '<graphic id="21" BoundingBox="226.00 94.00 224.00 94.00" GraphicType="Symbol" SymbolType="Electron">'
            '<represent attribute="Radical" object="20"/></graphic>'
            '<t id="22" p="227.00 97.00" Justification="Center"><s font="3" size="11" face="1">•</s></t>'
            '<t id="23" p="160.00 85.00" Justification="Center">'
            '<s font="3" size="10" face="0">h</s><s font="4" size="10" face="2">ν</s>'
            '</t>'
        )
        cdxml = _wrap_minimal_cdxml(body)

        rad = ga.audit_radical_dedup(cdxml, radius_pt=15.0)
        self.assertFalse(rad.passed)
        self.assertEqual(len(rad.violations), 1)

        vis = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
        self.assertFalse(vis.passed)
        self.assertEqual(len(vis.violations), 1)
        self.assertLess(vis.min_visible_pt or 99.0, 10.0)

        chem = ga.audit_chemical_notation(cdxml)
        self.assertFalse(chem.passed)
        self.assertTrue(any("split 'h'+'ν'" in v for v in chem.violations), chem.violations)

    def test_case5_starved_h3c_oh_bracket_asymmetry_width_pages_2_and_ascii_minus_caught(self) -> None:
        # Starved H3C—OH (14.4 pt), 3.78x bracket-to-arrow gap asymmetry (gap_L=8.0, gap_R=30.24),
        # WidthPages="2" for 320 pt content, ASCII '-' charge superscript, and wrong root style attrs
        body = (
            '<fragment id="5">'
            '<n id="10" p="80.00 100.00" NumHydrogens="3"><t id="15" p="80 103"><s font="3" size="10" face="96">H3C</s></t></n>'
            '<n id="11" p="94.40 100.00" Element="8" NumHydrogens="1"><t id="16" p="94.4 103"><s font="3" size="10" face="96">OH</s></t></n>'
            '<b id="12" B="10" E="11" Order="1"/>'
            '</fragment>'
            '<arrow id="30" Tail3D="120.00 100.00 0" Head3D="172.00 100.00 0" ArrowheadHead="Full"/>'
            '<graphic id="31" BoundingBox="180.00 75.00 260.00 125.00" GraphicType="Bracket" BracketType="SquarePair"/>'
            '<arrow id="32" Tail3D="290.24 100.00 0" Head3D="342.24 100.00 0" ArrowheadHead="Full"/>'
            '<t id="33" p="268.00 82.00" Justification="Left"><s font="3" size="10" face="64">-</s></t>'
        )
        cdxml = _wrap_minimal_cdxml(
            body,
            root_attrs='BondLength="18.0" LineWidth="0.6" LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10"',
            width_pages=2,
        )

        vis = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
        self.assertFalse(vis.passed)

        bsym = ga.audit_bracket_arrow_symmetry(cdxml, max_ratio=1.35)
        self.assertFalse(bsym.passed)
        self.assertAlmostEqual(bsym.max_ratio or 0.0, 3.78, delta=0.05)

        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertFalse(pb.passed)
        self.assertTrue(any("WidthPages=2" in v for v in pb.violations), pb.violations)

        chem = ga.audit_chemical_notation(cdxml)
        self.assertFalse(chem.passed)
        self.assertTrue(any("ASCII hyphen" in v for v in chem.violations), chem.violations)

        ra = ga.audit_root_style_attrs(cdxml, "acs")
        self.assertFalse(ra.passed)
        self.assertTrue(any("BondLength" in m for m in ra.mismatches), ra.mismatches)
        self.assertTrue(any("BondSpacing" in m for m in ra.mismatches), ra.mismatches)

    def test_wave3_six_new_auditors_seen_red_on_exact_defects(self) -> None:
        # 1. Charge symbol occluded inside HO label + missing charge symbol
        bad_chg = _wrap_minimal_cdxml(
            '<fragment id="1">'
            '<n id="10" p="80.00 80.00" Element="8" NumHydrogens="1" Charge="-1">'
            '<t id="11" p="76.40 83.60" Justification="Left"><s font="3" size="10" face="96">HO</s></t></n>'
            '<graphic id="12" BoundingBox="80.00 79.00 75.50 79.00" GraphicType="Symbol" SymbolType="Minus">'
            '<represent attribute="Charge" object="10"/></graphic>'
            '</fragment>'
            '<fragment id="2"><n id="20" p="140.00 80.00" Element="35" Charge="-1"/></fragment>'
        )
        rep_chg = ga.audit_charge_symbols_and_occlusion(bad_chg)
        self.assertFalse(rep_chg.passed)
        self.assertEqual(len(rep_chg.violations), 2)

        # 2. Asymmetric / colliding '+' sign between two fragments
        bad_plus = _wrap_minimal_cdxml(
            '<fragment id="1"><n id="10" p="80.00 80.00" Element="8" NumHydrogens="1"/></fragment>'
            '<t id="15" p="92.00 83.60" Justification="Center"><s font="3" size="10">+</s></t>'
            '<fragment id="2"><n id="20" p="140.00 80.00" Element="35"/></fragment>'
        )
        rep_plus = ga.audit_plus_sign_alignment(bad_plus)
        self.assertFalse(rep_plus.passed, rep_plus)

        # 3. Delta label overlapping / too close to explicit H atom
        bad_delta = _wrap_minimal_cdxml(
            '<fragment id="1"><n id="10" p="120.00 80.00" Element="1" NumHydrogens="0"/></fragment>'
            '<t id="15" p="120.00 86.00" Justification="Center"><s font="3" size="9">δ+</s>'
            '<objecttag id="16" Name="ChemChat_Mech" Value="delta:delta_plus"/></t>'
        )
        rep_delta = ga.audit_delta_clearance(bad_delta, min_clearance_pt=2.5)
        self.assertFalse(rep_delta.passed, rep_delta)

        # 4. Misaligned caption row baselines (3.5 pt spread) & huge 35 pt gap
        bad_cap = _wrap_minimal_cdxml(
            '<fragment id="1"><n id="10" p="80.00 80.00"/><n id="11" p="94.40 80.00"/><b id="12" B="10" E="11" Order="1"/></fragment>'
            '<fragment id="2"><n id="20" p="200.00 80.00"/><n id="21" p="214.40 80.00"/><b id="22" B="20" E="21" Order="1"/></fragment>'
            '<t id="30" p="87.20 132.00" Justification="Center"><s font="3" size="10">Species A</s></t>'
            '<t id="31" p="207.20 128.50" Justification="Center"><s font="3" size="10">Species B</s></t>'
        )
        rep_cap = ga.audit_caption_row_baseline(bad_cap, max_baseline_diff_pt=1.5, max_gap_bl=2.2)
        self.assertFalse(rep_cap.passed, rep_cap)

        # 5. Drifted 6-membered ring cores on same scope row (4.0 pt vertical drift)
        def _hex(fid: int, base_id: int, ox: float, oy: float) -> str:
            pts = [
                (ox, oy - 14.4), (ox + 12.47, oy - 7.2), (ox + 12.47, oy + 7.2),
                (ox, oy + 14.4), (ox - 12.47, oy + 7.2), (ox - 12.47, oy - 7.2),
            ]
            ns = "".join(f'<n id="{base_id + k}" p="{x:.2f} {y:.2f}"/>' for k, (x, y) in enumerate(pts))
            bs = "".join(
                f'<b id="{base_id + 10 + k}" B="{base_id + k}" E="{base_id + ((k + 1) % 6)}" Order="{2 if k % 2 == 0 else 1}"/>'
                for k in range(6)
            )
            return f'<fragment id="{fid}">{ns}{bs}</fragment>'

        bad_scope = _wrap_minimal_cdxml(_hex(1, 10, 100.0, 100.0) + _hex(2, 40, 220.0, 104.0))
        rep_scope = ga.audit_scope_row_core_alignment(bad_scope, max_y_diff_pt=1.0)
        self.assertFalse(rep_scope.passed, rep_scope)
        self.assertAlmostEqual(rep_scope.max_y_spread_pt or 0.0, 4.0, delta=0.1)

        # 6. Stoichiometry & cycle consistency violations (wrong element count, forbidden token, missing wedge)
        bad_stoich = _wrap_minimal_cdxml(
            '<fragment id="1"><n id="10" p="80.00 80.00" Element="35"/></fragment>'
            '<t id="20" p="80.00 100.00"><s font="3" size="10">− Br−</s></t>'
        )
        rep_st = ga.audit_stoich_and_cycle_consistency(
            bad_stoich,
            expected_element_counts={"Br": 4},
            forbidden_tokens=("Br",),
            required_tokens=("I−",),
            min_wedge_bonds=2,
        )
        self.assertFalse(rep_st.passed)
        self.assertGreaterEqual(len(rep_st.violations), 4)

    def test_wave3_text_arrow_clearance_seen_red_and_multiline_token_compat(self) -> None:
        # Seen-Red 1: exact GF-07 smoke_w3_r3 regression where '还原消除' sits directly on the leaving arc to 甲苯
        bad_arc_cross = _wrap_minimal_cdxml(
            '<arrow id="471" BoundingBox="301.62 182.40 332.11 195.33" FillType="None" '
            'ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250" '
            'AngularSize="84.0" Head3D="305.62 190.15 0.0" Tail3D="328.11 191.33 0.0" '
            'Center3D="316.21 203.23 0.0" MajorAxisEnd3D="333.04 203.23 0.0" MinorAxisEnd3D="316.21 220.06 0.0"/>'
            '<t id="489" p="313.62 189.43" Justification="Right">'
            '<s font="5" size="8.0" face="0">还原消除</s></t>'
        )
        rep_bad = ga.audit_text_arrow_clearance(bad_arc_cross, pad=1.5)
        self.assertFalse(rep_bad.passed, "Must catch 还原消除 crossing leaving curved arrow!")
        self.assertEqual(rep_bad.min_clearance_pt, 0.0)
        self.assertEqual(len(rep_bad.violations), 1)
        self.assertEqual(rep_bad.violations[0].text_id, "489")
        self.assertEqual(rep_bad.violations[0].arrow_id, "471")
        self.assertEqual(rep_bad.violations[0].arrow_kind, "curved")

        # Seen-Red 2: straight arrow crossing standalone label
        bad_straight_cross = _wrap_minimal_cdxml(
            '<arrow id="50" Tail3D="100.00 100.00 0.0" Head3D="220.00 100.00 0.0" ArrowheadHead="Full"/>'
            '<t id="51" p="160.00 102.00" Justification="Center"><s font="3" size="8.0">SET (e−)</s></t>'
        )
        rep_str = ga.audit_text_arrow_clearance(bad_straight_cross, pad=1.5)
        self.assertFalse(rep_str.passed)
        self.assertEqual(rep_str.min_clearance_pt, 0.0)

        # Clean case: well-separated label passes
        good_clear = _wrap_minimal_cdxml(
            '<arrow id="60" Tail3D="100.00 100.00 0.0" Head3D="220.00 100.00 0.0" ArrowheadHead="Full"/>'
            '<t id="61" p="160.00 88.00" Justification="Center"><s font="3" size="8.0">SET (e−)</s></t>'
        )
        rep_good = ga.audit_text_arrow_clearance(good_clear, pad=1.5)
        self.assertTrue(rep_good.passed, rep_good)
        self.assertGreater(rep_good.min_clearance_pt or 0.0, 5.0)

        # Multi-line wrapped token compatibility in audit_stoich_and_cycle_consistency
        wrapped_sub = _wrap_minimal_cdxml(
            '<t id="70" p="200.00 100.00" Justification="Center"><s font="3" size="8.0">Ni(0)/Ni(I)/</s></t>'
            '<t id="71" p="200.00 113.00" Justification="Center"><s font="3" size="8.0">Ni(II)/Ni(III)</s></t>'
        )
        rep_wrap_ok = ga.audit_stoich_and_cycle_consistency(
            wrapped_sub,
            required_tokens=("Ni(0)/Ni(I)/Ni(II)/Ni(III)",),
        )
        self.assertTrue(rep_wrap_ok.passed, rep_wrap_ok)
        rep_wrap_miss = ga.audit_stoich_and_cycle_consistency(
            wrapped_sub,
            required_tokens=("Pd(0)/Pd(II)",),
        )
        self.assertFalse(rep_wrap_miss.passed)


# ================================================================== Part 2: Live Golden Benchmark (GF-01 ~ GF-08)

class TestGoldenBenchmarkFixtures(unittest.TestCase):
    """End-to-end Gate 6 regression across all 8 canonical fixtures (`GF-01` ~ `GF-08`)."""

    def setUp(self) -> None:
        self._dir_guard = test_conftest.RealDirLeakGuard().start()
        self._net_guard = test_conftest.OfflineSocketGuard().start()

    def tearDown(self) -> None:
        self._net_guard.stop()
        self._dir_guard.assert_clean()

    def test_gf01_multistep_wrapped_reaction(self) -> None:
        cdxml = _make_gf01_cdxml()
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        sch = ga.audit_scheme_hygiene(cdxml)
        self.assertTrue(sch.passed, sch.violations)
        self.assertGreaterEqual(sch.scheme_count, 1)
        self.assertEqual(sch.step_count, 3)
        self.assertTrue(ga.audit_chemical_notation(cdxml).passed)
        self.assertEqual(lint_cdxml(cdxml).issues, [])
        cap01 = ga.audit_caption_row_baseline(cdxml, max_baseline_diff_pt=1.5, max_gap_bl=2.2)
        self.assertTrue(cap01.passed, cap01)
        st01 = ga.audit_stoich_and_cycle_consistency(cdxml, required_tokens=("SOCl2", "cat. DMF"))
        self.assertTrue(st01.passed, st01)
        # Step 2 (SOCl2) is now a single unidirectional arrow (total 3 straight reaction arrows, not 4)
        self.assertEqual(sch.reaction_arrow_count, 3)

        # All consecutive shared-core fragment pairs keep orientation delta <= 2.0°
        root = ga.parse_cdxml_root(cdxml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 4)
        for idx in range(len(frags) - 1):
            mcs = ga.audit_mcs_orientation_delta(frags[idx], frags[idx + 1], max_delta_deg=2.0)
            self.assertTrue(mcs.passed, f"GF-01 pair {idx}->{idx + 1} drifted: {mcs}")

        # Every 6-membered aromatic ring has vertical edges at 90° ± 1°
        rings_checked = 0
        for frag in frags:
            pos: dict[str, tuple[float, float]] = {}
            for n in frag.findall("n"):
                nid = n.get("id")
                p = n.get("p")
                if nid and p:
                    parts = p.split()
                    pos[nid] = (float(parts[0]), float(parts[1]))
            adj: dict[str, dict[str, str]] = {nid: {} for nid in pos}
            for b in frag.findall("b"):
                u, v = b.get("B") or "", b.get("E") or ""
                if u in adj and v in adj and u != v:
                    order = (b.get("Order") or "1").strip()
                    adj[u][v] = order
                    adj[v][u] = order

            cycles6: set[tuple[str, ...]] = set()

            def _dfs_6(start: str, cur: str, path: list[str]) -> None:
                if len(path) == 6:
                    if start in adj[cur]:
                        cycles6.add(tuple(sorted(path)))
                    return
                for nb in adj[cur]:
                    if nb not in path and nb >= start:
                        _dfs_6(start, nb, path + [nb])

            for start_id in sorted(pos):
                _dfs_6(start_id, start_id, [start_id])

            for cyc in sorted(cycles6):
                cset = set(cyc)
                orders = [
                    adj[u][v]
                    for u in cyc
                    for v in adj[u]
                    if v in cset and u < v
                ]
                if not (orders.count("2") >= 2 or orders.count("1.5") == 6):
                    continue
                rings_checked += 1
                vert_edges: list[float] = []
                for u in cyc:
                    for v in adj[u]:
                        if v in cset and u < v:
                            dx = pos[v][0] - pos[u][0]
                            dy = pos[v][1] - pos[u][1]
                            ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
                            if abs(ang - 90.0) <= 15.0:
                                vert_edges.append(ang)
                self.assertEqual(len(vert_edges), 2, f"Expected 2 vertical ring edges in {frag.get('id')}: {vert_edges}")
                for ang in vert_edges:
                    self.assertAlmostEqual(ang, 90.0, delta=1.0, msg=f"Ring edge {ang}° != 90° ± 1°")
        self.assertEqual(rings_checked, 4)

    def test_gf02_substrate_scope_grid(self) -> None:
        cdxml, plan = _make_gf02_cdxml()
        self.assertEqual(len(plan.placed), 6)
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        ov = ga.audit_pairwise_text_overlaps(cdxml)
        self.assertTrue(ov.passed, ov.overlaps)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)

        # Core orientation locked <= 1.0° across all 6 substrates
        root = ga.parse_cdxml_root(cdxml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 6)
        for idx, frag in enumerate(frags[1:], start=1):
            mcs = ga.audit_mcs_orientation_delta(frags[0], frag, max_delta_deg=1.0)
            self.assertTrue(mcs.passed, f"Substrate #{idx} core drifted: {mcs}")

        # Same-row name_y / sub_y uniform alignment (< 0.01 pt)
        row0 = plan.placed[:3]
        row1 = plan.placed[3:]
        for r_idx, row in enumerate((row0, row1)):
            ny = [pl.cell.name_y for pl in row]
            sy = [pl.cell.sub_y for pl in row]
            self.assertLess(max(ny) - min(ny), 0.01, f"Row {r_idx} name_y drift")
            self.assertLess(max(sy) - min(sy), 0.01, f"Row {r_idx} sub_y drift")

        # Same-row shared core y-alignment <= 1.0 pt & condensed CF3 (only 1 Element="9" across all 6 substrates)
        core_align = ga.audit_scope_row_core_alignment(cdxml, max_y_diff_pt=1.0)
        self.assertTrue(core_align.passed, core_align)
        self.assertEqual(core_align.rows_checked, 2)
        st02 = ga.audit_stoich_and_cycle_consistency(
            cdxml,
            expected_fragment_count=6,
            max_element_counts={"F": 1},
            required_tokens=("CF3",),
        )
        self.assertTrue(st02.passed, st02)

        self.assertEqual(lint_cdxml(cdxml).issues, [])

    def test_gf03_branched_sn1_e1_cjk_mechanism(self) -> None:
        cdxml = _make_gf03_cdxml()
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        cjk = ga.audit_cjk_font_hygiene(cdxml)
        self.assertTrue(cjk.has_cjk)
        self.assertTrue(cjk.passed, cjk.violations)
        chem = ga.audit_chemical_notation(cdxml)
        self.assertTrue(chem.passed, chem.violations)
        sch = ga.audit_scheme_hygiene(cdxml)
        self.assertTrue(sch.passed, sch.violations)
        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(lint_cdxml(cdxml).issues, [])
        chg03 = ga.audit_charge_symbols_and_occlusion(cdxml)
        self.assertTrue(chg03.passed, chg03)
        st03 = ga.audit_stoich_and_cycle_consistency(
            cdxml,
            required_tokens=("碳正离子中间体", "H2O"),
            forbidden_tokens=("SN1 碳正离子中间体",),
        )
        self.assertTrue(st03.passed, st03)

        # Acyclic quaternary carbon min bond angle >= 85.0° (>= 2 checked)
        qc = ga.audit_quaternary_carbon_min_angle(cdxml, min_angle_deg=85.0)
        self.assertTrue(qc.passed, qc)
        self.assertGreaterEqual(qc.quaternary_carbons_checked, 2)

        # Branched fork geometry: 2 outgoing fork arrows
        root = ga.parse_cdxml_root(cdxml)
        straight_arrows = [
            ar for ar in root.iter("arrow")
            if ar.get("AngularSize") is None and ar.get("Tail3D") and ar.get("Head3D")
        ]
        self.assertEqual(len(straight_arrows), 3)
        fork_arrows = sorted(
            straight_arrows,
            key=lambda ar: float((ar.get("Tail3D") or "0 0").split()[0]),
        )[1:]
        vecs: list[tuple[float, float]] = []
        lengths: list[float] = []
        tail_ys: list[float] = []
        for ar in fork_arrows:
            tx, ty = (float(v) for v in (ar.get("Tail3D") or "").split()[:2])
            hx, hy = (float(v) for v in (ar.get("Head3D") or "").split()[:2])
            dx, dy = hx - tx, hy - ty
            length = math.hypot(dx, dy)
            vecs.append((dx / length, dy / length))
            lengths.append(length)
            tail_ys.append(ty)
        dot = max(-1.0, min(1.0, vecs[0][0] * vecs[1][0] + vecs[0][1] * vecs[1][1]))
        included_deg = math.degrees(math.acos(dot))
        self.assertGreaterEqual(included_deg, 50.0)
        self.assertLessEqual(included_deg, 80.0)
        self.assertLessEqual(abs(lengths[0] - lengths[1]), 1.0)
        self.assertGreaterEqual(abs(tail_ys[0] - tail_ys[1]), 2.0)

    def test_gf04_radical_homolysis_and_enolate_resonance(self) -> None:
        for label, cdxml in (
            ("homolysis", _make_gf04_homolysis_cdxml()),
            ("resonance", _make_gf04_resonance_cdxml()),
        ):
            with self.subTest(case=label):
                self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
                cjk = ga.audit_cjk_font_hygiene(cdxml)
                self.assertTrue(cjk.passed, cjk.violations)
                chem = ga.audit_chemical_notation(cdxml)
                self.assertTrue(chem.passed, chem.violations)
                sch = ga.audit_scheme_hygiene(cdxml)
                self.assertTrue(sch.passed, sch.violations)
                ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
                self.assertTrue(ov.passed, ov.overlaps)
                pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
                self.assertTrue(pb.passed, pb)
                self.assertEqual(lint_cdxml(cdxml).issues, [])

                if label == "homolysis":
                    rad = ga.audit_radical_dedup(cdxml, radius_pt=15.0)
                    self.assertTrue(rad.passed, rad)
                    self.assertEqual(rad.standalone_dots, 0)
                    self.assertEqual(rad.native_radicals, 1)
                    self.assertEqual(rad.electron_graphics, 1)

                    vis = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
                    self.assertTrue(vis.passed, vis)

                    plus04 = ga.audit_plus_sign_alignment(cdxml)
                    self.assertTrue(plus04.passed, plus04)
                    self.assertEqual(plus04.plus_signs_checked, 0)

                    st04 = ga.audit_stoich_and_cycle_consistency(
                        cdxml,
                        expected_fragment_count=2,
                        expected_element_counts={"Br": 3},
                        min_radical_fragments=1,
                    )
                    self.assertTrue(st04.passed, st04)
                    root04 = ga.parse_cdxml_root(cdxml)
                    coeff_texts = [
                        "".join(s.text or "" for s in t.findall("s")).strip()
                        for t in root04.iter("t")
                        if any(
                            ot.get("Name") == "ChemChat_Mech" and ot.get("Value") == "stoich_coeff"
                            for ot in t.findall("objecttag")
                        )
                    ]
                    self.assertIn("2", coeff_texts)
                else:
                    chg04b = ga.audit_charge_symbols_and_occlusion(cdxml)
                    self.assertTrue(chg04b.passed, chg04b)
                    self.assertGreaterEqual(chg04b.charged_nodes_checked, 2)

                if label == "homolysis":

                    # Mirror-symmetric homolysis fishhooks
                    root = ga.parse_cdxml_root(cdxml)
                    half_arrows = [
                        ar for ar in root.iter("arrow")
                        if ar.get("AngularSize") is not None
                        and (ar.get("ArrowheadHead") or "") in ("HalfLeft", "HalfRight")
                    ]
                    self.assertEqual(len(half_arrows), 2)
                    bond = next(b for b in root.iter("b"))
                    node_pos = {
                        n.get("id"): tuple(float(v) for v in (n.get("p") or "").split()[:2])
                        for n in root.iter("n")
                    }
                    pa = node_pos[bond.get("B") or ""]
                    pb_pt = node_pos[bond.get("E") or ""]
                    bdx, bdy = pb_pt[0] - pa[0], pb_pt[1] - pa[1]
                    blen = math.hypot(bdx, bdy)

                    radii: list[float] = []
                    chords: list[float] = []
                    for ar in half_arrows:
                        head_size = float(ar.get("HeadSize") or "0")
                        self.assertGreaterEqual(head_size, 550.0)
                        self.assertLessEqual(head_size, 750.0)
                        tx, ty = (float(v) for v in (ar.get("Tail3D") or "").split()[:2])
                        hx, hy = (float(v) for v in (ar.get("Head3D") or "").split()[:2])
                        cx, cy = (float(v) for v in (ar.get("Center3D") or "").split()[:2])
                        mx, my = (float(v) for v in (ar.get("MajorAxisEnd3D") or "").split()[:2])
                        radii.append(math.hypot(mx - cx, my - cy))
                        chords.append(math.hypot(hx - tx, hy - ty))
                        perp_dist = abs((tx - pa[0]) * bdy - (ty - pa[1]) * bdx) / blen
                        self.assertGreaterEqual(perp_dist, 0.6)
                        self.assertLessEqual(perp_dist, 1.5)
                    self.assertLessEqual(abs(radii[0] - radii[1]), 0.15)
                    self.assertLessEqual(abs(chords[0] - chords[1]), 0.25)

    def test_gf05_sn2_stereochemical_transition_state(self) -> None:
        cdxml = _make_gf05_cdxml()
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        cjk = ga.audit_cjk_font_hygiene(cdxml)
        self.assertTrue(cjk.has_cjk)
        self.assertTrue(cjk.passed, cjk.violations)
        chem = ga.audit_chemical_notation(cdxml)
        self.assertTrue(chem.passed, chem.violations)
        sch = ga.audit_scheme_hygiene(cdxml)
        self.assertTrue(sch.passed, sch.violations)
        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        vis = ga.audit_visible_bond_lengths(cdxml, min_visible_pt=10.0)
        self.assertTrue(vis.passed, vis)
        bsym = ga.audit_bracket_arrow_symmetry(cdxml, max_ratio=1.35)
        self.assertTrue(bsym.passed, bsym)
        self.assertEqual(lint_cdxml(cdxml).issues, [])

        chg05 = ga.audit_charge_symbols_and_occlusion(cdxml)
        self.assertTrue(chg05.passed, chg05)
        self.assertEqual(chg05.charged_nodes_checked, 2)
        plus05 = ga.audit_plus_sign_alignment(cdxml)
        self.assertTrue(plus05.passed, plus05)
        self.assertEqual(plus05.plus_signs_checked, 2)
        delta05 = ga.audit_delta_clearance(cdxml, min_clearance_pt=2.5)
        self.assertTrue(delta05.passed, delta05)
        self.assertEqual(delta05.deltas_checked, 3)
        st05 = ga.audit_stoich_and_cycle_consistency(cdxml, min_wedge_bonds=2, min_hash_bonds=2)
        self.assertTrue(st05.passed, st05)

        # Native <b Display="Dash"> partial bonds (at least 2, collinear 175°–185°), zero Warning attrs on TS nodes
        root = ga.parse_cdxml_root(cdxml)
        ts_frags = [
            f for f in root.iter("fragment")
            if sum(1 for b in f.findall("b") if (b.get("Display") or "") == "Dash") >= 2
        ]
        self.assertEqual(len(ts_frags), 1)
        ts_frag = ts_frags[0]
        for n in ts_frag.findall("n"):
            self.assertIsNone(n.get("Warning"), f"Invalid Warning attr on TS node {n.get('id')}: {n.attrib}")

        ts_pos = {
            n.get("id"): tuple(float(v) for v in (n.get("p") or "").split()[:2])
            for n in ts_frag.findall("n")
        }
        dash_bonds = [b for b in ts_frag.findall("b") if (b.get("Display") or "") == "Dash"]
        self.assertGreaterEqual(len(dash_bonds), 2)
        degree_dash: dict[str, int] = {}
        for b in dash_bonds:
            for nid in (b.get("B") or "", b.get("E") or ""):
                degree_dash[nid] = degree_dash.get(nid, 0) + 1
        center_ids = [nid for nid, cnt in degree_dash.items() if cnt == 2]
        self.assertEqual(len(center_ids), 1)
        center_id = center_ids[0]
        outer_ids = [nid for nid in degree_dash if nid != center_id]
        self.assertEqual(len(outer_ids), 2)
        pc = ts_pos[center_id]
        p1, p2 = ts_pos[outer_ids[0]], ts_pos[outer_ids[1]]
        v1 = (p1[0] - pc[0], p1[1] - pc[1])
        v2 = (p2[0] - pc[0], p2[1] - pc[1])
        dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))))
        col_deg = math.degrees(math.acos(dot))
        self.assertGreaterEqual(col_deg, 175.0)
        self.assertLessEqual(col_deg, 185.0)

        # δ+ horizontal distance to central TS C node <= 1.0 pt
        delta_plus_xs = [
            float((t.get("p") or "0 0").split()[0])
            for t in root.iter("t")
            if "".join(t.itertext()).strip() in ("δ+", "δ⁺")
        ]
        self.assertGreaterEqual(len(delta_plus_xs), 1)
        for dx_pos in delta_plus_xs:
            self.assertLessEqual(abs(dx_pos - pc[0]), 1.0)

        # Unified bare superscript charge style (0 CirclePlus/CircleMinus graphics in default mode)
        circle_charges = [
            g for g in root.iter("graphic")
            if (g.get("SymbolType") or "") in ("CirclePlus", "CircleMinus")
        ]
        self.assertEqual(circle_charges, [])

        # Compact single-step mechanism fits single-column width (<= 340 pt)
        compact_sc = MechanismScheme(
            stages=[
                MechStageSpec("r1", "species", [_u_smi("[OH-:1]", "OH-"), _u_smi("[CH3:2][Br:3]", "CH3Br")], label="SM"),
                MechStageSpec("p1", "species", [_u_smi("[CH3:2][OH:1]", "CH3OH"), _u_smi("[Br-:3]", "Br-")], label="Product"),
            ],
            arrows=[MechArrowSpec("r1", "p1", reagents_above=["H2O"], conditions_below=["rt"])],
            layout="linear",
        )
        compact_cdxml = plan_mechanism_layout(compact_sc, page_w=540.0, style="ACS 1996").cdxml
        pb_c = ga.audit_page_and_bounds(compact_cdxml, max_width_pt=340.0, min_left_pt=36.0)
        self.assertTrue(pb_c.passed, pb_c)

    def test_gf06_compact_single_catalytic_cycle(self) -> None:
        cdxml = _make_gf06_cdxml()
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=340.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertLessEqual(pb.content_width, 340.0)
        self.assertEqual(pb.width_pages, 1)
        cjk = ga.audit_cjk_font_hygiene(cdxml)
        self.assertTrue(cjk.has_cjk)
        self.assertTrue(cjk.passed, cjk.violations)
        self.assertTrue(ga.audit_chemical_notation(cdxml).passed)
        self.assertTrue(ga.audit_scheme_hygiene(cdxml).passed)
        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        self.assertEqual(lint_cdxml(cdxml).issues, [])
        st06 = ga.audit_stoich_and_cycle_consistency(
            cdxml,
            required_tokens=("R-B(OH)2", "Base", "B(OH)2Br"),
        )
        self.assertTrue(st06.passed, st06)
        tac06 = ga.audit_text_arrow_clearance(cdxml, pad=1.5)
        self.assertTrue(tac06.passed, tac06)

        # Font floor >= 8.0 pt on all runs in compact single cycle
        root = ga.parse_cdxml_root(cdxml)
        for s in root.iter("s"):
            if s.get("size"):
                self.assertGreaterEqual(float(s.get("size") or "0"), 8.0)

        # Clockwise main arcs (AngularSize < 0)
        curved: list[tuple[float, float]] = []
        for ar in root.iter("arrow"):
            ang_raw = ar.get("AngularSize")
            if ang_raw is None:
                continue
            cx, cy = (float(v) for v in (ar.get("Center3D") or "0 0").split()[:2])
            mx, my = (float(v) for v in (ar.get("MajorAxisEnd3D") or "0 0").split()[:2])
            curved.append((math.hypot(mx - cx, my - cy), float(ang_raw)))
        self.assertGreaterEqual(len(curved), 3)
        max_r = max(r for r, _ in curved)
        main_arcs = [ang for r, ang in curved if r >= 0.8 * max_r]
        self.assertEqual(len(main_arcs), 3)
        for ang in main_arcs:
            self.assertLess(ang, 0.0, f"Expected clockwise main arc AngularSize < 0, got {ang}")

    def test_gf07_ir_ni_dual_catalytic_cycle(self) -> None:
        cdxml = _make_gf07_cdxml()
        self.assertTrue(ga.audit_root_style_attrs(cdxml, "acs").passed)
        tilt = ga.audit_straight_arrow_tilt(cdxml, max_tilt_deg=0.5)
        self.assertTrue(tilt.passed, tilt)
        self.assertGreaterEqual(len(tilt.arrows), 1)
        ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
        self.assertTrue(ov.passed, ov.overlaps)
        pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertLessEqual(pb.content_width, 504.0)
        self.assertEqual(pb.width_pages, 1)
        cjk = ga.audit_cjk_font_hygiene(cdxml)
        self.assertTrue(cjk.has_cjk)
        self.assertTrue(cjk.passed, cjk.violations)
        chem = ga.audit_chemical_notation(cdxml)
        self.assertTrue(chem.passed, chem.violations)
        self.assertTrue(ga.audit_scheme_hygiene(cdxml).passed)
        self.assertEqual(lint_cdxml(cdxml).issues, [])

        root = ga.parse_cdxml_root(cdxml)
        for s in root.iter("s"):
            if s.get("size"):
                self.assertGreaterEqual(float(s.get("size") or "0"), 8.0)
        rendered_text = "\n".join("".join(t.itertext()) for t in root.iter("t"))
        self.assertIn("碘苯", rendered_text)
        self.assertNotIn("Iodobenzene", rendered_text)
        st07 = ga.audit_stoich_and_cycle_consistency(
            cdxml,
            expected_element_counts={"I": 1, "Br": 0},
            required_tokens=(
                "Ph-Ni(II)(I)L2",
                "Ph-Ni(III)(Me)(I)L2",
                "Ni(I)(I)L2",
                "Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                "Me-BF3K",
                "Me•",
                "I−",
                "碘苯",
                "甲苯",
            ),
            forbidden_tokens=("Br", "Iodobenzene", "- I-", "− I−", "− I", "- Br-", "− Br−"),
        )
        self.assertTrue(st07.passed, st07)
        tac07 = ga.audit_text_arrow_clearance(cdxml, pad=1.5)
        self.assertTrue(tac07.passed, tac07)

        # Live ChemDraw blank A4/Letter canvas (page_w=523.20, tight_dual=True):
        # Ni(0)/Ni(I)/Ni(II)/Ni(III) must stay single-line centered and zero labels may cross any arrow.
        sc_live = CatalyticCycleScheme(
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
                            entering=[CycleBranchSpec("in", text="Me-BF3K")],
                            leaving=[CycleBranchSpec("out", text="Me•")],
                        ),
                        CycleEdgeSpec(label="SET 再生"),
                    ],
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    center_label="镍催化循环",
                    center_sublabel="Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                    nodes=[
                        CycleNodeSpec(_u_ph("Ni(0)L2")),
                        CycleNodeSpec(_u_ph("Ph-Ni(II)(I)L2")),
                        CycleNodeSpec(_u_ph("Ph-Ni(III)(Me)(I)L2")),
                        CycleNodeSpec(_u_ph("Ni(I)(I)L2")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u_smi("Ic1ccccc1", "碘苯")])]),
                        CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="Me•")]),
                        CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u_smi("Cc1ccccc1", "甲苯")])]),
                        CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="I-")]),
                    ],
                ),
            ],
            bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=3, label="SET (e-)")],
        )
        cdxml_523 = plan_catalytic_cycle(sc_live, page_w=523.20, page_h=769.80, style="ACS 1996").cdxml
        root_523 = ga.parse_cdxml_root(cdxml_523)
        single_t_texts = ["".join(t.itertext()).strip() for t in root_523.iter("t")]
        self.assertIn("Ni(0)/Ni(I)/Ni(II)/Ni(III)", single_t_texts)
        self.assertTrue(ga.audit_pairwise_text_overlaps(cdxml_523, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_straight_arrow_tilt(cdxml_523, max_tilt_deg=0.5).passed)
        pb_523 = ga.audit_page_and_bounds(cdxml_523, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb_523.passed, pb_523)
        self.assertEqual(pb_523.width_pages, 1)
        tac_523 = ga.audit_text_arrow_clearance(cdxml_523, pad=1.5)
        self.assertTrue(tac_523.passed, tac_523)

    def test_gf08_five_journal_matrix_selection_isolation_and_write_cdxml_fidelity(self) -> None:
        journals = ("acs", "rsc", "wiley", "nature", "adv_synth_catal")
        base_docs = {
            "GF-01": _make_gf01_cdxml(),
            "GF-08_rev": _make_gf08_reversible_cdxml(),
            "GF-05": _make_gf05_cdxml(),
            "GF-06": _make_gf06_cdxml(),
        }
        for doc_name, base_xml in base_docs.items():
            for jid in journals:
                with self.subTest(doc=doc_name, journal=jid):
                    styled = apply_style_to_cdxml(base_xml, jid, scope="all")
                    ra = ga.audit_root_style_attrs(styled.cdxml, jid, tol=1e-3)
                    self.assertTrue(ra.passed, f"{doc_name}/{jid}: {ra.mismatches}")
                    if jid == "adv_synth_catal":
                        self.assertEqual(ra.observed["LabelFont"][1], "Arial")
                        self.assertEqual(ra.observed["CaptionFont"][1], "Times New Roman")
                    lrep = lint_cdxml(styled.cdxml)
                    self.assertEqual(lrep.error_count, 0, f"{doc_name}/{jid} lint errors: {lrep.issues}")
                    if doc_name == "GF-08_rev" and jid in ("nature", "wiley", "acs"):
                        cap08 = ga.audit_caption_row_baseline(styled.cdxml, max_baseline_diff_pt=1.5, max_gap_bl=2.2)
                        self.assertTrue(cap08.passed, f"{doc_name}/{jid} caption baseline: {cap08}")
                        self.assertGreaterEqual(cap08.rows_checked, 1)
                        pb08 = ga.audit_page_and_bounds(styled.cdxml, max_width_pt=540.0, min_left_pt=36.0)
                        self.assertEqual(pb08.width_pages, 1, f"{doc_name}/{jid}: {pb08}")
                        # Verify reversible double-arrow horizontal overlap >= 0.99
                        r08 = ga.parse_cdxml_root(styled.cdxml)
                        half_ars = [
                            a for a in r08.iter("arrow")
                            if (a.get("ArrowheadHead") or "") in ("HalfLeft", "HalfRight")
                            and a.get("AngularSize") is None
                        ]
                        self.assertEqual(len(half_ars), 2, f"{doc_name}/{jid} expected 2 reversible half-arrows")
                        spans = []
                        for ha in half_ars:
                            hp = [float(v) for v in ha.get("Head3D").split()[:2]]
                            tp = [float(v) for v in ha.get("Tail3D").split()[:2]]
                            spans.append((min(hp[0], tp[0]), max(hp[0], tp[0])))
                        ov_r = (min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0])) / min(
                            spans[0][1] - spans[0][0], spans[1][1] - spans[1][0]
                        )
                        self.assertGreaterEqual(ov_r, 0.99, f"{doc_name}/{jid} eq overlap={ov_r}")

        # Selection isolation: root attributes byte-for-byte untouched & non-selected fragments unmoved
        gf02_xml, _ = _make_gf02_cdxml()
        root_before = ga.parse_cdxml_root(gf02_xml)
        frags_before = list(root_before.iter("fragment"))
        sel_frag_xml = ET.tostring(frags_before[0], encoding="unicode")
        sel_doc = f'<CDXML><page id="1">{sel_frag_xml}</page></CDXML>'

        rep_sel = apply_style_to_cdxml(gf02_xml, "wiley", selection_cdxml=sel_doc, scope="selection")
        self.assertEqual(rep_sel.scope_applied, "selection")
        root_after = ga.parse_cdxml_root(rep_sel.cdxml)
        self.assertEqual(root_before.attrib, root_after.attrib, "Selection mode must not touch <CDXML> root attrs")

        # Non-selected fragments [1..5] must have identical node coordinates
        frags_after = list(root_after.iter("fragment"))
        self.assertEqual(len(frags_before), len(frags_after))
        for idx in range(1, len(frags_before)):
            pts_b = [(n.get("id"), n.get("p")) for n in frags_before[idx].findall("n")]
            pts_a = [(n.get("id"), n.get("p")) for n in frags_after[idx].findall("n")]
            self.assertEqual(pts_b, pts_a, f"Non-selected fragment #{idx} moved during selection styling")

        # write_cdxml / build_cdxml preserves Isotope, Radical, BondSpacing, ChainAngle
        m_deut = depict("[2H]c1ccccc1", name="Ph-D").mol2d
        m_rad = Mol2D([Atom2D(35, "Br", 0.0, 0.0, 0, radical=1)], [], name="Br•")
        layout = arrange([m_deut, m_rad])
        written = write_cdxml(layout, style="ACS 1996")
        self.assertTrue(ga.audit_root_style_attrs(written, "acs").passed)
        self.assertIn('Isotope="2"', written)
        self.assertIn('Radical="Doublet"', written)
        built, _ = build_cdxml([m_deut, m_rad], style="Wiley")
        self.assertTrue(ga.audit_root_style_attrs(built, "wiley").passed)


# ================================================================== Part 3: Wave 2 Red-to-Green Hard Assertions

class TestWave2ReadinessDiagnostics(unittest.TestCase):
    """Hard Gate 6 assertions enforcing all 5 Wave 2 geometric & chemical criteria."""

    def test_wave2_all_five_red_lights_turned_green(self) -> None:
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            # 1. GF-01 Salicylic acid -> Aspirin -> Acyl chloride -> Amide MCS orientation delta <= 2.0°
            gf01 = _make_gf01_cdxml()
            frags01 = list(ga.parse_cdxml_root(gf01).iter("fragment"))
            self.assertEqual(len(frags01), 4)
            for idx in range(len(frags01) - 1):
                mcs01 = ga.audit_mcs_orientation_delta(frags01[idx], frags01[idx + 1], max_delta_deg=2.0)
                self.assertGreaterEqual(mcs01.mcs_atoms, 6)
                self.assertTrue(mcs01.passed, f"GF-01 pair {idx}->{idx + 1} failed: {mcs01}")

            # 2. GF-03 tert-Butyl bromide / carbocation acyclic degree-4 carbon angle >= 85.0°
            gf03 = _make_gf03_cdxml()
            qc03 = ga.audit_quaternary_carbon_min_angle(gf03, min_angle_deg=85.0)
            self.assertGreaterEqual(qc03.quaternary_carbons_checked, 2)
            self.assertIsNotNone(qc03.min_observed_angle_deg)
            self.assertTrue(qc03.passed, qc03)

            # 3. GF-04 Br2 visible bond length >= 10.0 pt & single-source radical dedup
            gf04 = _make_gf04_homolysis_cdxml()
            vis04 = ga.audit_visible_bond_lengths(gf04, min_visible_pt=10.0)
            rad04 = ga.audit_radical_dedup(gf04, radius_pt=15.0)
            self.assertGreaterEqual(vis04.labeled_bonds_checked, 1)
            self.assertTrue(vis04.passed, vis04)
            self.assertEqual(rad04.standalone_dots, 0)
            self.assertGreaterEqual(rad04.native_radicals, 1)
            self.assertGreaterEqual(rad04.electron_graphics, 1)
            self.assertTrue(rad04.passed, rad04)

            # 4. GF-05 3D Walden SN2 & condensed H3C-OH / H3C-Br visible bond >= 10.0 pt & bracket symmetry <= 1.35
            gf05 = _make_gf05_cdxml()
            vis05 = ga.audit_visible_bond_lengths(gf05, min_visible_pt=10.0)
            bsym05 = ga.audit_bracket_arrow_symmetry(gf05, max_ratio=1.35)
            self.assertTrue(vis05.passed, vis05)
            self.assertGreaterEqual(len(bsym05.brackets), 1)
            self.assertTrue(bsym05.passed, bsym05)
            gf05_root = ga.parse_cdxml_root(gf05)
            self.assertEqual(sum(1 for b in gf05_root.iter("b") if b.get("Display") == "WedgeBegin"), 3)
            self.assertEqual(sum(1 for b in gf05_root.iter("b") if b.get("Display") == "WedgedHashBegin"), 3)
            gf05_cond = _make_gf05_cdxml(expand_walden_3d=False)
            vis05_c = ga.audit_visible_bond_lengths(gf05_cond, min_visible_pt=10.0)
            self.assertGreaterEqual(vis05_c.labeled_bonds_checked, 2)
            self.assertTrue(vis05_c.passed, vis05_c)

            # 5. GF-07 Dual-cycle SET bridge arrow straightness <= 0.5° & zero text overlap
            gf07 = _make_gf07_cdxml()
            tilt07 = ga.audit_straight_arrow_tilt(gf07, max_tilt_deg=0.5)
            ov07 = ga.audit_pairwise_text_overlaps(gf07, min_area_pt2=0.0)
            self.assertGreaterEqual(len(tilt07.arrows), 1)
            self.assertTrue(tilt07.passed, tilt07)
            self.assertTrue(ov07.passed, ov07.overlaps)


if __name__ == "__main__":
    unittest.main()

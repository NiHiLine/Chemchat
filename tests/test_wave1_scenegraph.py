"""Wave 1 Pass B (W1.4) regressions: SceneGraph decoupling, inv_scale elimination,
cycle dead-code removal, unified xml_emit/geom metrics, compact single-column policy,
default title suppression, and com_port/session/memory scaling boundary sync.
"""
from __future__ import annotations

import ast
import math
import pathlib
import unittest
import xml.etree.ElementTree as ET

from chemchat.chem2d import depict_mechanism_smiles
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
    CycleBridgeSpec,
    plan_catalytic_cycle,
)
from chemchat.driver.com_port import ComPort
from chemchat.driver.session import DrawSession, RenderOptions
from chemchat.driver.worker import ComWorker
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
from chemchat.memory import append_ir_block_to_cdxml, replace_ir_block_in_cdxml, tag_cdxml_entities
from chemchat.model import Mol2D
from chemchat.prepare import Unit
from chemchat.style_apply import extract_xml_header, parse_floats
from chemchat.xml_emit.doc import CJK_FONT_ID
from fakecom import FakeApp

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _mech_unit(smiles: str, name: str = "", *, partial_bonds=None, bond_length: float = 14.4) -> Unit:
    dep = depict_mechanism_smiles(smiles, partial_bonds=partial_bonds, name=name, bond_length=bond_length)
    return Unit(dep.mol2d, smiles=smiles, source="test", query=name)


def _ph_unit(name: str, query: str = "") -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=query or name)


def _cov_bond_lengths(root: ET.Element) -> list[float]:
    pos = {n.get("id"): parse_floats(n.get("p"), 2) for n in root.iter("n") if n.get("id")}
    lens: list[float] = []
    for b in root.iter("b"):
        if b.get("Display") == "Dash":
            continue
        pa = pos.get(b.get("B") or "")
        pb = pos.get(b.get("E") or "")
        if pa and pb:
            lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
    return lens


def _make_mock_port(app: FakeApp) -> ComPort:
    p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
    p.attach()
    p.ensure_document()
    return p


class TestWave1SourceHygiene(unittest.TestCase):
    """AST / source-level architecture invariants for W1.4."""

    def test_mechanism_has_zero_inv_scale_and_zero_et_fromstring(self):
        pkg_dir = ROOT / "chemchat" / "mechanism"
        py_files = sorted(pkg_dir.glob("*.py"))
        self.assertTrue(py_files, "chemchat/mechanism/ subpackage must contain .py modules")

        fn_names: set[str] = set()
        cls_names: set[str] = set()
        for src_path in py_files:
            src = src_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(src_path))

            self.assertNotIn("inv_scale", src, msg=str(src_path))
            self.assertNotIn("ET.fromstring", src, msg=str(src_path))
            self.assertNotIn("ElementTree", src, msg=str(src_path))

            fn_names.update(node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
            cls_names.update(node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef))

            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotEqual(node.id, "inv_scale", msg=str(src_path))
                elif isinstance(node, ast.arg):
                    self.assertNotEqual(node.arg, "inv_scale", msg=str(src_path))

        self.assertNotIn("_measure_stage", fn_names)
        self.assertNotIn("_emit_stage_ex", fn_names)
        self.assertNotIn("_label_char_width", fn_names)
        self.assertNotIn("_label_text_width", fn_names)
        self.assertIn("_StageScene", cls_names)
        self.assertIn("_MechDocumentScene", cls_names)

    def test_cycle_dead_scale_group_xml_removed(self):
        pkg_dir = ROOT / "chemchat" / "cycle"
        py_files = sorted(pkg_dir.glob("*.py"))
        self.assertTrue(py_files, "chemchat/cycle/ subpackage must contain .py modules")
        for src_path in py_files:
            src = src_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(src_path))

            self.assertNotIn("_scale_cycle_group_xml", src, msg=str(src_path))
            self.assertNotIn("inv_scale", src, msg=str(src_path))
            fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            self.assertNotIn("_scale_cycle_group_xml", fn_names, msg=str(src_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotEqual(node.id, "inv_scale", msg=str(src_path))
                elif isinstance(node, ast.arg):
                    self.assertNotEqual(node.arg, "inv_scale", msg=str(src_path))


class TestWave1MechanismSceneGraph(unittest.TestCase):
    """Mechanism SceneGraph emission, WidthPages fix, CJK font, and compact single-column preference."""

    def test_case5_sn2_width_pages_1_root_attrs_cjk_and_no_scheme_curved_arrows(self):
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[_mech_unit("[OH-:1]", "OH-"), _mech_unit("[CH3:2][Br:3]", "CH3Br")],
                    label="反应物",
                    curved_arrows=[
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                            to_ep=MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                            electrons=2,
                        ),
                        MechCurvedArrowSpec(
                            from_ep=MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                            to_ep=MechCurvedArrowEndpoint(kind="atom", atom_map=3),
                            electrons=2,
                        ),
                    ],
                ),
                MechStageSpec(
                    id="ts",
                    kind="ts",
                    units=[
                        _mech_unit(
                            "[OH-:1].[CH3:2][Br:3]",
                            "TS",
                            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                        )
                    ],
                    label="过渡态",
                    bracket_charge="-",
                    annotations=[
                        MechAnnotationSpec("delta_minus", 1),
                        MechAnnotationSpec("delta_plus", 2),
                        MechAnnotationSpec("delta_minus", 3),
                    ],
                ),
                MechStageSpec(
                    id="s2",
                    kind="species",
                    units=[_mech_unit("[CH3:2][OH:1]", "CH3OH"), _mech_unit("[Br-:3]", "Br-")],
                    label="产物",
                ),
            ],
            arrows=[
                MechArrowSpec("s1", "ts", reagents_above=["H2O"]),
                MechArrowSpec("ts", "s2"),
            ],
            layout="linear",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, page_h=720.0, style="ACS 1996")
        hdr, body = extract_xml_header(res.cdxml)
        self.assertIn("<?xml", hdr)
        self.assertIn("<!DOCTYPE CDXML", hdr)

        root = ET.fromstring(body)
        self.assertIsNotNone(root.get("BondSpacing"))
        self.assertIsNotNone(root.get("ChainAngle"))
        self.assertIsNotNone(root.find("colortable"))

        page = root.find("page")
        self.assertIsNotNone(page)
        self.assertEqual(page.get("WidthPages"), "1", f"385pt SN2 must stay WidthPages=1, rect={res.rect}")
        self.assertGreaterEqual(res.rect.left, 36.0 - 0.1)
        self.assertLessEqual(res.rect.right, 504.0 + 0.5)

        # CJK font table declaration and Chinese text runs using CJK_FONT_ID
        ft = root.find("fonttable")
        self.assertIsNotNone(ft)
        font_ids = {f.get("id"): f.get("name") for f in ft.findall("font")}
        self.assertIn(str(CJK_FONT_ID), font_ids)
        cjk_runs = [s for s in root.iter("s") if any("\u4e00" <= ch <= "\u9fff" for ch in (s.text or ""))]
        self.assertTrue(cjk_runs)
        for s in cjk_runs:
            self.assertEqual(s.get("font"), str(CJK_FONT_ID))

        # No <scheme> wrapping curved arrows, and ChemChat_Mech="block" preserved
        self.assertEqual(list(root.iter("scheme")), [])
        self.assertTrue(
            any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "block" for ot in root.iter("objecttag"))
        )

    def test_compact_single_column_for_single_step_mechanism(self):
        sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="r1",
                    kind="species",
                    units=[_mech_unit("[OH-:1]", "OH-"), _mech_unit("[CH3:2][Br:3]", "CH3Br")],
                    label="SM",
                ),
                MechStageSpec(
                    id="p1",
                    kind="species",
                    units=[_mech_unit("[CH3:2][OH:1]", "CH3OH"), _mech_unit("[Br-:3]", "Br-")],
                    label="Product",
                ),
            ],
            arrows=[MechArrowSpec("r1", "p1", reagents_above=["H2O"], conditions_below=["rt"])],
            layout="linear",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
        self.assertLessEqual(res.rect.width, 340.0, f"Single-step mechanism should fit single column: {res.rect.width:.1f}")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        self.assertEqual(root.find("page").get("WidthPages"), "1")
        for s in root.iter("s"):
            sz = float(s.get("size") or "10")
            self.assertGreaterEqual(sz, 8.0)


class TestWave1CycleRefactor(unittest.TestCase):
    """Cycle xml_emit/geom unification, WidthPages=1, font floor, compact single-column, title policy."""

    def _simple_single_cycle(self, *, title: str = "") -> CatalyticCycleScheme:
        return CatalyticCycleScheme(
            nodes=[
                CycleNodeSpec(unit=_ph_unit("Pd(0)L2")),
                CycleNodeSpec(unit=_ph_unit("Ar-Pd(II)(Br)L2")),
                CycleNodeSpec(unit=_ph_unit("Ar-Pd(II)(R)L2")),
            ],
            edges=[
                CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec(text="Ar-Br")]),
                CycleEdgeSpec(label="转金属", entering=[CycleBranchSpec(text="R-B(OH)2")]),
                CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec(text="Ar-R")]),
            ],
            center_label="Suzuki 偶联",
            center_sublabel="Pd(0)/Pd(II)",
            title=title,
        )

    def test_cycle_root_attrs_cjk_width_pages_1_and_default_title_suppression(self):
        res_no_title = plan_catalytic_cycle(self._simple_single_cycle(title=""), page_w=540.0, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res_no_title.cdxml)[1])
        self.assertIsNotNone(root.get("BondSpacing"))
        self.assertIsNotNone(root.get("ChainAngle"))
        self.assertIsNotNone(root.find("colortable"))
        self.assertEqual(root.find("page").get("WidthPages"), "1")

        ft = root.find("fonttable")
        self.assertIsNotNone(ft)
        font_ids = {f.get("id"): f.get("name") for f in ft.findall("font")}
        self.assertIn(str(CJK_FONT_ID), font_ids)
        cjk_runs = [s for s in root.iter("s") if any("\u4e00" <= ch <= "\u9fff" for ch in (s.text or ""))]
        self.assertTrue(cjk_runs)
        for s in cjk_runs:
            self.assertEqual(s.get("font"), str(CJK_FONT_ID))

        # No title emitted when title="" (no fs+3=13pt bold top title)
        sizes_no_title = [float(s.get("size") or "0") for s in root.iter("s")]
        self.assertFalse(any(sz >= 12.5 for sz in sizes_no_title))

        # Backward compatibility: explicit title IS rendered
        res_with_title = plan_catalytic_cycle(
            self._simple_single_cycle(title="Explicit Suzuki Title"), page_w=540.0, style="ACS 1996"
        )
        root_t = ET.fromstring(extract_xml_header(res_with_title.cdxml)[1])
        all_txt = " ".join("".join(t.itertext()) for t in root_t.iter("t"))
        self.assertIn("Explicit Suzuki Title", all_txt)

    def test_simple_single_cycle_compact_single_column_and_font_floor(self):
        res = plan_catalytic_cycle(self._simple_single_cycle(title=""), page_w=540.0, style="ACS 1996")
        self.assertLessEqual(
            res.rect.width,
            340.0,
            f"Compact single cycle should fit <= 340 pt @ ACS, got {res.rect.width:.1f}",
        )
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        self.assertEqual(root.find("page").get("WidthPages"), "1")
        for s in root.iter("s"):
            self.assertGreaterEqual(float(s.get("size") or "10"), 8.0)

    def test_dual_cycle_prefers_8pt_font_floor_before_dropping_lower(self):
        dual = CatalyticCycleScheme(
            cycles=[
                CycleSubLoopSpec(
                    id="ir",
                    direction="ccw",
                    nodes=[
                        CycleNodeSpec(unit=_ph_unit("Ir(III)")),
                        CycleNodeSpec(unit=_ph_unit("*Ir(III)")),
                        CycleNodeSpec(unit=_ph_unit("Ir(II)")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="hν"),
                        CycleEdgeSpec(label="SET", entering=[CycleBranchSpec(text="D")]),
                        CycleEdgeSpec(label="SET"),
                    ],
                    center_label="Ir Cycle",
                ),
                CycleSubLoopSpec(
                    id="ni",
                    direction="cw",
                    nodes=[
                        CycleNodeSpec(unit=_ph_unit("Ni(0)L2")),
                        CycleNodeSpec(unit=_ph_unit("Ar-Ni(II)Br")),
                        CycleNodeSpec(unit=_ph_unit("Ni(I)Br")),
                    ],
                    edges=[
                        CycleEdgeSpec(label="OA", entering=[CycleBranchSpec(text="Ar-Br")]),
                        CycleEdgeSpec(label="RE", leaving=[CycleBranchSpec(text="Ar-R")]),
                        CycleEdgeSpec(label="SET"),
                    ],
                    center_label="Ni Cycle",
                ),
            ],
            bridges=[CycleBridgeSpec(kind="electron_transfer", from_cycle=0, from_edge=2, to_cycle=1, to_edge=2, label="SET")],
        )
        res = plan_catalytic_cycle(dual, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        self.assertEqual(root.find("page").get("WidthPages"), "1")
        min_sz = min(float(s.get("size") or "10") for s in root.iter("s"))
        self.assertGreaterEqual(min_sz, 8.0, f"Compact dual cycle should preserve >= 8.0pt floor, got {min_sz}")


class TestWave1ComPortAndScalingBoundary(unittest.TestCase):
    """com_port.insert() empty-canvas Settings sync and zero double-scaling in session/memory."""

    def test_com_port_insert_syncs_settings_only_on_empty_canvas(self):
        app = FakeApp()
        doc = app.docs[0]
        events: list[tuple[str, object]] = []

        class _MockSettings:
            def __init__(self):
                self._vals: dict[str, object] = {"BondLength": 14.4, "LineWidth": 0.6}

            def __setattr__(self, name, value):
                if name.startswith("_"):
                    super().__setattr__(name, value)
                    return
                self._vals[name] = value
                events.append(("set", (name, value)))

            def __getattr__(self, name):
                if name in self._vals:
                    return self._vals[name]
                raise AttributeError(name)

        doc.Settings = _MockSettings()
        orig_put = doc.Objects._put

        def _spy_put(mime, data):
            events.append(("put", doc.Settings.BondLength))
            return orig_put(mime, data)

        doc.Objects._put = _spy_put
        p = _make_mock_port(app)

        wiley_sc = MechanismScheme(
            stages=[MechStageSpec("s1", "species", [_mech_unit("[CH3:2][Br:3]", "CH3Br", bond_length=17.0)])]
        )
        wiley_xml = plan_mechanism_layout(wiley_sc, style="Wiley").cdxml
        r1 = p.insert(wiley_xml, "text/xml")
        self.assertGreater(r1.atoms_added, 0)
        self.assertAlmostEqual(doc.Settings.BondLength, 17.0, places=3)
        self.assertAlmostEqual(doc.Settings.LineWidth, 0.75, places=3)
        # BondLength=17.0 先于 data_put 写入；H3C—Br 伸长键在 put 期间临时保真匹配并立即恢复 17.0
        self.assertIn(("set", ("BondLength", 17.0)), events)
        put_events = [ev for ev in events if ev[0] == "put"]
        self.assertEqual(len(put_events), 1)
        self.assertGreater(put_events[0][1], 17.0)
        self.assertEqual(events[-1], ("set", ("BondLength", 17.0)))

        # Non-empty canvas: inserting ACS 14.4 payload MUST NOT overwrite existing doc.Settings (17.0)
        acs_sc = MechanismScheme(
            stages=[MechStageSpec("s2", "species", [_mech_unit("[CH3:2][OH:1]", "CH3OH", bond_length=14.4)])]
        )
        acs_xml = plan_mechanism_layout(acs_sc, style="ACS 1996").cdxml
        r2 = p.insert(acs_xml, "text/xml")
        self.assertGreater(r2.atoms_added, 0)
        self.assertAlmostEqual(doc.Settings.BondLength, 17.0, places=3)
        put_events = [ev for ev in events if ev[0] == "put"]
        self.assertEqual(len(put_events), 2)
        self.assertGreater(put_events[-1][1], 17.0)

    def test_no_double_scaling_on_replace_and_append_across_doc_bond_length(self):
        # Baseline ACS 14.4 document containing one tagged mechanism block
        acs_base_sc = MechanismScheme(
            stages=[MechStageSpec("b1", "species", [_mech_unit("CC(C)Br", "i-PrBr", bond_length=14.4)])]
        )
        acs_doc = tag_cdxml_entities(
            plan_mechanism_layout(acs_base_sc, style="ACS 1996").cdxml,
            ir_uid="ir-1",
            kind="mechanism",
        )

        # Wiley (17.0) mechanism laid out for ACS (14.4) target canvas -> replace & append
        wiley_sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    "s1",
                    "species",
                    [_mech_unit("[CH3:2][Br:3]", "CH3Br", bond_length=17.0)],
                ),
                MechStageSpec(
                    "ts1",
                    "ts",
                    [
                        _mech_unit(
                            "[OH-:1].[CH3:2][Br:3]",
                            "TS",
                            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                            bond_length=17.0,
                        )
                    ],
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec("s1", "ts1")],
        )
        wiley_for_acs = tag_cdxml_entities(
            plan_mechanism_layout(wiley_sc, style="Wiley", doc_bond_length=14.4).cdxml,
            ir_uid="ir-1",
            kind="mechanism",
        )

        rep = replace_ir_block_in_cdxml(acs_doc, wiley_for_acs, target_ir_uid="ir-1")
        self.assertTrue(rep.replaced)
        rep_root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
        cov_lens = _cov_bond_lengths(rep_root)
        self.assertTrue(cov_lens)
        # W2.1 显式标号键长保护：H3C—Br 在 ACS 14.4 下自动扩展以保证可见键长 >= 10 pt；
        # 替换为 ACS 画布后应严格等于 ACS 14.4 原生键长（无 14.4/17.0 双重缩放失真）
        ref_ch3br = depict_mechanism_smiles("[CH3:2][Br:3]", bond_length=14.4).mol2d
        ref_a, ref_b = ref_ch3br.atoms[0], ref_ch3br.atoms[1]
        expected_acs_ch3br_bl = math.hypot(ref_b.x - ref_a.x, ref_b.y - ref_a.y)
        # cov_lens[0] 为扩展保护的 H3C-Br 键，其余为 SN2 三角双锥 TS 的 3 条赤道 C-H 键（精确 14.4 pt）
        self.assertAlmostEqual(
            cov_lens[0], expected_acs_ch3br_bl, delta=0.25, msg=f"Double-scaling detected in replace: {cov_lens}"
        )
        for bl in cov_lens[1:]:
            self.assertAlmostEqual(
                bl, 14.4, delta=0.25, msg=f"Double-scaling detected on TS C-H in replace: {cov_lens}"
            )
        rep_nodes = {n.get("id"): [float(v) for v in n.get("p").split()[:2]] for n in rep_root.iter("n") if n.get("id") and n.get("p")}
        dashes = [
            math.hypot(rep_nodes[b.get("E")][0] - rep_nodes[b.get("B")][0], rep_nodes[b.get("E")][1] - rep_nodes[b.get("B")][1])
            for b in rep_root.iter("b")
            if b.get("Display") == "Dash" and b.get("B") in rep_nodes and b.get("E") in rep_nodes
        ]
        self.assertEqual(len(dashes), 2)
        for dl in dashes:
            self.assertGreaterEqual(dl, 20.0, f"Partial bond dash over-shrunk: {dashes}")

        # RSC (12.2) mechanism laid out for ACS (14.4) target canvas -> append
        rsc_sc = MechanismScheme(
            stages=[MechStageSpec("r1", "species", [_mech_unit("CCCBr", "n-PrBr", bond_length=12.2)])]
        )
        rsc_for_acs = plan_mechanism_layout(rsc_sc, style="RSC", doc_bond_length=14.4).cdxml
        app_res = append_ir_block_to_cdxml(acs_doc, rsc_for_acs, target_top=180.0, target_cx=270.0)
        self.assertTrue(app_res.appended)
        app_root = ET.fromstring(extract_xml_header(app_res.cdxml)[1])
        app_groups = [c for c in app_root.find("page") if c.tag == "group"]
        self.assertEqual(len(app_groups), 2)
        rsc_cov_lens = _cov_bond_lengths(app_groups[1])
        self.assertTrue(rsc_cov_lens)
        for bl in rsc_cov_lens:
            self.assertAlmostEqual(bl, 14.4, delta=0.25, msg=f"Double-scaling detected in append: {rsc_cov_lens}")

    def test_session_draw_mechanism_empty_canvas_uses_native_style_without_prescaling(self):
        app = FakeApp()
        doc = app.docs[0]

        class _MockSettings:
            def __init__(self):
                self.BondLength = 14.4

        doc.Settings = _MockSettings()
        port = _make_mock_port(app)
        sess = DrawSession(port)
        wiley_sc = MechanismScheme(
            stages=[MechStageSpec("s1", "species", [_mech_unit("CCBr", "EtBr", bond_length=17.0)])]
        )
        rep = sess.draw_mechanism(wiley_sc, RenderOptions(style="Wiley"))
        self.assertEqual(rep.drawn, 1)
        self.assertAlmostEqual(doc.Settings.BondLength, 17.0, places=3)
        exported = port.export_cdxml()
        root = ET.fromstring(extract_xml_header(exported)[1])
        cov_lens = _cov_bond_lengths(root)
        self.assertTrue(cov_lens)
        for bl in cov_lens:
            self.assertAlmostEqual(bl, 17.0, delta=0.25, msg=f"Empty canvas should stay native 17.0pt: {cov_lens}")


if __name__ == "__main__":
    unittest.main()

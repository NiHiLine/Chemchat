"""Batch D Regression Suite:
  1. P1 Export Hygiene: Mandatory clear_selection() / Unselect() across DrawSession, ComPort, and Runner undo/redo.
  2. P1 Zero Page-Break Slicing: Tight single-page x-pad in DrawSession/ComPort, progressive horizontal compression
     for wide 4-5 stage branched/linear mechanisms, WidthPages="1", and live poster DrawingSpace=1 sync.
  3. P2 Balanced Multi-Step Reaction Layout: 3-step (4-molecule) single-row first + strict 2x2 column-aligned grid
     fallback (GF-01 + Chinese Aspirin Amide), plus SOCl2 irreversibility note in agent.SYSTEM.
  4. P2 Locant Italics before CJK & Coordination Complexes + Subscripts after trans-/cis- (trans-PdCl2(PPh3)2).
  5. P2 Crisp Non-Bold CJK Captions & Compact Half-Width Parentheses normalization + CJK font hygiene.
"""
from __future__ import annotations

import json
import math
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.cycle import CatalyticCycleScheme, CycleEdgeSpec, CycleNodeSpec
from chemchat.driver.com_port import ComPort
from chemchat.driver.port import ChemDrawPort, InsertResult
from chemchat.driver.session import DrawSession
from chemchat.driver.worker import ComWorker
from chemchat.ir import (
    EditCanvasIR,
    LinterIR,
    PatchOperationIR,
    PropertiesIR,
    StyleFormatIR,
)
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MechAnnotationSpec,
    MechArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.model import Mol2D, Rect
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.reactions import (
    ReactionPathwayScheme,
    ReactionScheme,
    ReactionStepSpec,
    plan_reaction_layout,
)
from chemchat.richtext import (
    FACE_BOLD,
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    normalize_parentheses,
    rich_runs,
    rich_runs_detailed,
    runs_to_cdxml,
)
from chemchat.runner import Runner
from chemchat.scope import build_scope_cdxml, generate_scope_units
from chemchat.style_apply import apply_style_to_cdxml
from chemchat.styles import get_style
from chemchat.xml_emit import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID
from fakecom import FakeApp
from helpers import chain

try:
    from tests import golden_auditor as ga
except ImportError:
    import golden_auditor as ga  # type: ignore[no-redef]


def _u(smi: str, name: str = "", *, partial_bonds=None) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name)
    else:
        dep = depict(smi, name=name)
    return Unit(dep.mol2d, smiles=smi, source="batch_d_test", query=name)


def _u_ph(name: str) -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _assert_monochrome(tc: unittest.TestCase, xml: str, label: str = "") -> None:
    root = ga.parse_cdxml_root(xml)
    colored = [
        (el.tag, el.get("id"), el.get("color"))
        for el in root.iter()
        if el.tag in ("n", "b", "s", "t", "graphic", "arrow", "curve") and el.get("color") is not None
    ]
    tc.assertEqual(colored, [], f"Expected monochrome black & white {label}, found colors: {colored}")


class _SpyPort(ChemDrawPort):
    """Wraps a ComPort to record method call order (especially clear_selection before bring_to_front)."""

    def __init__(self, inner: ComPort):
        self._inner = inner
        self.calls: list[str] = []

    def attach(self) -> str:
        self.calls.append("attach")
        return self._inner.attach()

    def ensure_document(self) -> str:
        self.calls.append("ensure_document")
        return self._inner.ensure_document()

    def export_cdxml(self) -> str:
        self.calls.append("export_cdxml")
        return self._inner.export_cdxml()

    def insert(self, payload: str, mime: str) -> InsertResult:
        self.calls.append("insert")
        return self._inner.insert(payload, mime)

    def bounds_of(self, group_index: int) -> Rect | None:
        return self._inner.bounds_of(group_index)

    def move_group(self, group_index: int, dx: float, dy: float) -> None:
        self.calls.append("move_group")
        self._inner.move_group(group_index, dx, dy)

    def open_file(self, path: str) -> None:
        self._inner.open_file(path)

    def ensure_page_size(self, needed_w: float, needed_h: float) -> tuple[int, int]:
        return self._inner.ensure_page_size(needed_w, needed_h)

    def set_poster_mode(self, min_w: float = 0.0, min_h: float = 0.0) -> None:
        self.calls.append("set_poster_mode")
        self._inner.set_poster_mode(min_w, min_h)

    def restore_snapshot(self, snapshot: str) -> None:
        self.calls.append("restore_snapshot")
        self._inner.restore_snapshot(snapshot)

    def get_selection_cdxml(self) -> str | None:
        return self._inner.get_selection_cdxml()

    def clear_selection(self) -> None:
        self.calls.append("clear_selection")
        self._inner.clear_selection()

    def bring_to_front(self) -> None:
        self.calls.append("bring_to_front")
        self._inner.bring_to_front()

    def close(self) -> None:
        self._inner.close()


def _make_port(app: FakeApp) -> ComPort:
    return ComPort(worker=ComWorker(timeout=3, grace=0.2), app_factory=lambda: app, settle=0.0)


class TestArea1ExportHygieneClearSelection(unittest.TestCase):
    def _assert_cleared_before_front(self, spy: _SpyPort, app: FakeApp, label: str) -> None:
        self.assertIn("clear_selection", spy.calls, f"{label} did not call clear_selection()")
        self.assertIn("bring_to_front", spy.calls, f"{label} did not call bring_to_front()")
        last_clear = len(spy.calls) - 1 - spy.calls[::-1].index("clear_selection")
        last_front = len(spy.calls) - 1 - spy.calls[::-1].index("bring_to_front")
        self.assertLess(last_clear, last_front, f"{label} must call clear_selection() before bring_to_front()")
        doc = app.docs[0]
        self.assertGreater(doc.unselect_calls, 0, f"{label} never triggered COM Unselect()")
        self.assertFalse(doc.has_selection, f"{label} left objects selected")
        self.assertIsNone(doc.selected_xml, f"{label} left selected_xml non-empty")

    def test_com_port_insert_move_and_restore_all_unselect(self) -> None:
        app = FakeApp(recenter=(270, 360))
        port = _make_port(app)
        port.attach()
        port.ensure_document()
        xml, _ = build_cdxml([depict("c1ccccc1", name="Benzene").mol2d])

        c0 = app.docs[0].unselect_calls
        res = port.insert(xml, "text/xml")
        self.assertIsNotNone(res.group_index)
        self.assertGreater(app.docs[0].unselect_calls, c0)
        self.assertFalse(app.docs[0].has_selection)

        c1 = app.docs[0].unselect_calls
        port.move_group(res.group_index, 12.0, -5.0)
        self.assertGreater(app.docs[0].unselect_calls, c1)
        self.assertFalse(app.docs[0].has_selection)

        c2 = app.docs[0].unselect_calls
        port.restore_snapshot(xml)
        self.assertGreater(app.docs[0].unselect_calls, c2)
        self.assertFalse(app.docs[0].has_selection)

    def test_all_draw_session_mutators_and_runner_undo_redo_clear_selection(self) -> None:
        ok_checker = lambda u, x, n: [dict(status="ok") for _ in u]

        # 1. draw
        app = FakeApp(recenter=(270, 360))
        spy = _SpyPort(_make_port(app))
        DrawSession(spy, checker=ok_checker).draw([_u("CCO", "Ethanol")], RenderOptions())
        self._assert_cleared_before_front(spy, app, "draw")

        # 2. draw_reaction
        app = FakeApp(recenter=(270, 360))
        spy = _SpyPort(_make_port(app))
        rxn = ReactionScheme([_u("CCO", "EtOH")], [_u("CC=O", "MeCHO")], reagents="PCC")
        DrawSession(spy, checker=ok_checker).draw_reaction(rxn, RenderOptions())
        self._assert_cleared_before_front(spy, app, "draw_reaction")

        # 3. draw_scope
        app = FakeApp(recenter=(270, 360))
        spy = _SpyPort(_make_port(app))
        sc_res = generate_scope_units(core_smiles="c1ccc([R])cc1", substituents=["H", "Me", "OMe"])
        DrawSession(spy, checker=ok_checker).draw_scope(sc_res.units, RenderOptions(), cols=3)
        self._assert_cleared_before_front(spy, app, "draw_scope")

        # 4. draw_cycle
        app = FakeApp(recenter=(270, 360))
        spy = _SpyPort(_make_port(app))
        cyc = CatalyticCycleScheme(
            nodes=[CycleNodeSpec(_u_ph("Pd(0)L2")), CycleNodeSpec(_u_ph("Ar-Pd(II)-Br")), CycleNodeSpec(_u_ph("Ar-Pd(II)-R"))],
            edges=[CycleEdgeSpec(label="OA"), CycleEdgeSpec(label="TM"), CycleEdgeSpec(label="RE")],
        )
        DrawSession(spy, checker=ok_checker).draw_cycle(cyc, RenderOptions())
        self._assert_cleared_before_front(spy, app, "draw_cycle")

        # 5. draw_mechanism
        app = FakeApp(recenter=(270, 360))
        spy = _SpyPort(_make_port(app))
        mech = MechanismScheme(
            stages=[
                MechStageSpec("s1", "species", [_u("CC(C)(C)Br", "t-BuBr")]),
                MechStageSpec("s2", "species", [_u("C[C+](C)C", "t-Bu+")]),
            ],
            arrows=[MechArrowSpec("s1", "s2", reagents_above=["- Br-"])],
        )
        DrawSession(spy, checker=ok_checker).draw_mechanism(mech, RenderOptions())
        self._assert_cleared_before_front(spy, app, "draw_mechanism")

        # 6. apply_style (format_style)
        base_xml, _ = build_cdxml([depict("c1ccccc1", name="Benzene").mol2d])
        app = FakeApp(preload_cdxml=base_xml)
        spy = _SpyPort(_make_port(app))
        DrawSession(spy).apply_style(StyleFormatIR(style="RSC", scope="all"), get_style("rsc"))
        self._assert_cleared_before_front(spy, app, "apply_style")

        # 7. lint_chemistry (fix=True on orphan stray carbon atom)
        stray_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CDXML BoundingBox="0 0 540 720" BondLength="14.4">'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
            '<fragment id="10"><n id="11" p="100.00 100.00"/><n id="12" p="114.40 100.00"/>'
            '<b id="13" B="11" E="12" Order="1"/></fragment>'
            '<fragment id="20"><n id="21" p="200.00 200.00"/></fragment>'
            "</page></CDXML>"
        )
        app = FakeApp(preload_cdxml=stray_xml)
        spy = _SpyPort(_make_port(app))
        lrep = DrawSession(spy).lint_chemistry(LinterIR(scope="all", fix=True))
        self.assertGreater(lrep.meta.get("fixed", 0), 0)
        self._assert_cleared_before_front(spy, app, "lint_chemistry")

        # 8. annotate_properties (annotate)
        app = FakeApp(preload_cdxml=base_xml)
        spy = _SpyPort(_make_port(app))
        arep = DrawSession(spy).annotate_properties(PropertiesIR(scope="all", annotate=True))
        self.assertGreater(arep.meta.get("annotated", 0), 0)
        self._assert_cleared_before_front(spy, app, "annotate_properties")

        # 9. patch_canvas (edit_canvas)
        app = FakeApp(preload_cdxml=base_xml)
        spy = _SpyPort(_make_port(app))
        edit_ir = EditCanvasIR(
            operations=[PatchOperationIR(op="update_text", target_text="Benzene", new_text="Toluene")],
            use_selection=False,
        )
        prep = DrawSession(spy).patch_canvas(edit_ir)
        self.assertEqual(prep.meta.get("applied"), 1)
        self._assert_cleared_before_front(spy, app, "patch_canvas")

        # 10. Runner.undo and Runner.restore (redo)
        app = FakeApp(preload_cdxml=base_xml)
        undo_spies: list[_SpyPort] = []

        def _spy_factory():
            s = _SpyPort(_make_port(app))
            undo_spies.append(s)
            return s

        runner = Runner({}, port_factory=_spy_factory)
        u_res = runner.undo(base_xml)
        self.assertTrue(u_res.ok)
        self.assertIn("clear_selection", undo_spies[-1].calls)
        self.assertFalse(app.docs[0].has_selection)

        r_res = runner.restore(base_xml)
        self.assertTrue(r_res.ok)
        self.assertIn("clear_selection", undo_spies[-1].calls)
        self.assertFalse(app.docs[0].has_selection)


class TestArea2ZeroPageBreakSlicing(unittest.TestCase):
    def test_draw_session_does_not_falsely_expand_num_pages_wide_on_505_to_525pt_content(self) -> None:
        # 505-525 pt single-page reaction/mechanism on default Pages mode (DrawingSpace=0, 540x720)
        app = FakeApp(page=(540, 720), drawing_space=0, recenter=(270, 360))
        port = _make_port(app)
        # Compact 4-stage mechanism whose right edge lands around 495-525 pt
        sc = MechanismScheme(
            stages=[
                MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "t-BuBr")]),
                MechStageSpec(
                    "ts1",
                    "ts",
                    [_u("C[C:1](C)(C)[Br:2]", "TS1", partial_bonds=[(1, 2, "breaking")])],
                    annotations=[MechAnnotationSpec("delta_plus", 1), MechAnnotationSpec("delta_minus", 2)],
                ),
                MechStageSpec("cat", "species", [_u("C[C+:1](C)C", "t-Bu+")]),
                MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "t-BuOH"), _u("[OH3+]", "H3O+")]),
                MechStageSpec("p_e1", "species", [_u("CC(=C)C", "Isobutene"), _u("[OH3+]", "H3O+")]),
            ],
            arrows=[
                MechArrowSpec("s0", "ts1", conditions_below=["RDS"]),
                MechArrowSpec("ts1", "cat", reagents_above=["- Br-"]),
                MechArrowSpec("cat", "p_sn1", reagents_above=["H2O"], branch="upper"),
                MechArrowSpec("cat", "p_e1", reagents_above=["H2O"], branch="lower"),
            ],
            layout="branched",
        )
        res = plan_mechanism_layout(sc, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res.cdxml)
        self.assertEqual(root.find("page").get("WidthPages"), "1")
        self.assertLessEqual(res.rect.width, 504.0 + 0.5)
        self.assertTrue(ga.audit_pairwise_text_overlaps(res.cdxml, min_area_pt2=0.0).passed)
        _assert_monochrome(self, res.cdxml, "4-col branched SN1/E1")

        # Draw into fresh doc: switches into Poster mode (DrawingSpace=1) while conserving
        # single-page Width/Height whenever content fits within single-page bounds (WidthPages=1, HeightPages=1)!
        DrawSession(port, checker=lambda u, x, n: [dict(status="ok") for _ in u]).draw_mechanism(sc, RenderOptions())
        self.assertEqual(app.docs[0].DrawingSpace, 1)
        self.assertEqual(app.docs[0].NumPagesWide, 1)
        self.assertEqual(app.docs[0].NumPagesHigh, 1)
        grp0 = app.docs[0].groups[0]
        self.assertEqual(app.docs[0].Width, 540.0)
        self.assertEqual(app.docs[0].Height, 720.0)
        self.assertGreaterEqual(app.docs[0].Width, max(540.0, grp0.Right))
        self.assertGreaterEqual(app.docs[0].Height, max(720.0, grp0.Bottom))
        self.assertFalse(app.docs[0].has_selection)

        # A4 (523.2 x 769.8 pt) single-page poster conservation: <= 504 pt content keeps exact 523.2 x 769.8!
        app_a4 = FakeApp(page=(523.2, 769.8), drawing_space=0, recenter=(261.6, 384.9))
        p_a4 = _make_port(app_a4)
        DrawSession(p_a4, checker=lambda u, x, n: [dict(status="ok") for _ in u]).draw_mechanism(sc, RenderOptions())
        self.assertEqual(app_a4.docs[0].DrawingSpace, 1)
        self.assertEqual(app_a4.docs[0].NumPagesWide, 1)
        self.assertEqual(app_a4.docs[0].NumPagesHigh, 1)
        self.assertAlmostEqual(app_a4.docs[0].Width, 523.2, places=2)
        self.assertAlmostEqual(app_a4.docs[0].Height, 769.8, places=2)

        # Also explicitly test 510 pt right edge via DrawSession.draw_reaction on Pages mode
        wide_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CDXML BoundingBox="0 0 540 720" BondLength="14.4">'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
            '<group id="2"><fragment id="3">'
            '<n id="4" p="20.00 100.00"/><n id="5" p="515.00 100.00"/>'
            '<b id="6" B="4" E="5" Order="1"/>'
            "</fragment></group></page></CDXML>"
        )
        app2 = FakeApp(page=(540, 720), drawing_space=0)
        p2 = _make_port(app2)
        p2.attach()
        p2.ensure_document()
        p2.restore_snapshot(wide_xml)
        self.assertEqual(app2.docs[0].NumPagesWide, 1, "515 pt content must not expand NumPagesWide to 2")

    def test_five_stage_branched_sn1_e1_zero_page_break_slicing_and_poster_sync(self) -> None:
        # Full 5-column branched SN1/E1 (User Screenshot 4: t-BuBr -> TS1 -> t-Bu+ -> (TS2 -> t-BuOH | E1 + H3O+))
        sc5 = MechanismScheme(
            stages=[
                MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "t-BuBr")], label="叔丁基溴"),
                MechStageSpec(
                    "ts1",
                    "ts",
                    [_u("C[C:1](C)(C)[Br:2]", "TS1", partial_bonds=[(1, 2, "breaking")])],
                    label="过渡态 1（电离）",
                    annotations=[MechAnnotationSpec("delta_plus", 1), MechAnnotationSpec("delta_minus", 2)],
                ),
                MechStageSpec("cat", "species", [_u("C[C+:1](C)C", "t-Bu+"), _u("[Br-]", "Br-")], label="碳正离子"),
                MechStageSpec(
                    "ts2",
                    "ts",
                    [_u("C[C:1](C)C.[OH2:2]", "TS2", partial_bonds=[(1, 2, "forming")])],
                    bracket_charge="+",
                    label="过渡态 2",
                ),
                MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "t-BuOH"), _u("[OH3+]", "H3O+")], label="SN1 产物"),
                MechStageSpec("p_e1", "species", [_u("CC(=C)C", "异丁烯"), _u("[OH3+]", "H3O+")], label="E1 产物"),
            ],
            arrows=[
                MechArrowSpec("s0", "ts1", conditions_below=["慢 (RDS)"]),
                MechArrowSpec("ts1", "cat"),
                MechArrowSpec("cat", "ts2", reagents_above=["H2O"], branch="upper"),
                MechArrowSpec("ts2", "p_sn1", reagents_above=["- H+"]),
                MechArrowSpec("cat", "p_e1", reagents_above=["H2O"], conditions_below=["E1"], branch="lower"),
            ],
            layout="branched",
        )
        res5 = plan_mechanism_layout(sc5, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(res5.cdxml)
        page = root.find("page")
        self.assertEqual(page.get("WidthPages"), "1", "Ultra-wide poster mechanism must keep WidthPages=1")
        self.assertEqual(page.get("DrawingSpace"), "poster")
        pbb = [float(v) for v in (page.get("BoundingBox") or "0 0 0 0").split()]
        self.assertGreaterEqual(pbb[2], res5.rect.right)
        self.assertTrue(ga.audit_pairwise_text_overlaps(res5.cdxml, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(res5.cdxml).passed)
        self.assertEqual(lint_cdxml(res5.cdxml).error_count, 0)
        _assert_monochrome(self, res5.cdxml, "5-col branched SN1/E1")

        # When inserted via ComPort into fresh DrawingSpace=0 doc, poster CDXML switches doc.DrawingSpace = 1
        app = FakeApp(page=(540, 720), drawing_space=0, recenter=(270, 360))
        port = _make_port(app)
        DrawSession(port, checker=lambda u, x, n: [dict(status="ok") for _ in u]).draw_mechanism(sc5, RenderOptions())
        self.assertEqual(app.docs[0].DrawingSpace, 1)
        self.assertEqual(app.docs[0].NumPagesWide, 1)
        self.assertEqual(app.docs[0].NumPagesHigh, 1)
        grp5 = app.docs[0].groups[0]
        self.assertGreaterEqual(app.docs[0].Width, max(540.0, grp5.Right + 72.0))
        self.assertGreaterEqual(app.docs[0].Height, max(720.0, grp5.Bottom + 72.0))
        self.assertFalse(app.docs[0].has_selection)

    def test_draw_mechanism_horizontal_recentering_for_490_to_504pt_without_page_expansion(self) -> None:
        # Construct a 496 pt mechanism (between page_w-54=486 and page_w-24=516) with FakeApp recenter
        sc = MechanismScheme(
            stages=[
                MechStageSpec("s0", "species", [_u("CC(C)(C)Br", "t-BuBr")]),
                MechStageSpec(
                    "ts1",
                    "ts",
                    [_u("C[C:1](C)(C)[Br:2]", "TS1", partial_bonds=[(1, 2, "breaking")])],
                    annotations=[MechAnnotationSpec("delta_plus", 1), MechAnnotationSpec("delta_minus", 2)],
                ),
                MechStageSpec("cat", "species", [_u("C[C+:1](C)C", "t-Bu+")]),
                MechStageSpec("p_sn1", "species", [_u("CC(C)(C)O", "t-BuOH"), _u("[OH3+]", "H3O+")]),
                MechStageSpec("p_e1", "species", [_u("CC(=C)C", "Isobutene"), _u("[OH3+]", "H3O+")]),
            ],
            arrows=[
                MechArrowSpec("s0", "ts1", conditions_below=["RDS"]),
                MechArrowSpec("ts1", "cat", reagents_above=["- Br-"]),
                MechArrowSpec("cat", "p_sn1", reagents_above=["H2O"], branch="upper"),
                MechArrowSpec("cat", "p_e1", reagents_above=["H2O"], branch="lower"),
            ],
            layout="branched",
        )
        # Inflate bounds by +18 pt per side so actual width falls near ~495 pt (> 486 and <= 516)
        app = FakeApp(page=(540, 720), drawing_space=0, recenter=(300, 360), inflate=18.0)
        port = _make_port(app)
        DrawSession(port, checker=lambda u, x, n: [dict(status="ok") for _ in u]).draw_mechanism(sc, RenderOptions())
        self.assertEqual(app.docs[0].NumPagesWide, 1)
        grp = app.docs[0].groups[0]
        self.assertGreaterEqual(grp.Left, 17.5)
        self.assertLessEqual(grp.Right, 522.5)
        self.assertFalse(app.docs[0].has_selection)

    def test_com_port_preserves_long_coord_bonds_during_paste_and_restores_doc_bond_length(self) -> None:
        from chemchat.coord_templates import build_coord_template

        app = FakeApp(page=(540, 720), drawing_space=0)
        doc = app.docs[0]
        seen_bl_during_put: list[float] = []

        class _MockSettings:
            def __init__(self) -> None:
                self.BondLength = 14.4

        doc.Settings = _MockSettings()
        orig_put = doc.Objects._put

        def _spy_put(mime, data):
            seen_bl_during_put.append(float(doc.Settings.BondLength))
            return orig_put(mime, data)

        doc.Objects._put = _spy_put
        port = _make_port(app)
        port.attach()
        port.ensure_document()

        m_pd = build_coord_template(
            "square_planar",
            {"metal": "Pd", "ligands": ["PPh3", "Cl", "PPh3", "Cl"], "isomer": "trans", "dative": "auto"},
            name="trans-PdCl2(PPh3)2",
        )
        pd_xml, _ = build_cdxml([m_pd], style="ACS 1996")
        port.insert(pd_xml, "text/xml")
        self.assertEqual(len(seen_bl_during_put), 1)
        self.assertGreaterEqual(seen_bl_during_put[0], 30.0)
        self.assertAlmostEqual(doc.Settings.BondLength, 14.4, places=3)
        self.assertEqual(doc.DrawingSpace, 1)
        self.assertEqual(doc.NumPagesWide, 1)
        self.assertEqual(doc.NumPagesHigh, 1)


class TestArea3BalancedMultistepReactionLayoutAndAgentNote(unittest.TestCase):
    def test_compact_3step_reaction_fits_single_row(self) -> None:
        rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec([_u("CCO", "EtOH")], [_u("CC=O", "MeCHO")], ["PCC"], ["DCM"], "90%"),
                ReactionStepSpec([_u("CC=O", "MeCHO")], [_u("CC(=O)O", "AcOH")], ["KMnO4"], ["H2O"], "88%"),
                ReactionStepSpec([_u("CC(=O)O", "AcOH")], [_u("CC(=O)OCC", "EtOAc")], ["EtOH, H+"], ["reflux"], "85%"),
            ]
        )
        _, xml, rect = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
        root = ET.fromstring(xml)
        frags = list(root.iter("fragment"))
        self.assertEqual(len(frags), 4)
        cys = [
            (float(f.get("BoundingBox").split()[1]) + float(f.get("BoundingBox").split()[3])) / 2.0
            for f in frags
        ]
        # All 4 molecules on ONE horizontal row!
        self.assertLessEqual(max(cys) - min(cys), 1.0, f"Expected single row, got cys={cys}")
        pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed, pb)
        self.assertEqual(pb.width_pages, 1)
        self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_scheme_hygiene(xml).passed)
        _assert_monochrome(self, xml, "compact 3-step single row")

    def test_gf01_and_chinese_aspirin_amide_single_row_fit_and_bulky_2x2_fallback(self) -> None:
        # 4 compact benzene derivatives (GF-01 & CN-Aspirin-Amide) now fit cleanly on ONE horizontal row <= 504 pt
        cases = [
            ("GF-01", ["Salicylic acid", "Aspirin", "Acyl chloride", "Amide"]),
            ("CN-Aspirin-Amide", ["水杨酸", "阿司匹林", "2-乙酰氧基苯甲酰氯", "N-甲基-2-乙酰氧基苯甲酰胺"]),
        ]
        for label, names in cases:
            with self.subTest(case=label):
                rxn = ReactionPathwayScheme(
                    steps=[
                        ReactionStepSpec(
                            [_u("O=C(O)c1ccccc1O", names[0])],
                            [_u("CC(=O)Oc1ccccc1C(=O)O", names[1])],
                            ["Ac2O", "H2SO4"],
                            ["60 °C, 1 h"],
                            "92%",
                        ),
                        ReactionStepSpec(
                            [_u("CC(=O)Oc1ccccc1C(=O)O", names[1])],
                            [_u("CC(=O)Oc1ccccc1C(=O)Cl", names[2])],
                            ["SOCl2"],
                            ["reflux, 2 h"],
                            "",
                            arrow_type="single",
                        ),
                        ReactionStepSpec(
                            [_u("CC(=O)Oc1ccccc1C(=O)Cl", names[2])],
                            [_u("CC(=O)Oc1ccccc1C(=O)NC", names[3])],
                            ["MeNH2"],
                            ["DCM, 0 °C"],
                            "85%",
                        ),
                    ]
                )
                _, xml, rect = plan_reaction_layout(rxn, page_w=540.0, style="ACS 1996")
                root = ET.fromstring(xml)
                frags = list(root.iter("fragment"))
                self.assertEqual(len(frags), 4)
                cys = [
                    (float(f.get("BoundingBox").split()[1]) + float(f.get("BoundingBox").split()[3])) / 2.0
                    for f in frags
                ]
                # Single crisp horizontal row!
                self.assertLessEqual(max(cys) - min(cys), 1.0, f"{label} expected single row, got cys={cys}")

                pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
                self.assertTrue(pb.passed, pb)
                self.assertEqual(pb.width_pages, 1)
                self.assertTrue(ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0).passed)
                self.assertTrue(ga.audit_cjk_font_hygiene(xml).passed)
                self.assertTrue(ga.audit_scheme_hygiene(xml).passed)
                self.assertEqual(lint_cdxml(xml).issues, [])
                _assert_monochrome(self, xml, label)

                # All 5 journals pass style_apply with zero lint errors
                for jid in ("acs", "rsc", "wiley", "nature", "adv_synth_catal"):
                    styled = apply_style_to_cdxml(xml, jid, scope="all")
                    self.assertTrue(ga.audit_root_style_attrs(styled.cdxml, jid, tol=1e-3).passed, jid)
                    self.assertEqual(lint_cdxml(styled.cdxml).error_count, 0, jid)

        # Genuinely bulky 4-molecule route (> 504 pt) falls back to strict 2x2 column-aligned grid
        bulky_rxn = ReactionPathwayScheme(
            steps=[
                ReactionStepSpec(
                    [_u("O=C(O)c1ccc(-c2ccccc2)cc1", "Biphenyl acid")],
                    [_u("O=C(Cl)c1ccc(-c2ccccc2)cc1", "Biphenyl chloride")],
                    ["SOCl2, DMF"],
                    ["DCM, reflux, 3 h"],
                    "95%",
                ),
                ReactionStepSpec(
                    [_u("O=C(Cl)c1ccc(-c2ccccc2)cc1", "Biphenyl chloride")],
                    [_u("CNC(=O)c1ccc(-c2ccccc2)cc1", "Biphenyl amide")],
                    ["MeNH2, Et3N"],
                    ["THF, 0 °C to rt, 4 h"],
                    "89%",
                ),
                ReactionStepSpec(
                    [_u("CNC(=O)c1ccc(-c2ccccc2)cc1", "Biphenyl amide")],
                    [_u("CNCCc1ccc(-c2ccccc2)cc1", "Biphenyl amine")],
                    ["LiAlH4"],
                    ["THF, reflux, 6 h"],
                    "81%",
                ),
            ]
        )
        _, b_xml, _ = plan_reaction_layout(bulky_rxn, page_w=540.0, style="ACS 1996")
        b_root = ET.fromstring(b_xml)
        b_frags = list(b_root.iter("fragment"))
        self.assertEqual(len(b_frags), 4)
        b_cxs = [
            (float(f.get("BoundingBox").split()[0]) + float(f.get("BoundingBox").split()[2])) / 2.0
            for f in b_frags
        ]
        self.assertLessEqual(abs(b_cxs[0] - b_cxs[2]), 2.0, f"Bulky 2x2 Col 1 misaligned: {b_cxs}")
        self.assertLessEqual(abs(b_cxs[1] - b_cxs[3]), 2.0, f"Bulky 2x2 Col 2 misaligned: {b_cxs}")
        b_arrows = list(b_root.iter("arrow"))
        self.assertEqual(len(b_arrows), 3)
        self.assertLessEqual(abs(float(b_arrows[0].get("Tail3D").split()[0]) - float(b_arrows[2].get("Tail3D").split()[0])), 1.0)
        self.assertLessEqual(abs(float(b_arrows[0].get("Head3D").split()[0]) - float(b_arrows[2].get("Head3D").split()[0])), 1.0)
        self.assertTrue(ga.audit_page_and_bounds(b_xml, max_width_pt=504.0, min_left_pt=36.0).passed)
        self.assertTrue(ga.audit_pairwise_text_overlaps(b_xml, min_area_pt2=0.0).passed)
        self.assertEqual(lint_cdxml(b_xml).issues, [])

    def test_agent_system_socl2_irreversibility_note_and_budgets(self) -> None:
        self.assertIn("SOCl2", agent.SYSTEM)
        self.assertIn("single", agent.SYSTEM)
        self.assertIn("equilibrium", agent.SYSTEM)
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.SYSTEM), 6000)
        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)


class TestArea4LocantItalicsAndComplexSubscripts(unittest.TestCase):
    def test_cjk_locant_and_stereo_prefix_italics_and_hygiene(self) -> None:
        cases = [
            ("N-甲基-2-乙酰氧基苯甲酰胺", ["N"]),
            ("O-甲基", ["O"]),
            ("2-O-甲基", ["O"]),
            ("N,N-二甲基甲酰胺", ["N", "N"]),
            ("S-甲基", ["S"]),
            ("P-配体", ["P"]),
            ("C-酰化", ["C"]),
            ("o-二甲苯", ["o"]),
            ("p-甲苯", ["p"]),
            ("cis-烯烃", ["cis"]),
            ("trans-烯烃", ["trans"]),
            ("1H-吲哚", ["H"]),
            ("2H-吡喃", ["H"]),
        ]
        for text, expected_italics in cases:
            with self.subTest(text=text):
                rr = rich_runs_detailed(text, base_face=FACE_BOLD)
                self.assertTrue(rr.has_italic, f"Expected italic in {text!r}: {rr.runs}")
                got_italics = [seg for seg, face in rr.runs if face & FACE_ITALIC]
                self.assertEqual(got_italics, expected_italics, f"{text!r} -> {rr.runs}")
                # CJK-containing captions must be crisp non-bold!
                self.assertTrue(
                    all((face & FACE_BOLD) == 0 for _, face in rr.runs),
                    f"CJK caption {text!r} must be non-bold: {rr.runs}",
                )
                # Serialize to CDXML and verify CJK font hygiene
                s_xml = runs_to_cdxml(
                    rr.runs, FONT_ID, 10, greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID
                )
                doc_xml = (
                    '<CDXML><fonttable>'
                    f'<font id="{FONT_ID}" charset="iso-8859-1" name="Arial"/>'
                    f'<font id="{GREEK_FONT_ID}" charset="iso-8859-1" name="Times New Roman"/>'
                    f'<font id="{CJK_FONT_ID}" charset="gb2312" name="Microsoft YaHei"/>'
                    f'</fonttable><page id="1" BoundingBox="0 0 540 720">'
                    f'<t id="2" p="100 100">{s_xml}</t></page></CDXML>'
                )
                cjk = ga.audit_cjk_font_hygiene(doc_xml)
                self.assertTrue(cjk.passed, cjk.violations)

        # Exact structural check on N-甲基-2-乙酰氧基苯甲酰胺
        rr_am = rich_runs_detailed("N-甲基-2-乙酰氧基苯甲酰胺", base_face=FACE_BOLD)
        s_am = runs_to_cdxml(rr_am.runs, FONT_ID, 10, greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID)
        t_el = ET.fromstring(f"<t>{s_am}</t>")
        parsed = [(s.text, int(s.get("font")), int(s.get("face"))) for s in t_el.findall("s")]
        self.assertEqual(
            parsed,
            [
                ("N", FONT_ID, FACE_ITALIC),
                ("-", FONT_ID, FACE_PLAIN),
                ("甲基", CJK_FONT_ID, FACE_PLAIN),
                ("-2-", FONT_ID, FACE_PLAIN),
                ("乙酰氧基苯甲酰胺", CJK_FONT_ID, FACE_PLAIN),
            ],
        )

    def test_stereo_locant_prefixed_coordination_complexes_get_both_italic_and_subscripts(self) -> None:
        # trans-PdCl2(PPh3)2 -> italic trans + subscripted 2, 3, 2
        rr_pd = rich_runs_detailed("trans-PdCl2(PPh3)2", base_face=FACE_PLAIN, formula_mode="explicit")
        self.assertTrue(rr_pd.has_italic)
        self.assertTrue(rr_pd.has_formula)
        self.assertEqual(
            rr_pd.runs,
            [
                ("trans", FACE_ITALIC),
                ("-PdCl", FACE_PLAIN),
                ("2", FACE_SUBSCRIPT),
                ("(PPh", FACE_PLAIN),
                ("3", FACE_SUBSCRIPT),
                (")", FACE_PLAIN),
                ("2", FACE_SUBSCRIPT),
            ],
        )

        # Formula mode (for arrow conditions)
        rr_pd_f = rich_runs_detailed("trans-PdCl2(PPh3)2", base_face=FACE_PLAIN, formula_mode="formula")
        self.assertEqual(
            rr_pd_f.runs,
            [("trans", FACE_ITALIC), ("-", FACE_PLAIN), ("PdCl2(PPh3)2", FACE_FORMULA)],
        )

        # cis-PtCl2(NH3)2
        rr_pt = rich_runs_detailed("cis-PtCl2(NH3)2", base_face=FACE_PLAIN, formula_mode="explicit")
        self.assertEqual(
            rr_pt.runs,
            [
                ("cis", FACE_ITALIC),
                ("-PtCl", FACE_PLAIN),
                ("2", FACE_SUBSCRIPT),
                ("(NH", FACE_PLAIN),
                ("3", FACE_SUBSCRIPT),
                (")", FACE_PLAIN),
                ("2", FACE_SUBSCRIPT),
            ],
        )

        # fac-Ir(ppy)3 and ionic cis-[Co(NH3)4Cl2]+ and S-PdCl2
        rr_fac = rich_runs_detailed("fac-Ir(ppy)3", base_face=FACE_PLAIN)
        self.assertIn(("fac", FACE_ITALIC), rr_fac.runs)
        self.assertIn(("3", FACE_SUBSCRIPT), rr_fac.runs)

        rr_co = rich_runs_detailed("cis-[Co(NH3)4Cl2]+", base_face=FACE_PLAIN)
        self.assertIn(("cis", FACE_ITALIC), rr_co.runs)
        self.assertIn(("3", FACE_SUBSCRIPT), rr_co.runs)
        self.assertIn(("4", FACE_SUBSCRIPT), rr_co.runs)
        self.assertIn(("2", FACE_SUBSCRIPT), rr_co.runs)
        self.assertIn(("+", FACE_SUPERSCRIPT), rr_co.runs)

        rr_spd = rich_runs_detailed("S-PdCl2", base_face=FACE_PLAIN)
        self.assertIn(("S", FACE_ITALIC), rr_spd.runs)
        self.assertIn(("2", FACE_SUBSCRIPT), rr_spd.runs)

        # Negatives remain untouched
        for neg in ("C-H", "C-Br", "O-H", "N-H", "Ph-O-Me", "Francis", "transition"):
            rr_neg = rich_runs_detailed(neg)
            self.assertFalse(rr_neg.has_italic, f"False positive italic on {neg!r}: {rr_neg.runs}")


class TestArea5CrispNonBoldCJKAndHalfWidthParentheses(unittest.TestCase):
    def test_cjk_captions_non_bold_while_ascii_captions_keep_bold(self) -> None:
        # CJK captions (pure & mixed) are non-bold
        for cjk_txt in ("水杨酸", "阿司匹林", "2-乙酰氧基苯甲酰氯", "N-甲基-2-乙酰氧基苯甲酰胺", "S_N2 过渡态", "SN1 产物 (H2O)"):
            runs = rich_runs(cjk_txt, base_face=FACE_BOLD)
            self.assertIsNotNone(runs, cjk_txt)
            self.assertTrue(all((f & FACE_BOLD) == 0 for _, f in runs), f"{cjk_txt} kept bold: {runs}")

        # Pure English/ASCII captions & compound numbers remain bold
        for asc_txt in ("Salicylic acid", "Aspirin", "3a", "(S)-fluoxetine", "trans-PdCl2(PPh3)2"):
            rr = rich_runs_detailed(asc_txt, base_face=FACE_BOLD)
            self.assertTrue(all((f & FACE_BOLD) != 0 for _, f in rr.runs), f"{asc_txt} lost bold: {rr.runs}")

        # End-to-end CDXML check across build_cdxml & build_scope_cdxml
        xml_cjk, _ = build_cdxml([depict("O=C(O)c1ccccc1O", name="水杨酸").mol2d, depict("c1ccccc1", name="3a").mol2d])
        root = ET.fromstring(xml_cjk)
        for t in root.iter("t"):
            txt = "".join(t.itertext())
            if "水杨酸" in txt:
                self.assertTrue(all((int(s.get("face") or "0") & FACE_BOLD) == 0 for s in t.findall("s")))
            elif txt == "3a":
                self.assertTrue(all((int(s.get("face") or "0") & FACE_BOLD) != 0 for s in t.findall("s")))
        self.assertTrue(ga.audit_cjk_font_hygiene(xml_cjk).passed)

        # Scope Chinese title non-bold while 3a/3b labels stay bold
        sc_res = generate_scope_units(core_smiles="c1ccc([R])cc1", substituents=["H", "Me"])
        scope_xml, _ = build_scope_cdxml(sc_res.units, title="底物拓展表", style="ACS 1996")
        sroot = ET.fromstring(scope_xml)
        for t in sroot.iter("t"):
            txt = "".join(t.itertext())
            if "底物拓展表" in txt:
                self.assertTrue(all((int(s.get("face") or "0") & FACE_BOLD) == 0 for s in t.findall("s")))
            elif txt in ("3a", "3b"):
                self.assertTrue(all((int(s.get("face") or "0") & FACE_BOLD) != 0 for s in t.findall("s")))
        self.assertTrue(ga.audit_cjk_font_hygiene(scope_xml).passed)

    def test_fullwidth_parentheses_normalized_compactly_with_cjk_hygiene(self) -> None:
        self.assertEqual(normalize_parentheses("（ 反式 ）"), "(反式)")
        self.assertEqual(normalize_parentheses("（反式）"), "(反式)")
        self.assertEqual(normalize_parentheses("过渡态 1（电离）"), "过渡态 1 (电离)")
        self.assertEqual(normalize_parentheses("过渡态 1（ 反式 ）"), "过渡态 1 (反式)")
        self.assertEqual(normalize_parentheses("水杨酸（乙酰化）"), "水杨酸 (乙酰化)")
        self.assertEqual(normalize_parentheses("过渡态 1 (电离)"), "过渡态 1 (电离)")
        # Chemical formulas with ASCII parens untouched
        self.assertEqual(normalize_parentheses("Pd(PPh3)4"), "Pd(PPh3)4")

        # Full-width parens wrapping SN1 -> normalized AND SN1 properly subscripted!
        rr = rich_runs_detailed("碳正离子（SN1）", base_face=FACE_BOLD)
        joined = "".join(t for t, _ in rr.runs)
        self.assertEqual(joined, "碳正离子 (SN1)")
        self.assertNotIn("（", joined)
        self.assertNotIn("）", joined)
        self.assertIn(("N", FACE_SUBSCRIPT), rr.runs)
        self.assertTrue(all((f & FACE_BOLD) == 0 for _, f in rr.runs))

        s_xml = runs_to_cdxml(rr.runs, FONT_ID, 10, greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID)
        doc_xml = (
            '<CDXML><fonttable>'
            f'<font id="{FONT_ID}" charset="iso-8859-1" name="Arial"/>'
            f'<font id="{GREEK_FONT_ID}" charset="iso-8859-1" name="Times New Roman"/>'
            f'<font id="{CJK_FONT_ID}" charset="gb2312" name="Microsoft YaHei"/>'
            f'</fonttable><page id="1" BoundingBox="0 0 540 720">'
            f'<t id="2" p="100 100">{s_xml}</t></page></CDXML>'
        )
        cjk = ga.audit_cjk_font_hygiene(doc_xml)
        self.assertTrue(cjk.passed, cjk.violations)


if __name__ == "__main__":
    unittest.main()

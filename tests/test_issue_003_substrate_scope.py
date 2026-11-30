"""ISSUE-003 底物拓展表批量生成（Substrate Scope Grid Generator）离线回归测试。"""
from __future__ import annotations

import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from rdkit import Chem

from chemchat.driver.com_port import ComPort
from chemchat.driver.session import DrawSession
from chemchat.ir import IRValidationError, SubstrateScopeIR, scope_from_plan
from chemchat.model import Atom2D, Bond2D, Mol2D
from chemchat.options import RenderOptions
from chemchat.placement import find_violations, pack_grid
from chemchat.runner import Runner
from chemchat.scope import (
    ScopeCoreError,
    ScopeError,
    ScopeNeedsCombination,
    ScopeNeedsSite,
    build_scope_cdxml,
    build_sublabel,
    expand_combinations,
    generate_scope_units,
    make_labels,
    parse_core,
    resolve_substituent,
)
from chemchat.selfcheck import cdxml_to_core, cdxml_to_molblocks, compare
from chemchat.ui.controller import PanelController
from tests.fakecom import FakeApp


class _FakeView:
    def __init__(self):
        self.messages = []
        self.status = ""
        self.busy = False

    def set_status(self, text): self.status = text
    def set_busy(self, b): self.busy = b
    def show_message(self, text, level): self.messages.append((text, level))
    def clear_input(self): pass
    def get_input(self): return ""
    def focus_input(self): pass
    def open_settings(self): pass
    def after(self, ms, fn): fn()


def _make_cdxml_with_sites(sites: list[tuple[str, str]]) -> str:
    """构造含苯环母核与指定位点标签（如 [('R', 'GenericNickname'), ('X', 'TextOnly')]）的测试 CDXML。"""
    # 苯环 6 个碳原子 + 1~2 个位点原子
    coords = [
        (100.0, 100.0),
        (112.47, 107.20),
        (112.47, 121.60),
        (100.0, 128.80),
        (87.53, 121.60),
        (87.53, 107.20),
    ]
    site_coords = [(100.0, 85.60), (100.0, 143.20)]
    attach_idx = [1, 4]
    nodes = []
    for i, (x, y) in enumerate(coords, start=1):
        nodes.append(f'<n id="{i}" p="{x:.2f} {y:.2f}"/>')
    bonds = [
        '<b id="20" B="1" E="2" Order="2"/>',
        '<b id="21" B="2" E="3" Order="1"/>',
        '<b id="22" B="3" E="4" Order="2"/>',
        '<b id="23" B="4" E="5" Order="1"/>',
        '<b id="24" B="5" E="6" Order="2"/>',
        '<b id="25" B="6" E="1" Order="1"/>',
    ]
    for s_idx, (label, mode) in enumerate(sites):
        nid = 10 + s_idx
        sx, sy = site_coords[s_idx]
        if mode == "GenericNickname":
            nodes.append(
                f'<n id="{nid}" p="{sx:.2f} {sy:.2f}" NodeType="GenericNickname" GenericNickname="{label}">'
                f'<t id="{nid + 50}" p="{sx:.2f} {sy:.2f}"><s font="3" size="10" face="96">{label}</s></t></n>'
            )
        elif mode == "ExternalConnectionPoint":
            nodes.append(f'<n id="{nid}" p="{sx:.2f} {sy:.2f}" NodeType="ExternalConnectionPoint"/>')
        else:
            nodes.append(
                f'<n id="{nid}" p="{sx:.2f} {sy:.2f}">'
                f'<t id="{nid + 50}" p="{sx:.2f} {sy:.2f}"><s font="3" size="10" face="96">{label}</s></t></n>'
            )
        bonds.append(f'<b id="{30 + s_idx}" B="{attach_idx[s_idx]}" E="{nid}" Order="1"/>')

    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CDXML BoundingBox="0 0 540 720">'
        '<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
        f'<fragment id="2">{"".join(nodes)}{"".join(bonds)}</fragment>'
        '</page></CDXML>'
    )


def _chiral_core_cdxml() -> str:
    """构造含手性中心（楔形键）及苯环对位 R 基团的 CDXML。"""
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CDXML BoundingBox="0 0 540 720">'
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


class TestScopeIR(unittest.TestCase):
    def test_ir_roundtrip_and_scope_from_plan(self):
        plan = {
            "action": "generate_scope",
            "generate_scope": {
                "core_smiles": "c1ccc([R])cc1",
                "substituents": ["H", "Me", "OMe"],
                "columns": 3,
                "label_start": "3a",
                "show_ee": True,
            },
        }
        ir = scope_from_plan(plan)
        self.assertIsInstance(ir, SubstrateScopeIR)
        d = ir.to_dict()
        ir2 = SubstrateScopeIR.from_dict(d)
        self.assertEqual(ir2.to_dict(), d)
        self.assertTrue(ir2.show_ee)

    def test_ir_validation_errors(self):
        with self.assertRaises(IRValidationError):
            SubstrateScopeIR.from_dict({"substituents": []})
        with self.assertRaises(IRValidationError):
            SubstrateScopeIR.from_dict({"substituents": ["Me"], "combination": "invalid"})
        with self.assertRaises(IRValidationError):
            SubstrateScopeIR.from_dict({"substituents": ["Me"], "on_invalid": "boom"})
        with self.assertRaises(IRValidationError):
            SubstrateScopeIR.from_dict({"substituents": ["Me"], "columns": 0})
        with self.assertRaises(IRValidationError):
            SubstrateScopeIR.from_dict({"substituents": ["Me"], "columns": True})


class TestCoreAndSiteParsing(unittest.TestCase):
    def test_cdxml_sites_mapping_all_supported_labels(self):
        for lbl, mode in [
            ("R", "GenericNickname"),
            ("R1", "TextOnly"),
            ("X", "TextOnly"),
            ("Ar", "TextOnly"),
            ("*", "ExternalConnectionPoint"),
        ]:
            xml = _make_cdxml_with_sites([(lbl, mode)])
            cp = cdxml_to_core(xml)
            self.assertEqual(cp.site_order, [lbl])
            mol = Chem.MolFromMolBlock(cp.molblock, sanitize=True, removeHs=True)
            self.assertIsNotNone(mol)
            dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
            self.assertEqual(len(dummies), 1)

    def test_no_site_raises_needs_site(self):
        xml = _make_cdxml_with_sites([])
        with self.assertRaises(ScopeNeedsSite):
            parse_core(selection_cdxml=xml)

    def test_nickname_fragment_raises_clear_guide(self):
        xml = (
            '<CDXML><page id="1">'
            '<fragment id="2">'
            '<n id="10" p="100 100"/>'
            '<n id="11" p="114.4 100"><t id="12" p="114.4 100"><s>Boc</s></t>'
            '<fragment id="13"><n id="14" p="114.4 100"/></fragment></n>'
            '<b id="20" B="10" E="11" Order="1"/>'
            '</fragment></page></CDXML>'
        )
        with self.assertRaises(ScopeCoreError) as ctx:
            parse_core(selection_cdxml=xml)
        self.assertIn("Expand Label", str(ctx.exception))

    def test_multi_fragment_picks_first_with_site_and_preserves_molblocks(self):
        no_site_frag = (
            '<fragment id="1"><n id="1" p="10 10"/><n id="2" p="24.4 10"/>'
            '<b id="3" B="1" E="2" Order="1"/></fragment>'
        )
        site_frag = (
            '<fragment id="4"><n id="5" p="50 50"/>'
            '<n id="6" p="64.4 50" NodeType="GenericNickname" GenericNickname="R">'
            '<t id="7" p="64.4 50"><s>R</s></t></n>'
            '<b id="8" B="5" E="6" Order="1"/></fragment>'
        )
        xml = f'<CDXML><page id="99">{no_site_frag}{site_frag}</page></CDXML>'
        cp = cdxml_to_core(xml)
        self.assertEqual(cp.site_order, ["R"])
        self.assertTrue(cp.warnings)
        # 原有 cdxml_to_molblocks 不受影响
        blocks = cdxml_to_molblocks(xml)
        self.assertEqual(len(blocks), 2)


class TestSubstituentAttachmentAndOrientation(unittest.TestCase):
    def test_builtin_and_arbitrary_smiles_attachment(self):
        res = generate_scope_units(
            core_smiles="O=C(O)c1ccc([R])cc1",
            substituents=["H", "Me", "OMe", "Cl", "CF3", "NO2", "Ph", "Boc", "OTs", "Bpin", "t-Bu", "*C#N", "CCN"],
        )
        self.assertEqual(len(res.units), 13)
        expected_first_six = [
            "O=C(O)c1ccccc1",
            "Cc1ccc(C(=O)O)cc1",
            "COc1ccc(C(=O)O)cc1",
            "O=C(O)c1ccc(Cl)cc1",
            "O=C(O)c1ccc(C(F)(F)F)cc1",
            "O=C(O)c1ccc([N+](=O)[O-])cc1",
        ]
        for u, exp in zip(res.units[:6], expected_first_six):
            self.assertEqual(
                Chem.MolToSmiles(Chem.MolFromSmiles(u.smiles)),
                Chem.MolToSmiles(Chem.MolFromSmiles(exp)),
            )

    def test_invalid_substituent_skip_and_abort(self):
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["Me", "NOT_A_VALID_SUB_XYZ", "OMe"],
            on_invalid="skip",
        )
        self.assertEqual([u.name for u in res.units], ["3a", "3b"])
        self.assertEqual(len(res.invalid_substituents), 1)
        with self.assertRaises(ScopeError):
            generate_scope_units(
                core_smiles="c1ccc([R])cc1",
                substituents=["Me", "NOT_A_VALID_SUB_XYZ"],
                on_invalid="abort",
            )

    def test_core_orientation_consistency(self):
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1C(=O)OC",
            substituents=["H", "Me", "OMe", "Cl", "CF3", "NO2"],
        )
        # 对齐前 6 个重原子（苯环）相对坐标（平移至第 0 原子归零后比较）
        ref_pts = None
        for u in res.units:
            # 确认至少苯环核心几何一致：取质心对齐前 6 原子（同一 core 顺序一致）
            pts = [(a.x, a.y) for a in u.mol.atoms[:6]]
            ox, oy = pts[0]
            rel = [(x - ox, y - oy) for x, y in pts]
            if ref_pts is None:
                ref_pts = rel
            else:
                for (rx, ry), (px, py) in zip(ref_pts, rel):
                    self.assertLess(abs(rx - px), 0.5)
                    self.assertLess(abs(ry - py), 0.5)

    def test_chirality_preservation_smiles_and_cdxml(self):
        # 1. 手性 SMILES 母核
        res1 = generate_scope_units(
            core_smiles="C[C@@H](O)c1ccc([R])cc1",
            substituents=["H", "Me", "OMe", "Cl", "CF3", "NO2"],
        )
        for u in res1.units:
            self.assertIn("@", u.smiles)
            cdxml, _ = build_scope_cdxml([u])
            blocks = cdxml_to_molblocks(cdxml)
            cmp_res = compare(u.smiles, blocks[0])
            self.assertEqual(cmp_res["status"], "ok", cmp_res)

        # 2. 手性 CDXML 母核
        res2 = generate_scope_units(
            selection_cdxml=_chiral_core_cdxml(),
            substituents=["H", "Me", "OMe"],
        )
        for u in res2.units:
            self.assertIn("@", u.smiles)
            cdxml, _ = build_scope_cdxml([u])
            blocks = cdxml_to_molblocks(cdxml)
            cmp_res = compare(u.smiles, blocks[0])
            self.assertEqual(cmp_res["status"], "ok", cmp_res)


class TestCombinationsLabelsAndGrid(unittest.TestCase):
    def test_multisite_combination_modes(self):
        with self.assertRaises(ScopeNeedsCombination) as ctx:
            expand_combinations(["R1", "R2"], {"R1": ["H", "Me"], "R2": ["F", "Cl"]}, None)
        self.assertEqual(ctx.exception.zip_count, 2)
        self.assertEqual(ctx.exception.product_count, 4)

        zipped = expand_combinations(["R1", "R2"], {"R1": ["H", "Me"], "R2": ["F", "Cl"]}, "zip")
        self.assertEqual(len(zipped), 2)
        prod = expand_combinations(["R1", "R2"], {"R1": ["H", "Me"], "R2": ["F", "Cl"]}, "product")
        self.assertEqual(len(prod), 4)

        # 单值位点自动广播
        bcast = expand_combinations(["R1", "R2"], {"R1": ["H", "Me"], "R2": ["F"]}, None)
        self.assertEqual(len(bcast), 2)

        with self.assertRaises(IRValidationError):
            expand_combinations(["R1", "R2"], {"R1": ["H", "Me", "Et"], "R2": ["F", "Cl"]}, "zip")

    def test_make_labels_and_sublabel_and_no_smiles_leak(self):
        self.assertEqual(make_labels("3a", 6), ["3a", "3b", "3c", "3d", "3e", "3f"])
        self.assertEqual(make_labels("1", 3), ["1", "2", "3"])
        # 超过 3z 续成 3aa, 3ab
        labels_28 = make_labels("3a", 28)
        self.assertEqual(labels_28[25], "3z")
        self.assertEqual(labels_28[26], "3aa")
        self.assertEqual(labels_28[27], "3ab")
        self.assertEqual(make_labels("3Z", 2), ["3Z", "3AA"])

        self.assertEqual(build_sublabel("XX% yield", False), "XX% yield")
        self.assertEqual(build_sublabel("XX% yield", True), "XX% yield, XX% ee")

        # 任意 SMILES 不得印成标题或带 face="32" 下标
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["c1ccc(F)cc1"],
            show_ee=True,
        )
        cdxml, _ = build_scope_cdxml(res.units, title="c1ccccc1")
        self.assertNotIn("c1ccc(F)cc1", cdxml)
        self.assertNotIn("c1ccccc1", cdxml)
        self.assertNotIn('face="32"', cdxml)
        self.assertIn("3a", cdxml)
        self.assertIn("XX% yield, XX% ee", cdxml)

    def test_uniform_cols_and_bulky_no_overlap(self):
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["H", "Ph", "Boc", "OTs", "Bpin", "t-Bu"],
        )
        plan = pack_grid([u.mol for u in res.units], 3, page_w=540.0, page_h=720.0, uniform_cols=True)
        # 每列 cx 间距完全等距
        cxs = [pl.cell.cx for pl in plan.placed[:3]]
        self.assertAlmostEqual(cxs[1] - cxs[0], cxs[2] - cxs[1], places=2)
        rects = [pl.rect for pl in plan.placed]
        self.assertEqual([v for v in find_violations(rects, 540.0, 720.0) if v["type"] == "overlap"], [])
        self.assertGreaterEqual(min(r.left for r in rects), 0.0)


class TestSessionFileModeAndUndo(unittest.TestCase):
    def test_draw_scope_atomic_write_avoidance_and_undo(self):
        preload = (
            '<CDXML BoundingBox="0 0 540 720"><page id="1" BoundingBox="0 0 540 720">'
            '<group id="2"><fragment id="3"><n id="4" p="100 50"/><n id="5" p="114.4 50"/>'
            '<b id="6" B="4" E="5" Order="1"/></fragment></group></page></CDXML>'
        )
        app = FakeApp(preload_cdxml=preload)
        port = ComPort(app_factory=lambda: app)
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["H", "Me", "OMe", "Cl", "CF3", "NO2"],
        )
        session = DrawSession(port)
        rep = session.draw_scope(res.units, RenderOptions(), cols=3)
        self.assertEqual(rep.drawn, 6)
        self.assertEqual(rep.checks_ok, 6)
        # 整表仅调用一次 insert
        self.assertEqual(len(app.docs[0].puts), 1)
        # 避让已有内容（y >= 50 + 35）
        self.assertGreater(app.docs[0].groups[-1].Top, 80.0)

        # 单步 Undo 完整回滚
        runner = Runner({}, port_factory=lambda: ComPort(app_factory=lambda: app))
        u_res = runner.undo(rep.snapshot)
        self.assertTrue(u_res.ok)
        self.assertEqual(len(app.docs[0].groups), 1)

    def test_offline_fallback_and_failure_no_undo_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = FakeApp(supported_mimes=())
            app.docs[0].selected_xml = _make_cdxml_with_sites([("R", "GenericNickname")])
            plan_out = {
                "text": "",
                "plan": {
                    "action": "generate_scope",
                    "generate_scope": {
                        "use_selection": True,
                        "substituents": ["H", "Me", "OMe"],
                        "columns": 3,
                    },
                },
            }
            runner = Runner(
                {"out_dir": tmp},
                port_factory=lambda: ComPort(app_factory=lambda: app),
                plan_fn=lambda *a, **kw: plan_out,
                open_file_fn=lambda p: True,
            )
            rr = runner.run("生成底物表", "fake-key")
            self.assertTrue(rr.ok)
            self.assertEqual(rr.mode, "file")
            self.assertTrue(pathlib.Path(rr.file).exists())
            self.assertEqual(rr.checks_ok, 3)

            # 失败（无位点选区）不压入 Undo 栈
            app_nosite = FakeApp()
            app_nosite.docs[0].selected_xml = _make_cdxml_with_sites([])
            view = _FakeView()
            ctrl = PanelController(
                view,
                {"out_dir": tmp, "api_key": "k"},
                runner_factory=lambda cfg, emit: Runner(
                    cfg,
                    port_factory=lambda: ComPort(app_factory=lambda: app_nosite),
                    plan_fn=lambda *a, **kw: plan_out,
                    emit=emit,
                ),
            )
            res_fail = Runner(
                {"out_dir": tmp},
                port_factory=lambda: ComPort(app_factory=lambda: app_nosite),
                plan_fn=lambda *a, **kw: plan_out,
            ).run("生成底物表", "k")
            self.assertFalse(res_fail.ok)
            self.assertIn("替换位点", res_fail.summary)
            ctrl._finish(res_fail, runner=None)
            self.assertEqual(len(ctrl.undo_stack), 0)

    def test_poster_and_pages_auto_resize(self):
        # 1. Poster 模式（DrawingSpace=1）：已有内容在 y=650，新底物表纵向超出 720，且横向 5 列超出 540
        preload_tall = (
            '<CDXML BoundingBox="0 0 540 720"><page id="1" BoundingBox="0 0 540 720" DrawingSpace="poster">'
            '<group id="2"><fragment id="3"><n id="4" p="100 650"/><n id="5" p="114.4 650"/>'
            '<b id="6" B="4" E="5" Order="1"/></fragment></group></page></CDXML>'
        )
        app_poster = FakeApp(preload_cdxml=preload_tall, drawing_space=1)
        port_poster = ComPort(app_factory=lambda: app_poster)
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["H", "Me", "OMe", "Cl", "CF3", "NO2"],
        )
        session = DrawSession(port_poster)
        session.draw_scope(res.units, RenderOptions(), cols=5)
        self.assertGreater(app_poster.docs[0].Height, 720.0)
        self.assertGreater(app_poster.docs[0].Width, 540.0)
        self.assertGreaterEqual(app_poster.docs[0].Height, app_poster.docs[0].groups[-1].Bottom + 35.0)
        self.assertGreaterEqual(app_poster.docs[0].Width, app_poster.docs[0].groups[-1].Right + 35.0)

        # 2. Pages 模式（DrawingSpace=0）：纵向超出单页时扩展 NumPagesHigh >= 2
        app_pages = FakeApp(preload_cdxml=preload_tall, drawing_space=0)
        DrawSession(ComPort(app_factory=lambda: app_pages)).draw_scope(res.units, RenderOptions(), cols=3)
        self.assertGreaterEqual(app_pages.docs[0].NumPagesHigh, 2)

        # 3. 真实外框膨胀（inflate=25）在插入移动后触发二次扩页
        preload_edge = (
            '<CDXML BoundingBox="0 0 540 720"><page id="1" BoundingBox="0 0 540 720" DrawingSpace="poster">'
            '<group id="2"><fragment id="3"><n id="4" p="100 520"/><n id="5" p="114.4 520"/>'
            '<b id="6" B="4" E="5" Order="1"/></fragment></group></page></CDXML>'
        )
        app_inf = FakeApp(preload_cdxml=preload_edge, drawing_space=1, inflate=35.0)
        res3 = generate_scope_units(core_smiles="c1ccc([R])cc1", substituents=["H", "Me", "OMe"])
        DrawSession(ComPort(app_factory=lambda: app_inf)).draw_scope(res3.units, RenderOptions(), cols=3)
        self.assertGreaterEqual(app_inf.docs[0].Height, app_inf.docs[0].groups[-1].Bottom + 35.0)

    def test_left_margin_clamp_on_wide_grid(self):
        res = generate_scope_units(
            core_smiles="c1ccc([R])cc1",
            substituents=["H", "Ph", "Boc", "OTs", "Bpin", "OTBS"],
        )
        # 5 列超宽网格在 540pt 页面下，最左端必须被夹紧到 >= 36.0
        for ucols in (False, True):
            plan = pack_grid([u.mol for u in res.units], 5, page_w=540.0, page_h=720.0, uniform_cols=ucols)
            self.assertGreaterEqual(min(pl.rect.left for pl in plan.placed), 36.0 - 1e-6)

        app = FakeApp(drawing_space=1, inflate=25.0)
        DrawSession(ComPort(app_factory=lambda: app)).draw_scope(res.units, RenderOptions(), cols=5)
        self.assertGreaterEqual(app.docs[0].groups[-1].Left, 35.5)

    def test_replace_group_br_concise_subscripts_and_4d_orientation(self):
        # 构造 Methyl 4-bromobenzoate 选区 CDXML：左侧 -COOMe，右侧 -Br
        br_core_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<CDXML BoundingBox="0 0 540 720"><page id="1" BoundingBox="0 0 540 720">'
            '<fragment id="2">'
            '<n id="1" p="100.00 100.00"/>'
            '<n id="2" p="112.47 107.20"/>'
            '<n id="3" p="112.47 121.60"/>'
            '<n id="4" p="100.00 128.80"/>'
            '<n id="5" p="87.53 121.60"/>'
            '<n id="6" p="87.53 107.20"/>'
            '<n id="7" p="124.94 100.00" Element="35"/>'
            '<n id="8" p="75.06 128.80"/>'
            '<n id="9" p="75.06 143.20" Element="8"/>'
            '<n id="10" p="62.59 121.60" Element="8"/>'
            '<n id="11" p="50.12 128.80"/>'
            '<b id="20" B="1" E="2" Order="2"/><b id="21" B="2" E="3" Order="1"/>'
            '<b id="22" B="3" E="4" Order="2"/><b id="23" B="4" E="5" Order="1"/>'
            '<b id="24" B="5" E="6" Order="2"/><b id="25" B="6" E="1" Order="1"/>'
            '<b id="26" B="2" E="7" Order="1"/>'
            '<b id="27" B="5" E="8" Order="1"/>'
            '<b id="28" B="8" E="9" Order="2"/>'
            '<b id="29" B="8" E="10" Order="1"/>'
            '<b id="30" B="10" E="11" Order="1"/>'
            '</fragment></page></CDXML>'
        )
        res = generate_scope_units(
            selection_cdxml=br_core_xml,
            replace_group="Br",
            substituents=["t-Bu", "Ph", "2-naphthyl", "CO2Et", "NMe2", "OTBS"],
            label_start="4a",
            yields=["88%", "91%", "76%", "84%", "95%", "82%"],
        )
        self.assertEqual([u.name for u in res.units], ["4a", "4b", "4c", "4d", "4e", "4f"])
        self.assertEqual(res.units[0].mol.sub, "t-Bu, 88%")
        self.assertEqual(res.units[2].mol.sub, "2-Naph, 76%")
        self.assertEqual(res.units[3].mol.sub, "CO2Et, 84%")
        self.assertEqual(res.units[4].mol.sub, "NMe2, 95%")

        # 核对 4d 朝向：前 10 个核心原子（不含原 Br）保持左侧，新接入的 -CO2Et 原子在右侧
        u_4d = res.units[3]
        core_xs = [a.x for a in u_4d.mol.atoms[:10]]
        new_xs = [a.x for a in u_4d.mol.atoms[10:]]
        self.assertGreater(sum(new_xs) / len(new_xs), sum(core_xs) / len(core_xs))

        cdxml, _ = build_scope_cdxml(res.units)
        # CO2Et / NMe2 数字有下标，4a 与 84% 无下标
        self.assertIn('face="32">2</s>', cdxml)
        self.assertNotIn('face="32">4a</s>', cdxml)
        self.assertNotIn('face="32">84%</s>', cdxml)

    def test_controller_undo_redo_and_shortcut_guard(self):
        app = FakeApp()
        view = _FakeView()
        plan_out = {
            "text": "",
            "plan": {
                "action": "generate_scope",
                "generate_scope": {
                    "core_smiles": "c1ccc([R])cc1",
                    "substituents": ["H", "Me", "OMe"],
                },
            },
        }
        ctrl = PanelController(
            view,
            {"api_key": "k"},
            runner_factory=lambda cfg, emit: Runner(
                cfg,
                port_factory=lambda: ComPort(app_factory=lambda: app),
                plan_fn=lambda *a, **kw: plan_out,
                emit=emit,
            ),
            thread_factory=lambda target, args=(), daemon=True: type(
                "_SyncThread", (), {"start": lambda self: target(*args)}
            )(),
        )
        # 1. 生成
        ctrl.submit("生成底物表")
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 1)
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertEqual(len(ctrl.redo_stack), 0)

        # 2. /undo 撤销并压入 redo_stack
        ctrl.submit("/undo")
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 0)
        self.assertEqual(len(ctrl.undo_stack), 0)
        self.assertEqual(len(ctrl.redo_stack), 1)

        # 3. /redo 重做恢复画布并压回 undo_stack
        ctrl.submit("/redo")
        ctrl.pump()
        self.assertEqual(len(app.docs[0].groups), 1)
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertEqual(len(ctrl.redo_stack), 0)

        # 4. 再次撤销后，新生成操作清空 redo_stack
        ctrl.submit("/undo")
        ctrl.pump()
        self.assertEqual(len(ctrl.redo_stack), 1)
        ctrl.submit("再次生成")
        ctrl.pump()
        self.assertEqual(len(ctrl.redo_stack), 0)


if __name__ == "__main__":
    unittest.main()

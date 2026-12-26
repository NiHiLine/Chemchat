import os, tempfile, unittest
from chemchat.cdxml_read import content_bounds
from chemchat.driver.com_port import ComPort
from chemchat.driver.port import InsertFailed
from chemchat.driver.session import DrawSession, LiveUnavailable
from chemchat.driver.worker import ComWorker, WedgedError
from chemchat.options import RenderOptions
from chemchat.placement import fatal, find_violations
from chemchat.prepare import Unit
from fakecom import FakeApp
from helpers import chain


def make_units(widths, sub="", formula=""):
    return [Unit(chain(w, f"化合物{i}", sub, formula), smiles="CCO", formula="C2H6O") for i, w in enumerate(widths)]


def run(app, units, opts=None, checker=None, **kw):
    port = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
    events = []
    sess = DrawSession(port, on_event=lambda k, i: events.append((k, i)),
                       checker=checker or (lambda u, x, n: [dict(status="ok") for _ in u]), **kw)
    rep = sess.draw(units, opts or RenderOptions())
    return rep, sess, events, port


def actual_rects(app):
    return [g.rect for g in app.docs[0].groups]


class Happy(unittest.TestCase):
    def test_draws_every_unit_progressively_with_events(self):
        app = FakeApp()
        rep, sess, events, _ = run(app, make_units([4, 6, 5, 8, 3, 7], sub="Eng"))
        self.assertEqual((rep.drawn, rep.expected, rep.mime, rep.kind), (6, 6, "text/xml", "cdxml"))
        self.assertEqual(len(app.docs[0].groups), 6)
        kinds = [k for k, _ in events]
        self.assertEqual(kinds[0], "attach")
        self.assertEqual(kinds.count("drawn"), 6)
        self.assertEqual([i["index"] for k, i in events if k == "drawn"], [1, 2, 3, 4, 5, 6])      # 一个个出现
        self.assertLess(kinds.index("drawn"), kinds.index("fixing"))
        self.assertLess(kinds.index("fixing"), kinds.index("verifying"))
        self.assertTrue(app.Visible)

    def test_exact_placement_needs_no_moves_and_has_no_violations(self):
        app = FakeApp()
        rep, *_ = run(app, make_units([4, 6, 5, 8, 3, 7]))
        self.assertEqual(rep.moves, 0)
        self.assertEqual(fatal(find_violations(actual_rects(app), 540, 720)), [])
        self.assertEqual(rep.violations, [])

    def test_named_captions_travel_with_the_structure(self):
        app = FakeApp()
        run(app, make_units([4, 6], sub="Eng"))
        names = [t.text for t in app.docs[0].groups[0].el.iter("{*}t")] if False else None
        xml = app.docs[0]._export()
        import xml.etree.ElementTree as ET
        all_t_texts = ["".join(t.itertext()) for t in ET.fromstring(xml).iter("t")]
        self.assertIn("化合物0", all_t_texts)
        self.assertIn("化合物1", all_t_texts)
        for g in app.docs[0].groups:                                   # 名称在同一个组里，不是游离对象
            self.assertTrue(any("化合物" in "".join(s.itertext()) for s in g.el.iter("t")))

    def test_20_units_fit_the_page_width(self):
        app = FakeApp()
        rep, *_ = run(app, make_units([7] * 20, sub="x"))
        rects = actual_rects(app)
        self.assertEqual(len(rects), 20)
        self.assertGreaterEqual(min(r.left for r in rects), 0)
        self.assertLessEqual(max(r.right for r in rects), 540)
        self.assertGreaterEqual(rep.cols, 2)

    def test_last_row_is_centered(self):
        app = FakeApp()
        run(app, make_units([4] * 13), RenderOptions(columns=4))
        rects = actual_rects(app)
        content = content_bounds(app.docs[0]._export())
        self.assertAlmostEqual(rects[-1].cx, (min(r.left for r in rects) + max(r.right for r in rects)) / 2, delta=3)

    def test_explicit_columns(self):
        app = FakeApp()
        rep, *_ = run(app, make_units([4] * 10), RenderOptions(columns=5))
        self.assertEqual(rep.cols, 5)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            run(FakeApp(), [])


class FormatFallback(unittest.TestCase):
    def test_silent_noop_formats_are_skipped(self):
        app = FakeApp(supported_mimes=("chemical/x-cdxml",))            # 第一个候选 text/xml 静默失败
        rep, sess, *_ = run(app, make_units([4, 5, 6]))
        self.assertEqual((rep.drawn, rep.mime, rep.kind), (3, "chemical/x-cdxml", "cdxml"))
        self.assertEqual(len(app.docs[0].groups), 3)                   # 没有重复插入
        self.assertEqual(sess.preferred, ("chemical/x-cdxml", "cdxml"))
        # 第一个单元试了两种格式，其余单元直接用成功的那种（不再浪费一次静默失败）
        self.assertEqual(app.docs[0].puts, ["text/xml", "chemical/x-cdxml", "chemical/x-cdxml", "chemical/x-cdxml"])

    def test_preferred_format_from_last_run_is_tried_first(self):
        app = FakeApp(supported_mimes=("chemical/x-cdxml",))
        rep, *_ = run(app, make_units([4, 5]), preferred=("chemical/x-cdxml", "cdxml"))
        self.assertEqual(app.docs[0].puts, ["chemical/x-cdxml", "chemical/x-cdxml"])

    def test_molfile_only_draws_structures_and_warns_names_are_missing(self):
        app = FakeApp(supported_mimes=("chemical/x-mdl-molfile",))
        rep, *_ = run(app, make_units([4, 5]))
        self.assertEqual((rep.drawn, rep.kind), (2, "molfile"))
        self.assertTrue(any("名称文字" in w for w in rep.warnings))

    def test_nothing_supported_raises_live_unavailable(self):
        app = FakeApp(supported_mimes=())
        with self.assertRaises(LiveUnavailable):
            run(app, make_units([4, 5]))
        self.assertEqual(len(app.docs[0].groups), 0)                   # 什么也没画坏

    def test_com_error_on_one_format_falls_through(self):
        app = FakeApp(supported_mimes=("text/xml", "chemical/x-cdxml"))
        orig = app.docs[0].Objects._put
        def put(mime, payload):
            if mime == "text/xml" and not getattr(put, "done", False):
                put.done = True
                raise OSError("bad format")
            return orig(mime, payload)
        app.docs[0].Objects._put = put
        rep, *_ = run(app, make_units([4]))
        self.assertEqual(rep.drawn, 1)


class Reconcile(unittest.TestCase):
    def test_paste_recentered_by_chemdraw_is_corrected(self):
        app = FakeApp(recenter=(270, 360))                            # 每次粘贴都被放到视图中央
        rep, *_ = run(app, make_units([4, 6, 5, 8, 3, 7]))
        self.assertGreater(rep.moves, 0)
        self.assertEqual(fatal(find_violations(actual_rects(app), 540, 720)), [])
        xs = {round(r.cx) for r in actual_rects(app)}
        self.assertGreater(len(xs), 1)                                 # 不再叠在同一点

    def test_recentered_result_matches_the_plan_exactly(self):
        a, b = FakeApp(), FakeApp(recenter=(270, 360))
        units = make_units([4, 6, 5, 8, 3, 7], sub="Eng")
        run(a, units)
        run(b, units)
        for ra, rb in zip(actual_rects(a), actual_rects(b)):
            self.assertAlmostEqual(ra.cx, rb.cx, delta=1.0)
            self.assertAlmostEqual(ra.cy, rb.cy, delta=1.0)

    def test_inverted_axis_is_detected_and_compensated(self):
        app = FakeApp(recenter=(270, 360), move_sign=(1, -1))         # y 轴方向相反
        rep, sess, *_ = run(app, make_units([4, 6, 5, 8]), RenderOptions(columns=2))
        self.assertEqual(sess.sy, -1.0)
        self.assertEqual(fatal(find_violations(actual_rects(app), 540, 720)), [])
        self.assertEqual(rep.warnings, [])

    def test_inverted_x_axis(self):
        app = FakeApp(recenter=(270, 360), move_sign=(-1, 1))
        rep, sess, *_ = run(app, make_units([4, 6, 5, 8]), RenderOptions(columns=2))     # 必须多列，x 方向才会真的需要移动
        self.assertEqual(sess.sx, -1.0)
        self.assertEqual(fatal(find_violations(actual_rects(app), 540, 720)), [])

    def test_inflated_real_bounds_are_repacked_without_overlap(self):
        app = FakeApp(inflate=14.0)                                   # 真实外框每边比估计的大 14pt → 按估计排的会重叠
        rep, *_ = run(app, make_units([6] * 8, sub="x"))
        self.assertGreaterEqual(rep.passes, 2)                        # 触发了按真实尺寸的重排
        real = [type(r)(r.left - 14, r.top - 14, r.right + 14, r.bottom + 14) for r in actual_rects(app)]
        self.assertEqual(fatal(find_violations(real, 540, 720, min_gap=0)), [])
        self.assertEqual([w for w in rep.warnings if "重叠" in w], [])

    def test_moves_that_do_nothing_are_reported(self):
        app = FakeApp(recenter=(270, 360), move_noop=True)
        rep, *_ = run(app, make_units([4, 6, 5]))
        self.assertTrue(any("没有生效" in w for w in rep.warnings))

    def test_unreadable_bounds_skip_reconcile_with_a_warning(self):
        app = FakeApp(bounds_missing=True)
        rep, *_ = run(app, make_units([4, 5]))
        self.assertEqual(rep.drawn, 2)
        self.assertTrue(any("读不到" in w for w in rep.warnings))
        self.assertEqual(rep.moves, 0)


class DegradedChemDraw(unittest.TestCase):
    def test_unreadable_collections_still_draw_everything_and_say_what_is_missing(self):
        app = FakeApp(counts_broken=True)                             # 真实 ChemDraw 上若 Atoms/Groups 不可用
        rep, *_ = run(app, make_units([4, 5, 6]))
        self.assertEqual(rep.drawn, 3)
        self.assertEqual(len(app.docs[0].groups), 3)
        self.assertTrue(any("没有形成独立的组" in w for w in rep.warnings))
        self.assertEqual(rep.moves, 0)                                # 没有组号就不乱移动

    def test_dispid_shapes_do_not_matter_to_the_session(self):
        for tuple_ids in (False, True):
            rep, *_ = run(FakeApp(tuple_ids=tuple_ids), make_units([4, 5]))
            self.assertEqual(rep.drawn, 2)


class Environment(unittest.TestCase):
    def test_existing_content_is_not_touched_and_new_content_goes_below(self):
        pre = make_units([6])
        from chemchat.driver.payload import unit_cdxml
        from chemchat.placement import pack_grid
        existing = unit_cdxml(pack_grid([pre[0].mol], 1, page_w=540, page_h=720).placed[0])
        app = FakeApp(preload_cdxml=existing)
        old = app.docs[0].groups[0].rect
        rep, *_ = run(app, make_units([4, 5, 6, 3]))
        groups = app.docs[0].groups
        self.assertEqual(len(groups), 5)
        self.assertEqual(groups[0].rect.top, old.top)                  # 已有内容一动没动
        self.assertEqual(groups[0].rect.left, old.left)
        self.assertGreater(min(g.rect.top for g in groups[1:]), old.bottom)

    def test_backup_written_only_when_document_has_content(self):
        with tempfile.TemporaryDirectory() as d:
            rep, *_ = run(FakeApp(), make_units([4]), backup_dir=d)
            self.assertIsNone(rep.backup)                              # 空文档不用备份
            self.assertEqual(os.listdir(d), [])
            from chemchat.driver.payload import unit_cdxml
            from chemchat.placement import pack_grid
            pre = unit_cdxml(pack_grid([chain(5, "old")], 1, page_w=540, page_h=720).placed[0])
            rep2, *_ = run(FakeApp(preload_cdxml=pre), make_units([4]), backup_dir=d)
            self.assertTrue(rep2.backup and os.path.exists(rep2.backup))
            with open(rep2.backup, encoding="utf-8") as fh:
                self.assertIn("old", fh.read())

    def test_stale_counts_and_active_document_glitches(self):
        app = FakeApp(stale_reads=2, active_none=2)
        rep, *_ = run(app, make_units([4, 5, 6]))
        self.assertEqual(rep.drawn, 3)

    def test_blocked_chemdraw_raises_wedged(self):
        import threading
        app = FakeApp()
        block = threading.Event()
        orig = app.docs[0].Objects._put
        app.docs[0].Objects._put = lambda m, p: block.wait(3)
        port = ComPort(worker=ComWorker(timeout=0.1, grace=0.1), app_factory=lambda: app, settle=0.0)
        with self.assertRaises(WedgedError):
            DrawSession(port).draw(make_units([4]), RenderOptions())
        block.set()


class Verification(unittest.TestCase):
    def test_checker_receives_only_the_new_structures(self):
        from chemchat.driver.payload import unit_cdxml
        from chemchat.placement import pack_grid
        pre = unit_cdxml(pack_grid([chain(5, "old")], 1, page_w=540, page_h=720).placed[0])
        app = FakeApp(preload_cdxml=pre)
        seen = {}
        def checker(units, cdxml, frags_before):
            seen.update(n=len(units), before=frags_before, cdxml=cdxml)
            return [dict(status="ok")] * len(units)
        rep, *_ = run(app, make_units([4, 5]), checker=checker)
        self.assertEqual((seen["n"], seen["before"]), (2, 1))
        self.assertEqual(rep.checks_ok, 2)

    def test_mismatch_is_reported(self):
        rep, *_ = run(FakeApp(), make_units([4, 5]),
                      checker=lambda u, x, n: [dict(status="ok"), dict(status="stereo_mismatch", detail="立体不一致")])
        self.assertEqual(rep.checks_ok, 1)
        self.assertEqual(rep.checks[1]["status"], "stereo_mismatch")

    def test_default_checker_reads_back_what_chemdraw_holds(self):
        # 不需要 RDKit：只检查"读回的结构数与绘制数相符"这条路径；没有 RDKit 时每项标为 unverified 而不是崩溃
        from chemchat.driver.session import default_checker
        app = FakeApp()
        run(app, make_units([4, 5]))
        res = default_checker(make_units([4, 5]), app.docs[0]._export(), 0)
        self.assertEqual(len(res), 2)
        self.assertTrue(all(r["status"] in ("ok", "mismatch", "stereo_mismatch", "unverified", "error") for r in res))
        res_bad = default_checker(make_units([4, 5, 6]), app.docs[0]._export(), 0)           # 数量不符
        self.assertTrue(all(r["status"] == "unverified" and "不符" in r["detail"] for r in res_bad))


class _CorruptAppendPort(ComPort):
    """在首次 insert 后模拟一次旧组被污染的 export_cdxml，用于测试串组自愈链路。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.insert_calls = 0
        self.restore_calls = 0
        self._corrupted_once = False

    def insert(self, payload: str, mime: str):
        self.insert_calls += 1
        return super().insert(payload, mime)

    def restore_snapshot(self, snapshot: str) -> None:
        self.restore_calls += 1
        return super().restore_snapshot(snapshot)

    def export_cdxml(self) -> str:
        xml = super().export_cdxml()
        if self.insert_calls >= 1 and self.restore_calls == 0 and not self._corrupted_once:
            self._corrupted_once = True
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml)
            page = root.find("page")
            first_grp = page.find("group") if page is not None else None
            if first_grp is not None:
                extra_t = ET.Element("t", {"id": "9991", "p": "40.00 40.00"})
                extra_s = ET.SubElement(extra_t, "s")
                extra_s.text = "STRAY_CORRUPTION"
                first_grp.append(extra_t)
            return ET.tostring(root, encoding="unicode")
        return xml


class TestWave3SessionHardening(unittest.TestCase):
    def _preloaded_existing_block(self):
        from chemchat.driver.payload import unit_cdxml
        from chemchat.memory import tag_cdxml_entities
        from chemchat.placement import pack_grid

        pre = unit_cdxml(pack_grid([chain(5, "OLD_ANCHOR")], 1, page_w=540, page_h=720).placed[0])
        return tag_cdxml_entities(pre, ir_uid="old-anchor-1", kind="molecules")

    def _reaction_scheme(self, label: str = "EtOH"):
        from chemchat.reactions import ReactionScheme

        u_r = Unit(chain(4, label), smiles="CCO", formula="C2H6O")
        u_p = Unit(chain(4, f"{label}-Prod"), smiles="CC=O", formula="C2H4O")
        return ReactionScheme([u_r], [u_p], reagents="PCC")

    def _cycle_scheme(self, label: str = "Pd"):
        from chemchat.cycle import CatalyticCycleScheme, CycleEdgeSpec, CycleNodeSpec

        def _ph(name: str):
            u = Unit(chain(3, name), smiles="", formula="")
            u.is_placeholder = True
            return u

        return CatalyticCycleScheme(
            nodes=[
                CycleNodeSpec(_ph(f"{label}(0)")),
                CycleNodeSpec(Unit(chain(4, f"{label}-Ar"), smiles="c1ccccc1", formula="C6H6")),
                CycleNodeSpec(_ph(f"{label}(II)")),
            ],
            edges=[CycleEdgeSpec(label="OA"), CycleEdgeSpec(label="TM"), CycleEdgeSpec(label="RE")],
        )

    def test_backup_same_second_generates_unique_uuid_filenames(self):
        import re

        pre = self._preloaded_existing_block()
        app = FakeApp(preload_cdxml=pre)
        p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
        with tempfile.TemporaryDirectory() as d:
            sess = DrawSession(p, backup_dir=d)
            paths = [sess._backup(pre) for _ in range(5)]
            self.assertTrue(all(x and os.path.exists(x) for x in paths))
            self.assertEqual(len(set(paths)), 5)
            for path in paths:
                self.assertRegex(
                    os.path.basename(path),
                    r"^backup_\d{8}_\d{6}_[0-9a-f]{6}\.cdxml$",
                )
        p.close()

    def test_draw_reaction_corrupted_append_triggers_self_heal(self):
        pre = self._preloaded_existing_block()
        app = FakeApp(preload_cdxml=pre)
        port = _CorruptAppendPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
        sess = DrawSession(port, checker=lambda u, x, n: [dict(status="ok") for _ in u])

        rep = sess.draw_reaction(self._reaction_scheme("RxnHeal"), RenderOptions(), ir_uid="rxn-heal-1")
        self.assertEqual(port.restore_calls, 1)
        self.assertEqual(len(app.docs[0].groups), 2)
        final_xml = port.export_cdxml()
        self.assertIn("OLD_ANCHOR", final_xml)
        self.assertNotIn("STRAY_CORRUPTION", final_xml)
        self.assertIn("rxn-heal-1", final_xml)
        self.assertIn("<arrow", final_xml)
        self.assertGreater(len(rep.checks), 0)
        self.assertEqual(rep.checks_ok, len(rep.checks))
        port.close()

    def test_draw_cycle_corrupted_append_triggers_self_heal(self):
        pre = self._preloaded_existing_block()
        app = FakeApp(preload_cdxml=pre)
        port = _CorruptAppendPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
        sess = DrawSession(port, checker=lambda u, x, n: [dict(status="ok") for _ in u])

        rep = sess.draw_cycle(self._cycle_scheme("CycHeal"), RenderOptions(), ir_uid="cyc-heal-1")
        self.assertEqual(port.restore_calls, 1)
        self.assertEqual(len(app.docs[0].groups), 2)
        final_xml = port.export_cdxml()
        self.assertIn("OLD_ANCHOR", final_xml)
        self.assertNotIn("STRAY_CORRUPTION", final_xml)
        self.assertIn("cyc-heal-1", final_xml)
        self.assertGreater(len(rep.checks), 0)
        self.assertEqual(rep.checks_ok, len(rep.checks))
        port.close()

    def test_draw_reaction_and_cycle_empty_poster_mode_and_inplace_replace(self):
        ok_checker = lambda u, x, n: [dict(status="ok") for _ in u]

        # 1. draw_reaction: 空画布切入 poster 模式 + 原地 replace_target
        app_rxn = FakeApp(drawing_space=0)
        p_rxn = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app_rxn, settle=0.0)
        sess_rxn = DrawSession(p_rxn, checker=ok_checker)
        rep1 = sess_rxn.draw_reaction(self._reaction_scheme("RxnA"), RenderOptions(), ir_uid="rxn-1")
        self.assertEqual(app_rxn.docs[0].DrawingSpace, 1)
        self.assertIn('DrawingSpace="poster"', p_rxn.export_cdxml())
        self.assertFalse(rep1.meta["replaced_in_place"])

        rep2 = sess_rxn.draw_reaction(
            self._reaction_scheme("RxnB"),
            RenderOptions(),
            ir_uid="rxn-2",
            replace_target={"ir_uid": "rxn-1"},
        )
        self.assertTrue(rep2.meta["replaced_in_place"])
        self.assertEqual(rep2.meta["replaced_from"], "rxn-1")
        self.assertEqual(rep2.meta["ir_uid"], "rxn-2")
        self.assertEqual(len(app_rxn.docs[0].groups), 1)
        xml_rxn = p_rxn.export_cdxml()
        self.assertIn("RxnB", xml_rxn)
        self.assertNotIn("RxnA", xml_rxn)
        p_rxn.close()

        # 2. draw_cycle: 空画布切入 poster 模式 + 原地 replace_target
        app_cyc = FakeApp(drawing_space=0)
        p_cyc = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app_cyc, settle=0.0)
        sess_cyc = DrawSession(p_cyc, checker=ok_checker)
        crep1 = sess_cyc.draw_cycle(self._cycle_scheme("CycA"), RenderOptions(), ir_uid="cyc-1")
        self.assertEqual(app_cyc.docs[0].DrawingSpace, 1)
        self.assertIn('DrawingSpace="poster"', p_cyc.export_cdxml())
        self.assertFalse(crep1.meta["replaced_in_place"])

        crep2 = sess_cyc.draw_cycle(
            self._cycle_scheme("CycB"),
            RenderOptions(),
            ir_uid="cyc-2",
            replace_target={"ir_uid": "cyc-1"},
        )
        self.assertTrue(crep2.meta["replaced_in_place"])
        self.assertEqual(crep2.meta["replaced_from"], "cyc-1")
        self.assertEqual(crep2.meta["ir_uid"], "cyc-2")
        self.assertEqual(len(app_cyc.docs[0].groups), 1)
        xml_cyc = p_cyc.export_cdxml()
        self.assertIn("CycB", xml_cyc)
        self.assertNotIn("CycA", xml_cyc)
        p_cyc.close()

    def test_draw_reaction_a4_518pt_stays_single_page_without_poster_bloat(self):
        from scripts.smoke_live import _build_gf01_scheme

        app = FakeApp(page=(523.2, 769.8), drawing_space=0)
        p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
        sess = DrawSession(p, checker=lambda u, x, n: [dict(status="ok") for _ in u])
        sess.draw_reaction(_build_gf01_scheme(), RenderOptions(style="ACS 1996"))
        self.assertEqual(app.docs[0].DrawingSpace, 1)
        self.assertEqual(app.docs[0].NumPagesWide, 1)
        self.assertAlmostEqual(app.docs[0].Width, 523.2, places=2)
        self.assertIn('WidthPages="1"', p.export_cdxml())
        p.close()


if __name__ == "__main__":
    unittest.main()

"""Wave 3 W3.3: filemode unrendered_draft 结构化标记与 UI 轻量一键后续操作芯片测试。"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import faketk
from helpers import chain
from chemchat.cycle import CatalyticCycleScheme, CycleEdgeSpec, CycleNodeSpec
from chemchat.driver.port import NotAvailable
from chemchat.driver.session import DrawReport
from chemchat.filemode import (
    FileDraftResult,
    write_cycle_file_mode,
    write_file_mode,
    write_mechanism_file_mode,
    write_reaction_file_mode,
    write_scope_file_mode,
)
from chemchat.mechanism import MechArrowSpec, MechStageSpec, MechanismScheme
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec
from chemchat.runner import RunResult, Runner
from chemchat.ui.controller import PanelController, build_followup_chips, format_result


class SyncThread:
    def __init__(self, target=None, args=(), daemon=None):
        self.t, self.a = target, args

    def start(self):
        self.t(*self.a)


def _no_port():
    raise NotAvailable("no COM in headless test")


def _fake_prepare(compounds, opts):
    units = [
        Unit(chain(4, c.display or c.query), smiles="CCO")
        for c in compounds
    ]
    return units, []


class TestFileModeUnrenderedDraft(unittest.TestCase):
    def _assert_draft_compat(self, draft, expected_kind: str):
        self.assertIsInstance(draft, FileDraftResult)
        self.assertIsInstance(draft, tuple)
        self.assertEqual(len(draft), 2)
        path, xml = draft
        self.assertEqual(draft[0], path)
        self.assertEqual(draft[1], xml)
        self.assertEqual(draft, (path, xml))
        self.assertEqual(json.dumps(draft), json.dumps([path, xml]))
        self.assertTrue(Path(path).exists())
        self.assertIn("<CDXML", xml)
        self.assertEqual(draft.path, path)
        self.assertEqual(draft.cdxml, xml)
        self.assertTrue(draft.unrendered_draft)
        self.assertEqual(draft.kind, expected_kind)
        meta = draft.to_meta()
        self.assertTrue(meta["unrendered_draft"])
        self.assertEqual(meta["render_mode"], "file")
        self.assertEqual(meta["file_path"], path)
        self.assertEqual(meta["kind"], expected_kind)
        self.assertIs(meta["rendered_by_chemdraw"], False)

    def test_all_five_write_file_mode_functions(self):
        opts = RenderOptions()
        u1 = Unit(chain(4, "A"), smiles="CCO")
        u2 = Unit(chain(4, "B"), smiles="CC=O")
        u3 = Unit(chain(4, "C"), smiles="CC(=O)O")

        with tempfile.TemporaryDirectory() as tmp:
            self._assert_draft_compat(write_file_mode([u1], opts, tmp), "structures")

            rxn = ReactionPathwayScheme(steps=[ReactionStepSpec(reactants=[u1], products=[u2], reagents_above=["PCC"])])
            self._assert_draft_compat(write_reaction_file_mode(rxn, opts, tmp), "reaction")

            self._assert_draft_compat(write_scope_file_mode([u1, u2], opts, tmp, cols=2, title="Scope"), "scope")

            cyc = CatalyticCycleScheme(
                nodes=[
                    CycleNodeSpec(unit=u1, outer_label="Pd(0)"),
                    CycleNodeSpec(unit=u2, outer_label="RPd(II)X"),
                    CycleNodeSpec(unit=u3, outer_label="RPd(II)R'"),
                ],
                edges=[CycleEdgeSpec(label="OA"), CycleEdgeSpec(label="TM"), CycleEdgeSpec(label="RE")],
            )
            self._assert_draft_compat(write_cycle_file_mode(cyc, opts, tmp), "cycle")

            mech = MechanismScheme(
                stages=[MechStageSpec(id="s1", units=[u1], label="S1"), MechStageSpec(id="s2", units=[u2], label="S2")],
                arrows=[MechArrowSpec(from_stage="s1", to_stage="s2")],
            )
            self._assert_draft_compat(write_mechanism_file_mode(mech, opts, tmp), "mechanism")

    def test_runner_offline_paths_emit_unrendered_draft_meta(self):
        plans = {
            "structures": {"compounds": [{"name": "ethanol"}]},
            "scope": {
                "action": "generate_scope",
                "generate_scope": {
                    "core_smiles": "c1ccc([*])cc1",
                    "substituents": ["Me", "OMe"],
                    "columns": 2,
                },
            },
            "reaction": {
                "reaction": {
                    "reactants": [{"name": "ethanol"}],
                    "products": [{"name": "acetaldehyde"}],
                    "reagents": "PCC",
                }
            },
            "cycle": {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": {
                    "nodes": [
                        {"label": "Pd(0)", "species": {"name": "Pd(0)", "placeholder": True}},
                        {"label": "RPd(II)X", "species": {"name": "RPd(II)X", "placeholder": True}},
                        {"label": "RPd(II)R'", "species": {"name": "RPd(II)R'", "placeholder": True}},
                    ],
                    "edges": [{"label": "OA"}, {"label": "TM"}, {"label": "RE"}],
                },
            },
            "mechanism": {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "stages": [
                        {"label": "S1", "species": [{"name": "ethanol"}]},
                        {"label": "S2", "species": [{"name": "acetaldehyde"}]},
                    ],
                    "arrows": [{"from_stage": 0, "to_stage": 1}],
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            for kind, plan_obj in plans.items():
                r = Runner(
                    {"out_dir": tmp},
                    port_factory=_no_port,
                    plan_fn=lambda req, k, m, log=None, _p=plan_obj, **kw: {"text": "", "plan": _p},
                    prepare_fn=_fake_prepare,
                    open_file_fn=lambda p: True,
                    checker=lambda u, x, n: [{"status": "ok"} for _ in u],
                )
                res = r.run(f"draw {kind}", "sk-test")
                self.assertTrue(res.ok, f"{kind} failed: {res.summary}")
                self.assertEqual(res.mode, "file")
                self.assertTrue(res.unrendered_draft)
                self.assertIsNotNone(res.report, f"{kind} report should not be None")
                self.assertIs(res.report.meta.get("unrendered_draft"), True)
                self.assertEqual(res.report.meta.get("render_mode"), "file")
                self.assertIs(res.report.meta.get("rendered_by_chemdraw"), False)
                msg, lvl = format_result(res)
                self.assertEqual(lvl, "warn")
                self.assertIn("实时插入不可用", msg)


class TestFollowupChipsAndPanelIntegration(unittest.TestCase):
    def test_build_followup_chips_for_lint_states(self):
        res_fixable = RunResult(
            True,
            "自检发现 1 Error",
            report=DrawReport(kind="lint", meta={"fixable_count": 2, "fixed": 0, "error_count": 1}),
        )
        chips = build_followup_chips(res_fixable)
        self.assertEqual(len(chips), 1)
        self.assertEqual(chips[0]["kind"], "lint_fix")
        self.assertEqual(chips[0]["action"], "submit")
        self.assertEqual(chips[0]["label"], "一键修复 (2 项)")
        self.assertEqual(chips[0]["prompt"], "一键修复当前画布可安全修复的化学检查问题")

        res_unfixable = RunResult(
            True,
            "自检发现 1 Error",
            report=DrawReport(kind="lint", meta={"fixable_count": 0, "fixed": 0, "error_count": 1}),
        )
        self.assertEqual(build_followup_chips(res_unfixable), [])

        res_already_fixed = RunResult(
            True,
            "已修复",
            report=DrawReport(kind="lint", meta={"fixable_count": 2, "fixed": 2, "error_count": 0}),
        )
        self.assertEqual(build_followup_chips(res_already_fixed), [])

    def test_build_followup_chips_for_disambiguation(self):
        cands = [
            {"id": "10", "summary": "苯环片段 #10"},
            {"id": "11", "summary": "催化剂 Pd(PPh3)4（一个非常长的候选名称会被截断显示）"},
            {"id": "12", "label": "箭头 #12"},
        ]
        res = RunResult(
            True,
            "请选择目标对象",
            report=DrawReport(kind="edit", meta={"needs_confirmation": True, "candidates": cands}),
        )
        chips = build_followup_chips(res)
        self.assertEqual(len(chips), 4)
        self.assertEqual([c["kind"] for c in chips], ["disambiguate", "disambiguate", "disambiguate", "cancel"])
        self.assertEqual([c["prompt"] for c in chips[:3]], ["1", "2", "3"])
        self.assertTrue(all(c["action"] == "submit" for c in chips[:3]))
        self.assertEqual(chips[3]["action"], "cancel_confirm")
        self.assertTrue(chips[1]["label"].startswith("确认 2. "))
        self.assertLessEqual(len(chips[1]["label"]), len("确认 2. ") + 22)

        # 超过 6 个候选只取前 6 个 + 1 个取消芯片
        many = [{"id": str(i), "summary": f"对象{i}"} for i in range(9)]
        res_many = RunResult(
            True,
            "请选择",
            report=DrawReport(kind="edit", meta={"needs_confirmation": True, "candidates": many}),
        )
        chips_many = build_followup_chips(res_many)
        self.assertEqual(len(chips_many), 7)
        self.assertEqual(chips_many[-1]["kind"], "cancel")

        # 普通绘制结果不返回芯片
        self.assertEqual(build_followup_chips(RunResult(True, "已画 1/1 个")), [])

    def test_panel_renders_and_clicks_followup_chips(self):
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            mod = importlib.import_module("chemchat.ui.panel")
            self.assertIs(mod.build_followup_chips, build_followup_chips)
            panel = mod.Panel()
            submitted_prompts = []

            class FakeRunner:
                def run(self, text, key):
                    submitted_prompts.append(text)
                    if "一键修复" in text:
                        return RunResult(
                            True,
                            "已修复 2 项",
                            report=DrawReport(kind="lint", meta={"fixable_count": 2, "fixed": 2}),
                        )
                    return RunResult(
                        True,
                        "自检发现 2 个问题",
                        report=DrawReport(kind="lint", meta={"fixable_count": 2, "fixed": 0, "error_count": 2}),
                    )

            ctrl = PanelController(
                panel,
                {"api_key": "sk-test"},
                runner_factory=lambda cfg, emit: FakeRunner(),
                thread_factory=SyncThread,
            )
            panel.bind_controller(ctrl)
            self.assertFalse(panel._chip_frame.packed)

            ctrl.submit("检查画布")
            ctrl.pump()
            self.assertTrue(panel._chip_frame.packed)
            self.assertEqual(len(panel._chip_buttons), 1)
            self.assertEqual(panel._chip_buttons[0].text, "一键修复 (2 项)")

            # 点击修复芯片：收起芯片栏并触发 submit修复指令
            panel._chip_buttons[0].invoke()
            ctrl.pump()
            self.assertEqual(len(submitted_prompts), 2)
            self.assertEqual(submitted_prompts[1], "一键修复当前画布可安全修复的化学检查问题")
            self.assertFalse(panel._chip_frame.packed)
            self.assertEqual(len(panel._chip_buttons), 0)
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)

    def test_panel_cancel_chip_clears_pending_confirmation(self):
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            mod = importlib.import_module("chemchat.ui.panel")
            panel = mod.Panel()

            class EditRunner:
                def run(self, text, key):
                    return RunResult(
                        True,
                        "找到多个苯环，请确认编号",
                        report=DrawReport(
                            kind="edit",
                            meta={
                                "needs_confirmation": True,
                                "confirmation_prompt": "找到多个苯环，请确认编号",
                                "candidates": [{"id": "1", "summary": "苯环A"}, {"id": "2", "summary": "苯环B"}],
                            },
                        ),
                    )

            ctrl = PanelController(
                panel,
                {"api_key": "sk-test"},
                runner_factory=lambda cfg, emit: EditRunner(),
                thread_factory=SyncThread,
            )
            panel.bind_controller(ctrl)
            ctrl.submit("把苯环改成吡啶")
            ctrl.pump()
            self.assertIsNotNone(ctrl.pending_confirmation)
            self.assertEqual(len(panel._chip_buttons), 3)

            # 点击最后一个“取消”芯片
            panel._chip_buttons[-1].invoke()
            self.assertIsNone(ctrl.pending_confirmation)
            self.assertFalse(panel._chip_frame.packed)
            self.assertIn("已取消", panel.msg.text)
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)

    def test_controller_with_modern_and_legacy_mock_views(self):
        class ModernMockView:
            def __init__(self):
                self.chips_history = []
                self.msgs = []

            def get_input(self): return ""
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass
            def after(self, ms, fn): pass
            def show_followup_chips(self, chips): self.chips_history.append(list(chips))

        class LegacyMockView:
            def __init__(self):
                self.msgs = []

            def get_input(self): return ""
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass
            def after(self, ms, fn): pass

        lint_res = RunResult(
            True,
            "自检发现 1 项可修复",
            report=DrawReport(kind="lint", meta={"fixable_count": 1, "fixed": 0, "error_count": 1}),
        )

        class LintRunner:
            def run(self, text, key):
                return lint_res

        mv = ModernMockView()
        c_modern = PanelController(
            mv,
            {"api_key": "sk"},
            runner_factory=lambda cfg, emit: LintRunner(),
            thread_factory=SyncThread,
        )
        c_modern.submit("检查")
        c_modern.pump()
        # submit 时先清空([])，完成后推入 1 个 lint_fix 芯片
        self.assertEqual(mv.chips_history[0], [])
        self.assertEqual(len(mv.chips_history[-1]), 1)
        self.assertEqual(mv.chips_history[-1][0]["kind"], "lint_fix")

        lv = LegacyMockView()
        c_legacy = PanelController(
            lv,
            {"api_key": "sk"},
            runner_factory=lambda cfg, emit: LintRunner(),
            thread_factory=SyncThread,
        )
        c_legacy.submit("检查")
        c_legacy.pump()
        self.assertEqual(lv.msgs[-1][1], "warn")

    def test_panel_preserves_multiline_linter_report_without_truncation(self):
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            mod = importlib.import_module("chemchat.ui.panel")
            panel = mod.Panel()
            self.assertFalse(panel.expanded)

            report = "\n".join([
                "已自动修复 1 项安全问题（全画布）：",
                "  ✓ 已修正标签 #11 → COOH",
                "Error（1 项）：",
                "  1. 原子 #5 价态超限（总价态 5 > 4），请人工核查 @ (100.0, 100.0) [需人工确认]",
                "Warning（1 项）：",
                "  1. 疑似未闭合环：端点 #10 与 #15 相距 14.4 pt [需人工确认]",
            ])
            panel.show_message(report, "warn")
            self.assertTrue(panel.msg.packed)
            self.assertEqual(panel.msg.cfg["fg"], mod.LEVEL_COLOR["warn"])
            lines = panel.msg.text.splitlines()
            self.assertEqual(len(lines), 6)
            self.assertIn("原子 #5 价态超限", panel.msg.text)
            self.assertIn("疑似未闭合环", panel.msg.text)

            # 英文括号变体同样不被截断
            report_en = "\n".join([
                "已自动修复 1 项安全问题（全画布）：",
                "  ✓ 已删除孤立残点 #9",
                "Error (1 项):",
                "  1. 原子 #5 价态超限（总价态 5 > 4）",
            ])
            panel.show_message(report_en, "warn")
            self.assertEqual(len(panel.msg.text.splitlines()), 4)
            self.assertIn("原子 #5 价态超限", panel.msg.text)
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)

    def test_panel_scrollable_text_widget_auto_scrollbar_and_height_cap(self):
        tk, saved = faketk.install()
        try:
            class FakeText(faketk.Widget):
                def __init__(self, master=None, **kw):
                    super().__init__(master, **kw)
                    self.content = ""
                    self.scrolled = []
                    self.moveto_calls = []

                def insert(self, idx, s):
                    self.content += str(s)

                def delete(self, a, b=None):
                    self.content = ""

                def yview(self, *args):
                    self.scrolled.append(("yview", args))

                def yview_scroll(self, n, what):
                    self.scrolled.append((n, what))

                def yview_moveto(self, frac):
                    self.moveto_calls.append(frac)

            class FakeScrollbar(faketk.Widget):
                def set(self, *args):
                    self.last_range = args

            tk.Text = FakeText
            tk.Scrollbar = FakeScrollbar

            sys.modules.pop("chemchat.ui.panel", None)
            mod = importlib.import_module("chemchat.ui.panel")
            panel = mod.Panel()
            # 模拟 720p 屏幕且窗口靠下（y=360），可用剩余空间较小
            panel.root.winfo_screenheight = lambda: 720
            panel.root.winfo_y = lambda: 360
            panel.root.winfo_reqheight = lambda: 420

            # 1) 6 行 Linter 报告（<= max_visible_lines）：不截断、按需撑高、无需滚动条
            short_report = "\n".join([
                "已自动修复 1 项安全问题（全画布）：",
                "  ✓ 已修正标签 #11 → COOH",
                "Error（1 项）：",
                "  1. 原子 #5 价态超限（总价态 5 > 4）",
                "Warning（1 项）：",
                "  1. 疑似未闭合环",
            ])
            panel.show_message(short_report, "warn")
            self.assertTrue(panel.msg._use_text)
            self.assertEqual(panel.msg.text, short_report)
            self.assertEqual(panel.msg._text_widget.content, short_report)
            self.assertEqual(panel.msg._text_widget.cfg["state"], "disabled")
            # max_lines = max(4, min(14, (720 - 360 - 160) // 18)) = max(4, 11) = 11
            self.assertEqual(panel.msg.max_lines, 11)
            self.assertFalse(panel.msg.scrollbar_visible)
            self.assertFalse(panel.msg._scrollbar.packed)
            # _adjust_height 应对超过屏幕剩余高度的 reqheight 封顶：max_h = 720 - 360 - 48 = 312
            self.assertEqual(panel.root.geom, f"{mod.W}x312+0+360")

            # 2) 超长 20 行结构化报告：封顶为 max_lines (11) 并自动显示右侧滚动条，滚轮可滚动
            long_report = "Error（20 项）：\n" + "\n".join(
                f"  {i}. 碳原子 #{i} 价态超限（总价态 5 > 4），请人工核查" for i in range(1, 21)
            )
            panel.show_message(long_report, "warn")
            self.assertEqual(panel.msg.text, long_report)
            self.assertEqual(panel.msg.visible_lines, 11)
            self.assertEqual(panel.msg._text_widget.cfg["height"], 11)
            self.assertTrue(panel.msg.scrollbar_visible)
            self.assertTrue(panel.msg._scrollbar.packed)

            # 触发滚轮事件
            evt = type("E", (), {"delta": -120})()
            res_mw = panel.msg._text_widget.bindings["<MouseWheel>"](evt)
            self.assertEqual(res_mw, "break")
            self.assertEqual(panel.msg._text_widget.scrolled[-1], (1, "units"))

            # 3) 切回短消息后自动隐藏滚动条
            panel.show_message("设置已保存。", "info")
            self.assertFalse(panel.msg.scrollbar_visible)
            self.assertFalse(panel.msg._scrollbar.packed)
        finally:
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)


if __name__ == "__main__":
    unittest.main()

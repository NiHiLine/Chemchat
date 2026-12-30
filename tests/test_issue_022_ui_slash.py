"""ISSUE-022 UI Slash 快捷栏与零 LLM 延迟确定性命令单元测试。"""
from __future__ import annotations

import importlib
import os
import pathlib
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from tests import faketk
from chemchat.config import set_confidential_mode
from chemchat.properties import SI_TAG_NAME
from chemchat.runner import Runner
from chemchat.style_apply import STANDARD_CDXML_HEADER
from chemchat.ui.controller import PanelController
from chemchat.ui.slash import SLASH_COMMANDS, complete_slash, parse_slash_command
from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, make_fake_port


def _benzene_cdxml(*, extra_text: str = "") -> str:
    """最小合法苯环 CDXML（带可选文本，用于离线验证 /style /lint /si /audit）。"""
    coords = [
        ("11", "100.00 100.00"),
        ("12", "112.47 107.20"),
        ("13", "112.47 121.60"),
        ("14", "100.00 128.80"),
        ("15", "87.53 121.60"),
        ("16", "87.53 107.20"),
    ]
    nodes = "".join(f'<n id="{nid}" p="{pos}"/>' for nid, pos in coords)
    bonds = (
        '<b id="21" B="11" E="12" Order="2"/>'
        '<b id="22" B="12" E="13" Order="1"/>'
        '<b id="23" B="13" E="14" Order="2"/>'
        '<b id="24" B="14" E="15" Order="1"/>'
        '<b id="25" B="15" E="16" Order="2"/>'
        '<b id="26" B="16" E="11" Order="1"/>'
    )
    frag = f'<fragment id="10">{nodes}{bonds}</fragment>'
    return (
        f"{STANDARD_CDXML_HEADER}"
        f'<CDXML BondLength="14.4" LabelFont="3" CaptionFont="3" CaptionSize="10">'
        f'<page id="1" BoundingBox="0 0 540 720">{frag}{extra_text}</page></CDXML>'
    )


class _SlashFakeView(FakeView):
    """扩展 FakeView，记录保密离线徽标同步调用。"""

    def __init__(self):
        super().__init__()
        self.badges: list[tuple[bool, str]] = []

    def set_confidential_badge(self, enabled: bool, profile_name: str = "") -> None:
        self.badges.append((bool(enabled), str(profile_name)))


class TestSlashParser(unittest.TestCase):
    """1. Slash 命令解析与容错测试。"""

    def test_non_slash_and_empty_slash(self):
        self.assertIsNone(parse_slash_command("画一个苯环"))
        self.assertIsNone(parse_slash_command("   "))
        bare = parse_slash_command("/")
        self.assertIsNotNone(bare)
        self.assertEqual(bare.kind, "error")

    def test_style_commands_and_errors(self):
        p_def = parse_slash_command("/style", default_style="RSC")
        self.assertEqual(p_def.kind, "direct_plan")
        self.assertEqual(p_def.plan["action"], "format_style")
        self.assertEqual(p_def.plan["format_style"], {"style": "RSC (1 Column)", "scope": "auto", "align": True})

        p_wiley = parse_slash_command("/style Wiley --all --no-align")
        self.assertEqual(p_wiley.kind, "direct_plan")
        self.assertEqual(p_wiley.plan["format_style"], {"style": "Wiley", "scope": "all", "align": False})

        p_acs = parse_slash_command("/style ACS 1996 --selection")
        self.assertEqual(p_acs.kind, "direct_plan")
        self.assertEqual(p_acs.plan["format_style"], {"style": "ACS 1996", "scope": "selection", "align": True})

        p_nat = parse_slash_command("/style Nature Research")
        self.assertEqual(p_nat.kind, "direct_plan")
        self.assertEqual(p_nat.plan["format_style"]["style"], "Nature Research")

        p_list = parse_slash_command("/style list")
        self.assertEqual(p_list.kind, "help")
        self.assertIn("ACS 1996", p_list.message)
        self.assertIn("Wiley", p_list.message)

        p_bad = parse_slash_command("/style unknown_journal")
        self.assertEqual(p_bad.kind, "error")
        self.assertIn("Wiley", p_bad.message)
        self.assertIn("ACS 1996", p_bad.message)

    def test_lint_commands(self):
        p0 = parse_slash_command("/lint")
        self.assertEqual(p0.kind, "direct_plan")
        self.assertEqual(p0.plan, {"action": "lint_chemistry", "lint_chemistry": {"scope": "auto", "fix": False, "check_balance": False}})

        p1 = parse_slash_command("/lint --fix --all --balance")
        self.assertEqual(p1.kind, "direct_plan")
        self.assertEqual(p1.plan["lint_chemistry"], {"scope": "all", "fix": True, "check_balance": True})

        p2 = parse_slash_command("/lint --selection")
        self.assertEqual(p2.kind, "direct_plan")
        self.assertEqual(p2.plan["lint_chemistry"]["scope"], "selection")

    def test_si_commands(self):
        p0 = parse_slash_command("/si")
        self.assertEqual(p0.kind, "direct_plan")
        self.assertEqual(p0.plan, {"action": "annotate_properties", "annotate_properties": {"mode": "si", "scope": "auto", "annotate": True}})

        p1 = parse_slash_command("/si --table-only --adducts [M+H]+,[M+Na]+ --all")
        self.assertEqual(p1.kind, "direct_plan")
        payload = p1.plan["annotate_properties"]
        self.assertEqual(payload["mode"], "si")
        self.assertEqual(payload["scope"], "all")
        self.assertFalse(payload["annotate"])
        self.assertEqual(payload["adducts"], ["[M+H]+", "[M+Na]+"])

    def test_stoich_commands(self):
        p_help = parse_slash_command("/stoich")
        self.assertEqual(p_help.kind, "help")
        self.assertIn("/stoich", p_help.message)

        p_full = parse_slash_command("/stoich 0.5 mmol --yield 85 --table-only --zh")
        self.assertEqual(p_full.kind, "direct_plan")
        sto = p_full.plan["annotate_properties"]["stoichiometry"]
        self.assertEqual(sto["scale"], "0.5 mmol")
        self.assertEqual(sto["expected_yield_pct"], 85.0)
        self.assertFalse(sto["annotate"])
        self.assertEqual(sto["locale"], "zh")

        p_bare = parse_slash_command("/stoich 1.0")
        self.assertEqual(p_bare.kind, "direct_plan")
        self.assertEqual(p_bare.plan["annotate_properties"]["stoichiometry"]["scale"], "1.0 mmol")

    def test_audit_preserves_windows_backslashes_and_rejects_invalid(self):
        cmd = r'/audit "C:\tmp\My Papers\SI 2026" --style Wiley --fix --dry-run --csv'
        p = parse_slash_command(cmd)
        self.assertEqual(p.kind, "direct_plan")
        audit = p.plan["annotate_properties"]["manuscript_audit"]
        self.assertEqual(audit["folder"], r"C:\tmp\My Papers\SI 2026")
        self.assertEqual(audit["style"], "Wiley")
        self.assertTrue(audit["fix"])
        self.assertTrue(audit["dry_run"])
        self.assertTrue(audit["export_csv"])

        self.assertEqual(parse_slash_command("/audit").kind, "error")
        self.assertEqual(parse_slash_command(r"/audit C:\tmp\si --style NotAJournal").kind, "error")

    def test_memory_privacy_profile_commands(self):
        self.assertEqual(parse_slash_command("/memory").local_action, "memory_show")
        self.assertEqual(parse_slash_command("/memory show").local_action, "memory_show")
        self.assertEqual(parse_slash_command("/memory clear").local_action, "memory_clear")
        p_alias = parse_slash_command("/memory alias Ar=4-methoxyphenyl")
        self.assertEqual(p_alias.kind, "local")
        self.assertEqual(p_alias.local_action, "memory_alias")
        self.assertEqual(p_alias.args, {"symbol": "Ar", "target": "4-methoxyphenyl"})

        self.assertEqual(parse_slash_command("/privacy").local_action, "privacy_toggle")
        self.assertEqual(parse_slash_command("/privacy toggle").local_action, "privacy_toggle")
        self.assertEqual(parse_slash_command("/privacy on").args, {"enabled": True})
        self.assertEqual(parse_slash_command("/privacy off").args, {"enabled": False})

        self.assertEqual(parse_slash_command("/profile").local_action, "profile_list")
        self.assertEqual(parse_slash_command("/profile list").local_action, "profile_list")
        p_prof = parse_slash_command('/profile "本地模型（保密）"')
        self.assertEqual(p_prof.local_action, "profile_switch")
        self.assertEqual(p_prof.args["name"], "本地模型（保密）")

    def test_history_help_and_unknown_suggestions(self):
        self.assertEqual(parse_slash_command("/undo").args, {"action": "undo", "steps": 1})
        self.assertEqual(parse_slash_command("/undo 3").args, {"action": "undo", "steps": 3})
        self.assertEqual(parse_slash_command("/redo 2").args, {"action": "redo", "steps": 2})
        self.assertEqual(parse_slash_command("/history").args, {"action": "list", "steps": 0})
        self.assertEqual(parse_slash_command("/undo abc").kind, "error")

        h_all = parse_slash_command("/help")
        self.assertEqual(h_all.kind, "help")
        self.assertIn("/style", h_all.message)
        self.assertIn("/audit", h_all.message)

        h_st = parse_slash_command("/help style")
        self.assertEqual(h_st.kind, "help")
        self.assertIn("/style", h_st.message)

        h_au = parse_slash_command("/help /audit")
        self.assertEqual(h_au.kind, "help")
        self.assertIn("/audit", h_au.message)

        unk = parse_slash_command("/unknown")
        self.assertEqual(unk.kind, "error")
        self.assertIn("/help", unk.message)

        typo = parse_slash_command("/styl")
        self.assertEqual(typo.kind, "error")
        self.assertIn("/style", typo.message)


class TestSlashCompletion(unittest.TestCase):
    """2. Slash 一级与二级补全引擎测试。"""

    def test_non_slash_and_root_completions(self):
        self.assertEqual(complete_slash("画苯环"), [])
        self.assertEqual(complete_slash(""), [])
        all_items = complete_slash("/")
        self.assertEqual(len(all_items), len(SLASH_COMMANDS))
        self.assertEqual(len(all_items), 12)

    def test_prefix_and_subcommand_completions(self):
        st_items = complete_slash("/st")
        self.assertEqual([c.label for c in st_items[:2]], ["/style", "/stoich"])

        wiley_items = complete_slash("/style w")
        self.assertTrue(any(c.label == "Wiley" for c in wiley_items))

        priv_items = complete_slash("/privacy ")
        self.assertEqual([c.label for c in priv_items], ["on", "off", "toggle"])

        mem_items = complete_slash("/memory ")
        self.assertEqual([c.label for c in mem_items], ["show", "clear", "alias"])

        prof_items = complete_slash("/profile ", profiles=["云端模型", "本地模型（保密）", "My Local"])
        labels = [c.label for c in prof_items]
        self.assertEqual(labels, ["list", "云端模型", "本地模型（保密）", "My Local"])
        self.assertTrue(any(c.insert_text == "/profile 本地模型（保密）" for c in prof_items))
        self.assertTrue(any(c.insert_text == '/profile "My Local"' for c in prof_items))

        lint_opts = complete_slash("/lint -")
        self.assertEqual([c.label for c in lint_opts], ["--fix", "--all", "--selection", "--balance"])

        si_adducts = complete_slash("/si --adducts ")
        self.assertTrue(any("[M+H]+" in c.label for c in si_adducts))
        self.assertTrue(any("[M+Na]+" in c.label for c in si_adducts))

        audit_style = complete_slash(r"/audit C:\papers --style w")
        self.assertTrue(any(c.label == "Wiley" for c in audit_style))


class TestControllerDirectSlash(unittest.TestCase):
    """3. PanelController + Runner 零 LLM / 无 API Key / 保密离线直调测试。"""

    def setUp(self):
        set_confidential_mode(None)
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "DEEPSEEK_API_KEY": "",
                "OPENAI_API_KEY": "",
                "GEMINI_API_KEY": "",
                "CHEMCHAT_API_KEY": "",
            },
        )
        self._env_patch.start()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = self._tmpdir.name

    def tearDown(self):
        set_confidential_mode(None)
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def _make_setup(self, *, preload_cdxml: str | None = None, cfg: dict | None = None):
        app = FakeApp(preload_cdxml=preload_cdxml or _benzene_cdxml())
        view = _SlashFakeView()
        chat_calls = {"count": 0}

        def counting_chat_fn(*args, **kwargs):
            chat_calls["count"] += 1
            raise AssertionError("Slash 命令绝不允许调用 LLM chat_fn")

        base_cfg = {
            "api_key": "",
            "api_base": "",
            "confidential_mode": True,
            "out_dir": self.out_dir,
            "active_profile": "云端模型",
            "profiles": {
                "云端模型": {
                    "api_base": "",
                    "model": "deepseek-chat",
                    "style": "ACS 1996",
                    "confidential_mode": False,
                },
                "本地模型（保密）": {
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5-coder:latest",
                    "style": "Wiley",
                    "confidential_mode": True,
                },
            },
        }
        if cfg:
            base_cfg.update(cfg)

        def runner_factory(cfg_, emit):
            return Runner(
                cfg_,
                port_factory=lambda: make_fake_port(app),
                chat_fn=counting_chat_fn,
                emit=emit,
                open_file_fn=lambda path: None,
            )

        ctrl = PanelController(
            view,
            base_cfg,
            runner_factory=runner_factory,
            save_cfg=lambda _cfg: None,
            thread_factory=SyncThread,
        )
        ctrl.api_key = ""
        return ctrl, view, app, chat_calls

    def test_direct_canvas_and_audit_slash_commands_zero_llm(self):
        ctrl, view, app, chat_calls = self._make_setup()

        # /style Wiley -> ok=True, chat_calls==0, 入 undo_stack
        self.assertTrue(ctrl.submit("/style Wiley"))
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(chat_calls["count"], 0)
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertIn('BondLength="17"', app.ActiveDocument._export())

        # /lint --fix -> ok=True, chat_calls==0
        self.assertTrue(ctrl.submit("/lint --fix"))
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(chat_calls["count"], 0)

        # /si --table-only -> ok=True, chat_calls==0, last_markdown_table 同步且不入空快照
        undo_before_si_table = len(ctrl.undo_stack)
        self.assertTrue(ctrl.submit("/si --table-only"))
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(chat_calls["count"], 0)
        self.assertIn("C_{6}H_{6}", ctrl.last_markdown_table)
        self.assertEqual(len(ctrl.undo_stack), undo_before_si_table)

        # /si (带标注) -> ok=True, chat_calls==0, 入 undo_stack, last_markdown_table 同步
        self.assertTrue(ctrl.submit("/si"))
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(chat_calls["count"], 0)
        self.assertIn("C_{6}H_{6}", ctrl.last_markdown_table)
        self.assertEqual(len(ctrl.undo_stack), undo_before_si_table + 1)

        # /audit <tmp_dir> --dry-run -> ok=True, chat_calls==0, last_markdown_table 同步且不污染 undo_stack
        audit_dir = pathlib.Path(self.out_dir) / "si_papers"
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "benzene.cdxml").write_text(_benzene_cdxml(), encoding="utf-8")
        undo_before_audit = len(ctrl.undo_stack)
        self.assertTrue(ctrl.submit(f'/audit "{audit_dir}" --dry-run'))
        ctrl.pump()
        self.assertTrue(ctrl.last_result.ok)
        self.assertEqual(chat_calls["count"], 0)
        self.assertIn("C_{6}H_{6}", ctrl.last_markdown_table)
        self.assertEqual(len(ctrl.undo_stack), undo_before_audit)

    def test_local_memory_privacy_profile_and_help_unknown_zero_llm(self):
        ctrl, view, _app, chat_calls = self._make_setup()
        ctrl.pending_confirmation = {
            "request": "替换取代基",
            "candidates": [{"id": "10", "summary": "Benzene"}],
        }

        # /memory alias -> show -> clear -> show（不污染 undo_stack）
        self.assertTrue(ctrl.submit("/memory alias Ar=4-methoxyphenyl"))
        self.assertIn("ar", ctrl.memory.aliases)
        self.assertEqual(ctrl.memory.aliases["ar"].symbol, "Ar")
        self.assertTrue(ctrl.submit("/memory show"))
        self.assertIn("4-methoxyphenyl", view.messages[-1][0])
        self.assertTrue(ctrl.submit("/memory clear"))
        self.assertTrue(ctrl.memory.is_empty)
        self.assertTrue(ctrl.submit("/memory show"))
        self.assertIn("为空", view.messages[-1][0])
        self.assertEqual(len(ctrl.undo_stack), 0)

        # /privacy on / off / toggle（同步 view badge 且不污染 undo_stack）
        self.assertTrue(ctrl.submit("/privacy off"))
        self.assertFalse(ctrl.confidential_mode)
        self.assertEqual(view.badges[-1][0], False)
        self.assertTrue(ctrl.submit("/privacy on"))
        self.assertTrue(ctrl.confidential_mode)
        self.assertEqual(view.badges[-1][0], True)
        self.assertTrue(ctrl.submit("/privacy toggle"))
        self.assertFalse(ctrl.confidential_mode)
        self.assertEqual(view.badges[-1][0], False)
        self.assertEqual(len(ctrl.undo_stack), 0)

        # /profile list / /profile <name>（切换配置并同步徽标，不污染 undo_stack）
        self.assertTrue(ctrl.submit("/profile list"))
        self.assertIn("本地模型（保密）", view.messages[-1][0])
        self.assertTrue(ctrl.submit('/profile "本地模型（保密）"'))
        self.assertEqual(ctrl.active_profile, "本地模型（保密）")
        self.assertTrue(ctrl.confidential_mode)
        self.assertEqual(view.badges[-1], (True, "本地模型（保密）"))
        self.assertEqual(len(ctrl.undo_stack), 0)

        # /help / /unknown（不污染 undo_stack，不破坏已有的 pending_confirmation 状态，chat_calls == 0）
        self.assertTrue(ctrl.submit("/help"))
        self.assertIn("Slash 快捷命令", view.messages[-1][0])
        self.assertFalse(ctrl.submit("/unknown"))
        self.assertEqual(view.messages[-1][1], "error")
        self.assertIsNotNone(ctrl.pending_confirmation)
        self.assertEqual(ctrl.pending_confirmation["request"], "替换取代基")
        self.assertEqual(len(ctrl.undo_stack), 0)
        self.assertEqual(chat_calls["count"], 0)


class TestSlashUndoRedo(unittest.TestCase):
    """4. 20 步 Undo/Redo 原子回滚保护测试。"""

    def setUp(self):
        set_confidential_mode(None)
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = self._tmpdir.name

    def tearDown(self):
        set_confidential_mode(None)
        self._tmpdir.cleanup()

    def test_undo_redo_atomicity_and_no_empty_snapshot_pollution(self):
        app = FakeApp(preload_cdxml=_benzene_cdxml())
        view = _SlashFakeView()
        cfg = {"api_key": "", "confidential_mode": True, "out_dir": self.out_dir}
        ctrl = PanelController(
            view,
            cfg,
            runner_factory=lambda c, emit: Runner(c, port_factory=lambda: make_fake_port(app), emit=emit),
            save_cfg=lambda _cfg: None,
            thread_factory=SyncThread,
        )

        self.assertTrue(ctrl.submit("/style Wiley"))
        ctrl.pump()
        self.assertTrue(ctrl.submit("/si"))
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 2)
        xml_after_si = app.ActiveDocument._export()
        self.assertIn(SI_TAG_NAME, xml_after_si)

        # 非画布命令绝不污染 undo_stack
        self.assertTrue(ctrl.submit("/help"))
        self.assertTrue(ctrl.submit("/memory show"))
        self.assertTrue(ctrl.submit("/privacy toggle"))
        self.assertFalse(ctrl.submit("/unknown"))
        self.assertEqual(len(ctrl.undo_stack), 2)

        # /undo 回滚 1 步
        self.assertTrue(ctrl.submit("/undo"))
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 1)
        self.assertEqual(len(ctrl.redo_stack), 1)
        self.assertNotIn(SI_TAG_NAME, app.ActiveDocument._export())

        # /redo 恢复
        self.assertTrue(ctrl.submit("/redo"))
        ctrl.pump()
        self.assertEqual(len(ctrl.undo_stack), 2)
        self.assertEqual(len(ctrl.redo_stack), 0)
        self.assertIn(SI_TAG_NAME, app.ActiveDocument._export())


class TestPanelSlashUI(unittest.TestCase):
    """5. Tkinter Panel 下拉补全键盘/鼠标流测试（faketk）。"""

    def setUp(self):
        self.tk, self.saved = faketk.install()
        sys.modules.pop("chemchat.ui.panel", None)
        import chemchat.ui as ui_pkg
        if hasattr(ui_pkg, "panel"):
            delattr(ui_pkg, "panel")
        self.mod = importlib.import_module("chemchat.ui.panel")
        self.panel = self.mod.Panel()
        self.ctrl = PanelController(
            self.panel,
            {"api_key": "", "confidential_mode": True},
            runner_factory=lambda cfg, emit: SimpleNamespace(),
            save_cfg=lambda _cfg: None,
            thread_factory=SyncThread,
        )
        self.panel.bind_controller(self.ctrl)

    def tearDown(self):
        sys.modules.pop("chemchat.ui.panel", None)
        faketk.uninstall(self.saved)

    def _type_and_release(self, text: str, keysym: str = "a") -> None:
        self.panel._focus_in()
        self.panel.entry.delete(0, "end")
        self.panel.entry.insert(0, text)
        self.panel.entry.bindings["<KeyRelease>"](SimpleNamespace(keysym=keysym))

    def test_slash_dropdown_keyboard_and_history_isolation(self):
        p = self.panel

        # 输入 / 触发下拉，展示全部 12 项（内部列表含全部命令）
        self._type_and_release("/", keysym="slash")
        self.assertTrue(p._slash_visible)
        self.assertEqual(len(p._slash_items), 12)
        self.assertEqual(p._slash_index, 0)

        # <Down> / <Up> 移动 _slash_index 并返回 "break"，不触发输入历史
        self.ctrl.history = ["苯", "甲苯"]
        self.ctrl.history_idx = 2
        self.assertEqual(p.entry.bindings["<Down>"](None), "break")
        self.assertEqual(p._slash_index, 1)
        self.assertEqual(self.ctrl.history_idx, 2)
        self.assertEqual(p.entry.bindings["<Up>"](None), "break")
        self.assertEqual(p._slash_index, 0)
        self.assertEqual(self.ctrl.history_idx, 2)

        # <Tab> 应用当前高亮补全到 entry
        self.assertEqual(p.entry.bindings["<Tab>"](None), "break")
        self.assertEqual(p.get_input(), "/style ")
        self.assertTrue(p._slash_visible)

        # <Escape> 收起下拉返回 "break"
        self.assertEqual(p.entry.bindings["<Escape>"](None), "break")
        self.assertFalse(p._slash_visible)

        # 下拉收起时按 <Up> 正常回退输入历史（零冲突）
        self.assertIsNone(p.entry.bindings["<Up>"](None))
        self.assertEqual(p.get_input(), "甲苯")

    def test_enter_completes_prefix_and_executes_complete_help_untruncated(self):
        p = self.panel

        # 输入不完整前缀 /sty 按 <Return> 先补全为 /style （/st 本身为 /style 别名）
        self._type_and_release("/sty", keysym="y")
        self.assertTrue(p._slash_visible)
        self.assertEqual([it.label for it in p._slash_items], ["/style"])
        self.assertEqual(p.entry.bindings["<Return>"](None), "break")
        self.assertEqual(p.get_input(), "/style ")

        # 输入 /help 按 <Return> 直接执行并展示完整帮助（不被 3 行截断）
        self._type_and_release("/help", keysym="p")
        self.assertTrue(p._slash_visible)
        p.entry.bindings["<Return>"](None)
        self.assertFalse(p._slash_visible)
        self.assertTrue(p.msg.packed)
        self.assertIn("Slash 快捷命令", p.msg.text)
        self.assertGreater(len(p.msg.text.splitlines()), 3)

    def test_slash_mouse_click_applies_completion(self):
        p = self.panel
        self._type_and_release("/pr", keysym="r")
        self.assertTrue(p._slash_visible)
        labels = [it.label for it in p._slash_items]
        self.assertIn("/privacy", labels)
        idx = labels.index("/privacy")
        ret = p._slash_rows[idx].bindings["<Button-1>"](None)
        self.assertEqual(ret, "break")
        self.assertEqual(p.get_input(), "/privacy ")


class TestSIAnnotationLayoutRegression(unittest.TestCase):
    """回归守卫：Wiley 12 pt 并排双分子执行 /si 须小号附注、斜体 m/z 折行且零横向碰撞。"""

    def test_wiley_side_by_side_si_subcaption_size_wrap_and_no_overlap(self):
        import xml.etree.ElementTree as ET
        from chemchat.ir import PropertiesIR
        from chemchat.properties import SI_TAG_NAME, annotate_cdxml
        from chemchat.style_apply import element_bbox, extract_xml_header
        from tests.test_issue_005_si_annotator import _mol_to_cdxml_fragment, _wrap_cdxml

        f1 = _mol_to_cdxml_fragment(
            "CC(=O)Oc1ccccc1C(=O)O", frag_id="10", start_id=11, offset_x=100.0, offset_y=120.0, caption="Aspirin"
        )
        f2 = _mol_to_cdxml_fragment(
            "O=Cc1ccc(O)cc1", frag_id="50", start_id=51, offset_x=200.0, offset_y=120.0, caption="4-Hydroxybenzaldehyde"
        )
        cdxml = _wrap_cdxml(
            f1 + f2,
            root_attrs='BondLength="17.01" LabelFont="3" CaptionFont="3" CaptionSize="12"',
        )
        rep = annotate_cdxml(cdxml, PropertiesIR(scope="all"))
        self.assertEqual(rep.annotated, 2)

        root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
        si_nodes = [t for t in root.iter("t") if t.find(f"./objecttag[@Name='{SI_TAG_NAME}']") is not None]
        self.assertEqual(len(si_nodes), 2)

        # 1. 小号附注字号（Wiley 12 pt -> 9 pt）与斜体 m/z + calcd
        for t in si_nodes:
            sizes = {float(s.get("size")) for s in t.findall("s") if s.get("size")}
            self.assertEqual(sizes, {9.0})
            full_txt = "".join(t.itertext())
            self.assertIn("calcd m/z", full_txt)
            italic_runs = [s.text for s in t.findall("s") if s.get("face") == "2"]
            self.assertIn("m/z", italic_runs)

        # 2. 联合外接框列距零碰撞（右侧 SI 左缘 >= 左侧 SI 右缘 + 18 pt）
        bbs = sorted((element_bbox(t) for t in si_nodes), key=lambda r: r.left)
        self.assertIsNotNone(bbs[0])
        self.assertIsNotNone(bbs[1])
        self.assertGreaterEqual(bbs[1].left - bbs[0].right, 18.0)


if __name__ == "__main__":
    unittest.main()

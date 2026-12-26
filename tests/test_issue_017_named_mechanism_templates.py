"""ISSUE-017 专项测试：人名反应与经典机理模板一键展开、6 维兼容矩阵、20 步 Undo/Redo 与扩展配置。"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.driver.port import NotAvailable
from chemchat.ir import IRValidationError, cycle_from_plan, mechanism_from_plan
from chemchat.linter import lint_cdxml
from chemchat.mechanism_templates import (
    MECHANISM_TEMPLATES,
    MechanismTemplateError,
    expand_mechanism_template,
    list_mechanism_templates,
    reload_mechanism_templates,
    resolve_mechanism_template,
    supported_template_names,
    user_mechanisms_path,
)
from chemchat.memory import SessionMemory
from chemchat.runner import Runner
from chemchat.scope import build_scope_cdxml, generate_scope_units, resolve_substituent
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import MAX_UNDO, PanelController

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.fakecom import FakeApp
    from tests.helpers import FakeView, SyncThread, assert_valid_layout_cdxml, make_fake_port
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from fakecom import FakeApp  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread, assert_valid_layout_cdxml, make_fake_port  # type: ignore[no-redef]


BUILTIN_TEMPLATE_IDS: tuple[str, ...] = (
    "sn2",
    "e2",
    "aldol",
    "diels_alder",
    "friedel_crafts_acylation",
    "fischer_esterification",
    "claisen_condensation",
    "suzuki_miyaura",
)


def _no_port():
    raise NotAvailable("offline file-mode test: no COM port")


class TestTemplateRegistryAndAliasResolution(unittest.TestCase):
    """模板加载、元数据、中英文别名解析、参数归一化与预算硬断言。"""

    def test_builtin_eight_templates_loaded_and_metadata(self):
        names = supported_template_names()
        self.assertEqual(tuple(names), BUILTIN_TEMPLATE_IDS)
        self.assertEqual(len(MECHANISM_TEMPLATES), 8)

        tpls = list_mechanism_templates()
        self.assertEqual([t.id for t in tpls], list(BUILTIN_TEMPLATE_IDS))
        for tpl in tpls:
            self.assertTrue(tpl.name)
            self.assertTrue(tpl.zh_name)
            self.assertTrue(tpl.category)
            self.assertGreaterEqual(len(tpl.sites), 2)
            self.assertIsInstance(tpl.payload, dict)
            if tpl.id == "suzuki_miyaura":
                self.assertEqual(tpl.kind, "cycle")
                self.assertIn("nodes", tpl.payload)
                self.assertIn("edges", tpl.payload)
            else:
                self.assertEqual(tpl.kind, "mechanism")
                self.assertIn("stages", tpl.payload)

    def test_bilingual_and_subscript_punctuation_alias_resolution(self):
        alias_cases: list[tuple[str, str]] = [
            ("SN2", "sn2"),
            ("S_N2", "sn2"),
            ("SN₂", "sn2"),
            ("Sₙ2", "sn2"),
            ("双分子亲核取代", "sn2"),
            ("E2", "e2"),
            ("反式共平面消除", "e2"),
            ("羟醛缩合", "aldol"),
            ("Aldol Reaction", "aldol"),
            ("[4+2]", "diels_alder"),
            ("狄尔斯-阿尔德", "diels_alder"),
            ("Diels-Alder reaction", "diels_alder"),
            ("傅-克酰基化", "friedel_crafts_acylation"),
            ("Friedel-Crafts Acylation", "friedel_crafts_acylation"),
            ("费歇尔酯化", "fischer_esterification"),
            ("Fischer Esterification", "fischer_esterification"),
            ("克莱森缩合", "claisen_condensation"),
            ("Claisen Condensation", "claisen_condensation"),
            ("铃木偶联", "suzuki_miyaura"),
            ("Suzuki-Miyaura", "suzuki_miyaura"),
            ("Suzuki 催化循环", "suzuki_miyaura"),
        ]
        for query, expected_id in alias_cases:
            with self.subTest(query=query):
                hit = resolve_mechanism_template(query)
                self.assertIsNotNone(hit, f"failed to resolve {query!r}")
                self.assertEqual(hit.id, expected_id)

    def test_unknown_template_and_invalid_substituents_rejected(self):
        # 1. 未知模板名
        with self.assertRaises(MechanismTemplateError):
            expand_mechanism_template("nonexistent_magic_rxn")
        with self.assertRaises(IRValidationError):
            mechanism_from_plan({"action": "draw_mechanism", "draw_mechanism": {"template": "nonexistent_magic_rxn"}})
        errs_unknown = agent._find_tool_validation_errors("draw_mechanism", {"template": "nonexistent_magic_rxn"})
        self.assertTrue(errs_unknown)
        self.assertIn("未知机理模板", errs_unknown[0])

        # 2. 非法取代基 / 非法位点 / 非法配体 / 非字典 substituents
        bad_sub_cases = [
            ("sn2", {"R": "not_a_smiles((("}),
            ("sn2", {"Nu": "bad_nuc((("}),
            ("sn2", {"NonExistSite": "Me"}),
            ("suzuki_miyaura", {"L": "invalid_ligand_xyz"}),
        ]
        for tpl_id, bad_subs in bad_sub_cases:
            with self.subTest(tpl=tpl_id, subs=bad_subs):
                with self.assertRaises(MechanismTemplateError):
                    expand_mechanism_template(tpl_id, bad_subs)
                if tpl_id != "suzuki_miyaura":
                    with self.assertRaises(IRValidationError):
                        mechanism_from_plan({
                            "action": "draw_mechanism",
                            "draw_mechanism": {"template": tpl_id, "substituents": bad_subs},
                        })
                g_errs = agent._find_tool_validation_errors(
                    "draw_mechanism", {"template": tpl_id, "substituents": bad_subs}
                )
                self.assertTrue(g_errs, f"expected guard rejection for {tpl_id} {bad_subs}")

        with self.assertRaises(MechanismTemplateError):
            expand_mechanism_template("sn2", ["Me"])  # type: ignore[arg-type]

        # 3. 既无 stages、无 template 也无 revision_of 时被 guards.py 拦截
        for empty_args in ({}, {"stages": []}, {"title": "only title"}):
            errs_empty = agent._find_tool_validation_errors("draw_mechanism", empty_args)
            self.assertTrue(errs_empty, f"expected empty draw_mechanism rejection for {empty_args}")
            self.assertIn("stages", errs_empty[0])

    def test_normalize_tool_args_aliases_and_json_substituents(self):
        norm1 = agent.normalize_tool_args(
            "draw_mechanism",
            {
                "template_name": "sn2",
                "substituents": json.dumps({"Nu": "CN-", "R": "Me", "LG": "Cl"}),
            },
        )
        self.assertEqual(norm1["template"], "sn2")
        self.assertEqual(norm1["substituents"], {"Nu": "CN-", "R": "Me", "LG": "Cl"})

        norm2 = agent.normalize_tool_args(
            "draw_mechanism",
            {
                "named_reaction": "Diels-Alder",
                "subs": "R=Me, EWG=CO2Me",
            },
        )
        self.assertEqual(norm2["template"], "Diels-Alder")
        self.assertEqual(norm2["substituents"], {"R": "Me", "EWG": "CO2Me"})

    def test_zero_new_tools_and_local_compact_budget(self):
        self.assertEqual(len(agent.TOOLS), 13)
        self.assertLessEqual(len(agent.TOOLS), 15)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars, 0.5 * full_chars)

        mech_tool = next(t for t in agent.TOOLS if t["name"] == "draw_mechanism")
        schema = mech_tool["input_schema"]
        props = schema["properties"]
        self.assertIn("template", props)
        self.assertIn("substituents", props)
        self.assertNotIn("stages", schema.get("required") or [])


class TestTemplateCompatibilityMatrix(unittest.TestCase):
    """全模板（8 套默认 + 8 套自定义取代基变体）6 维跨功能兼容矩阵。"""

    def test_all_16_template_variants_six_dimension_matrix(self):
        cases: list[tuple[str, dict[str, str] | None, str]] = [
            # 8 套默认模板
            ("sn2", None, "default"),
            ("e2", None, "default"),
            ("aldol", None, "default"),
            ("diels_alder", None, "default"),
            ("friedel_crafts_acylation", None, "default"),
            ("fischer_esterification", None, "default"),
            ("claisen_condensation", None, "default"),
            ("suzuki_miyaura", None, "default"),
            # 8 套代表性自定义取代基变体
            ("sn2", {"Nu": "CN-", "R": "Me", "LG": "OTs"}, "custom"),
            ("e2", {"Base": "t-BuO-", "R": "Me", "LG": "Cl"}, "custom"),
            ("aldol", {"R1": "Ph", "R2": "i-Pr"}, "custom"),
            ("diels_alder", {"R": "Me", "EWG": "CO2Me"}, "custom"),
            ("friedel_crafts_acylation", {"R_ar": "OMe", "R": "Ph"}, "custom"),
            ("fischer_esterification", {"R1": "Ph", "R2": "Bn"}, "custom"),
            ("claisen_condensation", {"R": "Me", "R_alc": "Me"}, "custom"),
            ("suzuki_miyaura", {"Ar1": "Ph", "Ar2": "4-MeOC6H4", "X": "Cl", "L": "PPh3"}, "custom"),
        ]

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for idx, (tpl_id, subs, variant_kind) in enumerate(cases, 1):
                    with self.subTest(idx=idx, template=tpl_id, variant=variant_kind, subs=subs):
                        payload: dict = {"template": tpl_id}
                        if subs is not None:
                            payload["substituents"] = dict(subs)
                        plan = {"action": "draw_mechanism", "draw_mechanism": payload}
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=_no_port,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": _p},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run(f"画 {tpl_id} 反应", "")

                        # ④ 离线 file-mode unrendered_draft: true
                        self.assertTrue(res.ok, f"{tpl_id} ({variant_kind}) failed: {res.summary}")
                        self.assertEqual(res.mode, "file")
                        self.assertIsNotNone(res.report)
                        self.assertIs(res.report.meta.get("unrendered_draft"), True)
                        self.assertTrue(res.file and pathlib.Path(res.file).exists())

                        xml = pathlib.Path(res.file).read_text(encoding="utf-8")

                        # ① 样式切换安全（ACS 1996 / RSC / Wiley）
                        for style_name in ("ACS 1996", "RSC", "Wiley"):
                            srep = apply_style_to_cdxml(xml, style_name, scope="all")
                            ra = ga.audit_root_style_attrs(srep.cdxml, style_name)
                            self.assertTrue(ra.passed, f"{tpl_id}/{style_name} root attrs: {ra.mismatches}")

                        # ② Linter 零假阳性
                        lrep = lint_cdxml(xml, scope="all")
                        self.assertEqual(lrep.error_count, 0, f"{tpl_id} lint errors: {lrep.issues}")
                        self.assertEqual(lrep.warning_count, 0, f"{tpl_id} lint warnings: {lrep.issues}")

                        # ③ golden_auditor 零缺陷硬断言
                        ov = ga.audit_pairwise_text_overlaps(xml, min_area_pt2=0.0)
                        self.assertTrue(ov.passed, f"{tpl_id} text overlaps: {ov.overlaps}")

                        pb = ga.audit_page_and_bounds(xml, max_width_pt=504.0, min_left_pt=36.0)
                        self.assertTrue(pb.passed, f"{tpl_id} page bounds: {pb}")

                        cjk = ga.audit_cjk_font_hygiene(xml)
                        self.assertTrue(cjk.passed, f"{tpl_id} CJK font hygiene: {cjk.violations}")

                        chem = ga.audit_chemical_notation(xml)
                        self.assertTrue(chem.passed, f"{tpl_id} chemical notation: {chem.violations}")

                        sch = ga.audit_scheme_hygiene(xml)
                        self.assertTrue(sch.passed, f"{tpl_id} scheme hygiene: {sch.violations}")

                        chg = ga.audit_charge_symbols_and_occlusion(xml)
                        self.assertTrue(chg.passed, f"{tpl_id} charge symbols: {chg.violations}")

                        tac = ga.audit_text_arrow_clearance(xml, pad=1.5)
                        self.assertTrue(tac.passed, f"{tpl_id} text-arrow clearance: {tac.violations}")

                        vis = ga.audit_visible_bond_lengths(xml, min_visible_pt=10.0)
                        self.assertTrue(vis.passed, f"{tpl_id} visible bond lengths: {vis.violations}")

                        plus = ga.audit_plus_sign_alignment(xml)
                        self.assertTrue(plus.passed, f"{tpl_id} plus sign alignment: {plus.violations}")

                        dlt = ga.audit_delta_clearance(xml, min_clearance_pt=2.5)
                        self.assertTrue(dlt.passed, f"{tpl_id} delta clearance: {dlt.violations}")

                        # SN2 默认模板额外断言 3D 伞形翻转（>= 2 对楔/虚楔键）与括号箭头对称性
                        if tpl_id == "sn2" and variant_kind == "default":
                            st = ga.audit_stoich_and_cycle_consistency(xml, min_wedge_bonds=2, min_hash_bonds=2)
                            self.assertTrue(st.passed, f"sn2 default 3D inversion: {st}")
                            bsym = ga.audit_bracket_arrow_symmetry(xml, max_ratio=1.35)
                            self.assertTrue(bsym.passed, f"sn2 default bracket symmetry: {bsym}")

                        # Claisen 缩合变体额外断言无环四级碳最小键角 >= 85°
                        if tpl_id == "claisen_condensation" and variant_kind == "custom":
                            qc = ga.audit_quaternary_carbon_min_angle(xml, min_angle_deg=85.0)
                            self.assertTrue(qc.passed, f"claisen quat carbon angle: {qc}")
                            self.assertGreaterEqual(qc.quaternary_carbons_checked, 1)


class TestPanelControllerTwentyStepUndoRedo(unittest.TestCase):
    """⑤ PanelController 20 步 Undo/Redo 完整原子回滚（涵盖 8 套模板与催化循环，失败不入栈）。"""

    def test_20_step_template_undo_redo_and_failed_call_no_push(self):
        self.assertEqual(MAX_UNDO, 20)
        sequence: list[tuple[str, dict[str, str] | None]] = [
            ("sn2", None),
            ("e2", None),
            ("aldol", None),
            ("diels_alder", None),
            ("friedel_crafts_acylation", None),
            ("fischer_esterification", None),
            ("claisen_condensation", None),
            ("suzuki_miyaura", None),
            ("sn2", {"Nu": "CN-", "R": "Me", "LG": "OTs"}),
            ("e2", {"Base": "t-BuO-", "R": "Me", "LG": "Cl"}),
            ("aldol", {"R1": "Ph", "R2": "i-Pr"}),
            ("diels_alder", {"R": "Me", "EWG": "CO2Me"}),
            ("friedel_crafts_acylation", {"R_ar": "OMe", "R": "Ph"}),
            ("fischer_esterification", {"R1": "Ph", "R2": "Bn"}),
            ("claisen_condensation", {"R": "Me", "R_alc": "Me"}),
            ("suzuki_miyaura", {"Ar1": "Ph", "Ar2": "4-MeOC6H4", "X": "Cl", "L": "PPh3"}),
            ("sn2", {"Nu": "N3-", "R": "Et", "LG": "Br"}),
            ("e2", {"Base": "OEt-", "R": "Et", "LG": "I"}),
            ("diels_alder", {"R": "OMe", "EWG": "CN"}),
            ("suzuki_miyaura", {"Ar1": "p-Tol", "Ar2": "4-FC6H4", "X": "Br", "L": "SPhos"}),
        ]
        self.assertEqual(len(sequence), 20)

        plans: list[dict] = []
        for idx, (tpl_id, subs) in enumerate(sequence, 1):
            dm: dict = {"template": tpl_id, "title": f"TplStep-{idx:02d}"}
            if subs is not None:
                dm["substituents"] = subs
            plans.append({"action": "draw_mechanism", "draw_mechanism": dm})
        # 第 21 次插入非法模板调用（应失败且不入 undo_stack）
        plans.append({"action": "draw_mechanism", "draw_mechanism": {"template": "nonexistent_magic_rxn"}})

        app = FakeApp()
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {
                        "api_key": "",
                        "api_base": "http://127.0.0.1:11434/v1",
                        "use_pubchem": False,
                        "confidential_mode": True,
                        "out_dir": td,
                    },
                    runner_factory=lambda cfg, emit: Runner(
                        cfg,
                        emit=emit,
                        port_factory=lambda: make_fake_port(app),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                        checker=lambda units, cdxml, fb: [{"status": "ok"} for _ in units],
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )

                ver0 = ctrl.memory.current_version
                snapshots: list[tuple[int, int]] = []
                for idx, (tpl_id, _) in enumerate(sequence, 1):
                    ctrl.submit(f"画第 {idx} 个模板 {tpl_id}")
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"step {idx} ({tpl_id}) failed: {ctrl.last_result.summary}")
                    self.assertEqual(len(ctrl.undo_stack), idx)
                    self.assertEqual(len(app.docs[0].groups), idx)
                    xml_now = app.docs[0]._export()
                    plain_now = "".join(ET.fromstring(extract_xml_header(xml_now)[1]).itertext())
                    self.assertIn(f"TplStep-{idx:02d}", plain_now)
                    snapshots.append((ctrl.memory.current_version, len(app.docs[0].groups)))

                self.assertEqual(len(ctrl.undo_stack), 20)
                ver20 = snapshots[-1][0]

                # 插入非法模板调用，断言失败且 undo_stack 与画布均未被污染
                ctrl.submit("画一个不存在的模板")
                ctrl.pump()
                self.assertIsNotNone(ctrl.last_result)
                self.assertFalse(ctrl.last_result.ok)
                self.assertEqual(len(ctrl.undo_stack), 20)
                self.assertEqual(len(app.docs[0].groups), 20)
                self.assertEqual(ctrl.memory.current_version, ver20)

                # 先单步撤销 1 步，再批量撤销剩余 19 步直至空画布
                ctrl.undo(1)
                ctrl.pump()
                self.assertEqual(len(ctrl.undo_stack), 19)
                self.assertEqual(len(ctrl.redo_stack), 1)
                self.assertEqual(len(app.docs[0].groups), 19)
                self.assertEqual(ctrl.memory.current_version, snapshots[18][0])
                xml_19 = app.docs[0]._export()
                plain_19 = "".join(ET.fromstring(extract_xml_header(xml_19)[1]).itertext())
                self.assertNotIn("TplStep-20", plain_19)
                self.assertIn("TplStep-19", plain_19)

                ctrl.undo(19)
                ctrl.pump()
                self.assertEqual(len(ctrl.undo_stack), 0)
                self.assertEqual(len(ctrl.redo_stack), 20)
                self.assertEqual(len(app.docs[0].groups), 0)
                self.assertEqual(ctrl.memory.current_version, ver0)

                # 先单步重做 1 步，再批量重做剩余 19 步恢复全部 20 步与会话记忆
                ctrl.redo(1)
                ctrl.pump()
                self.assertEqual(len(ctrl.undo_stack), 1)
                self.assertEqual(len(ctrl.redo_stack), 19)
                self.assertEqual(len(app.docs[0].groups), 1)
                self.assertEqual(ctrl.memory.current_version, snapshots[0][0])
                plain_01 = "".join(ET.fromstring(extract_xml_header(app.docs[0]._export())[1]).itertext())
                self.assertIn("TplStep-01", plain_01)

                ctrl.redo(19)
                ctrl.pump()
                self.assertEqual(len(ctrl.undo_stack), 20)
                self.assertEqual(len(ctrl.redo_stack), 0)
                self.assertEqual(len(app.docs[0].groups), 20)
                self.assertEqual(ctrl.memory.current_version, ver20)
                xml_restored = app.docs[0]._export()
                plain_restored = "".join(ET.fromstring(extract_xml_header(xml_restored)[1]).itertext())
                self.assertIn("TplStep-01", plain_restored)
                self.assertIn("TplStep-20", plain_restored)


class TestUserCustomMechanismsConfig(unittest.TestCase):
    """⑥ 用户自定义 %APPDATA%\\ChemChat\\mechanisms.json 及 CHEMCHAT_MECHANISMS_PATH 扩展与容错。"""

    @staticmethod
    def _custom_payload() -> dict:
        return {
            "schema_version": 1,
            "templates": [
                {
                    "id": "custom_michael",
                    "name": "Custom Michael Addition",
                    "zh_name": "自定义迈克尔加成",
                    "kind": "mechanism",
                    "category": "conjugate_addition",
                    "aliases": ["custom michael", "迈克尔共轭加成"],
                    "sites": [
                        {"name": "Nu", "role": "nucleophile", "default": "CN-"},
                        {"name": "EWG", "role": "substituent", "default": "CHO"},
                    ],
                    "payload": {
                        "layout": "linear",
                        "stages": [
                            {
                                "id": "s1",
                                "kind": "species",
                                "species": [
                                    {"name": "{{Nu}}", "smiles": "{Nu:anion@1}"},
                                    {"name": "Michael acceptor", "smiles": "[CH2:2]=[CH:3]({EWG})"},
                                ],
                                "curved_arrows": [
                                    {"from": {"atom_map": 1}, "to": {"atom_map": 2}, "electrons": 2},
                                    {"from": {"bond_maps": [2, 3]}, "to": {"atom_map": 3}, "electrons": 2},
                                ],
                            },
                            {
                                "id": "s2",
                                "kind": "species",
                                "species": [
                                    {"name": "Adduct", "smiles": "[CH2:2]({Nu:cov@1})[CH-:3]({EWG})"},
                                ],
                            },
                        ],
                        "arrows": [{"from_stage": "s1", "to_stage": "s2", "arrow_type": "single"}],
                    },
                },
                {
                    "id": "sn2",
                    "name": "Custom SN2 Override",
                    "zh_name": "自定义覆盖 SN2",
                    "kind": "mechanism",
                    "category": "substitution",
                    "aliases": ["custom sn2 override", "sn2"],
                    "sites": [
                        {"name": "Nu", "role": "nucleophile", "default": "CN-"},
                        {"name": "R", "role": "substituent", "default": "Me"},
                        {"name": "LG", "role": "leaving_group", "default": "I"},
                    ],
                    "payload": {
                        "layout": "linear",
                        "expand_walden_3d": True,
                        "stages": [
                            {
                                "id": "s1",
                                "kind": "species",
                                "species": [
                                    {"name": "{{Nu}}", "smiles": "{Nu:anion@1}"},
                                    {"name": "Substrate", "smiles": "[CH2:2]({R})({LG:cov@3})"},
                                ],
                            },
                            {
                                "id": "s2",
                                "kind": "species",
                                "species": [
                                    {"name": "Product", "smiles": "[CH2:2]({R})({Nu:cov@1})"},
                                    {"name": "{{LG}}-", "smiles": "{LG:anion@3}"},
                                ],
                            },
                        ],
                        "arrows": [{"from_stage": "s1", "to_stage": "s2", "arrow_type": "single"}],
                    },
                },
            ],
        }

    def test_env_and_appdata_extension_override_and_corrupt_json_resilience(self):
        orig_env = os.environ.get("CHEMCHAT_MECHANISMS_PATH")
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                try:
                    # 1. CHEMCHAT_MECHANISMS_PATH 扩展新增模板 + 覆盖 sn2 + 其余 7 套内置模板完好
                    env_json = pathlib.Path(td) / "env_mechanisms.json"
                    env_json.write_text(json.dumps(self._custom_payload(), ensure_ascii=False), encoding="utf-8")
                    os.environ["CHEMCHAT_MECHANISMS_PATH"] = str(env_json)
                    reload_mechanism_templates()

                    for keep_id in BUILTIN_TEMPLATE_IDS:
                        if keep_id != "sn2":
                            self.assertIn(keep_id, MECHANISM_TEMPLATES)
                            self.assertEqual(
                                MECHANISM_TEMPLATES[keep_id].name,
                                expand_mechanism_template(keep_id).template.name,
                            )
                    self.assertIn("custom_michael", MECHANISM_TEMPLATES)
                    self.assertEqual(resolve_mechanism_template("迈克尔共轭加成").id, "custom_michael")
                    self.assertEqual(resolve_mechanism_template("Custom SN2 Override").id, "sn2")
                    self.assertEqual(expand_mechanism_template("sn2").applied_substituents["Nu"], "CN-")

                    # 新增自定义模板可经 Runner 一键展开并产出合法 CDXML
                    runner = Runner(
                        {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                        port_factory=_no_port,
                        plan_fn=lambda req, k, m, **kw: {
                            "text": "",
                            "plan": {
                                "action": "draw_mechanism",
                                "draw_mechanism": {
                                    "template": "custom_michael",
                                    "substituents": {"Nu": "SPh-", "EWG": "CN"},
                                },
                            },
                        },
                        open_file_fn=lambda _: False,
                    )
                    res = runner.run("画自定义迈克尔加成", "")
                    self.assertTrue(res.ok, res.summary)
                    xml = pathlib.Path(res.file).read_text(encoding="utf-8")
                    self.assertEqual(lint_cdxml(xml, scope="all").error_count, 0)
                    assert_valid_layout_cdxml(self, xml, style="ACS 1996")

                    # 2. 模拟 %APPDATA%\ChemChat\mechanisms.json 路径（清理环境变量后测试 user_mechanisms_path）
                    os.environ.pop("CHEMCHAT_MECHANISMS_PATH", None)
                    sim_appdata_dir = pathlib.Path(td) / "AppData" / "ChemChat"
                    sim_appdata_dir.mkdir(parents=True, exist_ok=True)
                    sim_mech_path = sim_appdata_dir / "mechanisms.json"
                    sim_mech_path.write_text(json.dumps(self._custom_payload(), ensure_ascii=False), encoding="utf-8")

                    with mock.patch("chemchat.mechanism_templates.config_path", return_value=sim_appdata_dir / "config.json"):
                        self.assertEqual(user_mechanisms_path(), sim_mech_path)
                        reload_mechanism_templates()
                        self.assertIn("custom_michael", MECHANISM_TEMPLATES)
                        self.assertEqual(MECHANISM_TEMPLATES["sn2"].name, "Custom SN2 Override")

                        # 3. 写入损坏的非法 JSON 文本后 reload：静默容错、不抛异常且内置 8 套完好可用
                        sim_mech_path.write_text("{corrupt json !!! [", encoding="utf-8")
                        reload_mechanism_templates()
                        self.assertEqual(tuple(supported_template_names()), BUILTIN_TEMPLATE_IDS)
                        self.assertEqual(MECHANISM_TEMPLATES["sn2"].name, "SN2")
                        for bid in BUILTIN_TEMPLATE_IDS:
                            exp = expand_mechanism_template(bid)
                            self.assertEqual(exp.template.id, bid)
                finally:
                    if orig_env is None:
                        os.environ.pop("CHEMCHAT_MECHANISMS_PATH", None)
                    else:
                        os.environ["CHEMCHAT_MECHANISMS_PATH"] = orig_env
                    reload_mechanism_templates()


class TestSessionMemoryRevisionAndScopeIntegrity(unittest.TestCase):
    """会话记忆多轮 revision_of 原地修订与 scope.py 无损验证。"""

    def test_sn2_template_session_revision_of_preserves_snapshot(self):
        app = FakeApp()
        mem = SessionMemory()
        plans = [
            {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "template": "sn2",
                    "substituents": {"Nu": "CN-", "R": "Me", "LG": "Br"},
                    "title": "SN2 v1",
                },
            },
            {
                "action": "draw_mechanism",
                "revision_of": "ir-1",
                "draw_mechanism": {
                    "revision_of": "ir-1",
                    "style": "Wiley",
                    "title": "SN2 Revised",
                },
            },
        ]
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                    session_memory=mem,
                )
                r1 = runner.run("画 SN2 反应机理", "")
                self.assertTrue(r1.ok, r1.summary)
                snap1 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap1)
                self.assertEqual(snap1.kind, "mechanism")
                self.assertEqual(len(app.docs[0].groups), 1)

                r2 = runner.run("把刚才的 SN2 改成 RSC 样式并改标题", "")
                self.assertTrue(r2.ok, r2.summary)
                self.assertEqual(len(app.docs[0].groups), 1)
                snap2 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap2)
                self.assertEqual(snap2.kind, "mechanism")
                self.assertEqual(snap2.ir_dict.get("style"), "Wiley")
                self.assertEqual(snap2.ir_dict.get("title"), "SN2 Revised")
                xml2 = app.docs[0]._export()
                plain2 = "".join(ET.fromstring(extract_xml_header(xml2)[1]).itertext())
                self.assertIn("SN2 Revised", plain2)
                self.assertEqual(lint_cdxml(xml2, scope="all").error_count, 0)

    def test_suzuki_template_session_revision_of_routes_to_cycle(self):
        app = FakeApp()
        mem = SessionMemory()
        plans = [
            {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "template": "suzuki_miyaura",
                    "substituents": {"Ar1": "Ph", "Ar2": "4-MeOC6H4", "X": "Cl", "L": "PPh3"},
                },
            },
            {
                "action": "draw_mechanism",
                "revision_of": "ir-1",
                "draw_mechanism": {
                    "template": "suzuki_miyaura",
                    "substituents": {"Ar1": "Ph", "Ar2": "4-MeOC6H4", "X": "Cl", "L": "PPh3"},
                    "revision_of": "ir-1",
                    "direction": "ccw",
                    "style": "RSC",
                },
            },
        ]
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                    session_memory=mem,
                )
                r1 = runner.run("画 Suzuki 催化循环", "")
                self.assertTrue(r1.ok, r1.summary)
                snap1 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap1)
                self.assertEqual(snap1.kind, "cycle")
                self.assertEqual(snap1.ir_dict.get("direction"), "cw")

                r2 = runner.run("把 Suzuki 循环改成逆时针和 RSC 样式", "")
                self.assertTrue(r2.ok, r2.summary)
                self.assertEqual(len(app.docs[0].groups), 1)
                snap2 = mem.get_snapshot("ir-1")
                self.assertIsNotNone(snap2)
                self.assertEqual(snap2.kind, "cycle")
                self.assertEqual(snap2.ir_dict.get("direction"), "ccw")
                self.assertEqual(snap2.ir_dict.get("style"), "RSC")
                cyc_ir = cycle_from_plan({"action": "draw_catalytic_cycle", "draw_catalytic_cycle": snap2.ir_dict})
                self.assertIsNotNone(cyc_ir)
                self.assertEqual(len(cyc_ir.nodes), 4)
                xml2 = app.docs[0]._export()
                self.assertEqual(lint_cdxml(xml2, scope="all").error_count, 0)
                root2 = ET.fromstring(extract_xml_header(xml2)[1])
                import math

                curved = []
                for ar in root2.iter("arrow"):
                    ang_raw = ar.get("AngularSize")
                    if ang_raw is None:
                        continue
                    cx, cy = (float(v) for v in (ar.get("Center3D") or "0 0").split()[:2])
                    mx, my = (float(v) for v in (ar.get("MajorAxisEnd3D") or "0 0").split()[:2])
                    curved.append((math.hypot(mx - cx, my - cy), float(ang_raw)))
                max_r = max(r for r, _ in curved)
                main_arcs = [ang for r, ang in curved if r >= 0.8 * max_r]
                self.assertEqual(len(main_arcs), 4)
                self.assertTrue(all(ang > 0.0 for ang in main_arcs), f"expected ccw AngularSize > 0, got {main_arcs}")

    def test_scope_py_substituent_resolution_and_grid_intact(self):
        disp, att = resolve_substituent("OMe")
        self.assertEqual(disp, "OMe")
        self.assertIn("[*:1]", att)

        sc_res = generate_scope_units(
            core_smiles="O=C(O)c1ccc([R1])cc1",
            substituents={"R1": ["H", "Me", "OMe", "Cl"]},
            label_start="1a",
        )
        self.assertEqual(len(sc_res.units), 4)
        scope_cdxml, _ = build_scope_cdxml(sc_res.units, cols=2, style="ACS 1996")
        self.assertEqual(lint_cdxml(scope_cdxml, scope="all").error_count, 0)
        self.assertTrue(ga.audit_scope_row_core_alignment(scope_cdxml).passed)


class TestRound2VisualAndLiveLinterFixes(unittest.TestCase):
    """Round 2 实机 QA 根因修复回归：内部含氢带电杂原子竖直堆叠 H 避让 + PUB-02 SupersededBy 影子图形豁免。"""

    @staticmethod
    def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        import math

        dx_s, dy_s = x2 - x1, y2 - y1
        l2 = dx_s * dx_s + dy_s * dy_s
        if l2 <= 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx_s + (py - y1) * dy_s) / l2))
        return math.hypot(px - (x1 + t * dx_s), py - (y1 + t * dy_s))

    def test_fischer_stage2_internal_oxonium_charge_avoids_stacked_h_and_bonds(self):
        from chemchat.mechanism import MechStageSpec, MechanismScheme, plan_mechanism_layout
        from chemchat.model import Atom2D, Bond2D, Mol2D
        from chemchat.prepare import Unit

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for label, payload in (
                    ("fischer_default", {"template": "fischer_esterification"}),
                    ("fischer_custom", {"template": "fischer_esterification", "substituents": {"R1": "Ph", "R2": "Bn"}}),
                    ("fischer_circled", {"template": "fischer_esterification", "charge_style": "circled"}),
                ):
                    with self.subTest(case=label):
                        plan = {"action": "draw_mechanism", "draw_mechanism": payload}
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=_no_port,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": _p},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run(f"画 {label}", "")
                        self.assertTrue(res.ok, res.summary)
                        xml = pathlib.Path(res.file).read_text(encoding="utf-8")

                        chg_rep = ga.audit_charge_symbols_and_occlusion(xml)
                        self.assertTrue(chg_rep.passed, f"{label}: {chg_rep.violations}")

                        root = ET.fromstring(extract_xml_header(xml)[1])
                        internal_oxonium_checked = 0
                        for frag in root.iter("fragment"):
                            pos = {
                                n.get("id"): tuple(float(v) for v in (n.get("p") or "").split()[:2])
                                for n in frag.findall("n")
                                if n.get("id") and n.get("p")
                            }
                            adj: dict[str, list[str]] = {nid: [] for nid in pos}
                            bonds_xy: list[tuple[tuple[float, float], tuple[float, float]]] = []
                            for b in frag.findall("b"):
                                ba, bb = b.get("B") or "", b.get("E") or ""
                                if ba in adj and bb in adj:
                                    adj[ba].append(bb)
                                    adj[bb].append(ba)
                                    bonds_xy.append((pos[ba], pos[bb]))
                            for n in frag.findall("n"):
                                nid = n.get("id") or ""
                                if (
                                    n.get("Element") == "8"
                                    and n.get("Charge") == "1"
                                    and int(n.get("NumHydrogens") or "0") >= 1
                                    and len(adj.get(nid, ())) >= 2
                                ):
                                    internal_oxonium_checked += 1
                                    ax, ay = pos[nid]
                                    g_chg = next(
                                        (
                                            g
                                            for g in frag.findall("graphic")
                                            if g.get("GraphicType") == "Symbol"
                                            and g.find("represent") is not None
                                            and g.find("represent").get("attribute") == "Charge"
                                            and g.find("represent").get("object") == nid
                                        ),
                                        None,
                                    )
                                    self.assertIsNotNone(g_chg, f"{label}: missing charge symbol for internal [OH+] #{nid}")
                                    ox, oy = (float(v) for v in (g_chg.get("BoundingBox") or "").split()[:2])
                                    in_stacked_h_box = (ax - 4.5 <= ox <= ax + 4.5) and (ay + 4.0 <= oy <= ay + 17.5)
                                    self.assertFalse(
                                        in_stacked_h_box,
                                        f"{label}: '+' at ({ox:.2f},{oy:.2f}) collided with stacked H below O ({ax:.2f},{ay:.2f})",
                                    )
                                    self.assertGreaterEqual(
                                        abs(ox - ax),
                                        5.0,
                                        f"{label}: '+' should sit on lateral shoulder of O, got dx={ox - ax:.2f}",
                                    )
                                    min_bd = min(self._pt_seg_dist(ox, oy, p1[0], p1[1], p2[0], p2[1]) for p1, p2 in bonds_xy)
                                    self.assertGreaterEqual(min_bd, 3.5, f"{label}: '+' too close to bond ({min_bd:.2f} pt)")
                        self.assertEqual(internal_oxonium_checked, 1, f"{label}: expected 1 internal [OH+] in stage 2")

        # 额外覆盖：H 竖直堆叠在上方（duy < -0.25）以及内部 [NH2+]（h=2）
        for case_name, z, sym, h_cnt, sign_y in (
            ("internal_OH_H_above", 8, "O", 1, +1.0),
            ("internal_NH2_H_below", 7, "N", 2, -1.0),
            ("internal_NH2_H_above", 7, "N", 2, +1.0),
        ):
            with self.subTest(synth=case_name):
                atoms = [
                    Atom2D(z=6, symbol="C", x=-12.47, y=sign_y * 7.2, h=3),
                    Atom2D(z=z, symbol=sym, x=0.0, y=0.0, h=h_cnt, charge=1),
                    Atom2D(z=6, symbol="C", x=12.47, y=sign_y * 7.2, h=3),
                ]
                u = Unit(mol=Mol2D(atoms, [Bond2D(0, 1, 1), Bond2D(1, 2, 1)], name=case_name), smiles="", source="test", formula="", mw=0.0)
                sc = MechanismScheme(stages=[MechStageSpec("s1", "species", [u])])
                res_s = plan_mechanism_layout(sc, style="ACS 1996")
                self.assertTrue(ga.audit_charge_symbols_and_occlusion(res_s.cdxml).passed)
                r_s = ET.fromstring(extract_xml_header(res_s.cdxml)[1])
                nc = next(n for n in r_s.iter("n") if n.get("Charge") == "1")
                ax, ay = (float(v) for v in (nc.get("p") or "").split()[:2])
                gc = next(g for g in r_s.iter("graphic") if g.get("GraphicType") == "Symbol")
                ox, oy = (float(v) for v in (gc.get("BoundingBox") or "").split()[:2])
                if sign_y < 0:
                    self.assertFalse((ax - 4.5 <= ox <= ax + 4.5) and (ay + 4.0 <= oy <= ay + 17.5))
                else:
                    self.assertFalse((ax - 4.5 <= ox <= ax + 4.5) and (ay - 17.5 <= oy <= ay - 4.0))

    def test_linter_pub02_skips_superseded_shadow_graphic_but_flags_real_thin_graphic(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                plan = {"action": "draw_mechanism", "draw_mechanism": {"template": "fischer_esterification"}}
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=_no_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan},
                    open_file_fn=lambda _: False,
                )
                res = runner.run("画 Fischer 酯化机理", "")
                self.assertTrue(res.ok, res.summary)
                base_xml = pathlib.Path(res.file).read_text(encoding="utf-8")

        hdr, body = extract_xml_header(base_xml)
        root_shadow = ET.fromstring(body)
        grp_shadow = root_shadow.find(".//group")
        self.assertIsNotNone(grp_shadow)
        curved_ar = next(ar for ar in root_shadow.iter("arrow") if ar.get("AngularSize") is not None)
        ar_id = curved_ar.get("id") or "418"
        # 1. 注入 ChemDraw 23.1.1 实机导出的 SupersededBy 旧版兼容影子 <graphic GraphicType="Arc" LineWidth="0.42">
        ET.SubElement(
            grp_shadow,
            "graphic",
            {
                "id": "99801",
                "SupersededBy": ar_id,
                "BoundingBox": "90.77 66.36 121.91 56.07",
                "LineWidth": "0.42",
                "GraphicType": "Arc",
                "ArrowType": "FullHead",
                "HeadSize": "1000",
                "AngularSize": "-120",
            },
        )
        xml_shadow = hdr + ET.tostring(root_shadow, encoding="unicode")
        rep_shadow = lint_cdxml(xml_shadow, scope="all")
        pub02_shadow = [iss for iss in rep_shadow.issues if iss.code == "line_below_floor"]
        self.assertEqual(pub02_shadow, [], f"SupersededBy shadow <graphic> must not trigger PUB-02: {pub02_shadow}")
        self.assertEqual(rep_shadow.error_count, 0, rep_shadow.issues)

        # 2. 注入无 SupersededBy 的真实超细 <graphic LineWidth="0.2">，必须精准触发 PUB-02 line_below_floor
        root_thin = ET.fromstring(body)
        grp_thin = root_thin.find(".//group")
        ET.SubElement(
            grp_thin,
            "graphic",
            {
                "id": "99802",
                "BoundingBox": "90.00 95.00 140.00 95.00",
                "LineWidth": "0.2",
                "GraphicType": "Line",
            },
        )
        xml_thin = hdr + ET.tostring(root_thin, encoding="unicode")
        rep_thin = lint_cdxml(xml_thin, scope="all")
        pub02_thin = [iss for iss in rep_thin.issues if iss.code == "line_below_floor"]
        self.assertEqual(len(pub02_thin), 1, rep_thin.issues)
        self.assertEqual(pub02_thin[0].rule_id, "PUB-02")
        self.assertEqual(pub02_thin[0].element_ids, ["99802"])


class TestRound3CurvedArrowMutexAndLiveSafety(unittest.TestCase):
    """Round 3 实机 QA 根因修复回归：同阶段弯箭头互斥避让、原生杂原子标签起点安全净空与 bond->atom 锚定保真。"""

    @staticmethod
    def _materialize_native_labels(cdxml: str, *, shift_x: float = 0.0, shift_y: float = 0.0) -> str:
        """按 ChemDraw 23.1.1 实机回读实测尺寸，为未显式带 <t> 的原生杂原子物化 <t> 文本框。"""
        from chemchat.style_apply import parse_floats

        hdr, body = extract_xml_header(cdxml)
        root = ET.fromstring(body)
        fs = float(root.get("LabelSize") or "10.0")
        sc = fs / 10.0
        sym_map = {1: "H", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
        for frag in root.iter("fragment"):
            pos_f = {
                n.get("id"): parse_floats(n.get("p"), 2)
                for n in frag.findall("n")
                if n.get("id") and n.get("p")
            }
            adj_f: dict[str, list[str]] = {nid: [] for nid in pos_f}
            for b in frag.findall("b"):
                ba, bb = b.get("B") or "", b.get("E") or ""
                if ba in adj_f and bb in adj_f:
                    adj_f[ba].append(bb)
                    adj_f[bb].append(ba)
            for n in frag.findall("n"):
                if n.find("t") is not None:
                    continue
                el = int(n.get("Element") or "6")
                if el == 6:
                    continue
                nid = n.get("id") or ""
                p = pos_f.get(nid)
                if p is None:
                    continue
                nh = int(n.get("NumHydrogens") or "0")
                nbrs = adj_f.get(nid, ())
                mean_dx = (sum(pos_f[nb][0] - p[0] for nb in nbrs) / len(nbrs)) if nbrs else 0.0
                mean_dy = (sum(pos_f[nb][1] - p[1] for nb in nbrs) / len(nbrs)) if nbrs else 0.0
                sym = sym_map.get(el, "X")
                if nh == 0:
                    hw = (5.0 if len(sym) == 2 else 3.89) * sc
                    txt, rel, align = sym, (-hw, -4.62 * sc, hw, 4.00 * sc), "Left"
                elif nh == 1 and len(nbrs) >= 2:
                    if mean_dy > 0.5:
                        txt, rel, align = f"{sym}H", (-3.89 * sc, -12.34 * sc, 3.89 * sc, 4.00 * sc), "Above"
                    else:
                        txt, rel, align = f"{sym}H", (-3.89 * sc, -4.62 * sc, 3.89 * sc, 12.34 * sc), "Below"
                elif nh == 1:
                    txt = f"{sym}H"
                    if mean_dx > 0.5:
                        rel, align = (-11.11 * sc, -4.62 * sc, 3.89 * sc, 4.00 * sc), "Right"
                    else:
                        rel, align = (-3.89 * sc, -4.62 * sc, 11.11 * sc, 4.00 * sc), "Left"
                else:
                    txt = f"{sym}H{nh}"
                    if mean_dx > 0.5:
                        rel, align = (-15.28 * sc, -4.62 * sc, 3.89 * sc, 6.10 * sc), "Right"
                    else:
                        rel, align = (-3.89 * sc, -4.62 * sc, 15.28 * sc, 6.10 * sc), "Left"
                bb = (
                    f"{p[0] + rel[0] + shift_x:.2f} {p[1] + rel[1] + shift_y:.2f} "
                    f"{p[0] + rel[2] + shift_x:.2f} {p[1] + rel[3] + shift_y:.2f}"
                )
                attrs = {
                    "p": f"{p[0] + rel[0] + shift_x:.2f} {p[1] + rel[3] + shift_y:.2f}",
                    "BoundingBox": bb,
                    "LabelAlignment": align,
                }
                if align == "Right":
                    attrs["Justification"] = "Right"
                    attrs["LabelJustification"] = "Right"
                t_el = ET.SubElement(n, "t", attrs)
                s_el = ET.SubElement(t_el, "s", {"font": "3", "size": f"{fs:g}", "face": "96"})
                s_el.text = txt
        return hdr + ET.tostring(root, encoding="unicode")

    @staticmethod
    def _polylines_cross_and_dist(
        p0: list[tuple[float, float]],
        p1: list[tuple[float, float]],
    ) -> tuple[bool, float]:
        from chemchat.geom.primitives import point_to_segment_dist, segments_intersect

        cross = any(
            segments_intersect(p0[i], p0[i + 1], p1[j], p1[j + 1])
            for i in range(len(p0) - 1)
            for j in range(len(p1) - 1)
        )
        min_d = float("inf")
        for pt in p0:
            for j in range(len(p1) - 1):
                min_d = min(min_d, point_to_segment_dist(pt, p1[j], p1[j + 1]))
        for pt in p1:
            for i in range(len(p0) - 1):
                min_d = min(min_d, point_to_segment_dist(pt, p0[i], p0[i + 1]))
        return cross, min_d

    def test_fischer_custom_stage3_curved_arrows_no_crossing_and_live_lint_zero_errors(self):
        import math
        from chemchat.geom.primitives import point_to_segment_dist
        from chemchat.linter import _arc_sample_points
        from chemchat.style_apply import parse_floats

        cases = [
            ("custom_ACS", {"template": "fischer_esterification", "substituents": {"R1": "Ph", "R2": "Bn"}, "style": "ACS 1996"}),
            ("custom_RSC", {"template": "fischer_esterification", "substituents": {"R1": "Ph", "R2": "Bn"}, "style": "RSC"}),
            ("custom_Wiley", {"template": "fischer_esterification", "substituents": {"R1": "Ph", "R2": "Bn"}, "style": "Wiley"}),
            ("default_ACS", {"template": "fischer_esterification", "style": "ACS 1996"}),
            ("et_ipr_ACS", {"template": "fischer_esterification", "substituents": {"R1": "Et", "R2": "i-Pr"}, "style": "ACS 1996"}),
        ]

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for label, payload in cases:
                    with self.subTest(case=label):
                        plan = {"action": "draw_mechanism", "draw_mechanism": payload}
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=_no_port,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": _p},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run(f"画 Fischer 酯化 {label}", "")
                        self.assertTrue(res.ok, f"{label}: {res.summary}")
                        gen_xml = pathlib.Path(res.file).read_text(encoding="utf-8")

                        # 1. 生成态 0 error / 0 warning
                        gen_rep = lint_cdxml(gen_xml, scope="all")
                        self.assertEqual(gen_rep.error_count, 0, f"{label} gen lint errors: {gen_rep.issues}")
                        self.assertEqual(gen_rep.warning_count, 0, f"{label} gen lint warnings: {gen_rep.issues}")

                        # 2. 提取阶段 3（Hydrated intermediate）两条弯箭头，断言零交叉与安全间距
                        root = ET.fromstring(extract_xml_header(gen_xml)[1])
                        curved = [ar for ar in root.iter("arrow") if ar.get("AngularSize") is not None]
                        self.assertGreaterEqual(len(curved), 4, f"{label}: expected >= 4 curved arrows")
                        ar_oh, ar_h2o = curved[2], curved[3]
                        poly_oh = _arc_sample_points(ar_oh, steps=20)
                        poly_h2o = _arc_sample_points(ar_h2o, steps=20)
                        cross, min_d = self._polylines_cross_and_dist(poly_oh, poly_h2o)
                        self.assertFalse(cross, f"{label}: stage 3 curved arrows intersect!")
                        self.assertGreaterEqual(min_d, 3.0, f"{label}: stage 3 curved arrows too close ({min_d:.2f} pt)")

                        # 3. 断言 bond(C, OH2+) -> OH2+ 箭尾稳定落在 σ 键中腹，零触发 MECH-05
                        f3 = list(root.iter("fragment"))[3]
                        pos3 = {
                            n.get("id"): parse_floats(n.get("p"), 2)
                            for n in f3.findall("n")
                            if n.get("id") and n.get("p")
                        }
                        deg3: dict[str, int] = {nid: 0 for nid in pos3}
                        for b in f3.findall("b"):
                            ba, bb = b.get("B") or "", b.get("E") or ""
                            if ba in deg3 and bb in deg3:
                                deg3[ba] += 1
                                deg3[bb] += 1
                        c_id = next(
                            nid for nid, n in ((n.get("id"), n) for n in f3.findall("n"))
                            if (n.get("Element") or "6") == "6" and deg3.get(nid, 0) == 4
                        )
                        oh_id = next(
                            n.get("id") for n in f3.findall("n")
                            if n.get("Element") == "8" and n.get("NumHydrogens") == "1"
                        )
                        h2o_id = next(
                            n.get("id") for n in f3.findall("n")
                            if n.get("Element") == "8" and n.get("NumHydrogens") == "2"
                        )
                        p_c, p_oh, p_h2o = pos3[c_id], pos3[oh_id], pos3[h2o_id]
                        t_oh = parse_floats(ar_oh.get("Tail3D"), 2)
                        t_h2o = parse_floats(ar_h2o.get("Tail3D"), 2)
                        h_h2o = parse_floats(ar_h2o.get("Head3D"), 2)
                        self.assertIsNotNone(t_oh)
                        self.assertIsNotNone(t_h2o)
                        self.assertIsNotNone(h_h2o)

                        dx_b, dy_b = p_h2o[0] - p_c[0], p_h2o[1] - p_c[1]
                        tproj = ((t_h2o[0] - p_c[0]) * dx_b + (t_h2o[1] - p_c[1]) * dy_b) / (dx_b * dx_b + dy_b * dy_b)
                        d_bond = point_to_segment_dist((t_h2o[0], t_h2o[1]), (p_c[0], p_c[1]), (p_h2o[0], p_h2o[1]))
                        d_c = math.hypot(t_h2o[0] - p_c[0], t_h2o[1] - p_c[1])
                        self.assertGreaterEqual(tproj, 0.30, f"{label}: C-OH2+ tail tproj={tproj:.3f} too close to C")
                        self.assertLessEqual(tproj, 0.70, f"{label}: C-OH2+ tail tproj={tproj:.3f} too close to OH2+")
                        self.assertLessEqual(d_bond / d_c, 0.65, f"{label}: d_bond/d_C={d_bond / d_c:.3f} risks MECH-05")

                        # 4. 断言 OH 箭尾在物化 <t>OH</t> 文本框外（含 ±0.6 pt 实机微移容差）
                        fs = float(root.get("LabelSize") or "10.0")
                        sc = fs / 10.0
                        oh_right_aligned = (p_c[0] - p_oh[0]) > 0.5
                        oh_rel = (-11.11 * sc, -4.62 * sc, 3.89 * sc, 4.00 * sc) if oh_right_aligned else (-3.89 * sc, -4.62 * sc, 11.11 * sc, 4.00 * sc)
                        for sx, sy in ((0.0, 0.0), (0.6, -0.6), (-0.6, 0.6)):
                            inside_oh = (
                                (p_oh[0] + oh_rel[0] + sx) <= t_oh[0] <= (p_oh[0] + oh_rel[2] + sx)
                                and (p_oh[1] + oh_rel[1] + sy) <= t_oh[1] <= (p_oh[1] + oh_rel[3] + sy)
                            )
                            self.assertFalse(
                                inside_oh,
                                f"{label} shift=({sx},{sy}): OH arrow tail {t_oh} fell inside materialized <t>OH</t>",
                            )
                            # 5. 全图模拟 ChemDraw 23.1.1 实机物化 <t> 后 lint_cdxml 严格 0 error（MECH-01 / MECH-05 均 0 error）
                            sim_xml = self._materialize_native_labels(gen_xml, shift_x=sx, shift_y=sy)
                            sim_rep = lint_cdxml(sim_xml, scope="all")
                            self.assertEqual(
                                sim_rep.error_count,
                                0,
                                f"{label} live-sim shift=({sx},{sy}) errors: {sim_rep.issues}",
                            )

    def test_all_16_mechanism_variants_non_crossing_and_live_materialization_safe(self):
        from chemchat.linter import _arc_sample_points

        variants: list[tuple[str, dict[str, str] | None]] = [
            ("sn2", None),
            ("e2", None),
            ("aldol", None),
            ("diels_alder", None),
            ("friedel_crafts_acylation", None),
            ("fischer_esterification", None),
            ("claisen_condensation", None),
            ("sn2", {"Nu": "CN-", "R": "Me", "LG": "OTs"}),
            ("e2", {"Base": "t-BuO-", "R": "Me", "LG": "Cl"}),
            ("aldol", {"R1": "Ph", "R2": "i-Pr"}),
            ("diels_alder", {"R": "Me", "EWG": "CO2Me"}),
            ("friedel_crafts_acylation", {"R_ar": "OMe", "R": "Ph"}),
            ("fischer_esterification", {"R1": "Ph", "R2": "Bn"}),
            ("fischer_esterification", {"R1": "Et", "R2": "i-Pr"}),
            ("claisen_condensation", {"R": "Me", "R_alc": "Me"}),
            ("sn2", {"Nu": "N3-", "R": "Et", "LG": "Br"}),
        ]

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for tpl_id, subs in variants:
                    with self.subTest(template=tpl_id, subs=subs):
                        payload: dict = {"template": tpl_id}
                        if subs is not None:
                            payload["substituents"] = dict(subs)
                        plan = {"action": "draw_mechanism", "draw_mechanism": payload}
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=_no_port,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": _p},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run(f"画 {tpl_id}", "")
                        self.assertTrue(res.ok, f"{tpl_id} {subs}: {res.summary}")
                        gen_xml = pathlib.Path(res.file).read_text(encoding="utf-8")

                        # 检查全部 2e 弯箭头两两零交叉
                        root = ET.fromstring(extract_xml_header(gen_xml)[1])
                        curved = [ar for ar in root.iter("arrow") if ar.get("AngularSize") is not None]
                        polys = [_arc_sample_points(ar, steps=18) for ar in curved]
                        for i in range(len(polys)):
                            for j in range(i + 1, len(polys)):
                                cross, _ = self._polylines_cross_and_dist(polys[i], polys[j])
                                self.assertFalse(cross, f"{tpl_id} {subs}: curved arrows #{i} and #{j} intersect")

                        # 检查模拟实机物化 <t> 后 MECH-01 / MECH-05 及全部 error 均为 0
                        for sx, sy in ((0.0, 0.0), (0.6, -0.6)):
                            sim_xml = self._materialize_native_labels(gen_xml, shift_x=sx, shift_y=sy)
                            sim_rep = lint_cdxml(sim_xml, scope="all")
                            self.assertEqual(
                                sim_rep.error_count,
                                0,
                                f"{tpl_id} {subs} live-sim ({sx},{sy}) errors: {sim_rep.issues}",
                            )


if __name__ == "__main__":
    unittest.main()

"""ISSUE-011 专项单元测试：保密离线模式、全局出网拦截网关、多 Profile 切换与本地大模型深度适配。

覆盖：
  1. config.py schema_version=2 迁移、多 Profile 管理（云端模型 ↔ 本地模型（保密））、DPAPI 密钥保护与环境变量覆盖；
  2. 保密离线模式全局出网硬拦截（PubChem 名称/反查、probe_models、agent.chat/plan 公网地址均零出网并给明确提示）；
  3. 离线链路可用性（本地词典/缓存/内置库/RDKit 照常解析，iupac_name/annotate_cdxml 优雅降级）；
  4. 本地大模型深度适配（Ollama/vLLM/LM Studio 一键预设、/v1/models 探测、<think>...</think> 剥离、非严格 tools 协议降级与 JSON 文本兜底）；
  5. Runner + FakeApp + style_apply + linter + PanelController Undo/Redo 跨模块离线回归，以及 Panel/SettingsDialog UI 控制验证。
"""
from __future__ import annotations

import importlib
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import fakecom
import faketk
from helpers import FakeView, SyncThread


def _fake_chat(seq):
    def _chat(messages, key, model, tools=None):
        return seq.pop(0)
    return _chat

from chemchat import agent, compounds, config, data, io_bridge, probe, pubchem
from chemchat.chem2d import describe
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.ir import EditCanvasIR, PatchOperationIR, PropertiesIR, pathway_from_plan
from chemchat.linter import lint_cdxml
from chemchat.options import RenderOptions
from chemchat.patcher import apply_patch_to_cdxml
from chemchat.prepare import prepare_units
from chemchat.properties import annotate_cdxml
from chemchat.runner import Runner
from chemchat.selfcheck import cdxml_to_mols
from chemchat.style_apply import apply_style_to_cdxml
from chemchat.ui.controller import PanelController


ROOT = pathlib.Path(__file__).resolve().parent.parent


def _forbid_urlopen(*args, **kwargs):
    raise AssertionError(f"保密离线模式下严禁发起真实网络请求: args={args!r}")


class TestConfigV2AndProfiles(unittest.TestCase):
    def test_v1_cloud_and_local_configs_migrate_losslessly_to_v2(self):
        v1_cloud = {"api_key": "sk-cloud-1", "model": "deepseek-chat", "style": "RSC"}
        m_cloud = config.migrate_config(v1_cloud)
        self.assertEqual(m_cloud["schema_version"], 2)
        self.assertEqual(m_cloud["active_profile"], config.DEFAULT_PROFILE_CLOUD)
        self.assertIn(config.DEFAULT_PROFILE_CLOUD, m_cloud["profiles"])
        self.assertIn(config.DEFAULT_PROFILE_LOCAL, m_cloud["profiles"])
        self.assertEqual(m_cloud["profiles"][config.DEFAULT_PROFILE_CLOUD]["style"], "RSC")
        self.assertFalse(m_cloud["profiles"][config.DEFAULT_PROFILE_CLOUD]["confidential_mode"])
        # 输入字典不被原地改写
        self.assertNotIn("profiles", v1_cloud)

        v1_local = {"api_base": "http://localhost:11434/v1", "model": "qwen2.5-coder:latest"}
        m_local = config.migrate_config(v1_local)
        self.assertEqual(m_local["active_profile"], config.DEFAULT_PROFILE_LOCAL)
        self.assertEqual(m_local["profiles"][config.DEFAULT_PROFILE_LOCAL]["api_base"], "http://localhost:11434/v1")

        # 旧版 v2 名称（云端主力 / 本地保密）自动平滑迁移为新名称（云端模型 / 本地模型（保密））
        legacy_v2 = {
            "schema_version": 2,
            "active_profile": "本地保密",
            "profiles": {
                "云端主力": {"api_base": "", "model": "deepseek-chat", "confidential_mode": False},
                "本地保密": {"api_base": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b", "confidential_mode": True},
            },
        }
        migrated_v2 = config.migrate_config(legacy_v2)
        self.assertEqual(migrated_v2["active_profile"], "本地模型（保密）")
        self.assertIn("云端模型", migrated_v2["profiles"])
        self.assertIn("本地模型（保密）", migrated_v2["profiles"])
        self.assertNotIn("云端主力", migrated_v2["profiles"])
        self.assertNotIn("本地保密", migrated_v2["profiles"])
        self.assertEqual(migrated_v2["profiles"]["本地模型（保密）"]["model"], "qwen2.5:7b")

    def test_profile_switching_upsert_delete_and_dpapi_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = pathlib.Path(tmp) / "ChemChat" / "config.json"
            with patch.object(config, "config_path", return_value=cfg_file):
                cfg = config.migrate_config({"api_key": "sk-main", "model": "deepseek-chat"})
                # 切到本地保密
                local_cfg = config.switch_profile(cfg, config.DEFAULT_PROFILE_LOCAL)
                self.assertEqual(local_cfg["active_profile"], config.DEFAULT_PROFILE_LOCAL)
                self.assertTrue(local_cfg["confidential_mode"])
                self.assertEqual(local_cfg["api_base"], "http://127.0.0.1:11434/v1")
                self.assertNotIn("api_key", local_cfg)  # 不泄露云端 Key 到顶层

                # 自定义局域网 vLLM Profile 并落盘加密
                custom_cfg = config.upsert_profile(
                    local_cfg,
                    "内网 vLLM",
                    {
                        "api_base": "http://192.168.10.20:8000/v1",
                        "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
                        "api_key": "sk-lan-secret",
                        "confidential_mode": True,
                    },
                    activate=True,
                )
                config.save_config(custom_cfg)
                self.assertEqual(custom_cfg["profiles"]["内网 vLLM"]["api_key"], "sk-lan-secret")

                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.assertEqual(raw["schema_version"], 2)
                if sys.platform == "win32":
                    self.assertTrue(raw["api_key"].startswith("dpapi:"))
                    self.assertTrue(raw["profiles"]["内网 vLLM"]["api_key"].startswith("dpapi:"))
                    self.assertTrue(raw["profiles"][config.DEFAULT_PROFILE_CLOUD]["api_key"].startswith("dpapi:"))

                loaded = config.load_config()
                self.assertEqual(loaded["api_key"], "sk-lan-secret")
                self.assertEqual(loaded["active_profile"], "内网 vLLM")
                self.assertTrue(config.is_confidential_mode(loaded))

                # 切回云端主力
                back = config.switch_profile(loaded, config.DEFAULT_PROFILE_CLOUD)
                self.assertEqual(back["api_key"], "sk-main")
                self.assertEqual(back["api_base"], "")
                self.assertFalse(config.is_confidential_mode(back))

                # 删除自定义 Profile 与边界保护
                trimmed = config.delete_profile(back, "内网 vLLM")
                self.assertNotIn("内网 vLLM", trimmed["profiles"])
                trimmed2 = config.delete_profile(trimmed, config.DEFAULT_PROFILE_LOCAL)
                with self.assertRaises(ValueError):
                    config.delete_profile(trimmed2, config.DEFAULT_PROFILE_CLOUD)

    def test_confidential_env_override_and_gateway(self):
        old = os.environ.get(config.CONFIDENTIAL_MODE_ENV)
        try:
            os.environ[config.CONFIDENTIAL_MODE_ENV] = "1"
            self.assertTrue(config.is_confidential_mode({"confidential_mode": False}))
            self.assertTrue(config.is_outbound_allowed("http://localhost:11434/v1"))
            self.assertTrue(config.is_outbound_allowed("http://192.168.1.50:8000/v1"))
            self.assertFalse(config.is_outbound_allowed("https://pubchem.ncbi.nlm.nih.gov"))
            with self.assertRaises(config.ConfidentialModeError) as ctx:
                config.assert_outbound_allowed("https://api.deepseek.com/chat/completions", service="大模型 API")
            self.assertIn("保密离线模式", str(ctx.exception))
            self.assertIn("api.deepseek.com", str(ctx.exception))
        finally:
            if old is None:
                os.environ.pop(config.CONFIDENTIAL_MODE_ENV, None)
            else:
                os.environ[config.CONFIDENTIAL_MODE_ENV] = old


class TestConfidentialGatewayBlocking(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._cache_file = pathlib.Path(self._tmp.name) / "pubchem_cache.json"
        self._old_cache = pubchem.CACHE_FILE
        pubchem.CACHE_FILE = self._cache_file
        pubchem.reload_cache()

    def tearDown(self):
        pubchem.CACHE_FILE = self._old_cache
        pubchem.reload_cache()
        self._tmp.cleanup()

    def test_pubchem_blocks_network_on_miss_but_allows_cache_hit_offline(self):
        # 预置一条本地缓存
        self._cache_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "entries": {
                        "aspirin": {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "cid": 2244, "ts": 9999999999.0},
                        "smi_name:CCO": {"name": "Ethanol", "ts": 9999999999.0},
                    },
                }
            ),
            encoding="utf-8",
        )
        pubchem.reload_cache()

        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
            # 缓存命中 -> 零出网直接返回
            self.assertEqual(pubchem.fetch_smiles("Aspirin"), ("CC(=O)Oc1ccccc1C(=O)O", 2244))
            self.assertEqual(pubchem.fetch_name_by_smiles("CCO"), "Ethanol")

            # 缓存未命中 -> 硬拦截并抛出 ConfidentialModeError
            with self.assertRaises(config.ConfidentialModeError) as e1:
                pubchem.fetch_smiles("Caffeine")
            self.assertIn("PubChem", str(e1.exception))

            with self.assertRaises(config.ConfidentialModeError) as e2:
                pubchem.fetch_name_by_smiles("c1ccccc1")
            self.assertIn("PubChem", str(e2.exception))

            # 本地词典（PPh3）与内置氨基酸（glycine）无需出网正常解析
            pph3 = compounds.lookup("PPh3")
            self.assertIn("local-dict", pph3["source"])
            gly = compounds.lookup("glycine")
            self.assertEqual(gly["source"], "built-in")

            # 未收录未知名称直接报拦截提示
            with self.assertRaises(config.ConfidentialModeError):
                compounds.lookup("TotallyUnknownConfidentialMolecule123")

            # 本地模型幻觉 SMILES 时自动被本地词典标准结构纠偏（按 query 或 display 命中）
            c_cl = compounds.resolve(
                compounds.Compound(query="chlorobenzene", display="氯苯", smiles="c1ccccc1"),
                use_pubchem=True,
            )
            self.assertEqual(c_cl.smiles, "Clc1ccccc1")
            self.assertIn("replaced mismatched SMILES", c_cl.source)
            self.assertTrue(any("本地词典" in w for w in c_cl.warnings))

            c_ba = compounds.resolve(
                compounds.Compound(query="bromobenzene boronic acid", display="苯硼酸", smiles="c1ccccc1C(=O)Oc2ccccc2"),
                use_pubchem=True,
            )
            self.assertEqual(c_ba.smiles, "OB(O)c1ccccc1")
            self.assertIn("replaced mismatched SMILES", c_ba.source)

            # 无效 SMILES（如截图中幻觉 c1cc(C(=O)O)cccc1）自动按名称挽救并替换为内置标准结构
            c_ac_invalid = compounds.resolve(
                compounds.Compound(query="acetophenone", display="苯乙酮", smiles="c1cc(C(=O)O)cccc1"),
                use_pubchem=True,
            )
            self.assertEqual(c_ac_invalid.smiles, "CC(=O)c1ccccc1")
            self.assertEqual(c_ac_invalid.source, "built-in")
            self.assertTrue(any("无效" in w for w in c_ac_invalid.warnings))

            # 语法合法但结构错误的 SMILES（如把苯乙酮写成苯甲酸）在离线/保密模式下自动按内置标准库纠偏
            c_ac_wrong = compounds.resolve(
                compounds.Compound(query="acetophenone", display="苯乙酮", smiles="c1ccccc1C(=O)O"),
                use_pubchem=True,
            )
            self.assertEqual(c_ac_wrong.smiles, "CC(=O)c1ccccc1")
            self.assertIn("replaced mismatched SMILES", c_ac_wrong.source)
            self.assertTrue(any("内置标准结构" in w for w in c_ac_wrong.warnings))

            # 常见有机骨架内置库（苯酚/苯胺/联苯/苯乙酮等）全部可被 RDKit 合法解析
            for cname in ("phenol", "aniline", "benzoic acid", "biphenyl", "bromobenzene", "acetophenone", "aspirin"):
                entry = data.lookup_builtin(cname)
                self.assertIsNotNone(entry, cname)
                self.assertTrue(describe(entry["smiles"])["formula"], cname)

            # prepare_units 混排：本地词典 + 缓存 + 显式 SMILES 全部成功；未知分子精确报错
            units, errs = prepare_units(
                [
                    compounds.Compound(query="PPh3"),
                    compounds.Compound(query="Aspirin"),
                    compounds.Compound(query="MyLead", smiles="CC(=O)NC1=CC=C(O)C=C1"),
                    compounds.Compound(query="UnknownMoleculeXYZ"),
                ],
                RenderOptions(use_pubchem=True),
            )
            self.assertEqual(len(units), 3)
            self.assertEqual(len(errs), 1)
            self.assertIn("保密离线模式", errs[0]["error"])

            # io_bridge.iupac_name 与 properties.annotate_cdxml 优雅降级，不阻断离线导出/标注
            self.assertIn("保密离线模式", io_bridge.iupac_name("c1ccccc1"))
            cdxml_in = (
                '<?xml version="1.0" encoding="UTF-8" ?>'
                '<CDXML BondLength="14.4"><page id="1">'
                '<fragment id="2"><n id="3" p="100 100" Element="6"/>'
                '<n id="4" p="114.4 100" Element="8"/><b id="5" B="3" E="4"/></fragment>'
                '</page></CDXML>'
            )
            rep = annotate_cdxml(cdxml_in, PropertiesIR(fields=["formula", "mw", "iupac"], annotate=False))
            self.assertEqual(len(rep.results), 1)
            self.assertEqual(rep.results[0].formula_plain, "CH4O")
            self.assertTrue(any("保密离线模式" in w for w in rep.warnings))

    def test_probe_and_agent_block_public_endpoints_in_confidential_mode(self):
        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
            with self.assertRaises(config.ConfidentialModeError):
                probe.probe_models("https://api.deepseek.com", "sk-123")
            with self.assertRaises(config.ConfidentialModeError):
                probe.probe_models("", "sk-123")

            diag = probe.probe_connection("https://api.openai.com", "sk-123")
            self.assertFalse(diag["ok"])
            self.assertTrue(diag["blocked"])
            self.assertIn("保密离线模式", diag["error"])

            with self.assertRaises(config.ConfidentialModeError):
                agent.chat([{"role": "user", "content": "hi"}], "sk-123")
            with self.assertRaises(config.ConfidentialModeError):
                agent.plan("画苯", "sk-123")


class TestLocalLLMDeepAdaptation(unittest.TestCase):
    def test_presets_and_v1_models_probe_for_ollama_vllm_lmstudio(self):
        self.assertIn("ollama", probe.LOCAL_LLM_PRESETS)
        self.assertIn("vllm", probe.LOCAL_LLM_PRESETS)
        self.assertIn("lmstudio", probe.LOCAL_LLM_PRESETS)
        self.assertEqual(probe.detect_provider("http://localhost:1234/v1"), "lmstudio")
        self.assertEqual(probe.detect_provider("http://localhost:11434/v1"), "ollama")
        self.assertEqual(probe.detect_provider("http://localhost:8000/v1"), "vllm")
        self.assertTrue(probe.get_recommended_models("http://localhost:1234/v1"))

        seen_urls: list[str] = []

        def fake_urlopen(req, timeout=None):
            seen_urls.append(req.full_url)
            if req.full_url == "http://localhost:1234/v1/models":
                return io.BytesIO(json.dumps({"data": [{"id": "qwen2.5-coder-7b-instruct"}]}).encode("utf-8"))
            if req.full_url == "http://localhost:8000/v1/models":
                return io.BytesIO(json.dumps({"data": [{"id": "Qwen/Qwen2.5-Coder-32B-Instruct"}]}).encode("utf-8"))
            if req.full_url == "http://localhost:11434/v1/models":
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            if req.full_url == "http://localhost:11434/api/tags":
                return io.BytesIO(json.dumps({"models": [{"name": "qwen2.5-coder:latest"}]}).encode("utf-8"))
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with config.confidential_scope(True), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res_lms = probe.probe_connection("http://localhost:1234/v1")
            self.assertTrue(res_lms["ok"])
            self.assertEqual(res_lms["provider"], "lmstudio")
            self.assertEqual(res_lms["models"], ["qwen2.5-coder-7b-instruct"])

            res_vllm = probe.probe_models("http://localhost:8000/v1")
            self.assertEqual(res_vllm, ["Qwen/Qwen2.5-Coder-32B-Instruct"])

            # Ollama /v1/models 404 时回退 /api/tags
            res_ol = probe.probe_models("http://localhost:11434/v1")
            self.assertEqual(res_ol, ["qwen2.5-coder:latest"])
            self.assertIn("http://localhost:11434/api/tags", seen_urls)

    def test_strip_think_blocks_handles_closed_multiline_unclosed_and_orphan(self):
        self.assertEqual(agent.strip_think_blocks("<think>分析步骤\n1. 先想</think>正式回复"), "正式回复")
        self.assertEqual(agent.strip_think_blocks("前文<thinking>abc</thinking>后文"), "前文后文")
        self.assertEqual(agent.strip_think_blocks("你好<think>未闭合推理内容"), "你好")
        self.assertEqual(agent.strip_think_blocks("前置推理</think>\n最终结果"), "最终结果")

    def test_extract_tool_calls_fallback_variants_and_plain_text_guard(self):
        allowed = {t["name"] for t in agent.TOOLS}

        # 1. <think> + <tool_call>
        raw1 = '<think>thinking</think>\n<tool_call>{"name": "draw", "arguments": {"compounds": [{"name": "water"}]}}</tool_call>'
        calls1, rem1 = agent.extract_tool_calls_from_text(raw1, allowed)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0]["function"]["name"], "draw")
        self.assertEqual(json.loads(calls1[0]["function"]["arguments"])["compounds"][0]["name"], "water")
        self.assertEqual(rem1, "")

        # 2. Markdown ```json``` + tool/parameters 别名
        raw2 = '好的，先检查结构：\n```json\n{"tool": "check_smiles", "parameters": {"smiles": "CCO"}}\n```'
        calls2, rem2 = agent.extract_tool_calls_from_text(raw2, allowed)
        self.assertEqual(calls2[0]["function"]["name"], "check_smiles")
        self.assertEqual(json.loads(calls2[0]["function"]["arguments"]), {"smiles": "CCO"})
        self.assertEqual(rem2, "好的，先检查结构：")

        # 3. 裸 JSON 隐式 draw 载荷兜底
        raw3 = '{"compounds": [{"name": "benzene", "smiles": "c1ccccc1"}]}'
        calls3, _ = agent.extract_tool_calls_from_text(raw3, allowed)
        self.assertEqual(calls3[0]["function"]["name"], "draw")

        # 4. 普通自然语言绝不误解析
        calls4, rem4 = agent.extract_tool_calls_from_text("<think>略</think>请提供更具体的化合物名称。", allowed)
        self.assertEqual(calls4, [])
        self.assertEqual(rem4, "请提供更具体的化合物名称。")

    def test_plan_multi_step_json_fallback_and_tools_400_retry(self):
        # TOOLS 总数护栏校验（≤ 15，ISSUE-013 引入 draw_mechanism 后为 13）
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)

        # 模拟不支持 tools 参数的本地 vLLM/LM Studio：第一次 HTTP 400 -> 自动去掉 tools 重试，随后用 JSON 块完成两轮工具循环
        sent_bodies: list[dict] = []
        responses = [
            {"choices": [{"message": {"content": '<think>先查 SMILES</think>```json\n{"name": "check_smiles", "arguments": {"smiles": "c1ccccc1"}}\n```'}}]},
            {"choices": [{"message": {"content": '<think>校验通过，提交绘制</think><tool_call>{"name": "draw", "arguments": {"compounds": [{"name": "benzene", "smiles": "c1ccccc1"}]}}</tool_call>'}}]},
        ]

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if "tools" in body:
                err_bytes = json.dumps({"error": {"message": "auto-tool-choice is not enabled; does not support tools"}}).encode("utf-8")
                raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(err_bytes))
            return io.BytesIO(json.dumps(responses.pop(0)).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = agent.plan(
                "画苯",
                api_key="",
                api_base="http://localhost:8000/v1",
                model="qwen2.5-coder",
                confidential=True,
            )
        self.assertEqual(len(sent_bodies), 3)
        self.assertIn("tools", sent_bodies[0])
        self.assertNotIn("tools", sent_bodies[1])
        self.assertIn("本地模型工具调用兼容协议", sent_bodies[1]["messages"][0]["content"])
        self.assertIn("check_smiles", sent_bodies[2]["messages"][-1]["content"])
        self.assertEqual(out["plan"]["compounds"][0]["name"], "benzene")
        self.assertNotIn("<think>", out["text"])

    def test_open_url_bypasses_proxy_and_falls_back_from_localhost_to_ipv4(self):
        opened_urls: list[str] = []
        built_handlers: list[object] = []

        class FakeOpener:
            def open(self, req_or_url, timeout=None):
                u = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
                opened_urls.append(u)
                if "localhost" in u:
                    raise urllib.error.URLError(ConnectionRefusedError(10061, "Connection refused"))
                return io.BytesIO(b'{"ok": true}')

        def fake_build_opener(*handlers):
            built_handlers.extend(handlers)
            return FakeOpener()

        with patch("urllib.request.build_opener", side_effect=fake_build_opener):
            req = urllib.request.Request("http://localhost:11434/v1/models", method="GET")
            with config.open_url(req, timeout=3.0) as resp:
                self.assertEqual(json.loads(resp.read().decode("utf-8")), {"ok": True})

        self.assertTrue(any(isinstance(h, urllib.request.ProxyHandler) and h.proxies == {} for h in built_handlers))
        self.assertEqual(opened_urls, ["http://localhost:11434/v1/models", "http://127.0.0.1:11434/v1/models"])

    def test_connection_refused_gives_clear_ollama_startup_guidance(self):
        refused = urllib.error.URLError(ConnectionRefusedError(10061, "由于目标计算机积极拒绝，无法连接。"))
        with patch("urllib.request.urlopen", side_effect=refused):
            with self.assertRaises(RuntimeError) as e_probe:
                probe.probe_models("http://127.0.0.1:11434/v1", confidential=True)
            self.assertIn("Ollama", str(e_probe.exception))
            self.assertIn("未检测到运行中", str(e_probe.exception))

        with patch("urllib.request.urlopen", side_effect=refused), patch("time.sleep", return_value=None):
            with self.assertRaises(agent.LLMError) as e_chat:
                agent.chat(
                    [{"role": "user", "content": "hi"}],
                    api_key="",
                    api_base="http://127.0.0.1:11434/v1",
                    confidential=True,
                )
            self.assertIn("本地 Ollama 服务未启动", str(e_chat.exception))
            self.assertIn("ollama serve", str(e_chat.exception))

    def test_local_compact_prompt_and_tools_fit_4k_context(self):
        full_tools = agent._tools_openai()
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

        # 全部工具名及顶层参数键完整保留，且 reaction_steps 内层物种保留 name/smiles/label
        self.assertEqual([t["function"]["name"] for t in compact_tools], [t["function"]["name"] for t in full_tools])
        for full_t, comp_t in zip(full_tools, compact_tools):
            self.assertEqual(
                set(comp_t["function"]["parameters"].get("properties", {})),
                set(full_t["function"]["parameters"].get("properties", {})),
            )
        comp_draw = next(t for t in compact_tools if t["function"]["name"] == "draw")["function"]["parameters"]
        rxn_item_props = comp_draw["properties"]["reaction_steps"]["items"]["properties"]["reactants"]["items"]["properties"]
        self.assertEqual(set(rxn_item_props), {"name", "smiles", "label"})

        # 本地端点使用 LOCAL_SYSTEM，云端端点仍用完整 SYSTEM
        seen_local: list[list[dict]] = []
        seen_cloud: list[list[dict]] = []
        draw_resp = {
            "choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "draw", "arguments": '{"compounds": [{"name": "water"}]}'}}]}}]
        }
        agent.plan(
            "画水",
            api_key="",
            api_base="http://127.0.0.1:11434/v1",
            chat_fn=lambda msgs, k, m, tls: (seen_local.append(list(msgs)), draw_resp)[1],
        )
        agent.plan(
            "画水",
            api_key="sk-cloud",
            api_base="",
            chat_fn=lambda msgs, k, m, tls: (seen_cloud.append(list(msgs)), draw_resp)[1],
        )
        self.assertTrue(seen_local[0][0]["content"].startswith(agent.LOCAL_SYSTEM))
        self.assertTrue(seen_cloud[0][0]["content"].startswith(agent.SYSTEM))

    def test_local_timeout_fails_fast_without_double_retry(self):
        calls = 0

        def fake_urlopen(req, timeout=None):
            nonlocal calls
            calls += 1
            raise socket.timeout("timed out")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(agent.LLMError) as ctx:
                agent.chat(
                    [{"role": "user", "content": "画苯"}],
                    api_key="",
                    api_base="http://127.0.0.1:11434/v1",
                    timeout=30.0,
                    confidential=True,
                )
        self.assertEqual(calls, 1)
        self.assertIn("响应超时", str(ctx.exception))
        self.assertIn("7B/8B", str(ctx.exception))

    def test_normalize_tool_args_handles_local_7b_quirks(self):
        # 1. reaction_steps 传成单个 dict + 字符串化清单 + 误填 standard_20 preset
        malformed_draw = {
            "reaction_steps": {
                "reactants": {"name": "chlorobenzene"},
                "products": '[{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}]',
                "reagents_above": "Pd(OAc)2",
                "conditions_below": ["THF", "80 °C"],
                "yield": "92%",
            },
            "preset": "standard_20",
            "preset_language": "zh",
        }
        norm = agent.normalize_tool_args("draw", malformed_draw, request="画一个 Suzuki 偶联反应")
        self.assertIsInstance(norm["reaction_steps"], list)
        self.assertEqual(len(norm["reaction_steps"]), 1)
        self.assertEqual(norm["reaction_steps"][0]["reactants"], [{"name": "chlorobenzene"}])
        self.assertEqual(norm["reaction_steps"][0]["reagents_above"], ["Pd(OAc)2"])
        self.assertNotIn("preset", norm)
        pathway = pathway_from_plan(norm)
        self.assertIsNotNone(pathway)
        pathway.validate()

        # 2. 用户明确要求氨基酸时保留 preset
        aa_norm = agent.normalize_tool_args(
            "draw",
            {"preset": "standard_20", "compounds": [{"name": "taurine"}]},
            request="画所有天然氨基酸和牛磺酸",
        )
        self.assertEqual(aa_norm["preset"], "standard_20")

        # 3. compounds / operations 单对象与字符串化 JSON 归一化
        norm_cmp = agent.normalize_tool_args("draw", {"compounds": '{"name": "benzene"}'})
        self.assertEqual(norm_cmp["compounds"], [{"name": "benzene"}])
        norm_edit = agent.normalize_tool_args(
            "edit_canvas",
            {
                "operations": [
                    {"op": "replace_fragment", "target_id": "fragment#302", "new_name": "toluene"},
                    {"op": "update_text", "target_id": "text#45", "new_text": "80 °C"},
                    {"op": "resize_arrow", "target_id": "#12", "scale": 1.3},
                ]
            },
        )
        self.assertEqual([op["target_id"] for op in norm_edit["operations"]], ["302", "45", "12"])
        norm_single_edit = agent.normalize_tool_args("edit_canvas", {"operations": {"op": "resize_arrow", "scale": 1.3}})
        self.assertEqual(norm_single_edit["operations"], [{"op": "resize_arrow", "scale": 1.3}])

    def test_patcher_single_selection_handles_target_text_and_mismatched_target_smiles(self):
        cdxml_doc = (
            '<?xml version="1.0" encoding="UTF-8" ?>'
            '<CDXML BondLength="14.4"><page id="1">'
            '<group id="10">'
            '<fragment id="11"><n id="12" p="100 100" Element="6"/><n id="13" p="114.4 100" Element="6"/>'
            '<b id="14" B="12" E="13"/></fragment>'
            '<t id="15" p="107 130"><s>Ethane</s></t>'
            '</group>'
            '<fragment id="21"><n id="22" p="200 100" Element="6"/><n id="23" p="214.4 100" Element="8"/>'
            '<b id="24" B="22" E="23"/></fragment>'
            '</page></CDXML>'
        )
        sel_xml = '<CDXML><page><fragment id="11"/></page></CDXML>'
        with config.confidential_scope(True):
            # 1. replace_fragment 传 target_text="Ethane" 命中图注而非 fragment 空 itertext
            rep1 = apply_patch_to_cdxml(
                cdxml_doc,
                EditCanvasIR(
                    operations=[
                        PatchOperationIR(
                            op="replace_fragment",
                            target_text="Ethane",
                            new_name="toluene",
                            new_label="Toluene",
                            new_smiles="Cc1ccccc1",
                        )
                    ]
                ),
                selection_cdxml=sel_xml,
            )
            self.assertEqual(rep1.applied, 1)
            self.assertIn("Toluene", rep1.cdxml)

            # 2. 单一选区时即便 LLM 写错 target_smiles 且把甲苯猜成环己烷 C1CCCCC1，仍命中并自动纠偏为甲苯 Cc1ccccc1
            rep2 = apply_patch_to_cdxml(
                cdxml_doc,
                EditCanvasIR(
                    operations=[
                        PatchOperationIR(
                            op="replace_fragment",
                            target_smiles="c1ccccc1",
                            new_name="甲苯",
                            new_label="甲苯",
                            new_smiles="C1CCCCC1",
                        )
                    ]
                ),
                selection_cdxml=sel_xml,
            )
            self.assertEqual(rep2.applied, 1)
            self.assertIn("甲苯", rep2.cdxml)
            mols = cdxml_to_mols(rep2.cdxml)
            self.assertEqual(mols[0][1].GetNumHeavyAtoms(), 7)

    def test_plan_draw_self_heals_unrescuable_invalid_smiles(self):
        # 未知自定义分子第一次提交非法 SMILES -> 返回工具错误给模型自愈 -> 第二轮修正后成功提交
        seq = [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "draw",
                                        "arguments": json.dumps(
                                            {"compounds": [{"name": "CustomLeadX", "smiles": "c1cc(C(=O)O)cccc1"}]}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "draw",
                                        "arguments": json.dumps(
                                            {"compounds": [{"name": "CustomLeadX", "smiles": "CC(=O)c1ccccc1"}]}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
        seen: list[list[dict]] = []
        out = agent.plan(
            "画 CustomLeadX",
            api_key="",
            api_base="http://127.0.0.1:11434/v1",
            confidential=True,
            chat_fn=lambda msgs, k, m, tls: (seen.append(list(msgs)), seq.pop(0))[1],
        )
        self.assertEqual(len(seen), 2)
        self.assertIn("SMILES 无效", seen[1][-1]["content"])
        self.assertEqual(out["plan"]["compounds"][0]["smiles"], "CC(=O)c1ccccc1")


class TestOfflineEndToEndAndUIIntegration(unittest.TestCase):
    def tearDown(self):
        config.set_confidential_mode(None)

    def test_offline_confidential_runner_with_style_linter_and_undo_redo(self):
        app = fakecom.FakeApp()
        seq = [
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '<think>本地推理中</think>\n'
                                '<tool_call>{"name": "draw", "arguments": {'
                                '"compounds": [{"name": "PPh3", "smiles": "c1ccc(P(c2ccccc2)c2ccccc2)cc1"}], '
                                '"notes": "已使用本地词典"}}</tool_call>'
                            )
                        }
                    }
                ]
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "api_base": "http://localhost:11434/v1",
                "model": "qwen2.5-coder:latest",
                "confidential_mode": True,
                "out_dir": tmp,
            }
            view = FakeView()

            def make_port():
                return ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)

            ctrl = PanelController(
                view,
                cfg,
                runner_factory=lambda c, emit: Runner(
                    c,
                    port_factory=make_port,
                    chat_fn=_fake_chat(seq),
                    emit=emit,
                    open_file_fn=lambda p: None,
                ),
                thread_factory=SyncThread,
            )

            with patch("urllib.request.urlopen", side_effect=_forbid_urlopen):
                self.assertTrue(ctrl.submit("画三苯基膦"))
                ctrl.pump()

            self.assertIsNotNone(ctrl.last_result)
            self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
            self.assertEqual(len(ctrl.undo_stack), 1)

            # 跨模块兼容矩阵断言：导出 CDXML 可被 style_apply 处理且 linter 无假阳性误报
            exported = app.docs[0]._export()
            styled = apply_style_to_cdxml(exported, "ACS 1996")
            lint_rep = lint_cdxml(styled.cdxml)
            self.assertEqual([i for i in lint_rep.issues if i.severity == "error"], [])

            # Undo / Redo 原子回滚断言
            self.assertTrue(ctrl.undo())
            ctrl.pump()
            self.assertEqual(len(app.docs[0].groups), 0)
            self.assertTrue(ctrl.redo())
            ctrl.pump()
            self.assertEqual(len(app.docs[0].groups), 1)

    def test_controller_profile_switch_and_panel_ui_controls(self):
        tk, saved = faketk.install()
        try:
            sys.modules.pop("chemchat.ui.panel", None)
            panel_mod = importlib.import_module("chemchat.ui.panel")
            p = panel_mod.Panel()
            persisted: list[dict] = []
            cfg = config.migrate_config({"api_key": "sk-cloud", "model": "deepseek-chat"})
            ctrl = PanelController(
                p,
                cfg,
                save_cfg=lambda c: persisted.append(json.loads(json.dumps(c))),
                runner_factory=lambda c, emit: None,
                thread_factory=SyncThread,
            )
            p.bind_controller(ctrl)
            self.assertFalse(p.conf_badge.packed)

            # 切至本地模型（保密） Profile -> 顶部保密徽标亮起
            self.assertTrue(ctrl.switch_profile(config.DEFAULT_PROFILE_LOCAL))
            self.assertTrue(ctrl.confidential_mode)
            self.assertTrue(p.conf_badge.packed)
            self.assertIn("本地模型（保密）", p.conf_badge.text)

            # 在保密模式下若把地址改成公网并尝试提交 -> 前端直接硬拦截并阻止启动 Runner
            ctrl.api_base = "https://api.deepseek.com"
            p.set_input("画阿司匹林")
            self.assertFalse(ctrl.submit())
            self.assertIn("保密离线模式已开启", p.msg.text)

            # 菜单包含 Profile 切换与保密开关
            p.open_menu()
            menus = [w for w in faketk.Widget.registry if isinstance(w, faketk.Menu)]
            labels = [lbl for lbl, _ in menus[-1].items]
            self.assertTrue(any("配置：本地模型（保密） ✓" == l for l in labels))
            self.assertIn("关闭保密离线模式", labels)

            # 设置弹窗一键预设按钮（LM Studio）与保存联动
            dlg = panel_mod.SettingsDialog(p)
            dlg.apply_local_preset("lmstudio")
            self.assertEqual(dlg.var_base.get(), "http://127.0.0.1:1234/v1")
            self.assertTrue(dlg.var_confidential.get())
            dlg.save()
            self.assertEqual(ctrl.api_base, "http://127.0.0.1:1234/v1")
            self.assertTrue(ctrl.confidential_mode)
            self.assertTrue(persisted[-1]["confidential_mode"])
        finally:
            config.set_confidential_mode(None)
            sys.modules.pop("chemchat.ui.panel", None)
            faketk.uninstall(saved)

    def test_readme_documents_confidential_offline_deployment(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("保密科研与离线私有化部署", readme)
        self.assertIn("confidential_mode", readme)
        self.assertIn("LM Studio", readme)
        self.assertIn("schema_version: 2", readme)


if __name__ == "__main__":
    unittest.main()

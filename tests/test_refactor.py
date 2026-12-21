"""中优先级架构重构与工程化 CI 回归测试：
  1. is_local_url 精确域名/IP 判定（消除 "10." 子串误判）；
  2. config.save_config / load_config 密钥保护（不篡改调用方字典、Windows DPAPI 加密与明文兼容）；
  3. 期刊风格 bond_length 与 RDKit 2D 坐标缩放联动；
  4. reactions.py 抽取公共左右侧布局与希腊字母前缀替换后的等价性；
  5. log.py 标准库诊断日志初始化；
  6. pyproject.toml 与 GitHub Actions CI 配置有效性。
"""
import json
import logging
import math
import os
import pathlib
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from chemchat import config
from chemchat.compounds import Compound
from chemchat.log import get_logger
from chemchat.model import Atom2D, Bond2D, Mol2D
from chemchat.options import RenderOptions
from chemchat.prepare import Unit, prepare_units
from chemchat.reactions import ReactionScheme, plan_reaction_layout

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestLocalUrlAndSecretStorage(unittest.TestCase):
    def test_is_local_url_accurate_without_substring_false_positives(self):
        for local in (
            "http://localhost:11434",
            "https://localhost/v1",
            "http://127.0.0.1:8000",
            "http://[::1]:8000",
            "http://192.168.1.10:11434",
            "http://10.0.0.5:8000",
            "http://172.16.0.2:8000",
            "http://ollama.local:11434",
        ):
            self.assertTrue(config.is_local_url(local), local)

        for remote in (
            "",
            None,
            "https://api.deepseek.com",
            "https://api.example.com/v10.0/chat",
            "https://v10.example.com/v1",
            "https://192.168.example.com",
        ):
            self.assertFalse(config.is_local_url(remote), repr(remote))

    def test_save_and_load_config_protects_api_key_without_mutating_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = pathlib.Path(tmp) / "ChemChat" / "config.json"
            with patch.object(config, "config_path", return_value=cfg_file):
                original = {"api_key": "sk-secret-123", "model": "deepseek-chat"}
                config.save_config(original)
                # 不能原地修改调用方字典
                self.assertEqual(original["api_key"], "sk-secret-123")

                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                if sys.platform == "win32":
                    self.assertTrue(raw["api_key"].startswith("dpapi:"))
                    self.assertNotIn("sk-secret-123", raw["api_key"])

                loaded = config.load_config()
                self.assertEqual(loaded["api_key"], "sk-secret-123")
                self.assertEqual(loaded["model"], "deepseek-chat")

                # 向后兼容历史明文配置
                cfg_file.write_text(json.dumps({"api_key": "sk-legacy-plain"}), encoding="utf-8")
                self.assertEqual(config.load_config()["api_key"], "sk-legacy-plain")


class TestStyleBondLengthLinkage(unittest.TestCase):
    def test_prepare_units_scales_bond_length_to_style_preset(self):
        for style_name, expected_len in (("acs", 14.4), ("rsc", 12.2), ("wiley", 17.0), ("nature", 10.8)):
            units, errs = prepare_units(
                [Compound(smiles="CC", display="Ethane")],
                RenderOptions(style=style_name, use_pubchem=False),
            )
            self.assertEqual(errs, [])
            m = units[0].mol
            a0, a1 = m.atoms[m.bonds[0].a], m.atoms[m.bonds[0].b]
            dist = math.hypot(a1.x - a0.x, a1.y - a0.y)
            self.assertAlmostEqual(dist, expected_len, places=2, msg=style_name)


class TestReactionRefactorParity(unittest.TestCase):
    def test_multi_reactant_product_layout_and_greek_prefixes(self):
        m1 = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="alpha-pinene")
        m2 = Mol2D([Atom2D(8, "O", 0, 0), Atom2D(8, "O", 14.4, 0)], [Bond2D(0, 1, 2)], name="O2")
        p1 = Mol2D([Atom2D(6, "C", 0, 0), Atom2D(6, "C", 14.4, 0)], [Bond2D(0, 1, 1)], name="gamma-lactone")
        p2 = Mol2D([Atom2D(8, "O", 0, 0)], [], name="H2O")
        scheme = ReactionScheme(
            reactants=[Unit(mol=m1), Unit(mol=m2)],
            products=[Unit(mol=p1), Unit(mol=p2)],
            reagents="Cat",
            conditions="25 °C",
        )
        steps, full_cdxml, full_rect = plan_reaction_layout(scheme)
        self.assertEqual([s.name for s in steps], [
            "反应物: α-pinene",
            "反应物: O2",
            "反应箭头与条件",
            "产物: γ-lactone",
            "产物: H2O",
        ])
        self.assertIn("α-pinene", full_cdxml)
        self.assertIn("γ-lactone", full_cdxml)
        self.assertEqual(full_cdxml.count(">+<"), 2)
        self.assertGreater(full_rect.width, 150.0)


class TestLoggingAndPackaging(unittest.TestCase):
    def test_get_logger_is_safe_and_idempotent(self):
        old = os.environ.get("CHEMCHAT_DISABLE_FILE_LOG")
        os.environ["CHEMCHAT_DISABLE_FILE_LOG"] = "1"
        try:
            logger = get_logger("chemchat.test")
            self.assertIsInstance(logger, logging.Logger)
            logger.info("test message")
        finally:
            if old is None:
                os.environ.pop("CHEMCHAT_DISABLE_FILE_LOG", None)
            else:
                os.environ["CHEMCHAT_DISABLE_FILE_LOG"] = old

    def test_pyproject_and_ci_workflow_exist_and_valid(self):
        pyproject = ROOT / "pyproject.toml"
        ci = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(pyproject.is_file())
        self.assertTrue(ci.is_file())
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["name"], "chemchat")
        self.assertEqual(data["project"]["scripts"]["chemchat"], "chemchat.ui.panel:main")
        self.assertIn("unittest discover", ci.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

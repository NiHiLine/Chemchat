"""ISSUE-010 专项单元测试：化学缩写/配体本地词典与 %APPDATA%\\ChemChat\\pubchem_cache.json 本地解析缓存。"""
from __future__ import annotations

import io
import json
import math
import os
import pathlib
import tempfile
import time
import unittest
from unittest.mock import patch

from rdkit import Chem

from chemchat import agent, config, data, pubchem
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict, describe
from chemchat.compounds import Compound, lookup, resolve
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.filemode import write_reaction_file_mode
from chemchat.linter import lint_cdxml
from chemchat.options import RenderOptions
from chemchat.prepare import prepare_units
from chemchat.reactions import ReactionScheme
from chemchat.runner import Runner
from chemchat.selfcheck import cdxml_to_molblocks, compare
from chemchat.style_apply import apply_style_to_cdxml
from chemchat.ui.controller import PanelController
try:
    from tests.fakecom import FakeApp
except ImportError:
    from fakecom import FakeApp


class _FakeHTTPResp(io.BytesIO):
    def __init__(self, payload: dict):
        super().__init__(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class TestLocalChemicalDictionary(unittest.TestCase):
    REQUIRED_SPEC_ABBRS = (
        "PPh3",
        "dppf",
        "XPhos",
        "SPhos",
        "BINAP",
        "OTf",
        "Bpin",
        "Boc",
        "Fmoc",
        "Cbz",
        "TBS",
        "PMB",
        "DIPEA",
        "HATU",
        "DBU",
    )

    def test_required_abbreviations_and_categories_present(self):
        for abbr in self.REQUIRED_SPEC_ABBRS:
            hit = data.lookup_local_dict(abbr)
            self.assertIsNotNone(hit, f"missing required abbreviation {abbr!r}")
            self.assertTrue(hit["smiles"], f"empty smiles for {abbr!r}")
            self.assertEqual(hit["display"], abbr)

        for cat in ("ligand", "protecting_group", "catalyst", "reagent", "solvent"):
            items = data.list_local_dict(cat)
            self.assertGreaterEqual(len(items), 10, f"too few entries in category {cat}")

    def test_all_local_dictionary_entries_rdkit_selfcheck_style_and_lint(self):
        self.assertGreaterEqual(len(data.LOCAL_DICTIONARY), 100)
        for entry in data.LOCAL_DICTIONARY:
            q = entry["query"]
            smi = entry["smiles"]
            mol = Chem.MolFromSmiles(smi)
            self.assertIsNotNone(mol, f"invalid SMILES in local dict: {q} -> {smi}")
            self.assertTrue(
                all(a.GetAtomicNum() >= 1 for a in mol.GetAtoms()),
                f"dummy atom z=0 not allowed in drawable SMILES for {q}",
            )
            desc = describe(smi)
            self.assertTrue(desc["formula"], f"empty formula for {q}")

            dep = depict(smi, entry["display"])
            self.assertGreaterEqual(len(dep.mol2d.atoms), mol.GetNumAtoms(), f"missing atoms for {q}")
            self.assertTrue(
                all(math.isfinite(a.x) and math.isfinite(a.y) for a in dep.mol2d.atoms),
                f"non-finite coordinates for {q}",
            )

            xml, _ = build_cdxml([dep.mol2d])
            mbs = cdxml_to_molblocks(xml)
            self.assertEqual(len(mbs), 1, f"expected 1 fragment for {q}")
            cmp = compare(smi, mbs[0])
            self.assertEqual(cmp["status"], "ok", f"selfcheck failed for {q}: {cmp}")

            styled = apply_style_to_cdxml(xml, "ACS 1996")
            self.assertIn("<CDXML", styled.cdxml)
            lint_errs = [i for i in lint_cdxml(xml).issues if i.severity == "error"]
            self.assertEqual(lint_errs, [], f"unexpected linter errors for {q}: {lint_errs}")

            if entry["category"] == "protecting_group":
                gsmi = entry.get("group_smiles", "")
                self.assertTrue(gsmi, f"missing group_smiles for protecting_group {q}")
                gmol = Chem.MolFromSmiles(gsmi)
                self.assertIsNotNone(gmol, f"invalid group_smiles for {q}: {gsmi}")
                dummies = [a for a in gmol.GetAtoms() if a.GetAtomicNum() == 0]
                self.assertEqual(len(dummies), 1, f"expected 1 attachment dummy for {q}")
                self.assertEqual(dummies[0].GetAtomMapNum(), 1)

    def test_aliases_unicode_normalization_and_amino_acid_preservation(self):
        self.assertEqual(data.lookup_local_dict("pph3")["display"], "PPh3")
        self.assertEqual(data.lookup_local_dict("PPh₃")["display"], "PPh3")
        self.assertEqual(data.lookup_local_dict("Ph3P")["display"], "PPh3")
        self.assertEqual(data.lookup_local_dict("BF3·OEt2")["query"], "BF3.OEt2")
        self.assertEqual(data.lookup_local_dict("BF3-OEt2")["query"], "BF3.OEt2")
        self.assertEqual(data.lookup_local_dict("m-CPBA")["display"], "mCPBA")
        self.assertEqual(data.lookup_local_dict("NEt3")["display"], "Et3N")
        self.assertEqual(data.lookup_local_dict("t-BuOK")["display"], "KOtBu")
        self.assertEqual(data.lookup_local_dict("DIEA")["display"], "DIPEA")

        # 精确立体匹配优先于前缀剥离
        self.assertEqual(data.lookup_builtin("(S)-BINAP")["display"], "(S)-BINAP")
        self.assertEqual(data.lookup_builtin("(R)-BINAP")["display"], "(R)-BINAP")
        self.assertEqual(data.lookup_builtin("BINAP")["display"], "BINAP")
        self.assertEqual(data.lookup_builtin("(S)-alanine")["display"], "L-Alanine")

        # 22 种天然氨基酸绝不被本地词典覆盖
        for aa in data.PRESETS["proteinogenic_22"]:
            hit = data.lookup_builtin(aa["abbr3"])
            self.assertIsNotNone(hit)
            self.assertEqual(hit["display"], aa["display"])
            self.assertEqual(hit["cip"], aa["cip"])

    def test_zero_network_resolution_for_local_dictionary(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network call")):
            res_pph3 = lookup("PPh3")
            self.assertIsNone(res_pph3["cid"])
            self.assertEqual(res_pph3["source"], "local-dict (ligand)")
            self.assertEqual(res_pph3["formula"], "C18H15P")

            res_boc = lookup("Boc")
            self.assertEqual(res_boc["category"], "protecting_group")
            self.assertIn("group_smiles", res_boc)

            for q in ("dppf", "XPhos", "SPhos", "BINAP", "DIPEA", "HATU", "DBU", "THF", "DMF", "Pd(OAc)2"):
                c = resolve(Compound(query=q), use_pubchem=True)
                self.assertTrue(c.smiles)
                self.assertTrue(c.source.startswith("local-dict"), f"unexpected source for {q}: {c.source}")

            cmps = [Compound(query=q) for q in ("PPh3", "dppf", "XPhos", "OTf", "Bpin", "DIPEA", "HATU", "DBU", "THF")]
            units, errs = prepare_units(cmps, RenderOptions(use_pubchem=True))
            self.assertEqual(errs, [])
            self.assertEqual(len(units), len(cmps))
            self.assertTrue(all(u.source.startswith("local-dict") for u in units))

        # 显式 SMILES + 本地词典名称也不触发冗余 PubChem 出网或假警告
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network call")):
            c_exp = resolve(Compound(query="DBU", smiles="C1CCC2=NCCCN2CC1"), use_pubchem=True)
            self.assertEqual(c_exp.source, "provided (matches local-dict)")
            self.assertEqual(c_exp.warnings, [])


class TestPubChemPersistentCache(unittest.TestCase):
    def setUp(self):
        self._orig_cache_file = pubchem.CACHE_FILE
        self._orig_env_cache = os.environ.get(config.PUBCHEM_CACHE_ENV)
        self._orig_appdata = os.environ.get("APPDATA")

    def tearDown(self):
        pubchem.CACHE_FILE = self._orig_cache_file
        if self._orig_env_cache is None:
            os.environ.pop(config.PUBCHEM_CACHE_ENV, None)
        else:
            os.environ[config.PUBCHEM_CACHE_ENV] = self._orig_env_cache
        if self._orig_appdata is None:
            os.environ.pop("APPDATA", None)
        else:
            os.environ["APPDATA"] = self._orig_appdata
        with pubchem._LOCK:
            pubchem._MEM = None
            pubchem._MEM_PATH = None
            pubchem._STATS["hits"] = 0
            pubchem._STATS["misses"] = 0
            pubchem._STATS["expired_hits"] = 0

    def test_config_pubchem_cache_path_default_and_override(self):
        os.environ.pop(config.PUBCHEM_CACHE_ENV, None)
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["APPDATA"] = tmp
            expected = pathlib.Path(tmp) / "ChemChat" / "pubchem_cache.json"
            self.assertEqual(config.pubchem_cache_path(), expected)

            custom = pathlib.Path(tmp) / "custom_dir" / "my_cache.json"
            os.environ[config.PUBCHEM_CACHE_ENV] = str(custom)
            self.assertEqual(config.pubchem_cache_path(), custom)

    def test_cache_miss_hit_force_refresh_and_use_cache_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = pathlib.Path(tmp) / "nested" / "ChemChat" / "pubchem_cache.json"
            os.environ[config.PUBCHEM_CACHE_ENV] = str(cache_file)
            pubchem.clear_cache(reset_stats=True)

            calls = []

            def fake_urlopen(url, timeout=15.0):
                calls.append(url)
                return _FakeHTTPResp(
                    {"PropertyTable": {"Properties": [{"CID": 2244, "SMILES": "CC(=O)Oc1ccccc1C(=O)O"}]}}
                )

            with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("chemchat.pubchem._throttle"):
                smi1, cid1 = pubchem.fetch_smiles("Aspirin")
                self.assertEqual((smi1, cid1), ("CC(=O)Oc1ccccc1C(=O)O", 2244))
                self.assertEqual(len(calls), 1)
                self.assertTrue(cache_file.exists())

                payload = json.loads(cache_file.read_text(encoding="utf-8"))
                self.assertEqual(payload["schema_version"], pubchem.CACHE_SCHEMA_VERSION)
                self.assertIn("aspirin", payload["entries"])
                self.assertIn("ts", payload["entries"]["aspirin"])

                # 命中缓存：不再出网
                smi2, cid2 = pubchem.fetch_smiles("  aspirin ")
                self.assertEqual((smi2, cid2), (smi1, cid1))
                self.assertEqual(len(calls), 1)

                st = pubchem.cache_stats()
                self.assertEqual(st["hits"], 1)
                self.assertEqual(st["misses"], 1)
                self.assertEqual(st["active"], 1)

                # force_refresh=True 强制重拉
                smi3, cid3 = pubchem.fetch_smiles("Aspirin", force_refresh=True)
                self.assertEqual((smi3, cid3), (smi1, cid1))
                self.assertEqual(len(calls), 2)

                # use_cache=False 不读也不写缓存
                pubchem.fetch_smiles("Caffeine", use_cache=False)
                self.assertEqual(len(calls), 3)
                self.assertIsNone(pubchem.get_cached("caffeine"))

    def test_ttl_expiration_prune_invalidate_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = pathlib.Path(tmp) / "pubchem_cache.json"
            os.environ[config.PUBCHEM_CACHE_ENV] = str(cache_file)
            now = time.time()
            seed = {
                "schema_version": 1,
                "entries": {
                    "stale": {"smiles": "CCO", "cid": 702, "ts": now - 1000, "ttl": 60},
                    "fresh": {"smiles": "CCC", "cid": 6334, "ts": now, "ttl": 3600},
                    "legacy_no_ts": {"smiles": "C", "cid": 297},
                },
            }
            cache_file.write_text(json.dumps(seed), encoding="utf-8")
            pubchem.reload_cache()

            st_before = pubchem.cache_stats(now=now)
            self.assertEqual(st_before["total"], 3)
            self.assertEqual(st_before["expired"], 1)
            self.assertEqual(st_before["active"], 2)

            # get_cached 读到过期条目会自动删除并计入 expired_hits
            self.assertIsNone(pubchem.get_cached("stale", now=now))
            self.assertEqual(pubchem.cache_stats(now=now)["expired_hits"], 1)
            self.assertEqual(pubchem.cache_stats(now=now)["total"], 2)

            # 单项失效
            self.assertTrue(pubchem.invalidate_cache("fresh"))
            self.assertFalse(pubchem.invalidate_cache("fresh"))
            self.assertEqual(pubchem.cache_stats(now=now)["total"], 1)

            # prune_expired_cache 清理过期条目
            cache_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "entries": {
                            "exp1": {"smiles": "CCO", "cid": 1, "ts": 100.0, "ttl": 10.0},
                            "ok1": {"smiles": "CCC", "cid": 2, "ts": 995.0, "ttl": 10.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            pubchem.reload_cache()
            pruned = pubchem.prune_expired_cache(now=1000.0)
            self.assertEqual(pruned, 1)
            self.assertIsNotNone(pubchem.get_cached("ok1", now=1000.0))

            # clear_cache 清空内存与磁盘
            cleared = pubchem.clear_cache(reset_stats=True)
            self.assertEqual(cleared, 1)
            st_after = pubchem.cache_stats()
            self.assertEqual(st_after["total"], 0)
            self.assertEqual(st_after["hits"], 0)
            disk_after = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertEqual(disk_after, {"schema_version": 1, "entries": {}})

    def test_legacy_flat_cache_corrupted_recovery_and_reverse_name_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = pathlib.Path(tmp) / "pubchem_cache.json"
            os.environ[config.PUBCHEM_CACHE_ENV] = str(cache_file)

            # 1. 旧版扁平格式兼容读取
            cache_file.write_text(json.dumps({"aspirin": {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "cid": 2244}}), encoding="utf-8")
            reloaded = pubchem.reload_cache()
            self.assertIn("aspirin", reloaded)
            with patch("urllib.request.urlopen", side_effect=AssertionError("should hit legacy cache")):
                self.assertEqual(pubchem.fetch_smiles("Aspirin"), ("CC(=O)Oc1ccccc1C(=O)O", 2244))

            # 2. 损坏 JSON 容错恢复
            cache_file.write_text("{broken-json", encoding="utf-8")
            self.assertEqual(pubchem.reload_cache(), {})

            # 3. fetch_name_by_smiles 缓存命中、失效与重建
            calls = []

            def fake_post(req, timeout=10.0):
                calls.append(req)
                return _FakeHTTPResp({"PropertyTable": {"Properties": [{"Title": "Ibuprofen"}]}})

            with patch("urllib.request.urlopen", side_effect=fake_post), patch("chemchat.pubchem._throttle"):
                self.assertEqual(pubchem.fetch_name_by_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1"), "Ibuprofen")
                self.assertEqual(len(calls), 1)
                self.assertEqual(pubchem.fetch_name_by_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1"), "Ibuprofen")
                self.assertEqual(len(calls), 1)

                self.assertTrue(pubchem.invalidate_cache("CC(C)Cc1ccc(C(C)C(=O)O)cc1", kind="smiles"))
                self.assertEqual(pubchem.fetch_name_by_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1"), "Ibuprofen")
                self.assertEqual(len(calls), 2)

    def test_concurrent_fetch_many_thread_safe_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = pathlib.Path(tmp) / "pubchem_cache.json"
            os.environ[config.PUBCHEM_CACHE_ENV] = str(cache_file)
            pubchem.clear_cache(reset_stats=True)

            def fake_urlopen(url, timeout=15.0):
                q = url.split("/name/")[1].split("/")[0].lower()
                return _FakeHTTPResp({"PropertyTable": {"Properties": [{"CID": len(q), "SMILES": "CCO"}]}})

            names = [f"cmp_{i}" for i in range(12)]
            with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("chemchat.pubchem._throttle"):
                res = pubchem.fetch_many(names, max_workers=4)
                self.assertEqual(len(res), 12)
                for k, v in res.items():
                    self.assertFalse(isinstance(v, Exception), f"failed {k}: {v}")
                disk = json.loads(cache_file.read_text(encoding="utf-8"))
                self.assertEqual(len(disk["entries"]), 12)


class TestIssue010OfflineReactionAndCompatibilityMatrix(unittest.TestCase):
    def test_zero_new_llm_tools(self):
        self.assertEqual(len(agent.TOOLS), 13)
        self.assertLessEqual(len(agent.TOOLS), 15)

    def test_offline_filemode_reaction_with_local_dict_and_style_lint_undo(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network call")):
            cmps = [
                Compound(query="PhCl"),
                Compound(query="PhB(OH)2"),
                Compound(query="Pd(OAc)2"),
                Compound(query="XPhos"),
                Compound(query="K3PO4"),
                Compound(query="THF"),
            ]
            units, errs = prepare_units(cmps, RenderOptions(use_pubchem=True, style="ACS 1996"))
            self.assertEqual(errs, [])
            self.assertEqual(len(units), 6)

            scheme = ReactionScheme(
                reactants=[units[0], units[1]],
                products=[units[0]],
                reagents="Pd(OAc)2, XPhos, K3PO4",
                conditions="THF, 80 °C",
            )
            with tempfile.TemporaryDirectory() as tmp:
                path, xml = write_reaction_file_mode(
                    scheme, RenderOptions(use_pubchem=False, style="ACS 1996"), tmp
                )
                self.assertTrue(os.path.exists(path))
                lint_rep = lint_cdxml(xml)
                self.assertEqual([i for i in lint_rep.issues if i.severity == "error"], [])
                styled = apply_style_to_cdxml(xml, "ACS 1996")
                self.assertEqual([i for i in lint_cdxml(styled.cdxml).issues if i.severity == "error"], [])

        # PanelController Undo/Redo 原子回滚兼容断言
        app = FakeApp()
        plan_obj = {
            "reaction_steps": [
                {
                    "reactants": [{"name": "PhCl"}, {"name": "PhB(OH)2"}],
                    "products": [{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}],
                    "reagents_above": ["Pd(OAc)2", "XPhos"],
                    "conditions_below": ["K3PO4, THF, 80 °C"],
                    "yield": "92%",
                }
            ]
        }

        class FakeView:
            def __init__(self): self.msgs = []
            def get_input(self): return ""
            def clear_input(self): pass
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level="info"): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
            def start(self): self.t(*self.a)

        def make_port():
            return ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            r = Runner(
                {"out_dir": tmp, "style": "ACS 1996", "use_pubchem": True},
                port_factory=make_port,
                plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=plan_obj),
            )
            c = PanelController(
                FakeView(),
                {"api_key": "sk", "out_dir": tmp},
                runner_factory=lambda cfg, emit: r,
                thread_factory=SyncThread,
            )
            with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network call")):
                c.submit("画 Suzuki 偶联")
                c.pump()
            self.assertTrue(c.last_result.ok)
            self.assertEqual(len(c.undo_stack), 1)
            self.assertEqual(len(app.docs[0].groups), 1)

            self.assertTrue(c.undo())
            c.pump()
            self.assertEqual(len(app.docs[0].groups), 0)
            self.assertTrue(c.redo())
            c.pump()
            self.assertEqual(len(app.docs[0].groups), 1)


if __name__ == "__main__":
    unittest.main()

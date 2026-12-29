"""ISSUE-021 专项测试：论文 / SI 文件夹批量终审、强制先备份再写回、去重立体保真、质量门禁与无头零污染。"""
from __future__ import annotations

import copy
import csv
import json
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.config import confidential_scope
from chemchat.ir import IRValidationError, ManuscriptAuditIR, PropertiesIR
from chemchat.ir.energy_profile import EnergyProfileIR
from chemchat.ir.stoichiometry import StoichiometryIR
from chemchat.linter import lint_cdxml
from chemchat.manuscript_audit import audit_manuscript_folder, discover_cdxml_files
from chemchat.mechanism import (
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.prepare import Unit
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
from chemchat.runner import Runner
from chemchat.scope import build_scope_cdxml, generate_scope_units
from chemchat.stoichiometry import compute_stoichiometry
from chemchat.stoichiometry_render import build_stoichiometry_cdxml
from chemchat.style_apply import extract_xml_header
from chemchat.ui.controller import PanelController, UndoEntry

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.helpers import FakeView, SyncThread
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread  # type: ignore[no-redef]


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _u(smiles: str, name: str) -> Unit:
    return Unit(mol=depict(smiles, name).mol2d, smiles=smiles)


def _forbid_com_port():
    raise AssertionError("禁止连接 ChemDraw COM")


def _build_reaction_cdxml() -> str:
    scheme = ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u("O=C(O)c1ccccc1O", "Salicylic acid"), _u("CC(=O)OC(=O)C", "Ac2O")],
                [_u("CC(=O)Oc1ccccc1C(=O)O", "Aspirin"), _u("CC(=O)O", "AcOH")],
                ["H3PO4"],
                ["60 °C", "1 h"],
                "92%",
            )
        ]
    )
    _, cdxml, _ = plan_reaction_layout(scheme, page_w=540.0, style="ACS 1996")
    return cdxml


def _build_scope_cdxml() -> str:
    sc_res = generate_scope_units(
        core_smiles="c1ccc([R])cc1",
        substituents=["H", "Me", "OMe", "F"],
        label_start="2a",
        yields=["90%", "88%", "92%", "85%"],
    )
    cdxml, _ = build_scope_cdxml(sc_res.units, cols=2, style="ACS 1996")
    return cdxml


def _build_mechanism_cdxml() -> str:
    scheme = MechanismScheme(
        stages=[
            MechStageSpec(
                "s0",
                "species",
                [_u("C[C:1](C)(C)[Br:2]", "t-BuBr")],
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=2,
                    )
                ],
            ),
            MechStageSpec("cat", "species", [_u("C[C+](C)C", "t-Bu+")]),
        ],
        arrows=[MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["RDS"])],
    )
    return plan_mechanism_layout(scheme, page_w=540.0, style="ACS 1996").cdxml


def _build_stoich_cdxml() -> str:
    st_ir = StoichiometryIR.from_dict(
        {
            "scale": "1.0 mmol",
            "stoich_items": [
                {"name": "Bromobenzene", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "K2CO3", "role": "base", "equiv": 2.0},
            ],
        }
    )
    rep = compute_stoichiometry(st_ir)
    return build_stoichiometry_cdxml(rep, style="ACS 1996")


def _build_fixable_defects_cdxml() -> str:
    """构造含 Aspirin（与 01_reaction 重复）、COOh 拼写错误、孤立残点与悬空键的 CDXML。"""
    m_asp = depict("CC(=O)Oc1ccccc1C(=O)O", "Aspirin").mol2d
    xml, _ = build_cdxml([m_asp], style="ACS 1996")
    hdr, body = extract_xml_header(xml)
    root = ET.fromstring(body)
    page = root.find("page")
    assert page is not None

    f_typo = ET.SubElement(page, "fragment", {"id": "9000"})
    ET.SubElement(f_typo, "n", {"id": "9001", "p": "320.00 105.60"})
    ET.SubElement(f_typo, "n", {"id": "9002", "p": "332.47 112.80"})
    ET.SubElement(f_typo, "n", {"id": "9003", "p": "332.47 127.20"})
    ET.SubElement(f_typo, "n", {"id": "9004", "p": "320.00 134.40"})
    ET.SubElement(f_typo, "n", {"id": "9005", "p": "307.53 127.20"})
    ET.SubElement(f_typo, "n", {"id": "9006", "p": "307.53 112.80"})
    n_cooh = ET.SubElement(f_typo, "n", {"id": "9007", "p": "346.87 112.80", "NodeType": "Nickname"})
    t_cooh = ET.SubElement(n_cooh, "t", {"id": "9008", "p": "346.87 116.00"})
    s_cooh = ET.SubElement(t_cooh, "s", {"font": "3", "size": "10"})
    s_cooh.text = "COOh"
    bonds = [
        ("9001", "9002", "1.5"),
        ("9002", "9003", "1.5"),
        ("9003", "9004", "1.5"),
        ("9004", "9005", "1.5"),
        ("9005", "9006", "1.5"),
        ("9006", "9001", "1.5"),
        ("9002", "9007", "1"),
    ]
    for bi, (a, b, order) in enumerate(bonds, start=9010):
        ET.SubElement(f_typo, "b", {"id": str(bi), "B": a, "E": b, "Order": order})

    # 确定性可修复缺陷：孤立残点 + 悬空键
    ET.SubElement(f_typo, "n", {"id": "9050", "p": "400.00 120.00"})
    ET.SubElement(f_typo, "b", {"id": "9051", "B": "9003", "E": "9999", "Order": "1"})
    return hdr + ET.tostring(root, encoding="unicode")


def _build_unfixable_and_rgroup_cdxml() -> str:
    """构造含不可自动修复的五价碳 Error 与 R 基团通用片段的 CDXML。"""
    m_bz = depict("c1ccccc1", "Benzene").mol2d
    xml, _ = build_cdxml([m_bz], style="ACS 1996")
    hdr, body = extract_xml_header(xml)
    root = ET.fromstring(body)
    page = root.find("page")
    assert page is not None

    # 五价碳片段
    f_pent = ET.SubElement(page, "fragment", {"id": "9500"})
    ET.SubElement(f_pent, "n", {"id": "9501", "p": "120.00 220.00"})
    for idx, (nx, ny) in enumerate(
        ((134.4, 220.0), (105.6, 220.0), (120.0, 205.6), (120.0, 234.4), (130.0, 230.0)),
        start=9502,
    ):
        ET.SubElement(f_pent, "n", {"id": str(idx), "p": f"{nx:.2f} {ny:.2f}"})
        ET.SubElement(f_pent, "b", {"id": str(idx + 20), "B": "9501", "E": str(idx), "Order": "1"})

    # 含 R 基团片段
    f_rg = ET.SubElement(page, "fragment", {"id": "9600"})
    ET.SubElement(f_rg, "n", {"id": "9601", "p": "220.00 205.60"})
    ET.SubElement(f_rg, "n", {"id": "9602", "p": "232.47 212.80"})
    ET.SubElement(f_rg, "n", {"id": "9603", "p": "232.47 227.20"})
    ET.SubElement(f_rg, "n", {"id": "9604", "p": "220.00 234.40"})
    ET.SubElement(f_rg, "n", {"id": "9605", "p": "207.53 227.20"})
    ET.SubElement(f_rg, "n", {"id": "9606", "p": "207.53 212.80"})
    n_r = ET.SubElement(
        f_rg,
        "n",
        {"id": "9607", "p": "246.87 212.80", "NodeType": "GenericNickname", "GenericNickname": "R"},
    )
    t_r = ET.SubElement(n_r, "t", {"id": "9608", "p": "246.87 216.00"})
    s_r = ET.SubElement(t_r, "s", {"font": "3", "size": "10"})
    s_r.text = "R"
    for bi, (a, b, order) in enumerate(
        [
            ("9601", "9602", "1.5"),
            ("9602", "9603", "1.5"),
            ("9603", "9604", "1.5"),
            ("9604", "9605", "1.5"),
            ("9605", "9606", "1.5"),
            ("9606", "9601", "1.5"),
            ("9602", "9607", "1"),
        ],
        start=9610,
    ):
        ET.SubElement(f_rg, "b", {"id": str(bi), "B": a, "E": b, "Order": order})

    return hdr + ET.tostring(root, encoding="unicode")


def _populate_mixed_manuscript_dir(root: pathlib.Path) -> None:
    files = {
        "01_reaction.cdxml": _build_reaction_cdxml(),
        "02_scope.cdxml": _build_scope_cdxml(),
        "03_mechanism.cdxml": _build_mechanism_cdxml(),
        "04_stoich.cdxml": _build_stoich_cdxml(),
        "sub/05_fixable_defects.cdxml": _build_fixable_defects_cdxml(),
        "sub/06_unfixable_and_rgroup.cdxml": _build_unfixable_and_rgroup_cdxml(),
        "sub/07_corrupted.cdxml": "<CDXML><page><fragment",
        "backups/ignored_backup.cdxml": _build_stoich_cdxml(),
        ".hidden/ignored_hidden.cdxml": _build_stoich_cdxml(),
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _snapshot_tree_bytes(root: pathlib.Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for entry in sorted(root.rglob("*")):
        if entry.is_file():
            snap[entry.relative_to(root).as_posix()] = entry.read_bytes()
    return snap


def _assert_post_audit_quality(
    tc: unittest.TestCase,
    cdxml: str,
    *,
    style_name: str,
    ctx: str,
) -> None:
    lrep = lint_cdxml(cdxml, rules=["all"])
    tc.assertEqual(lrep.error_count, 0, f"{ctx} lint errors: {lrep.issues}")

    ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
    tc.assertTrue(ov.passed, f"{ctx} text overlaps: {ov.overlaps}")

    pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
    tc.assertTrue(pb.passed, f"{ctx} page bounds: {pb}")
    tc.assertEqual(pb.width_pages, 1, f"{ctx} WidthPages != 1: {pb.width_pages}")

    cjk = ga.audit_cjk_font_hygiene(cdxml)
    tc.assertTrue(cjk.passed, f"{ctx} CJK font hygiene: {cjk.violations}")

    ra = ga.audit_root_style_attrs(cdxml, style_name)
    tc.assertTrue(ra.passed, f"{ctx} root style attrs ({style_name}): {ra.mismatches}")


class TestIRSchemaNormalizeGuardsAndBudget(unittest.TestCase):
    """1. IR / Schema / Normalize / Guards 与上下文/代码预算防回归测试。"""

    def test_budget_limits_and_manuscript_audit_loc(self):
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        self.assertLessEqual(len(agent.SYSTEM), 6000)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

        ma_path = REPO_ROOT / "chemchat" / "manuscript_audit.py"
        loc = len(ma_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1200, f"chemchat/manuscript_audit.py LOC={loc} > 1200")

    def test_properties_ir_si_and_stoichiometry_zero_regression(self):
        si_ir = PropertiesIR.from_dict({})
        self.assertEqual(si_ir.mode, "si")
        self.assertTrue(si_ir.annotate)
        self.assertEqual(si_ir.adducts, ["[M+H]+"])

        stoich_ir = PropertiesIR.from_dict(
            {
                "mode": "stoichiometry",
                "scale": "0.5 mmol",
                "stoich_items": [
                    {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                ],
            }
        )
        self.assertEqual(stoich_ir.mode, "stoichiometry")
        self.assertIsNotNone(stoich_ir.stoichiometry)
        self.assertAlmostEqual(stoich_ir.stoichiometry.scale_mmol, 0.5, places=6)
        self.assertEqual(len(stoich_ir.stoichiometry.items), 2)

    def test_manuscript_audit_ir_validation_and_invalid_params(self):
        ok_ir = PropertiesIR.from_dict(
            {
                "mode": "manuscript_audit",
                "folder": "./si_files",
                "style": "Wiley",
                "fix": True,
                "export_csv": True,
                "adducts": ["M+H", "M+Na"],
            }
        )
        self.assertEqual(ok_ir.mode, "manuscript_audit")
        self.assertFalse(ok_ir.annotate)
        self.assertIsNotNone(ok_ir.manuscript_audit)
        self.assertEqual(ok_ir.manuscript_audit.style, "Wiley")
        self.assertEqual(ok_ir.adducts, ["[M+H]+", "[M+Na]+"])

        bad_cases = [
            {"mode": "manuscript_audit"},
            {"folder": ""},
            {"folder": "./si", "style": "UnknownJournalXYZ"},
            {"folder": "./si", "rules": ["unknown_rule"]},
            {"folder": "./si", "adducts": ["[M+XYZ]+"]},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(IRValidationError):
                    ManuscriptAuditIR.from_dict(payload)
                with self.assertRaises(IRValidationError):
                    PropertiesIR.from_dict({"mode": "manuscript_audit", **payload})

    def test_normalize_tool_args_aliases_and_mode_inference(self):
        for path_key in ("dir", "directory", "path"):
            norm = agent.normalize_tool_args(
                "annotate_properties",
                {
                    path_key: ' "./manuscript_si" ',
                    "preview": "true",
                    "auto_fix": "false",
                    "csv": "true",
                    "dedup": "false",
                    "subdirs": "false",
                    "journal": "Wiley",
                    "adducts": "[M+H]+, [M+Na]+",
                },
            )
            self.assertEqual(norm["mode"], "manuscript_audit")
            self.assertEqual(norm["folder"], "./manuscript_si")
            self.assertIs(norm["dry_run"], True)
            self.assertIs(norm["fix"], False)
            self.assertIs(norm["export_csv"], True)
            self.assertIs(norm["deduplicate"], False)
            self.assertIs(norm["recursive"], False)
            self.assertEqual(norm["style"], "Wiley")
            self.assertEqual(norm["adducts"], ["[M+H]+", "[M+Na]+"])

    def test_guard_rejects_missing_folder_and_bad_style_and_allows_valid(self):
        err_missing = agent._find_tool_validation_errors(
            "annotate_properties",
            {"mode": "manuscript_audit", "style": "Wiley"},
        )
        self.assertTrue(any("folder" in e for e in err_missing), err_missing)

        err_style = agent._find_tool_validation_errors(
            "annotate_properties",
            {"mode": "manuscript_audit", "folder": "./paper_si", "style": "NoSuchStyle999"},
        )
        self.assertTrue(any("不支持的期刊样式" in e for e in err_style), err_style)

        ok_errs = agent._find_tool_validation_errors(
            "annotate_properties",
            {
                "mode": "manuscript_audit",
                "folder": "./paper_si",
                "style": "ACS 1996",
                "fix": True,
                "export_csv": True,
            },
        )
        self.assertEqual(ok_errs, [])


class TestMixedManuscriptDiscoveryDryRunBackupAndWriteback(unittest.TestCase):
    """2-4. 混合稿件目录扫描、dry_run=True 严格零写盘、强制先备份再写回与双产物落盘。"""

    def test_discover_cdxml_files_recursive_and_exclusions(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)

                rec_rels = [p.relative_to(root).as_posix() for p in discover_cdxml_files(root, recursive=True)]
                self.assertEqual(
                    rec_rels,
                    [
                        "01_reaction.cdxml",
                        "02_scope.cdxml",
                        "03_mechanism.cdxml",
                        "04_stoich.cdxml",
                        "sub/05_fixable_defects.cdxml",
                        "sub/06_unfixable_and_rgroup.cdxml",
                        "sub/07_corrupted.cdxml",
                    ],
                )

                top_rels = [p.relative_to(root).as_posix() for p in discover_cdxml_files(root, recursive=False)]
                self.assertEqual(
                    top_rels,
                    [
                        "01_reaction.cdxml",
                        "02_scope.cdxml",
                        "03_mechanism.cdxml",
                        "04_stoich.cdxml",
                    ],
                )

    def test_dry_run_strict_zero_disk_writes_and_non_empty_reports(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                before_snap = _snapshot_tree_bytes(root)

                ir_dry = ManuscriptAuditIR(
                    folder=str(root),
                    style="Wiley",
                    recursive=True,
                    dry_run=True,
                    fix=True,
                    export_csv=True,
                    deduplicate=True,
                )
                report = audit_manuscript_folder(ir_dry)

                after_snap = _snapshot_tree_bytes(root)
                self.assertEqual(set(after_snap.keys()), set(before_snap.keys()))
                self.assertFalse((root / "backups" / "audit_").exists())
                for rel, orig_bytes in before_snap.items():
                    self.assertEqual(after_snap[rel], orig_bytes, f"dry_run modified {rel}")

                self.assertTrue(report.dry_run)
                self.assertEqual(report.backup_dir, "")
                self.assertEqual(report.si_markdown_path, "")
                self.assertEqual(report.si_csv_path, "")
                self.assertEqual(report.audit_report_path, "")
                self.assertEqual(report.files_scanned, 7)
                self.assertEqual(report.files_corrupted, 1)
                self.assertTrue(report.si_markdown.strip())
                self.assertTrue(report.audit_report_markdown.strip())
                self.assertIn("7", report.audit_report_markdown)
                self.assertIn("C9H8O4", report.si_markdown.replace("_{", "").replace("}", ""))

    def test_live_audit_backup_integrity_outputs_and_mixed_defect_handling(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                before_snap = _snapshot_tree_bytes(root)

                ir_live = ManuscriptAuditIR(
                    folder=str(root),
                    style="Wiley",
                    recursive=True,
                    dry_run=False,
                    fix=True,
                    export_csv=True,
                    deduplicate=True,
                )
                report = audit_manuscript_folder(ir_live)

                self.assertFalse(report.dry_run)
                self.assertTrue(report.backup_dir)
                backup_root = pathlib.Path(report.backup_dir)
                self.assertTrue(backup_root.exists() and backup_root.is_dir())
                self.assertEqual(backup_root.parent, (root / "backups").resolve())
                self.assertTrue(backup_root.name.startswith("audit_"))

                by_rel = {fr.rel_path: fr for fr in report.file_results}
                modified_files = [fr for fr in report.file_results if fr.status == "modified"]
                self.assertGreaterEqual(len(modified_files), 5)
                for fr in modified_files:
                    self.assertTrue(fr.backup_path)
                    bpath = pathlib.Path(fr.backup_path)
                    self.assertTrue(bpath.exists(), f"missing backup for {fr.rel_path}")
                    self.assertEqual(bpath.relative_to(backup_root).as_posix(), fr.rel_path)
                    self.assertEqual(bpath.read_bytes(), before_snap[fr.rel_path], f"backup mismatch: {fr.rel_path}")

                # 产物真实落盘且 CSV 可被标准库 csv.reader 正确解析
                for p_attr in (report.si_markdown_path, report.si_csv_path, report.audit_report_path):
                    self.assertTrue(p_attr and pathlib.Path(p_attr).exists(), f"missing output file: {p_attr}")
                md_text = pathlib.Path(report.si_markdown_path).read_text(encoding="utf-8")
                rpt_text = pathlib.Path(report.audit_report_path).read_text(encoding="utf-8")
                self.assertIn("Canonical Isomeric SMILES", md_text)
                self.assertIn("07_corrupted.cdxml", rpt_text)

                with pathlib.Path(report.si_csv_path).open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                self.assertGreaterEqual(len(rows), 2)
                self.assertEqual(rows[0][0], "Index")
                self.assertIn("Canonical Isomeric SMILES", rows[0])

                # 07_corrupted 容错
                fr_bad = by_rel["sub/07_corrupted.cdxml"]
                self.assertEqual(fr_bad.status, "corrupted")
                self.assertTrue(fr_bad.error_message)

                # 05_fixable_defects 修复前后收敛
                fr_fix = by_rel["sub/05_fixable_defects.cdxml"]
                self.assertGreater(fr_fix.fixed_count, 0)
                self.assertLess(fr_fix.errors_after + fr_fix.warnings_after, fr_fix.errors_before + fr_fix.warnings_before)

                # 06_unfixable_and_rgroup 保留五价碳 Error 并跳过 R 基团
                fr_unfix = by_rel["sub/06_unfixable_and_rgroup.cdxml"]
                self.assertGreaterEqual(fr_unfix.errors_after, 1)
                self.assertTrue(any(iss.get("rule") == "valence" for iss in fr_unfix.remaining_issues))
                self.assertGreaterEqual(fr_unfix.skipped_count, 1)


class TestDedupStereoAndPostAuditQuality(unittest.TestCase):
    """5-6. 跨文件 Canonical Isomeric SMILES 去重、手性保真与终审后质量门禁。"""

    def test_cross_file_dedup_and_keep_all_occurrences(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)

                rep_dedup = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, fix=True, deduplicate=True)
                )
                aspirin_smi = "CC(=O)Oc1ccccc1C(=O)O"
                asp_matches = [c for c in rep_dedup.compounds if c.smiles == aspirin_smi]
                self.assertEqual(len(asp_matches), 1)
                asp = asp_matches[0]
                self.assertIn("01_reaction.cdxml", asp.sources)
                self.assertIn("sub/05_fixable_defects.cdxml", asp.sources)
                self.assertGreaterEqual(asp.occurrence_count, 2)
                self.assertTrue(any(dc.smiles == aspirin_smi for dc in rep_dedup.duplicate_compounds))

                rep_nodedup = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, fix=True, deduplicate=False)
                )
                self.assertEqual(len(rep_nodedup.compounds), rep_nodedup.total_occurrences)
                asp_all = [c for c in rep_nodedup.compounds if c.smiles == aspirin_smi]
                self.assertGreaterEqual(len(asp_all), 2)

    def test_chiral_enantiomers_not_merged_by_deduplication(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                m_r = depict("C[C@@H](O)c1ccccc1", "(R)-1-phenylethanol").mol2d
                m_s = depict("C[C@H](O)c1ccccc1", "(S)-1-phenylethanol").mol2d
                xml_r, _ = build_cdxml([m_r], style="ACS 1996")
                xml_s, _ = build_cdxml([m_s], style="ACS 1996")
                (root / "01_r.cdxml").write_text(xml_r, encoding="utf-8")
                (root / "02_s.cdxml").write_text(xml_s, encoding="utf-8")
                (root / "03_r_dup.cdxml").write_text(xml_r, encoding="utf-8")

                rep = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, deduplicate=True)
                )
                smiles_set = {c.smiles for c in rep.compounds}
                self.assertEqual(len(rep.compounds), 2)
                self.assertEqual(smiles_set, {"C[C@@H](O)c1ccccc1", "C[C@H](O)c1ccccc1"})
                by_smi = {c.smiles: c for c in rep.compounds}
                self.assertEqual(by_smi["C[C@@H](O)c1ccccc1"].occurrence_count, 2)
                self.assertEqual(by_smi["C[C@@H](O)c1ccccc1"].sources, ["01_r.cdxml", "03_r_dup.cdxml"])
                self.assertEqual(by_smi["C[C@H](O)c1ccccc1"].occurrence_count, 1)

    def test_post_audit_quality_gates_on_normal_files(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        recursive=True,
                        dry_run=False,
                        fix=True,
                    )
                )
                for rel in (
                    "01_reaction.cdxml",
                    "02_scope.cdxml",
                    "03_mechanism.cdxml",
                    "04_stoich.cdxml",
                    "sub/05_fixable_defects.cdxml",
                ):
                    with self.subTest(file=rel):
                        xml = (root / rel).read_text(encoding="utf-8")
                        _assert_post_audit_quality(self, xml, style_name="Wiley", ctx=rel)


class TestHeadlessZeroComUndoZeroPollutionAndConfidential(unittest.TestCase):
    """7. 纯无头零 COM、Undo/Redo 栈零污染与 confidential_mode=True 离线执行。"""

    def test_runner_headless_zero_com_and_no_snapshot(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                plan = {
                    "action": "annotate_properties",
                    "annotate_properties": {
                        "mode": "manuscript_audit",
                        "folder": str(root),
                        "style": "ACS 1996",
                        "dry_run": True,
                    },
                }
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=_forbid_com_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                )
                res = runner.run("预审论文文件夹", "")
                self.assertTrue(res.ok, res.summary)
                self.assertEqual(res.mode, "headless")
                self.assertIsNone(runner.last_snapshot)
                self.assertEqual(res.report.kind, "manuscript_audit")
                self.assertTrue(res.report.meta["markdown_table"])

    def test_panel_controller_undo_redo_zero_pollution_and_si_sync(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                plan = {
                    "action": "annotate_properties",
                    "annotate_properties": {
                        "mode": "manuscript_audit",
                        "folder": str(root),
                        "style": "Wiley",
                        "dry_run": True,
                    },
                }
                ctrl = PanelController(
                    FakeView(),
                    {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "confidential_mode": True, "out_dir": td},
                    runner_factory=lambda cfg, emit: Runner(
                        cfg,
                        emit=emit,
                        port_factory=_forbid_com_port,
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                u1 = UndoEntry(runner=object(), snapshot="snap1", label="step1", action="draw")
                u2 = UndoEntry(runner=object(), snapshot="snap2", label="step2", action="draw")
                u3 = UndoEntry(runner=object(), snapshot="snap3", label="step3", action="style")
                r1 = UndoEntry(runner=object(), snapshot="redo1", label="redo1", action="draw")
                ctrl.undo_stack = [u1, u2, u3]
                ctrl.redo_stack = [r1]

                ctrl.submit("批量终审论文文件夹")
                ctrl.pump()

                self.assertIsNotNone(ctrl.last_result)
                self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
                self.assertEqual(ctrl.undo_stack, [u1, u2, u3])
                self.assertEqual(ctrl.redo_stack, [r1])
                self.assertTrue(ctrl.last_markdown_table)
                self.assertIn("Canonical Isomeric SMILES", ctrl.last_markdown_table)

    def test_confidential_mode_offline_zero_outbound_and_iupac_warning(self):
        with confidential_scope(True), test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard() as sock_guard:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                ir = ManuscriptAuditIR(
                    folder=str(root),
                    style="ACS 1996",
                    dry_run=True,
                    fields=["formula", "mw", "exact_mass", "hrms", "iupac"],
                )
                report = audit_manuscript_folder(ir)
                self.assertEqual(sock_guard.blocked_attempts, [])
                self.assertTrue(report.si_markdown)
                self.assertTrue(report.audit_report_markdown)
                self.assertTrue(
                    any("保密离线模式" in w or "IUPAC" in w for w in report.warnings),
                    report.warnings,
                )


class TestIssue021DefectRegressions(unittest.TestCase):
    """ISSUE-021 复验精修回归断言：DEFECT-03（机理符号误拾取）与 DEFECT-04（Wiley 右缘折行）。"""

    def test_mechanism_audit_si_table_never_picks_operator_or_delta_as_compound_name(self):
        from chemchat.driver.port import NotAvailable

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                base = pathlib.Path(td)
                gen_dir = base / "gen"
                root = base / "manuscript"
                gen_dir.mkdir(parents=True, exist_ok=True)
                root.mkdir(parents=True, exist_ok=True)

                def _offline_file_mode_port():
                    raise NotAvailable("offline file-mode generation")

                sn2_plan = {
                    "action": "draw_mechanism",
                    "template": "sn2",
                    "substituents": {"Nu": "HO-", "R": "CH3", "LG": "Br"},
                    "style": "ACS 1996",
                }
                runner = Runner(
                    {"out_dir": str(gen_dir), "confidential_mode": True, "use_pubchem": False},
                    port_factory=_offline_file_mode_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(sn2_plan)},
                )
                gen_res = runner.run("绘制 SN2 机理", "")
                self.assertTrue(gen_res.ok and gen_res.file, gen_res.summary)
                sn2_xml = pathlib.Path(gen_res.file).read_text(encoding="utf-8")
                self.assertIn("δ", sn2_xml)
                self.assertIn(">+<", sn2_xml)
                (root / "04_sn2_mechanism.cdxml").write_text(sn2_xml, encoding="utf-8")

                rep = audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        dry_run=False,
                        fix=True,
                        deduplicate=True,
                    )
                )
                forbidden_names = {"+", "-", "\u2212", "δ+", "δ-", "δ\u2212", "δ⁺", "δ⁻", "‡", "⊕", "⊖", "•"}
                self.assertGreaterEqual(len(rep.compounds), 4)
                for comp in rep.compounds:
                    self.assertNotIn(comp.name.strip(), forbidden_names, f"误拾取机理符号为化合物名: {comp}")
                for line in rep.si_markdown.splitlines():
                    if not line.startswith("|") or line.startswith("| 序号") or line.startswith("| ---"):
                        continue
                    cols = [c.strip() for c in line.strip("|").split("|")]
                    if len(cols) >= 2:
                        self.assertNotIn(cols[1], forbidden_names, f"SI 总表含非法化合物名: {line}")

    def test_suzuki_reaction_wiley_audit_product_caption_no_page_wrap(self):
        from chemchat.style_apply import _measured_text_rect, parse_floats
        from chemchat.styles import get_style

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                scheme = ReactionPathwayScheme(
                    steps=[
                        ReactionStepSpec(
                            [
                                _u("O=Cc1ccc(Br)cc1", "4-Bromobenzaldehyde"),
                                _u("OB(O)c1ccccc1", "Phenylboronic acid"),
                            ],
                            [_u("O=Cc1ccc(-c2ccccc2)cc1", "4-Phenylbenzaldehyde")],
                            reagents_above=["Pd(PPh3)4 (5 mol%)", "K2CO3 (2.0 equiv)"],
                            conditions_below=["Dioxane/H2O (4:1), 80 °C, 12 h"],
                            yield_text="94%",
                        )
                    ]
                )
                _, acs_xml, _ = plan_reaction_layout(scheme, page_w=540.0, style="ACS 1996")
                target = root / "01_suzuki_reaction.cdxml"
                target.write_text(acs_xml, encoding="utf-8")

                audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        dry_run=False,
                        fix=True,
                    )
                )
                wiley_xml = target.read_text(encoding="utf-8")
                _assert_post_audit_quality(self, wiley_xml, style_name="Wiley", ctx="01_suzuki_wiley")

                _, body = extract_xml_header(wiley_xml)
                wroot = ET.fromstring(body)
                fmap = {str(f.get("id")): str(f.get("name")) for f in wroot.findall("./fonttable/font")}
                wpreset = get_style("Wiley")
                p_cap = next(
                    t for t in wroot.iter("t") if "".join(t.itertext()).strip() == "4-Phenylbenzaldehyde"
                )
                ww_raw = p_cap.get("WordWrapWidth")
                self.assertIsNotNone(ww_raw)
                ww = float(ww_raw)
                tp = parse_floats(p_cap.get("p"), 2)
                self.assertIsNotNone(tp)
                p_rect = _measured_text_rect(p_cap, fmap, wpreset.caption_font, wpreset.caption_size)
                self.assertIsNotNone(p_rect)

                # 硬断言：保留足够 WordWrapWidth 防孤立折行，且右缘与 wrap 盒均不触发单页裁切折行
                self.assertGreaterEqual(ww, p_rect.width + 15.0)
                self.assertLessEqual(tp[0] + 0.5 * ww, 540.0)
                self.assertLessEqual(p_rect.right, 523.2)


if __name__ == "__main__":
    unittest.main()

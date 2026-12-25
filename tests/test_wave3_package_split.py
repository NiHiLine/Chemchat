"""Wave 3 W3.3: 五大子包拆包回归、薄 Facade 重导出、循环依赖与单文件 <= 1200 LOC 硬门禁。"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHEMCHAT_DIR = REPO_ROOT / "chemchat"
SPLIT_PACKAGES = ("agent", "ir", "runner", "cycle", "mechanism")
MAX_LINES_PER_FILE = 1200


class TestWave3PackageSplit(unittest.TestCase):
    def test_split_packages_exist_and_monoliths_removed(self):
        for pkg in SPLIT_PACKAGES:
            pkg_dir = CHEMCHAT_DIR / pkg
            self.assertTrue(pkg_dir.is_dir(), f"缺少拆包目录: {pkg_dir}")
            self.assertTrue((pkg_dir / "__init__.py").is_file(), f"缺少 __init__.py: {pkg_dir}")
            monolith = CHEMCHAT_DIR / f"{pkg}.py"
            self.assertFalse(monolith.exists(), f"旧单体文件不应再存在: {monolith}")

    def test_every_split_file_within_1200_lines(self):
        checked = 0
        for pkg in SPLIT_PACKAGES:
            pkg_dir = CHEMCHAT_DIR / pkg
            for py_file in sorted(pkg_dir.rglob("*.py")):
                lines = py_file.read_text(encoding="utf-8").splitlines()
                checked += 1
                self.assertLessEqual(
                    len(lines),
                    MAX_LINES_PER_FILE,
                    f"{py_file.relative_to(REPO_ROOT)} 共 {len(lines)} 行，超过 {MAX_LINES_PER_FILE} 行红线",
                )
        self.assertGreaterEqual(checked, 30)

    def test_all_submodules_importable_without_circular_errors(self):
        imported = []
        for pkg in SPLIT_PACKAGES:
            pkg_dir = CHEMCHAT_DIR / pkg
            for py_file in sorted(pkg_dir.rglob("*.py")):
                rel = py_file.relative_to(REPO_ROOT).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                mod_name = ".".join(parts)
                mod = importlib.import_module(mod_name)
                self.assertIsNotNone(mod)
                imported.append(mod_name)
        self.assertGreaterEqual(len(imported), 30)

    def test_mechanism_charges_ts_does_not_reverse_import_agent(self):
        charges_ts_path = CHEMCHAT_DIR / "mechanism" / "charges_ts.py"
        tree = ast.parse(charges_ts_path.read_text(encoding="utf-8"), filename=str(charges_ts_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("agent", alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn("agent", mod.split("."))

        # 在全新隔离进程中仅导入 chemchat.mechanism.charges_ts，确保不会间接拉起 chemchat.agent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, chemchat.mechanism.charges_ts; "
                "assert 'chemchat.agent' not in sys.modules, 'chemchat.agent unexpectedly imported'",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_agent_facade_reexports(self):
        import chemchat.agent as agent

        public_syms = [
            "API_URL",
            "DEFAULT_MODEL",
            "LLMError",
            "LOCAL_SYSTEM",
            "SYSTEM",
            "TOOLS",
            "chat",
            "compounds_from_plan",
            "extract_tool_calls_from_text",
            "normalize_tool_args",
            "options_from_plan",
            "plan",
            "resolve_api_url",
            "run_tool",
            "strip_markdown",
            "strip_think_blocks",
        ]
        for sym in set(public_syms) | set(getattr(agent, "__all__", [])):
            self.assertTrue(hasattr(agent, sym), f"chemchat.agent 缺少公开符号 {sym}")

        private_syms = [
            "_tools_openai",
            "_find_tool_validation_errors",
            "_find_mechanism_curved_arrow_errors",
            "_find_mechanism_integrity_errors",
            "_find_unrescuable_invalid_smiles",
        ]
        for sym in private_syms:
            self.assertTrue(hasattr(agent, sym), f"chemchat.agent 缺少私有兼容符号 {sym}")

    def test_cycle_facade_reexports(self):
        import chemchat.cycle as cycle

        public_syms = [
            "MARGIN",
            "MECH_TAG_NAME",
            "CatalyticCycleScheme",
            "CycleBranchSpec",
            "CycleBridgeSpec",
            "CycleEdgeSpec",
            "CycleLayoutResult",
            "CycleNodeSpec",
            "CycleSubLoopSpec",
            "OffCycleBranchSpec",
            "cycle_drawn_units",
            "plan_catalytic_cycle",
            "text_width",
        ]
        for sym in public_syms:
            self.assertTrue(hasattr(cycle, sym), f"chemchat.cycle 缺少公开符号 {sym}")

        private_syms = [
            "_text_rect",
            "_cycle_rich_runs",
            "_rect_clears_polylines",
            "_segment_clears_polylines",
            "_canonical_coupling_label",
            "_clean_cycle_meta_label",
            "_normalize_dual_bridges_for_layout",
            "_wrap_complex_node_text",
        ]
        for sym in private_syms:
            self.assertTrue(hasattr(cycle, sym), f"chemchat.cycle 缺少私有兼容符号 {sym}")

    def test_mechanism_facade_reexports(self):
        import chemchat.mechanism as mech

        public_syms = [
            "MARGIN",
            "MECH_TAG_NAME",
            "MechAnnotationSpec",
            "MechArrowSpec",
            "MechCurvedArrowEndpoint",
            "MechCurvedArrowSpec",
            "MechStageSpec",
            "MechanismLayoutResult",
            "MechanismScheme",
            "align_resonance_units",
            "mechanism_drawn_units",
            "plan_mechanism_layout",
            "snap_origin_y_away_from_page_break",
        ]
        for sym in public_syms:
            self.assertTrue(hasattr(mech, sym), f"chemchat.mechanism 缺少公开符号 {sym}")

        private_syms = [
            "_parse_arrow_charge_delta",
            "_parse_bracket_charge_int",
            "_atom_label_box",
            "_boxes_overlap",
            "_symbol_box",
            "_dist_to_rect",
            "_assign_columns",
            "_assign_lanes",
            "_explicit_carbon_labels",
            "_arc_bbox",
            "_build_circular_arc",
            "_StageScene",
            "_MechDocumentScene",
        ]
        for sym in private_syms:
            self.assertTrue(hasattr(mech, sym), f"chemchat.mechanism 缺少私有兼容符号 {sym}")

    def test_ir_facade_reexports(self):
        import chemchat.ir as ir

        ir_classes = [
            "IRValidationError",
            "SpeciesIR",
            "ReactionStepIR",
            "ReactionPathwayIR",
            "CatalyticCycleIR",
            "CycleNodeIR",
            "CycleEdgeIR",
            "CycleBranchIR",
            "OffCycleBranchIR",
            "CycleSubLoopIR",
            "CycleBridgeIR",
            "MechanismIR",
            "MechStageIR",
            "MechArrowIR",
            "CurvedArrowIR",
            "CurvedArrowEndpointIR",
            "MechAnnotationIR",
            "PartialBondIR",
            "StyleFormatIR",
            "SubstrateScopeIR",
            "LinterIR",
            "PropertiesIR",
            "ExportIR",
            "ImportIR",
            "EditCanvasIR",
            "PatchOperationIR",
            "HistoryControlIR",
        ]
        from_plan_fns = [
            "pathway_from_plan",
            "cycle_from_plan",
            "mechanism_from_plan",
            "style_format_from_plan",
            "scope_from_plan",
            "lint_from_plan",
            "properties_from_plan",
            "export_from_plan",
            "import_from_plan",
            "edit_canvas_from_plan",
            "history_control_from_plan",
        ]
        for sym in ir_classes + from_plan_fns:
            self.assertTrue(hasattr(ir, sym), f"chemchat.ir 缺少符号 {sym}")

    def test_runner_facade_reexports_and_core_methods(self):
        import chemchat.runner as runner_pkg
        from chemchat.runner import RunResult, Runner, default_out_dir

        self.assertIsNotNone(RunResult)
        self.assertIsNotNone(Runner)
        self.assertTrue(callable(default_out_dir))
        self.assertEqual(set(runner_pkg.__all__), {"RunResult", "Runner", "default_out_dir"})

        core_methods = [
            "run",
            "undo",
            "restore",
            "export_snapshot",
            "get_selection_context",
            "_draw_compounds",
            "_draw_live",
            "_draw_file",
            "_run_reaction",
            "_run_cycle",
            "_run_mechanism",
            "_run_scope",
            "_run_lint",
            "_run_properties",
            "_run_export",
            "_run_import",
            "_run_edit_canvas",
            "_run_format_style",
        ]
        for meth in core_methods:
            self.assertTrue(callable(getattr(Runner, meth, None)), f"Runner 缺少核心方法 {meth}")


if __name__ == "__main__":
    unittest.main()

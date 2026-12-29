"""Offline tool-routing, alias-normalization, pre-commit guard, and IR validation evaluator.

Runs 100% offline with zero network calls (enforced via ``confidential=True`` and
mocked ``chat_fn``). Usable both programmatically (``run_eval()`` returning
``(passed, total, failures)``) and from the CLI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "routing_eval_cases.json"


def _make_native_response(tool_name: str, arguments: dict[str, Any], call_id: str = "eval_call_1") -> dict:
    return {
        "choices": [{
            "message": {
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }],
            }
        }]
    }


def _make_text_response(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


def _eval_tool_exec(case: dict[str, Any]) -> str | None:
    from chemchat import agent

    out = agent.run_tool(case["tool"], case["args"], use_pubchem=False)
    exp = case.get("expect") or {}
    if exp.get("has_error"):
        if "error" not in out:
            return f"expected error, got {out!r}"
        return None
    if "error" in out:
        return f"unexpected error: {out['error']}"
    for k in exp.get("has_keys", []):
        if k not in out:
            return f"missing key {k!r} in {out!r}"
    if "valid" in exp and out.get("valid") != exp["valid"]:
        return f"expected valid={exp['valid']}, got {out.get('valid')!r}"
    if "formula" in exp and out.get("formula") != exp["formula"]:
        return f"expected formula={exp['formula']!r}, got {out.get('formula')!r}"
    if "source_prefix" in exp and not str(out.get("source") or "").startswith(exp["source_prefix"]):
        return f"expected source prefix {exp['source_prefix']!r}, got {out.get('source')!r}"
    return None


def _eval_routing_and_ir(case: dict[str, Any]) -> str | None:
    from chemchat import agent
    from chemchat.ir import (
        cycle_from_plan,
        edit_canvas_from_plan,
        energy_profile_from_plan,
        export_from_plan,
        history_control_from_plan,
        import_from_plan,
        lint_from_plan,
        mechanism_from_plan,
        pathway_from_plan,
        properties_from_plan,
        scope_from_plan,
        style_format_from_plan,
    )

    if "text_response" in case:
        seq = [_make_text_response(case["text_response"])]
    else:
        tc = case["tool_call"]
        seq = [_make_native_response(tc["name"], tc["arguments"])]

    res = agent.plan(
        case["request"],
        api_key="",
        api_base="http://127.0.0.1:11434/v1",
        confidential=True,
        chat_fn=lambda msgs, k, m, tls: seq.pop(0),
    )
    plan = res.get("plan")
    if not isinstance(plan, dict):
        return f"expected non-empty plan dict, got {res!r}"

    exp = case.get("expect") or {}
    if "action" in exp and plan.get("action") != exp["action"]:
        return f"expected action={exp['action']!r}, got {plan.get('action')!r}"
    if "compounds_count" in exp and len(plan.get("compounds") or []) != exp["compounds_count"]:
        return f"expected {exp['compounds_count']} compounds, got {plan.get('compounds')!r}"
    if exp.get("no_preset") and plan.get("preset"):
        return f"expected preset stripped, got {plan.get('preset')!r}"
    if "preset" in exp and plan.get("preset") != exp["preset"]:
        return f"expected preset={exp['preset']!r}, got {plan.get('preset')!r}"

    ir_kind = exp.get("ir_kind")
    if ir_kind == "pathway":
        ir = pathway_from_plan(plan)
        if ir is None:
            return "pathway_from_plan returned None"
        ir.validate()
        if "step_count" in exp and len(ir.steps) != exp["step_count"]:
            return f"expected {exp['step_count']} steps, got {len(ir.steps)}"
        if "style" in exp and plan.get("style") != exp["style"]:
            return f"expected style={exp['style']!r}, got {plan.get('style')!r}"
    elif ir_kind == "format_style":
        ir = style_format_from_plan(plan)
        if ir is None:
            return "style_format_from_plan returned None"
        if "style" in exp and ir.style != exp["style"]:
            return f"expected style={exp['style']!r}, got {ir.style!r}"
        if "scope" in exp and ir.scope != exp["scope"]:
            return f"expected scope={exp['scope']!r}, got {ir.scope!r}"
    elif ir_kind == "generate_scope":
        ir = scope_from_plan(plan)
        if ir is None:
            return "scope_from_plan returned None"
        if "substituent_count" in exp and len(ir.substituents) != exp["substituent_count"]:
            return f"expected {exp['substituent_count']} substituents, got {ir.substituents!r}"
        if "columns" in exp and ir.columns != exp["columns"]:
            return f"expected columns={exp['columns']!r}, got {ir.columns!r}"
    elif ir_kind == "lint_chemistry":
        ir = lint_from_plan(plan)
        if ir is None:
            return "lint_from_plan returned None"
        if "fix" in exp and ir.fix != exp["fix"]:
            return f"expected fix={exp['fix']!r}, got {ir.fix!r}"
        if "rules" in exp and ir.rules != exp["rules"]:
            return f"expected rules={exp['rules']!r}, got {ir.rules!r}"
    elif ir_kind == "annotate_properties":
        ir = properties_from_plan(plan)
        if ir is None:
            return "properties_from_plan returned None"
        if "mode" in exp and ir.mode != exp["mode"]:
            return f"expected mode={exp['mode']!r}, got {ir.mode!r}"
        if "fields" in exp and ir.fields != exp["fields"]:
            return f"expected fields={exp['fields']!r}, got {ir.fields!r}"
        if "adducts" in exp and ir.adducts != exp["adducts"]:
            return f"expected adducts={exp['adducts']!r}, got {ir.adducts!r}"
        if "annotate" in exp and ir.annotate != exp["annotate"]:
            return f"expected annotate={exp['annotate']!r}, got {ir.annotate!r}"
        if "table_format" in exp and ir.table_format != exp["table_format"]:
            return f"expected table_format={exp['table_format']!r}, got {ir.table_format!r}"
        if "scope" in exp and ir.scope != exp["scope"]:
            return f"expected scope={exp['scope']!r}, got {ir.scope!r}"
        st_ir = ir.stoichiometry
        if "scale_mmol" in exp:
            if st_ir is None or st_ir.scale_mmol is None or abs(st_ir.scale_mmol - float(exp["scale_mmol"])) > 1e-6:
                return f"expected scale_mmol={exp['scale_mmol']!r}, got {getattr(st_ir, 'scale_mmol', None)!r}"
        if "scale_mg" in exp:
            if st_ir is None or st_ir.scale_mg is None or abs(st_ir.scale_mg - float(exp["scale_mg"])) > 1e-6:
                return f"expected scale_mg={exp['scale_mg']!r}, got {getattr(st_ir, 'scale_mg', None)!r}"
        if "items_count" in exp:
            if st_ir is None or len(st_ir.items) != exp["items_count"]:
                return f"expected items_count={exp['items_count']!r}, got {len(st_ir.items) if st_ir else None!r}"
        if "expected_yield_pct" in exp:
            if (
                st_ir is None
                or st_ir.expected_yield_pct is None
                or abs(st_ir.expected_yield_pct - float(exp["expected_yield_pct"])) > 1e-6
            ):
                return f"expected expected_yield_pct={exp['expected_yield_pct']!r}, got {getattr(st_ir, 'expected_yield_pct', None)!r}"
        if "revision_of" in exp:
            if st_ir is None or st_ir.revision_of != exp["revision_of"]:
                return f"expected revision_of={exp['revision_of']!r}, got {getattr(st_ir, 'revision_of', None)!r}"
        if "style" in exp:
            if st_ir is None or st_ir.style != exp["style"]:
                return f"expected style={exp['style']!r}, got {getattr(st_ir, 'style', None)!r}"
    elif ir_kind == "import_structures":
        ir = import_from_plan(plan)
        if ir is None:
            return "import_from_plan returned None"
        if "source" in exp and ir.source != exp["source"]:
            return f"expected source={exp['source']!r}, got {ir.source!r}"
        if "expect_kind" in exp and ir.kind != exp["expect_kind"]:
            return f"expected kind={exp['expect_kind']!r}, got {ir.kind!r}"
        if "expect_draw_scheme" in exp and ir.draw_scheme != exp["expect_draw_scheme"]:
            return f"expected draw_scheme={exp['expect_draw_scheme']!r}, got {ir.draw_scheme!r}"
        if "expect_extract_si" in exp and ir.extract_si != exp["expect_extract_si"]:
            return f"expected extract_si={exp['expect_extract_si']!r}, got {ir.extract_si!r}"
        if "step_count" in exp and len(ir.reaction_steps) != exp["step_count"]:
            return f"expected {exp['step_count']} reaction_steps, got {len(ir.reaction_steps)}"
        if "si_count" in exp and len(ir.si_entries) != exp["si_count"]:
            return f"expected {exp['si_count']} si_entries, got {len(ir.si_entries)}"
        if "style" in exp and ir.style != exp["style"]:
            return f"expected style={exp['style']!r}, got {ir.style!r}"
        if "table_format" in exp and ir.table_format != exp["table_format"]:
            return f"expected table_format={exp['table_format']!r}, got {ir.table_format!r}"
        if "locale" in exp and ir.locale != exp["locale"]:
            return f"expected locale={exp['locale']!r}, got {ir.locale!r}"
    elif ir_kind == "export_structures":
        ir = export_from_plan(plan)
        if ir is None:
            return "export_from_plan returned None"
        if "formats" in exp and ir.formats != exp["formats"]:
            return f"expected formats={exp['formats']!r}, got {ir.formats!r}"
        if "force_field" in exp and ir.force_field != exp["force_field"]:
            return f"expected force_field={exp['force_field']!r}, got {ir.force_field!r}"
    elif ir_kind == "draw_catalytic_cycle":
        ir = cycle_from_plan(plan)
        if ir is None:
            return "cycle_from_plan returned None"
        if "node_count" in exp and len(ir.nodes) != exp["node_count"]:
            return f"expected {exp['node_count']} nodes, got {len(ir.nodes)}"
        if "is_dual" in exp and ir.is_dual != exp["is_dual"]:
            return f"expected is_dual={exp['is_dual']}, got {ir.is_dual}"
    elif ir_kind == "draw_mechanism":
        ir = mechanism_from_plan(plan)
        if ir is None:
            return "mechanism_from_plan returned None"
        if "stage_count" in exp and len(ir.stages) != exp["stage_count"]:
            return f"expected {exp['stage_count']} stages, got {len(ir.stages)}"
    elif ir_kind == "edit_canvas":
        ir = edit_canvas_from_plan(plan)
        if ir is None:
            return "edit_canvas_from_plan returned None"
        if "op_count" in exp and len(ir.operations) != exp["op_count"]:
            return f"expected {exp['op_count']} ops, got {len(ir.operations)}"
        if "first_target_id" in exp and ir.operations[0].target_id != exp["first_target_id"]:
            return f"expected target_id={exp['first_target_id']!r}, got {ir.operations[0].target_id!r}"
    elif ir_kind == "history_control":
        ir = history_control_from_plan(plan)
        if ir is None:
            return "history_control_from_plan returned None"
        if "steps" in exp and ir.steps != exp["steps"]:
            return f"expected steps={exp['steps']!r}, got {ir.steps!r}"
    elif ir_kind == "energy_profile":
        ir = energy_profile_from_plan(plan)
        if ir is None:
            return "energy_profile_from_plan returned None"
        if "paths_count" in exp and len(ir.paths) != exp["paths_count"]:
            return f"expected {exp['paths_count']} paths, got {len(ir.paths)}"
        if "states_count" in exp and ir.total_states != exp["states_count"]:
            return f"expected {exp['states_count']} states, got {ir.total_states}"
        if "unit" in exp and ir.unit != exp["unit"]:
            return f"expected unit={exp['unit']!r}, got {ir.unit!r}"
        if "show_barriers" in exp and ir.show_barriers != exp["show_barriers"]:
            return f"expected show_barriers={exp['show_barriers']!r}, got {ir.show_barriers!r}"
        if "min_ts_count" in exp:
            ts_count = sum(1 for p in ir.paths for st in p.states if st.kind == "ts")
            if ts_count < exp["min_ts_count"]:
                return f"expected >= {exp['min_ts_count']} TS states, got {ts_count}"
        if "revision_of" in exp and ir.revision_of != exp["revision_of"]:
            return f"expected revision_of={exp['revision_of']!r}, got {ir.revision_of!r}"
        if "color_paths" in exp and ir.color_paths != exp["color_paths"]:
            return f"expected color_paths={exp['color_paths']!r}, got {ir.color_paths!r}"
    return None


def _eval_text_extraction(case: dict[str, Any]) -> str | None:
    from chemchat import agent

    allowed = {t["name"] for t in agent.TOOLS}
    calls, rem = agent.extract_tool_calls_from_text(case["text"], allowed_tools=allowed)
    exp = case.get("expect") or {}
    if len(calls) != exp.get("call_count", 0):
        return f"expected {exp.get('call_count')} calls, got {len(calls)}: {calls!r}"
    if "first_tool" in exp and (not calls or calls[0]["function"]["name"] != exp["first_tool"]):
        return f"expected first_tool={exp['first_tool']!r}, got {calls!r}"
    if "remaining_contains" in exp and exp["remaining_contains"] not in rem:
        return f"expected {exp['remaining_contains']!r} in remaining text {rem!r}"
    return None


def _eval_guard(case: dict[str, Any]) -> str | None:
    from chemchat import agent

    errs = agent._find_tool_validation_errors(case["tool"], case["args"])
    exp = case.get("expect") or {}
    if exp.get("must_reject"):
        if not errs:
            return f"expected validation error for {case['tool']}, got []"
        needle = exp.get("error_contains")
        if needle and not any(needle in e for e in errs):
            return f"expected error containing {needle!r}, got {errs!r}"
    else:
        if errs:
            return f"expected zero validation errors for {case['tool']}, got {errs!r}"
    return None


def _eval_self_repair(case: dict[str, Any]) -> str | None:
    from chemchat import agent

    tool = case["tool"]
    seq = [
        _make_native_response(tool, case["bad_args"], call_id="c1"),
        _make_native_response(tool, case["good_args"], call_id="c2"),
    ]
    seen: list[list[dict]] = []
    res = agent.plan(
        case["request"],
        api_key="",
        api_base="http://127.0.0.1:11434/v1",
        confidential=True,
        chat_fn=lambda msgs, k, m, tls: (seen.append(list(msgs)), seq.pop(0))[1],
    )
    exp = case.get("expect") or {}
    if len(seen) != exp.get("rounds", 2):
        return f"expected {exp.get('rounds', 2)} rounds, got {len(seen)}"
    if "error" not in seen[1][-1]["content"]:
        return f"expected guard error feedback in round 2 message, got {seen[1][-1]!r}"
    plan = res.get("plan") or {}
    if "action" in exp and plan.get("action") != exp["action"]:
        return f"expected action={exp['action']!r}, got {plan.get('action')!r}"
    return None


def run_eval(cases_path: str | Path | None = None) -> tuple[int, int, list[str]]:
    """Run all offline routing evaluation cases. Returns ``(passed, total, failures)``."""
    from chemchat.config import confidential_scope

    path = Path(cases_path) if cases_path is not None else DEFAULT_CASES_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = list(data.get("cases") or [])

    passed = 0
    failures: list[str] = []

    with confidential_scope(True):
        for case in cases:
            cid = str(case.get("id") or "unnamed")
            cat = str(case.get("category") or "")
            try:
                if cat == "tool_exec":
                    err = _eval_tool_exec(case)
                elif cat == "routing_and_ir":
                    err = _eval_routing_and_ir(case)
                elif cat == "text_extraction":
                    err = _eval_text_extraction(case)
                elif cat in ("guard_reject", "guard_pass"):
                    err = _eval_guard(case)
                elif cat == "self_repair":
                    err = _eval_self_repair(case)
                else:
                    err = f"unknown category {cat!r}"
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"

            if err is None:
                passed += 1
            else:
                failures.append(f"{cid} ({cat}): {err}")

    return passed, len(cases), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemChat offline tool-routing evaluation harness")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="Path to eval cases JSON")
    args = parser.parse_args(argv)

    passed, total, failures = run_eval(args.cases)
    pct = (100.0 * passed / total) if total else 0.0
    print(f"Offline Routing Eval: {passed}/{total} passed ({pct:.1f}%)")
    for f in failures:
        print(f"  [FAIL] {f}")
    return 0 if not failures and total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

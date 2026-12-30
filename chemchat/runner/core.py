"""Runner 核心编排器：规划调度、选区/快照管理、化合物网格与实时/文件绘制基建。"""
from __future__ import annotations

import inspect
import pathlib
import time

from .. import agent
from ..compounds import Compound
from ..config import ConfidentialModeError, confidential_scope, get_api_base, is_confidential_mode, is_local_url
from ..driver.com_port import ComPort
from ..driver.port import ChemDrawError, NotAvailable
from ..driver.session import DrawReport, DrawSession, LiveUnavailable, default_checker
from ..driver.worker import WedgedError
from ..filemode import open_with_default_app, write_file_mode
from ..ir import (
    IRValidationError,
    SpeciesIR,
    _parse_bool_flag,
    cycle_from_plan,
    edit_canvas_from_plan,
    energy_profile_from_plan,
    export_from_plan,
    history_control_from_plan,
    import_from_plan,
    lint_from_plan,
    mechanism_from_plan,
    properties_from_plan,
    scope_from_plan,
    style_format_from_plan,
)
from ..memory import (
    EntityRecord,
    MEMORY_BLOCK_START,
    backfill_compounds_plan,
    backfill_cycle_plan,
    backfill_energy_profile_plan,
    backfill_mechanism_plan,
    backfill_reaction_plan,
    backfill_stoichiometry_plan,
    strip_injected_context,
)
from ..options import RenderOptions
from ..prepare import Unit, prepare_units
from .common import RunResult, _LOG, _has_cjk, default_out_dir
from .handlers import (
    CanvasToolsHandlerMixin,
    CycleHandlerMixin,
    EnergyProfileHandlerMixin,
    MechanismHandlerMixin,
    ReactionHandlerMixin,
)


class Runner(
    ReactionHandlerMixin,
    CanvasToolsHandlerMixin,
    CycleHandlerMixin,
    MechanismHandlerMixin,
    EnergyProfileHandlerMixin,
):
    def __init__(self, cfg: dict, *, port_factory=None, plan_fn=agent.plan, prepare_fn=prepare_units,
                 save_cfg=None, emit=None, checker=default_checker, chat_fn=None, open_file_fn=open_with_default_app,
                 session_memory=None):
        self.cfg = cfg
        self._port_factory = port_factory or (lambda: ComPort())
        self._plan, self._prepare = plan_fn, prepare_fn
        self._save_cfg, self._emit_cb, self.checker = save_cfg, emit, checker
        self._chat_fn, self._open = chat_fn, open_file_fn
        self.last_snapshot: str | None = None
        self.session_memory = session_memory
        self.last_memory_update: dict | None = None

    def _commit_memory_update(self, update: dict | None, rep=None) -> None:
        if isinstance(update, dict) and self.session_memory is not None:
            lang = getattr(self.session_memory, "label_language", "")
            pref = getattr(self.session_memory, "preferred_show_english", None)
            if (lang and not update.get("label_language")) or (pref is not None and update.get("preferred_show_english") is None):
                update = dict(update)
                if lang and not update.get("label_language"):
                    update["label_language"] = lang
                if pref is not None and update.get("preferred_show_english") is None:
                    update["preferred_show_english"] = pref
        self.last_memory_update = update
        if rep is not None and isinstance(getattr(rep, "meta", None), dict):
            rep.meta["memory_update"] = update
        if self.session_memory is not None and update:
            self.session_memory.apply_update(update)

    def _emit(self, kind: str, **info):
        if self._emit_cb:
            try:
                self._emit_cb(kind, info)
            except Exception:                                  # noqa: BLE001
                pass

    @staticmethod
    def _close_port(port) -> None:
        close = getattr(port, "close", None)
        if callable(close):
            try:
                close()
            except Exception as e:                                 # noqa: BLE001
                _LOG.debug("关闭 COM 端口时出现异常: %s", e)

    def get_selection_context(self) -> str | None:
        """从当前 ChemDraw 选区提取富语义信息（ID、类型、SMILES/文本/箭头长度），方便局部微调与衍生化。"""
        port = None
        try:
            port = self._port_factory()
            port.attach()
            sel_xml = port.get_selection_cdxml()
            if not sel_xml:
                return None
            doc_xml = None
            try:
                doc_xml = port.export_cdxml()
            except Exception:
                doc_xml = None
            from ..selection import format_selection_context, inspect_selection

            snap = inspect_selection(doc_xml, sel_xml)
            ctx = format_selection_context(snap)
            return ctx or None
        except Exception as e:
            _LOG.debug("提取 ChemDraw 选区失败: %s", e)
            return None
        finally:
            self._close_port(port)

    def undo(self, snapshot: str | None = None) -> RunResult:
        """撤销上一次生成，一键将 ChemDraw 文档恢复到修改前的状态。"""
        snap = snapshot if snapshot is not None else self.last_snapshot
        if not snap:
            return RunResult(False, "没有可撤销的绘制记录")
        port = None
        try:
            port = self._port_factory()
            port.attach()
            port.restore_snapshot(snap)
            port.clear_selection()
            if snapshot is None or snap == self.last_snapshot:
                self.last_snapshot = None
            return RunResult(True, "已撤销上一次生成，恢复到修改前状态。")
        except Exception as e:                                 # noqa: BLE001
            return RunResult(False, f"撤销失败：{e}")
        finally:
            self._close_port(port)

    def export_snapshot(self) -> str | None:
        """导出当前 ChemDraw 文档快照（用于 Undo/Redo 栈交换）。"""
        port = None
        try:
            port = self._port_factory()
            port.attach()
            return port.export_cdxml()
        except Exception:                                      # noqa: BLE001
            return None
        finally:
            self._close_port(port)

    def restore(self, snapshot: str, *, message: str = "已重做上一步操作。") -> RunResult:
        """将 ChemDraw 文档恢复到指定快照（用于 Redo）。"""
        if not snapshot:
            return RunResult(False, "没有可重做的快照记录")
        port = None
        try:
            port = self._port_factory()
            port.attach()
            port.restore_snapshot(snapshot)
            port.clear_selection()
            return RunResult(True, message)
        except Exception as e:                                 # noqa: BLE001
            return RunResult(False, f"重做失败：{e}")
        finally:
            self._close_port(port)
    def run(self, request: str, api_key: str) -> RunResult:
        with confidential_scope(is_confidential_mode(self.cfg)):
            return self._run_impl(request, api_key)

    def run_direct_plan(self, plan: dict, raw_request: str = "") -> RunResult:
        """零 LLM 延迟直调确定性 plan（绕过 agent.plan() 与 API Key 校验，仍受 confidential_scope 保护）。"""
        with confidential_scope(is_confidential_mode(self.cfg)):
            t0 = time.monotonic()
            self.last_memory_update = None
            out_dir = self.cfg.get("out_dir") or default_out_dir()
            return self._dispatch_plan(plan, raw_request=raw_request, out_dir=out_dir, t0=t0)

    def _run_impl(self, request: str, api_key: str) -> RunResult:
        t0 = time.monotonic()
        self.last_memory_update = None
        raw_request = strip_injected_context(request)
        if self.session_memory is not None and not self.session_memory.is_empty and MEMORY_BLOCK_START not in request:
            is_local = is_local_url(get_api_base(self.cfg))
            mem_ctx = self.session_memory.format_context(raw_request, compact=is_local)
            if mem_ctx:
                request = f"{mem_ctx}\n{request}"
        model = self.cfg.get("model") or agent.DEFAULT_MODEL
        try:
            self._emit("thinking")
            kw = dict(chat_fn=self._chat_fn) if self._chat_fn else {}
            api_base = get_api_base(self.cfg)
            if api_base:
                kw["api_base"] = api_base
            res = self._plan(request, api_key, model, log=lambda s: self._emit("log", text=s), **kw)
        except (agent.LLMError, ConfidentialModeError) as e:
            return RunResult(False, str(e), elapsed=time.monotonic() - t0)
        p = res.get("plan")
        out_dir = self.cfg.get("out_dir") or default_out_dir()
        return self._dispatch_plan(
            p,
            raw_request=raw_request,
            out_dir=out_dir,
            t0=t0,
            fallback_text=res.get("text", ""),
        )

    def _dispatch_plan(
        self,
        p: dict | None,
        *,
        raw_request: str,
        out_dir: str,
        t0: float,
        fallback_text: str = "",
    ) -> RunResult:
        if p and (p.get("action") == "format_style" or p.get("format_style")):
            try:
                style_ir = style_format_from_plan(p)
            except IRValidationError as e:
                return RunResult(False, f"样式参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if style_ir is not None:
                return self._run_format_style(style_ir, p, out_dir, t0)

        if p and (p.get("action") == "generate_scope" or p.get("generate_scope")):
            try:
                scope_ir = scope_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"底物拓展表参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if scope_ir is not None:
                base = RenderOptions(native_labels=bool(self.cfg.get("native_labels", True)),
                                     compact_rows=bool(self.cfg.get("compact_rows", False)),
                                     style=scope_ir.style or self.cfg.get("style", "ACS 1996"))
                return self._run_scope(scope_ir, p, base, out_dir, t0)

        if p and (p.get("action") == "lint_chemistry" or p.get("lint_chemistry")):
            try:
                lint_ir = lint_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"自检参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if lint_ir is not None:
                return self._run_lint(lint_ir, p, out_dir, t0)

        if p and (p.get("action") == "annotate_properties" or p.get("annotate_properties")):
            p, target_snap = backfill_stoichiometry_plan(p, self.session_memory, raw_request)
            try:
                prop_ir = properties_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"SI 性质/投料表参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if prop_ir is not None:
                return self._run_properties(
                    prop_ir, p, out_dir, t0, target_snapshot=target_snap, raw_request=raw_request
                )

        if p and (p.get("action") == "export_structures" or p.get("export_structures")):
            try:
                exp_ir = export_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"导出参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if exp_ir is not None:
                return self._run_export(exp_ir, p, t0)

        if p and (p.get("action") == "import_structures" or p.get("import_structures")):
            try:
                imp_ir = import_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"导入参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if imp_ir is not None:
                return self._run_import(imp_ir, p, raw_request, out_dir, t0)

        if p and (p.get("action") == "draw_catalytic_cycle" or p.get("draw_catalytic_cycle") or p.get("catalytic_cycle")):
            p, target_snap = backfill_cycle_plan(p, self.session_memory, raw_request)
            cyc_check_payload = (
                p["draw_catalytic_cycle"]
                if isinstance(p.get("draw_catalytic_cycle"), dict)
                else (p["catalytic_cycle"] if isinstance(p.get("catalytic_cycle"), dict) else p)
            )
            post_hal_errs = [
                e for e in agent.guards._find_cycle_structure_errors(cyc_check_payload) if "卤素" in e
            ]
            if post_hal_errs:
                self.last_snapshot = None
                return RunResult(
                    False,
                    f"催化循环卤素一致性校验未通过：{'；'.join(post_hal_errs)}",
                    notes=p.get("notes", ""),
                    elapsed=time.monotonic() - t0,
                )
            try:
                cycle_ir = cycle_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"催化循环参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if cycle_ir is not None:
                base = RenderOptions(
                    native_labels=bool(self.cfg.get("native_labels", True)),
                    compact_rows=bool(self.cfg.get("compact_rows", False)),
                    style=cycle_ir.style or self.cfg.get("style", "ACS 1996"),
                )
                opts = agent.options_from_plan(p, base, request=raw_request, memory=self.session_memory)
                if cycle_ir.style:
                    opts.style = cycle_ir.style
                return self._run_cycle(cycle_ir, p, opts, out_dir, t0, target_snapshot=target_snap, raw_request=raw_request)

        if p and (p.get("action") == "draw_mechanism" or p.get("draw_mechanism") or p.get("mechanism")):
            raw_mech = (
                p["draw_mechanism"]
                if isinstance(p.get("draw_mechanism"), dict)
                else (p["mechanism"] if isinstance(p.get("mechanism"), dict) else p)
            )
            tpl_name = str(raw_mech.get("template") or "").strip() if isinstance(raw_mech, dict) else ""
            if tpl_name and not raw_mech.get("stages"):
                from ..mechanism_templates import expand_mechanism_template

                try:
                    raw_walden = raw_mech.get("expand_walden_3d")
                    eff_walden = None if raw_walden is None else _parse_bool_flag(raw_walden, False)
                    expanded = expand_mechanism_template(
                        tpl_name,
                        raw_mech.get("substituents"),
                        title=str(raw_mech.get("title") or ""),
                        style=str(raw_mech.get("style") or ""),
                        charge_style=str(raw_mech.get("charge_style") or ""),
                        expand_walden_3d=eff_walden,
                    )
                except IRValidationError as e:
                    self.last_snapshot = None
                    return RunResult(False, f"机理模板参数无效：{e}", notes=p.get("notes", ""),
                                     elapsed=time.monotonic() - t0)
                if expanded.kind == "cycle":
                    cyc_payload = dict(expanded.payload)
                    for ck in ("title", "style", "direction", "center_label", "center_sublabel"):
                        if raw_mech.get(ck):
                            cyc_payload[ck] = raw_mech[ck]
                    if "color_cycles" in raw_mech and raw_mech.get("color_cycles") is not None:
                        cyc_payload["color_cycles"] = raw_mech["color_cycles"]
                    rev_id = str(raw_mech.get("revision_of") or p.get("revision_of") or "").strip()
                    if rev_id:
                        cyc_payload["revision_of"] = rev_id
                    cyc_plan = {
                        k: v for k, v in p.items()
                        if k not in ("action", "draw_mechanism", "mechanism")
                    }
                    cyc_plan["action"] = "draw_catalytic_cycle"
                    cyc_plan["draw_catalytic_cycle"] = cyc_payload
                    if rev_id:
                        cyc_plan["revision_of"] = rev_id
                    cyc_plan, target_snap = backfill_cycle_plan(cyc_plan, self.session_memory, raw_request)
                    cyc_check_payload = (
                        cyc_plan["draw_catalytic_cycle"]
                        if isinstance(cyc_plan.get("draw_catalytic_cycle"), dict)
                        else cyc_plan
                    )
                    post_hal_errs = [
                        e for e in agent.guards._find_cycle_structure_errors(cyc_check_payload) if "卤素" in e
                    ]
                    if post_hal_errs:
                        self.last_snapshot = None
                        return RunResult(
                            False,
                            f"催化循环卤素一致性校验未通过：{'；'.join(post_hal_errs)}",
                            notes=p.get("notes", ""),
                            elapsed=time.monotonic() - t0,
                        )
                    try:
                        cycle_ir = cycle_from_plan(cyc_plan)
                    except IRValidationError as e:
                        self.last_snapshot = None
                        return RunResult(False, f"催化循环参数无效：{e}", notes=p.get("notes", ""),
                                         elapsed=time.monotonic() - t0)
                    if cycle_ir is not None:
                        base = RenderOptions(
                            native_labels=bool(self.cfg.get("native_labels", True)),
                            compact_rows=bool(self.cfg.get("compact_rows", False)),
                            style=cycle_ir.style or self.cfg.get("style", "ACS 1996"),
                        )
                        opts = agent.options_from_plan(cyc_plan, base, request=raw_request, memory=self.session_memory)
                        if cycle_ir.style:
                            opts.style = cycle_ir.style
                        return self._run_cycle(
                            cycle_ir, cyc_plan, opts, out_dir, t0,
                            target_snapshot=target_snap, raw_request=raw_request,
                        )
                else:
                    mech_payload = dict(expanded.payload)
                    for mk in ("title", "style", "charge_style", "layout"):
                        if raw_mech.get(mk):
                            mech_payload[mk] = raw_mech[mk]
                    if raw_mech.get("expand_walden_3d") is not None:
                        mech_payload["expand_walden_3d"] = _parse_bool_flag(raw_mech["expand_walden_3d"], False)
                    rev_id = str(raw_mech.get("revision_of") or p.get("revision_of") or "").strip()
                    if rev_id:
                        mech_payload["revision_of"] = rev_id
                    mech_plan = {
                        k: v for k, v in p.items()
                        if k not in ("action", "draw_mechanism", "mechanism")
                    }
                    mech_plan["action"] = "draw_mechanism"
                    mech_plan["draw_mechanism"] = mech_payload
                    if rev_id:
                        mech_plan["revision_of"] = rev_id
                    p = mech_plan
            p, target_snap = backfill_mechanism_plan(p, self.session_memory, raw_request)
            try:
                mech_ir = mechanism_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"机理参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if mech_ir is not None:
                base = RenderOptions(
                    native_labels=bool(self.cfg.get("native_labels", True)),
                    compact_rows=bool(self.cfg.get("compact_rows", False)),
                    style=mech_ir.style or self.cfg.get("style", "ACS 1996"),
                )
                opts = agent.options_from_plan(p, base, request=raw_request, memory=self.session_memory)
                if mech_ir.style:
                    opts.style = mech_ir.style
                return self._run_mechanism(mech_ir, p, opts, out_dir, t0, target_snapshot=target_snap, raw_request=raw_request)

        if p and (p.get("action") == "draw_energy_profile" or p.get("draw_energy_profile") or p.get("energy_profile")):
            p, target_snap = backfill_energy_profile_plan(p, self.session_memory, raw_request)
            try:
                ep_ir = energy_profile_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"自由能剖面图参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if ep_ir is not None:
                base = RenderOptions(
                    native_labels=bool(self.cfg.get("native_labels", True)),
                    compact_rows=bool(self.cfg.get("compact_rows", False)),
                    style=ep_ir.style or self.cfg.get("style", "ACS 1996"),
                )
                opts = agent.options_from_plan(p, base, request=raw_request, memory=self.session_memory)
                if ep_ir.style:
                    opts.style = ep_ir.style
                return self._run_energy_profile(ep_ir, p, opts, out_dir, t0, target_snapshot=target_snap, raw_request=raw_request)

        if p and (p.get("action") == "edit_canvas" or p.get("edit_canvas")):
            try:
                edit_ir = edit_canvas_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"局部微调参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if edit_ir is not None:
                return self._run_edit_canvas(edit_ir, p, out_dir, t0)

        if p and (p.get("action") == "history_control" or p.get("history_control")):
            try:
                hc_ir = history_control_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"历史控制参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if hc_ir is not None:
                self.last_snapshot = None
                rep = DrawReport(
                    mode="live",
                    kind="history_control",
                    meta={"action": hc_ir.action, "steps": hc_ir.steps},
                    elapsed=time.monotonic() - t0,
                )
                return RunResult(True, f"历史指令：{hc_ir.action} ({hc_ir.steps})", "live",
                                 0, 0, 0, 0, rep.elapsed, p.get("notes", ""), None, [], [], rep)

        if not p or not (p.get("compounds") or p.get("preset") or p.get("reaction") or p.get("reaction_steps")):
            return RunResult(False, "没有得到要画的化合物，请换种说法再试。", notes=fallback_text,
                             elapsed=time.monotonic() - t0)
        base = RenderOptions(native_labels=bool(self.cfg.get("native_labels", True)),
                             compact_rows=bool(self.cfg.get("compact_rows", False)),
                             style=self.cfg.get("style", "ACS 1996"))
        opts = agent.options_from_plan(p, base, request=raw_request, memory=self.session_memory)

        # ---- 化学反应式排版支持（支持单步/多步 IR、严格未解析拦截、离线反应式文件降级与结构自检）----
        if p.get("reaction_steps") or p.get("reaction"):
            p, target_snap = backfill_reaction_plan(p, self.session_memory, raw_request)
            return self._run_reaction(p, opts, out_dir, t0, target_snapshot=target_snap, raw_request=raw_request)

        p = backfill_compounds_plan(p, self.session_memory)
        compounds = agent.compounds_from_plan(p)
        return self._draw_compounds(compounds, opts, out_dir, p, [], t0, raw_request=raw_request)

    def _call_prepare(self, compounds: list[Compound], opts: RenderOptions, request: str = ""):
        if request:
            try:
                sig = inspect.signature(self._prepare)
                if "request" in sig.parameters or any(
                    param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                ):
                    return self._prepare(compounds, opts, request=request)
            except (TypeError, ValueError):
                pass
        return self._prepare(compounds, opts)

    def _draw_compounds(
        self,
        compounds: list[Compound],
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        extra_warnings: list[str],
        t0: float,
        *,
        raw_request: str = "",
    ) -> RunResult:
        self._emit("resolving", total=len(compounds))
        units, errors = self._call_prepare(compounds, opts, request=raw_request)
        if not units:
            self.last_snapshot = None
            return RunResult(False, "所有化合物都解析失败：" + "；".join(f"{e['name']}：{e['error']}" for e in errors[:3]),
                             warnings=list(extra_warnings), errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)
        warnings = list(extra_warnings) + [f"{e['name']}：{e['error']}" for e in errors]
        warnings += [f"“{u.name}”：{w}" for u in units for w in u.warnings]

        self._emit("drawing", total=len(units))
        try:
            res = self._draw_live(units, opts, out_dir, p, warnings, errors, t0)
        except (LiveUnavailable, NotAvailable) as e:
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成文件再打开。运行 python -m chemchat.diagnose 可以查原因。")
            res = self._draw_file(units, opts, out_dir, p, warnings, errors, t0)
        except WedgedError as e:
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)
        except ChemDrawError as e:
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)
        if res.ok:
            frag_ids = (
                list(res.report.meta.get("canvas_fragment_ids") or [])
                if res.report is not None and isinstance(res.report.meta, dict)
                else []
            )
            entities = [
                EntityRecord(
                    code=(u.mol.name or u.name or u.query or f"mol-{i+1}").strip(),
                    name=(u.query or u.name or "").strip(),
                    label=(u.mol.name or "").strip(),
                    sublabel=(u.mol.sub or "").strip(),
                    smiles=u.smiles,
                    canvas_ids=[frag_ids[i]] if i < len(frag_ids) else [],
                    kind="compound",
                    placeholder=bool(u.is_placeholder),
                )
                for i, u in enumerate(units)
            ]
            self._commit_memory_update({"entities": entities}, res.report)
        return res

    @staticmethod
    def _species_to_compound(sp: SpeciesIR) -> Compound:
        disp = sp.label
        if not disp and _has_cjk(sp.name):
            disp = sp.name
        return Compound(
            query=sp.name,
            display=disp,
            sub=sp.sublabel,
            smiles=sp.smiles,
            placeholder=sp.placeholder,
            coord_template=sp.coord_template,
            template_params=dict(sp.template_params or {}),
        )

    @staticmethod
    def _species_key(sp: SpeciesIR) -> tuple[str, str, bool, str, str]:
        return (
            sp.name.strip().lower(),
            sp.smiles.strip(),
            bool(sp.placeholder),
            sp.label.strip(),
            (sp.coord_template or "").strip().lower(),
        )

    @staticmethod
    def _resolved_species(sp: SpeciesIR, unit: Unit | None) -> SpeciesIR:
        smi = unit.smiles if (unit is not None and not unit.is_placeholder and unit.smiles) else sp.smiles
        lbl = sp.label
        if not lbl:
            if unit is not None and unit.name and _has_cjk(unit.name):
                lbl = unit.name
            elif _has_cjk(sp.name):
                lbl = sp.name
        return SpeciesIR(
            name=sp.name,
            smiles=smi,
            label=lbl,
            sublabel=sp.sublabel,
            placeholder=sp.placeholder,
            coord_template=sp.coord_template,
            template_params=dict(sp.template_params or {}),
            coeff=sp.coeff,
        )

    def _preferred_cdxml_format(self) -> tuple[str, str] | None:
        fmt = self.cfg.get("insert_format")
        if isinstance(fmt, (list, tuple)) and len(fmt) == 2 and fmt[1] == "cdxml":
            return (str(fmt[0]), "cdxml")
        return None

    def _save_preferred_format(self, session: DrawSession, fmt) -> None:
        if session.preferred and session.preferred[1] == "cdxml" and list(session.preferred) != fmt:
            self.cfg["insert_format"] = list(session.preferred)
            if self._save_cfg:
                try:
                    self._save_cfg(self.cfg)
                except Exception:                                     # noqa: BLE001
                    pass

    def _draw_live(self, units, opts, out_dir, p, warnings, errors, t0) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            preferred = self._preferred_cdxml_format()
            # DrawSession 以 (kind, 信息字典) 回调，Runner._emit 用的是 (kind, **信息)：用适配器衔接。
            # （直接传 self._emit 会 TypeError，而 DrawSession 为了不让界面回调打断绘制会吞掉异常，进度就悄悄丢了。）
            session = DrawSession(port, preferred=preferred,
                                  on_event=lambda kind, info: self._emit(kind, **info),
                                  native_labels=opts.native_labels, checker=self.checker,
                                  backup_dir=str(pathlib.Path(out_dir) / "backups"))
            rep = session.draw(units, opts)
            self.last_snapshot = getattr(rep, "snapshot", None) or getattr(session, "last_snapshot", None)
            self._save_preferred_format(session, fmt)
            saved = self._save_copy(port, out_dir)
        finally:
            self._close_port(port)
        warnings = warnings + rep.warnings
        bad = [(u.name, c) for u, c in zip(units, rep.checks) if c.get("status") not in ("ok", "unverified")]
        for name, c in bad:
            warnings.append(f"“{name}”自检未通过：{c.get('detail') or c.get('status')}")
        checked = sum(1 for c in rep.checks if c.get("status") != "unverified")
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        summary = f"已画 {rep.drawn}/{rep.expected} 个"
        if checked:
            summary += f" · 自检 {rep.checks_ok}/{checked}"
        return RunResult(rep.drawn > 0, summary, "live", rep.drawn, rep.expected, rep.checks_ok, checked, elapsed,
                         p.get("notes", ""), saved, warnings, errors, rep)

    @staticmethod
    def _save_copy(port, out_dir) -> str | None:
        """把 ChemDraw 里最终的文档导出留一份（备查）。失败不影响结果。"""
        try:
            import datetime
            xml = port.export_cdxml()
            if not xml:
                return None
            d = pathlib.Path(out_dir)
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
            path.write_text(xml, encoding="utf-8")
            return str(path)
        except Exception as e:                                             # noqa: BLE001
            _LOG.debug("导出备查 CDXML 失败: %s", e)
            return None

    # ------------------------------------------------------------ 文件模式
    def _open_file_in_chemdraw(self, path: str) -> bool:
        port = None
        try:
            port = self._port_factory()
            port.attach()
            port.open_file(path)
            return True
        except Exception as e:                                             # noqa: BLE001
            _LOG.debug("通过 COM 打开文件失败 (%s)，改用系统默认程序", e)
            return self._open(path)
        finally:
            self._close_port(port)

    def _draw_file(self, units, opts, out_dir, p, warnings, errors, t0) -> RunResult:
        draft = write_file_mode(units, opts, out_dir)
        path, xml = draft
        opened = self._open_file_in_chemdraw(path)
        checks = default_checker(units, xml, 0)
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        summary = f"已生成文件 · {len(units)} 个" + (f" · 自检 {ok}/{checked}" if checked else "")
        elapsed = time.monotonic() - t0
        rep = DrawReport(
            mode="file",
            drawn=len(units),
            expected=len(units),
            kind="structures",
            document=path,
            checks=checks,
            warnings=list(warnings),
            elapsed=elapsed,
            meta=draft.to_meta(),
        )
        return RunResult(True, summary, "file", len(units), len(units), ok, checked, elapsed,
                         p.get("notes", ""), path, warnings, errors, rep)

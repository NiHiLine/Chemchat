"""一句话 → 画在 ChemDraw 里。把规划、解析、绘制串起来。

  规划（DeepSeek，一次给出完整清单）→ 解析（PubChem 并行 + RDKit 坐标）→ 实时绘制并修正（DrawSession）
  实时插入走不通时退回"生成文件再打开"，并如实告诉用户实际用了哪种方式。"""
from __future__ import annotations
import datetime
import inspect
import pathlib
import re
import time
from dataclasses import dataclass, field

from . import agent
from .compounds import Compound, is_raw_smiles_label
from .config import ConfidentialModeError, confidential_scope, get_api_base, is_confidential_mode, is_local_url
from .driver.com_port import ComPort
from .driver.port import ChemDrawError, NotAvailable
from .driver.session import DrawReport, DrawSession, LiveUnavailable, default_checker, mechanism_checker
from .driver.worker import WedgedError
from .filemode import (
    open_with_default_app,
    write_cycle_file_mode,
    write_file_mode,
    write_mechanism_file_mode,
    write_reaction_file_mode,
    write_scope_file_mode,
)
from .ir import (
    CatalyticCycleIR,
    EditCanvasIR,
    ExportIR,
    HistoryControlIR,
    IRValidationError,
    ImportIR,
    LinterIR,
    MechanismIR,
    PropertiesIR,
    SpeciesIR,
    StyleFormatIR,
    SubstrateScopeIR,
    cycle_from_plan,
    edit_canvas_from_plan,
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
from .io_bridge import (
    enrich_pathway_with_text,
    format_export_report,
    format_import_report,
    load_import_source,
    parse_structures,
)
from .log import get_logger
from .memory import (
    EntityRecord,
    IRSnapshot,
    MEMORY_BLOCK_START,
    backfill_compounds_plan,
    backfill_cycle_plan,
    backfill_mechanism_plan,
    backfill_reaction_plan,
    extract_canvas_ids,
    strip_injected_context,
    tag_cdxml_entities,
)
from .options import RenderOptions
from .prepare import Unit, prepare_units
from .styles import get_style, resolve_style, supported_style_names

_LOG = get_logger(__name__)
_RUNNER_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_MECH_REACTION_VERB_RE = re.compile(
    r"反应|机理|生成|转化|氧化加成|还原消除|迁移插入|催化循环|步骤|途径|路线|合成|变为|变成|"
    r"->|→|⇌|<=>|=>|⇒|\breaction\b|\bmechanism\b|\bconvert|\byield|\bstep\b|\bpathway\b",
    re.IGNORECASE,
)
_WALDEN_3D_CUE_RE = re.compile(
    r"构型翻转|瓦尔登|walden|伞形|立体翻转|立体化学|inversion",
    re.IGNORECASE,
)


def _has_cjk(text: str) -> bool:
    return bool(text and _RUNNER_CJK_RE.search(text))


@dataclass
class RunResult:
    ok: bool
    summary: str
    mode: str = "live"                      # live | file
    drawn: int = 0
    expected: int = 0
    checks_ok: int = 0
    checked: int = 0
    elapsed: float = 0.0
    notes: str = ""
    file: str | None = None
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    report: DrawReport | None = None


def default_out_dir() -> str:
    from .config import default_out_dir as d
    return d()


class Runner:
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
            from .selection import format_selection_context, inspect_selection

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
            try:
                prop_ir = properties_from_plan(p)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, f"SI 性质标注参数无效：{e}", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if prop_ir is not None:
                return self._run_properties(prop_ir, p, out_dir, t0)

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
                return self._run_import(imp_ir, p, request, out_dir, t0)

        if p and (p.get("action") == "draw_catalytic_cycle" or p.get("draw_catalytic_cycle") or p.get("catalytic_cycle")):
            p, target_snap = backfill_cycle_plan(p, self.session_memory, raw_request)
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
            return RunResult(False, "没有得到要画的化合物，请换种说法再试。", notes=res.get("text", ""),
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
        )

    def _run_reaction(
        self,
        p: dict,
        opts: RenderOptions,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
        from .ir import ReactionPathwayIR, ReactionStepIR

        try:
            pathway = pathway_from_plan(p)
            if pathway is None:
                return RunResult(False, "没有得到有效的反应式结构。", notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            pathway.validate()
            if p.get("experimental_text"):
                pathway = enrich_pathway_with_text(pathway, str(p["experimental_text"]))
        except IRValidationError as e:
            return RunResult(False, f"反应式参数无效：{e}", notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

        from .reactions import ReactionPathwayScheme, ReactionScheme, ReactionStepSpec, reaction_drawn_units

        errors: list[dict] = []
        all_resolved: list[Unit] = []
        unit_to_sp: dict[int, SpeciesIR] = {}
        resolved_steps: list[ReactionStepIR] = []

        if len(pathway.steps) == 1:
            st0 = pathway.steps[0]
            r_c = [self._species_to_compound(s) for s in st0.reactants]
            p_c = [self._species_to_compound(s) for s in st0.products]
            sa_c = [self._species_to_compound(s) for s in st0.structures_above]
            sb_c = [self._species_to_compound(s) for s in st0.structures_below]
            # 使用单一共享 RefPool 解析（产物优先作参考种子），确保单步反应物与产物骨架 MCS 一致
            combined_c = p_c + r_c + sa_c + sb_c
            self._emit("resolving", total=len(combined_c))
            all_u, all_err = self._prepare(combined_c, opts) if combined_c else ([], [])
            errors = list(all_err)
            r_units: list[Unit] = []
            p_units: list[Unit] = []
            sa_units: list[Unit] = []
            sb_units: list[Unit] = []
            if not errors and len(all_u) == len(combined_c):
                n_p = len(p_c)
                n_r = len(r_c)
                n_sa = len(sa_c)
                p_units = all_u[:n_p]
                r_units = all_u[n_p : n_p + n_r]
                sa_units = all_u[n_p + n_r : n_p + n_r + n_sa]
                sb_units = all_u[n_p + n_r + n_sa :]
                all_resolved = r_units + sa_units + sb_units + p_units
                for sp, u in zip(st0.reactants, r_units):
                    unit_to_sp[id(u)] = sp
                for sp, u in zip(st0.products, p_units):
                    unit_to_sp[id(u)] = sp
                for sp, u in zip(st0.structures_above, sa_units):
                    unit_to_sp[id(u)] = sp
                for sp, u in zip(st0.structures_below, sb_units):
                    unit_to_sp[id(u)] = sp
                resolved_steps.append(
                    ReactionStepIR(
                        reactants=[self._resolved_species(sp, u) for sp, u in zip(st0.reactants, r_units)],
                        products=[self._resolved_species(sp, u) for sp, u in zip(st0.products, p_units)],
                        reagents_above=list(st0.reagents_above),
                        conditions_below=list(st0.conditions_below),
                        yield_text=st0.yield_text,
                        arrow_type=st0.arrow_type,
                        structures_above=[self._resolved_species(sp, u) for sp, u in zip(st0.structures_above, sa_units)],
                        structures_below=[self._resolved_species(sp, u) for sp, u in zip(st0.structures_below, sb_units)],
                    )
                )
            else:
                all_resolved = list(all_u)
            scheme = ReactionScheme(
                reactants=r_units,
                products=p_units,
                reagents=", ".join(st0.reagents_above),
                conditions=", ".join(st0.conditions_below),
                title=pathway.title,
                yield_text=st0.yield_text,
                arrow_type=st0.arrow_type,
                reagents_above=list(st0.reagents_above),
                conditions_below=list(st0.conditions_below),
                structures_above=sa_units,
                structures_below=sb_units,
            )
        else:
            unique_species: list[SpeciesIR] = []
            seen_keys: dict[tuple[str, str, bool, str], int] = {}
            for st in pathway.steps:
                for sp in st.reactants + st.products + st.structures_above + st.structures_below:
                    k = self._species_key(sp)
                    if k not in seen_keys:
                        seen_keys[k] = len(unique_species)
                        unique_species.append(sp)
            self._emit("resolving", total=len(unique_species))
            resolved_map: dict[tuple[str, str, bool, str], Unit] = {}
            u_list, u_err = self._prepare([self._species_to_compound(s) for s in unique_species], opts)
            errors.extend(u_err)
            if not u_err and len(u_list) == len(unique_species):
                for sp, unit in zip(unique_species, u_list):
                    resolved_map[self._species_key(sp)] = unit
                    unit_to_sp[id(unit)] = sp
                    all_resolved.append(unit)
            step_specs: list[ReactionStepSpec] = []
            if not errors:
                for st in pathway.steps:
                    r_u = [resolved_map[self._species_key(s)] for s in st.reactants]
                    p_u = [resolved_map[self._species_key(s)] for s in st.products]
                    sa_u = [resolved_map[self._species_key(s)] for s in st.structures_above]
                    sb_u = [resolved_map[self._species_key(s)] for s in st.structures_below]
                    step_specs.append(
                        ReactionStepSpec(
                            reactants=r_u,
                            products=p_u,
                            reagents_above=list(st.reagents_above),
                            conditions_below=list(st.conditions_below),
                            yield_text=st.yield_text,
                            arrow_type=st.arrow_type,
                            structures_above=sa_u,
                            structures_below=sb_u,
                        )
                    )
                    resolved_steps.append(
                        ReactionStepIR(
                            reactants=[self._resolved_species(s, u) for s, u in zip(st.reactants, r_u)],
                            products=[self._resolved_species(s, u) for s, u in zip(st.products, p_u)],
                            reagents_above=list(st.reagents_above),
                            conditions_below=list(st.conditions_below),
                            yield_text=st.yield_text,
                            arrow_type=st.arrow_type,
                            structures_above=[self._resolved_species(s, u) for s, u in zip(st.structures_above, sa_u)],
                            structures_below=[self._resolved_species(s, u) for s, u in zip(st.structures_below, sb_u)],
                        )
                    )
            scheme = ReactionPathwayScheme(steps=step_specs, title=pathway.title)

        # 严格错误拦截：存在未解析化合物时中止写入，不破坏现有画布
        if errors:
            failed_names = "、".join(e.get("name") or "未知" for e in errors)
            detail = "；".join(f"{e['name']}：{e['error']}" for e in errors[:3])
            msg = (
                f"无法识别以下化合物，已中止绘制（画布未修改）：{failed_names}。"
                f"请补充对应 SMILES，或指定 placeholder=True 使用文本占位符。（{detail}）"
            )
            return RunResult(False, msg, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

        drawn_units = reaction_drawn_units(scheme)
        warnings = [f"“{u.name}”：{w}" for u in all_resolved for w in u.warnings]
        ir_uid = (
            target_snapshot.uid
            if target_snapshot is not None
            else (self.session_memory.peek_next_uid() if self.session_memory is not None else "ir-1")
        )
        entity_codes: list[str] = []
        for u in drawn_units:
            sp = unit_to_sp.get(id(u))
            code = (sp.label.strip() if sp and sp.label.strip() else (u.name or u.query or "")).strip()
            entity_codes.append(code)
        replace_target = (
            {
                "ir_uid": target_snapshot.uid,
                "group_ids": list(target_snapshot.canvas_group_ids),
                "bbox": target_snapshot.bbox,
            }
            if target_snapshot is not None
            else None
        )

        self._emit("drawing", total=len(drawn_units) + len(pathway.steps))
        file_meta: dict = {}
        try:
            res = self._draw_reaction_live(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (LiveUnavailable, NotAvailable) as e:
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成反应式文件再打开。运行 python -m chemchat.diagnose 可以查原因。")
            res, file_meta = self._draw_reaction_file(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (WedgedError, ChemDrawError) as e:
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

        if res.ok:
            rep_meta = (res.report.meta if res.report is not None and isinstance(res.report.meta, dict) else file_meta)
            frag_ids = list(rep_meta.get("canvas_fragment_ids") or [])
            grp_ids = list(rep_meta.get("canvas_group_ids") or [])
            bbox = rep_meta.get("bbox")
            entities: list[EntityRecord] = []
            seen_codes: set[str] = set()
            for idx, u in enumerate(drawn_units):
                sp = unit_to_sp.get(id(u))
                code = entity_codes[idx] or (sp.name if sp else "") or u.name or u.query or f"sp-{idx+1}"
                fid = frag_ids[idx] if idx < len(frag_ids) else ""
                seen_codes.add(code.lower())
                entities.append(
                    EntityRecord(
                        code=code,
                        name=(sp.name if sp else u.query) or u.name,
                        label=(sp.label if sp else ""),
                        sublabel=(sp.sublabel if sp else ""),
                        smiles=u.smiles,
                        canvas_ids=[fid] if fid else [],
                        ir_uid=ir_uid,
                        kind="species",
                        placeholder=False,
                    )
                )
            for st in resolved_steps:
                for sp in st.reactants + st.products:
                    code = (sp.label or sp.name).strip()
                    if code and code.lower() not in seen_codes:
                        seen_codes.add(code.lower())
                        entities.append(
                            EntityRecord(
                                code=code,
                                name=sp.name,
                                label=sp.label,
                                sublabel=sp.sublabel,
                                smiles=sp.smiles,
                                canvas_ids=[],
                                ir_uid=ir_uid,
                                kind="species",
                                placeholder=bool(sp.placeholder),
                            )
                        )
            clean_ir = ReactionPathwayIR(steps=resolved_steps, title=pathway.title)
            snap_obj = IRSnapshot(
                uid=ir_uid,
                kind="reaction",
                ir_dict=clean_ir.to_dict(),
                canvas_group_ids=grp_ids,
                canvas_fragment_ids=frag_ids,
                bbox=tuple(bbox) if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None,
                summary=res.summary,
                request=raw_request,
            )
            self._commit_memory_update(
                {
                    "ir_snapshot": snap_obj,
                    "replaced_uid": target_snapshot.uid if target_snapshot is not None else "",
                    "entities": entities,
                },
                res.report,
            )
        return res

    def _run_format_style(self, style_ir: StyleFormatIR, p: dict, out_dir: str, t0: float) -> RunResult:
        preset = resolve_style(style_ir.style)
        if preset is None:
            self.last_snapshot = None
            supported = "、".join(supported_style_names())
            msg = f"未知期刊样式「{style_ir.style}」。当前支持的样式：{supported}。是否改用默认的 ACS 1996？"
            return RunResult(False, msg, notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        port = self._port_factory()
        try:
            session = DrawSession(
                port,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.apply_style(style_ir, preset)
            if rep.drawn == 0:
                self.last_snapshot = None
                msg = rep.warnings[0] if rep.warnings else "当前画布为空，没有可规范化的对象。"
                return RunResult(False, msg, warnings=rep.warnings, notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            self.last_snapshot = rep.snapshot
            saved = self._save_copy(port, out_dir)
        except (NotAvailable, WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        meta = rep.meta or {}
        scope_applied = meta.get("scope_applied", "all")
        scope_note = "已应用于全画布" if scope_applied == "all" else "已应用于选中对象"
        detail_parts = []
        if meta.get("fragments_styled"):
            detail_parts.append(f"{meta['fragments_styled']} 个结构")
        if meta.get("texts_styled"):
            detail_parts.append(f"{meta['texts_styled']} 处文本")
        detail = f"（{'、'.join(detail_parts)}）" if detail_parts else ""
        summary = f"已按 {preset.name} 样式规范整理{detail} · {scope_note}。"
        notes = p.get("notes") or summary
        if scope_applied == "all" and "全画布" not in notes:
            notes = f"{notes}（已应用于全画布）"
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        return RunResult(
            True,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            notes,
            saved,
            rep.warnings,
            [],
            rep,
        )

    def _run_lint(self, lint_ir: LinterIR, p: dict, out_dir: str, t0: float) -> RunResult:
        port = self._port_factory()
        try:
            session = DrawSession(
                port,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.lint_chemistry(lint_ir)
            if not rep.meta:
                self.last_snapshot = None
                msg = rep.warnings[0] if rep.warnings else "当前画布为空，没有可检查的结构。"
                return RunResult(False, msg, warnings=rep.warnings, notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if rep.snapshot:
                self.last_snapshot = rep.snapshot
                saved = self._save_copy(port, out_dir)
            else:
                self.last_snapshot = None
                saved = None
        except (NotAvailable, WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        meta = rep.meta
        fixed = meta.get("fixed", 0)
        errs = meta.get("error_count", 0)
        warns = meta.get("warning_count", 0)
        if fixed > 0:
            summary = f"已自动修复 {fixed} 项安全问题，剩余 {errs} Error / {warns} Warning。"
        elif errs or warns:
            summary = f"自检发现 {errs} Error / {warns} Warning。"
        else:
            summary = "化学合理性自检通过，未发现异常。"

        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        return RunResult(
            True,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            meta.get("report_text") or summary,
            saved,
            rep.warnings,
            [],
            rep,
        )

    def _run_properties(self, prop_ir: PropertiesIR, p: dict, out_dir: str, t0: float) -> RunResult:
        port = self._port_factory()
        try:
            session = DrawSession(
                port,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.annotate_properties(prop_ir)
            if not rep.meta:
                self.last_snapshot = None
                msg = rep.warnings[0] if rep.warnings else "当前画布为空，没有可标注的结构。"
                return RunResult(False, msg, warnings=rep.warnings, notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            if rep.snapshot:
                self.last_snapshot = rep.snapshot
                saved = self._save_copy(port, out_dir)
            else:
                self.last_snapshot = None
                saved = None
        except (NotAvailable, WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        meta = rep.meta
        total = meta.get("total_computed", 0)
        annotated = meta.get("annotated", 0)
        replaced = meta.get("replaced", 0)
        skipped_cnt = meta.get("skipped_count", 0)
        md_table = meta.get("markdown_table", "")

        md_path: str | None = None
        if md_table:
            try:
                out_p = pathlib.Path(out_dir)
                out_p.mkdir(parents=True, exist_ok=True)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                md_file = out_p / f"si_properties_{ts}.md"
                md_file.write_text(md_table + "\n", encoding="utf-8")
                md_path = str(md_file)
                meta["markdown_path"] = md_path
            except OSError:
                pass

        if total == 0 and skipped_cnt > 0:
            summary = f"未找到可计算理化性质的有效结构（已跳过 {skipped_cnt} 个含 R/Ar/聚合物片段）。"
        elif not prop_ir.annotate:
            summary = f"已计算 {total} 个结构的 SI 理化性质并生成汇总表。"
        else:
            summary = f"已计算 {total} 个结构（新增标注 {annotated} / 原地更新 {replaced}）。"
        if md_path:
            summary += f" 汇总表已保存：{md_path}"

        notes_text = meta.get("report_text") or summary
        if md_path:
            notes_text = f"{notes_text}\n\n汇总表已保存：{md_path}"

        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        return RunResult(
            True,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            notes_text,
            saved,
            rep.warnings,
            [],
            rep,
        )

    def _run_export(self, exp_ir: ExportIR, p: dict, t0: float) -> RunResult:
        self.last_snapshot = None
        port = self._port_factory()
        try:
            session = DrawSession(
                port,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
            )
            rep = session.export_structures(exp_ir)
        except (NotAvailable, WedgedError, ChemDrawError) as e:
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        meta = rep.meta or {}
        exported_count = meta.get("exported_count", 0)
        skipped_count = meta.get("skipped_count", 0)
        if exported_count == 0:
            msg = rep.warnings[0] if rep.warnings else (
                f"未找到可导出的有效结构（已跳过 {skipped_count} 个片段）。" if skipped_count else "当前画布为空，没有可导出的结构。"
            )
            return RunResult(False, msg, warnings=rep.warnings, notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        out_dir_str = meta.get("out_dir") or ""
        summary = f"已导出 {exported_count} 个结构"
        if skipped_count:
            summary += f"（跳过 {skipped_count} 个含 R/Ar/聚合物或无效片段）"
        if out_dir_str:
            summary += f"，文件已保存至：{out_dir_str}"
        else:
            summary += "。"

        report_text = meta.get("report_text") or summary
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        return RunResult(
            True,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            report_text,
            None,
            rep.warnings,
            [],
            rep,
        )

    def _run_edit_canvas(self, edit_ir: EditCanvasIR, p: dict, out_dir: str, t0: float) -> RunResult:
        port = self._port_factory()
        try:
            session = DrawSession(
                port,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.patch_canvas(edit_ir)
            meta = rep.meta or {}
            if meta.get("needs_confirmation"):
                self.last_snapshot = None
                prompt = meta.get("confirmation_prompt") or (rep.warnings[0] if rep.warnings else "请确认要修改的目标对象。")
                rep.elapsed = time.monotonic() - t0
                return RunResult(
                    True,
                    prompt,
                    "live",
                    0,
                    0,
                    0,
                    0,
                    rep.elapsed,
                    prompt,
                    None,
                    rep.warnings,
                    [],
                    rep,
                )
            if rep.drawn == 0:
                self.last_snapshot = None
                msg = rep.warnings[0] if rep.warnings else "未执行任何局部修改。"
                return RunResult(False, msg, warnings=rep.warnings, notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)
            self.last_snapshot = rep.snapshot
            saved = self._save_copy(port, out_dir)
        except (NotAvailable, WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        ops_applied = meta.get("operations_applied") or []
        changed_ids = list(meta.get("changed_ids") or [])
        edited_fragments: list[dict] = []
        edited_texts: list[dict] = []
        frag_idx = 0
        for op in (edit_ir.operations or []):
            if op.op == "replace_fragment":
                new_id = changed_ids[frag_idx] if frag_idx < len(changed_ids) else ""
                edited_fragments.append({
                    "old_id": op.target_id,
                    "new_id": new_id,
                    "target_name": op.target_name,
                    "target_smiles": getattr(op, "target_smiles", ""),
                    "new_smiles": op.new_smiles,
                    "new_name": op.new_name,
                    "new_label": op.new_label,
                })
                frag_idx += 1
            elif op.op == "update_text":
                edited_texts.append({
                    "target_id": op.target_id,
                    "target_text": getattr(op, "target_text", ""),
                    "old_text": getattr(op, "old_text", ""),
                    "new_text": getattr(op, "new_text", ""),
                })
                frag_idx += 1
            elif op.op == "resize_arrow":
                frag_idx += 1
        if edited_fragments or edited_texts:
            upd: dict = {}
            if edited_fragments:
                upd["edited_fragments"] = edited_fragments
            if edited_texts:
                upd["edited_texts"] = edited_texts
            self._commit_memory_update(upd, rep)

        op_names = {
            "replace_fragment": "替换结构",
            "update_text": "更新文本",
            "resize_arrow": "调整箭头",
        }
        desc = "、".join(op_names.get(o, o) for o in ops_applied) or "局部微调"
        summary = f"已完成{desc}（共 {rep.drawn} 项原地修改）。"
        notes = p.get("notes") or summary
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        return RunResult(
            True,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            notes,
            saved,
            rep.warnings,
            [],
            rep,
        )

    def _run_import(self, imp_ir: ImportIR, p: dict, request: str, out_dir: str, t0: float) -> RunResult:
        try:
            content, fmt = load_import_source(imp_ir)
        except IRValidationError as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        res = parse_structures(content, fmt=fmt)
        rep_text = format_import_report(res)
        if not res.rows:
            self.last_snapshot = None
            return RunResult(False, rep_text, notes=rep_text, elapsed=time.monotonic() - t0)

        compounds = [
            Compound(
                query=row.name,
                display=row.label or row.name,
                smiles=row.smiles,
            )
            for row in res.rows
        ]
        line_warnings = [f"第 {e.line_no} 行：`{e.raw}` → {e.reason}" for e in res.errors]
        base = RenderOptions(
            native_labels=bool(self.cfg.get("native_labels", True)),
            compact_rows=bool(self.cfg.get("compact_rows", False)),
            style=self.cfg.get("style", "ACS 1996"),
        )
        opts = agent.options_from_plan(p, base, request=request, memory=self.session_memory)
        if imp_ir.title and not opts.title:
            opts.title = imp_ir.title

        run_res = self._draw_compounds(compounds, opts, out_dir, p, line_warnings, t0)
        if run_res.ok:
            run_res.notes = f"{rep_text}\n\n{run_res.notes}".strip() if run_res.notes else rep_text
        return run_res

    def _run_scope(self, scope_ir: SubstrateScopeIR, p: dict, opts: RenderOptions, out_dir: str, t0: float) -> RunResult:
        from .scope import ScopeCoreError, ScopeError, ScopeNeedsCombination, ScopeNeedsSite, generate_scope_units

        sel_xml = ""
        if not scope_ir.core_smiles and scope_ir.use_selection:
            port = None
            try:
                port = self._port_factory()
                port.attach()
                sel_xml = port.get_selection_cdxml() or ""
            except Exception:                                  # noqa: BLE001
                sel_xml = ""
            finally:
                self._close_port(port)
            if not sel_xml:
                self.last_snapshot = None
                return RunResult(
                    False,
                    "未检测到 ChemDraw 选区。请先在 ChemDraw 中选中含 R/R1/X/* 替换位点的母核分子，或在指令中直接提供母核 SMILES。",
                    notes=p.get("notes", ""),
                    elapsed=time.monotonic() - t0,
                )

        self._emit("resolving", total=len(scope_ir.substituents) if isinstance(scope_ir.substituents, list) else 1)
        try:
            built = generate_scope_units(
                core_smiles=scope_ir.core_smiles,
                selection_cdxml=sel_xml,
                substituents=scope_ir.substituents,
                replace_group=scope_ir.replace_group,
                combination=scope_ir.combination,
                label_start=scope_ir.label_start,
                yield_placeholder=scope_ir.yield_placeholder,
                yields=scope_ir.yields,
                show_substituent=scope_ir.show_substituent,
                show_ee=scope_ir.show_ee,
                on_invalid=scope_ir.on_invalid,
                opts=opts,
                highlight_substituents=scope_ir.highlight_substituents,
                highlight_color=scope_ir.highlight_color,
            )
        except (ScopeNeedsSite, ScopeNeedsCombination, ScopeCoreError, ScopeError, IRValidationError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        header_scheme = None
        warnings = list(built.warnings)
        if scope_ir.header_reaction is not None:
            from .reactions import ReactionStepSpec

            hr = scope_ir.header_reaction
            hr_c = (
                [self._species_to_compound(s) for s in hr.products]
                + [self._species_to_compound(s) for s in hr.reactants]
                + [self._species_to_compound(s) for s in hr.structures_above]
                + [self._species_to_compound(s) for s in hr.structures_below]
            )
            hr_u, hr_err = self._prepare(hr_c, opts) if hr_c else ([], [])
            if hr_err:
                warnings.append("顶部通用反应式部分物种未能解析，已跳过表头反应式。")
            elif len(hr_u) == len(hr_c):
                n_p = len(hr.products)
                n_r = len(hr.reactants)
                n_sa = len(hr.structures_above)
                header_scheme = ReactionStepSpec(
                    reactants=hr_u[n_p : n_p + n_r],
                    products=hr_u[:n_p],
                    reagents_above=list(hr.reagents_above),
                    conditions_below=list(hr.conditions_below),
                    yield_text=hr.yield_text,
                    arrow_type=hr.arrow_type,
                    structures_above=hr_u[n_p + n_r : n_p + n_r + n_sa],
                    structures_below=hr_u[n_p + n_r + n_sa :],
                )

        units = built.units
        self._emit("drawing", total=len(units))
        try:
            res = self._draw_scope_live(units, opts, scope_ir, out_dir, p, warnings, t0, header_reaction=header_scheme)
        except (LiveUnavailable, NotAvailable) as e:
            self.last_snapshot = None
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成底物拓展表文件再打开。")
            res = self._draw_scope_file(units, opts, scope_ir, out_dir, p, warnings, t0, header_reaction=header_scheme)
        except (WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), warnings=warnings, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)
        if res.ok:
            frag_ids = (
                list(res.report.meta.get("canvas_fragment_ids") or [])
                if res.report is not None and isinstance(res.report.meta, dict)
                else []
            )
            entities = [
                EntityRecord(
                    code=(u.mol.name or u.name or u.query or f"scope-{i+1}").strip(),
                    name=(u.query or u.name or "").strip(),
                    label=(u.mol.name or "").strip(),
                    sublabel=(u.mol.sub or "").strip(),
                    smiles=u.smiles,
                    canvas_ids=[frag_ids[i]] if i < len(frag_ids) else [],
                    kind="scope",
                )
                for i, u in enumerate(units)
            ]
            self._commit_memory_update({"entities": entities}, res.report)
        return res

    def _draw_scope_live(self, units, opts: RenderOptions, scope_ir: SubstrateScopeIR,
                         out_dir: str, p: dict, warnings: list, t0: float,
                         *, header_reaction=None) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            preferred = self._preferred_cdxml_format()
            session = DrawSession(
                port,
                preferred=preferred,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=opts.native_labels,
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.draw_scope(
                units,
                opts,
                cols=scope_ir.columns,
                title=scope_ir.title,
                header_reaction=header_reaction,
                highlight_substituents=scope_ir.highlight_substituents,
                highlight_color=scope_ir.highlight_color,
            )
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
        summary = f"底物拓展表已生成（{rep.drawn}/{rep.expected} 个）"
        if checked:
            summary += f" · 自检 {rep.checks_ok}/{checked}"
        return RunResult(rep.drawn > 0, summary, "live", rep.drawn, rep.expected,
                         rep.checks_ok, checked, elapsed, p.get("notes", ""), saved, warnings, [], rep)

    def _draw_scope_file(self, units, opts: RenderOptions, scope_ir: SubstrateScopeIR,
                         out_dir: str, p: dict, warnings: list, t0: float,
                         *, header_reaction=None) -> RunResult:
        path, xml = write_scope_file_mode(
            units,
            opts,
            out_dir,
            cols=scope_ir.columns,
            title=scope_ir.title,
            header_reaction=header_reaction,
            highlight_substituents=scope_ir.highlight_substituents,
            highlight_color=scope_ir.highlight_color,
        )
        opened = self._open_file_in_chemdraw(path)
        check_units = list(units)
        if header_reaction is not None:
            from .reactions import ReactionPathwayScheme, ReactionStepSpec, reaction_drawn_units

            hdr_scheme = (
                ReactionPathwayScheme(steps=[header_reaction])
                if isinstance(header_reaction, ReactionStepSpec)
                else header_reaction
            )
            check_units = reaction_drawn_units(hdr_scheme) + check_units
        all_checks = self.checker(check_units, xml, 0)
        checks = all_checks[-len(units):] if len(all_checks) >= len(units) else all_checks
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        summary = f"已生成底物拓展表文件 · {len(units)} 个" + (f" · 自检 {ok}/{checked}" if checked else "")
        return RunResult(True, summary, "file", len(units), len(units), ok, checked,
                         time.monotonic() - t0, p.get("notes", ""), path, warnings, [])

    # ------------------------------------------------------------ 实时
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

    def _draw_reaction_live(
        self,
        scheme,
        units,
        opts,
        out_dir,
        p,
        warnings,
        errors,
        t0,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            preferred = self._preferred_cdxml_format()
            session = DrawSession(port, preferred=preferred,
                                  on_event=lambda kind, info: self._emit(kind, **info),
                                  native_labels=opts.native_labels, checker=self.checker,
                                  backup_dir=str(pathlib.Path(out_dir) / "backups"))
            rep = session.draw_reaction(
                scheme,
                opts,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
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
        total_rxn_items = rep.drawn
        if isinstance(rep.meta, dict) and rep.meta.get("replaced_in_place"):
            summary = f"反应方程式已原地更新到 ChemDraw（共 {rep.drawn} 个单元）"
        else:
            summary = f"反应方程式已成功绘制到 ChemDraw（共 {rep.drawn} 个单元）"
        if checked:
            summary += f" · 自检 {rep.checks_ok}/{checked}"
        return RunResult(rep.drawn > 0, summary, "live", rep.drawn, total_rxn_items,
                         rep.checks_ok, checked, elapsed, p.get("notes", ""), saved, warnings, errors, rep)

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
        path, xml = write_file_mode(units, opts, out_dir)
        opened = self._open_file_in_chemdraw(path)
        checks = default_checker(units, xml, 0)
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        summary = f"已生成文件 · {len(units)} 个" + (f" · 自检 {ok}/{checked}" if checked else "")
        return RunResult(True, summary, "file", len(units), len(units), ok, checked, time.monotonic() - t0,
                         p.get("notes", ""), path, warnings, errors)

    def _draw_reaction_file(
        self,
        scheme,
        units,
        opts,
        out_dir,
        p,
        warnings,
        errors,
        t0,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> tuple[RunResult, dict]:
        path, xml = write_reaction_file_mode(scheme, opts, out_dir)
        if ir_uid:
            xml = tag_cdxml_entities(xml, ir_uid=ir_uid, kind="reaction", entity_codes=entity_codes)
            pathlib.Path(path).write_text(xml, encoding="utf-8")
        if replace_target:
            warnings.append("实时插入不可用，已生成修改后的反应式文件（无法原地替换原画布）。")
        opened = self._open_file_in_chemdraw(path)
        checks = self.checker(units, xml, 0)
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        from .reactions import plan_reaction_layout
        steps, _, _ = plan_reaction_layout(scheme, style=getattr(opts, "style", None), native_labels=opts.native_labels)
        total_rxn_items = len(steps)
        summary = f"已生成反应式文件 · {total_rxn_items} 个单元" + (f" · 自检 {ok}/{checked}" if checked else "")
        grp_ids, frag_ids, bbox = extract_canvas_ids(xml, ir_uid=ir_uid)
        file_meta = {
            "ir_uid": ir_uid,
            "replaced_in_place": False,
            "canvas_group_ids": grp_ids,
            "canvas_fragment_ids": frag_ids,
            "bbox": bbox,
        }
        return (
            RunResult(True, summary, "file", total_rxn_items, total_rxn_items, ok, checked,
                      time.monotonic() - t0, p.get("notes", ""), path, warnings, errors),
            file_meta,
        )

    def _run_cycle(
        self,
        cycle_ir: CatalyticCycleIR,
        p: dict,
        opts: RenderOptions,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
        from .cycle import (
            CatalyticCycleScheme,
            CycleBranchSpec,
            CycleBridgeSpec,
            CycleEdgeSpec,
            CycleNodeSpec,
            CycleSubLoopSpec,
            OffCycleBranchSpec,
            cycle_drawn_units,
        )
        from .ir import (
            CycleBranchIR,
            CycleBridgeIR,
            CycleEdgeIR,
            CycleNodeIR,
            CycleSubLoopIR,
            OffCycleBranchIR,
        )
        from .model import Mol2D

        unique_species: list[SpeciesIR] = []
        seen_keys: dict[tuple[str, str, bool, str], int] = {}

        def _collect(sp: SpeciesIR) -> None:
            k = self._species_key(sp)
            if k not in seen_keys:
                seen_keys[k] = len(unique_species)
                unique_species.append(sp)

        def _collect_loop(nodes: list[CycleNodeIR], edges: list[CycleEdgeIR], off_cycles: list[OffCycleBranchIR]) -> None:
            for node in nodes:
                _collect(node.species)
            for edge in edges:
                for br in edge.entering + edge.leaving:
                    for sp in br.species:
                        _collect(sp)
            for oc in off_cycles:
                for sp in oc.species:
                    _collect(sp)

        if cycle_ir.is_dual:
            for sub in cycle_ir.cycles:
                _collect_loop(sub.nodes, sub.edges, sub.off_cycle)
            for bridge in cycle_ir.bridges:
                for sp in bridge.species:
                    _collect(sp)
        else:
            _collect_loop(cycle_ir.nodes, cycle_ir.edges, cycle_ir.off_cycle)

        self._emit("resolving", total=len(unique_species))
        resolved_map: dict[tuple[str, str, bool, str], Unit] = {}
        warnings: list[str] = []
        errors: list[dict] = []

        # 逐个或批量解析；若有机金属中间体无法从 PubChem/RDKit 解析且有可读文本名称，优雅回退为文本节点
        u_list, u_err = self._prepare([self._species_to_compound(s) for s in unique_species], opts)
        if not u_err and len(u_list) == len(unique_species):
            for sp, unit in zip(unique_species, u_list):
                resolved_map[self._species_key(sp)] = unit
        else:
            for sp in unique_species:
                k = self._species_key(sp)
                one_u, one_err = self._prepare([self._species_to_compound(sp)], opts)
                if one_u and not one_err:
                    resolved_map[k] = one_u[0]
                else:
                    disp = (sp.label or sp.name or "").strip()
                    if disp and not is_raw_smiles_label(disp):
                        resolved_map[k] = Unit(
                            Mol2D([], [], name=disp),
                            smiles="",
                            source="placeholder",
                            is_placeholder=True,
                            query=sp.name,
                        )
                        warnings.append(f"“{disp}”未匹配到 2D 结构，已自动渲染为化学式文本节点。")
                    else:
                        err_msg = one_err[0]["error"] if one_err else "无法解析结构"
                        errors.append({"name": sp.name or sp.smiles or "未知", "error": err_msg})

        if errors:
            self.last_snapshot = None
            failed_names = "、".join(e.get("name") or "未知" for e in errors)
            msg = f"无法识别以下催化循环物种，已中止绘制（画布未修改）：{failed_names}。"
            return RunResult(False, msg, warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

        unit_to_sp: dict[int, tuple[SpeciesIR, str]] = {}

        def _build_loop_specs(
            nodes_ir: list[CycleNodeIR],
            edges_ir: list[CycleEdgeIR],
            off_ir: list[OffCycleBranchIR],
        ) -> tuple[
            list[CycleNodeSpec],
            list[CycleEdgeSpec],
            list[OffCycleBranchSpec],
            list[CycleNodeIR],
            list[CycleEdgeIR],
            list[OffCycleBranchIR],
        ]:
            res_nodes: list[CycleNodeIR] = []
            node_specs: list[CycleNodeSpec] = []
            for nd in nodes_ir:
                u = resolved_map[self._species_key(nd.species)]
                unit_to_sp[id(u)] = (nd.species, nd.label)
                res_nodes.append(
                    CycleNodeIR(
                        species=self._resolved_species(nd.species, u),
                        label=nd.label,
                        sublabel=nd.sublabel,
                    )
                )
                node_specs.append(
                    CycleNodeSpec(
                        unit=u,
                        outer_label=nd.label,
                        outer_sublabel=nd.sublabel,
                    )
                )

            res_edges: list[CycleEdgeIR] = []
            edge_specs: list[CycleEdgeSpec] = []
            for edge in edges_ir:
                entering_specs: list[CycleBranchSpec] = []
                resolved_entering: list[CycleBranchIR] = []
                for br in edge.entering:
                    br_units = [resolved_map[self._species_key(sp)] for sp in br.species]
                    for sp, u in zip(br.species, br_units):
                        unit_to_sp.setdefault(id(u), (sp, ""))
                    entering_specs.append(CycleBranchSpec(direction="in", units=br_units, text=br.text))
                    resolved_entering.append(
                        CycleBranchIR(
                            direction="in",
                            species=[self._resolved_species(sp, u) for sp, u in zip(br.species, br_units)],
                            text=br.text,
                        )
                    )
                leaving_specs: list[CycleBranchSpec] = []
                resolved_leaving: list[CycleBranchIR] = []
                for br in edge.leaving:
                    br_units = [resolved_map[self._species_key(sp)] for sp in br.species]
                    for sp, u in zip(br.species, br_units):
                        unit_to_sp.setdefault(id(u), (sp, ""))
                    leaving_specs.append(CycleBranchSpec(direction="out", units=br_units, text=br.text))
                    resolved_leaving.append(
                        CycleBranchIR(
                            direction="out",
                            species=[self._resolved_species(sp, u) for sp, u in zip(br.species, br_units)],
                            text=br.text,
                        )
                    )
                edge_specs.append(
                    CycleEdgeSpec(
                        label=edge.label,
                        reagents=list(edge.reagents),
                        arrow_type=edge.arrow_type,
                        entering=entering_specs,
                        leaving=leaving_specs,
                    )
                )
                res_edges.append(
                    CycleEdgeIR(
                        label=edge.label,
                        reagents=list(edge.reagents),
                        arrow_type=edge.arrow_type,
                        entering=resolved_entering,
                        leaving=resolved_leaving,
                    )
                )

            res_off: list[OffCycleBranchIR] = []
            off_specs: list[OffCycleBranchSpec] = []
            for oc in off_ir:
                oc_units = [resolved_map[self._species_key(sp)] for sp in oc.species]
                for sp, u in zip(oc.species, oc_units):
                    unit_to_sp.setdefault(id(u), (sp, oc.label))
                off_specs.append(
                    OffCycleBranchSpec(
                        node_index=int(oc.node_index),
                        units=oc_units,
                        label=oc.label,
                        sublabel=oc.sublabel,
                        arrow_type=oc.arrow_type,
                        reagents=list(oc.reagents),
                        kind=oc.kind,
                        side=oc.side,
                    )
                )
                res_off.append(
                    OffCycleBranchIR(
                        node_index=int(oc.node_index),
                        species=[self._resolved_species(sp, u) for sp, u in zip(oc.species, oc_units)],
                        label=oc.label,
                        sublabel=oc.sublabel,
                        arrow_type=oc.arrow_type,
                        reagents=list(oc.reagents),
                        kind=oc.kind,
                        side=oc.side,
                    )
                )

            return node_specs, edge_specs, off_specs, res_nodes, res_edges, res_off

        all_resolved_nodes: list[CycleNodeIR] = []
        resolved_nodes: list[CycleNodeIR] = []
        resolved_edges: list[CycleEdgeIR] = []
        resolved_off: list[OffCycleBranchIR] = []
        resolved_cycles: list[CycleSubLoopIR] = []
        resolved_bridges: list[CycleBridgeIR] = []

        if cycle_ir.is_dual:
            sub_specs: list[CycleSubLoopSpec] = []
            for sub in cycle_ir.cycles:
                ns, es, ocs, rn, re_l, roc = _build_loop_specs(sub.nodes, sub.edges, sub.off_cycle)
                all_resolved_nodes.extend(rn)
                sub_specs.append(
                    CycleSubLoopSpec(
                        id=sub.id,
                        nodes=ns,
                        edges=es,
                        direction=sub.direction,
                        center_label=sub.center_label,
                        center_sublabel=sub.center_sublabel,
                        off_cycle=ocs,
                        start_angle_deg=sub.start_angle_deg,
                    )
                )
                resolved_cycles.append(
                    CycleSubLoopIR(
                        id=sub.id,
                        nodes=rn,
                        edges=re_l,
                        direction=sub.direction,
                        center_label=sub.center_label,
                        center_sublabel=sub.center_sublabel,
                        off_cycle=roc,
                        start_angle_deg=sub.start_angle_deg,
                    )
                )
            bridge_specs: list[CycleBridgeSpec] = []
            for br in cycle_ir.bridges:
                br_units = [resolved_map[self._species_key(sp)] for sp in br.species]
                for sp, u in zip(br.species, br_units):
                    unit_to_sp.setdefault(id(u), (sp, br.label))
                bridge_specs.append(
                    CycleBridgeSpec(
                        kind=br.kind,
                        from_cycle=int(br.from_cycle),
                        from_node=int(br.from_node) if br.from_node is not None else None,
                        from_edge=br.from_edge,
                        to_cycle=int(br.to_cycle),
                        to_node=int(br.to_node) if br.to_node is not None else None,
                        to_edge=br.to_edge,
                        label=br.label,
                        reagents=list(br.reagents),
                        arrow_type=br.arrow_type,
                        units=br_units,
                        coupling_mode=br.coupling_mode,
                    )
                )
                resolved_bridges.append(
                    CycleBridgeIR(
                        kind=br.kind,
                        from_cycle=int(br.from_cycle),
                        from_node=int(br.from_node) if br.from_node is not None else None,
                        from_edge=br.from_edge,
                        to_cycle=int(br.to_cycle),
                        to_node=int(br.to_node) if br.to_node is not None else None,
                        to_edge=br.to_edge,
                        label=br.label,
                        reagents=list(br.reagents),
                        arrow_type=br.arrow_type,
                        species=[self._resolved_species(sp, u) for sp, u in zip(br.species, br_units)],
                        coupling_mode=br.coupling_mode,
                    )
                )
            scheme = CatalyticCycleScheme(
                title=cycle_ir.title,
                center_label=cycle_ir.center_label,
                center_sublabel=cycle_ir.center_sublabel,
                cycles=sub_specs,
                bridges=bridge_specs,
                color_cycles=cycle_ir.color_cycles,
            )
        else:
            ns, es, ocs, resolved_nodes, resolved_edges, resolved_off = _build_loop_specs(
                cycle_ir.nodes, cycle_ir.edges, cycle_ir.off_cycle
            )
            all_resolved_nodes.extend(resolved_nodes)
            scheme = CatalyticCycleScheme(
                nodes=ns,
                edges=es,
                direction=cycle_ir.direction,
                title=cycle_ir.title,
                center_label=cycle_ir.center_label,
                center_sublabel=cycle_ir.center_sublabel,
                off_cycle=ocs,
                color_cycles=cycle_ir.color_cycles,
            )

        drawn_units = cycle_drawn_units(scheme)
        for u in resolved_map.values():
            for w in u.warnings:
                warnings.append(f"“{u.name}”：{w}")

        ir_uid = (
            target_snapshot.uid
            if target_snapshot is not None
            else (self.session_memory.peek_next_uid() if self.session_memory is not None else "ir-1")
        )
        entity_codes: list[str] = []
        for u in drawn_units:
            sp, outer_lbl = unit_to_sp.get(id(u), (None, ""))
            code = (outer_lbl or (sp.label if sp else "") or (sp.name if sp else "") or u.name or u.query).strip()
            entity_codes.append(code)
        replace_target = (
            {
                "ir_uid": target_snapshot.uid,
                "group_ids": list(target_snapshot.canvas_group_ids),
                "bbox": target_snapshot.bbox,
            }
            if target_snapshot is not None
            else None
        )

        self._emit("drawing", total=len(scheme.all_nodes))
        file_meta: dict = {}
        try:
            res = self._draw_cycle_live(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (LiveUnavailable, NotAvailable) as e:
            self.last_snapshot = None
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成催化循环文件再打开。")
            res, file_meta = self._draw_cycle_file(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

        if res.ok:
            rep_meta = (res.report.meta if res.report is not None and isinstance(res.report.meta, dict) else file_meta)
            frag_ids = list(rep_meta.get("canvas_fragment_ids") or [])
            grp_ids = list(rep_meta.get("canvas_group_ids") or [])
            bbox = rep_meta.get("bbox")
            entities: list[EntityRecord] = []
            seen_codes: set[str] = set()
            for idx, u in enumerate(drawn_units):
                sp, outer_lbl = unit_to_sp.get(id(u), (None, ""))
                code = entity_codes[idx] or f"node-{idx+1}"
                fid = frag_ids[idx] if idx < len(frag_ids) else ""
                seen_codes.add(code.lower())
                entities.append(
                    EntityRecord(
                        code=code,
                        name=(sp.name if sp else u.query) or u.name,
                        label=outer_lbl or (sp.label if sp else "") or (u.name if _has_cjk(u.name) else ""),
                        sublabel=(sp.sublabel if sp else ""),
                        smiles=u.smiles,
                        canvas_ids=[fid] if fid else [],
                        ir_uid=ir_uid,
                        kind="cycle_node",
                        placeholder=False,
                    )
                )
            for nd in all_resolved_nodes:
                code = (nd.label or nd.species.label or nd.species.name).strip()
                if code and code.lower() not in seen_codes:
                    seen_codes.add(code.lower())
                    entities.append(
                        EntityRecord(
                            code=code,
                            name=nd.species.name,
                            label=nd.label or nd.species.label,
                            sublabel=nd.sublabel or nd.species.sublabel,
                            smiles=nd.species.smiles,
                            canvas_ids=[],
                            ir_uid=ir_uid,
                            kind="cycle_node",
                            placeholder=bool(nd.species.placeholder),
                        )
                    )
            clean_cycle = CatalyticCycleIR(
                nodes=resolved_nodes,
                edges=resolved_edges,
                direction=cycle_ir.direction,
                title=cycle_ir.title,
                center_label=cycle_ir.center_label,
                center_sublabel=cycle_ir.center_sublabel,
                off_cycle=resolved_off,
                cycles=resolved_cycles,
                bridges=resolved_bridges,
                style=cycle_ir.style,
                color_cycles=cycle_ir.color_cycles,
            )
            snap_obj = IRSnapshot(
                uid=ir_uid,
                kind="cycle",
                ir_dict=clean_cycle.to_dict(),
                canvas_group_ids=grp_ids,
                canvas_fragment_ids=frag_ids,
                bbox=tuple(bbox) if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None,
                summary=res.summary,
                request=raw_request,
            )
            self._commit_memory_update(
                {
                    "ir_snapshot": snap_obj,
                    "replaced_uid": target_snapshot.uid if target_snapshot is not None else "",
                    "entities": entities,
                },
                res.report,
            )
        return res

    def _draw_cycle_live(
        self,
        scheme,
        drawn_units,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            preferred = self._preferred_cdxml_format()
            session = DrawSession(
                port,
                preferred=preferred,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=opts.native_labels,
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.draw_cycle(
                scheme,
                opts,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
            self.last_snapshot = getattr(rep, "snapshot", None) or getattr(session, "last_snapshot", None)
            self._save_preferred_format(session, fmt)
            saved = self._save_copy(port, out_dir)
        finally:
            self._close_port(port)

        warnings = warnings + rep.warnings
        bad = [(u.name, c) for u, c in zip(drawn_units, rep.checks) if c.get("status") not in ("ok", "unverified")]
        for name, c in bad:
            warnings.append(f"“{name}”自检未通过：{c.get('detail') or c.get('status')}")
        checked = sum(1 for c in rep.checks if c.get("status") != "unverified")
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        dir_text = "顺时针" if scheme.direction == "cw" else "逆时针"
        replaced = isinstance(rep.meta, dict) and rep.meta.get("replaced_in_place")
        if getattr(scheme, "is_dual", False):
            n0 = len(scheme.cycles[0].nodes)
            n1 = len(scheme.cycles[1].nodes)
            nb = len(scheme.bridges)
            action_txt = "原地更新" if replaced else "成功绘制"
            summary = f"双催化循环已{action_txt}到 ChemDraw（{n0}+{n1} 节点 · {nb} 桥接）"
        elif replaced:
            summary = f"催化循环已原地更新到 ChemDraw（{len(scheme.nodes)} 节点 · {dir_text}）"
        else:
            summary = f"催化循环已成功绘制到 ChemDraw（{len(scheme.nodes)} 节点 · {dir_text}）"
        if checked:
            summary += f" · 自检 {rep.checks_ok}/{checked}"
        return RunResult(
            rep.drawn > 0,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            rep.checks_ok,
            checked,
            elapsed,
            p.get("notes", ""),
            saved,
            warnings,
            errors,
            rep,
        )

    def _draw_cycle_file(
        self,
        scheme,
        drawn_units,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> tuple[RunResult, dict]:
        from .cycle import plan_catalytic_cycle
        path, xml = write_cycle_file_mode(scheme, opts, out_dir)
        if ir_uid:
            xml = tag_cdxml_entities(xml, ir_uid=ir_uid, kind="cycle", entity_codes=entity_codes)
            pathlib.Path(path).write_text(xml, encoding="utf-8")
        if replace_target:
            warnings.append("实时插入不可用，已生成修改后的催化循环文件（无法原地替换原画布）。")
        opened = self._open_file_in_chemdraw(path)
        checks = self.checker(drawn_units, xml, 0) if drawn_units else []
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        layout = plan_catalytic_cycle(scheme, style=getattr(opts, "style", None), native_labels=opts.native_labels)
        warnings = warnings + layout.warnings
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        total_nodes = len(scheme.all_nodes)
        if getattr(scheme, "is_dual", False):
            n0 = len(scheme.cycles[0].nodes)
            n1 = len(scheme.cycles[1].nodes)
            summary = f"已生成双催化循环文件 · {n0}+{n1} 节点" + (f" · 自检 {ok}/{checked}" if checked else "")
        else:
            summary = f"已生成催化循环文件 · {total_nodes} 节点" + (f" · 自检 {ok}/{checked}" if checked else "")
        grp_ids, frag_ids, bbox = extract_canvas_ids(xml, ir_uid=ir_uid)
        file_meta = {
            "ir_uid": ir_uid,
            "replaced_in_place": False,
            "canvas_group_ids": grp_ids,
            "canvas_fragment_ids": frag_ids,
            "bbox": bbox,
        }
        return (
            RunResult(
                True,
                summary,
                "file",
                total_nodes,
                total_nodes,
                ok,
                checked,
                time.monotonic() - t0,
                p.get("notes", ""),
                path,
                warnings,
                errors,
            ),
            file_meta,
        )

    # ------------------------------------------------------------ 反应机理与基元步排版
    def _run_mechanism(
        self,
        mech_ir: MechanismIR,
        p: dict,
        opts: RenderOptions,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
        from .chem2d import depict_mechanism_smiles
        from .coord_templates import build_coord_template, resolve_coord_template_spec
        from .ir import CurvedArrowEndpointIR, CurvedArrowIR, MechAnnotationIR, MechStageIR, PartialBondIR
        from .mechanism import (
            MechAnnotationSpec,
            MechArrowSpec,
            MechCurvedArrowEndpoint,
            MechCurvedArrowSpec,
            MechanismScheme,
            MechStageSpec,
            align_resonance_units,
            mechanism_drawn_units,
        )
        from .model import Mol2D

        preset = get_style(getattr(opts, "style", None))
        warnings: list[str] = []
        errors: list[dict] = []

        def _sp_coord_template(st: MechStageIR, sp: SpeciesIR) -> tuple[str, dict, str]:
            explicit_tpl = (sp.coord_template or st.coord_template or "").strip()
            explicit_params = dict(st.template_params or {})
            explicit_params.update(dict(sp.template_params or {}))
            if explicit_tpl:
                return resolve_coord_template_spec(
                    explicit_tpl,
                    explicit_params,
                    name=sp.name or st.label,
                    label=sp.label or st.label,
                    smiles=sp.smiles,
                    request=raw_request,
                )
            if st.kind == "species" and not st.partial_bonds and not st.curved_arrows:
                return resolve_coord_template_spec(
                    "",
                    {},
                    name=sp.name or st.label,
                    label=sp.label or st.label,
                    smiles=sp.smiles,
                    request=raw_request,
                )
            return "", {}, ""

        def _is_placeholder_sp(sp: SpeciesIR, st: MechStageIR | None = None) -> bool:
            if st is not None and _sp_coord_template(st, sp)[0]:
                return False
            return bool(sp.placeholder and not sp.smiles and not sp.coord_template)

        def _should_merge_ts_stage(st: MechStageIR) -> bool:
            if st.kind != "ts" or not st.partial_bonds:
                return False
            return sum(1 for sp in st.species if not _is_placeholder_sp(sp, st)) >= 2

        _METAL_CATION_Z = frozenset({
            3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 55, 56, 72,
            73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
        })

        def _is_metal_salt_ion_pair(parts: list[str]) -> bool:
            try:
                from rdkit import Chem

                mols = [Chem.MolFromSmiles(seg) for seg in parts]
                if any(m is None for m in mols):
                    return False
                charges = [sum(a.GetFormalCharge() for a in m.GetAtoms()) for m in mols]
                if sum(charges) != 0 or any(q == 0 for q in charges):
                    return False
                return any(
                    m.GetNumAtoms() == 1
                    and m.GetAtomWithIdx(0).GetAtomicNum() in _METAL_CATION_Z
                    and m.GetAtomWithIdx(0).GetFormalCharge() > 0
                    for m in mols
                )
            except ImportError:
                return bool(re.search(r"\[(?:Na|K|Li|Cs|Mg|Ca|Ba|Zn|Cu|Ag|Fe|Al)\+\d*\]", ".".join(parts)))

        def _split_dot_species_parts(st: MechStageIR, sp: SpeciesIR) -> list[str] | None:
            if st.kind != "species" or st.partial_bonds or _is_placeholder_sp(sp, st):
                return None
            raw_smi = (sp.smiles or "").strip()
            if "." not in raw_smi:
                return None
            parts = [seg.strip() for seg in raw_smi.split(".") if seg.strip()]
            if len(parts) < 2:
                return None
            try:
                from rdkit import Chem

                if any(Chem.MolFromSmiles(seg) is None for seg in parts):
                    return None
            except ImportError:
                pass
            has_atom_map = bool(re.search(r":\d+\]", raw_smi))
            lbl_candidates = (sp.name or "", sp.label or "", st.label or "", st.sublabel or "")
            has_plus_sep = any(re.search(r"\s\+\s", txt) for txt in lbl_candidates if txt)
            if not has_atom_map and not has_plus_sep and _is_metal_salt_ion_pair(parts):
                return None
            return parts

        effective_stages: list[MechStageIR] = []
        for st in mech_ir.stages:
            if st.kind != "species" or st.partial_bonds:
                effective_stages.append(st)
                continue
            expanded_species: list[SpeciesIR] = []
            old_to_new_indices: dict[int, list[int]] = {}
            did_split = False
            for sp_idx, sp in enumerate(st.species):
                parts = _split_dot_species_parts(st, sp)
                if not parts:
                    old_to_new_indices[sp_idx] = [len(expanded_species)]
                    expanded_species.append(sp)
                    continue
                did_split = True
                raw_names: list[str] = []
                for cand_txt in (sp.name, sp.label):
                    cand_parts = [x.strip() for x in re.split(r"\s+\+\s+", (cand_txt or "").strip()) if x.strip()]
                    if len(cand_parts) == len(parts):
                        raw_names = cand_parts
                        break
                new_idxs: list[int] = []
                for j, part_smi in enumerate(parts):
                    part_name = raw_names[j] if raw_names else (f"{sp.name} ({j + 1})" if sp.name else "")
                    new_idxs.append(len(expanded_species))
                    expanded_species.append(
                        SpeciesIR(
                            name=part_name,
                            smiles=part_smi,
                            label="",
                            sublabel="",
                            placeholder=False,
                        )
                    )
                old_to_new_indices[sp_idx] = new_idxs
            if not did_split:
                effective_stages.append(st)
                continue
            new_annotations: list[MechAnnotationIR] = []
            for an in st.annotations:
                target_idx: int | None = None
                if an.atom_map > 0:
                    am_pat = re.compile(rf":{an.atom_map}\]")
                    for e_idx, esp in enumerate(expanded_species):
                        if am_pat.search(esp.smiles or ""):
                            target_idx = e_idx
                            break
                if target_idx is None:
                    mapped = old_to_new_indices.get(an.species_index)
                    target_idx = mapped[0] if mapped else 0
                new_annotations.append(
                    MechAnnotationIR(
                        symbol=an.symbol,
                        atom_map=an.atom_map,
                        species_index=target_idx,
                        position=an.position,
                    )
                )
            def _remap_split_ep(ep: CurvedArrowEndpointIR) -> CurvedArrowEndpointIR:
                new_sp = ep.species_index
                if new_sp is not None:
                    mapped = old_to_new_indices.get(new_sp)
                    if not mapped:
                        new_sp = None
                    elif len(mapped) == 1:
                        new_sp = mapped[0]
                    else:
                        found_idx: int | None = None
                        if ep.atom_map > 0:
                            pat = re.compile(rf":{ep.atom_map}\]")
                            for e_idx in mapped:
                                if pat.search(expanded_species[e_idx].smiles or ""):
                                    found_idx = e_idx
                                    break
                        elif ep.bond_maps is not None:
                            p1 = re.compile(rf":{ep.bond_maps[0]}\]")
                            p2 = re.compile(rf":{ep.bond_maps[1]}\]")
                            for e_idx in mapped:
                                smi_e = expanded_species[e_idx].smiles or ""
                                if p1.search(smi_e) and p2.search(smi_e):
                                    found_idx = e_idx
                                    break
                        new_sp = found_idx
                return CurvedArrowEndpointIR(
                    kind=ep.kind,
                    atom_map=ep.atom_map,
                    bond_maps=ep.bond_maps,
                    smarts=ep.smarts,
                    smarts_index=ep.smarts_index,
                    smarts_index2=ep.smarts_index2,
                    site=ep.site,
                    species_index=new_sp,
                    occurrence=ep.occurrence,
                )

            new_curved_arrows = [
                CurvedArrowIR(
                    from_ep=_remap_split_ep(ca.from_ep),
                    to_ep=_remap_split_ep(ca.to_ep),
                    electrons=ca.electrons,
                    arrow_head=ca.arrow_head,
                    side=ca.side,
                    curvature=ca.curvature,
                    label=ca.label,
                )
                for ca in st.curved_arrows
            ]
            effective_stages.append(
                MechStageIR(
                    id=st.id,
                    kind=st.kind,
                    species=expanded_species,
                    label=st.label,
                    sublabel=st.sublabel,
                    partial_bonds=list(st.partial_bonds),
                    annotations=new_annotations,
                    curved_arrows=new_curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=dict(st.template_params),
                )
            )

        # 收集所有普通物种，先批量离线/本地准备
        standard_items: list[tuple[SpeciesIR, tuple[str, str, bool, str, str]]] = []
        seen_std: set[tuple[str, str, bool, str, str]] = set()
        for st in effective_stages:
            merge_ts = _should_merge_ts_stage(st)
            is_res_stage = (st.kind == "resonance")
            for sp_idx, sp in enumerate(st.species):
                tpl_name, _, _ = _sp_coord_template(st, sp)
                if tpl_name:
                    continue
                if _is_placeholder_sp(sp, st):
                    continue
                has_pbs = merge_ts or any(pb.species_index == sp_idx for pb in st.partial_bonds)
                is_res_with_smiles = bool(is_res_stage and sp.smiles)
                needs_ts_depict = bool(sp.smiles and (has_pbs or ":" in sp.smiles or is_res_with_smiles))
                if not needs_ts_depict and sp.smiles and not sp.placeholder:
                    try:
                        from rdkit import Chem
                        if Chem.MolFromSmiles(sp.smiles) is None:
                            needs_ts_depict = True
                    except ImportError:
                        pass
                if not needs_ts_depict:
                    k = self._species_key(sp)
                    if k not in seen_std:
                        seen_std.add(k)
                        standard_items.append((sp, k))

        resolved_std: dict[tuple[str, str, bool, str, str], Unit] = {}
        if standard_items:
            std_units, std_errs = self._prepare([self._species_to_compound(sp) for sp, _ in standard_items], opts)
            if std_errs:
                for er in std_errs:
                    warnings.append(f"物种“{er.get('name', '?')}”解析失败：{er.get('error', '')}")
                errors.extend(std_errs)
            if len(std_units) == len(standard_items):
                for (_, k), u in zip(standard_items, std_units):
                    resolved_std[k] = u
            else:
                for sp, k in standard_items:
                    if sp.name:
                        for u in std_units:
                            if u.query == sp.name:
                                resolved_std[k] = u
                                break

        resolved_stages: list[MechStageIR] = []
        stage_specs: list[MechStageSpec] = []
        unit_to_sp: dict[int, tuple[SpeciesIR, str]] = {}

        for st in effective_stages:
            st_units: list[Unit] = []
            st_resolved_sps: list[SpeciesIR] = []
            if _should_merge_ts_stage(st):
                merged_smiles_parts: list[str] = []
                merged_name_parts: list[str] = []
                merged_sub = st.sublabel or ""
                placeholder_items: list[tuple[int, SpeciesIR]] = []
                old_to_new_idx: dict[int, int] = {}

                for sp_idx, sp in enumerate(st.species):
                    if _is_placeholder_sp(sp):
                        placeholder_items.append((sp_idx, sp))
                        continue
                    sp_smiles = sp.smiles.strip()
                    if not sp_smiles:
                        u_std = resolved_std.get(self._species_key(sp))
                        if u_std is None or u_std.is_placeholder or not u_std.smiles:
                            self.last_snapshot = None
                            return RunResult(
                                False,
                                f"机理物种“{sp.name or sp.label or '?'}”解析失败，请提供准确名称或 SMILES。",
                                warnings=warnings,
                                errors=errors,
                                notes=p.get("notes", ""),
                                elapsed=time.monotonic() - t0,
                            )
                        sp_smiles = u_std.smiles.strip()
                    merged_smiles_parts.append(sp_smiles)
                    old_to_new_idx[sp_idx] = 0
                    part_lbl = (sp.label or sp.name or "").strip()
                    if part_lbl and not is_raw_smiles_label(part_lbl):
                        merged_name_parts.append(part_lbl)
                    if not merged_sub and sp.sublabel:
                        merged_sub = sp.sublabel

                merged_smiles = ".".join(merged_smiles_parts)
                all_pbs = [(pb.a_map, pb.b_map, pb.kind) for pb in st.partial_bonds]
                merged_name = st.label or " + ".join(merged_name_parts) or "TS"
                disp_name = merged_name if merged_name and not is_raw_smiles_label(merged_name) else ""
                try:
                    dep = depict_mechanism_smiles(
                        merged_smiles,
                        partial_bonds=all_pbs,
                        name=disp_name,
                        sub=merged_sub,
                        bond_length=preset.bond_length,
                    )
                except Exception as e:
                    errors.append({"name": merged_name or merged_smiles, "error": str(e)})
                    self.last_snapshot = None
                    return RunResult(
                        False,
                        f"机理物种“{merged_name or '?'}”解析失败：{e}",
                        warnings=warnings,
                        errors=errors,
                        notes=p.get("notes", ""),
                        elapsed=time.monotonic() - t0,
                    )

                merged_sp = SpeciesIR(
                    name=merged_name,
                    smiles=merged_smiles,
                    label=st.label or "",
                    sublabel=merged_sub,
                    placeholder=False,
                )
                u_ts = Unit(
                    dep.mol2d,
                    merged_smiles,
                    "mechanism",
                    "",
                    None,
                    [],
                    is_placeholder=False,
                    query=merged_name,
                )
                st_units.append(u_ts)
                st_resolved_sps.append(merged_sp)
                unit_to_sp[id(u_ts)] = (merged_sp, st.label)

                for ph_old_idx, ph_sp in placeholder_items:
                    lbl = ph_sp.label or ph_sp.name or "Species"
                    u_ph = Unit(Mol2D([], [], name=lbl), "", "placeholder", "", None, [], is_placeholder=True, query=ph_sp.name)
                    old_to_new_idx[ph_old_idx] = len(st_units)
                    st_units.append(u_ph)
                    st_resolved_sps.append(ph_sp)
                    unit_to_sp[id(u_ph)] = (ph_sp, st.label)

                st_ann_ir = [
                    MechAnnotationIR(
                        symbol=an.symbol,
                        atom_map=an.atom_map,
                        species_index=0 if len(st_units) == 1 else old_to_new_idx.get(an.species_index, 0),
                        position=an.position,
                    )
                    for an in st.annotations
                ]
                st_pb_ir = [
                    PartialBondIR(
                        a_map=pb.a_map,
                        b_map=pb.b_map,
                        kind=pb.kind,
                        species_index=0,
                    )
                    for pb in st.partial_bonds
                ]
                def _remap_ep(ep: CurvedArrowEndpointIR) -> CurvedArrowEndpointIR:
                    new_sp = None
                    if ep.species_index is not None:
                        new_sp = 0 if len(st_units) == 1 else old_to_new_idx.get(ep.species_index, 0)
                    return CurvedArrowEndpointIR(
                        kind=ep.kind,
                        atom_map=ep.atom_map,
                        bond_maps=ep.bond_maps,
                        smarts=ep.smarts,
                        smarts_index=ep.smarts_index,
                        smarts_index2=ep.smarts_index2,
                        site=ep.site,
                        species_index=new_sp,
                        occurrence=ep.occurrence,
                    )
                st_ca_ir = [
                    CurvedArrowIR(
                        from_ep=_remap_ep(ca.from_ep),
                        to_ep=_remap_ep(ca.to_ep),
                        electrons=ca.electrons,
                        arrow_head=ca.arrow_head,
                        side=ca.side,
                        curvature=ca.curvature,
                        label=ca.label,
                    )
                    for ca in st.curved_arrows
                ]
            else:
                for sp_idx, sp in enumerate(st.species):
                    pbs_for_sp = [
                        (pb.a_map, pb.b_map, pb.kind)
                        for pb in st.partial_bonds
                        if pb.species_index == sp_idx
                    ]
                    has_map_smiles = bool(sp.smiles and ":" in sp.smiles)
                    is_res_with_smiles = bool(st.kind == "resonance" and sp.smiles)
                    use_mech_depict = bool(pbs_for_sp or has_map_smiles or is_res_with_smiles)
                    if not use_mech_depict and sp.smiles and not sp.placeholder:
                        try:
                            from rdkit import Chem
                            if Chem.MolFromSmiles(sp.smiles) is None:
                                use_mech_depict = True
                        except ImportError:
                            pass

                    def _rescue_pentavalent_carbon_ts(raw_smi: str) -> tuple[str, list[tuple[int, int, str]]] | None:
                        """拦截五配位实键碳 SN2 过渡态（如 [OH:1][CH3:2][Br:3] 或 OC(H)(H)(H)Br），
                        自动识别亲核体与离去基并转为水平虚线 partial_bonds（forming/breaking）。"""
                        try:
                            from rdkit import Chem
                        except ImportError:
                            return None
                        raw_m = Chem.MolFromSmiles(raw_smi, sanitize=False)
                        if raw_m is None:
                            return None
                        try:
                            raw_m.UpdatePropertyCache(strict=False)
                        except Exception:
                            pass
                        rw_m = Chem.RWMol(raw_m)
                        target_c = None
                        for a in rw_m.GetAtoms():
                            if a.GetAtomicNum() != 6:
                                continue
                            deg = a.GetDegree()
                            tot_coord = deg + a.GetTotalNumHs()
                            if deg >= 5 or tot_coord >= 5:
                                target_c = a
                                break
                        if target_c is None:
                            return None
                        heavy_nbrs = [nb for nb in target_c.GetNeighbors() if nb.GetAtomicNum() > 1]
                        if len(heavy_nbrs) < 2:
                            return None

                        def _axial_score(at) -> tuple[int, int]:
                            z = at.GetAtomicNum()
                            # 优先将卤素/氧/氮/硫/磷/氰基选为轴向亲核/离去基
                            is_het = 1 if z in (7, 8, 9, 15, 16, 17, 35, 53) else 0
                            if not is_het and z == 6:
                                if any(
                                    b.GetBondTypeAsDouble() >= 3.0 and b.GetOtherAtom(at).GetAtomicNum() == 7
                                    for b in at.GetBonds()
                                ):
                                    is_het = 1
                            lg_rank = {53: 90, 35: 80, 17: 70, 9: 60, 8: 40, 16: 35, 7: 30, 6: 25}.get(z, 10)
                            if z == 8 and any(n2.GetAtomicNum() == 16 for n2 in at.GetNeighbors()):
                                lg_rank = 75
                            return (is_het, lg_rank)

                        cands = sorted(heavy_nbrs, key=lambda at: (_axial_score(at)[0], _axial_score(at)[1]), reverse=True)[:2]
                        a_hi, a_lo = cands[0], cands[1]
                        if _axial_score(a_hi)[1] > _axial_score(a_lo)[1]:
                            lg_at, nuc_at = a_hi, a_lo
                        elif _axial_score(a_lo)[1] > _axial_score(a_hi)[1]:
                            lg_at, nuc_at = a_lo, a_hi
                        else:
                            nuc_at, lg_at = (a_lo, a_hi) if a_lo.GetIdx() < a_hi.GetIdx() else (a_hi, a_lo)

                        used_maps = {a.GetAtomMapNum() for a in rw_m.GetAtoms() if a.GetAtomMapNum() > 0}
                        next_m = 1

                        def _ensure_map(at) -> int:
                            nonlocal next_m
                            cur = at.GetAtomMapNum()
                            if cur > 0:
                                return cur
                            while next_m in used_maps:
                                next_m += 1
                            used_maps.add(next_m)
                            at.SetAtomMapNum(next_m)
                            return next_m

                        nuc_map = _ensure_map(nuc_at)
                        c_map = _ensure_map(target_c)
                        lg_map = _ensure_map(lg_at)
                        return (
                            Chem.MolToSmiles(rw_m),
                            [(nuc_map, c_map, "forming"), (c_map, lg_map, "breaking")],
                        )

                    sp_smiles_eff = sp.smiles
                    if st.kind == "ts" and not pbs_for_sp and sp_smiles_eff and not sp.placeholder:
                        rescued = _rescue_pentavalent_carbon_ts(sp_smiles_eff)
                        if rescued is not None:
                            sp_smiles_eff, pbs_for_sp = rescued
                            use_mech_depict = True

                    tpl_name, tpl_params, clean_cap = _sp_coord_template(st, sp)
                    if st.kind == "ts" and tpl_name == "trigonal_bipyramid":
                        c_sym = str(tpl_params.get("center") or tpl_params.get("metal") or "C").strip()
                        if c_sym == "C":
                            if sp_smiles_eff and not sp.placeholder:
                                if not pbs_for_sp:
                                    rescued = _rescue_pentavalent_carbon_ts(sp_smiles_eff)
                                    if rescued is not None:
                                        sp_smiles_eff, pbs_for_sp = rescued
                                if pbs_for_sp:
                                    use_mech_depict = True
                                    tpl_name = ""
                            if tpl_name:
                                tpl_params = {
                                    **tpl_params,
                                    "center": "C",
                                    "axial": "horizontal",
                                    "axial_display": "Dash",
                                }
                    if tpl_name:
                        try:
                            disp_name = clean_cap or sp.label or sp.name or st.label
                            build_tpl_key = (
                                "sn2_tbp"
                                if (st.kind == "ts" and tpl_name == "trigonal_bipyramid" and str(tpl_params.get("center") or "C").strip() == "C")
                                else tpl_name
                            )
                            mol_tpl = build_coord_template(
                                build_tpl_key,
                                tpl_params,
                                bond_length=preset.bond_length,
                                name=disp_name if disp_name and not is_raw_smiles_label(disp_name) else "",
                                sub=sp.sublabel or st.sublabel,
                            )
                            u = Unit(
                                mol_tpl,
                                "",
                                f"coord:{tpl_name}",
                                "",
                                None,
                                [],
                                is_placeholder=False,
                                query=sp.name or disp_name or tpl_name,
                            )
                            st_units.append(u)
                            st_resolved_sps.append(
                                SpeciesIR(
                                    name=sp.name or disp_name,
                                    smiles="",
                                    label=disp_name if (sp.label or clean_cap) else sp.label,
                                    sublabel=sp.sublabel,
                                    placeholder=False,
                                    coord_template=tpl_name,
                                    template_params=dict(tpl_params),
                                )
                            )
                            unit_to_sp[id(u)] = (st_resolved_sps[-1], clean_cap or st.label)
                            continue
                        except Exception as e:
                            errors.append({"name": sp.name or tpl_name, "error": str(e)})
                            self.last_snapshot = None
                            return RunResult(
                                False,
                                f"配位/构象模板“{tpl_name}”构建失败：{e}",
                                warnings=warnings,
                                errors=errors,
                                notes=p.get("notes", ""),
                                elapsed=time.monotonic() - t0,
                            )

                    if sp.placeholder and not sp_smiles_eff and not sp.coord_template:
                        lbl = sp.label or sp.name or "Species"
                        u = Unit(Mol2D([], [], name=lbl), "", "placeholder", "", None, [], is_placeholder=True, query=sp.name)
                        st_units.append(u)
                        st_resolved_sps.append(sp)
                        unit_to_sp[id(u)] = (sp, st.label)
                        continue

                    if use_mech_depict and sp_smiles_eff:
                        try:
                            disp_name = sp.label or sp.name
                            dep = depict_mechanism_smiles(
                                sp_smiles_eff,
                                partial_bonds=pbs_for_sp,
                                name=disp_name if disp_name and not is_raw_smiles_label(disp_name) else "",
                                sub=sp.sublabel,
                                bond_length=preset.bond_length,
                            )
                            u = Unit(
                                dep.mol2d,
                                sp_smiles_eff,
                                "mechanism",
                                "",
                                None,
                                [],
                                is_placeholder=False,
                                query=sp.name or disp_name,
                            )
                            st_units.append(u)
                            st_resolved_sps.append(sp)
                            unit_to_sp[id(u)] = (sp, st.label)
                            continue
                        except Exception as e:
                            errors.append({"name": sp.name or sp.label or sp.smiles, "error": str(e)})
                            self.last_snapshot = None
                            return RunResult(
                                False,
                                f"机理物种“{sp.name or sp.label or '?'}”解析失败：{e}",
                                warnings=warnings,
                                errors=errors,
                                notes=p.get("notes", ""),
                                elapsed=time.monotonic() - t0,
                            )

                    k = self._species_key(sp)
                    u = resolved_std.get(k)
                    if u is None:
                        self.last_snapshot = None
                        return RunResult(
                            False,
                            f"机理物种“{sp.name or sp.label or '?'}”解析失败，请提供准确名称或 SMILES。",
                            warnings=warnings,
                            errors=errors,
                            notes=p.get("notes", ""),
                            elapsed=time.monotonic() - t0,
                        )
                    st_units.append(u)
                    st_resolved_sps.append(self._resolved_species(sp, u))
                    unit_to_sp[id(u)] = (st_resolved_sps[-1], st.label)

                if st.kind == "resonance" and len(st_units) >= 2:
                    aligned_units = align_resonance_units(st_units)
                    for old_u, new_u in zip(st_units, aligned_units):
                        if id(new_u) != id(old_u) and id(old_u) in unit_to_sp:
                            unit_to_sp[id(new_u)] = unit_to_sp[id(old_u)]
                    st_units = aligned_units

                st_ann_ir = list(st.annotations)
                st_pb_ir = list(st.partial_bonds)
                st_ca_ir = list(st.curved_arrows)

            ann_specs = [
                MechAnnotationSpec(
                    symbol=an.symbol,
                    atom_map=an.atom_map,
                    species_index=an.species_index,
                    position=an.position,
                )
                for an in st_ann_ir
            ]

            def _ep_to_spec(ep: CurvedArrowEndpointIR) -> MechCurvedArrowEndpoint:
                return MechCurvedArrowEndpoint(
                    kind=ep.kind,
                    atom_map=ep.atom_map,
                    bond_maps=ep.bond_maps,
                    smarts=ep.smarts,
                    smarts_index=ep.smarts_index,
                    smarts_index2=ep.smarts_index2,
                    site=ep.site,
                    species_index=ep.species_index,
                    occurrence=ep.occurrence,
                )

            ca_specs = [
                MechCurvedArrowSpec(
                    from_ep=_ep_to_spec(ca.from_ep),
                    to_ep=_ep_to_spec(ca.to_ep),
                    electrons=ca.electrons,
                    arrow_head=ca.arrow_head,
                    side=ca.side,
                    curvature=ca.curvature,
                    label=ca.label,
                )
                for ca in st_ca_ir
            ]
            stage_label = st.label
            if (
                len(st_units) == 1
                and getattr(st_units[0].mol, "coord_tag", "")
                and st_units[0].mol.name
                and (
                    not stage_label
                    or (stage_label.startswith("[") and stage_label.endswith("]"))
                    or "（标" in stage_label
                    or "(标" in stage_label
                    or "ax/eq" in stage_label.lower()
                )
            ):
                stage_label = st_units[0].mol.name
            eff_stage_tpl = st.coord_template or (
                st_resolved_sps[0].coord_template if len(st_resolved_sps) == 1 else ""
            )
            eff_stage_tp = dict(st.template_params or {}) or (
                dict(st_resolved_sps[0].template_params or {}) if len(st_resolved_sps) == 1 else {}
            )
            stage_specs.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=st_units,
                    label=stage_label,
                    sublabel=st.sublabel,
                    annotations=ann_specs,
                    curved_arrows=ca_specs,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=eff_stage_tpl,
                    template_params=eff_stage_tp,
                )
            )
            resolved_stages.append(
                MechStageIR(
                    id=st.id,
                    kind=st.kind,
                    species=st_resolved_sps,
                    label=stage_label,
                    sublabel=st.sublabel,
                    partial_bonds=st_pb_ir,
                    annotations=st_ann_ir,
                    curved_arrows=st_ca_ir,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=eff_stage_tpl,
                    template_params=eff_stage_tp,
                )
            )

        # 防误画反应箭头：无反应动词的多配合物/构象独立展示若误落入 draw_mechanism 并被自动串联裸单箭头，自动切换为无箭头 gallery
        eff_layout = mech_ir.layout
        eff_arrows_ir = list(mech_ir.arrows)
        all_plain_coord = (
            len(stage_specs) >= 2
            and all(
                st_s.kind == "species"
                and not st_s.curved_arrows
                and (bool(st_s.coord_template) or any(bool(getattr(u.mol, "coord_tag", "")) for u in st_s.units))
                for st_s in stage_specs
            )
        )
        all_bare_arrows = all(
            ar.arrow_type == "single" and not ar.reagents_above and not ar.conditions_below and not ar.yield_text
            for ar in eff_arrows_ir
        )
        prompt_text = f"{raw_request} {mech_ir.title}".strip()
        has_rxn_verbs = bool(_MECH_REACTION_VERB_RE.search(prompt_text))
        if eff_layout == "gallery":
            eff_arrows_ir = []
        elif all_plain_coord and all_bare_arrows and not has_rxn_verbs:
            eff_layout = "gallery"
            eff_arrows_ir = []

        arrow_specs = [
            MechArrowSpec(
                from_stage=ar.from_stage,
                to_stage=ar.to_stage,
                arrow_type=ar.arrow_type,
                reagents_above=list(ar.reagents_above),
                conditions_below=list(ar.conditions_below),
                yield_text=ar.yield_text,
                branch=ar.branch,
            )
            for ar in eff_arrows_ir
        ]
        eff_expand_walden_3d = bool(getattr(mech_ir, "expand_walden_3d", False)) or bool(
            _WALDEN_3D_CUE_RE.search(prompt_text)
        )
        scheme = MechanismScheme(
            stages=stage_specs,
            arrows=arrow_specs,
            layout=eff_layout,
            title=mech_ir.title,
            charge_style=mech_ir.charge_style,
            expand_walden_3d=eff_expand_walden_3d,
        )
        drawn_units = mechanism_drawn_units(scheme)

        ir_uid = (
            target_snapshot.uid
            if target_snapshot is not None
            else (self.session_memory.peek_next_uid() if self.session_memory is not None else "ir-1")
        )
        entity_codes: list[str] = []
        for u in drawn_units:
            sp, st_lbl = unit_to_sp.get(id(u), (None, ""))
            code = (st_lbl or (sp.label if sp else "") or (sp.name if sp else "") or u.name or u.query).strip()
            entity_codes.append(code)
        replace_target = (
            {
                "ir_uid": target_snapshot.uid,
                "group_ids": list(target_snapshot.canvas_group_ids),
                "bbox": target_snapshot.bbox,
            }
            if target_snapshot is not None
            else None
        )

        self._emit("drawing", total=len(scheme.stages))
        file_meta: dict = {}
        try:
            res = self._draw_mechanism_live(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (LiveUnavailable, NotAvailable) as e:
            self.last_snapshot = None
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成机理文件再打开。")
            res, file_meta = self._draw_mechanism_file(
                scheme,
                drawn_units,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
        except (WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(
                False,
                str(e),
                warnings=warnings,
                errors=errors,
                notes=p.get("notes", ""),
                elapsed=time.monotonic() - t0,
            )

        if res.ok:
            rep_meta = (res.report.meta if res.report is not None and isinstance(res.report.meta, dict) else file_meta)
            frag_ids = list(rep_meta.get("canvas_fragment_ids") or [])
            grp_ids = list(rep_meta.get("canvas_group_ids") or [])
            bbox = rep_meta.get("bbox")
            entities: list[EntityRecord] = []
            seen_codes: set[str] = set()
            for idx, u in enumerate(drawn_units):
                sp, st_lbl = unit_to_sp.get(id(u), (None, ""))
                code = entity_codes[idx] or f"stage-{idx + 1}"
                fid = frag_ids[idx] if idx < len(frag_ids) else ""
                seen_codes.add(code.lower())
                entities.append(
                    EntityRecord(
                        code=code,
                        name=(sp.name if sp else u.query) or u.name,
                        label=st_lbl or (sp.label if sp else ""),
                        sublabel=(sp.sublabel if sp else ""),
                        smiles=u.smiles,
                        canvas_ids=[fid] if fid else [],
                        ir_uid=ir_uid,
                        kind="mechanism_stage",
                        placeholder=False,
                    )
                )
            for st in resolved_stages:
                for sp in st.species:
                    code = (st.label or sp.label or sp.name).strip()
                    if code and code.lower() not in seen_codes:
                        seen_codes.add(code.lower())
                        entities.append(
                            EntityRecord(
                                code=code,
                                name=sp.name,
                                label=st.label or sp.label,
                                sublabel=st.sublabel or sp.sublabel,
                                smiles=sp.smiles,
                                canvas_ids=[],
                                ir_uid=ir_uid,
                                kind="mechanism_stage",
                                placeholder=bool(sp.placeholder),
                            )
                        )
            clean_mech = MechanismIR(
                stages=resolved_stages,
                arrows=list(eff_arrows_ir),
                layout=eff_layout,
                title=mech_ir.title,
                style=mech_ir.style,
                charge_style=mech_ir.charge_style,
                expand_walden_3d=eff_expand_walden_3d,
            )
            snap_obj = IRSnapshot(
                uid=ir_uid,
                kind="mechanism",
                ir_dict=clean_mech.to_dict(),
                canvas_group_ids=grp_ids,
                canvas_fragment_ids=frag_ids,
                bbox=tuple(bbox) if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None,
                summary=res.summary,
                request=raw_request,
            )
            self._commit_memory_update(
                {
                    "ir_snapshot": snap_obj,
                    "replaced_uid": target_snapshot.uid if target_snapshot is not None else "",
                    "entities": entities,
                },
                res.report,
            )
        return res

    def _draw_mechanism_live(
        self,
        scheme,
        drawn_units,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            preferred = self._preferred_cdxml_format()
            session = DrawSession(
                port,
                preferred=preferred,
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=opts.native_labels,
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.draw_mechanism(
                scheme,
                opts,
                ir_uid=ir_uid,
                entity_codes=entity_codes,
                replace_target=replace_target,
            )
            self.last_snapshot = getattr(rep, "snapshot", None) or getattr(session, "last_snapshot", None)
            self._save_preferred_format(session, fmt)
            saved = self._save_copy(port, out_dir)
        finally:
            self._close_port(port)

        warnings = warnings + rep.warnings
        bad = [(u.name, c) for u, c in zip(drawn_units, rep.checks) if c.get("status") not in ("ok", "unverified")]
        for name, c in bad:
            warnings.append(f"“{name}”自检未通过：{c.get('detail') or c.get('status')}")
        checked = sum(1 for c in rep.checks if c.get("status") != "unverified")
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        lm = rep.meta.get("layout_mode") if isinstance(rep.meta, dict) else ""
        mode_txt = "分支" if lm == "branched" else ("并排展示" if lm == "gallery" else "线性")
        if isinstance(rep.meta, dict) and rep.meta.get("replaced_in_place"):
            summary = f"反应机理已原地更新到 ChemDraw（{len(scheme.stages)} 阶段 · {mode_txt}）"
        else:
            summary = f"反应机理已成功绘制到 ChemDraw（{len(scheme.stages)} 阶段 · {mode_txt}）"
        if checked:
            summary += f" · 自检 {rep.checks_ok}/{checked}"
        return RunResult(
            rep.drawn > 0,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            rep.checks_ok,
            checked,
            elapsed,
            p.get("notes", ""),
            saved,
            warnings,
            errors,
            rep,
        )

    def _draw_mechanism_file(
        self,
        scheme,
        drawn_units,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> tuple[RunResult, dict]:
        from .mechanism import plan_mechanism_layout

        path, xml = write_mechanism_file_mode(scheme, opts, out_dir)
        if ir_uid:
            xml = tag_cdxml_entities(xml, ir_uid=ir_uid, kind="mechanism", entity_codes=entity_codes)
            pathlib.Path(path).write_text(xml, encoding="utf-8")
        if replace_target:
            warnings.append("实时插入不可用，已生成修改后的机理文件（无法原地替换原画布）。")
        opened = self._open_file_in_chemdraw(path)
        check_fn = mechanism_checker if self.checker is default_checker else self.checker
        checks = check_fn(drawn_units, xml, 0) if drawn_units else []
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        layout = plan_mechanism_layout(scheme, style=getattr(opts, "style", None), native_labels=opts.native_labels)
        warnings = warnings + layout.warnings
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        summary = f"已生成反应机理文件 · {len(scheme.stages)} 阶段" + (f" · 自检 {ok}/{checked}" if checked else "")
        grp_ids, frag_ids, bbox = extract_canvas_ids(xml, ir_uid=ir_uid)
        file_meta = {
            "ir_uid": ir_uid,
            "replaced_in_place": False,
            "canvas_group_ids": grp_ids,
            "canvas_fragment_ids": frag_ids,
            "bbox": bbox,
        }
        return (
            RunResult(
                True,
                summary,
                "file",
                len(scheme.stages),
                len(scheme.stages),
                ok,
                checked,
                time.monotonic() - t0,
                p.get("notes", ""),
                path,
                warnings,
                errors,
            ),
            file_meta,
        )

"""画布工具处理器 Mixin：样式规范化、化学自检、SI 性质、导入/导出、局部编辑与底物拓展表。"""
from __future__ import annotations

import datetime
import pathlib
import time

from ... import agent
from ...compounds import Compound
from ...driver.port import ChemDrawError, NotAvailable
from ...driver.session import DrawReport, DrawSession, LiveUnavailable
from ...driver.worker import WedgedError
from ...filemode import write_scope_file_mode
from ...io_bridge import format_import_report, load_import_source, parse_structures
from ...ir import (
    EditCanvasIR,
    ExportIR,
    IRValidationError,
    ImportIR,
    LinterIR,
    PropertiesIR,
    StyleFormatIR,
    SubstrateScopeIR,
)
from ...memory import EntityRecord
from ...options import RenderOptions
from ...styles import resolve_style, supported_style_names
from ..common import RunResult


class CanvasToolsHandlerMixin:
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
        from ...scope import ScopeCoreError, ScopeError, ScopeNeedsCombination, ScopeNeedsSite, generate_scope_units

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
            from ...reactions import ReactionStepSpec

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
        draft = write_scope_file_mode(
            units,
            opts,
            out_dir,
            cols=scope_ir.columns,
            title=scope_ir.title,
            header_reaction=header_reaction,
            highlight_substituents=scope_ir.highlight_substituents,
            highlight_color=scope_ir.highlight_color,
        )
        path, xml = draft
        opened = self._open_file_in_chemdraw(path)
        check_units = list(units)
        if header_reaction is not None:
            from ...reactions import ReactionPathwayScheme, ReactionStepSpec, reaction_drawn_units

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
        elapsed = time.monotonic() - t0
        rep = DrawReport(
            mode="file",
            drawn=len(units),
            expected=len(units),
            kind="scope",
            document=path,
            checks=checks,
            warnings=list(warnings),
            elapsed=elapsed,
            meta=draft.to_meta(),
        )
        return RunResult(True, summary, "file", len(units), len(units), ok, checked,
                         elapsed, p.get("notes", ""), path, warnings, [], rep)

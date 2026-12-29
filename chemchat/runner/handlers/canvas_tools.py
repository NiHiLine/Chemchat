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
from ...filemode import write_scope_file_mode, write_stoichiometry_file_mode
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
from ...memory import EntityRecord, IRSnapshot, extract_canvas_ids, tag_cdxml_entities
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

    def _run_properties(
        self,
        prop_ir: PropertiesIR,
        p: dict,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
        if getattr(prop_ir, "mode", "si") == "manuscript_audit":
            return self._run_manuscript_audit(prop_ir, p, out_dir, t0)
        if getattr(prop_ir, "mode", "si") == "stoichiometry":
            return self._run_stoichiometry(
                prop_ir, p, out_dir, t0, target_snapshot=target_snapshot, raw_request=raw_request
            )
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

    def _run_manuscript_audit(
        self,
        prop_ir: PropertiesIR,
        p: dict,
        out_dir: str,
        t0: float,
    ) -> RunResult:
        """纯无头执行论文 / SI 文件夹批量终审，不接触 ChemDraw 且不污染 Undo 栈。"""
        from ...manuscript_audit import audit_manuscript_folder

        self.last_snapshot = None
        audit_ir = prop_ir.manuscript_audit
        if audit_ir is None:
            return RunResult(False, "论文批量终审参数缺失。", notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        try:
            rep = audit_manuscript_folder(audit_ir)
        except (IRValidationError, OSError, ValueError) as e:
            self.last_snapshot = None
            return RunResult(False, f"论文批量终审失败：{e}", notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        meta = rep.to_meta()
        meta["markdown_table"] = rep.si_markdown
        mode_tag = "（Dry-Run 预审，未写盘）" if rep.dry_run else ""
        summary = (
            f"已完成论文/SI 批量终审{mode_tag}：扫描 {rep.files_scanned} 个 .cdxml"
            f"（正常 {rep.files_ok} / 修改 {rep.files_modified} / 异常 {rep.files_corrupted}），"
            f"汇总化合物 {len(rep.compounds)} 个"
        )
        if rep.audit_report_path:
            summary += f"。终审报告：{rep.audit_report_path}"
        else:
            summary += "。"

        notes_text = rep.audit_report_markdown or summary
        elapsed = time.monotonic() - t0
        draw_rep = DrawReport(
            mode="headless",
            drawn=rep.files_scanned,
            expected=rep.files_scanned,
            kind="manuscript_audit",
            document=rep.audit_report_path or None,
            warnings=list(rep.warnings),
            elapsed=elapsed,
            meta=meta,
        )
        return RunResult(
            True,
            summary,
            "headless",
            draw_rep.drawn,
            draw_rep.expected,
            0,
            0,
            elapsed,
            notes_text,
            rep.audit_report_path or None,
            draw_rep.warnings,
            [],
            draw_rep,
        )

    def _run_stoichiometry(
        self,
        prop_ir: PropertiesIR,
        p: dict,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
        from ...stoichiometry import compute_stoichiometry, plan_stoichiometry_layout

        stoich_ir = prop_ir.stoichiometry
        if stoich_ir is None:
            self.last_snapshot = None
            return RunResult(False, "投料表参数缺失。", notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

        ir_uid = (
            target_snapshot.uid
            if target_snapshot is not None
            else (self.session_memory.peek_next_uid() if self.session_memory is not None else "ir-1")
        )
        replace_target = (
            {
                "ir_uid": target_snapshot.uid,
                "group_ids": list(target_snapshot.canvas_group_ids),
                "bbox": target_snapshot.bbox,
            }
            if target_snapshot is not None
            else None
        )

        def _save_md(md_text: str) -> str | None:
            if not md_text:
                return None
            try:
                out_p = pathlib.Path(out_dir)
                out_p.mkdir(parents=True, exist_ok=True)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                md_file = out_p / f"stoichiometry_{ts}.md"
                md_file.write_text(md_text + "\n", encoding="utf-8")
                return str(md_file)
            except OSError:
                return None

        def _commit_stoich_memory(rep_obj: DrawReport, summary_txt: str) -> None:
            import copy as _copy
            from ...stoichiometry import sync_reaction_ir_conditions_with_stoichiometry

            meta_d = rep_obj.meta if isinstance(rep_obj.meta, dict) else {}
            grp_ids = list(meta_d.get("canvas_group_ids") or [])
            frag_ids = list(meta_d.get("canvas_fragment_ids") or [])
            bbox = meta_d.get("bbox")
            clean_dict = stoich_ir.to_dict()
            clean_dict.pop("revision_of", None)
            snap_obj = IRSnapshot(
                uid=ir_uid,
                kind="stoichiometry",
                ir_dict=clean_dict,
                canvas_group_ids=grp_ids,
                canvas_fragment_ids=frag_ids,
                bbox=tuple(bbox) if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 else None,
                summary=summary_txt,
                request=raw_request,
            )
            upd: dict = {
                "ir_snapshot": snap_obj,
                "replaced_uid": target_snapshot.uid if target_snapshot is not None else "",
            }
            if self.session_memory is not None and isinstance(meta_d.get("stoichiometry_report"), dict):
                rxn_snap = self.session_memory.get_latest_snapshot("reaction")
                if rxn_snap is not None and isinstance(rxn_snap.ir_dict, dict):
                    rxn_copy = _copy.deepcopy(rxn_snap)
                    if sync_reaction_ir_conditions_with_stoichiometry(rxn_copy.ir_dict, meta_d["stoichiometry_report"]):
                        upd["extra_snapshots"] = [rxn_copy]
            self._commit_memory_update(upd, rep_obj)

        # 仅计算与生成 ELN Markdown 表（不改画布）
        if not prop_ir.annotate:
            self.last_snapshot = None
            doc_xml = ""
            sel_xml = None
            if stoich_ir.use_selection:
                port = None
                try:
                    port = self._port_factory()
                    port.attach()
                    doc_xml = port.export_cdxml() or ""
                    if stoich_ir.scope in ("auto", "selection"):
                        sel_xml = port.get_selection_cdxml()
                except Exception:                                  # noqa: BLE001
                    doc_xml, sel_xml = "", None
                finally:
                    self._close_port(port)
            try:
                st_rep = compute_stoichiometry(
                    stoich_ir, doc_cdxml=doc_xml, selection_cdxml=sel_xml, memory=self.session_memory
                )
            except IRValidationError as e:
                return RunResult(False, f"投料计算失败：{e}", notes=p.get("notes", ""), elapsed=time.monotonic() - t0)

            md_path = _save_md(st_rep.markdown_table)
            meta = {
                "mode": "stoichiometry",
                "annotated_on_canvas": False,
                "scope_applied": st_rep.scope_applied,
                "row_count": len(st_rep.rows),
                "limiting_name": st_rep.limiting_name,
                "scale_mmol": round(st_rep.scale_mmol, 4),
                "scale_display": st_rep.scale_display,
                "stoichiometry_report": st_rep.to_dict(),
                "markdown_table": st_rep.markdown_table,
                "report_text": st_rep.markdown_table,
                "ir_uid": ir_uid,
            }
            if md_path:
                meta["markdown_path"] = md_path
            summary = f"已计算投料当量表（{len(st_rep.rows)} 项 · {st_rep.limiting_name} {st_rep.scale_display}）。"
            if md_path:
                summary += f" 投料表已保存：{md_path}"
            notes_text = st_rep.markdown_table + (f"\n\n投料表已保存：{md_path}" if md_path else "")
            elapsed = time.monotonic() - t0
            rep = DrawReport(
                mode="live",
                drawn=len(st_rep.rows),
                expected=len(st_rep.rows),
                kind="stoichiometry",
                warnings=list(st_rep.warnings),
                elapsed=elapsed,
                meta=meta,
            )
            _commit_stoich_memory(rep, summary)
            return RunResult(
                True, summary, "live", rep.drawn, rep.expected, 0, 0, elapsed,
                notes_text, None, rep.warnings, [], rep,
            )

        # annotate=True：优先实时原子写入 ChemDraw 三线表，不可用时自动降级离线 .cdxml + .md
        port = None
        try:
            port = self._port_factory()
            session = DrawSession(
                port,
                preferred=self._preferred_cdxml_format(),
                on_event=lambda kind, info: self._emit(kind, **info),
                native_labels=bool(self.cfg.get("native_labels", True)),
                checker=self.checker,
                backup_dir=str(pathlib.Path(out_dir) / "backups"),
            )
            rep = session.annotate_stoichiometry(
                prop_ir, memory=self.session_memory, ir_uid=ir_uid, replace_target=replace_target
            )
            self.last_snapshot = getattr(rep, "snapshot", None) or getattr(session, "last_snapshot", None)
            saved = self._save_copy(port, out_dir)
        except (LiveUnavailable, NotAvailable) as e:
            self.last_snapshot = None
            try:
                st_rep = compute_stoichiometry(stoich_ir, memory=self.session_memory)
            except IRValidationError as ve:
                return RunResult(False, f"投料计算失败：{ve}", notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
            opts = RenderOptions(
                native_labels=bool(self.cfg.get("native_labels", True)),
                style=stoich_ir.style or self.cfg.get("style", "ACS 1996"),
            )
            layout = plan_stoichiometry_layout(st_rep, style=opts.style)
            draft = write_stoichiometry_file_mode(layout, opts, out_dir)
            path, xml = draft
            if ir_uid:
                xml = tag_cdxml_entities(xml, ir_uid=ir_uid, kind="stoichiometry")
                pathlib.Path(path).write_text(xml, encoding="utf-8")
            md_path = _save_md(st_rep.markdown_table)
            opened = self._open_file_in_chemdraw(path)
            warnings = list(st_rep.warnings) + [f"无法实时写入 ChemDraw（{e}），已生成三线表 CDXML 文件。"]
            if not opened:
                warnings.append(f"请手动用 ChemDraw 打开：{path}")
            grp_ids, frag_ids, bbox = extract_canvas_ids(xml, ir_uid=ir_uid)
            meta = dict(layout.meta)
            meta.update({
                "mode": "stoichiometry",
                "annotated_on_canvas": False,
                "ir_uid": ir_uid,
                "replaced_in_place": False,
                "canvas_group_ids": grp_ids,
                "canvas_fragment_ids": frag_ids,
                "bbox": bbox,
                "row_count": len(st_rep.rows),
                "limiting_name": st_rep.limiting_name,
                "scale_mmol": round(st_rep.scale_mmol, 4),
                "scale_display": st_rep.scale_display,
                "stoichiometry_report": st_rep.to_dict(),
                "markdown_table": st_rep.markdown_table,
                "report_text": st_rep.markdown_table,
            })
            if md_path:
                meta["markdown_path"] = md_path
            for k, v in draft.to_meta().items():
                meta.setdefault(k, v)
            elapsed = time.monotonic() - t0
            summary = f"已生成投料当量表文件（{len(st_rep.rows)} 项 · {st_rep.limiting_name} {st_rep.scale_display}）。"
            if md_path:
                summary += f" 投料表已保存：{md_path}"
            notes_text = st_rep.markdown_table + (f"\n\n投料表已保存：{md_path}" if md_path else "")
            rep = DrawReport(
                mode="file",
                drawn=len(st_rep.rows),
                expected=len(st_rep.rows),
                kind="stoichiometry",
                document=path,
                warnings=warnings,
                elapsed=elapsed,
                meta=meta,
            )
            _commit_stoich_memory(rep, summary)
            return RunResult(
                True, summary, "file", rep.drawn, rep.expected, 0, 0, elapsed,
                notes_text, path, warnings, [], rep,
            )
        except (IRValidationError, WedgedError, ChemDrawError) as e:
            self.last_snapshot = None
            return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        finally:
            self._close_port(port)

        meta = rep.meta or {}
        md_table = str(meta.get("markdown_table") or "")
        md_path = _save_md(md_table)
        if md_path:
            meta["markdown_path"] = md_path
        replaced = bool(meta.get("replaced_in_place"))
        action_txt = "原地更新" if replaced else "已写入"
        lim_name = meta.get("limiting_name") or ""
        scale_disp = meta.get("scale_display") or ""
        summary = f"投料当量表{action_txt} ChemDraw（{rep.drawn} 项 · {lim_name} {scale_disp}）。"
        if md_path:
            summary += f" 投料表已保存：{md_path}"
        notes_text = md_table + (f"\n\n投料表已保存：{md_path}" if md_path else "")
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        _commit_stoich_memory(rep, summary)
        return RunResult(
            True, summary, "live", rep.drawn, rep.expected, 0, 0, elapsed,
            notes_text, saved, rep.warnings, [], rep,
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
        if imp_ir.kind in ("literature", "experimental"):
            return self._run_literature_import(imp_ir, p, request, out_dir, t0)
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

    def _run_literature_import(
        self,
        imp_ir: ImportIR,
        p: dict,
        request: str,
        out_dir: str,
        t0: float,
    ) -> RunResult:
        from ...lit_extract import extract_literature_batch, format_literature_markdown, read_literature_document

        doc_warnings: list[str] = []
        source_fmt = imp_ir.format or "text"
        if imp_ir.source == "file":
            try:
                text, source_fmt, doc_warnings = read_literature_document(imp_ir.path)
            except IRValidationError as e:
                self.last_snapshot = None
                return RunResult(False, str(e), notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        else:
            text = imp_ir.content

        lit_res = extract_literature_batch(
            text,
            reaction_steps=imp_ir.reaction_steps or None,
            si_entries=imp_ir.si_entries or None,
            title=imp_ir.title,
            locale=imp_ir.locale,
            table_format=imp_ir.table_format,
            extract_si=imp_ir.extract_si,
            source_format=source_fmt,
        )
        if doc_warnings:
            for dw in reversed(doc_warnings):
                if dw not in lit_res.warnings:
                    lit_res.warnings.insert(0, dw)
            lit_res.markdown_table = format_literature_markdown(
                lit_res, table_format=imp_ir.table_format, locale=imp_ir.locale
            )

        if not lit_res.steps and not lit_res.si_records:
            self.last_snapshot = None
            msg = lit_res.warnings[0] if lit_res.warnings else "未能从文献内容中提取到有效反应步骤或 SI 表征信息。"
            return RunResult(
                False, msg, warnings=list(lit_res.warnings), notes=p.get("notes", ""), elapsed=time.monotonic() - t0
            )

        md_path: str | None = None
        if lit_res.markdown_table:
            try:
                out_p = pathlib.Path(out_dir)
                out_p.mkdir(parents=True, exist_ok=True)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                md_file = out_p / f"literature_si_{ts}.md"
                md_file.write_text(lit_res.markdown_table + "\n", encoding="utf-8")
                md_path = str(md_file)
            except OSError:
                md_path = None

        si_entities: list[EntityRecord] = []
        for idx, rec in enumerate(lit_res.si_records, start=1):
            code = (rec.code or rec.name or f"si-{idx}").strip()
            sub_parts = [x for x in (rec.calc_formula or rec.reported_formula, rec.yield_text, rec.melting_point) if x]
            si_entities.append(
                EntityRecord(
                    code=code,
                    name=(rec.name or code).strip(),
                    label=rec.code.strip(),
                    sublabel="; ".join(sub_parts),
                    smiles=rec.smiles,
                    kind="literature_si",
                )
            )

        n_steps = len(lit_res.steps)
        n_si = len(lit_res.si_records)
        n_alerts = sum(
            1 for r in lit_res.si_records
            if r.hrms is not None and r.hrms.status in ("warn", "mismatch", "formula_mismatch")
        )

        # 1. 绘制多步反应路线 + 附带 SI 核对表
        if imp_ir.draw_scheme and lit_res.steps:
            rxn_plan = {
                "reaction_steps": [st.to_step_dict() for st in lit_res.steps],
                "title": lit_res.title or imp_ir.title,
                "notes": p.get("notes", ""),
            }
            base = RenderOptions(
                native_labels=bool(self.cfg.get("native_labels", True)),
                compact_rows=bool(self.cfg.get("compact_rows", False)),
                style=imp_ir.style or self.cfg.get("style", "ACS 1996"),
            )
            opts = agent.options_from_plan(p, base, request=request, memory=self.session_memory)
            if imp_ir.style:
                opts.style = imp_ir.style
            run_res = self._run_reaction(rxn_plan, opts, out_dir, t0, raw_request=request)
            if not run_res.ok:
                for w in lit_res.warnings:
                    if w not in run_res.warnings:
                        run_res.warnings.append(w)
                return run_res

            if run_res.report is None:
                run_res.report = DrawReport(mode=run_res.mode, drawn=run_res.drawn, expected=run_res.expected, kind="literature")
            if not isinstance(run_res.report.meta, dict):
                run_res.report.meta = {}
            run_res.report.meta["markdown_table"] = lit_res.markdown_table
            if md_path:
                run_res.report.meta["markdown_path"] = md_path
            run_res.report.meta["literature_report"] = lit_res.to_dict()

            # 将 SI 实体安全合并进同一次 memory_update（单步 Undo 可一并回滚）
            if si_entities:
                base_upd = dict(self.last_memory_update or {})
                merged_entities: list[EntityRecord] = list(base_upd.get("entities") or [])
                by_code = {
                    (e.code if isinstance(e, EntityRecord) else str(e.get("code") or "")).strip().lower(): i
                    for i, e in enumerate(merged_entities)
                }
                for se in si_entities:
                    key = se.code.lower()
                    if key in by_code:
                        cur = merged_entities[by_code[key]]
                        if isinstance(cur, EntityRecord):
                            if not cur.smiles and se.smiles:
                                cur.smiles = se.smiles
                            if not cur.sublabel and se.sublabel:
                                cur.sublabel = se.sublabel
                    else:
                        by_code[key] = len(merged_entities)
                        merged_entities.append(se)
                base_upd["entities"] = merged_entities
                self._commit_memory_update(base_upd, run_res.report)

            for w in lit_res.warnings:
                if w not in run_res.warnings:
                    run_res.warnings.append(w)
            si_note = f" · SI 核对 {n_si} 项" + (f"（告警 {n_alerts} 项）" if n_alerts else "") if n_si else ""
            run_res.summary = f"文献抽取完成（{n_steps} 步反应{si_note}）· {run_res.summary}"
            if md_path:
                run_res.summary += f" 汇总表已保存：{md_path}"
            notes_parts = [lit_res.markdown_table] if lit_res.markdown_table else []
            if md_path:
                notes_parts.append(f"文献汇总表已保存：{md_path}")
            run_res.notes = "\n\n".join(notes_parts) or run_res.notes
            return run_res

        # 2. 仅抽表 / SI HRMS 核对（不打开/不改写 ChemDraw，不入 Undo 栈）
        self.last_snapshot = None
        meta = {
            "mode": "literature",
            "drawn_on_canvas": False,
            "step_count": n_steps,
            "si_count": n_si,
            "alert_count": n_alerts,
            "markdown_table": lit_res.markdown_table,
            "report_text": lit_res.markdown_table,
            "literature_report": lit_res.to_dict(),
        }
        if md_path:
            meta["markdown_path"] = md_path
        elapsed = time.monotonic() - t0
        item_cnt = n_si or n_steps
        rep = DrawReport(
            mode="live",
            drawn=item_cnt,
            expected=item_cnt,
            kind="literature",
            warnings=list(lit_res.warnings),
            elapsed=elapsed,
            meta=meta,
        )
        if si_entities:
            self._commit_memory_update({"entities": si_entities}, rep)
        summary = f"文献实验与 SI 核对完成（{n_steps} 步反应 / {n_si} 项 SI 表征"
        summary += f"，HRMS/分子式告警 {n_alerts} 项）。" if n_alerts else "）。"
        if md_path:
            summary += f" 汇总表已保存：{md_path}"
        notes_text = lit_res.markdown_table + (f"\n\n文献汇总表已保存：{md_path}" if md_path else "")
        return RunResult(
            True,
            summary,
            "live",
            item_cnt,
            item_cnt,
            0,
            0,
            elapsed,
            notes_text,
            None,
            list(lit_res.warnings),
            [],
            rep,
        )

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

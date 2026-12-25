"""反应机理与基元步排版处理器 Mixin。"""
from __future__ import annotations

import pathlib
import time

from ...driver.port import ChemDrawError, NotAvailable
from ...driver.session import DrawReport, DrawSession, LiveUnavailable, default_checker, mechanism_checker
from ...driver.worker import WedgedError
from ...filemode import write_mechanism_file_mode
from ...ir import MechStageIR, MechanismIR, SpeciesIR
from ...memory import EntityRecord, IRSnapshot, extract_canvas_ids, tag_cdxml_entities
from ...options import RenderOptions
from ...prepare import Unit
from ...styles import get_style
from ..common import RunResult, _MECH_REACTION_VERB_RE, _WALDEN_3D_CUE_RE
from .mechanism_prep import (
    MechanismPrepError,
    build_merged_ts_stage,
    build_stage_spec_and_ir,
    build_standard_stage,
    collect_standard_mechanism_species,
    expand_dot_species_stages,
    should_merge_ts_stage,
)


class MechanismHandlerMixin:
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
        from ...mechanism import (
            MechArrowSpec,
            MechanismScheme,
            MechStageSpec,
            mechanism_drawn_units,
        )

        preset = get_style(getattr(opts, "style", None))
        warnings: list[str] = []
        errors: list[dict] = []

        effective_stages = expand_dot_species_stages(mech_ir.stages, raw_request)
        standard_items = collect_standard_mechanism_species(
            effective_stages,
            raw_request,
            self._species_key,
        )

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

        try:
            for st in effective_stages:
                if should_merge_ts_stage(st, raw_request):
                    st_units, st_resolved_sps, st_ann_ir, st_pb_ir, st_ca_ir = build_merged_ts_stage(
                        st,
                        resolved_std,
                        preset,
                        self._species_key,
                        errors,
                        unit_to_sp,
                    )
                else:
                    st_units, st_resolved_sps, st_ann_ir, st_pb_ir, st_ca_ir = build_standard_stage(
                        st,
                        resolved_std,
                        preset,
                        raw_request,
                        self._species_key,
                        self._resolved_species,
                        errors,
                        unit_to_sp,
                    )
                stage_spec, resolved_stage = build_stage_spec_and_ir(
                    st,
                    st_units,
                    st_resolved_sps,
                    st_ann_ir,
                    st_pb_ir,
                    st_ca_ir,
                )
                stage_specs.append(stage_spec)
                resolved_stages.append(resolved_stage)
        except MechanismPrepError as e:
            self.last_snapshot = None
            return RunResult(
                False,
                str(e),
                warnings=warnings,
                errors=errors,
                notes=p.get("notes", ""),
                elapsed=time.monotonic() - t0,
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
        from ...mechanism import plan_mechanism_layout

        draft = write_mechanism_file_mode(scheme, opts, out_dir)
        path, xml = draft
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
        for k, v in draft.to_meta().items():
            file_meta.setdefault(k, v)
        elapsed = time.monotonic() - t0
        rep = DrawReport(
            mode="file",
            drawn=len(scheme.stages),
            expected=len(scheme.stages),
            kind="mechanism",
            document=path,
            checks=checks,
            warnings=list(warnings),
            elapsed=elapsed,
            meta=dict(file_meta),
        )
        return (
            RunResult(
                True,
                summary,
                "file",
                len(scheme.stages),
                len(scheme.stages),
                ok,
                checked,
                elapsed,
                p.get("notes", ""),
                path,
                warnings,
                errors,
                rep,
            ),
            file_meta,
        )

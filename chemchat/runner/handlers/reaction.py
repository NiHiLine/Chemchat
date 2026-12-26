"""反应式（单步/多步路线）规划、解析与实时/文件绘制处理器 Mixin。"""
from __future__ import annotations

import pathlib
import time

from ...driver.port import ChemDrawError, NotAvailable
from ...driver.session import DrawReport, DrawSession, LiveUnavailable
from ...driver.worker import WedgedError
from ...filemode import write_reaction_file_mode
from ...io_bridge import enrich_pathway_with_text
from ...ir import IRValidationError, SpeciesIR, pathway_from_plan
from ...memory import EntityRecord, IRSnapshot, extract_canvas_ids, tag_cdxml_entities
from ...options import RenderOptions
from ...prepare import Unit
from ..common import RunResult


class ReactionHandlerMixin:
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
        from ...ir import ReactionPathwayIR, ReactionStepIR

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

        from ...reactions import ReactionPathwayScheme, ReactionScheme, ReactionStepSpec, reaction_drawn_units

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
        draft = write_reaction_file_mode(scheme, opts, out_dir)
        path, xml = draft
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
        from ...reactions import plan_reaction_layout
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
        for k, v in draft.to_meta().items():
            file_meta.setdefault(k, v)
        elapsed = time.monotonic() - t0
        rep = DrawReport(
            mode="file",
            drawn=total_rxn_items,
            expected=total_rxn_items,
            kind="reaction",
            document=path,
            checks=checks,
            warnings=list(warnings),
            elapsed=elapsed,
            meta=dict(file_meta),
        )
        return (
            RunResult(True, summary, "file", total_rxn_items, total_rxn_items, ok, checked,
                      elapsed, p.get("notes", ""), path, warnings, errors, rep),
            file_meta,
        )

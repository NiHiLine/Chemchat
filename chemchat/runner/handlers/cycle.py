"""单催化循环与双循环协同机理处理器 Mixin。"""
from __future__ import annotations

import pathlib
import time

from ...compounds import is_raw_smiles_label
from ...driver.port import ChemDrawError, NotAvailable
from ...driver.session import DrawReport, DrawSession, LiveUnavailable
from ...driver.worker import WedgedError
from ...filemode import write_cycle_file_mode
from ...ir import CatalyticCycleIR, SpeciesIR
from ...memory import EntityRecord, IRSnapshot, extract_canvas_ids, tag_cdxml_entities
from ...options import RenderOptions
from ...prepare import Unit
from ..common import RunResult, _has_cjk


class CycleHandlerMixin:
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
        from ...cycle import (
            CatalyticCycleScheme,
            CycleBranchSpec,
            CycleBridgeSpec,
            CycleEdgeSpec,
            CycleNodeSpec,
            CycleSubLoopSpec,
            OffCycleBranchSpec,
            cycle_drawn_units,
        )
        from ...ir import (
            CycleBranchIR,
            CycleBridgeIR,
            CycleEdgeIR,
            CycleNodeIR,
            CycleSubLoopIR,
            OffCycleBranchIR,
        )
        from ...model import Mol2D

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
        from ...cycle import plan_catalytic_cycle
        draft = write_cycle_file_mode(scheme, opts, out_dir)
        path, xml = draft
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
        for k, v in draft.to_meta().items():
            file_meta.setdefault(k, v)
        elapsed = time.monotonic() - t0
        rep = DrawReport(
            mode="file",
            drawn=total_nodes,
            expected=total_nodes,
            kind="cycle",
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
                total_nodes,
                total_nodes,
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

"""机理自由能剖面图（DFT ΔG 矢量台阶图）处理器 Mixin。"""
from __future__ import annotations

import pathlib
import time

from ...driver.port import ChemDrawError, NotAvailable
from ...driver.session import DrawReport, DrawSession, LiveUnavailable
from ...driver.worker import WedgedError
from ...energy_profile import plan_energy_profile_layout
from ...filemode import write_energy_profile_file_mode
from ...ir import EnergyProfileIR
from ...memory import IRSnapshot, extract_canvas_ids, tag_cdxml_entities
from ...options import RenderOptions
from ..common import RunResult


class EnergyProfileHandlerMixin:
    def _run_energy_profile(
        self,
        ep_ir: EnergyProfileIR,
        p: dict,
        opts: RenderOptions,
        out_dir: str,
        t0: float,
        *,
        target_snapshot: IRSnapshot | None = None,
        raw_request: str = "",
    ) -> RunResult:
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

        warnings: list[str] = []
        errors: list[dict] = []
        self._emit("drawing", total=ep_ir.total_states)
        file_meta: dict = {}
        try:
            res = self._draw_energy_profile_live(
                ep_ir,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
                replace_target=replace_target,
            )
        except (LiveUnavailable, NotAvailable) as e:
            self.last_snapshot = None
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成自由能剖面图文件再打开。")
            res, file_meta = self._draw_energy_profile_file(
                ep_ir,
                opts,
                out_dir,
                p,
                warnings,
                errors,
                t0,
                ir_uid=ir_uid,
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
            rep_meta = (
                res.report.meta
                if res.report is not None and isinstance(res.report.meta, dict)
                else file_meta
            )
            grp_ids = list(rep_meta.get("canvas_group_ids") or [])
            frag_ids = list(rep_meta.get("canvas_fragment_ids") or [])
            bbox = rep_meta.get("bbox")
            clean_dict = ep_ir.to_dict()
            clean_dict.pop("revision_of", None)
            snap_obj = IRSnapshot(
                uid=ir_uid,
                kind="energy_profile",
                ir_dict=clean_dict,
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
                },
                res.report,
            )
        return res

    def _draw_energy_profile_live(
        self,
        ep_ir: EnergyProfileIR,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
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
            rep = session.draw_energy_profile(
                ep_ir,
                opts,
                ir_uid=ir_uid,
                replace_target=replace_target,
            )
            self.last_snapshot = getattr(rep, "snapshot", None) or getattr(session, "last_snapshot", None)
            self._save_preferred_format(session, fmt)
            saved = self._save_copy(port, out_dir)
        finally:
            self._close_port(port)

        warnings = warnings + rep.warnings
        elapsed = time.monotonic() - t0
        rep.elapsed = elapsed
        replaced = isinstance(rep.meta, dict) and rep.meta.get("replaced_in_place")
        action_txt = "原地更新" if replaced else "成功绘制"
        path_txt = f"{len(ep_ir.paths)} 条路径 · " if len(ep_ir.paths) > 1 else ""
        summary = f"自由能剖面图已{action_txt}到 ChemDraw（{path_txt}{rep.drawn} 能级 · {ep_ir.unit}）"
        return RunResult(
            rep.drawn > 0,
            summary,
            "live",
            rep.drawn,
            rep.expected,
            0,
            0,
            elapsed,
            p.get("notes", ""),
            saved,
            warnings,
            errors,
            rep,
        )

    def _draw_energy_profile_file(
        self,
        ep_ir: EnergyProfileIR,
        opts: RenderOptions,
        out_dir: str,
        p: dict,
        warnings: list,
        errors: list,
        t0: float,
        *,
        ir_uid: str = "",
        replace_target: dict | None = None,
    ) -> tuple[RunResult, dict]:
        layout = plan_energy_profile_layout(
            ep_ir,
            style=getattr(opts, "style", None),
        )
        draft = write_energy_profile_file_mode(layout, opts, out_dir)
        path, xml = draft
        if ir_uid:
            xml = tag_cdxml_entities(xml, ir_uid=ir_uid, kind="energy_profile")
            pathlib.Path(path).write_text(xml, encoding="utf-8")
        if replace_target:
            warnings.append("实时插入不可用，已生成修改后的自由能剖面图文件（无法原地替换原画布）。")
        opened = self._open_file_in_chemdraw(path)
        warnings = warnings + list(layout.warnings)
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        grp_ids, frag_ids, bbox = extract_canvas_ids(xml, ir_uid=ir_uid)
        file_meta = dict(layout.meta)
        file_meta.update({
            "ir_uid": ir_uid,
            "replaced_in_place": False,
            "canvas_group_ids": grp_ids,
            "canvas_fragment_ids": frag_ids,
            "bbox": bbox,
            "state_count": layout.state_count,
            "path_count": layout.path_count,
        })
        for k, v in draft.to_meta().items():
            file_meta.setdefault(k, v)
        elapsed = time.monotonic() - t0
        path_txt = f"{layout.path_count} 条路径 · " if layout.path_count > 1 else ""
        summary = f"已生成自由能剖面图文件 · {path_txt}{layout.state_count} 能级 · {ep_ir.unit}"
        rep = DrawReport(
            mode="file",
            drawn=layout.state_count,
            expected=layout.state_count,
            kind="energy_profile",
            document=path,
            checks=[],
            warnings=list(warnings),
            elapsed=elapsed,
            meta=dict(file_meta),
        )
        return (
            RunResult(
                True,
                summary,
                "file",
                layout.state_count,
                layout.state_count,
                0,
                0,
                elapsed,
                p.get("notes", ""),
                path,
                warnings,
                errors,
                rep,
            ),
            file_meta,
        )

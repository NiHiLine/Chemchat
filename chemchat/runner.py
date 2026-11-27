"""一句话 → 画在 ChemDraw 里。把规划、解析、绘制串起来。

  规划（DeepSeek，一次给出完整清单）→ 解析（PubChem 并行 + RDKit 坐标）→ 实时绘制并修正（DrawSession）
  实时插入走不通时退回"生成文件再打开"，并如实告诉用户实际用了哪种方式。"""
from __future__ import annotations
import pathlib
import time
from dataclasses import dataclass, field

from . import agent
from .config import get_api_base
from .driver.com_port import ComPort
from .driver.port import ChemDrawError, NotAvailable
from .driver.session import DrawReport, DrawSession, LiveUnavailable, default_checker
from .driver.worker import WedgedError
from .filemode import open_with_default_app, write_file_mode, write_reaction_file_mode
from .log import get_logger
from .options import RenderOptions
from .prepare import prepare_units

_LOG = get_logger(__name__)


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
                 save_cfg=None, emit=None, checker=default_checker, chat_fn=None, open_file_fn=open_with_default_app):
        self.cfg = cfg
        self._port_factory = port_factory or (lambda: ComPort())
        self._plan, self._prepare = plan_fn, prepare_fn
        self._save_cfg, self._emit_cb, self.checker = save_cfg, emit, checker
        self._chat_fn, self._open = chat_fn, open_file_fn
        self.last_snapshot: str | None = None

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
        """从当前 ChemDraw 选区提取结构信息，方便针对选区进行衍生化修改。"""
        port = None
        try:
            port = self._port_factory()
            port.attach()
            xml = port.get_selection_cdxml()
            if not xml:
                return None
            from .selfcheck import cdxml_to_molblocks
            blocks = cdxml_to_molblocks(xml)
            if not blocks:
                return None
            from rdkit import Chem
            m = Chem.MolFromMolBlock(blocks[0])
            if m is not None:
                smi = Chem.MolToSmiles(m)
                return f"[选中的结构 SMILES: {smi}]"
            return None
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
            if snapshot is None or snap == self.last_snapshot:
                self.last_snapshot = None
            return RunResult(True, "已撤销上一次生成，恢复到修改前状态。")
        except Exception as e:                                 # noqa: BLE001
            return RunResult(False, f"撤销失败：{e}")
        finally:
            self._close_port(port)

    # ------------------------------------------------------------ 主流程
    def run(self, request: str, api_key: str) -> RunResult:
        t0 = time.monotonic()
        model = self.cfg.get("model") or agent.DEFAULT_MODEL
        try:
            self._emit("thinking")
            kw = dict(chat_fn=self._chat_fn) if self._chat_fn else {}
            api_base = get_api_base(self.cfg)
            if api_base:
                kw["api_base"] = api_base
            res = self._plan(request, api_key, model, log=lambda s: self._emit("log", text=s), **kw)
        except agent.LLMError as e:
            return RunResult(False, str(e), elapsed=time.monotonic() - t0)
        p = res.get("plan")
        if not p or not (p.get("compounds") or p.get("preset") or p.get("reaction")):
            return RunResult(False, "没有得到要画的化合物，请换种说法再试。", notes=res.get("text", ""),
                             elapsed=time.monotonic() - t0)
        base = RenderOptions(native_labels=bool(self.cfg.get("native_labels", True)),
                             compact_rows=bool(self.cfg.get("compact_rows", False)),
                             style=self.cfg.get("style", "ACS 1996"))
        opts = agent.options_from_plan(p, base, request=request)
        out_dir = self.cfg.get("out_dir") or default_out_dir()

        # ---- 化学反应式排版支持（避免重复解析，支持离线反应式文件降级与结构自检）----
        if p.get("reaction"):
            rxn = p["reaction"]
            r_c = agent.compounds_from_plan({"compounds": rxn.get("reactants") or []})
            p_c = agent.compounds_from_plan({"compounds": rxn.get("products") or []})
            self._emit("resolving", total=len(r_c) + len(p_c))
            r_units, r_err = self._prepare(r_c, opts) if r_c else ([], [])
            p_units, p_err = self._prepare(p_c, opts) if p_c else ([], [])
            units = r_units + p_units
            errors = r_err + p_err
            if not units:
                return RunResult(False, "所有化合物都解析失败：" + "；".join(f"{e['name']}：{e['error']}" for e in errors[:3]),
                                 errors=errors, notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
            warnings = [f"{e['name']}：{e['error']}" for e in errors]
            warnings += [f"“{u.name}”：{w}" for u in units for w in u.warnings]
            from .reactions import ReactionScheme
            scheme = ReactionScheme(reactants=r_units, products=p_units,
                                    reagents=rxn.get("reagents", ""),
                                    conditions=rxn.get("conditions", ""))
            self._emit("drawing", total=len(r_units) + 1 + len(p_units))
            try:
                return self._draw_reaction_live(scheme, units, opts, out_dir, p, warnings, errors, t0)
            except (LiveUnavailable, NotAvailable) as e:
                warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成反应式文件再打开。运行 python -m chemchat.diagnose 可以查原因。")
                return self._draw_reaction_file(scheme, units, opts, out_dir, p, warnings, errors, t0)
            except (WedgedError, ChemDrawError) as e:
                return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                                 elapsed=time.monotonic() - t0)

        compounds = agent.compounds_from_plan(p)
        self._emit("resolving", total=len(compounds))
        units, errors = self._prepare(compounds, opts)
        if not units:
            return RunResult(False, "所有化合物都解析失败：" + "；".join(f"{e['name']}：{e['error']}" for e in errors[:3]),
                             errors=errors, notes=p.get("notes", ""), elapsed=time.monotonic() - t0)
        warnings = [f"{e['name']}：{e['error']}" for e in errors]
        warnings += [f"“{u.name}”：{w}" for u in units for w in u.warnings]

        self._emit("drawing", total=len(units))
        try:
            return self._draw_live(units, opts, out_dir, p, warnings, errors, t0)
        except (LiveUnavailable, NotAvailable) as e:
            warnings.append(f"无法实时画进 ChemDraw（{e}），已改为生成文件再打开。运行 python -m chemchat.diagnose 可以查原因。")
            return self._draw_file(units, opts, out_dir, p, warnings, errors, t0)
        except WedgedError as e:
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)
        except ChemDrawError as e:
            return RunResult(False, str(e), warnings=warnings, errors=errors, notes=p.get("notes", ""),
                             elapsed=time.monotonic() - t0)

    # ------------------------------------------------------------ 实时
    def _save_preferred_format(self, session: DrawSession, fmt) -> None:
        if session.preferred and list(session.preferred) != fmt:       # 记住这次成功的格式，下次直接用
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
            # DrawSession 以 (kind, 信息字典) 回调，Runner._emit 用的是 (kind, **信息)：用适配器衔接。
            # （直接传 self._emit 会 TypeError，而 DrawSession 为了不让界面回调打断绘制会吞掉异常，进度就悄悄丢了。）
            session = DrawSession(port, preferred=tuple(fmt) if fmt else None,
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

    def _draw_reaction_live(self, scheme, units, opts, out_dir, p, warnings, errors, t0) -> RunResult:
        port = self._port_factory()
        try:
            fmt = self.cfg.get("insert_format")
            session = DrawSession(port, preferred=tuple(fmt) if fmt else None,
                                  on_event=lambda kind, info: self._emit(kind, **info),
                                  native_labels=opts.native_labels, checker=self.checker,
                                  backup_dir=str(pathlib.Path(out_dir) / "backups"))
            rep = session.draw_reaction(scheme, opts)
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
        total_rxn_items = len(scheme.reactants) + 1 + len(scheme.products)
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

    def _draw_reaction_file(self, scheme, units, opts, out_dir, p, warnings, errors, t0) -> RunResult:
        path, xml = write_reaction_file_mode(scheme, opts, out_dir)
        opened = self._open_file_in_chemdraw(path)
        checks = self.checker(units, xml, 0)
        ok = sum(1 for c in checks if c.get("status") == "ok")
        checked = sum(1 for c in checks if c.get("status") != "unverified")
        if not opened:
            warnings.append(f"请手动用 ChemDraw 打开：{path}")
        total_rxn_items = len(scheme.reactants) + 1 + len(scheme.products)
        summary = f"已生成反应式文件 · {total_rxn_items} 个单元" + (f" · 自检 {ok}/{checked}" if checked else "")
        return RunResult(True, summary, "file", total_rxn_items, total_rxn_items, ok, checked,
                         time.monotonic() - t0, p.get("notes", ""), path, warnings, errors)

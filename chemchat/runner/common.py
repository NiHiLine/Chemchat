"""Runner 共享数据类型（RunResult）、日志句柄与基础辅助函数。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from ..driver.session import DrawReport
from ..log import get_logger

_LOG = get_logger("chemchat.runner")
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

    @property
    def unrendered_draft(self) -> bool:
        rep_meta = getattr(self.report, "meta", None) if self.report is not None else None
        if isinstance(rep_meta, dict) and "unrendered_draft" in rep_meta:
            return bool(rep_meta["unrendered_draft"])
        return self.mode == "file"


def default_out_dir() -> str:
    from ..config import default_out_dir as d
    return d()

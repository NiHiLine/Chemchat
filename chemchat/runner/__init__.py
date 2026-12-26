"""一句话 → 画在 ChemDraw 里。把规划、解析、绘制串起来。

  规划（DeepSeek，一次给出完整清单）→ 解析（PubChem 并行 + RDKit 坐标）→ 实时绘制并修正（DrawSession）
  实时插入走不通时退回"生成文件再打开"，并如实告诉用户实际用了哪种方式。"""
from __future__ import annotations

from .common import (
    RunResult,
    _LOG,
    _MECH_REACTION_VERB_RE,
    _RUNNER_CJK_RE,
    _WALDEN_3D_CUE_RE,
    _has_cjk,
    default_out_dir,
)
from .core import Runner

__all__ = [
    "RunResult",
    "Runner",
    "default_out_dir",
]

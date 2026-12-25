"""绘图选项：所有选项和默认值只在这里定义一处（agent、界面、pipeline 共用）。"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass
from typing import ClassVar


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on", "是")
    return bool(v)


@dataclass
class RenderOptions:
    columns: int | None = None    # 每行结构数；None = 按页面大小自动选（只有用户明确指定时才设）
    title: str | None = None
    show_formula: bool = False    # 第三行：分子式
    show_english: bool = True     # 第二行：英文名
    prefer_chinese: bool = False  # True：中文语境下当 display 为空且本地/内置库含中文名时优先显示中文
    compact_rows: bool = False    # True：每行按本行最高的结构取行高；False：所有行统一行高
    native_labels: bool = True    # True：原子标签交给 ChemDraw 原生排版（推荐）
    use_pubchem: bool = True
    preview: bool = True
    style: str = "ACS 1996"       # 学术期刊排版风格预设（ACS 1996 / RSC / Wiley / Nature）

    # 大模型 / 清单可以设置的项；native_labels 等属于用户偏好，只有界面（trusted）能设置
    MODEL_KEYS: ClassVar[tuple] = ("columns", "title", "show_formula", "show_english", "compact_rows", "style")
    TRUSTED_KEYS: ClassVar[tuple] = MODEL_KEYS + ("native_labels",)

    @classmethod
    def from_args(cls, args: dict, base: "RenderOptions | None" = None, trusted: bool = False) -> "RenderOptions":
        """从工具参数 / 清单字典构造；缺省项取 base（或默认值）。不在白名单的键一律忽略。"""
        opts = dataclasses.replace(base) if base is not None else cls()
        for k in (cls.TRUSTED_KEYS if trusted else cls.MODEL_KEYS):
            v = args.get(k)
            if v is None:
                continue
            if k == "columns":
                try:
                    v = max(1, min(int(v), 12))
                except (TypeError, ValueError):
                    continue
            elif k in ("title", "style"):
                v = str(v).strip() or None
            else:
                v = _as_bool(v)
            setattr(opts, k, v)
        return opts

    def layout_kwargs(self) -> dict:
        return dict(cols=self.columns, title=self.title, uniform_rows=not self.compact_rows)

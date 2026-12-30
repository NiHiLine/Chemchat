"""ChemChat UI Slash 快捷命令解析与补全引擎（纯 Python，零 Tk / LLM 依赖）。

所有以 `/` 开头的指令均在此模块完成确定性解析与补全，绝不透传给 LLM：
  - 画布确定性命令（direct_plan）：`/style`, `/lint`, `/si`, `/stoich`, `/audit`
  - 本地会话命令（local）：`/memory`, `/privacy`, `/profile`
  - 历史控制命令（history）：`/undo`, `/redo`, `/history`
  - 帮助命令（help）：`/help`
"""
from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
from typing import Any

from ..ir.common import IRValidationError
from ..ir.stoichiometry import parse_scale_string
from ..ir.tools import HRMS_ADDUCTS, normalize_adduct
from ..styles import list_styles, resolve_style, supported_style_names


@dataclass(frozen=True)
class SlashCommandSpec:
    """Slash 命令注册元数据。"""

    name: str
    aliases: tuple[str, ...]
    usage: str
    summary: str
    description: str
    examples: tuple[str, ...]
    category: str  # "canvas" | "audit" | "session" | "history" | "help"


@dataclass(frozen=True)
class SlashCompletion:
    """Slash 快捷补全候选项。"""

    label: str
    insert_text: str
    detail: str
    kind: str  # "command" | "arg" | "option"


@dataclass
class ParsedSlashCommand:
    """Slash 命令解析结果。"""

    name: str
    raw: str
    kind: str  # "direct_plan" | "local" | "history" | "help" | "error"
    plan: dict | None = None
    local_action: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    level: str = "info"
    label: str = ""


SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec(
        name="style",
        aliases=("st",),
        usage="/style [ACS|RSC|Wiley|Nature|list] [--all|--selection] [--no-align]",
        summary="一键套用期刊排版预设",
        description="按指定期刊样式规范化当前画布或选区的键长、线宽与字体（零 LLM 延迟）。",
        examples=(
            "/style Wiley",
            "/style ACS 1996 --all",
            "/style Nature Research --no-align",
            "/style list",
        ),
        category="canvas",
    ),
    SlashCommandSpec(
        name="lint",
        aliases=("check",),
        usage="/lint [--fix] [--all|--selection] [--balance]",
        summary="化学合理性自检与一键修复",
        description="检查当前画布或选区的价态、拓扑、标签与出版规范，支持 --fix 一键安全修复。",
        examples=(
            "/lint",
            "/lint --fix",
            "/lint --all --balance",
        ),
        category="audit",
    ),
    SlashCommandSpec(
        name="si",
        aliases=("props",),
        usage="/si [--adducts [M+H]+,[M+Na]+] [--table-only] [--all|--selection]",
        summary="SI 理化性质与 HRMS 一键标注",
        description="计算分子式、分子量、精确质量与 HRMS 加合离子，并可选择仅输出表格或直接标注到画布。",
        examples=(
            "/si",
            "/si --adducts [M+H]+,[M+Na]+",
            "/si --table-only --selection",
        ),
        category="audit",
    ),
    SlashCommandSpec(
        name="stoich",
        aliases=("stoichiometry",),
        usage="/stoich <scale> [--yield 85] [--table-only] [--all|--selection] [--zh|--en]",
        summary="生成反应投料当量表",
        description="基于当前画布/选区或会话记忆中的反应，按指定规模计算投料当量表与理论产量。",
        examples=(
            "/stoich 0.5 mmol",
            "/stoich 100 mg --yield 90 --table-only",
            "/stoich 1.0 --zh",
        ),
        category="audit",
    ),
    SlashCommandSpec(
        name="audit",
        aliases=("manuscript",),
        usage="/audit <folder> [--style Wiley] [--fix] [--dry-run] [--csv] [--no-recursive]",
        summary="论文/SI 文件夹批量终审",
        description="批量检查文件夹内所有 CDXML/CDX 文件并生成化合物 SI 总表，支持试运行与 CSV 导出。",
        examples=(
            '/audit "D:\\My Papers\\SI 2026" --style Wiley --dry-run',
            "/audit C:\\data\\si --fix --csv",
        ),
        category="audit",
    ),
    SlashCommandSpec(
        name="memory",
        aliases=("mem",),
        usage="/memory [show|clear|alias <缩写>=<目标>]",
        summary="查看、清空或登记会话化学记忆",
        description="管理当前会话的实体账本、自定义缩写与最近 IR 快照（本地即时生效）。",
        examples=(
            "/memory show",
            "/memory clear",
            "/memory alias Ar=4-methoxyphenyl",
        ),
        category="session",
    ),
    SlashCommandSpec(
        name="privacy",
        aliases=("conf", "confidential"),
        usage="/privacy [on|off|toggle]",
        summary="切换保密离线模式",
        description="开启或关闭保密离线模式（硬阻断 PubChem 等公网请求并同步标题栏徽标）。",
        examples=(
            "/privacy",
            "/privacy on",
            "/privacy off",
        ),
        category="session",
    ),
    SlashCommandSpec(
        name="profile",
        aliases=("prof",),
        usage="/profile [list|<name>]",
        summary="查看或切换模型配置方案",
        description="列出全部已保存的配置方案，或一键切换至指定 Profile（自动同步保密模式）。",
        examples=(
            "/profile list",
            '/profile "本地模型（保密）"',
        ),
        category="session",
    ),
    SlashCommandSpec(
        name="undo",
        aliases=(),
        usage="/undo [N]",
        summary="撤销最近 N 步画布操作",
        description="将 ChemDraw 画布与会话记忆同步回退 N 步（默认 1 步，最多保留 20 步）。",
        examples=("/undo", "/undo 3"),
        category="history",
    ),
    SlashCommandSpec(
        name="redo",
        aliases=(),
        usage="/redo [N]",
        summary="重做最近被撤销的 N 步操作",
        description="恢复最近被撤销的画布操作与对应会话记忆版本（默认 1 步）。",
        examples=("/redo", "/redo 2"),
        category="history",
    ),
    SlashCommandSpec(
        name="history",
        aliases=("hist",),
        usage="/history",
        summary="查看可撤销与可重做操作列表",
        description="显示当前会话的 Undo/Redo 操作栈摘要。",
        examples=("/history",),
        category="history",
    ),
    SlashCommandSpec(
        name="help",
        aliases=("?", "h"),
        usage="/help [command]",
        summary="查看 Slash 快捷命令帮助",
        description="列出全部 12 条零延迟 Slash 命令，或查看指定命令的详细用法与示例。",
        examples=("/help", "/help style", "/help audit"),
        category="help",
    ),
)

_SPEC_BY_NAME: dict[str, SlashCommandSpec] = {s.name: s for s in SLASH_COMMANDS}
_ALIAS_TO_NAME: dict[str, str] = {}
for _sp in SLASH_COMMANDS:
    _ALIAS_TO_NAME[_sp.name] = _sp.name
    for _al in _sp.aliases:
        _ALIAS_TO_NAME[_al.lower()] = _sp.name

_NO_ARG_COMMANDS: frozenset[str] = frozenset({"history"})
_BARE_NUM_RE = re.compile(r"^[+]?(?:\d+(?:\.\d*)?|\.\d+)$")
_UNIT_TOKENS: frozenset[str] = frozenset({"mmol", "mol", "umol", "µmol", "μmol", "nmol", "mg", "g", "kg", "ug", "µg", "μg"})


def get_command_spec(name: str) -> SlashCommandSpec | None:
    """按命令名或别名查找 SlashCommandSpec（容忍前导 `/`）。"""
    key = (name or "").strip().lstrip("/").lower()
    canonical = _ALIAS_TO_NAME.get(key)
    return _SPEC_BY_NAME.get(canonical) if canonical else None


def _split_windows_tokens(text: str) -> list[str]:
    """Windows 安全引号分词器：完整保留反斜杠 `\\`，同时支持双引号/单引号包裹含空格路径。"""
    tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    in_token = False
    for ch in text:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                buf.append(ch)
            continue
        if ch in ('"', "'"):
            quote = ch
            in_token = True
        elif ch.isspace():
            if in_token:
                tokens.append("".join(buf))
                buf.clear()
                in_token = False
        else:
            buf.append(ch)
            in_token = True
    if quote is not None:
        raise ValueError(f"引号 {quote} 未闭合，请检查输入。")
    if in_token:
        tokens.append("".join(buf))
    return tokens


def _format_help_overview() -> str:
    lines = ["Slash 快捷命令（零 LLM 延迟，输入 / 触发补全）："]
    for spec in SLASH_COMMANDS:
        lines.append(f"  /{spec.name:<8} {spec.summary}")
    lines.append("提示：输入 /help <命令> 查看详细参数与示例（如 /help audit）。")
    return "\n".join(lines)


def _format_command_help(spec: SlashCommandSpec) -> str:
    lines = [
        f"命令用法：/{spec.name}",
        f"  语法：{spec.usage}",
        f"  说明：{spec.description}",
    ]
    if spec.aliases:
        lines.append("  别名：" + ", ".join(f"/{a}" for a in spec.aliases))
    if spec.examples:
        lines.append("  示例：")
        for ex in spec.examples:
            lines.append(f"    {ex}")
    return "\n".join(lines)


def _format_style_list() -> str:
    lines = ["可用期刊样式预设（输入 /style <名称> 即可一键应用）："]
    for st in list_styles():
        alias_hint = f"（别名：{', '.join(st.aliases[:4])}）" if st.aliases else ""
        lines.append(f"  • {st.name}：{st.bond_length:g}pt 键长，{st.font_name}{alias_hint}")
    return "\n".join(lines)


def _parse_style(raw: str, args: list[str], default_style: str) -> ParsedSlashCommand:
    scope = "auto"
    align = True
    style_parts: list[str] = []
    for tok in args:
        low = tok.lower()
        if low in ("--list", "list") and not style_parts:
            return ParsedSlashCommand(
                name="style", raw=raw, kind="help", message=_format_style_list(), level="info"
            )
        if low == "--all":
            scope = "all"
        elif low == "--selection":
            scope = "selection"
        elif low == "--no-align":
            align = False
        elif tok.startswith("-"):
            return ParsedSlashCommand(
                name="style",
                raw=raw,
                kind="error",
                message=f"未知参数：{tok}\n用法：{_SPEC_BY_NAME['style'].usage}",
                level="error",
            )
        else:
            style_parts.append(tok)

    raw_style = " ".join(style_parts).strip() or (default_style or "ACS 1996")
    preset = resolve_style(raw_style)
    if preset is None:
        supported = "、".join(supported_style_names())
        return ParsedSlashCommand(
            name="style",
            raw=raw,
            kind="error",
            message=f"未知期刊样式：{raw_style}\n可选样式：{supported}\n提示：输入 /style list 查看全部预设及别名。",
            level="error",
        )
    plan = {
        "action": "format_style",
        "format_style": {
            "style": preset.name,
            "scope": scope,
            "align": align,
        },
    }
    return ParsedSlashCommand(
        name="style",
        raw=raw,
        kind="direct_plan",
        plan=plan,
        label=f"/style {preset.name}",
    )


def _parse_lint(raw: str, args: list[str]) -> ParsedSlashCommand:
    scope = "auto"
    fix = False
    balance = False
    for tok in args:
        low = tok.lower()
        if low == "--fix":
            fix = True
        elif low == "--all":
            scope = "all"
        elif low == "--selection":
            scope = "selection"
        elif low == "--balance":
            balance = True
        else:
            return ParsedSlashCommand(
                name="lint",
                raw=raw,
                kind="error",
                message=f"未知参数：{tok}\n用法：{_SPEC_BY_NAME['lint'].usage}",
                level="error",
            )
    plan = {
        "action": "lint_chemistry",
        "lint_chemistry": {
            "scope": scope,
            "fix": fix,
            "check_balance": balance,
        },
    }
    lbl = "/lint --fix" if fix else "/lint"
    return ParsedSlashCommand(name="lint", raw=raw, kind="direct_plan", plan=plan, label=lbl)


def _parse_si(raw: str, args: list[str]) -> ParsedSlashCommand:
    scope = "auto"
    table_only = False
    raw_adducts: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        if low == "--table-only":
            table_only = True
            i += 1
        elif low == "--all":
            scope = "all"
            i += 1
        elif low == "--selection":
            scope = "selection"
            i += 1
        elif low == "--adducts" or low.startswith("--adducts="):
            if "=" in tok:
                val = tok.split("=", 1)[1].strip()
                i += 1
            else:
                if i + 1 >= len(args):
                    return ParsedSlashCommand(
                        name="si",
                        raw=raw,
                        kind="error",
                        message="缺少 --adducts 参数值，示例：/si --adducts [M+H]+,[M+Na]+",
                        level="error",
                    )
                val = args[i + 1].strip()
                i += 2
            for part in val.split(","):
                p = part.strip()
                if p:
                    raw_adducts.append(p)
        else:
            return ParsedSlashCommand(
                name="si",
                raw=raw,
                kind="error",
                message=f"未知参数：{tok}\n用法：{_SPEC_BY_NAME['si'].usage}",
                level="error",
            )

    norm_adducts: list[str] = []
    if raw_adducts:
        for ad in raw_adducts:
            try:
                na = normalize_adduct(ad)
            except IRValidationError as e:
                return ParsedSlashCommand(name="si", raw=raw, kind="error", message=str(e), level="error")
            if na not in norm_adducts:
                norm_adducts.append(na)

    payload: dict[str, Any] = {
        "mode": "si",
        "scope": scope,
        "annotate": not table_only,
    }
    if norm_adducts:
        payload["adducts"] = norm_adducts
    plan = {"action": "annotate_properties", "annotate_properties": payload}
    return ParsedSlashCommand(
        name="si",
        raw=raw,
        kind="direct_plan",
        plan=plan,
        label="/si --table-only" if table_only else "/si",
    )


def _parse_stoich(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args:
        return ParsedSlashCommand(
            name="stoich",
            raw=raw,
            kind="help",
            message=(
                "命令用法：/stoich\n"
                "  请指定反应规模（默认基于当前画布/选区或会话记忆中的反应生成投料当量表）：\n"
                "  语法：/stoich <规模> [--yield 85] [--table-only] [--all|--selection] [--zh|--en]\n"
                "  示例：\n"
                "    /stoich 0.5 mmol\n"
                "    /stoich 100 mg --yield 90 --table-only\n"
                "    /stoich 1.0 --zh"
            ),
            level="info",
        )

    scope = "auto"
    table_only = False
    expected_yield: float | None = None
    locale = ""
    pos: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        if low == "--table-only":
            table_only = True
            i += 1
        elif low == "--all":
            scope = "all"
            i += 1
        elif low == "--selection":
            scope = "selection"
            i += 1
        elif low == "--zh":
            locale = "zh"
            i += 1
        elif low == "--en":
            locale = "en"
            i += 1
        elif low == "--yield" or low.startswith("--yield="):
            if "=" in tok:
                y_raw = tok.split("=", 1)[1].strip()
                i += 1
            else:
                if i + 1 >= len(args):
                    return ParsedSlashCommand(
                        name="stoich",
                        raw=raw,
                        kind="error",
                        message="缺少 --yield 数值，示例：/stoich 0.5 mmol --yield 85",
                        level="error",
                    )
                y_raw = args[i + 1].strip()
                i += 2
            y_clean = y_raw.rstrip("%").strip()
            try:
                y_val = float(y_clean)
            except ValueError:
                return ParsedSlashCommand(
                    name="stoich",
                    raw=raw,
                    kind="error",
                    message=f"无效的预期收率：{y_raw}（请填写 0~100 之间的数值，如 --yield 85）",
                    level="error",
                )
            if not (0.0 < y_val <= 100.0):
                return ParsedSlashCommand(
                    name="stoich",
                    raw=raw,
                    kind="error",
                    message=f"预期收率须在 (0, 100] 范围内，收到：{y_raw}",
                    level="error",
                )
            expected_yield = y_val
        elif tok.startswith("-"):
            return ParsedSlashCommand(
                name="stoich",
                raw=raw,
                kind="error",
                message=f"未知参数：{tok}\n用法：{_SPEC_BY_NAME['stoich'].usage}",
                level="error",
            )
        else:
            pos.append(tok)
            i += 1

    if not pos:
        return ParsedSlashCommand(
            name="stoich",
            raw=raw,
            kind="help",
            message=_format_command_help(_SPEC_BY_NAME["stoich"]),
            level="info",
        )

    if len(pos) == 1 and _BARE_NUM_RE.match(pos[0]):
        scale_str = f"{pos[0]} mmol"
    elif len(pos) == 2 and _BARE_NUM_RE.match(pos[0]) and pos[1].lower() in _UNIT_TOKENS:
        scale_str = f"{pos[0]} {pos[1]}"
    else:
        scale_str = " ".join(pos).strip()

    try:
        parse_scale_string(scale_str)
    except IRValidationError as e:
        return ParsedSlashCommand(name="stoich", raw=raw, kind="error", message=str(e), level="error")

    stoich_payload: dict[str, Any] = {
        "scale": scale_str,
        "use_selection": True,
        "use_memory": True,
        "annotate": not table_only,
        "scope": scope,
    }
    if expected_yield is not None:
        stoich_payload["expected_yield_pct"] = expected_yield
    if locale:
        stoich_payload["locale"] = locale

    plan = {
        "action": "annotate_properties",
        "annotate_properties": {
            "mode": "stoichiometry",
            "annotate": not table_only,
            "scope": scope,
            "stoichiometry": stoich_payload,
        },
    }
    return ParsedSlashCommand(
        name="stoich",
        raw=raw,
        kind="direct_plan",
        plan=plan,
        label=f"/stoich {scale_str}",
    )


def _parse_audit(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args:
        return ParsedSlashCommand(
            name="audit",
            raw=raw,
            kind="error",
            message=f"请提供要批量终审的文件夹路径。\n用法：{_SPEC_BY_NAME['audit'].usage}",
            level="error",
        )

    folder = ""
    style_raw = ""
    fix = False
    dry_run = False
    export_csv = False
    no_recursive = False

    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        if low == "--fix":
            fix = True
            i += 1
        elif low == "--dry-run":
            dry_run = True
            i += 1
        elif low == "--csv":
            export_csv = True
            i += 1
        elif low == "--no-recursive":
            no_recursive = True
            i += 1
        elif low == "--style" or low.startswith("--style="):
            if "=" in tok:
                style_raw = tok.split("=", 1)[1].strip()
                i += 1
            else:
                parts: list[str] = []
                i += 1
                while i < len(args) and not args[i].startswith("--"):
                    parts.append(args[i])
                    i += 1
                style_raw = " ".join(parts).strip()
            if not style_raw:
                return ParsedSlashCommand(
                    name="audit",
                    raw=raw,
                    kind="error",
                    message="缺少 --style 样式名称，示例：/audit C:\\data\\si --style Wiley",
                    level="error",
                )
        elif tok.startswith("-"):
            return ParsedSlashCommand(
                name="audit",
                raw=raw,
                kind="error",
                message=f"未知参数：{tok}\n用法：{_SPEC_BY_NAME['audit'].usage}",
                level="error",
            )
        else:
            if not folder:
                folder = tok
            else:
                return ParsedSlashCommand(
                    name="audit",
                    raw=raw,
                    kind="error",
                    message=f"多余的位置参数：{tok}（若路径含空格，请用双引号包裹）",
                    level="error",
                )
            i += 1

    if not folder:
        return ParsedSlashCommand(
            name="audit",
            raw=raw,
            kind="error",
            message=f"缺少文件夹路径。\n用法：{_SPEC_BY_NAME['audit'].usage}",
            level="error",
        )

    style_name = ""
    if style_raw:
        preset = resolve_style(style_raw)
        if preset is None:
            supported = "、".join(supported_style_names())
            return ParsedSlashCommand(
                name="audit",
                raw=raw,
                kind="error",
                message=f"未知期刊样式：{style_raw}\n可选样式：{supported}",
                level="error",
            )
        style_name = preset.name

    audit_payload: dict[str, Any] = {
        "folder": folder,
        "fix": fix,
        "dry_run": dry_run,
        "export_csv": export_csv,
        "recursive": not no_recursive,
    }
    if style_name:
        audit_payload["style"] = style_name

    plan = {
        "action": "annotate_properties",
        "annotate_properties": {
            "mode": "manuscript_audit",
            "manuscript_audit": audit_payload,
        },
    }
    return ParsedSlashCommand(
        name="audit",
        raw=raw,
        kind="direct_plan",
        plan=plan,
        label=f"/audit {folder}"[:48],
    )


def _parse_memory(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args or args[0].lower() == "show":
        if len(args) > 1:
            return ParsedSlashCommand(
                name="memory",
                raw=raw,
                kind="error",
                message=f"多余的参数：{' '.join(args[1:])}\n用法：{_SPEC_BY_NAME['memory'].usage}",
                level="error",
            )
        return ParsedSlashCommand(name="memory", raw=raw, kind="local", local_action="memory_show")

    sub = args[0].lower()
    if sub == "clear":
        if len(args) > 1:
            return ParsedSlashCommand(
                name="memory",
                raw=raw,
                kind="error",
                message=f"多余的参数：{' '.join(args[1:])}\n用法：/memory clear",
                level="error",
            )
        return ParsedSlashCommand(name="memory", raw=raw, kind="local", local_action="memory_clear")

    if sub == "alias":
        rest = " ".join(args[1:]).strip()
        if not rest:
            return ParsedSlashCommand(
                name="memory",
                raw=raw,
                kind="error",
                message="用法：/memory alias <缩写>=<目标>（示例：/memory alias Ar=4-methoxyphenyl）",
                level="error",
            )
        if "=" in rest:
            sym, tgt = rest.split("=", 1)
            sym, tgt = sym.strip(), tgt.strip()
        elif len(args) >= 3:
            sym = args[1].strip()
            tgt = " ".join(args[2:]).strip()
        else:
            sym, tgt = "", ""
        if not sym or not tgt:
            return ParsedSlashCommand(
                name="memory",
                raw=raw,
                kind="error",
                message="缩写格式无效，请使用：/memory alias <缩写>=<目标>（如 /memory alias Ar=4-methoxyphenyl）",
                level="error",
            )
        return ParsedSlashCommand(
            name="memory",
            raw=raw,
            kind="local",
            local_action="memory_alias",
            args={"symbol": sym, "target": tgt},
        )

    return ParsedSlashCommand(
        name="memory",
        raw=raw,
        kind="error",
        message=f"未知子命令：{args[0]}\n用法：{_SPEC_BY_NAME['memory'].usage}",
        level="error",
    )


def _parse_privacy(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args or args[0].lower() == "toggle":
        if len(args) > 1:
            return ParsedSlashCommand(
                name="privacy",
                raw=raw,
                kind="error",
                message=f"用法：{_SPEC_BY_NAME['privacy'].usage}",
                level="error",
            )
        return ParsedSlashCommand(name="privacy", raw=raw, kind="local", local_action="privacy_toggle")
    if len(args) > 1:
        return ParsedSlashCommand(
            name="privacy",
            raw=raw,
            kind="error",
            message=f"用法：{_SPEC_BY_NAME['privacy'].usage}",
            level="error",
        )
    tok = args[0].lower()
    if tok in ("on", "true", "1", "enable", "开启"):
        return ParsedSlashCommand(
            name="privacy", raw=raw, kind="local", local_action="privacy_set", args={"enabled": True}
        )
    if tok in ("off", "false", "0", "disable", "关闭"):
        return ParsedSlashCommand(
            name="privacy", raw=raw, kind="local", local_action="privacy_set", args={"enabled": False}
        )
    return ParsedSlashCommand(
        name="privacy",
        raw=raw,
        kind="error",
        message=f"无效参数：{args[0]}（可选：on / off / toggle）",
        level="error",
    )


def _parse_profile(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args or (len(args) == 1 and args[0].lower() == "list"):
        return ParsedSlashCommand(name="profile", raw=raw, kind="local", local_action="profile_list")
    name = " ".join(args).strip()
    return ParsedSlashCommand(
        name="profile", raw=raw, kind="local", local_action="profile_switch", args={"name": name}
    )


def _parse_undo_redo(cmd_name: str, raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args:
        steps = 1
    elif len(args) == 1 and args[0].isdigit() and int(args[0]) >= 1:
        steps = int(args[0])
    else:
        return ParsedSlashCommand(
            name=cmd_name,
            raw=raw,
            kind="error",
            message=f"步数必须为正整数，收到：{' '.join(args)}（用法：/{cmd_name} [N]）",
            level="error",
        )
    return ParsedSlashCommand(
        name=cmd_name,
        raw=raw,
        kind="history",
        args={"action": cmd_name, "steps": steps},
    )


def _parse_history(raw: str, args: list[str]) -> ParsedSlashCommand:
    if args:
        return ParsedSlashCommand(
            name="history",
            raw=raw,
            kind="error",
            message=f"/{'history'} 不接受参数（用法：/history）",
            level="error",
        )
    return ParsedSlashCommand(name="history", raw=raw, kind="history", args={"action": "list", "steps": 0})


def _parse_help(raw: str, args: list[str]) -> ParsedSlashCommand:
    if not args:
        return ParsedSlashCommand(name="help", raw=raw, kind="help", message=_format_help_overview(), level="info")
    target = args[0].lstrip("/").lower()
    spec = get_command_spec(target)
    if spec is None:
        suggestions = difflib.get_close_matches(target, list(_ALIAS_TO_NAME.keys()), n=3, cutoff=0.4)
        hint = f"（你是想查：{'、'.join('/' + _ALIAS_TO_NAME[s] for s in dict.fromkeys(suggestions))}？）" if suggestions else ""
        return ParsedSlashCommand(
            name="help",
            raw=raw,
            kind="error",
            message=f"未知命令：/{target}{hint}\n输入 /help 查看全部可用 Slash 命令。",
            level="error",
        )
    return ParsedSlashCommand(name="help", raw=raw, kind="help", message=_format_command_help(spec), level="info")


def parse_slash_command(text: str, *, default_style: str = "ACS 1996") -> ParsedSlashCommand | None:
    """解析以 `/` 开头的 Slash 命令；非 `/` 文本返回 None，未知命令返回 kind='error'（绝不透传给 LLM）。"""
    raw = (text or "").strip()
    if not raw.startswith("/"):
        return None
    if raw == "/":
        return ParsedSlashCommand(
            name="",
            raw=raw,
            kind="error",
            message="请输入具体命令名，或输入 /help 查看全部 12 条 Slash 快捷命令。",
            level="error",
        )

    try:
        tokens = _split_windows_tokens(raw)
    except ValueError as e:
        return ParsedSlashCommand(name="", raw=raw, kind="error", message=str(e), level="error")

    if not tokens:
        return ParsedSlashCommand(name="", raw=raw, kind="error", message="请输入有效命令或 /help。", level="error")

    cmd_tok = tokens[0].lstrip("/").lower()
    args = tokens[1:]
    spec = get_command_spec(cmd_tok)
    if spec is None:
        pool = list(_SPEC_BY_NAME.keys()) + list(_ALIAS_TO_NAME.keys())
        matches = difflib.get_close_matches(cmd_tok, list(dict.fromkeys(pool)), n=3, cutoff=0.45)
        canonical_hints = list(dict.fromkeys(f"/{_ALIAS_TO_NAME[m]}" for m in matches if m in _ALIAS_TO_NAME))
        hint = f"\n相似命令：{', '.join(canonical_hints)}" if canonical_hints else ""
        return ParsedSlashCommand(
            name=cmd_tok,
            raw=raw,
            kind="error",
            message=f"未知命令：/{cmd_tok}{hint}\n输入 /help 查看全部可用 Slash 命令。",
            level="error",
        )

    name = spec.name
    if name == "style":
        return _parse_style(raw, args, default_style)
    if name == "lint":
        return _parse_lint(raw, args)
    if name == "si":
        return _parse_si(raw, args)
    if name == "stoich":
        return _parse_stoich(raw, args)
    if name == "audit":
        return _parse_audit(raw, args)
    if name == "memory":
        return _parse_memory(raw, args)
    if name == "privacy":
        return _parse_privacy(raw, args)
    if name == "profile":
        return _parse_profile(raw, args)
    if name in ("undo", "redo"):
        return _parse_undo_redo(name, raw, args)
    if name == "history":
        return _parse_history(raw, args)
    return _parse_help(raw, args)


def _match_candidates(
    items: list[tuple[str, str, str, str]],
    prefix: str,
    *,
    limit: int,
) -> list[SlashCompletion]:
    """按前缀优先、子串次之过滤候选：(label, insert_text, detail, kind)。"""
    p = (prefix or "").lower()
    if not p:
        return [SlashCompletion(l, ins, d, k) for l, ins, d, k in items[:limit]]
    starts = [it for it in items if it[0].lower().startswith(p)]
    contains = [it for it in items if not it[0].lower().startswith(p) and p in it[0].lower()]
    merged = (starts + contains)[:limit]
    return [SlashCompletion(l, ins, d, k) for l, ins, d, k in merged]


def _quote_if_needed(val: str) -> str:
    return f'"{val}"' if any(ch.isspace() for ch in val) else val


def complete_slash(
    text: str,
    *,
    profiles: list[str] | None = None,
    limit: int = 12,
) -> list[SlashCompletion]:
    """确定性 Slash 补全引擎：支持一级命令补全与二级参数/开关补全。"""
    s = (text or "").lstrip()
    if not s.startswith("/"):
        return []

    has_space = any(ch.isspace() for ch in s)
    if not has_space:
        q = s[1:].lower()
        starts: list[SlashCompletion] = []
        contains: list[SlashCompletion] = []
        for spec in SLASH_COMMANDS:
            ins = f"/{spec.name}" if spec.name in _NO_ARG_COMMANDS else f"/{spec.name} "
            comp = SlashCompletion(
                label=f"/{spec.name}",
                insert_text=ins,
                detail=spec.summary,
                kind="command",
            )
            if not q or spec.name.startswith(q) or any(a.startswith(q) for a in spec.aliases):
                starts.append(comp)
            elif q in spec.name or any(q in a for a in spec.aliases):
                contains.append(comp)
        return (starts + contains)[:limit]

    # 二级参数与选项补全
    trailing_space = s[-1].isspace()
    head, _, rest = s.partition(" ")
    spec = get_command_spec(head)
    if spec is None:
        return []

    if trailing_space:
        cur_prefix = ""
        base = s.rstrip() + " "
        prev_tokens = rest.split()
    else:
        idx = s.rfind(" ")
        base = s[: idx + 1]
        cur_prefix = s[idx + 1 :]
        prev_tokens = rest[: max(0, len(rest) - len(cur_prefix))].split()

    prev_tok = prev_tokens[-1].lower() if prev_tokens else ""
    name = spec.name
    cands: list[tuple[str, str, str, str]] = []

    if name == "style":
        for st in list_styles():
            cands.append((st.name, f"{base}{st.name}", f"{st.bond_length:g}pt · {st.font_name}", "arg"))
        cands.extend([
            ("list", f"{base}list", "查看全部可用期刊样式", "arg"),
            ("--all", f"{base}--all", "作用于整张画布", "option"),
            ("--selection", f"{base}--selection", "仅作用于当前选区", "option"),
            ("--no-align", f"{base}--no-align", "不重排对齐，仅套用样式", "option"),
        ])
    elif name == "lint":
        cands.extend([
            ("--fix", f"{base}--fix", "自动修复可安全修正的问题", "option"),
            ("--all", f"{base}--all", "检查整张画布", "option"),
            ("--selection", f"{base}--selection", "仅检查当前选区", "option"),
            ("--balance", f"{base}--balance", "启用步骤原子守恒校验", "option"),
        ])
    elif name == "si":
        if prev_tok == "--adducts":
            cands.append(("[M+H]+,[M+Na]+", f"{base}[M+H]+,[M+Na]+", "常用正离子双加合", "arg"))
            for ad in HRMS_ADDUCTS[:6]:
                cands.append((ad, f"{base}{ad}", "HRMS 加合离子", "arg"))
        else:
            cands.extend([
                ("--table-only", f"{base}--table-only", "仅输出 SI 汇总表（不改动画布）", "option"),
                ("--adducts", f"{base}--adducts ", "指定 HRMS 加合离子", "option"),
                ("--all", f"{base}--all", "作用于整张画布", "option"),
                ("--selection", f"{base}--selection", "仅作用于当前选区", "option"),
            ])
    elif name == "stoich":
        cands.extend([
            ("0.5 mmol", f"{base}0.5 mmol", "常用小试规模", "arg"),
            ("1.0 mmol", f"{base}1.0 mmol", "标准 1 mmol 规模", "arg"),
            ("100 mg", f"{base}100 mg", "按质量基准投料", "arg"),
            ("--yield", f"{base}--yield ", "指定预期收率（如 85）", "option"),
            ("--table-only", f"{base}--table-only", "仅输出投料表（不改动画布）", "option"),
            ("--all", f"{base}--all", "基于整张画布", "option"),
            ("--selection", f"{base}--selection", "基于当前选区", "option"),
            ("--zh", f"{base}--zh", "中文实验记录文本", "option"),
            ("--en", f"{base}--en", "英文实验记录文本", "option"),
        ])
    elif name == "audit":
        if prev_tok == "--style":
            for st in list_styles():
                cands.append((st.name, f"{base}{st.name}", f"{st.bond_length:g}pt · {st.font_name}", "arg"))
        elif prev_tokens:
            cands.extend([
                ("--style", f"{base}--style ", "指定期刊样式", "option"),
                ("--fix", f"{base}--fix", "自动修复可安全修正的问题", "option"),
                ("--dry-run", f"{base}--dry-run", "仅预检不写回文件", "option"),
                ("--csv", f"{base}--csv", "导出化合物总表 CSV", "option"),
                ("--no-recursive", f"{base}--no-recursive", "不递归扫描子目录", "option"),
            ])
    elif name == "memory":
        if not prev_tokens:
            cands.extend([
                ("show", f"{base}show", "查看实体账本、缩写与快照", "arg"),
                ("clear", f"{base}clear", "清空当前会话记忆", "arg"),
                ("alias", f"{base}alias ", "登记自定义缩写（如 Ar=4-methoxyphenyl）", "arg"),
            ])
    elif name == "privacy":
        if not prev_tokens:
            cands.extend([
                ("on", f"{base}on", "开启保密离线模式", "arg"),
                ("off", f"{base}off", "关闭保密离线模式", "arg"),
                ("toggle", f"{base}toggle", "切换保密模式开关", "arg"),
            ])
    elif name == "profile":
        if not prev_tokens:
            cands.append(("list", f"{base}list", "列出全部配置方案", "arg"))
            for prof in profiles or []:
                cands.append((prof, f"{base}{_quote_if_needed(prof)}", "切换配置方案", "arg"))
    elif name in ("undo", "redo"):
        if not prev_tokens:
            for n in ("1", "2", "3", "5"):
                cands.append((n, f"{base}{n}", f"{'撤销' if name == 'undo' else '重做'} {n} 步", "arg"))
    elif name == "help":
        if not prev_tokens:
            for sp in SLASH_COMMANDS:
                cands.append((sp.name, f"{base}{sp.name}", sp.summary, "arg"))

    return _match_candidates(cands, cur_prefix, limit=limit)


def format_memory_summary(memory) -> str:
    """将 SessionMemory 格式化为面向用户的可读摘要。"""
    if memory is None or getattr(memory, "is_empty", True):
        return "会话化学记忆：\n  当前会话暂无化学记忆（实体、缩写与 IR 快照均为空）。"

    lines = ["会话化学记忆："]
    if getattr(memory, "label_language", "") or getattr(memory, "preferred_show_english", None) is not None:
        lang = getattr(memory, "label_language", "") or (
            "bilingual" if getattr(memory, "preferred_show_english", False) else "zh"
        )
        lines.append(f"  标签语言偏好：{lang}")

    aliases = getattr(memory, "aliases", None) or {}
    if aliases:
        lines.append(f"  自定义缩写（{len(aliases)} 项）：")
        for rec in list(aliases.values())[:12]:
            smi_hint = f" [{rec.smiles}]" if getattr(rec, "smiles", "") else ""
            lines.append(f"    • {rec.symbol} = {rec.target}{smi_hint}")

    entities = getattr(memory, "entities", None) or {}
    if entities:
        lines.append(f"  化学实体账本（{len(entities)} 项）：")
        for rec in list(reversed(list(entities.values())))[:10]:
            name_part = f" ({rec.name})" if rec.name and rec.name.lower() != rec.code.lower() else ""
            smi = getattr(rec, "smiles", "") or ""
            if len(smi) > 42:
                smi = smi[:39] + "…"
            smi_part = f" · {smi}" if smi else ""
            lines.append(f"    • {rec.code}{name_part}{smi_part}")

    snapshots = getattr(memory, "snapshots", None) or []
    if snapshots:
        active_uid = getattr(memory, "active_ir_uid", None)
        lines.append(f"  最近 IR 快照（{len(snapshots)} 条）：")
        for snap in list(reversed(snapshots))[:6]:
            mark = " [当前]" if snap.uid == active_uid else ""
            lines.append(f"    • {snap.uid} ({snap.kind}){mark}")

    return "\n".join(lines)

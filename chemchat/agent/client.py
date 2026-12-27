"""LLM OpenAI 兼容客户端、文本工具调用提取与 plan() 主编排循环。"""
from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request

from ..compounds import lookup
from ..config import (
    ConfidentialModeError,
    GOOGLE_AI_STUDIO_BASE,
    assert_outbound_allowed,
    confidential_scope,
    is_confidential_mode,
    is_connection_refused_error,
    is_google_ai_studio_url,
    is_local_url,
    open_url,
)
from .guards import _find_tool_validation_errors
from .normalize import normalize_tool_args
from .prompts import LOCAL_SYSTEM, SYSTEM, _inject_fallback_prompt
from .schemas import TOOLS, _tools_openai

API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"      # 模型名以 DeepSeek 官方文档为准，设置里可修改


def resolve_api_url(api_base: str | None = None) -> str:
    """标准化 API URL，支持 Ollama / vLLM / LM Studio / OpenAI 兼容中转。"""
    if not api_base or not api_base.strip():
        return API_URL
    base = api_base.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1") or base.endswith("/openai"):
        return f"{base}/chat/completions"
    if is_google_ai_studio_url(base):
        # 只填了 https://generativelanguage.googleapis.com 等根地址时，补全 Gemini 的 OpenAI 兼容端点
        return f"{GOOGLE_AI_STUDIO_BASE}/chat/completions"
    return f"{base}/v1/chat/completions"

class LLMError(Exception):
    """面向用户的错误信息（中文）。"""


_THINK_CLOSED_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAIL_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_THINK_ORPHAN_HEAD_RE = re.compile(r"^.*?</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call\b[^>]*>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*([\s\S]*?)```", re.IGNORECASE)


def strip_think_blocks(t: str) -> str:
    """剥离本地推理模型（DeepSeek-R1 / QwQ / Qwen3 等）输出的 <think>...</think> 思考块。"""
    if not t:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", t)
    cleaned = _THINK_OPEN_TAIL_RE.sub("", cleaned)
    if re.search(r"</(?:think|thinking)>", cleaned, re.IGNORECASE):
        cleaned = _THINK_ORPHAN_HEAD_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_markdown(t: str) -> str:
    """界面日志是纯文本：去掉推理标签与模型偶尔输出的 Markdown 标记。"""
    t = strip_think_blocks(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    return re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)


def _coerce_tool_calls(obj: object, allowed_tools: set[str] | None, start_idx: int) -> list[dict]:
    """将文本中解析出的 JSON 对象归一化为 OpenAI 风格 tool_calls 列表。"""
    if isinstance(obj, list):
        out: list[dict] = []
        for item in obj:
            out.extend(_coerce_tool_calls(item, allowed_tools, start_idx + len(out)))
        return out
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("tool_calls"), list):
        return _coerce_tool_calls(obj["tool_calls"], allowed_tools, start_idx)

    if isinstance(obj.get("function"), dict):
        fn_obj = obj["function"]
        raw_name = fn_obj.get("name")
        raw_args = fn_obj.get("arguments", {})
    else:
        raw_name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
        if raw_name is None:
            # 兜底支持模型直接输出 draw 计划 JSON（如 {"compounds": [...]} 或 {"reaction_steps": [...]}）
            if (allowed_tools is None or "draw" in allowed_tools) and any(
                k in obj for k in ("compounds", "reaction", "reaction_steps", "preset")
            ):
                raw_name = "draw"
                raw_args = obj
            else:
                return []
        else:
            raw_args = None
            for ak in ("arguments", "parameters", "input", "args"):
                if ak in obj:
                    raw_args = obj[ak]
                    break
            if raw_args is None:
                raw_args = {}

    if not isinstance(raw_name, str) or not raw_name.strip():
        return []
    name = raw_name.strip()
    if allowed_tools is not None and name not in allowed_tools:
        return []

    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_args, dict):
        return []

    return [{
        "id": f"fallback_call_{start_idx}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(raw_args, ensure_ascii=False),
        },
    }]


def extract_tool_calls_from_text(
    text: str,
    allowed_tools: set[str] | None = None,
) -> tuple[list[dict], str]:
    """从非严格 tools 协议本地模型返回的文本中提取 JSON 工具调用块。

    返回 (calls, remaining_text)。无法识别为合法工具调用的普通自然语言文本原样保留。
    """
    cleaned = strip_think_blocks(text or "")
    if not cleaned:
        return [], ""

    calls: list[dict] = []
    removal_spans: list[tuple[int, int]] = []

    def _try_payload(raw_json: str, span: tuple[int, int]) -> bool:
        try:
            parsed = json.loads(raw_json.strip())
        except Exception:
            return False
        matched = _coerce_tool_calls(parsed, allowed_tools, len(calls) + 1)
        if not matched:
            return False
        calls.extend(matched)
        removal_spans.append(span)
        return True

    # 1. <tool_call>...</tool_call> 标签块
    for m in _TOOL_CALL_TAG_RE.finditer(cleaned):
        _try_payload(m.group(1), m.span())

    # 2. Markdown ```json ... ``` 代码块
    if not calls:
        for m in _CODE_FENCE_RE.finditer(cleaned):
            _try_payload(m.group(1), m.span())

    # 3. 裸 JSON 对象或数组扫描
    if not calls:
        decoder = json.JSONDecoder()
        pos = 0
        n = len(cleaned)
        while pos < n:
            ch = cleaned[pos]
            if ch in "{[":
                try:
                    parsed, end = decoder.raw_decode(cleaned, pos)
                except json.JSONDecodeError:
                    pos += 1
                    continue
                matched = _coerce_tool_calls(parsed, allowed_tools, len(calls) + 1)
                if matched:
                    calls.extend(matched)
                    removal_spans.append((pos, end))
                    pos = end
                    continue
            pos += 1

    if not removal_spans:
        return calls, cleaned

    # 按区间剔除已被解析为工具调用的 JSON 文本
    pieces: list[str] = []
    cursor = 0
    for s, e in sorted(removal_spans):
        if s > cursor:
            pieces.append(cleaned[cursor:s])
        cursor = max(cursor, e)
    if cursor < len(cleaned):
        pieces.append(cleaned[cursor:])
    rem = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    return calls, rem


def _is_tools_unsupported_error(code: int, body: str) -> bool:
    if code not in (400, 422, 500):
        return False
    low = (body or "").lower()
    needles = (
        "does not support tools",
        "tools not supported",
        "auto-tool-choice",
        "tool choice",
        "tool_choice",
        "function calling",
        'unknown field "tools"',
        "not support tool",
    )
    return any(n in low for n in needles)

def _explain_http(code: int, body: str, url: str = "") -> str:
    detail = ""
    try:
        data = json.loads(body)
        if isinstance(data, list) and data:      # Gemini 有时返回 [{"error": {...}}]
            data = data[0]
        detail = data.get("error", {}).get("message", "")
    except Exception:
        pass
    if is_google_ai_studio_url(url):
        platform, name = "Google AI Studio（aistudio.google.com）", "Gemini"
    else:
        platform, name = "DeepSeek 开放平台", "DeepSeek"
    hint = {
        400: "请求格式有误（可能是模型名不对，或 API Key 无效，请检查界面里的模型名与 Key）",
        401: f"API Key 无效或填写有误，请到 {platform} 检查/重新创建",
        402: f"账户余额不足，请到 {platform} 充值",
        403: f"无权访问（API Key 无效、未启用该 API 或所在地区不受支持），请到 {platform} 检查",
        404: "模型不存在（请检查模型名，或点击 ⟳ 刷新模型列表）",
        422: "请求参数有误（可能是模型名不对）",
        429: "请求太频繁或额度已用完，请稍后再试",
    }.get(code, f"{name} 服务端错误，请稍后再试" if code >= 500 else "请求被拒绝")
    return f"{hint}（HTTP {code}{'：' + detail if detail else ''}）"

def _is_timeout_error(err: BaseException) -> bool:
    if isinstance(err, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(err, "reason", None)
    if isinstance(reason, BaseException) and _is_timeout_error(reason):
        return True
    return "timed out" in str(err).lower()


def chat(messages, api_key: str, model: str = DEFAULT_MODEL, tools=None, timeout: float = 120.0,
         temperature: float = 0.0, api_base: str = "", *, confidential: bool | None = None,
         include_tools: bool = True, _state: dict | None = None) -> dict:
    url = resolve_api_url(api_base)
    assert_outbound_allowed(url, service="大模型 API", confidential=confidential)
    is_local = is_local_url(url)
    effective_key = api_key or ("sk-local" if is_local else "")
    if not effective_key and not is_local:
        raise LLMError("请先在设置里填写 API Key")

    eff_include_tools = include_tools if _state is None else bool(_state.get("include_tools", include_tools))
    send_messages = messages if eff_include_tools else _inject_fallback_prompt(messages, tools)
    payload: dict = {
        "model": model,
        "messages": send_messages,
        "temperature": temperature,
        "stream": False,
    }
    if eff_include_tools:
        payload["tools"] = _tools_openai(tools, compact=is_local)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if effective_key:
        headers["Authorization"] = f"Bearer {effective_key}"
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    last = None
    for attempt in range(2):                                   # 网络抖动重试一次
        try:
            with open_url(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if eff_include_tools and _is_tools_unsupported_error(e.code, err_body):
                if _state is not None:
                    _state["include_tools"] = False
                return chat(
                    messages,
                    api_key,
                    model=model,
                    tools=tools,
                    timeout=timeout,
                    temperature=temperature,
                    api_base=api_base,
                    confidential=confidential,
                    include_tools=False,
                    _state=_state,
                )
            raise LLMError(_explain_http(e.code, err_body, url))
        except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as e:
            last = e
            if is_local and _is_timeout_error(e):
                raise LLMError(
                    f"本地大模型响应超时（超过 {int(timeout)} 秒）。若模型显存溢出到 CPU（如 14B 跑在 8GB 显存上）"
                    "或思考过程过长，建议改用可全显存运行的 7B/8B 模型（如 qwen2.5:7b / qwen3:8b）。"
                ) from e
            time.sleep(1.5)
    if is_local and last is not None and is_connection_refused_error(last):
        if "11434" in url or "ollama" in url.lower():
            raise LLMError(
                f"本地 Ollama 服务未启动（无法连接 {url}）。请先运行 Ollama 桌面程序或执行 `ollama serve`，再在 ChemChat 发送请求。"
            )
        raise LLMError(f"本地大模型服务未启动（无法连接 {url}）。请先启动 Ollama / vLLM / LM Studio 后重试。")
    raise LLMError(f"无法连接大模型服务 {url}（{last}）。请检查网络/本地模型设置后重试。")


def _loop(request, api_key, model, system, tools, handle, log, chat_fn, max_rounds=12):
    """通用的工具调用循环。handle(name, args) -> (给模型的工具结果 dict, 终止载荷或 None)。
    任一工具返回非 None 的终止载荷时结束循环。返回 (最终文字, 终止载荷)。"""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    allowed_tools = {t["name"] for t in tools} if tools else None
    for _ in range(max_rounds):
        log("思考中…")
        msg = chat_fn(messages, api_key, model, tools)["choices"][0]["message"]
        raw_content = msg.get("content") or ""
        clean_content = strip_think_blocks(raw_content)
        native_calls = msg.get("tool_calls") or []
        for i, nc in enumerate(native_calls):            # 部分服务（如 Gemini 兼容端点）可能不返回 id
            if isinstance(nc, dict) and not nc.get("id"):
                nc["id"] = f"call_{len(messages)}_{i}"
        if native_calls:
            calls = native_calls
            used_fallback = False
            text = strip_markdown(clean_content)
        else:
            calls, rem = extract_tool_calls_from_text(clean_content, allowed_tools=allowed_tools)
            used_fallback = bool(calls)
            text = strip_markdown(rem if used_fallback else clean_content)
        entry = {"role": "assistant", "content": clean_content}
        if msg.get("reasoning_content"):
            entry["reasoning_content"] = msg["reasoning_content"]
        if native_calls:
            entry["tool_calls"] = native_calls
        messages.append(entry)
        if not calls:
            return text, None
        payload = None
        for c in calls:
            fn = c["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            args = normalize_tool_args(fn["name"], args, request=request)
            log(f"调用工具：{fn['name']}  {json.dumps(args, ensure_ascii=False)[:120]}")
            out, done = handle(fn["name"], args)
            if out.get("error"):
                log(f"  工具返回错误：{out['error']}")
            if done is not None:
                payload = done
            result_json = json.dumps({k: v for k, v in out.items() if k != "preview"}, ensure_ascii=False)
            if not used_fallback:
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result_json})
            else:
                messages.append({
                    "role": "user",
                    "content": (
                        f"[工具 {fn['name']} 返回结果]\n{result_json}\n"
                        "请根据结果继续调用下一个工具（输出 JSON 块）或直接提交最终工具。"
                    ),
                })
        if payload is not None:
            return text, payload
    return "工具调用轮数过多，请把需求拆小一些再试。", None


def run_tool(name: str, args: dict, use_pubchem: bool = True) -> dict:
    try:
        if name == "lookup_compound":
            return lookup(args["name"], use_pubchem=use_pubchem)
        if name == "check_smiles":
            from ..chem2d import describe
            return dict(valid=True, **describe(args["smiles"]))
        return dict(error=f"unknown tool {name}")
    except Exception as e:                       # 错误交还给模型，让它自己修正
        return dict(error=str(e))

def plan(request: str, api_key: str, model: str = DEFAULT_MODEL, log=lambda s: None,
         use_pubchem: bool = True, chat_fn=None, api_base: str = "",
         confidential: bool | None = None) -> dict:
    """返回 dict(text=模型文字, plan=清单或 None)。plan = {compounds, preset, preset_language, columns, show_*, notes...}"""
    url = resolve_api_url(api_base)
    eff_conf = is_confidential_mode() if confidential is None else bool(confidential)
    assert_outbound_allowed(url, service="大模型 API", confidential=eff_conf)
    is_local = is_local_url(url)
    if not api_key and not is_local:
        raise LLMError("请先在设置里填写 API Key（DeepSeek 或 Google AI Studio）")

    eff_pubchem = bool(use_pubchem) and not eff_conf
    system_prompt = LOCAL_SYSTEM if is_local else SYSTEM
    if eff_conf:
        system_prompt += (
            "\n17. 保密离线模式已开启：PubChem 公网查询已完全禁用，仅可使用本地词典/缓存与 RDKit 解析。"
            "每个化合物（包括常见分子如联苯/阿司匹林）都必须附上准确的 smiles 字段（与可读 name/label 一起填写），"
            "拿不准分子式或手性时先调用 check_smiles 校验。"
        )

    tool_repairs: dict[str, int] = {}

    def _guard_tool(name: str, args: dict, prefix: str) -> dict | None:
        if tool_repairs.get(name, 0) >= 2:
            return None
        errs = _find_tool_validation_errors(name, args)
        if not errs:
            return None
        tool_repairs[name] = tool_repairs.get(name, 0) + 1
        return {"error": prefix + "；".join(errs)}

    def handle(name, args):
        if name == "draw":
            err = _guard_tool(
                name,
                args,
                "以下化合物的 SMILES 无效且本地词典未收录，请修正（建议先用 check_smiles 校验）后重新调用 draw：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "清单已提交，正在画"}, args
        if name == "format_style":
            return {"ok": True, "note": "样式规范化指令已提交"}, {
                "action": "format_style",
                "format_style": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "generate_scope":
            err = _guard_tool(
                name,
                args,
                "generate_scope 的 SMILES 校验未通过，请修正后重新调用 generate_scope：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "底物拓展表生成指令已提交"}, {
                "action": "generate_scope",
                "generate_scope": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "lint_chemistry":
            return {"ok": True, "note": "化学合理性自检指令已提交"}, {
                "action": "lint_chemistry",
                "lint_chemistry": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "annotate_properties":
            err = _guard_tool(
                name,
                args,
                "annotate_properties 参数校验未通过，请修正后重新调用 annotate_properties：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "annotate_properties",
                "annotate_properties": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "SI 理化性质 / 投料表标注指令已提交"}, payload
        if name == "import_structures":
            err = _guard_tool(
                name,
                args,
                "import_structures 参数或 SMILES 校验未通过，请修正后重新调用 import_structures：",
            )
            if err is not None:
                return err, None
            kind = str(args.get("kind") or "structures").strip().lower()
            src = str(args.get("source") or "text").strip().lower()
            draw_scheme = args.get("draw_scheme", True) is not False
            if (
                kind == "experimental"
                and args.get("reaction_steps")
                and not args.get("si_entries")
                and src == "text"
                and draw_scheme
            ):
                return {"ok": True, "note": "实验段落反应式抽取指令已提交"}, {
                    "reaction_steps": list(args["reaction_steps"]),
                    "title": str(args.get("title") or "").strip(),
                    "experimental_text": str(args.get("content") or ""),
                    "notes": args.get("notes", ""),
                }
            return {"ok": True, "note": "批量导入与文献抽取指令已提交"}, {
                "action": "import_structures",
                "import_structures": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "export_structures":
            return {"ok": True, "note": "多格式导出指令已提交"}, {
                "action": "export_structures",
                "export_structures": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "draw_catalytic_cycle":
            err = _guard_tool(
                name,
                args,
                "draw_catalytic_cycle 结构或 SMILES 校验未通过，请修正后重新调用 draw_catalytic_cycle：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "催化循环绘制指令已提交"}, payload
        if name == "draw_mechanism":
            err = _guard_tool(
                name,
                args,
                "draw_mechanism 校验未通过，请修正后重新调用 draw_mechanism：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "draw_mechanism",
                "draw_mechanism": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "反应机理绘制指令已提交"}, payload
        if name == "draw_energy_profile":
            err = _guard_tool(
                name,
                args,
                "draw_energy_profile 参数校验未通过，请修正后重新调用 draw_energy_profile：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "draw_energy_profile",
                "draw_energy_profile": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "自由能剖面图绘制指令已提交"}, payload
        if name == "edit_canvas":
            err = _guard_tool(
                name,
                args,
                "edit_canvas 的 SMILES 校验未通过，请修正后重新调用 edit_canvas：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "局部微调指令已提交"}, {
                "action": "edit_canvas",
                "edit_canvas": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "history_control":
            return {"ok": True, "note": "历史控制指令已提交"}, {
                "action": "history_control",
                "history_control": dict(args),
                "notes": args.get("notes", ""),
            }
        return run_tool(name, args, eff_pubchem), None

    chat_state = {"include_tools": True}
    fn = chat_fn or (
        lambda msgs, k, m, tls: chat(msgs, k, m, tls, api_base=api_base, confidential=eff_conf, _state=chat_state)
    )
    with confidential_scope(eff_conf):
        text, p = _loop(request, api_key, model, system_prompt, TOOLS, handle, log, fn)
    if p is not None and p.get("action") not in (
        "format_style",
        "generate_scope",
        "lint_chemistry",
        "annotate_properties",
        "import_structures",
        "export_structures",
        "draw_catalytic_cycle",
        "draw_mechanism",
        "draw_energy_profile",
        "edit_canvas",
        "history_control",
    ):
        p["compounds"] = [
            c for c in (p.get("compounds") or [])
            if c.get("name") or c.get("smiles") or c.get("coord_template")
        ]
    return dict(text=text, plan=p)

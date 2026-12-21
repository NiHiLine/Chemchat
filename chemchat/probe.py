"""模型服务探测与推荐（API 地址预设、模型列表自动发现与推荐）。"""
from __future__ import annotations
import json
import time
import urllib.error
import urllib.request

from .config import (
    GOOGLE_AI_STUDIO_BASE,
    ConfidentialModeError,
    assert_outbound_allowed,
    is_google_ai_studio_url,
    is_connection_refused_error,
    is_local_url,
    open_url,
)

# 常用兼容 API 地址预设
API_BASE_PRESETS: list[tuple[str, str]] = [
    ("https://api.deepseek.com", "DeepSeek 官方"),
    (GOOGLE_AI_STUDIO_BASE, "Google AI Studio (Gemini)"),
    ("https://api.siliconflow.cn", "SiliconFlow (硅基流动)"),
    ("http://127.0.0.1:11434/v1", "Ollama (本地)"),
    ("http://127.0.0.1:8000/v1", "vLLM (本地)"),
    ("http://127.0.0.1:1234/v1", "LM Studio (本地)"),
    ("https://api.openai.com", "OpenAI 官方"),
]

# 云端服务一键预设
CLOUD_LLM_PRESETS: dict[str, dict] = {
    "deepseek": {
        "label": "DeepSeek 官方",
        "api_base": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
        "confidential_mode": False,
    },
    "google": {
        "label": "Google AI Studio (Gemini)",
        "api_base": GOOGLE_AI_STUDIO_BASE,
        "default_model": "gemini-2.5-flash",
        "confidential_mode": False,
    },
}

# 本地私有化模型一键预设
LOCAL_LLM_PRESETS: dict[str, dict] = {
    "ollama": {
        "label": "Ollama (本机 :11434)",
        "api_base": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5-coder:latest",
        "confidential_mode": True,
    },
    "vllm": {
        "label": "vLLM (本机 :8000)",
        "api_base": "http://127.0.0.1:8000/v1",
        "default_model": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "confidential_mode": True,
    },
    "lmstudio": {
        "label": "LM Studio (本机 :1234)",
        "api_base": "http://127.0.0.1:1234/v1",
        "default_model": "qwen2.5-coder-7b-instruct",
        "confidential_mode": True,
    },
}

# 各厂商常用模型推荐
RECOMMENDED_MODELS: dict[str, list[str]] = {
    "deepseek": [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "google": [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemini-pro-latest",
    ],
    "siliconflow": [
        "deepseek-ai/DeepSeek-V3",
        "deepseek-ai/DeepSeek-R1",
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen2.5-Coder-32B-Instruct",
    ],
    "ollama": [
        "qwen2.5-coder:latest",
        "qwen2.5:latest",
        "deepseek-r1:latest",
        "llama3.3:latest",
        "mistral:latest",
    ],
    "vllm": [
        "Qwen/Qwen2.5-Coder-32B-Instruct",
        "deepseek-ai/DeepSeek-V3",
        "Qwen/Qwen2.5-72B-Instruct",
        "default",
    ],
    "lmstudio": [
        "qwen2.5-coder-7b-instruct",
        "deepseek-r1-distill-qwen-7b",
        "qwen2.5-14b-instruct",
        "local-model",
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "o3-mini",
        "o1",
        "gpt-4-turbo",
    ],
}


def detect_provider(api_base: str = "", api_key: str = "") -> str:
    """根据 API 地址或 Key 识别服务商类型。"""
    base = (api_base or "").strip().lower()
    key = (api_key or "").strip().lower()
    if is_google_ai_studio_url(base) or "gemini" in base or key.startswith("aiza"):
        return "google"
    if "siliconflow" in base:
        return "siliconflow"
    if "11434" in base or "ollama" in base:
        return "ollama"
    if "1234" in base or "lmstudio" in base or "lm-studio" in base:
        return "lmstudio"
    if "8000" in base or "vllm" in base:
        return "vllm"
    if "openai" in base or key.startswith("sk-proj-"):
        return "openai"
    if not base or "deepseek" in base:
        return "deepseek"
    return "custom"


def get_recommended_models(api_base: str = "", api_key: str = "") -> list[str]:
    """根据 API 地址或 API Key 前缀智能推荐匹配的模型列表。"""
    provider = detect_provider(api_base, api_key)
    return list(RECOMMENDED_MODELS.get(provider, RECOMMENDED_MODELS["deepseek"]))


def _normalize_probe_base(api_base: str = "") -> str:
    base = (api_base or "").strip().rstrip("/")
    if not base:
        return "https://api.deepseek.com"
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")].rstrip("/")
    return base


def probe_models(
    api_base: str = "",
    api_key: str = "",
    timeout: float = 4.0,
    *,
    confidential: bool | None = None,
) -> list[str]:
    """向 API 端点探测可用模型列表（支持 OpenAI 兼容端点、vLLM、LM Studio 及 Ollama）。

    返回按名称排序的模型 ID 列表。若保密模式拦截或连接失败则抛出相应异常。
    """
    base = _normalize_probe_base(api_base)
    assert_outbound_allowed(base, service="模型列表探测", confidential=confidential)
    provider = detect_provider(base, api_key)

    # 构建候选 URL
    candidates: list[str] = []
    if provider == "google" and is_google_ai_studio_url(base):
        if not base.endswith("/openai"):
            base = GOOGLE_AI_STUDIO_BASE
        candidates.append(f"{base}/models")
    elif base.endswith("/v1"):
        candidates.append(f"{base}/models")
        if provider == "ollama":
            root_base = base[:-3].rstrip("/")
            if root_base:
                candidates.append(f"{root_base}/api/tags")
    else:
        candidates.append(f"{base}/v1/models")
        candidates.append(f"{base}/models")
        if provider == "ollama":
            candidates.append(f"{base}/api/tags")

    headers = {
        "User-Agent": "ChemChat/1.1",
        "Accept": "application/json",
    }
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    last_err: Exception | None = None
    for url in candidates:
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with open_url(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = _extract_model_ids(data)
            if provider == "google":
                # Gemini 返回 "models/gemini-2.5-flash"，去掉前缀；只保留可对话的 gemini 系列
                stripped = [m[len("models/"):] if m.startswith("models/") else m for m in models]
                chat_like = [m for m in stripped if "gemini" in m.lower() and "embedding" not in m.lower()]
                models = chat_like or stripped
            if models:
                return models
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (401, 403):
                raise RuntimeError(f"认证失败 ({e.code})：请检查 API Key 是否正确") from e
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue

    if last_err:
        if is_local_url(base) and is_connection_refused_error(last_err):
            if provider == "ollama":
                raise RuntimeError("未检测到运行中的 Ollama 服务：请先启动 Ollama（或执行 ollama serve）后再试。")
            raise RuntimeError(f"本地模型服务未启动（{base} 拒绝连接），请先启动对应本地推理服务后再试。")
        raise RuntimeError(f"无法获取模型列表：{last_err}")
    raise RuntimeError("服务未返回任何可用模型")


def probe_connection(
    api_base: str = "",
    api_key: str = "",
    timeout: float = 4.0,
    *,
    confidential: bool | None = None,
) -> dict:
    """探测本地或远端 LLM 服务连通性与可用模型列表，返回结构化诊断结果。"""
    base = _normalize_probe_base(api_base)
    provider = detect_provider(base, api_key)
    local = is_local_url(base)
    t0 = time.monotonic()
    try:
        models = probe_models(base, api_key, timeout=timeout, confidential=confidential)
        return {
            "ok": True,
            "provider": provider,
            "url": base,
            "is_local": local,
            "models": models,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "blocked": False,
            "error": "",
        }
    except ConfidentialModeError as e:
        return {
            "ok": False,
            "provider": provider,
            "url": base,
            "is_local": local,
            "models": [],
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "blocked": True,
            "error": str(e),
        }
    except Exception as e:
        return {
            "ok": False,
            "provider": provider,
            "url": base,
            "is_local": local,
            "models": [],
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "blocked": False,
            "error": str(e),
        }


def _extract_model_ids(data: object) -> list[str]:
    """从不同服务返回的 JSON 中提取模型名称。"""
    found: set[str] = set()
    if isinstance(data, dict):
        # OpenAI 标准格式: {"data": [{"id": "model_name"}, ...]}
        items = data.get("data")
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and "id" in it and isinstance(it["id"], str):
                    found.add(it["id"])
                elif isinstance(it, str):
                    found.add(it)
        # Ollama /api/tags 格式: {"models": [{"name": "model_name"}, ...]}
        tags = data.get("models")
        if isinstance(tags, list):
            for it in tags:
                if isinstance(it, dict) and "name" in it and isinstance(it["name"], str):
                    found.add(it["name"])
                elif isinstance(it, str):
                    found.add(it)
    elif isinstance(data, list):
        for it in data:
            if isinstance(it, dict):
                mid = it.get("id") or it.get("name")
                if isinstance(mid, str):
                    found.add(mid)
            elif isinstance(it, str):
                found.add(it)

    # 排序：将 chat / coder 常用模型放在前面
    def _sort_key(name: str):
        low = name.lower()
        priority = 0
        if "chat" in low or "v3" in low:
            priority -= 20
        if "reasoner" in low or "r1" in low:
            priority -= 15
        if "coder" in low:
            priority -= 10
        return (priority, low)

    return sorted(found, key=_sort_key)

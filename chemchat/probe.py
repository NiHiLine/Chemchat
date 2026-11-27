"""模型服务探测与推荐（API 地址预设、模型列表自动发现与推荐）。"""
from __future__ import annotations
import json
import urllib.error
import urllib.request
from typing import Sequence

# 常用兼容 API 地址预设
API_BASE_PRESETS: list[tuple[str, str]] = [
    ("https://api.deepseek.com", "DeepSeek 官方"),
    ("https://api.siliconflow.cn", "SiliconFlow (硅基流动)"),
    ("http://localhost:11434", "Ollama (本地)"),
    ("http://localhost:8000", "vLLM / 本地服务"),
    ("https://api.openai.com", "OpenAI 官方"),
]

# 各厂商常用模型推荐
RECOMMENDED_MODELS: dict[str, list[str]] = {
    "deepseek": [
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "siliconflow": [
        "deepseek-ai/DeepSeek-V3",
        "deepseek-ai/DeepSeek-R1",
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen2.5-Coder-32B-Instruct",
    ],
    "ollama": [
        "deepseek-r1:latest",
        "qwen2.5-coder:latest",
        "qwen2.5:latest",
        "llama3.3:latest",
        "mistral:latest",
    ],
    "vllm": [
        "deepseek-ai/DeepSeek-V3",
        "qwen2.5-coder",
        "default",
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "o3-mini",
        "o1",
        "gpt-4-turbo",
    ],
}


def get_recommended_models(api_base: str = "", api_key: str = "") -> list[str]:
    """根据 API 地址或 API Key 前缀智能推荐匹配的模型列表。"""
    base = (api_base or "").strip().lower()
    key = (api_key or "").strip().lower()

    if "siliconflow" in base:
        return list(RECOMMENDED_MODELS["siliconflow"])
    if "11434" in base or "ollama" in base:
        return list(RECOMMENDED_MODELS["ollama"])
    if "8000" in base or "vllm" in base:
        return list(RECOMMENDED_MODELS["vllm"])
    if "openai" in base or key.startswith("sk-proj-"):
        return list(RECOMMENDED_MODELS["openai"])

    # 默认/DeepSeek
    return list(RECOMMENDED_MODELS["deepseek"])


def probe_models(api_base: str = "", api_key: str = "", timeout: float = 4.0) -> list[str]:
    """向 API 端点探测可用模型列表（支持 OpenAI 兼容端点及 Ollama）。
    
    返回按名称排序的模型 ID 列表。若连接失败或返回异常则抛出相应异常。
    """
    base = (api_base or "").strip().rstrip("/")
    if not base:
        base = "https://api.deepseek.com"

    # 构建候选 URL
    candidates: list[str] = []
    if base.endswith("/v1"):
        candidates.append(f"{base}/models")
    else:
        candidates.append(f"{base}/v1/models")
        candidates.append(f"{base}/models")
        if "11434" in base or "ollama" in base:
            candidates.append(f"{base}/api/tags")

    headers = {
        "User-Agent": "ChemChat/1.0",
        "Accept": "application/json",
    }
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    last_err: Exception | None = None
    for url in candidates:
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = _extract_model_ids(data)
            if models:
                return models
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (401, 403):
                raise RuntimeError(f"认证失败 ({e.code})：请检查 API Key 是否正确") from e
            # 404 则继续尝试下一个候选地址
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue

    if last_err:
        raise RuntimeError(f"无法获取模型列表：{last_err}")
    raise RuntimeError("服务未返回任何可用模型")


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

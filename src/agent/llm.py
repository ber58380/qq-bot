from __future__ import annotations

import os
from urllib.parse import urlparse

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


def _is_openai_available(base_url: str, api_key: str) -> tuple[bool, str]:
    """探测 OpenAI 兼容服务（如本地 Strata）是否已启动可用"""
    url = f"{base_url.rstrip('/')}/models"
    host = (urlparse(base_url).hostname or "").lower()
    is_local = host in {"127.0.0.1", "localhost", "::1"}
    try:
        with httpx.Client(timeout=2.0, trust_env=not is_local) as client:
            resp = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
        if resp.is_success:
            return True, ""
        return False, f"HTTP {resp.status_code}"
    except httpx.HTTPError as e:
        return False, str(e)


def get_llm(temperature: float = 0.7) -> BaseChatModel:
    """优先连接 OpenAI 兼容模型（如 Strata Qwen4），不可用时自动回退到本地 Ollama"""
    openai_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    openai_model = os.getenv("OPENAI_MODEL", "").strip()
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip() or "strata-local"

    if openai_base_url and openai_model:
        ok, reason = _is_openai_available(openai_base_url, openai_api_key)
        if ok:
            print(f"[LLM] 使用 OpenAI 兼容模型：{openai_model} ({openai_base_url})")
            return ChatOpenAI(
                model=openai_model,
                base_url=openai_base_url,
                api_key=SecretStr(openai_api_key),
                temperature=temperature,
            )
        print(f"[LLM] OpenAI 兼容服务不可用（{reason}），自动回退到 Ollama")

    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b").strip()
    print(f"[LLM] 使用本地 Ollama 模型：{ollama_model} ({ollama_base_url})")
    return ChatOllama(
        model=ollama_model,
        base_url=ollama_base_url,
        temperature=temperature,
        reasoning=False,  # 关闭深度思考
    )

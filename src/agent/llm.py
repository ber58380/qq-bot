import os
from langchain_ollama import ChatOllama


def get_llm(temperature: float = 0.7) -> ChatOllama:
    """根据环境变量创建本地Ollama模型实例"""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        reasoning=False,  # 关闭深度思考
    )

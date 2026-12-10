from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, BaseMessage

from agent.service import AgentService


class _FakeLLM:
    """极简假 LLM：按预设队列依次返回 AIMessage，并记录每次收到的消息数。"""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.received_history_lengths: list[int] = []

    def bind_tools(self, tools: Sequence[Any]) -> "_FakeLLM":
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.received_history_lengths.append(len(messages))
        return self._responses.pop(0)


@respx.mock
async def test_agent_service_tool_call_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    respx.get("https://api.exchangerate-api.com/v4/latest/USD").mock(
        return_value=httpx.Response(200, json={"rates": {"CNY": 7.25}})
    )
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_exchange_rate",
                        "args": {"source_currency": "USD", "target_currency": "CNY"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="当前 1 美元约等于 7.25 人民币。"),
        ]
    )
    monkeypatch.setattr("agent.graph.get_llm", lambda: fake_llm)
    monkeypatch.setattr("agent.service.load_mcp_tools", AsyncMock(return_value=[]))

    service = AgentService(debug=False)
    await service.start()
    reply = await service.chat("session_tool", "美元换人民币汇率是多少？")

    assert "7.25" in reply.text
    assert len(fake_llm.received_history_lengths) == 2  # 确认经历了 2 轮推理闭环


async def test_agent_service_memory_isolation_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_llm = _FakeLLM(
        [
            AIMessage(content="你好，小明！"),
            AIMessage(content="你叫小明。"),
            AIMessage(content="我还不认识你。"),
            AIMessage(content="重置后我也不认识你了。"),
        ]
    )
    monkeypatch.setattr("agent.graph.get_llm", lambda: fake_llm)
    monkeypatch.setattr("agent.service.load_mcp_tools", AsyncMock(return_value=[]))

    service = AgentService(debug=False)
    await service.start()

    # session_a 第 1 轮：System + Human = 2 条消息
    await service.chat("session_a", "我叫小明")
    # session_a 第 2 轮：System + 历史2条 + 新Human = 4 条消息（记忆生效）
    await service.chat("session_a", "我叫什么？")
    # session_b 第 1 轮：独立会话，只有 System + Human = 2 条消息（隔离生效）
    await service.chat("session_b", "我叫什么？")
    # 重置 session_a 后再问：回到 2 条消息（reset 生效）
    await service.reset("session_a")
    await service.chat("session_a", "我叫什么？")

    assert fake_llm.received_history_lengths == [2, 4, 2, 2]

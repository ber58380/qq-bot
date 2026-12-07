from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from .graph import build_graph
from langgraph.checkpoint.base import BaseCheckpointSaver

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph


class AgentService:
    """对外统一暴露的Agent服务层"""

    def __init__(self, debug: bool = False) -> None:
        self._graph: CompiledStateGraph = build_graph()
        self.debug: bool = debug

    async def chat(self, thread_id: str, user_input: str) -> str:
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 10,  # 防止模型陷入工具调用死循环
        }
        inputs = {"messages": [HumanMessage(content=user_input)]}

        final_reply = ""
        try:
            async for event in self._graph.astream(
                inputs, config=config, stream_mode="updates"
            ):
                for node_name, update in event.items():
                    for msg in update.get("messages", []):
                        if isinstance(msg, AIMessage):
                            if msg.tool_calls:
                                if self.debug:
                                    print(
                                        f"[DEBUG {node_name}] 调用工具：{msg.tool_calls}"
                                    )
                            elif msg.content:
                                final_reply = str(msg.content)
                        elif isinstance(msg, ToolMessage) and self.debug:
                            print(f"[DEBUG {node_name}] 工具返回：{msg.content}")
        except GraphRecursionError:
            return "抱歉，处理这个问题时调用工具次数过多，已自动中止，请换个方式再试"
        except Exception as e:
            return f"抱歉，Agent处理时遇到内部错误：{e}"

        return final_reply or "模型没有返回有效文本内容"

    async def reset(self, thread_id: str) -> None:
        """清空指定会话的记忆"""
        if isinstance(self._graph.checkpointer, BaseCheckpointSaver):
            await self._graph.checkpointer.adelete_thread(thread_id)

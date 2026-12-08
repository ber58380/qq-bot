from __future__ import annotations
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from .llm import get_llm
from collections.abc import Sequence

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from langchain_core.tools import BaseTool


SYSTEM_PROMPT = """你是一个运行在 QQ 中的智能助手，性格友好、回答简洁自然。
当用户的问题需要实时数据（如汇率查询）或图片合成/伪装处理时，优先调用可用工具完成，不要编造结果。
如果用户消息中附带了本地图片路径，请按用户意图将对应路径传给图片处理工具；如果缺少其中一张图片路径，先向用户询问或提醒补发。
如果工具返回了错误信息，请根据提示修正参数重试，或者如实向用户说明情况。
"""


def build_graph(tools: Sequence[BaseTool]) -> CompiledStateGraph:
    """组装并编译ReAct风格的LangGraph Agent"""
    tool_list = list(tools)
    llm_with_tools = get_llm().bind_tools(tool_list)

    async def agent_node(state: MessagesState) -> MessagesState:
        """agent推理节点"""
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tool_list))

    graph.add_edge(START, "agent")
    # 没有tool_calls后自动到END
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=MemorySaver())

from __future__ import annotations
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from .llm import get_llm
from .tools import TOOLS

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


SYSTEM_PROMPT = """你是一个运行在 QQ 中的智能助手，性格友好、回答简洁自然。
当用户的问题需要实时数据或外部信息（例如汇率查询）时，优先调用可用工具获取准确信息，不要编造数据。
如果工具返回了错误信息，请根据提示修正参数重试，或者如实向用户说明情况。
"""


def build_graph() -> CompiledStateGraph:
    """组装并编译ReAct风格的LangGraph Agent"""
    llm_with_tools = get_llm().bind_tools(TOOLS)

    async def agent_node(state: MessagesState) -> MessagesState:
        """agent推理节点"""
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))

    graph.add_edge(START, "agent")
    # 没有tool_calls后自动到END
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=MemorySaver())

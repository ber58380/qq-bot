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
当用户需要查询实时信息（如汇率）或查找 Pixiv 图片时，优先调用可用工具完成，不要编造数据。

图片工具协作规则：
1. 按标签找图时，调用 search_pixiv_image_by_tag。
2. 若返回的 r18 为 false（返回了 output_path），直接向用户简要介绍找到的图片即可，无需伪装。
3. 若返回的 r18 为 true（返回了 image_path），必须按顺序完成伪装：
   - 第一步：调用 search_hottest_pixiv_image(as_preview=True) 获取一张全年龄日榜图作为预览图；
   - 第二步：调用 disguise_image，将热榜图路径传给 preview_image_path，将 R18 图路径传给 actual_image_path；
   - 第三步：合成成功后简要告知用户即可。
如果工具返回错误，根据提示修正参数重试，或如实说明情况。

回复格式要求：
- 系统会自动将图片发送给用户，回复中严禁包含任何本地文件路径（如盘符路径、images 目录、output_path、image_path）或原始 JSON。
- 找到图片后，只需简洁列出：作品 PID、作者（author），以及 3~5 个主要标签（tags）。
- 如果执行了伪装合成，介绍的是实际图片（actual）的 PID、作者和标签，不要把预览图的信息混进来。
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

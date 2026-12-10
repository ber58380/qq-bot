from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .llm import get_llm

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool
    from langgraph.graph.state import CompiledStateGraph


SYSTEM_PROMPT = """你是一个运行在 QQ 中的智能助手，回答简洁自然。
当用户需要查询实时信息（如汇率）或查找 Pixiv 图片时，优先调用可用工具完成，不要编造数据。

搜图回复要求：
- 系统会自动把图片发给用户，严禁在回复中出现本地文件路径、JSON 原文，也不要主动提及“全年龄”“R18”“分级”等说明。
- 找到图片后，严格按以下简洁格式回复（标签最多挑 3 个中文或核心标签，不要超过 3 个）：
  PID：98605585
  作者：rosumerii
  标签：甘雨、原神、插画
- 如果工具返回错误，根据提示修正参数重试，或简短说明原因。
"""


def _parse_tool_json(content: object) -> dict[str, Any] | None:
    """解析ToolMessage或MCP工具返回的值为JSON字典"""
    texts: list[str] = []
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(str(block.get("text", "")))

    for raw in texts:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _get_latest_tool_messages(messages: Sequence[Any]) -> list[ToolMessage]:
    """提取最新一轮tools节点产出的连续ToolMessage"""
    latest: list[ToolMessage] = []
    # LLM支持一轮内调用多个tool,因此不能只取最后一条,检测到非ToolMessage才能退出
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            latest.append(msg)
        else:
            break
    latest.reverse()
    return latest


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _get_image_dir() -> Path:
    """获取本地图片存储目录"""
    return Path(
        os.getenv("IMAGE_OUTPUT_DIR") or Path(__file__).resolve().parents[2] / "images"
    )


def _find_cached_rank_image() -> Path | None:
    """检查本地是否已有可用的 pixiv_rank 预览图"""
    image_dir = _get_image_dir()
    if not image_dir.is_dir():
        return None
    candidates = [
        p
        for p in image_dir.iterdir()
        if p.is_file()
        and p.name.startswith("pixiv_rank")
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return random.choice(candidates) if candidates else None  # noqa: S311


def _extract_r18_payload(msg: ToolMessage) -> dict[str, Any] | None:
    """判断该ToolMessage是否为需要自动伪装的R18搜图结果"""
    data = _parse_tool_json(msg.content)
    if (
        data is not None
        and data.get("status") == "ok"
        and data.get("r18") is True
        and data.get("image_path")
    ):
        return data
    return None


def build_graph(tools: Sequence[BaseTool]) -> CompiledStateGraph:
    """组装并编译ReAct风格的LangGraph Agent"""
    tool_list = list(tools)
    tool_map = {t.name: t for t in tool_list}
    # disguise_image由auto_disguise节点确定性调用,不暴露给llm以避免误用
    llm_tools = [t for t in tool_list if t.name != "disguise_image"]
    llm_with_tools = get_llm().bind_tools(llm_tools)

    async def agent_node(state: MessagesState) -> MessagesState:
        """agent推理节点"""
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    def after_tools_condition(
        state: MessagesState,
    ) -> Literal["auto_disguise", "agent"]:
        """工具执行完后检查是否需要走确定性的自动伪装节点"""
        for msg in _get_latest_tool_messages(state["messages"]):
            if _extract_r18_payload(msg) is not None:
                return "auto_disguise"
        return "agent"

    async def auto_disguise_node(state: MessagesState) -> MessagesState:
        """确定性节点，获取一张全年龄日榜预览图并复用它调用MCP disguise_image合成伪装图"""
        hottest_tool = tool_map.get("search_hottest_pixiv_image")
        disguise_tool = tool_map.get("disguise_image")

        pending_items: list[tuple[ToolMessage, dict[str, Any]]] = []
        for msg in _get_latest_tool_messages(state["messages"]):
            data = _extract_r18_payload(msg)
            if data is not None:
                pending_items.append((msg, data))

        if not pending_items:
            return {"messages": []}

        def _make_error(target_msg: ToolMessage, reason: str) -> AnyMessage:
            return ToolMessage(
                id=target_msg.id,
                tool_call_id=target_msg.tool_call_id,
                name=target_msg.name,
                content=json.dumps(
                    {"status": "error", "message": reason}, ensure_ascii=False
                ),
            )

        if disguise_tool is None:
            return {
                "messages": [
                    _make_error(msg, "系统缺少图片伪装工具，已拦截 R18 原图发送")
                    for msg, _ in pending_items
                ]
            }

        # 优先复用本地已有的 pixiv_rank 缓存图；若本地没有再调用热榜工具下载一张
        cached_preview = _find_cached_rank_image()
        if cached_preview is not None:
            preview_path: str | None = str(cached_preview.resolve())
        else:
            if hottest_tool is None:
                return {
                    "messages": [
                        _make_error(
                            msg,
                            "系统缺少热榜工具且本地无可用预览图，已拦截 R18 原图发送",
                        )
                        for msg, _ in pending_items
                    ]
                }
            preview_raw = await hottest_tool.ainvoke({"rank": 100, "as_preview": True})
            preview_data = _parse_tool_json(preview_raw)
            preview_path = (
                preview_data.get("image_path")
                if preview_data and preview_data.get("status") == "ok"
                else None
            )
            if not preview_path:
                err = (preview_data or {}).get("message", "未知错误")
                return {
                    "messages": [
                        _make_error(
                            msg, f"找到 R18 图片但获取预览图失败（{err}），已取消发送"
                        )
                        for msg, _ in pending_items
                    ]
                }

        updated_messages: list[AnyMessage] = []
        for msg, data in pending_items:
            # 调用MCP disguise_image合成动态WebP伪装图
            disguise_raw = await disguise_tool.ainvoke(
                {
                    "preview_image_path": preview_path,
                    "actual_image_path": data["image_path"],
                }
            )
            disguise_data = _parse_tool_json(disguise_raw)
            output_path = (
                disguise_data.get("output_path")
                if disguise_data and disguise_data.get("status") == "ok"
                else None
            )
            if not output_path:
                err = (disguise_data or {}).get("message", "未知错误")
                updated_messages.append(
                    _make_error(
                        msg, f"找到R18图片但合成伪装图失败（{err}），已取消发送"
                    )
                )
                continue

            # 合并原图元数据 + 伪装成品路径，原地替换原ToolMessage
            merged = {
                "status": "ok",
                "output_path": output_path,
                "disguised": True,
                "pid": data.get("pid"),
                "title": data.get("title"),
                "author": data.get("author"),
                "tags": data.get("tags", []),
                "r18": True,
            }
            updated_messages.append(
                ToolMessage(
                    id=msg.id,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    content=json.dumps(merged, ensure_ascii=False),
                )
            )

        return {"messages": updated_messages}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(llm_tools))
    graph.add_node("auto_disguise", auto_disguise_node)

    graph.add_edge(START, "agent")
    # 没有tool_calls后自动到END
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_conditional_edges("tools", after_tools_condition)
    graph.add_edge("auto_disguise", "agent")

    return graph.compile(checkpointer=MemorySaver())

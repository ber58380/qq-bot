from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError

from .graph import build_graph
from .mcp import load_mcp_tools
from .tools import LOCAL_TOOLS

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph


@dataclass(frozen=True)
class AgentReply:
    """Agent单轮回复结果，文本和图片路径"""

    text: str
    image_paths: list[Path] = field(default_factory=list)


def _extract_image_path(content: object) -> Path | None:
    """从Agent返回的内容中解析出图片的路径，解析失败或没有时返回None"""
    # content可能是str,也可能是list[dict],需要进行解析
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
        if (
            isinstance(data, dict)
            and data.get("status") == "ok"
            and data.get("output_path")
        ):
            path = Path(data["output_path"])
            if path.is_file():
                return path
    return None


class AgentService:
    """对外统一暴露的Agent服务层"""

    def __init__(self, debug: bool = False) -> None:
        self._graph: CompiledStateGraph | None = None
        self.debug: bool = debug

    async def start(self) -> None:
        """异步初始化：加载本地工具与MCP工具并编译Graph"""
        mcp_tools = await load_mcp_tools()
        all_tools = [*LOCAL_TOOLS, *mcp_tools]
        if self.debug:
            print(f"[DEBUG AgentService] 已加载工具：{[t.name for t in all_tools]}")
        self._graph = build_graph(all_tools)

    async def chat(self, thread_id: str, user_input: str) -> AgentReply:
        """Agent对话处理函数"""
        if self._graph is None:
            raise RuntimeError("AgentService尚未初始化")

        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 20,  # 防止模型陷入工具调用死循环
        }
        inputs = {"messages": [HumanMessage(content=user_input)]}

        final_reply = ""
        generated_images: list[Path] = []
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
                        elif isinstance(msg, ToolMessage):
                            if self.debug:
                                print(f"[DEBUG {node_name}] 工具返回：{msg.content}")
                            img_path = _extract_image_path(msg.content)
                            if img_path is not None:
                                generated_images.append(img_path)
        except GraphRecursionError:
            return AgentReply(
                "抱歉，处理这个问题时调用工具次数过多，已自动中止，请换个方式再试"
            )
        except Exception as e:
            return AgentReply(f"抱歉，Agent处理时遇到内部错误：{e}")

        return AgentReply(
            text=final_reply or "模型没有返回有效文本内容", image_paths=generated_images
        )

    async def reset(self, thread_id: str) -> None:
        """清空指定会话的记忆"""
        if self._graph is not None and isinstance(
            self._graph.checkpointer, BaseCheckpointSaver
        ):
            await self._graph.checkpointer.adelete_thread(thread_id)

    def clear_cache(self) -> int:
        """清空本地图片缓存目录（保留目录本身），返回清理的文件/目录数量"""
        cache_dir = Path(
            os.getenv("IMAGE_OUTPUT_DIR")
            or Path(__file__).resolve().parents[2] / "images"
        )
        if not cache_dir.is_dir():
            return 0

        removed = 0
        for entry in cache_dir.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
            removed += 1
        return removed

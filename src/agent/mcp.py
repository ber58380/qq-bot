from __future__ import annotations

import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

IMAGE_MCP_SCRIPT = (
    Path(__file__).resolve().parent.parent / "mcp_servers" / "image_processing.py"
)


async def load_mcp_tools() -> list[BaseTool]:
    """加载所有配置的本地MCP工具并转换为LangChain BaseTool"""
    client = MultiServerMCPClient(
        {
            "image-processing": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(IMAGE_MCP_SCRIPT)],
            }
        }
    )
    return await client.get_tools()

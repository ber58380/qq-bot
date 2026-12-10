import asyncio
from collections import defaultdict

from nonebot import get_driver, logger, on_command, on_message
from nonebot.adapters.qq import Message, MessageEvent, MessageSegment

from agent.service import AgentService

driver = get_driver()
agent_service = AgentService(debug=True)
session_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@driver.on_startup
async def _init_agent() -> None:
    """初始化Agent服务"""
    await agent_service.start()
    logger.info("AgentService初始化完成")


def get_thread_id(event: MessageEvent) -> str:
    """将QQ事件映射为LangGraph的thread_id"""
    return event.get_session_id()


reset_cmd = on_command("reset", priority=5, block=True)


@reset_cmd.handle()
async def handle_reset(event: MessageEvent) -> None:
    thread_id = get_thread_id(event)
    async with session_locks[thread_id]:
        await agent_service.reset(thread_id)
    await reset_cmd.finish("已清空本次对话记忆，我们可以重新开始聊啦~")


clear_cmd = on_command("clear", priority=5, block=True)


@clear_cmd.handle()
async def handle_clear() -> None:
    removed = agent_service.clear_cache()
    logger.info(f"执行 clear 命令，清理本地缓存数量：{removed}")
    if removed == 0:
        await clear_cmd.finish("本地缓存目录已经是空的，无需清理~")
    await clear_cmd.finish(f"已清空本地图片缓存，共清理 {removed} 个文件~")


chat_matcher = on_message(priority=10, block=True)


@chat_matcher.handle()
async def handle_chat(event: MessageEvent) -> None:
    text = event.get_plaintext().strip()
    if not text:
        await chat_matcher.finish("请告诉我你想聊什么或想查什么吧~")
    thread_id = get_thread_id(event)
    logger.info(f"[{thread_id}] 收到用户消息：{text}")
    async with session_locks[thread_id]:
        reply = await agent_service.chat(thread_id=thread_id, user_input=text)
    msg = Message(reply.text)
    for img_path in reply.image_paths:
        msg += MessageSegment.file_image(img_path)
    await chat_matcher.finish(msg)

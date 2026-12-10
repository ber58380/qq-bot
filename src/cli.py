import asyncio

from dotenv import load_dotenv

load_dotenv()

from agent.service import AgentService  # noqa: E402


async def main() -> None:

    service = AgentService(debug=True)
    await service.start()
    thread_id = "cli_default"
    print("Agent本地调试终端已启动！")
    print(
        "指令：输入 /session <名称> 切换会话，输入 /clear 清空图片缓存，输入 exit 退出。\n"
    )

    while True:
        try:
            user_input = input(f"[{thread_id}] 你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("再见！")
            break
        if user_input.lower() == "/clear":
            removed = service.clear_cache()
            print(f"已清空本地图片缓存，共清理 {removed} 个文件。\n")
            continue
        if user_input.startswith("/session"):
            new_id = user_input.removeprefix("/session ").strip()
            if new_id:
                thread_id = new_id
                print(f"已切换到会话：{thread_id}\n")
            continue

        reply = await service.chat(thread_id=thread_id, user_input=user_input)
        print(f"Agent：{reply.text}")
        if reply.image_paths:
            print("生成图片：", [str(path) for path in reply.image_paths])
        print()


if __name__ == "__main__":
    asyncio.run(main())

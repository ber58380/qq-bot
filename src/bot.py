import nonebot
from dotenv import load_dotenv
from nonebot.adapters.qq import Adapter as QQAdapter

load_dotenv()
nonebot.init()

driver = nonebot.get_driver()
driver.register_adapter(QQAdapter)

nonebot.load_plugin("plugins.qq_agent")

if __name__ == "__main__":
    nonebot.run()

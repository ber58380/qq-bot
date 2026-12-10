import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class ExchangeRateInquiry(BaseModel):
    source_currency: str = Field(
        description="源货币的 ISO 4217 三位字母代码，例如 USD、CNY、EUR",
        min_length=3,
        max_length=3,
    )
    target_currency: str = Field(
        description="目标货币的 ISO 4217 三位字母代码，例如 JPY、SGD、MYR",
        min_length=3,
        max_length=3,
    )


@tool(args_schema=ExchangeRateInquiry)
async def check_exchange_rate(source_currency: str, target_currency: str) -> str:
    """查询两种货币之间的实时汇率（1单位源货币可以兑换多少目标货币）。"""
    src = source_currency.upper()
    dst = target_currency.upper()
    url = f"https://api.exchangerate-api.com/v4/latest/{src}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url)
            if response.status_code == 404:
                return f"查询失败：不支持源货币代码 '{src}'，请检查是否为标准三位代码（如人民币为 CNY、美元为 USD）后重试。"
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as e:
        return f"汇率接口请求失败：{e}。请稍后重试或告知用户当前暂时无法查询。"
    exchange_rates = data.get("rates", {})
    exchange_rate = exchange_rates.get(dst)
    if exchange_rate is None:
        return (
            f"查询失败：未找到目标货币代码 '{dst}'，请确认三位货币代码拼写正确后重试。"
        )
    return f"当前汇率：1 {src} = {exchange_rate} {dst}"

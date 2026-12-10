import time

import httpx
import pytest
import respx
from pydantic import ValidationError

from agent.tools.finance import check_exchange_rate
from agent.tools.web import _filter_r18_tags, _score_pixiv_item


@respx.mock
async def test_exchange_rate_success() -> None:
    respx.get("https://api.exchangerate-api.com/v4/latest/SGD").mock(
        return_value=httpx.Response(200, json={"rates": {"CNY": 5.16}})
    )
    result = await check_exchange_rate.ainvoke(
        {"source_currency": "sgd", "target_currency": "cny"}
    )
    assert "1 SGD = 5.16 CNY" in result


@respx.mock
async def test_exchange_rate_invalid_source_404() -> None:
    respx.get("https://api.exchangerate-api.com/v4/latest/RMB").mock(
        return_value=httpx.Response(404)
    )
    result = await check_exchange_rate.ainvoke(
        {"source_currency": "RMB", "target_currency": "USD"}
    )
    assert "不支持源货币代码" in result


@respx.mock
async def test_exchange_rate_timeout() -> None:
    respx.get("https://api.exchangerate-api.com/v4/latest/USD").mock(
        side_effect=httpx.ConnectTimeout("timeout")
    )
    result = await check_exchange_rate.ainvoke(
        {"source_currency": "USD", "target_currency": "CNY"}
    )
    assert "请求失败" in result


async def test_exchange_rate_pydantic_validation() -> None:
    # 传入非 3 位货币代码应被 Pydantic 直接拦截
    with pytest.raises(ValidationError):
        await check_exchange_rate.ainvoke(
            {"source_currency": "US", "target_currency": "CNY"}
        )


def test_filter_r18_tags() -> None:
    raw = ["R-18", "甘雨", "nsfw", "  ", "r18g", "原神", "插画"]
    assert _filter_r18_tags(raw, limit=2) == ["甘雨", "原神"]


def test_score_pixiv_item_prefers_popular_and_recent() -> None:
    now_ms = int(time.time() * 1000)
    two_years_ago_ms = now_ms - 730 * 86_400_000

    hot_new = {"tags": ["10000users入り"], "uploadDate": now_ms}
    cold_old = {"tags": ["插画"], "uploadDate": two_years_ago_ms}
    assert _score_pixiv_item(hot_new) > _score_pixiv_item(cold_old)

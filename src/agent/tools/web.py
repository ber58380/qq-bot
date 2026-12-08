from __future__ import annotations

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from pathlib import Path
import os
import httpx
import json
import random
import re
from typing import Any

OUTPUT_DIR = Path(
    os.getenv("IMAGE_OUTPUT_DIR") or Path(__file__).resolve().parents[3] / "images"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PIXIV_PROXY = os.getenv("PIXIV_PROXY") or None
PIXIV_SEARCH_API = os.getenv("PIXIV_SEARCH_API", "https://api.lolicon.app/setu/v2")
PIXIV_RANKING_API = "https://www.pixiv.net/ranking.php"
PIXIV_IMG_PROXY_HOST = os.getenv("PIXIV_IMG_PROXY_HOST") or None


# ==================== Pixiv公共辅助函数 ====================
def _create_http_client() -> httpx.AsyncClient:
    """统一创建带超时与代理配置的异步HTTP客户端"""
    return httpx.AsyncClient(
        timeout=20.0,
        proxy=PIXIV_PROXY,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0"},
    )


async def _download_pixiv_image(
    client: httpx.AsyncClient, url: str, filename: str
) -> Path:
    """统一从Pixiv(或图片反代)下载图片并保存到本地目录"""
    if PIXIV_IMG_PROXY_HOST and "i.pximg.net" in url:
        url = url.replace("i.pximg.net", PIXIV_IMG_PROXY_HOST, 1)
    response = await client.get(url, headers={"Referer": "https://www.pixiv.net/"})
    response.raise_for_status()
    save_path = OUTPUT_DIR / filename
    save_path.write_bytes(response.content)
    return save_path.resolve()


def _ok_result(save_path: Path, *, direct_send: bool, **meta: Any) -> str:
    """统一构造成功时的返回JSON

    Args:
        save_path (Path): 图片路径
        direct_send (bool): True时写output_path直接发送给用户,False写image_path留待后续伪装

    Returns:
        str: JSON字符串
    """
    path_key = "output_path" if direct_send else "image_path"
    return json.dumps(
        {"status": "ok", path_key: str(save_path), **meta}, ensure_ascii=False
    )


def _error_result(message: str) -> str:
    """统一构造失败时的返回JSON"""
    return json.dumps({"status": "error", "message": message}, ensure_ascii=False)


# ==================== Pixiv搜图工具函数 ====================


class PixivImageTagSearch(BaseModel):
    tags: list[str] = Field(
        description="要查找图片的标签列表，例如 ['初音未来', '星空']，可为空表示随机推荐",
        default_factory=list,
    )
    r18: bool = Field(
        description="是否查找R18分级图片，默认为 False（全年龄）", default=False
    )


@tool(args_schema=PixivImageTagSearch)
async def search_pixiv_image_by_tag(
    tags: list[str] | None = None, r18: bool = False
) -> str:
    """依据给定的标签在Pixiv查找符合要求的图片，下载到本地并返回本地文件路径与作品信息。"""
    # R18应使用专门的bool变量,不要混入tag中
    BLOCKED_TAGS = {"r18", "r-18", "涩图", "色图", "瑟图", "nsfw"}
    tag_list = [
        t.strip()
        for t in (tags or [])
        if t.strip() and t.strip().lower() not in BLOCKED_TAGS
    ]
    payload: dict[str, object] = {
        "r18": 1 if r18 else 0,
        "num": 1,
        "size": ["regular", "original"],
    }
    if tag_list:
        payload["tag"] = tag_list

    try:
        async with _create_http_client() as client:
            # 查询图片元数据
            response = await client.post(PIXIV_SEARCH_API, json=payload)
            response.raise_for_status()
            result = response.json()
            if result.get("error"):
                return _error_result(f"接口返回错误：{result['error']}")
            items = result.get("data") or []
            if not items:
                return _error_result(
                    f"未找到匹配标签 {tag_list} 的图片，请尝试减少或更换更通用的标签重试。"
                )
            item = items[0]
            urls: dict[str, str] = item.get("urls") or {}
            img_url = urls.get("regular") or urls.get("original")
            if not img_url:
                return _error_result("找到了作品但未返回可用图片链接")

            # 下载图片到本地
            pid = item.get("pid", "unknown")
            page_idx = item.get("p", 0)
            ext = item.get("ext", "jpg").lstrip(".")
            save_path = await _download_pixiv_image(
                client, img_url, f"pixiv_{pid}_p{page_idx}.{ext}"
            )
    except httpx.HTTPError as e:
        return _error_result(f"请求或下载Pixiv图片失败：{e}")

    # 约定:image_path字段为graph内传递的信息,output_path则是由service直接收集发送的图片路径
    # 对于R18的图片不直接输出,需要伪装后输出
    is_r18 = bool(item.get("r18", True))
    return _ok_result(
        save_path,
        direct_send=not is_r18,
        pid=pid,
        title=item.get("title"),
        author=item.get("author"),
        tags=item.get("tags", [])[:8],
        r18=is_r18,
    )


class PixivImageSearchHottest(BaseModel):
    rank: int = Field(
        description="搜索范围为当日全年龄热榜的前多少名（1~500），默认 100",
        default=100,
        ge=1,
        le=500,
    )
    as_preview: bool = Field(
        description="是否仅作为伪装合成的预览封面图使用。若是为 disguise_image 准备封面请传 True；若直接发给用户看请传 False",
        default=False,
    )


@tool(args_schema=PixivImageSearchHottest)
async def search_hottest_pixiv_image(rank: int = 100, as_preview: bool = False) -> str:
    """从 Pixiv 当日全年龄插画热榜前 rank 名中随机抽取一张图片下载到本地。"""
    # 只查目标所在页
    target_idx = random.randint(0, rank - 1)
    page = target_idx // 50 + 1
    offset_in_page = target_idx % 50

    try:
        async with _create_http_client() as client:
            response = await client.get(
                PIXIV_RANKING_API,
                params={
                    "mode": "daily",
                    "content": "illust",  # 普通静态插画
                    "p": page,
                    "format": "json",
                },
            )
            response.raise_for_status()
            contents = response.json().get("contents") or []
            if not contents:
                return _error_result("未能从Pixiv当日热榜获取到作品列表")
            item = (
                contents[offset_in_page]
                if offset_in_page < len(contents)
                else random.choice(contents)
            )
            raw_url = item.get("url", "")
            if not raw_url:
                return _error_result("热榜作品缺少图片链接")

            # 把日榜接口里的缩略图地址 /c/240x480/img-master/... 还原为高清 master1200 地址
            img_url = re.sub(r"/c/\d+x\d+(?:_\d+)?/", "/", raw_url)
            pid = item.get("illust_id", "unknown")
            ext = Path(img_url).suffix.lstrip(".") or "jpg"
            save_path = await _download_pixiv_image(
                client, img_url, f"pixiv_rank_{pid}.{ext}"
            )
    except httpx.HTTPError as e:
        return _error_result(f"获取或下载 Pixiv 热榜图片失败：{e}")

    return _ok_result(
        save_path,
        direct_send=not as_preview,
        pid=item.get("illust_id"),
        title=item.get("title"),
        author=item.get("user_name"),
        rank=item.get("rank"),
        r18=False,
    )

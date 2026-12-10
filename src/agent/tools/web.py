from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

OUTPUT_DIR = Path(
    os.getenv("IMAGE_OUTPUT_DIR") or Path(__file__).resolve().parents[3] / "images"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PIXIV_PROXY = os.getenv("PIXIV_PROXY") or None
PIXIV_SEARCH_API = os.getenv("PIXIV_SEARCH_API", "https://api.lolicon.app/setu/v2")
PIXIV_RANKING_API = "https://www.pixiv.net/ranking.php"
PIXIV_ILLUST_API = "https://www.pixiv.net/ajax/illust"
PIXIV_RE_BASE = "https://pixiv.re"
PIXIV_IMG_PROXY_HOST = os.getenv("PIXIV_IMG_PROXY_HOST") or None

BLOCKED_TAGS = {"r18", "r-18", "r18g", "r-18g", "涩图", "色图", "瑟图", "nsfw"}
RECENT_DAYS = 365
CANDIDATE_NUM = 20
TOP_K = 5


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
    if not Path(filename).suffix:
        ctype = response.headers.get("content-type", "").lower()
        ext = "png" if "png" in ctype else "gif" if "gif" in ctype else "jpg"
        filename = f"{filename}.{ext}"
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


def _is_r18_tag(tag: str) -> bool:
    """判断标签是否为 R18 / 分级类标签"""
    lowered = tag.strip().lower()
    return lowered in BLOCKED_TAGS or bool(re.fullmatch(r"r[-_\s]?18g?", lowered))


def _filter_r18_tags(raw_tags: list[Any], limit: int | None = None) -> list[str]:
    """过滤掉空白与 R18 类标签"""
    cleaned = [t for raw in raw_tags if (t := str(raw).strip()) and not _is_r18_tag(t)]
    return cleaned[:limit] if limit is not None else cleaned


def _score_pixiv_item(item: dict[str, Any]) -> float:
    """结合 Pixiv 社区收藏门槛标签与上传时间新鲜度计算综合得分"""
    users_count = 0
    for tag in item.get("tags") or []:
        if match := re.search(r"(\d+)users入り", str(tag)):
            users_count = max(users_count, int(match.group(1)))
    popularity_score = math.log10(users_count + 10)

    upload_ms = item.get("uploadDate") or 0
    if upload_ms > 0:
        age_days = max(0.0, (time.time() * 1000 - upload_ms) / 86_400_000)
    else:
        age_days = 999.0
    freshness_score = 1.0 / (1.0 + age_days / 180.0)

    return popularity_score * 0.65 + freshness_score * 2.5


# ==================== Pixiv搜图工具函数 ====================


class PixivImageTagSearch(BaseModel):
    tags: list[str] = Field(
        description="要查找图片的标签列表，例如 ['初音未来', '星空']，可为空表示随机推荐",
        default_factory=list,
    )
    r18: bool = Field(
        description="是否查找R18分级图片，默认为 False（全年龄）", default=False
    )
    exclude_ai: bool = Field(
        description="是否拒绝包含 AI 生成的图片，默认为 True（排除 AI 图）；仅当用户明确表示可以接受或想要 AI 图时设为 False",
        default=True,
    )


@tool(args_schema=PixivImageTagSearch)
async def search_pixiv_image_by_tag(
    tags: list[str] | None = None, r18: bool = False, exclude_ai: bool = True
) -> str:
    """依据给定的标签在Pixiv查找符合要求的图片，下载到本地并返回本地文件路径与作品信息。"""
    # R18应使用专门的bool变量,不要混入tag中
    tag_list = _filter_r18_tags(tags or [])
    base_payload: dict[str, object] = {
        "r18": 1 if r18 else 0,
        "num": CANDIDATE_NUM,
        "excludeAI": exclude_ai,
        "size": ["regular", "original"],
    }
    if tag_list:
        base_payload["tag"] = tag_list

    # 优先拉取近一年内的新图；若无结果则降级放宽时间范围
    recent_after_ms = int((time.time() - RECENT_DAYS * 86_400) * 1000)
    recent_payload = {**base_payload, "dateAfter": recent_after_ms}

    try:
        async with _create_http_client() as client:
            # 优先查询近期图片元数据
            items: list[dict[str, Any]] = []
            for query_payload in (recent_payload, base_payload):
                response = await client.post(PIXIV_SEARCH_API, json=query_payload)
                response.raise_for_status()
                result = response.json()
                if result.get("error"):
                    return _error_result(f"接口返回错误：{result['error']}")
                items = result.get("data") or []
                if items:
                    break

            if not items:
                return _error_result(
                    f"未找到匹配标签 {tag_list} 的图片，请尝试减少或更换更通用的标签重试。"
                )

            # 过滤出带有效图片链接的候选图，按热度 + 时间新鲜度降序重排，从 Top-5 随机抽 1 张
            valid_items = [
                it
                for it in items
                if (it.get("urls") or {}).get("regular")
                or (it.get("urls") or {}).get("original")
            ]
            if not valid_items:
                return _error_result("找到了作品但未返回可用图片链接")

            ranked_items = sorted(valid_items, key=_score_pixiv_item, reverse=True)
            item = random.choice(ranked_items[:TOP_K])  # noqa: S311

            urls: dict[str, str] = item.get("urls") or {}
            img_url = urls.get("regular") or urls.get("original") or ""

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
    cleaned_tags = _filter_r18_tags(item.get("tags") or [], limit=8)
    return _ok_result(
        save_path,
        direct_send=not is_r18,
        pid=pid,
        title=item.get("title"),
        author=item.get("author"),
        tags=cleaned_tags,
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
    target_idx = random.randint(0, rank - 1)  # noqa: S311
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
                else random.choice(contents)  # noqa: S311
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


class PixivImagePidSearch(BaseModel):
    pid: int = Field(
        description="Pixiv 作品的纯数字 ID（PID），例如 112886338",
        gt=0,
    )
    page: int = Field(
        description="多图作品的页码（从 0 开始，默认 0 表示第一张图）",
        default=0,
        ge=0,
    )


@tool(args_schema=PixivImagePidSearch)
async def search_pixiv_image_by_pid(pid: int, page: int = 0) -> str:
    """根据指定的 Pixiv 作品 PID 查找并下载对应图片，返回本地文件路径与作品信息。"""
    try:
        async with _create_http_client() as client:
            # 免登录查询作品公开元数据（页数、R18 分级、标题、作者、标签）
            meta_resp = await client.get(
                f"{PIXIV_ILLUST_API}/{pid}",
                headers={"Referer": f"https://www.pixiv.net/artworks/{pid}"},
            )
            if meta_resp.status_code == 404:
                return _error_result(
                    f"未找到 PID 为 {pid} 的作品，可能已删除或 ID 有误。"
                )
            meta_resp.raise_for_status()
            meta_payload = meta_resp.json()
            if meta_payload.get("error"):
                return _error_result(
                    f"查询 PID {pid} 失败：{meta_payload.get('message') or '未知错误'}"
                )

            body: dict[str, Any] = meta_payload.get("body") or {}
            page_count = int(body.get("pageCount") or 1)
            if page >= page_count:
                return _error_result(
                    f"作品 {pid} 共有 {page_count} 页（有效页码 0~{page_count - 1}），页码 {page} 超出范围。"
                )

            raw_tags = [
                t.get("tag", "")
                for t in ((body.get("tags") or {}).get("tags") or [])
                if isinstance(t, dict)
            ]
            is_r18 = int(body.get("xRestrict") or 0) > 0 or any(
                _is_r18_tag(t) for t in raw_tags
            )

            # 通过 pixiv.re 免登录拉取原图（单图 /{pid}.jpg，多图 /{pid}-{page+1}.jpg）
            img_url = (
                f"{PIXIV_RE_BASE}/{pid}.jpg"
                if page_count == 1
                else f"{PIXIV_RE_BASE}/{pid}-{page + 1}.jpg"
            )
            save_path = await _download_pixiv_image(
                client, img_url, f"pixiv_{pid}_p{page}"
            )
    except httpx.HTTPError as e:
        return _error_result(f"查询或下载 PID {pid} 图片失败：{e}")

    return _ok_result(
        save_path,
        direct_send=not is_r18,
        pid=pid,
        title=body.get("illustTitle"),
        author=body.get("userName"),
        tags=_filter_r18_tags(raw_tags, limit=8),
        r18=is_r18,
    )

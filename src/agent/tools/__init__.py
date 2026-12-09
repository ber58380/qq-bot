from .finance import check_exchange_rate
from .web import (
    search_hottest_pixiv_image,
    search_pixiv_image_by_pid,
    search_pixiv_image_by_tag,
)

LOCAL_TOOLS = [
    check_exchange_rate,
    search_pixiv_image_by_tag,
    search_hottest_pixiv_image,
    search_pixiv_image_by_pid,
]

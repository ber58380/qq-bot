import json
import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from PIL import Image
from typing import Annotated
from pydantic import Field


mcp = FastMCP("image-processing")
OUTPUT_DIR = Path(
    os.getenv("IMAGE_OUTPUT_DIR") or Path(__file__).resolve().parents[2] / "images"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_SIDE = 1080


def _load_image(file_path: str) -> Image.Image:
    """从指定路径加载图片"""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到图片文件：{path}")
    with Image.open(path) as img:
        return img.convert("RGBA")


def _fit_to_canvas(
    img: Image.Image,
    target_size: tuple[int, int],
    bg_color: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> Image.Image:
    """将图片等比缩放并居中放置到指定尺寸的画布上，默认为白色不透明画布，并转为 RGB 减小 APNG 体积"""
    fitted = img.copy()
    fitted.thumbnail(target_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", target_size, bg_color)
    offset = (
        (target_size[0] - fitted.width) // 2,
        (target_size[1] - fitted.height) // 2,
    )
    canvas.paste(fitted, offset, fitted)
    return canvas.convert("RGB")


def _cap_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """限制画布最长边，避免无损 APNG 体积过大超出 QQ 上传限制"""
    longest = max(width, height)
    if longest <= max_side:
        return (width, height)
    scale = max_side / longest
    return (max(1, int(width * scale)), max(1, int(height * scale)))


@mcp.tool()
def disguise_image(
    preview_image_path: Annotated[
        str, Field(description="用于伪装的预览图存储路径，不点开时显示")
    ],
    actual_image_path: Annotated[
        str, Field(description="需要被伪装的图片存储路径，点开后显示")
    ],
) -> str:
    """将两张图片合成为动态 APNG（.png）伪装图，未点开时显示预览图，点开后显示实际图片。"""
    try:
        preview_image = _load_image(preview_image_path)
        actual_image = _load_image(actual_image_path)
        target_size = _cap_size(
            max(preview_image.width, actual_image.width),
            max(preview_image.height, actual_image.height),
        )
        frame_preview = _fit_to_canvas(preview_image, target_size)
        frame_actual = _fit_to_canvas(actual_image, target_size)
        disguised_output_path = (
            OUTPUT_DIR / f"{Path(actual_image_path).stem}_disguised.png"
        )
        frame_preview.save(
            disguised_output_path,
            format="PNG",
            save_all=True,
            append_images=[frame_actual],
            duration=[30, 60000],
            loop=1,
            optimize=True,
        )
        return json.dumps(
            {"status": "ok", "output_path": str(disguised_output_path.resolve())},
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {"status": "error", "message": f"图片伪装失败：{e}"}, ensure_ascii=False
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")

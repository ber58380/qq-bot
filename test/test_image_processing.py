import json
from pathlib import Path

import pytest
from PIL import Image

from mcp_servers import image_processing


def test_cap_size_scales_down_proportionally() -> None:
    assert image_processing._cap_size(2160, 1080, max_side=1080) == (1080, 540)
    assert image_processing._cap_size(800, 600, max_side=1080) == (800, 600)


def test_disguise_image_creates_two_frame_apng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 把输出目录隔离到临时目录，不污染项目真实的 images/
    monkeypatch.setattr(image_processing, "OUTPUT_DIR", tmp_path)

    preview_path = tmp_path / "preview.png"
    actual_path = tmp_path / "actual.png"
    Image.new("RGB", (20, 20), color=(255, 0, 0)).save(preview_path)
    Image.new("RGB", (40, 20), color=(0, 0, 255)).save(actual_path)

    raw_result = image_processing.disguise_image(str(preview_path), str(actual_path))
    data = json.loads(raw_result)

    assert data["status"] == "ok"
    output_file = Path(data["output_path"])
    assert output_file.is_file()
    with Image.open(output_file) as img:
        assert getattr(img, "n_frames", 1) == 2  # 确认合成了 2 帧 APNG


def test_disguise_image_missing_file_returns_error(tmp_path: Path) -> None:
    raw_result = image_processing.disguise_image(
        str(tmp_path / "not_exist.png"), str(tmp_path / "also_missing.png")
    )
    data = json.loads(raw_result)
    assert data["status"] == "error"

from pathlib import Path

from PIL import Image

from receipts.infrastructure.ocr.resize import prepare_image


def test_adaptive_resize_upscales_small_receipt(tmp_path: Path):
    source = tmp_path / "small.png"
    Image.new("RGB", (400, 800), "white").save(source)
    decision = prepare_image(source, tmp_path / "out.png", "adaptive")
    assert decision.scale > 1.0
    assert decision.output_width > decision.source_width
    assert (tmp_path / "out.png").is_file()


def test_fixed_resize_keeps_dimensions(tmp_path: Path):
    source = tmp_path / "small.png"
    Image.new("RGB", (400, 800), "white").save(source)
    decision = prepare_image(source, tmp_path / "out.png", "fixed")
    assert decision.scale == 1.0
    assert (decision.output_width, decision.output_height) == (400, 800)

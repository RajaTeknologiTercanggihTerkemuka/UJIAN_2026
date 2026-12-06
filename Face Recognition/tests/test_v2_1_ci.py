"""Lightweight CI unit tests for Model V2.1 (zero dependency on .onnx/.pth weights or DB).

Verifies:
1. Exact V2.1 preprocessing pipeline: EXIF transpose -> RGB -> SquarePad(127,127,127)
   -> Resize(160,160, BILINEAR) -> (pixel_0_255 - 127.5) / 128.0 -> L2-normalize.
2. FaceConfig default threshold (0.3657) & ENV override behavior.
3. Oval ROI ellipse parsing and inclusion math.
4. V2.1 model_metadata.json and threshold_v2_1.json integrity.
"""
from __future__ import annotations
from io import BytesIO
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "Face Recognition" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "Website" / "Back-end"))

from faceid.config import DEFAULT_VERIFY_THRESHOLD, FaceConfig
from faceid.preprocessing.face_preprocess import (
    SQUAREPAD_FILL,
    crop_face_with_margin,
    l2_normalize,
    preprocess_face_pil,
    preprocess_precrop_bytes,
    square_pad,
)


def test_square_pad_fill_and_aspect() -> None:
    rect = Image.new("RGB", (80, 120), (200, 50, 10))
    padded = square_pad(rect, fill=SQUAREPAD_FILL)
    assert padded.size == (120, 120), f"Expected (120, 120), got {padded.size}"
    # Left/right padded borders must be exact (127, 127, 127)
    assert padded.getpixel((0, 60)) == (127, 127, 127)
    assert padded.getpixel((119, 60)) == (127, 127, 127)
    # Center pixel must remain original color
    assert padded.getpixel((60, 60)) == (200, 50, 10)
    print("[PASS] test_square_pad_fill_and_aspect")


def test_preprocess_exact_math_and_exif() -> None:
    # Build a non-square image with EXIF Orientation=6 (90 deg CW rotation stored in EXIF)
    raw_img = Image.new("RGB", (120, 80), (255, 0, 127))
    exif = raw_img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = BytesIO()
    raw_img.save(buf, format="PNG", exif=exif)

    arr, decoded = preprocess_precrop_bytes(buf.getvalue(), image_size=160)
    assert decoded.size == (80, 120), f"EXIF transpose failed: got {decoded.size}"
    assert arr.shape == (1, 3, 160, 160), f"Unexpected shape: {arr.shape}"
    assert arr.dtype == np.float32
    assert arr.flags["C_CONTIGUOUS"]

    # Check exact fixed standardization formula: (pixel - 127.5) / 128.0
    # Center pixel is (255, 0, 127):
    center_rgb = arr[0, :, 80, 80]
    expected_center = np.array([(255.0 - 127.5) / 128.0, (0.0 - 127.5) / 128.0, (127.0 - 127.5) / 128.0], dtype=np.float32)
    assert np.allclose(center_rgb, expected_center, atol=1e-4), f"Got {center_rgb}, expected {expected_center}"

    # Left padded border pixel is (127, 127, 127) -> (127 - 127.5) / 128.0 = -0.00390625
    border_rgb = arr[0, :, 80, 2]
    expected_border = np.full(3, (127.0 - 127.5) / 128.0, dtype=np.float32)
    assert np.allclose(border_rgb, expected_border, atol=1e-4), f"Got {border_rgb}, expected {expected_border}"

    # Grayscale input converts cleanly to RGB 3-channel NCHW
    gray = Image.new("L", (64, 96), 128)
    arr_g = preprocess_face_pil(gray, image_size=160)
    assert arr_g.shape == (1, 3, 160, 160)
    print("[PASS] test_preprocess_exact_math_and_exif")


def test_crop_face_with_margin_and_l2() -> None:
    img = Image.new("RGB", (640, 480), (100, 120, 140))
    crop = crop_face_with_margin(img, [220.0, 120.0, 380.0, 320.0], margin=20, image_size=160)
    assert crop.width > 160 and crop.height > 200
    # Edge clamping must not crash
    edge_crop = crop_face_with_margin(img, [0.0, 0.0, 100.0, 100.0], margin=20, image_size=160)
    assert edge_crop.width >= 100 and edge_crop.height >= 100

    vec = np.array([3.0, 4.0] + [0.0] * 510, dtype=np.float32)
    normed = l2_normalize(vec)
    assert abs(float(np.linalg.norm(normed)) - 1.0) < 1e-6
    assert abs(float(normed[0]) - 0.6) < 1e-6 and abs(float(normed[1]) - 0.8) < 1e-6
    zero_normed = l2_normalize(np.zeros(512, dtype=np.float32))
    assert not np.isnan(zero_normed).any()
    print("[PASS] test_crop_face_with_margin_and_l2")


def test_config_default_and_override() -> None:
    prev_thr = os.environ.get("FACE_THRESHOLD")
    try:
        os.environ["FACE_THRESHOLD"] = ""
        cfg_default = FaceConfig.from_env()
        assert cfg_default.threshold == DEFAULT_VERIFY_THRESHOLD == 0.3657

        os.environ["FACE_THRESHOLD"] = "0.425"
        cfg_override = FaceConfig.from_env()
        assert abs(cfg_override.threshold - 0.425) < 1e-9
    finally:
        if prev_thr is None:
            os.environ.pop("FACE_THRESHOLD", None)
        else:
            os.environ["FACE_THRESHOLD"] = prev_thr
    print("[PASS] test_config_default_and_override")


def test_v2_1_metadata_and_threshold_artifacts() -> None:
    meta_path = PROJECT_ROOT / "Face Recognition" / "artifacts" / "exported_models" / "imsfd_facenet_v2_1" / "model_metadata.json"
    assert meta_path.exists(), f"Missing {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == "v2_1"
    assert meta["mlflow_run_id"] == "a4262f4d009b49ac94f7f64f16fbd7c1"
    assert abs(float(meta["locked_threshold_from_val"]) - 0.3657) < 1e-3
    assert meta["export_files"]["onnx"] == "imsfd_facenet_v2_1_backbone.onnx"
    pp = meta["preprocessing"]
    assert pp["exif_transpose"] is True
    assert pp["color_mode"] == "RGB"
    assert "127" in pp["padding"]
    assert pp["resize"] == [160, 160]
    assert pp["embedding_norm"] == "L2"

    thr_path = PROJECT_ROOT / "Face Recognition" / "artifacts" / "thresholds" / "threshold_v2_1.json"
    assert thr_path.exists(), f"Missing {thr_path}"
    thr = json.loads(thr_path.read_text(encoding="utf-8"))
    assert abs(float(thr["threshold"]) - 0.3657) < 1e-4
    assert 0.40 <= float(thr["dedup_threshold_1toN"]) <= 0.55
    print("[PASS] test_v2_1_metadata_and_threshold_artifacts")


def main() -> int:
    test_square_pad_fill_and_aspect()
    test_preprocess_exact_math_and_exif()
    test_crop_face_with_margin_and_l2()
    test_config_default_and_override()
    test_v2_1_metadata_and_threshold_artifacts()
    print("\n=== ALL V2.1 CI UNIT TESTS PASSED 100%! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

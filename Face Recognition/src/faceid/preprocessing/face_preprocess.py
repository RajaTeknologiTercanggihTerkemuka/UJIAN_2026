from __future__ import annotations
from io import BytesIO
from typing import Sequence
import numpy as np
from PIL import Image, ImageOps

DEFAULT_IMAGE_SIZE = 160
SQUAREPAD_FILL = (127, 127, 127)
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def decode_rgb_image(data: bytes) -> Image.Image:
    """Decode raw image bytes with EXIF orientation normalization and RGB conversion."""
    image = Image.open(BytesIO(data))
    return ImageOps.exif_transpose(image).convert("RGB")


def square_pad(image: Image.Image, fill: tuple[int, int, int] = SQUAREPAD_FILL) -> Image.Image:
    """Pad a PIL RGB image to a square while preserving aspect ratio (centered)."""
    w, h = image.size
    if w == h:
        return image
    max_side = max(w, h)
    pad_left = (max_side - w) // 2
    pad_top = (max_side - h) // 2
    pad_right = max_side - w - pad_left
    pad_bottom = max_side - h - pad_top
    return ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill)


def crop_face_with_margin(
    image: Image.Image,
    box: Sequence[float],
    margin: int = 20,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> Image.Image:
    """Crop detected face bounding box [x1, y1, x2, y2] with proportional margin (no stretching)."""
    img_w, img_h = image.size
    x1, y1, x2, y2 = [float(v) for v in box]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    # Scale margin proportionally to box size (matching facenet-pytorch framing convention)
    margin_x = float(margin) * (box_w / max(1.0, float(image_size)))
    margin_y = float(margin) * (box_h / max(1.0, float(image_size)))

    cx1 = max(0, int(round(x1 - margin_x * 0.5)))
    cy1 = max(0, int(round(y1 - margin_y * 0.5)))
    cx2 = min(img_w, int(round(x2 + margin_x * 0.5)))
    cy2 = min(img_h, int(round(y2 + margin_y * 0.5)))

    if cx2 <= cx1 or cy2 <= cy1:
        cx1 = max(0, min(img_w - 1, int(round(x1))))
        cy1 = max(0, min(img_h - 1, int(round(y1))))
        cx2 = max(cx1 + 1, min(img_w, int(round(x2))))
        cy2 = max(cy1 + 1, min(img_h, int(round(y2))))

    return image.crop((cx1, cy1, cx2, cy2))


def preprocess_face_pil(
    image: Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
    fill: tuple[int, int, int] = SQUAREPAD_FILL,
) -> np.ndarray:
    """Exact V2.1 preprocessing:
    RGB -> SquarePad(fill=(127,127,127)) -> Resize(160, 160, BILINEAR) -> (pixel_0_255 - 127.5) / 128.0.
    Returns contiguous float32 NCHW array of shape [1, 3, image_size, image_size].
    """
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    padded = square_pad(rgb, fill=fill)
    resized = padded.resize((image_size, image_size), resample=_RESAMPLE_BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)  # [H, W, 3] in [0, 255]
    arr = (arr - 127.5) / 128.0
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def preprocess_precrop_bytes(
    data: bytes,
    image_size: int = DEFAULT_IMAGE_SIZE,
    fill: tuple[int, int, int] = SQUAREPAD_FILL,
) -> tuple[np.ndarray, Image.Image]:
    """Preprocess an already-cropped face image (e.g. IMSFD_Clean parity evaluation) without MTCNN."""
    image = decode_rgb_image(data)
    return preprocess_face_pil(image, image_size=image_size, fill=fill), image


def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or batched embedding array to unit length."""
    arr = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norm, 1e-12)).astype(np.float32)

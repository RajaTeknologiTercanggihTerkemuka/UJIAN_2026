from __future__ import annotations
from dataclasses import dataclass
from PIL import Image
import numpy as np
import torch
from facenet_pytorch import MTCNN
from ..preprocessing.face_preprocess import (
    SQUAREPAD_FILL,
    crop_face_with_margin,
    decode_rgb_image,
    preprocess_face_pil,
)


class FaceInputError(Exception):
    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class DetectedFace:
    array: np.ndarray  # normalized float32 NCHW array [1, 3, 160, 160]
    confidence: float
    bbox: list[float]
    landmarks: list[list[float]] | None
    image_width: int
    image_height: int

    @property
    def tensor(self) -> torch.Tensor:
        return torch.from_numpy(self.array)


class MTCNNDetector:
    def __init__(self, device: torch.device, image_size=160, margin=20, min_face_size=20,
                 thresholds=(0.6, 0.7, 0.7), use_square_pad: bool = True):
        self.device = device
        self.image_size = image_size
        self.margin = margin
        self.use_square_pad = use_square_pad
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=list(thresholds),
            keep_all=True,
            post_process=False,
            device=device,
        ).eval()

    @staticmethod
    def decode_image(data: bytes) -> Image.Image:
        try:
            image = decode_rgb_image(data)
            if image.width < 64 or image.height < 64:
                raise FaceInputError("image_too_small", "Gambar terlalu kecil untuk diproses.")
            return image
        except FaceInputError:
            raise
        except Exception as exc:
            raise FaceInputError("invalid_image", "File tidak dapat dibaca sebagai gambar.") from exc

    @staticmethod
    def _is_inside_ellipse(
        box: np.ndarray,
        image_width: int,
        image_height: int,
        roi_ellipse: tuple[float, float, float, float],
    ) -> bool:
        cx, cy, rx, ry = roi_ellipse
        fx = float((box[0] + box[2]) * 0.5) / max(1.0, float(image_width))
        fy = float((box[1] + box[3]) * 0.5) / max(1.0, float(image_height))
        norm_dist = ((fx - cx) / rx) ** 2 + ((fy - cy) / ry) ** 2
        return norm_dist <= 1.0

    @torch.inference_mode()
    def detect_one(
        self,
        image: Image.Image,
        roi_ellipse: tuple[float, float, float, float] | None = None,
    ) -> DetectedFace:
        boxes, probs, points = self.mtcnn.detect(image, landmarks=True)
        if boxes is None or len(boxes) == 0:
            raise FaceInputError("no_face", "Wajah tidak terdeteksi. Atur posisi wajah dan coba lagi.", {"face_count": 0})

        probs_arr = np.asarray(probs, dtype=np.float32).reshape(-1)
        indices = list(range(len(boxes)))
        ignored_outside = 0

        if roi_ellipse is not None:
            inside_indices = [
                idx
                for idx in indices
                if self._is_inside_ellipse(np.asarray(boxes[idx], dtype=np.float32), image.width, image.height, roi_ellipse)
            ]
            ignored_outside = len(indices) - len(inside_indices)
            indices = inside_indices

        if len(indices) == 0:
            msg = (
                "Wajah tidak terdeteksi di dalam bingkai oval. Posisikan wajah Anda di tengah bingkai."
                if roi_ellipse is not None
                else "Wajah tidak terdeteksi. Atur posisi wajah dan coba lagi."
            )
            raise FaceInputError(
                "no_face",
                msg,
                {"face_count": 0, "ignored_outside_oval": ignored_outside},
            )
        if len(indices) != 1:
            msg = (
                "Pastikan hanya satu wajah berada di dalam bingkai oval."
                if roi_ellipse is not None
                else "Pastikan hanya satu wajah terlihat di kamera."
            )
            raise FaceInputError(
                "multiple_faces",
                msg,
                {"face_count": int(len(indices)), "ignored_outside_oval": ignored_outside},
            )

        selected = indices[0]
        box = np.asarray(boxes[selected], dtype=np.float32)
        prob = float(probs_arr[selected])
        landmark_list = None
        if points is not None and len(points) > selected:
            landmark_list = np.asarray(points[selected], dtype=float).tolist()

        if self.use_square_pad:
            # V2.1 preprocessing: MTCNN box crop (margin=20) -> SquarePad(127,127,127) -> Resize(160,160, BILINEAR) -> fixed-std
            cropped_pil = crop_face_with_margin(
                image,
                box,
                margin=self.margin,
                image_size=self.image_size,
            )
            face_array = preprocess_face_pil(
                cropped_pil,
                image_size=self.image_size,
                fill=SQUAREPAD_FILL,
            )
        else:
            # Legacy V1 fallback: facenet-pytorch direct extract (resize without SquarePad)
            crop = self.mtcnn.extract(image, np.asarray([box]), save_path=None)
            if crop is None:
                raise FaceInputError("crop_failed", "Wajah terdeteksi tetapi crop gagal dibuat.")
            if crop.ndim == 4:
                crop = crop[0]
            crop = (crop.float() - 127.5) / 128.0
            face_array = np.ascontiguousarray(crop.unsqueeze(0).detach().cpu().numpy(), dtype=np.float32)

        return DetectedFace(
            array=face_array,
            confidence=prob,
            bbox=box.tolist(),
            landmarks=landmark_list,
            image_width=image.width,
            image_height=image.height,
        )

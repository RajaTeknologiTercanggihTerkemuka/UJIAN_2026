from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from ..preprocessing.face_preprocess import l2_normalize


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FACE_DEVICE=cuda tetapi CUDA tidak tersedia pada environment ini")
    return device


def load_finetuned_backbone(model_path: Path, device: torch.device) -> InceptionResnetV1:
    """Load legacy PyTorch (.pth) InceptionResnetV1 backbone (kept for backward compatibility & rollback)."""
    if not model_path or not model_path.exists():
        raise FileNotFoundError(f"Model export tidak ditemukan: {model_path}")
    try:
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:  # compatibility with older torch versions
        payload = torch.load(model_path, map_location="cpu")

    state = payload.get("model_state") if isinstance(payload, dict) and "model_state" in payload else payload
    if not isinstance(state, dict):
        raise ValueError("Format checkpoint tidak dikenali: expected state_dict or {'model_state': ...}")

    model = InceptionResnetV1(pretrained=None, classify=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


class ONNXEmbeddingModel:
    """Production ONNX Runtime backbone wrapper for V2.1 (input 'face_image' -> output 'embedding_512')."""

    runtime_backend = "onnxruntime"

    def __init__(self, model_path: Path, device: torch.device):
        if not model_path or not model_path.exists():
            raise FileNotFoundError(f"Model ONNX tidak ditemukan: {model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime belum terpasang. Jalankan: pip install onnxruntime>=1.19.0"
            ) from exc

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        if device.type == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
        self.providers = self.session.get_providers()

        input_names = [i.name for i in self.session.get_inputs()]
        output_names = [o.name for o in self.session.get_outputs()]
        self.input_name = "face_image" if "face_image" in input_names else input_names[0]
        self.output_name = "embedding_512" if "embedding_512" in output_names else output_names[0]

    def embed(self, face_batch: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(face_batch, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        raw_out = self.session.run([self.output_name], {self.input_name: arr})[0]
        return l2_normalize(raw_out)


class PyTorchEmbeddingModel:
    """PyTorch (.pth) backbone wrapper exposing the same .embed() interface as ONNXEmbeddingModel."""

    runtime_backend = "pytorch"

    def __init__(self, model_path: Path, device: torch.device):
        self.device = device
        self.model = load_finetuned_backbone(model_path, device)
        self.providers = [str(device)]

    @torch.inference_mode()
    def embed(self, face_batch: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(face_batch, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        tensor = torch.from_numpy(arr).to(self.device)
        out = self.model(tensor).detach().cpu().numpy().astype(np.float32)
        return l2_normalize(out)


def load_embedding_model(model_path: Path, device: torch.device) -> ONNXEmbeddingModel | PyTorchEmbeddingModel:
    """Load production face embedding backbone automatically by extension (.onnx or .pth)."""
    if not model_path or not model_path.exists():
        raise FileNotFoundError(f"Model export tidak ditemukan: {model_path}")
    if model_path.suffix.lower() == ".onnx":
        return ONNXEmbeddingModel(model_path, device)
    return PyTorchEmbeddingModel(model_path, device)

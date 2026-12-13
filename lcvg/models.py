"""Singleton local perception model hub (GPU when available, CPU fallback).

All weights live under ``models/`` inside this repository so runtime execution
has zero external workspace dependencies and performs no network requests.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from lcvg.config import MODELS_DIR


ANIME_FACE_CLASSES: tuple[str, ...] = (
    "background",
    "hair",
    "eye",
    "mouth",
    "face",
    "skin",
    "clothes",
)


@dataclass(frozen=True, slots=True)
class ModelReadiness:
    anime_seg: bool
    clothes_segformer: bool
    anime_face_unet: bool
    dwpose: bool
    sam2: bool
    cuda_available: bool
    device_name: str
    torch_available: bool = True
    torchvision_available: bool = True
    missing_dependencies: tuple[str, ...] = ()

    @property
    def weights_ready(self) -> bool:
        return self.anime_seg and self.clothes_segformer and self.anime_face_unet

    @property
    def runtime_ready(self) -> bool:
        return self.torch_available and self.torchvision_available

    @property
    def core_ready(self) -> bool:
        return self.weights_ready and self.runtime_ready

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_ready": self.core_ready,
            "weights_ready": self.weights_ready,
            "runtime_ready": self.runtime_ready,
            "missing_dependencies": list(self.missing_dependencies),
            "anime_seg": self.anime_seg,
            "clothes_segformer": self.clothes_segformer,
            "anime_face_unet": self.anime_face_unet,
            "dwpose": self.dwpose,
            "sam2": self.sam2,
            "cuda_available": self.cuda_available,
            "device_name": self.device_name,
        }


class ModelHub:
    """Lazy, thread-safe loader for local discriminative vision models."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir).resolve()
        self._lock = threading.Lock()
        self._anime_seg_session: ort.InferenceSession | None = None
        self._clothes_session: ort.InferenceSession | None = None
        self._clothes_cfg: dict[str, Any] | None = None
        self._clothes_names: list[str] | None = None
        self._dwpose_session: ort.InferenceSession | None = None
        self._unet_model: Any = None
        self._unet_device: str = "cpu"
        self._sam2_predictor: Any = None
        self._sam2_lock = threading.Lock()

    def readiness(self) -> ModelReadiness:
        cuda_ok = False
        dev_name = "CPU"
        torch_ok = False
        tv_ok = False
        missing: list[str] = []
        try:
            import torch

            torch_ok = True
            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                dev_name = str(torch.cuda.get_device_name(0))
        except ImportError:
            missing.append("torch")

        try:
            import torchvision  # noqa: F401

            tv_ok = True
        except ImportError:
            missing.append("torchvision")

        sam2_ok = torch_ok and (self.models_dir / "sam2" / "sam2.1_hiera_small.pt").is_file()
        if sam2_ok:
            try:
                import sam2  # noqa: F401
            except ImportError:
                sam2_ok = False

        anime_seg_ok = (self.models_dir / "anime_seg" / "isnetis.onnx").is_file()
        clothes_ok = (self.models_dir / "clothes_segformer" / "model.onnx").is_file()
        face_unet_ok = (self.models_dir / "anime_face_unet" / "UNet.pth").is_file()
        if not anime_seg_ok:
            missing.append("models/anime_seg/isnetis.onnx")
        if not clothes_ok:
            missing.append("models/clothes_segformer/model.onnx")
        if not face_unet_ok:
            missing.append("models/anime_face_unet/UNet.pth")

        return ModelReadiness(
            anime_seg=anime_seg_ok,
            clothes_segformer=clothes_ok,
            anime_face_unet=face_unet_ok,
            dwpose=(self.models_dir / "dwpose" / "dw-ll_ucoco_384.onnx").is_file(),
            sam2=sam2_ok,
            cuda_available=cuda_ok,
            device_name=dev_name,
            torch_available=torch_ok,
            torchvision_available=tv_ok,
            missing_dependencies=tuple(missing),
        )

    def _ort_session(self, onnx_path: Path) -> ort.InferenceSession:
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX checkpoint: {onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(6, (os.cpu_count() or 4) // 2))
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers or ["CPUExecutionProvider"])

    # 1. AnimeSeg Foreground (SkyTNT ISNet 1024x1024)
    def predict_foreground_prob(self, image: Image.Image) -> np.ndarray:
        with self._lock:
            if self._anime_seg_session is None:
                self._anime_seg_session = self._ort_session(self.models_dir / "anime_seg" / "isnetis.onnx")
            session = self._anime_seg_session

        rgb = image.convert("RGB")
        w, h = rgb.size
        inp = session.get_inputs()[0]
        side = int(inp.shape[2])
        scale = min(side / w, side / h)
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        ox, oy = (side - rw) // 2, (side - rh) // 2
        resized = rgb.resize((rw, rh), Image.Resampling.BILINEAR)
        canvas = np.zeros((side, side, 3), dtype=np.float32)
        canvas[oy : oy + rh, ox : ox + rw] = np.asarray(resized, dtype=np.float32) / 255.0
        raw = session.run(None, {inp.name: canvas.transpose(2, 0, 1)[None]})[0][0, 0]
        crop = raw[oy : oy + rh, ox : ox + rw].astype(np.float32)
        restored = Image.fromarray(crop, mode="F").resize((w, h), Image.Resampling.BILINEAR)
        return np.clip(np.asarray(restored, dtype=np.float32), 0.0, 1.0)

    # 2. SegFormer-B2 18-class Clothes & Human Parser
    def predict_clothes_probs(self, image: Image.Image) -> tuple[np.ndarray, list[str]]:
        with self._lock:
            if self._clothes_session is None:
                folder = self.models_dir / "clothes_segformer"
                self._clothes_session = self._ort_session(folder / "model.onnx")
                self._clothes_cfg = json.loads((folder / "preprocessor_config.json").read_text(encoding="utf-8"))
                id2label = json.loads((folder / "config.json").read_text(encoding="utf-8"))["id2label"]
                self._clothes_names = [id2label[str(i)].lower() for i in range(len(id2label))]
            session = self._clothes_session
            cfg = self._clothes_cfg
            names = list(self._clothes_names or [])

        assert cfg is not None
        rgb = image.convert("RGB")
        size = cfg["size"]
        arr = np.asarray(
            rgb.resize((size["width"], size["height"]), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) * float(cfg["rescale_factor"])
        arr -= np.asarray(cfg["image_mean"], dtype=np.float32)
        arr /= np.asarray(cfg["image_std"], dtype=np.float32)
        logits = session.run(None, {session.get_inputs()[0].name: arr.transpose(2, 0, 1)[None]})[0][0]
        up = np.stack(
            [
                np.asarray(Image.fromarray(ch).resize(rgb.size, Image.Resampling.BILINEAR), dtype=np.float32)
                for ch in logits
            ],
            axis=0,
        )
        up -= up.max(axis=0, keepdims=True)
        np.exp(up, out=up)
        up /= np.maximum(1e-8, up.sum(axis=0, keepdims=True))
        return up, names

    # 3. Anime-Face-Segmentation 7-class MobileNetV2-UNet
    def _ensure_unet(self) -> tuple[Any, str]:
        with self._lock:
            if self._unet_model is not None:
                return self._unet_model, self._unet_device
            import torch
            import torch.nn as nn
            import torchvision

            ckpt = self.models_dir / "anime_face_unet" / "UNet.pth"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing UNet checkpoint: {ckpt}")

            class _AnimeUNet(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    blocks = torchvision.models.mobilenet_v2(weights=None).features
                    self.en_block0 = nn.Sequential(blocks[0], blocks[1])
                    self.en_block1 = nn.Sequential(blocks[2], blocks[3])
                    self.en_block2 = nn.Sequential(blocks[4], blocks[5], blocks[6])
                    self.en_block3 = nn.Sequential(*blocks[7:14])
                    self.en_block4 = nn.Sequential(*blocks[14:17])
                    self.de_block4 = nn.Sequential(
                        nn.UpsamplingNearest2d(scale_factor=2),
                        nn.Conv2d(160, 96, kernel_size=3, padding=1),
                        nn.InstanceNorm2d(96),
                        nn.LeakyReLU(0.1),
                        nn.Dropout(p=0.2),
                    )
                    self.de_block3 = nn.Sequential(
                        nn.UpsamplingNearest2d(scale_factor=2),
                        nn.Conv2d(192, 32, kernel_size=3, padding=1),
                        nn.InstanceNorm2d(32),
                        nn.LeakyReLU(0.1),
                        nn.Dropout(p=0.2),
                    )
                    self.de_block2 = nn.Sequential(
                        nn.UpsamplingNearest2d(scale_factor=2),
                        nn.Conv2d(64, 24, kernel_size=3, padding=1),
                        nn.InstanceNorm2d(24),
                        nn.LeakyReLU(0.1),
                        nn.Dropout(p=0.2),
                    )
                    self.de_block1 = nn.Sequential(
                        nn.UpsamplingNearest2d(scale_factor=2),
                        nn.Conv2d(48, 16, kernel_size=3, padding=1),
                        nn.InstanceNorm2d(16),
                        nn.LeakyReLU(0.1),
                        nn.Dropout(p=0.2),
                    )
                    self.de_block0 = nn.Sequential(
                        nn.UpsamplingNearest2d(scale_factor=2),
                        nn.Conv2d(32, 7, kernel_size=3, padding=1),
                    )

                def forward(self, x: Any) -> Any:
                    e0 = self.en_block0(x)
                    e1 = self.en_block1(e0)
                    e2 = self.en_block2(e1)
                    e3 = self.en_block3(e2)
                    e4 = self.en_block4(e3)
                    d4 = self.de_block4(e4)
                    d3 = self.de_block3(torch.cat((d4, e3), 1))
                    d2 = self.de_block2(torch.cat((d3, e2), 1))
                    d1 = self.de_block1(torch.cat((d2, e1), 1))
                    return self.de_block0(torch.cat((d1, e0), 1))

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = _AnimeUNet()
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model.to(device).eval()
            self._unet_model = model
            self._unet_device = device
            return model, device

    def predict_anime_face_probs(self, image: Image.Image, inference_size: int = 512) -> np.ndarray:
        """Return (7, H, W) softmax probabilities for (bg, hair, eye, mouth, face, skin, clothes)."""
        import torch

        model, device = self._ensure_unet()
        rgb = image.convert("RGB")
        w, h = rgb.size
        side = max(w, h)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        ox, oy = (side - w) // 2, (side - h) // 2
        square.paste(rgb, (ox, oy))
        resized = square.resize((inference_size, inference_size), Image.Resampling.LANCZOS)
        arr = np.ascontiguousarray(np.asarray(resized, dtype=np.float32) / 255.0)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

        out = np.empty((7, h, w), dtype=np.float32)
        for c in range(7):
            full_ch = Image.fromarray(probs[c], mode="F").resize((side, side), Image.Resampling.BILINEAR)
            out[c] = np.asarray(full_ch.crop((ox, oy, ox + w, oy + h)), dtype=np.float32)
        out = np.clip(out, 0.0, 1.0)
        out /= np.maximum(1e-8, out.sum(axis=0, keepdims=True))
        return out

    # 4. DWPose 133-keypoint WholeBody Pose
    def predict_pose(self, image: Image.Image, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Return (133, 3) array of [x, y, score] in image coordinates, or None if unavailable."""
        pose_path = self.models_dir / "dwpose" / "dw-ll_ucoco_384.onnx"
        if not pose_path.is_file():
            return None
        with self._lock:
            if self._dwpose_session is None:
                self._dwpose_session = self._ort_session(pose_path)
            session = self._dwpose_session

        rgb = image.convert("RGB")
        _, _, mh, mw = session.get_inputs()[0].shape
        left, top, right, bottom = bbox
        scale = max((right - left) / mw, (bottom - top) / mh) * 1.22
        x0 = (left + right - mw * scale) * 0.5
        y0 = (top + bottom - mh * scale) * 0.5
        tile = rgb.transform(
            (mw, mh),
            Image.Transform.AFFINE,
            (scale, 0.0, x0, 0.0, scale, y0),
            Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255),
        )
        px = np.asarray(tile, dtype=np.float32) - np.array([123.675, 116.28, 103.53], dtype=np.float32)
        px /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
        sx, sy = session.run(None, {session.get_inputs()[0].name: px.transpose(2, 0, 1)[None]})
        kx = sx[0].argmax(axis=1) / 2.0
        ky = sy[0].argmax(axis=1) / 2.0
        sc = np.minimum(sx[0].max(axis=1), sy[0].max(axis=1))
        if len(kx) != 133:
            return None
        return np.column_stack([x0 + kx * scale, y0 + ky * scale, sc]).astype(np.float32)

    # 5. SAM 2.1 Prompted Mask Predictor (GPU preferred)
    def sam2_predict_masks(
        self,
        rgb: np.ndarray,
        prompt_batches: list[tuple[np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, float] | None]:
        """Run prompted SAM 2.1 on one RGB array for a list of (point_coords, point_labels)."""
        if not prompt_batches:
            return []
        ckpt = self.models_dir / "sam2" / "sam2.1_hiera_small.pt"
        if not ckpt.is_file():
            return [None] * len(prompt_batches)
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            return [None] * len(prompt_batches)

        with self._sam2_lock:
            if self._sam2_predictor is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                sam_model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(ckpt), device=device)
                self._sam2_predictor = SAM2ImagePredictor(sam_model)
            predictor = self._sam2_predictor
            device = str(predictor.device)

            ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.startswith("cuda")
                else torch.inference_mode()
            )
            results: list[tuple[np.ndarray, float] | None] = []
            with torch.inference_mode(), ctx:
                predictor.set_image(np.ascontiguousarray(rgb.copy()))
                for coords, labels in prompt_batches:
                    masks, ious, _ = predictor.predict(
                        point_coords=coords,
                        point_labels=labels,
                        multimask_output=True,
                    )
                    best_idx = int(np.argmax(ious))
                    results.append(((masks[best_idx] > 0), float(ious[best_idx])))
            return results


GLOBAL_HUB = ModelHub()

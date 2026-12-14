# Third-Party Notices

This repository contains source code for **PaperCut / Layered Character Vectorizer (`lcvg`)**. All image processing runs locally and offline. Below are the open-source Python packages and optional local discriminative computer-vision models referenced by the pipeline.

---

## Local Discriminative Models (`models/`)

Model weights are excluded from Git version control (see `.gitignore`) and are automatically downloaded with strict SHA-256 verification on first launch (`run.bat` / `python -m lcvg models`). They are used strictly for non-generative semantic segmentation and keypoint localization:

1. **AnimeSeg (`models/anime_seg/isnetis.onnx`)**
   - Purpose: Foreground anime character silhouette matting for non-transparent inputs.
   - Upstream: `skytnt/anime-seg` (Apache-2.0 / upstream model license).

2. **SegFormer-B2 Clothes (`models/clothes_segformer/{model.onnx,config.json,preprocessor_config.json}`)**
   - Purpose: 18-class clothing and body-region parsing.
   - Upstream: `mattmdjaga/segformer_b2_clothes` (`onnx/` subdirectory on Hugging Face, MIT License).

3. **Anime-Face-Segmentation (`models/anime_face_unet/UNet.pth`)**
   - Purpose: 7-class head/hair/face/eye/mouth parsing inside the adaptive head crop for blank face-plate reconstruction.
   - Upstream: `siyeong0/Anime-Face-Segmentation`, copyright (c) 2025 siyeong (MIT License), mirrored at `bdsqlsz/qinglong_controlnet-lllite`.

4. **DWPose (`models/dwpose/dw-ll_ucoco_384.onnx`, optional recommended)**
   - Purpose: 133-point whole-body pose estimation (wrist/hand & shoulder anchors).
   - Upstream: `yzd-v/DWPose` / IDEA-Research (Apache-2.0 License).

5. **Segment Anything 2.1 (`models/sam2/sam2.1_hiera_small.pt`, optional CUDA GPU refinement)**
   - Purpose: Optional local mask boundary snapping when `sam2` and CUDA are available.
   - Upstream: Meta Platforms, Inc. — `facebook/sam2.1-hiera-small` (Apache-2.0 License).

---

## Core Python Dependencies

Direct runtime dependencies are declared in `pyproject.toml`:

- **NumPy**, **SciPy**, **scikit-image**, **Shapely** (GEOS planar coverage simplification), **Pillow**, **OpenCV**, **PyTorch**, **TorchVision**, **ONNX Runtime**.

Each library remains subject to its respective open-source license.

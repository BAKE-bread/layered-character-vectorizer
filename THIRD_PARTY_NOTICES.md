# Third-Party Notices

This repository contains source code for **PaperCut / Layered Character Vectorizer (`lcvg`)**. All image processing runs locally and offline. Below are the open-source Python packages and optional local discriminative computer-vision models referenced by the pipeline.

---

## Local Discriminative Models (User-Supplied in `models/`)

Model weights are excluded from Git version control (see `.gitignore`) and are used strictly for non-generative semantic segmentation and keypoint localization:

1. **AnimeSeg (`isnetis.onnx`)**
   - Purpose: Foreground anime character silhouette matting for non-transparent inputs.
   - Upstream: https://github.com/SkyTNT/anime-segmentation (Apache-2.0 / upstream model license).

2. **SegFormer-B2 Clothes (`segformer_b2_clothes`)**
   - Purpose: 18-class clothing and body-region parsing.
   - Upstream: `mattmdjaga/segformer_b2_clothes` on Hugging Face (MIT License).

3. **Anime-Face-Segmentation (`UNet.pth`)**
   - Purpose: 7-class head/hair/face/eye/mouth parsing inside the adaptive head crop for blank face-plate reconstruction.
   - Upstream: `siyeong0/Anime-Face-Segmentation`, copyright (c) 2025 siyeong (MIT License).

4. **DWPose (`yolox_l.onnx`, `dw-ll_ucoco_384.onnx`)**
   - Purpose: 133-point whole-body pose estimation (shoulder ceiling, chin jawline anchor, wrist/hand landmarks for held props).
   - Upstream: IDEA-Research / DWPose (Apache-2.0 License).

5. **Segment Anything 2.1 (`sam2.1_hiera_tiny.pt`, optional GPU refinement)**
   - Purpose: Optional local mask boundary snapping when CUDA is available.
   - Upstream: Meta Platforms, Inc. — Segment Anything 2 (Apache-2.0 License).

---

## Core Python Dependencies

Direct runtime dependencies are declared in `pyproject.toml`:

- **NumPy**, **SciPy**, **scikit-image**, **Shapely** (GEOS planar coverage simplification), **Pillow**, **PyTorch**, **TorchVision**, **Transformers**, **ONNX Runtime**.

Each library remains subject to its respective open-source license.

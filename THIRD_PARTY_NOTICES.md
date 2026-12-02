# Third-party notices

## VTracer

VTracer is copyright (c) 2024 TSANG, Hao Fung and distributed under the MIT
License. The exact license text is included at `vendor/vtracer/LICENSE`.

This workspace contains the official Windows x64 executable from VTracer
release 1.0.0-alpha.3. The retained ZIP and extracted executable have not been
modified. Source and release information: https://github.com/visioncortex/vtracer

Python dependency license information is available from the respective
packages listed in `requirements.txt`.

## Anime-Face-Segmentation

The semantic topology prior and its `UNet.pth` checkpoint come from
siyeong0/Anime-Face-Segmentation, copyright (c) 2025 siyeong, under the MIT
License. The source, checkpoint and exact license are retained at
`vendor/anime-face-segmentation`. The checkpoint SHA-256 is
`96C2A509B3EB1B2083B5384BBC30808DC205F370C513EE930E644EDC0EA4688D`.

PyTorch and TorchVision are installed as CPU-only wheels from the official
PyTorch package index listed in `requirements-semantic.txt`.

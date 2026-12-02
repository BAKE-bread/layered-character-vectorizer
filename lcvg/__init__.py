"""Layered Character Vector Generator (LCVG)."""

from lcvg.config import PRESETS, LAYER_SPECS, RenderConfig
from lcvg.pipeline import CharacterVectorPipeline, RenderResult

__version__ = "0.2.0"

__all__ = [
    "CharacterVectorPipeline",
    "LAYER_SPECS",
    "PRESETS",
    "RenderConfig",
    "RenderResult",
    "__version__",
]

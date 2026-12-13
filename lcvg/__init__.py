"""PaperCut / Layered Character Vectorizer (LCVG)."""

from lcvg.config import PRESETS, LAYER_SPECS, RenderConfig
from lcvg.pipeline import CharacterVectorPipeline, RenderResult

__version__ = "0.3.0"

__all__ = [
    "CharacterVectorPipeline",
    "LAYER_SPECS",
    "PRESETS",
    "RenderConfig",
    "RenderResult",
    "__version__",
]

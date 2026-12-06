"""Configuration, presets, paths, and semantic layer taxonomy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
WORK_DIR = PROJECT_ROOT / "work"
OUTPUT_DIR = PROJECT_ROOT / "output"
WEB_DIR = PROJECT_ROOT / "web"
ASSETS_DIR = PROJECT_ROOT / "assets"

DEFAULT_PAPER_RGB: tuple[int, int, int] = (250, 248, 242)


@dataclass(frozen=True, slots=True)
class LayerSpec:
    """Canonical semantic layer in painter's back-to-front stacking order."""

    key: str
    svg_id: str
    label_zh: str
    label_en: str
    z_order: int
    neutral_luma: int


LAYER_SPECS: tuple[LayerSpec, ...] = (
    LayerSpec("back_hair", "layer-back-hair", "后发与底层发束", "Back Hair", 10, 92),
    LayerSpec("lower_garment", "layer-lower-garment", "下装与裙摆", "Lower Garment", 20, 142),
    LayerSpec("legwear_footwear", "layer-legwear-footwear", "鞋靴与袜类", "Legwear & Footwear", 30, 174),
    LayerSpec("torso_upper", "layer-torso-upper", "上装与主体衣身", "Upper Garment", 40, 162),
    LayerSpec("limbs_skin", "layer-limbs-skin", "四肢与颈部", "Limbs & Neck", 50, 198),
    LayerSpec("face", "layer-face", "面部静面", "Face Plate", 60, 218),
    LayerSpec("front_hair", "layer-front-hair", "前发与主发", "Front Hair", 70, 112),
    LayerSpec("accessories", "layer-accessories", "配饰与手持物", "Accessories & Props", 80, 124),
)

LAYER_BY_KEY: dict[str, LayerSpec] = {spec.key: spec for spec in LAYER_SPECS}
LAYER_INDEX_BY_KEY: dict[str, int] = {spec.key: idx + 1 for idx, spec in enumerate(LAYER_SPECS)}
LAYER_KEY_BY_INDEX: dict[int, str] = {idx + 1: spec.key for idx, spec in enumerate(LAYER_SPECS)}


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Parameters controlling abstraction scale, polygonal faceting, and SVG styling."""

    preset: str = "standard"
    working_side: int = 768
    l0_strength: float = 0.042
    ink_removal_strength: float = 1.0
    # Region & plane budgets
    target_regions: int = 48
    max_tones_per_part: int = 3
    enable_directional_folds: bool = True
    preserve_accessories: bool = True
    # Polygonal simplification (ratios of character bounding-box diagonal)
    Polygon_main_tol_ratio: float = 0.0145
    polygon_fine_tol_ratio: float = 0.0045
    collinear_turn_deg: float = 17.5
    short_edge_diag_ratio: float = 0.014
    # Palette & output
    background_rgb: tuple[int, int, int] = DEFAULT_PAPER_RGB
    transparent_background: bool = False
    min_adjacent_delta_e: float = 6.5
    chroma_boost: float = 1.10
    seam_stroke_width: float = 0.35
    use_sam2: bool = True

    @property
    def polygon_main_tol_ratio(self) -> float:
        return self.Polygon_main_tol_ratio

    def with_overrides(self, **kwargs: Any) -> RenderConfig:
        mapped = dict(kwargs)
        if "polygon_main_tol_ratio" in mapped:
            mapped["Polygon_main_tol_ratio"] = mapped.pop("polygon_main_tol_ratio")
        return replace(self, **mapped)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["polygon_main_tol_ratio"] = data.pop("Polygon_main_tol_ratio")
        data["background_rgb"] = list(self.background_rgb)
        return data


PRESETS: dict[str, RenderConfig] = {
    "standard": RenderConfig(
        preset="standard",
        working_side=768,
        l0_strength=0.048,
        target_regions=44,
        max_tones_per_part=2,
        enable_directional_folds=True,
        preserve_accessories=True,
        Polygon_main_tol_ratio=0.0145,
        polygon_fine_tol_ratio=0.0045,
        collinear_turn_deg=17.5,
        short_edge_diag_ratio=0.014,
        min_adjacent_delta_e=6.5,
        chroma_boost=1.10,
    ),
    "detailed": RenderConfig(
        preset="detailed",
        working_side=832,
        l0_strength=0.030,
        target_regions=68,
        max_tones_per_part=3,
        enable_directional_folds=True,
        preserve_accessories=True,
        Polygon_main_tol_ratio=0.0095,
        polygon_fine_tol_ratio=0.0032,
        collinear_turn_deg=12.0,
        short_edge_diag_ratio=0.0095,
        min_adjacent_delta_e=5.8,
        chroma_boost=1.10,
    ),
    "puzzle": RenderConfig(
        preset="puzzle",
        working_side=720,
        l0_strength=0.082,
        target_regions=22,
        max_tones_per_part=1,
        enable_directional_folds=False,
        preserve_accessories=True,
        Polygon_main_tol_ratio=0.0235,
        polygon_fine_tol_ratio=0.0075,
        collinear_turn_deg=23.0,
        short_edge_diag_ratio=0.020,
        min_adjacent_delta_e=7.2,
        chroma_boost=1.14,
    ),
}


def resolve_config(preset: str = "standard", **overrides: Any) -> RenderConfig:
    base = PRESETS.get(preset, PRESETS["standard"])
    clean = {k: v for k, v in overrides.items() if v is not None}
    return base.with_overrides(**clean)

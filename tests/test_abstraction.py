"""Regression checks for material and accessory retention during abstraction."""

import numpy as np
import pytest
from skimage.color import lab2rgb, rgb2lab

from lcvg.config import LAYER_INDEX_BY_KEY, resolve_config
from lcvg.facets import RegionRecord, _contract_small_slivers, build_planar_facets
from lcvg.palette import assign_graphic_palette
from lcvg.preprocess import PreprocessedInput
from lcvg.semantics import SemanticParse


def _scene(rgb: np.ndarray, labels: np.ndarray, parts: dict[int, str]) -> tuple[PreprocessedInput, SemanticParse]:
    foreground = labels > 0
    ys, xs = np.nonzero(foreground)
    size = rgb.shape[1], rgb.shape[0]
    bbox = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    part_layers = {part: LAYER_INDEX_BY_KEY[name] for part, name in parts.items()}
    layers = np.zeros_like(labels, dtype=np.uint8)
    for part, layer in part_layers.items():
        layers[labels == part] = layer
    prep = PreprocessedInput(size, size, rgb, rgb, rgb, foreground, np.zeros_like(foreground), bbox, {})
    sem = SemanticParse(
        layer_map=layers,
        part_instances=labels,
        part_layer=part_layers,
        part_kind=parts,
        face_mask=layers == LAYER_INDEX_BY_KEY["face"],
        face_skin_lab=np.array([86.0, 10.0, 20.0]),
        pose_keypoints=None,
        head_box=bbox,
        metadata={},
    )
    return prep, sem


@pytest.mark.parametrize(("left", "right", "expected"), [
    ((44, 39, 40), (240, 196, 145), 2),
    ((170, 64, 104), (196, 83, 123), 1),
])
def test_puzzle_reserves_a_plane_for_distinct_cloth_without_retaining_shading(left, right, expected):
    labels = np.zeros((80, 100), dtype=np.int32)
    labels[8:72, 8:92] = 1
    rgb = np.full((*labels.shape, 3), 255, dtype=np.uint8)
    rgb[8:72, 8:50], rgb[8:72, 50:92] = left, right
    prep, sem = _scene(rgb, labels, {1: "torso_upper"})

    cfg = resolve_config("puzzle")
    plan = build_planar_facets(prep, sem, cfg)
    assert len(plan.records) == expected
    assert all(record.role == "base" for record in plan.records.values())
    if expected == 2:
        palette = assign_graphic_palette(prep, sem, plan.region_map, plan.records, cfg)
        assert max(palette.color_by_region[plan.region_map[35, 30]]) < 80
        assert min(palette.color_by_region[plan.region_map[35, 70]]) > 90


def test_small_dark_cloth_keeps_its_material_against_skin():
    labels = np.zeros((70, 70), dtype=np.int32)
    labels[5:65, 5:65] = 1
    labels[30:42, 30:42] = 2
    color_lab = np.array([[100.0, 0.0, 0.0], [86.0, 10.0, 20.0], [30.0, 16.0, 18.0]])
    rgb = np.rint(lab2rgb(color_lab[labels]) * 255).astype(np.uint8)
    prep, sem = _scene(rgb, labels, {1: "limbs_skin", 2: "torso_upper"})
    records = {
        part: RegionRecord(part, part, sem.part_layer[part], name, "base", int((labels == part).sum()), False)
        for part, name in sem.part_kind.items()
    }
    palette = assign_graphic_palette(prep, sem, labels, records, resolve_config("standard"))
    for part, expected in ((1, 86.0), (2, 30.0)):
        color = np.array(palette.color_by_region[part], dtype=np.uint8)[None, None, :]
        assert abs(rgb2lab(color)[0, 0, 0] - expected) < 8.0


def test_verified_eyewear_keeps_its_boundary_during_sliver_contraction():
    labels = np.ones((32, 32), dtype=np.int32)
    labels[12:16, 7:25] = 2
    labels[11, 12:20] = 3
    source_colors = np.array([[0.0, 0.0, 0.0], [86.0, 10.0, 20.0], [52.0, 29.0, 9.0], [58.0, 25.0, 12.0]])
    records = {
        part: RegionRecord(part, part, LAYER_INDEX_BY_KEY[layer], layer, "base", int((labels == part).sum()), False)
        for part, layer in {1: "face", 2: "accessories", 3: "limbs_skin"}.items()
    }
    compact, kept = _contract_small_slivers(
        labels, records, source_colors[labels], np.zeros_like(labels, dtype=bool),
        target_regions=2, min_area=26, protected_parts={2}, scan_budget=True,
    )
    eyewear = next(ident for ident, record in kept.items() if record.part_id == 2)
    assert np.array_equal(compact == eyewear, labels == 2)
    assert len(kept) == 2

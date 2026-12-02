"""Unit tests for planar shared-edge coverage and straight-edge simplification."""

from __future__ import annotations

import numpy as np

from lcvg.config import resolve_config
from lcvg.facets import RegionRecord
from lcvg.geometry import build_grid_coverage, polygonize_facets


def test_grid_coverage_exact_shared_topology() -> None:
    label_map = np.zeros((80, 80), dtype=np.int32)
    label_map[12:68, 16:64] = 1
    label_map[24:56, 26:54] = 2  # enclosed hole/island inside region 1
    label_map[40:68, 40:64] = 3  # T-junction with 0, 1, and 2

    cov = build_grid_coverage(label_map)
    assert cov.is_valid(include_zero=True)
    assert set(cov.foreground_labels) == {1, 2, 3}


def test_adaptive_polygonize_protects_fine_accessories_and_simplifies_major_parts() -> None:
    h, w = 240, 200
    yy, xx = np.ogrid[:h, :w]
    label_map = np.zeros((h, w), dtype=np.int32)
    # Large circular body (region 1, non-protected -> should become crisp coarse polygon)
    body = ((xx - 100) ** 2 + (yy - 130) ** 2) <= 68 ** 2
    label_map[body] = 1
    # Small ribbon accessory (region 2, protected -> must survive intact without collapsing)
    ribbon = (xx >= 88) & (xx <= 112) & (yy >= 54) & (yy <= 70)
    label_map[ribbon] = 2

    records = {
        1: RegionRecord(1, 1, 4, "torso_upper", "base", int((label_map == 1).sum()), protect_fine=False),
        2: RegionRecord(2, 2, 8, "accessories", "accent", int((label_map == 2).sum()), protect_fine=True),
    }
    cfg = resolve_config("standard")
    cov, stats = polygonize_facets(label_map, records, (30, 50, 170, 200), cfg)

    assert stats["coverage_valid"] is True
    assert set(cov.foreground_labels) == {1, 2}
    # Coarse circle polygon should have compact straight-edge vertex count (< 32 vertices)
    body_verts = sum(len(r) for r in cov.rings_by_label[1])
    assert 5 <= body_verts <= 32

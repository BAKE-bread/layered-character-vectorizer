"""Unit tests for lineart erasure, L0 smoothing, and detached clutter filtering."""

from __future__ import annotations

import numpy as np

from lcvg.preprocess import erase_ink_lines, l0_structure_smooth


def test_erase_ink_lines_removes_thin_outlines_but_preserves_dark_hair_mass() -> None:
    h, w = 160, 160
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    fg = np.zeros((h, w), dtype=bool)
    fg[20:140, 20:140] = True

    # Left half: pale skin (245, 220, 205) with a 2px black ink line down x=50
    rgb[20:140, 20:80] = (245, 220, 205)
    rgb[30:130, 49:51] = (18, 16, 20)

    # Right half: solid dark hair block (24, 22, 30), width = 60px
    rgb[20:140, 80:140] = (24, 22, 30)

    cleaned, ink_mask = erase_ink_lines(rgb, fg, strength=1.0)

    # Thin ink line on pale skin must be detected and replaced with warm skin tone
    assert ink_mask[80, 50]
    assert int(cleaned[80, 50, 0]) > 200

    # Interior of solid dark hair block must NOT be misclassified as thin ink
    assert not ink_mask[80, 110]
    assert int(cleaned[80, 110, 0]) < 40


def test_l0_smooth_flattens_small_noise_inside_foreground() -> None:
    rng = np.random.default_rng(42)
    rgb = np.full((96, 96, 3), 210, dtype=np.uint8)
    fg = np.zeros((96, 96), dtype=bool)
    fg[16:80, 16:80] = True
    noise = rng.integers(-6, 7, size=(64, 64, 3))
    rgb[16:80, 16:80] = np.clip(rgb[16:80, 16:80].astype(int) + noise, 0, 255).astype(np.uint8)

    smoothed = l0_structure_smooth(rgb, fg, strength=0.045)
    assert float(np.std(smoothed[24:72, 24:72].astype(float))) < float(np.std(rgb[24:72, 24:72].astype(float))) * 0.4

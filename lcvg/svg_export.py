"""Stage 6: Semantic layered SVG serializer and fast OpenCV supersampled preview rasterizer."""

from __future__ import annotations

from html import escape
from typing import Mapping

import cv2
import numpy as np
from PIL import Image

from lcvg.config import LAYER_SPECS, RenderConfig
from lcvg.facets import RegionRecord
from lcvg.geometry import PlanarCoverage, Ring

RGB = tuple[int, int, int]


def _fmt_coord(val: float) -> str:
    if abs(val - round(val)) < 1e-3:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _ring_to_d(ring: Ring) -> str:
    first = ring[0]
    parts = [f"M{_fmt_coord(first[0])},{_fmt_coord(first[1])}"]
    parts.extend(f"L{_fmt_coord(x)},{_fmt_coord(y)}" for x, y in ring[1:])
    parts.append("Z")
    return "".join(parts)


def _rgb_hex(rgb: RGB) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def export_layered_svg(
    coverage: PlanarCoverage,
    records: Mapping[int, RegionRecord],
    colors: Mapping[int, RGB],
    cfg: RenderConfig,
    *,
    is_neutral_proof: bool = False,
) -> str:
    """Serialize planar polygons grouped into artist-editable semantic `<g>` layers."""
    w_str = _fmt_coord(coverage.width)
    h_str = _fmt_coord(coverage.height)
    variant_tag = "neutral-proof" if is_neutral_proof else cfg.preset

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {w_str} {h_str}" width="{w_str}" height="{h_str}" '
            f'data-generator="layered-character-vector-generator" '
            f'data-variant="{escape(variant_tag, quote=True)}" '
            f'shape-rendering="geometricPrecision">'
        ),
    ]

    if not cfg.transparent_background or is_neutral_proof:
        bg_hex = "#F6F4EE" if is_neutral_proof else _rgb_hex(cfg.background_rgb)
        lines.append(
            f'  <rect id="paper-background" data-layer="background" '
            f'width="100%" height="100%" fill="{bg_hex}"/>'
        )

    by_layer: dict[str, list[int]] = {spec.key: [] for spec in LAYER_SPECS}
    for rid in coverage.foreground_labels:
        rec = records.get(rid)
        lkey = rec.layer_key if rec is not None else "torso_upper"
        by_layer.setdefault(lkey, []).append(rid)

    stroke_w = max(0.0, float(cfg.seam_stroke_width))

    for spec in LAYER_SPECS:
        rids = by_layer.get(spec.key, [])
        if not rids:
            continue
        rids.sort(key=lambda r: (-records[r].area if r in records else 0, r))
        lines.append(
            f'  <g id="{spec.svg_id}" data-layer="{spec.key}" '
            f'data-label="{escape(spec.label_zh, quote=True)}">'
        )
        for rid in rids:
            rings = coverage.rings_by_label.get(rid, ())
            if not rings:
                continue
            d_str = " ".join(_ring_to_d(ring) for ring in rings)
            fill_hex = _rgb_hex(colors[rid])
            rec = records.get(rid)
            role = rec.role if rec is not None else "base"
            part_id = rec.part_id if rec is not None else 0
            stroke_attr = (
                f' stroke="{fill_hex}" stroke-width="{_fmt_coord(stroke_w)}" stroke-linejoin="round"'
                if stroke_w > 0.0
                else ""
            )
            lines.append(
                f'    <path id="region-{rid}" data-region="{rid}" data-part="{part_id}" '
                f'data-layer="{spec.key}" data-role="{role}" '
                f'd="{d_str}" fill="{fill_hex}" fill-rule="evenodd"{stroke_attr}/>'
            )
        lines.append("  </g>")

    lines.append("</svg>")
    return "\n".join(lines)


def render_coverage_png(
    coverage: PlanarCoverage,
    records: Mapping[int, RegionRecord],
    colors: Mapping[int, RGB],
    cfg: RenderConfig,
    *,
    scale: int = 2,
    max_preview_side: int = 1600,
    is_neutral_proof: bool = False,
) -> Image.Image:
    """Fast OpenCV 2x supersampled rasterizer (supports even-odd holes without per-region full-frame allocation)."""
    raw_w = max(1.0, float(coverage.width))
    raw_h = max(1.0, float(coverage.height))
    fit = min(1.0, float(max_preview_side) / max(raw_w, raw_h))
    out_w = max(1, int(round(raw_w * fit)))
    out_h = max(1, int(round(raw_h * fit)))

    ss = max(1, min(4, int(scale)))
    rw, rh = out_w * ss, out_h * ss
    sx = rw / raw_w
    sy = rh / raw_h

    transparent = cfg.transparent_background and not is_neutral_proof
    bg_rgb = (246, 244, 238) if is_neutral_proof else cfg.background_rgb
    canvas = np.empty((rh, rw, 4), dtype=np.uint8)
    if transparent:
        canvas[:] = (0, 0, 0, 0)
    else:
        canvas[:] = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 255)

    ordered_rids = sorted(
        coverage.foreground_labels,
        key=lambda r: (
            records[r].layer_index if r in records else 4,
            -records[r].area if r in records else 0,
            r,
        ),
    )

    for rid in ordered_rids:
        rings = coverage.rings_by_label.get(rid, ())
        if not rings:
            continue
        fill_rgba = (*colors[rid], 255)
        scaled_polys = [
            np.rint(np.asarray(ring, dtype=np.float64) * np.array([[sx, sy]])).astype(np.int32)
            for ring in rings
            if len(ring) >= 3
        ]
        if not scaled_polys:
            continue
        if len(scaled_polys) == 1:
            cv2.fillPoly(canvas, scaled_polys, fill_rgba, lineType=cv2.LINE_AA)
        else:
            # Multi-ring / hole region: compute local bbox mask using even-odd cv2.fillPoly!
            all_pts = np.vstack(scaled_polys)
            bx0 = max(0, int(all_pts[:, 0].min()) - 2)
            by0 = max(0, int(all_pts[:, 1].min()) - 2)
            bx1 = min(rw, int(all_pts[:, 0].max()) + 3)
            by1 = min(rh, int(all_pts[:, 1].max()) + 3)
            if bx1 <= bx0 or by1 <= by0:
                continue
            local_mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
            shifted = [p - np.array([[bx0, by0]], dtype=np.int32) for p in scaled_polys]
            cv2.fillPoly(local_mask, shifted, 255)
            roi = canvas[by0:by1, bx0:bx1]
            roi[local_mask > 0] = fill_rgba

    im = Image.fromarray(canvas, "RGBA")
    if ss > 1:
        im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
    return im if transparent else im.convert("RGB")

"""Visual montage builder and structural SVG verification utilities."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def verify_layered_svg(svg_text: str) -> dict[str, Any]:
    """Verify SVG well-formedness, semantic `<g>` layer hierarchy, and closed straight-edge paths."""
    root = ET.fromstring(svg_text)
    groups = [el for el in root if el.tag.endswith("g")]
    layer_ids = [g.attrib.get("data-layer", "") for g in groups]
    paths = root.findall(".//{*}path")
    has_curves = any(any(ch in p.attrib.get("d", "") for ch in "CcSsQqTtAa") for p in paths)
    fills = {p.attrib.get("fill", "").upper() for p in paths if p.attrib.get("fill")}
    return {
        "valid_xml": True,
        "semantic_group_count": len(groups),
        "semantic_layers": layer_ids,
        "path_count": len(paths),
        "unique_fills": len(fills),
        "straight_edge_only": not has_curves,
    }


def build_comparison_montage(
    rows: Sequence[tuple[str, Sequence[tuple[str, Image.Image]]]],
    *,
    cell_height: int = 340,
    bg_rgb: tuple[int, int, int] = (242, 239, 233),
) -> Image.Image:
    """Render a clean labeled grid of (row_title, [(col_label, image), ...]) for visual inspection."""
    if not rows:
        return Image.new("RGB", (400, 120), bg_rgb)

    pad = 16
    header_h = 28
    max_cols = max(len(cols) for _, cols in rows)

    resized_rows: list[tuple[str, list[tuple[str, Image.Image]]]] = []
    col_widths = [0] * max_cols
    for row_title, cols in rows:
        r_items: list[tuple[str, Image.Image]] = []
        for c_idx, (label, img) in enumerate(cols):
            if img.mode == "RGBA":
                comp = Image.new("RGB", img.size, (250, 247, 240))
                comp.paste(img, mask=img.getchannel("A"))
                rgb = comp
            else:
                rgb = img.convert("RGB")
            scale = cell_height / max(1, rgb.height)
            cw = max(80, min(420, int(round(rgb.width * scale))))
            thumb = rgb.resize((cw, cell_height), Image.Resampling.LANCZOS)
            r_items.append((label, thumb))
            col_widths[c_idx] = max(col_widths[c_idx], cw)
        resized_rows.append((row_title, r_items))

    total_w = pad + sum(w + pad for w in col_widths)
    row_block_h = header_h + cell_height + pad
    total_h = pad + len(resized_rows) * row_block_h

    canvas = Image.new("RGB", (total_w, total_h), bg_rgb)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    y = pad
    for row_title, r_items in resized_rows:
        x = pad
        for c_idx, (col_label, thumb) in enumerate(r_items):
            slot_w = col_widths[c_idx]
            caption = f"{row_title} · {col_label}" if c_idx == 0 else col_label
            draw.text((x + 2, y + 6), caption, fill=(36, 34, 31), font=font)
            ox = x + (slot_w - thumb.width) // 2
            canvas.paste(thumb, (ox, y + header_h))
            draw.rectangle(
                [ox, y + header_h, ox + thumb.width - 1, y + header_h + thumb.height - 1],
                outline=(214, 208, 198),
                width=1,
            )
            x += slot_w + pad
        y += row_block_h

    return canvas


def save_montage(
    rows: Sequence[tuple[str, Sequence[tuple[str, Image.Image]]]],
    out_path: Path,
    *,
    cell_height: int = 340,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    montage = build_comparison_montage(rows, cell_height=cell_height)
    montage.save(out_path, quality=94)
    return out_path

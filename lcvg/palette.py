"""Stage 5: Role-driven graphic palette synthesis and RAG adjacency contrast solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy import ndimage
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

from lcvg.config import LAYER_BY_KEY, RenderConfig
from lcvg.facets import RegionRecord
from lcvg.preprocess import PreprocessedInput
from lcvg.semantics import SemanticParse

RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class PaletteAssignment:
    color_by_region: dict[int, RGB]
    neutral_by_region: dict[int, RGB]
    metadata: dict[str, Any]


def _lab_to_rgb_tuple(lab: np.ndarray) -> RGB:
    clipped = np.array(
        [
            np.clip(float(lab[0]), 6.0, 98.5),
            np.clip(float(lab[1]), -110.0, 110.0),
            np.clip(float(lab[2]), -110.0, 110.0),
        ],
        dtype=np.float64,
    )
    rgb = np.clip(lab2rgb(clipped.reshape(1, 1, 3))[0, 0] * 255.0, 0.0, 255.0)
    return (int(round(rgb[0])), int(round(rgb[1])), int(round(rgb[2])))


def assign_graphic_palette(
    prep: PreprocessedInput,
    sem: SemanticParse,
    region_map: np.ndarray,
    records: Mapping[int, RegionRecord],
    cfg: RenderConfig,
) -> PaletteAssignment:
    """Assign clean flat colors and architectural neutral proof grays to every region."""
    ink_free_lab = rgb2lab(prep.ink_free_rgb)
    raw_rgb_lab = rgb2lab(prep.rgb)
    paper_lab = rgb2lab(np.asarray(cfg.background_rgb, dtype=np.uint8).reshape(1, 1, 3))[0, 0]
    face_skin = sem.face_skin_lab.copy()
    # Preserve authentic skin tones across dark, medium, and pale complexions
    face_skin[0] = np.clip(face_skin[0], 28.0, 93.5)

    # 1. Sample ink-free eroded core median Lab per region
    raw_labs: dict[int, np.ndarray] = {}
    for rid, rec in records.items():
        mask = region_map == rid
        if not mask.any():
            raw_labs[rid] = np.array([70.0, 0.0, 0.0])
            continue
        # For thin accessories (e.g. 3px colored glasses rims), do NOT erode away the outer rim before sampling!
        if rec.layer_key == "accessories":
            acc_valid = mask & ~prep.ink_mask
            if acc_valid.sum() < 6:
                acc_valid = mask
            samples = raw_rgb_lab[acc_valid]
            vivid = samples[np.hypot(samples[:, 1], samples[:, 2]) >= 22.0]
            if len(vivid) >= max(6, int(0.14 * len(samples))):
                samples = vivid
        else:
            core = ndimage.binary_erosion(mask, iterations=2) & ~prep.ink_mask
            if core.sum() < 12:
                core = mask & ~prep.ink_mask
            if core.sum() < 4:
                core = mask
            samples = ink_free_lab[core]
        # Trim top/bottom 10% L* outliers so residual specular/shadow edges don't skew flat fills
        if len(samples) >= 20:
            lo, hi = np.quantile(samples[:, 0], [0.12, 0.88])
            trimmed = samples[(samples[:, 0] >= lo) & (samples[:, 0] <= hi)]
            med = np.median(trimmed if len(trimmed) >= 6 else samples, axis=0)
        else:
            med = np.median(samples, axis=0)
        raw_labs[rid] = med.astype(np.float64)

    # Group regions by parent part_id to coordinate base / shadow / highlight steps
    part_base_lab: dict[int, np.ndarray] = {}
    by_part: dict[int, list[RegionRecord]] = {}
    for rec in records.values():
        by_part.setdefault(rec.part_id, []).append(rec)
    for pid, recs in by_part.items():
        base_cands = [r for r in recs if r.role == "base"] or recs
        dominant = max(base_cands, key=lambda r: r.area)
        part_base_lab[pid] = raw_labs[dominant.region_id].copy()

    styled_labs: dict[int, np.ndarray] = {}
    neutral_by_region: dict[int, RGB] = {}

    for rid, rec in records.items():
        lab = raw_labs[rid].copy()
        base = part_base_lab[rec.part_id]

        # Skin harmonization: face, neck, and bare skin limbs share coherent skin hue
        if rec.layer_key == "face":
            lab = face_skin.copy()
        elif rec.layer_key == "limbs_skin":
            if float(deltaE_ciede2000(lab, face_skin)) < 22.5:
                # Blend toward clean face hue while preserving lit vs cel-shaded value contrast
                if rec.role == "shadow" or lab[0] < face_skin[0] - 8.5:
                    lab[1:] = 0.45 * face_skin[1:] + 0.55 * lab[1:]
                    lab[0] = np.clip(lab[0], max(18.0, face_skin[0] - 18.0), face_skin[0] - 8.0)
                else:
                    lab[1:] = 0.72 * face_skin[1:] + 0.28 * lab[1:]
                    lab[0] = np.clip(0.68 * face_skin[0] + 0.32 * lab[0], face_skin[0] - 4.5, face_skin[0] + 2.0)

        # Ensure structural shadow/highlight facets on uniform parts have clear graphic contrast
        if rec.layer_key != "face":
            if rec.role == "shadow":
                if base[0] - lab[0] < 6.0:
                    lab[0] = max(10.0, base[0] - 7.5)
                # Subtle lavender-rose tint on white shadows keeps anime whites clean rather than cement gray
                if base[0] > 86.0 and np.hypot(base[1], base[2]) < 10.0:
                    lab[0] = max(84.5, lab[0])
                    lab[1] = np.clip(lab[1] + 2.6, -8.0, 12.0)
                    lab[2] = np.clip(lab[2] - 3.2, -10.0, 4.0)
            elif rec.role == "highlight":
                if lab[0] - base[0] < 6.0:
                    lab[0] = min(96.0, base[0] + 7.5)

        # Keep lit white textiles crisp white (#F3F3F7) rather than muddy gray (never bleach bare skin limbs!)
        chroma = float(np.hypot(lab[1], lab[2]))
        if rec.role == "base" and lab[0] > 86.0 and chroma < 8.5 and rec.layer_key not in ("face", "limbs_skin"):
            lab[0] = np.clip(lab[0], 93.5, 96.2)
            lab[1] *= 0.6
            lab[2] = np.clip(lab[2] - 1.4, -4.5, 2.0)
        elif rec.layer_key not in ("face", "limbs_skin") and chroma >= 8.0:
            boost = cfg.chroma_boost * (1.06 if rec.role == "accent" else 1.0)
            scale = min(88.0 / chroma, boost)
            lab[1] *= scale
            lab[2] *= scale

        styled_labs[rid] = lab

        # Neutral structural proof grayscale value
        spec = LAYER_BY_KEY[rec.layer_key]
        nl = spec.neutral_luma
        if rec.role == "shadow":
            nl -= 18
        elif rec.role == "highlight":
            nl += 15
        elif rec.role == "accent":
            nl -= 22
        nl = int(np.clip(nl, 42, 236))
        neutral_by_region[rid] = (nl, nl, nl)

    # 2. Exterior contrast guard against paper background (preserve bright crisp white via cool-vs-warm shift, never darkening white into gray)
    if not cfg.transparent_background:
        ext_ring = ndimage.binary_dilation(region_map == 0, iterations=2)
        for rid, rec in records.items():
            if rec.layer_key == "face":
                continue
            touches_paper = int(np.count_nonzero((region_map == rid) & ext_ring)) >= 8
            if touches_paper and float(deltaE_ciede2000(styled_labs[rid], paper_lab)) < 4.5:
                if paper_lab[0] > 85.0:
                    styled_labs[rid][0] = np.clip(styled_labs[rid][0], 92.8, paper_lab[0] - 2.6)
                    styled_labs[rid][2] = min(styled_labs[rid][2], paper_lab[2] - 4.2)
                else:
                    styled_labs[rid][0] = max(styled_labs[rid][0], paper_lab[0] + 6.0)

    # 3. RAG Adjacency Contrast Solver across distinct parts
    adjusted_pairs = _enforce_adjacent_part_contrast(
        region_map, records, styled_labs, min_de=cfg.min_adjacent_delta_e
    )

    color_by_region = {rid: _lab_to_rgb_tuple(lab) for rid, lab in styled_labs.items()}
    unique_swatches = len(set(color_by_region.values()))
    return PaletteAssignment(
        color_by_region=color_by_region,
        neutral_by_region=neutral_by_region,
        metadata={
            "unique_colors": unique_swatches,
            "contrast_adjusted_pairs": adjusted_pairs,
        },
    )


def _enforce_adjacent_part_contrast(
    region_map: np.ndarray,
    records: Mapping[int, RegionRecord],
    labs: dict[int, np.ndarray],
    *,
    min_de: float,
) -> int:
    """Separate touching regions belonging to different semantic parts (e.g. white glove over white sleeve)."""
    pairs_count: dict[tuple[int, int], int] = {}
    for a_arr, b_arr in ((region_map[:, :-1], region_map[:, 1:]), (region_map[:-1, :], region_map[1:, :])):
        diff = (a_arr > 0) & (b_arr > 0) & (a_arr != b_arr)
        if diff.any():
            prs, cnts = np.unique(
                np.stack([np.minimum(a_arr[diff], b_arr[diff]), np.maximum(a_arr[diff], b_arr[diff])], axis=1),
                axis=0,
                return_counts=True,
            )
            for (u, v), c in zip(prs, cnts):
                key = (int(u), int(v))
                pairs_count[key] = pairs_count.get(key, 0) + int(c)

    adjusted = 0
    for (u, v), shared_px in sorted(pairs_count.items(), key=lambda kv: -kv[1]):
        if shared_px < 6 or u not in records or v not in records:
            continue
        ru, rv = records[u], records[v]
        if ru.part_id == rv.part_id:
            continue
        de = float(deltaE_ciede2000(labs[u], labs[v]))
        if de >= min_de:
            continue

        # Never alter the primary blank face plate; adjust the touching non-face or lower-z/smaller region
        if ru.layer_key == "face":
            movable, anchor = v, u
        elif rv.layer_key == "face":
            movable, anchor = u, v
        elif ru.layer_index != rv.layer_index:
            movable, anchor = (u, v) if ru.layer_index < rv.layer_index else (v, u)
        else:
            movable, anchor = (u, v) if ru.area <= rv.area else (v, u)

        anchor_l = labs[anchor][0]
        mov = labs[movable].copy()
        is_white_fabric = mov[0] >= 87.5 and np.hypot(mov[1], mov[2]) < 10.0
        step = max(5.0, min_de - de + 2.0)
        if is_white_fabric:
            # Separate touching white garments with pastel lilac/warm tint rather than gray darkening!
            mov[0] = np.clip(anchor_l - 3.8, 89.5, 95.5)
            mov[1] = np.clip(mov[1] + 2.8, -6.0, 12.0)
            mov[2] = np.clip(mov[2] - 3.6, -10.0, 4.0)
        elif mov[0] <= anchor_l and anchor_l > 22.0:
            mov[0] = max(8.0, anchor_l - step)
        elif anchor_l < 84.0:
            mov[0] = min(95.5, anchor_l + step)
        else:
            mov[0] = max(8.0, anchor_l - step)
        labs[movable] = mov
        adjusted += 1

    return adjusted

"""Stage 5: Screen-Print Shared Material Palette Synthesizer & Discrete-Rung Adjacency Contrast Solver.

Replaces per-region color averaging ("paint-by-numbers / 填涂") with a disciplined graphic
illustration palette of ~8-15 shared swatches organized into material families (`skin`,
`white_textile`, `hair`, and discovered `garment`/`accent` families), each with a cohesive
cel-shading tone ladder (`highlight`, `base`, `shadow`, `deep`).
"""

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
Ladder = dict[str, np.ndarray]  # keys: "highlight", "base", "shadow", "deep"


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


def _make_skin_ladder(face_skin: np.ndarray) -> Ladder:
    base = face_skin.copy().astype(np.float64)
    base[0] = np.clip(base[0], 28.0, 93.8)
    if base[0] >= 55.0:
        # Warm peach-tan anime cel shadow (reused cleanly for neck, receding limbs, inner thighs)
        shadow = np.array([max(20.0, base[0] - 11.2), base[1] + 3.4, base[2] + 6.2], dtype=np.float64)
        deep = np.array([max(15.0, shadow[0] - 8.5), shadow[1] + 2.0, shadow[2] + 3.5], dtype=np.float64)
        hi = np.array([min(96.5, base[0] + 4.5), base[1] * 0.9, base[2] * 0.9], dtype=np.float64)
    else:
        shadow = np.array([max(14.0, base[0] - 8.8), base[1] + 1.2, base[2] + 1.8], dtype=np.float64)
        deep = np.array([max(9.0, shadow[0] - 7.0), shadow[1] * 0.9, shadow[2] * 0.9], dtype=np.float64)
        hi = np.array([min(65.0, base[0] + 7.0), base[1] * 1.04, base[2] * 1.04], dtype=np.float64)
    return {"highlight": hi, "base": base, "shadow": shadow, "deep": deep}


def _make_white_ladder(paper_lab: np.ndarray) -> Ladder:
    # Crisp luminous cool off-white (#F3F2F7) + soft pastel lavender shadow (#E9E3F0) matching anime paper-cut posters
    if paper_lab[0] > 85.0:
        base = np.array([95.5, 0.5, -1.8], dtype=np.float64)
        shadow = np.array([91.2, 2.4, -3.6], dtype=np.float64)
        deep = np.array([85.8, 4.4, -6.2], dtype=np.float64)
        hi = np.array([97.0, 0.2, -1.0], dtype=np.float64)
    else:
        base = np.array([95.8, 0.2, -0.8], dtype=np.float64)
        shadow = np.array([90.5, 2.0, -3.2], dtype=np.float64)
        deep = np.array([84.8, 3.6, -5.2], dtype=np.float64)
        hi = np.array([97.5, 0.0, -0.4], dtype=np.float64)
    return {"highlight": hi, "base": base, "shadow": shadow, "deep": deep}


def _make_material_ladder(base_lab: np.ndarray, *, chroma_boost: float, is_hair: bool = False) -> Ladder:
    base = base_lab.copy().astype(np.float64)
    chroma = float(np.hypot(base[1], base[2]))
    if chroma >= 7.5:
        scale = min(88.0 / chroma, chroma_boost)
        base[1] *= scale
        base[2] *= scale

    l_val = float(base[0])
    # Warm yellows/golds shift warmer in shadow; pinks/blues/purples shift slightly cooler/richer
    is_warm_yellow = base[2] > 10.0 and base[1] < 10.0
    if l_val < 36.0:
        # Deep darks (black/charcoal hair, navy uniforms): rich dark anchor, never greying out!
        base[0] = np.clip(l_val, 14.0, 35.0)
        shadow = np.array([max(8.5, base[0] - 6.8), base[1] * 0.92, base[2] * 0.92 - 1.2], dtype=np.float64)
        deep = np.array([max(6.5, shadow[0] - 4.5), shadow[1] * 0.85, shadow[2] * 0.85], dtype=np.float64)
        hi = np.array([min(40.0 if is_hair else 44.0, base[0] + 7.5), base[1] * 1.05, base[2] * 1.05], dtype=np.float64)
    elif is_warm_yellow:
        shadow = np.array([max(22.0, l_val - 10.2), base[1] + 4.0, base[2] + 4.5], dtype=np.float64)
        deep = np.array([max(16.0, shadow[0] - 8.5), shadow[1] + 2.5, shadow[2] + 2.5], dtype=np.float64)
        hi = np.array([min(96.8, l_val + 7.5), base[1] * 0.88, base[2] * 0.92], dtype=np.float64)
    else:
        shadow = np.array([max(12.0, l_val - 10.8), base[1] * 1.06 + 1.8, base[2] * 1.02 - 2.6], dtype=np.float64)
        deep = np.array([max(8.5, shadow[0] - 8.5), shadow[1] * 1.04 + 1.0, shadow[2] - 2.0], dtype=np.float64)
        hi = np.array([min(96.2, l_val + 8.8), base[1] * 0.92, base[2] * 0.94], dtype=np.float64)
    return {"highlight": hi, "base": base, "shadow": shadow, "deep": deep}


def _compute_region_adjacency(region_map: np.ndarray) -> dict[int, dict[int, int]]:
    adj: dict[int, dict[int, int]] = {}
    for a_arr, b_arr in ((region_map[:, :-1], region_map[:, 1:]), (region_map[:-1, :], region_map[1:, :])):
        diff = (a_arr > 0) & (b_arr > 0) & (a_arr != b_arr)
        if diff.any():
            prs, cnts = np.unique(
                np.stack([np.minimum(a_arr[diff], b_arr[diff]), np.maximum(a_arr[diff], b_arr[diff])], axis=1),
                axis=0,
                return_counts=True,
            )
            for (u, v), c in zip(prs.tolist(), cnts.tolist()):
                adj.setdefault(u, {})[v] = adj.get(u, {}).get(v, 0) + c
                adj.setdefault(v, {})[u] = adj.get(v, {}).get(u, 0) + c
    return adj


def assign_graphic_palette(
    prep: PreprocessedInput,
    sem: SemanticParse,
    region_map: np.ndarray,
    records: Mapping[int, RegionRecord],
    cfg: RenderConfig,
) -> PaletteAssignment:
    """Synthesize a tight screen-print material palette (~8-15 shared swatches) with discrete cel ladders."""
    ink_free_lab = rgb2lab(prep.ink_free_rgb)
    raw_rgb_lab = rgb2lab(prep.rgb)
    paper_lab = rgb2lab(np.asarray(cfg.background_rgb, dtype=np.uint8).reshape(1, 1, 3))[0, 0]

    # 1. Sample clean ink-free core Lab per region
    raw_labs: dict[int, np.ndarray] = {}
    for rid, rec in records.items():
        mask = region_map == rid
        if not mask.any():
            raw_labs[rid] = np.array([70.0, 0.0, 0.0], dtype=np.float64)
            continue
        if rec.layer_key == "accessories":
            acc_valid = mask & ~prep.ink_mask
            if acc_valid.sum() < 6:
                acc_valid = mask
            samples = raw_rgb_lab[acc_valid]
            vivid = samples[np.hypot(samples[:, 1], samples[:, 2]) >= 22.0]
            if len(vivid) >= max(6, int(0.14 * len(samples))):
                samples = vivid
        elif rec.layer_key in ("front_hair", "back_hair"):
            # Sample hair from original RGB (not ink_free_rgb!) so thin dark hair strands/pigtails
            # are never bleached by lineart inpainting; exclude stray near-white paper halos if present.
            core = ndimage.binary_erosion(mask, iterations=1)
            if core.sum() < 12:
                core = mask
            samples = raw_rgb_lab[core]
            non_paper = samples[samples[:, 0] < 95.5]
            if len(non_paper) >= max(10, int(0.25 * len(samples))):
                samples = non_paper
        else:
            core = ndimage.binary_erosion(mask, iterations=2) & ~prep.ink_mask
            if core.sum() < 12:
                core = mask & ~prep.ink_mask
            if core.sum() < 4:
                core = mask
            samples = ink_free_lab[core]

        if len(samples) >= 20:
            lo, hi = np.quantile(samples[:, 0], [0.15, 0.85])
            trimmed = samples[(samples[:, 0] >= lo) & (samples[:, 0] <= hi)]
            med = np.median(trimmed if len(trimmed) >= 6 else samples, axis=0)
        else:
            med = np.median(samples, axis=0)
        raw_labs[rid] = med.astype(np.float64)

    adj = _compute_region_adjacency(region_map)

    # 2. Construct Canonical Material Families & Ladders
    ladders: dict[str, Ladder] = {}
    ladders["skin"] = _make_skin_ladder(sem.face_skin_lab)
    ladders["white"] = _make_white_ladder(paper_lab)

    region_family: dict[int, str] = {}
    region_rung: dict[int, str] = {}

    skin_base = ladders["skin"]["base"]

    # 2a. Assign Face, Skin Limbs, and White Textiles
    hair_rids: list[int] = []
    garment_rids: list[int] = []
    accent_rids: list[int] = []

    for rid, rec in sorted(records.items(), key=lambda kv: -kv[1].area):
        lab = raw_labs[rid]
        chroma = float(np.hypot(lab[1], lab[2]))

        if rec.layer_key == "face":
            region_family[rid] = "skin"
            region_rung[rid] = "base"
            continue

        if rec.layer_key == "limbs_skin":
            if float(deltaE_ciede2000(lab, skin_base)) < 25.0:
                region_family[rid] = "skin"
                if rec.role == "shadow" or lab[0] < skin_base[0] - 7.5:
                    region_rung[rid] = "shadow"
                else:
                    region_rung[rid] = "base"
                continue
            # Gloved hands (white/colored gloves in limbs_skin)
            if lab[0] >= 84.5 and chroma < 11.5:
                region_family[rid] = "white"
                region_rung[rid] = "shadow" if rec.role == "shadow" else "base"
                continue
            garment_rids.append(rid)
            continue

        if rec.layer_key in ("front_hair", "back_hair"):
            if lab[0] >= 88.5 and chroma < 8.5:
                region_family[rid] = "white"
                region_rung[rid] = "shadow" if rec.layer_key == "back_hair" or rec.role == "shadow" else "base"
            else:
                hair_rids.append(rid)
            continue

        if rec.layer_key == "accessories":
            if lab[0] >= 87.0 and chroma < 9.5:
                region_family[rid] = "white"
                region_rung[rid] = "base"
            else:
                accent_rids.append(rid)
            continue

        # White textiles across torso, skirt, sleeves, stockings
        if lab[0] >= 84.5 and chroma < 11.2:
            region_family[rid] = "white"
            if rec.role == "shadow" or lab[0] < 89.0:
                region_rung[rid] = "shadow"
            else:
                region_rung[rid] = "base"
            continue

        garment_rids.append(rid)

    # 2b. Cavity Shadow Harmonization:
    # Detect enclosed muddy under-skirt / inter-leg shadow quads (e.g. ambient occlusion between legs)
    # and snap them to skin_shadow or enclosing garment shadow instead of inventing an alien brown color!
    harmonized_cavity: set[int] = set()
    for rid in list(garment_rids):
        rec = records[rid]
        lab = raw_labs[rid]
        if rec.area > int(prep.foreground.sum() * 0.08):
            continue
        nbrs = adj.get(rid, {})
        if not nbrs:
            continue
        total_border = max(1, sum(nbrs.values()))
        bright_skin_border = sum(
            c for nb, c in nbrs.items()
            if nb in records and (records[nb].layer_key in ("limbs_skin", "legwear_footwear") or region_family.get(nb) == "white")
        )
        # Enclosed between legs/white stockings/skirt with warm-brownish shadow hue
        ab_dist_skin = float(np.hypot(lab[1] - skin_base[1], lab[2] - skin_base[2]))
        if bright_skin_border / total_border >= 0.65 and lab[0] < skin_base[0] - 8.0 and ab_dist_skin < 24.0 and lab[1] > 2.0 and lab[2] > 5.0:
            region_family[rid] = "skin"
            region_rung[rid] = "shadow"
            harmonized_cavity.add(rid)
    garment_rids = [r for r in garment_rids if r not in harmonized_cavity]

    # 2c. Hair Family Discovery (1 dominant hair family, or 2 ONLY for genuine chromatic multi-tone hair)
    if hair_rids:
        hair_clusters: list[list[int]] = []
        hair_centers: list[np.ndarray] = []
        # Prefer lit front_hair regions as cluster anchors
        sorted_hair = sorted(
            hair_rids,
            key=lambda r: (records[r].layer_key != "front_hair", records[r].role == "shadow", -records[r].area),
        )
        for rid in sorted_hair:
            lab = raw_labs[rid]
            best_c = -1
            best_dist = 1e9
            for idx, ctr in enumerate(hair_centers):
                ab_d = float(np.hypot(lab[1] - ctr[1], lab[2] - ctr[2]))
                de = float(deltaE_ciede2000(lab, ctr))
                if ab_d < 22.0 and de < 28.0 and de < best_dist:
                    best_dist = de
                    best_c = idx
            if best_c >= 0 or len(hair_clusters) >= 2:
                target_c = best_c if best_c >= 0 else int(np.argmin([float(deltaE_ciede2000(lab, c)) for c in hair_centers]))
                hair_clusters[target_c].append(rid)
            else:
                hair_clusters.append([rid])
                hair_centers.append(lab.copy())

        for c_idx, members in enumerate(hair_clusters):
            fkey = f"hair_{c_idx}"
            # Anchor canonical hair base on largest front/base member
            front_cands = [r for r in members if records[r].layer_key == "front_hair" and records[r].role != "shadow"] or members
            anchor_r = max(front_cands, key=lambda r: records[r].area)
            ladders[fkey] = _make_material_ladder(raw_labs[anchor_r], chroma_boost=cfg.chroma_boost, is_hair=True)
            base_l = float(ladders[fkey]["base"][0])
            for rid in members:
                rec = records[rid]
                lab = raw_labs[rid]
                region_family[rid] = fkey
                if rec.layer_key == "back_hair" or rec.role == "shadow" or lab[0] < base_l - 6.5:
                    region_rung[rid] = "shadow"
                elif rec.role == "highlight" and lab[0] > base_l + 6.0 and base_l >= 38.0:
                    region_rung[rid] = "highlight"
                else:
                    region_rung[rid] = "base"

    # 2d. Garment & Accent Material Families via Area-Weighted Greedy Lab Medoids
    merge_de_garment = 17.5 if cfg.preset == "puzzle" else (12.5 if cfg.preset == "detailed" else 14.2)
    max_garment_fams = 4 if cfg.preset == "puzzle" else (8 if cfg.preset == "detailed" else 6)

    garment_clusters: list[list[int]] = []
    garment_centers: list[np.ndarray] = []

    for rid in sorted(garment_rids, key=lambda r: -records[r].area):
        lab = raw_labs[rid]
        c_lab = float(np.hypot(lab[1], lab[2]))
        best_c = -1
        best_de = 1e9
        for idx, ctr in enumerate(garment_centers):
            c_ctr = float(np.hypot(ctr[1], ctr[2]))
            # Never merge a near-neutral cloth shadow into a distinctly chromatic garment/prop (e.g. mint tail)
            if (c_lab < 9.5 and c_ctr >= 14.5) or (c_ctr < 9.5 and c_lab >= 14.5):
                continue
            de = float(deltaE_ciede2000(lab, ctr))
            if de <= merge_de_garment and de < best_de:
                best_de = de
                best_c = idx
        if best_c >= 0:
            garment_clusters[best_c].append(rid)
        elif len(garment_clusters) < max_garment_fams:
            garment_clusters.append([rid])
            garment_centers.append(lab.copy())
        else:
            nearest = int(np.argmin([float(deltaE_ciede2000(lab, c)) for c in garment_centers]))
            garment_clusters[nearest].append(rid)

    for c_idx, members in enumerate(garment_clusters):
        fkey = f"garment_{c_idx}"
        base_cands = [r for r in members if records[r].role == "base"] or members
        anchor_r = max(base_cands, key=lambda r: records[r].area)
        ladders[fkey] = _make_material_ladder(raw_labs[anchor_r], chroma_boost=cfg.chroma_boost, is_hair=False)
        base_l = float(ladders[fkey]["base"][0])
        for rid in members:
            rec = records[rid]
            lab = raw_labs[rid]
            region_family[rid] = fkey
            if rec.role == "shadow" or lab[0] < base_l - 6.5:
                region_rung[rid] = "shadow"
            elif rec.role == "highlight" and lab[0] > base_l + 6.5:
                region_rung[rid] = "highlight"
            else:
                region_rung[rid] = "base"

    # 2e. Iconic Accent Families (preserve crisp signature colors of bows, glasses, ties, props)
    accent_clusters: list[list[int]] = []
    accent_centers: list[np.ndarray] = []
    max_accent_fams = 3 if cfg.preset == "puzzle" else 4
    for rid in sorted(accent_rids, key=lambda r: -records[r].area):
        lab = raw_labs[rid]
        # Reuse an existing garment/hair family if color is virtually identical (ΔE00 <= 9.5)
        matched_existing: str | None = None
        best_e_de = 9.5
        for fkey, lad in ladders.items():
            if fkey in ("skin", "white"):
                continue
            de = float(deltaE_ciede2000(lab, lad["base"]))
            if de < best_e_de:
                best_e_de = de
                matched_existing = fkey
        if matched_existing is not None:
            region_family[rid] = matched_existing
            region_rung[rid] = "shadow" if records[rid].role == "shadow" else "base"
            continue

        best_c = -1
        best_de = 11.5
        for idx, ctr in enumerate(accent_centers):
            de = float(deltaE_ciede2000(lab, ctr))
            if de < best_de:
                best_de = de
                best_c = idx
        if best_c >= 0:
            accent_clusters[best_c].append(rid)
        elif len(accent_clusters) < max_accent_fams:
            accent_clusters.append([rid])
            accent_centers.append(lab.copy())
        else:
            nearest = int(np.argmin([float(deltaE_ciede2000(lab, c)) for c in accent_centers]))
            accent_clusters[nearest].append(rid)

    for c_idx, members in enumerate(accent_clusters):
        fkey = f"accent_{c_idx}"
        anchor_r = max(members, key=lambda r: records[r].area)
        ladders[fkey] = _make_material_ladder(raw_labs[anchor_r], chroma_boost=cfg.chroma_boost * 1.05, is_hair=False)
        for rid in members:
            region_family[rid] = fkey
            region_rung[rid] = "shadow" if records[rid].role == "shadow" else "base"

    # 3. Discrete-Rung Adjacency Contrast Solver (uses ONLY existing family rungs — zero muddy intermediates!)
    adjusted_pairs = _enforce_discrete_adjacent_contrast(
        adj, records, ladders, region_family, region_rung, min_de=cfg.min_adjacent_delta_e
    )

    # 4. Exterior contrast check against paper background (step white/very-light edge pieces cleanly if needed)
    if not cfg.transparent_background and paper_lab[0] > 85.0:
        ext_ring = ndimage.binary_dilation(region_map == 0, iterations=2)
        for rid, rec in records.items():
            if rec.layer_key == "face":
                continue
            cur_lab = ladders[region_family[rid]][region_rung[rid]]
            if int(np.count_nonzero((region_map == rid) & ext_ring)) >= 8:
                if float(deltaE_ciede2000(cur_lab, paper_lab)) < 4.2 and region_rung[rid] in ("highlight", "base"):
                    region_rung[rid] = "shadow" if region_family[rid] == "white" and float(deltaE_ciede2000(ladders["white"]["base"], paper_lab)) < 4.2 else region_rung[rid]

    # 5. Materialize final RGB & Neutral Proof tables
    color_by_region: dict[int, RGB] = {}
    neutral_by_region: dict[int, RGB] = {}
    for rid, rec in records.items():
        fkey = region_family[rid]
        rung = region_rung[rid]
        color_by_region[rid] = _lab_to_rgb_tuple(ladders[fkey][rung])

        spec = LAYER_BY_KEY[rec.layer_key]
        nl = spec.neutral_luma
        if rung == "shadow":
            nl -= 20
        elif rung == "deep":
            nl -= 34
        elif rung == "highlight":
            nl += 16
        elif rec.role == "accent":
            nl -= 24
        nl = int(np.clip(nl, 38, 238))
        neutral_by_region[rid] = (nl, nl, nl)

    unique_swatches = len(set(color_by_region.values()))
    return PaletteAssignment(
        color_by_region=color_by_region,
        neutral_by_region=neutral_by_region,
        metadata={
            "unique_colors": unique_swatches,
            "material_families": len(ladders),
            "contrast_adjusted_pairs": adjusted_pairs,
            "cavity_harmonized": len(harmonized_cavity),
        },
    )


def _enforce_discrete_adjacent_contrast(
    adj: Mapping[int, Mapping[int, int]],
    records: Mapping[int, RegionRecord],
    ladders: Mapping[str, Ladder],
    region_family: dict[int, str],
    region_rung: dict[int, str],
    *,
    min_de: float,
) -> int:
    """Separate touching regions from distinct semantic parts by stepping along discrete family ladder rungs."""
    pairs_count: dict[tuple[int, int], int] = {}
    for u, nbrs in adj.items():
        for v, c in nbrs.items():
            if u < v:
                pairs_count[(u, v)] = c

    rung_order = ("base", "shadow", "deep", "highlight")
    adjusted = 0

    for (u, v), shared_px in sorted(pairs_count.items(), key=lambda kv: -kv[1]):
        if shared_px < 6 or u not in records or v not in records:
            continue
        ru, rv = records[u], records[v]
        if ru.part_id == rv.part_id:
            continue

        lab_u = ladders[region_family[u]][region_rung[u]]
        lab_v = ladders[region_family[v]][region_rung[v]]
        if float(deltaE_ciede2000(lab_u, lab_v)) >= min_de:
            continue

        # Never alter the primary blank face plate; step the lower-z or smaller touching region
        if ru.layer_key == "face":
            movable, anchor = v, u
        elif rv.layer_key == "face":
            movable, anchor = u, v
        elif ru.layer_index != rv.layer_index:
            movable, anchor = (u, v) if ru.layer_index < rv.layer_index else (v, u)
        else:
            movable, anchor = (u, v) if ru.area <= rv.area else (v, u)

        anchor_lab = ladders[region_family[anchor]][region_rung[anchor]]
        mov_lad = ladders[region_family[movable]]
        cur_rung = region_rung[movable]

        # Pick the closest alternative rung on the movable region's OWN family ladder that clears min_de
        best_rung = cur_rung
        best_de = float(deltaE_ciede2000(mov_lad[cur_rung], anchor_lab))
        preferred = ("shadow", "deep", "base", "highlight") if cur_rung == "base" else ("base", "deep", "shadow", "highlight")
        for cand_rung in preferred:
            if cand_rung == cur_rung:
                continue
            cand_de = float(deltaE_ciede2000(mov_lad[cand_rung], anchor_lab))
            if cand_de >= min_de:
                best_rung = cand_rung
                best_de = cand_de
                break
            if cand_de > best_de:
                best_de = cand_de
                best_rung = cand_rung

        if best_rung != cur_rung:
            region_rung[movable] = best_rung
            adjusted += 1

    return adjusted

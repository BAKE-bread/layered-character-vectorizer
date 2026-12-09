"""Stage 3: Part-aware planar facet design, ink-contour basin preservation, and region budgeting.

Key computational illustration mechanisms:
1. Face plate stays 1 unified faceless shape.
2. Bare skin limbs/chest stay clean unified graphic skin (no blotchy multi-cluster camouflage).
3. Inside garments/hair/legwear, substantial ink-enclosed basins (e.g. white stockings in front of
   a white petticoat, white gloves over white sleeves) are preserved via marker-controlled watershed
   while thin lace scallops and repetitive shirt button patterns (interior thickness < threshold)
   receive no markers and dissolve cleanly into their parent part.
4. Large uniform masses receive crisp straight-chord illumination or structural fold cuts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.segmentation import watershed

from lcvg.config import LAYER_KEY_BY_INDEX, RenderConfig
from lcvg.preprocess import PreprocessedInput
from lcvg.semantics import SemanticParse


@dataclass(frozen=True, slots=True)
class RegionRecord:
    region_id: int
    part_id: int
    layer_index: int
    layer_key: str
    role: str  # "base" | "shadow" | "highlight" | "accent"
    area: int
    protect_fine: bool
    ink_enclosed: bool = False


@dataclass(frozen=True, slots=True)
class FacetPlan:
    region_map: np.ndarray  # (H, W) int32, 0 = background, 1..N = contiguous regions
    records: dict[int, RegionRecord]
    metadata: dict[str, Any]


def _largest_cc_if_clean(parent: np.ndarray, child: np.ndarray) -> np.ndarray | None:
    cc, n = ndimage.label(child, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return None
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    main = cc == int(np.argmax(sizes))
    rem = parent & ~main
    rcc, rn = ndimage.label(rem, structure=np.ones((3, 3), dtype=np.uint8))
    if rn == 0:
        return None
    rsizes = np.bincount(rcc.ravel())
    rsizes[0] = 0
    if (rsizes.sum() - rsizes.max()) > 0.06 * parent.sum():
        return None
    return main


def _straight_halfplane_split(
    mask: np.ndarray,
    luma: np.ndarray,
    *,
    min_child_ratio: float = 0.16,
    max_child_ratio: float = 0.46,
    min_luma_span: float = 7.5,
    min_iou: float = 0.46,
    allow_flare_fallback: bool = True,
) -> tuple[np.ndarray | None, str]:
    ys, xs = np.nonzero(mask)
    n_px = len(xs)
    if n_px < 120:
        return None, "too_small"

    pts = np.column_stack([xs, ys]).astype(np.float64)
    vals = luma[ys, xs]
    q20, q80 = np.quantile(vals, [0.20, 0.80])

    if (q80 - q20) >= min_luma_span:
        target = vals <= np.quantile(vals, 0.34)
        best_iou = -1.0
        best_sel: np.ndarray | None = None
        for theta in np.linspace(0.0, np.pi, 36, endpoint=False):
            for sign in (1.0, -1.0):
                normal = sign * np.array([np.cos(theta), np.sin(theta)])
                proj = pts @ normal
                for frac in (0.22, 0.30, 0.38):
                    thr = np.quantile(proj, frac)
                    chosen = proj <= thr
                    inter = int(np.count_nonzero(chosen & target))
                    union = int(np.count_nonzero(chosen | target))
                    iou = inter / max(1, union)
                    if iou > best_iou:
                        best_iou = iou
                        best_sel = chosen
        if best_sel is not None and best_iou >= min_iou:
            sub = np.zeros_like(mask)
            sub[ys[best_sel], xs[best_sel]] = True
            sub = _largest_cc_if_clean(mask, sub)
            if sub is not None and min_child_ratio <= (sub.sum() / n_px) <= max_child_ratio:
                return sub, "illumination_plane"

    if not allow_flare_fallback:
        return None, "no_clean_cut"

    center = pts.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov((pts - center).T))
    along = (pts - center) @ eigvecs[:, 1]
    across = (pts - center) @ eigvecs[:, 0]
    lo, hi = np.quantile(along, [0.12, 0.88])
    ends = [along <= lo, along >= hi]
    widths = [float(np.ptp(across[e])) if e.any() else 0.0 for e in ends]
    if max(widths) >= 8.0:
        narrow_idx = int(np.argmin(widths))
        root_pts = pts[ends[narrow_idx]]
        broad_pts = pts[ends[1 - narrow_idx]]
        if len(root_pts) >= 4 and len(broad_pts) >= 4:
            anchor = np.median(root_pts, axis=0)
            broad_across = (broad_pts - center) @ eigvecs[:, 0]
            for q in (0.76, 0.24):
                target_pt = broad_pts[int(np.argmin(np.abs(broad_across - np.quantile(broad_across, q))))]
                dvec = target_pt - anchor
                if np.hypot(dvec[0], dvec[1]) < 8.0:
                    continue
                cross = (pts[:, 0] - anchor[0]) * dvec[1] - (pts[:, 1] - anchor[1]) * dvec[0]
                sel = cross > 0
                if sel.mean() > 0.5:
                    sel = ~sel
                sub = np.zeros_like(mask)
                sub[ys[sel], xs[sel]] = True
                sub = _largest_cc_if_clean(mask, sub)
                if sub is not None and min_child_ratio <= (sub.sum() / n_px) <= max_child_ratio:
                    return sub, "structural_flare_plane"

    return None, "no_clean_cut"


def _radial_skirt_pleats(
    mask: np.ndarray,
    luma: np.ndarray,
    *,
    num_sectors: int = 3,
) -> list[tuple[np.ndarray, str]] | None:
    """Cut a flaring skirt/dress hem into crisp radiating origami fan planes anchored at the waist apex."""
    ys, xs = np.nonzero(mask)
    n_px = len(xs)
    if n_px < 400 or num_sectors < 2:
        return None
    y_min, y_max = int(ys.min()), int(ys.max())
    h_box = max(1, y_max - y_min + 1)
    top_band = ys <= y_min + int(0.24 * h_box)
    bot_band = ys >= y_max - int(0.26 * h_box)
    if top_band.sum() < 15 or bot_band.sum() < 25:
        return None
    w_top = float(np.ptp(xs[top_band]))
    w_bot = float(np.ptp(xs[bot_band]))
    # Only apply radial pleats to genuinely flaring skirt/dress silhouettes
    if w_bot < max(16.0, 1.24 * max(1.0, w_top)):
        return None

    apex_x = float(np.median(xs[top_band]))
    apex_y = float(y_min) - 0.42 * float(h_box)
    angles = np.arctan2(xs.astype(np.float64) - apex_x, ys.astype(np.float64) - apex_y)

    # Quantile-based equal-mass base cut angles, gently snapped to nearby luminance gradient/trough peaks
    cut_qs = [float(i) / float(num_sectors) for i in range(1, num_sectors)]
    cuts: list[float] = []
    for q in cut_qs:
        base_a = float(np.quantile(angles, q))
        span = 0.08 * float(np.quantile(angles, 0.94) - np.quantile(angles, 0.06))
        best_a = base_a
        best_score = -1.0
        for cand in np.linspace(base_a - span, base_a + span, 9):
            left_m = (angles >= cand - span) & (angles < cand)
            right_m = (angles >= cand) & (angles <= cand + span)
            if left_m.sum() >= 15 and right_m.sum() >= 15:
                diff = abs(float(np.median(luma[ys[left_m], xs[left_m]])) - float(np.median(luma[ys[right_m], xs[right_m]])))
                if diff > best_score:
                    best_score = diff
                    best_a = float(cand)
        cuts.append(best_a)

    bounds = [-1e9] + sorted(cuts) + [1e9]
    sectors: list[np.ndarray] = []
    sector_lumas: list[float] = []
    for i in range(len(bounds) - 1):
        sel = (angles >= bounds[i]) & (angles < bounds[i + 1])
        if sel.sum() < max(40, int(0.08 * n_px)):
            return None
        sm = np.zeros_like(mask)
        sm[ys[sel], xs[sel]] = True
        sectors.append(sm)
        sector_lumas.append(float(np.median(luma[ys[sel], xs[sel]])))

    # Alternate base/shadow (with optional highlight in 4-sector detailed mode) anchored to actual luma order
    order = np.argsort(sector_lumas)
    roles = ["base"] * len(sectors)
    # Assign shadow to darker sectors while ensuring adjacent sectors alternate cleanly
    if len(sectors) == 3:
        darkest = int(order[0])
        if darkest == 1:
            roles = ["base", "shadow", "base"]
        else:
            roles = ["shadow", "base", "shadow"]
    else:
        for i in range(len(sectors)):
            roles[i] = "shadow" if (i % 2 == 1) else "base"
        brightest = int(order[-1])
        if sector_lumas[brightest] - float(np.median(sector_lumas)) >= 5.0:
            roles[brightest] = "highlight"
    return list(zip(sectors, roles))


def _point_seg_dist(xx: np.ndarray, yy: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    denom = max(1e-6, dx * dx + dy * dy)
    t = np.clip(((xx - a[0]) * dx + (yy - a[1]) * dy) / denom, 0.0, 1.0)
    return np.hypot(xx - (a[0] + t * dx), yy - (a[1] + t * dy))


def _pose_sleeve_cut_on_coat(mask: np.ndarray, pose: np.ndarray | None) -> np.ndarray | None:
    if pose is None or mask.sum() < 450:
        return None
    h, w = mask.shape
    best_sleeve: np.ndarray | None = None
    best_score = 0
    for s_idx, e_idx, w_idx in ((5, 7, 9), (6, 8, 10)):
        chain = pose[[s_idx, e_idx, w_idx]]
        if np.min(chain[:, 2]) < 0.30:
            continue
        pts = chain[:, :2]
        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        arm_len = float(seg_lens.sum())
        if arm_len < 24.0 or seg_lens.min() < 0.16 * arm_len:
            continue
        ex, ey = int(round(pts[1, 0])), int(round(pts[1, 1]))
        if not (0 <= ex < w and 0 <= ey < h and mask[ey, ex]):
            continue
        if abs(pts[2, 0] - pts[0, 0]) < 0.25 * arm_len:
            continue
        yy, xx = np.indices((h, w))
        d1 = _point_seg_dist(xx, yy, pts[0], pts[1])
        d2 = _point_seg_dist(xx, yy, pts[1], pts[2])
        half_w = max(5.0, 0.145 * arm_len)
        band = mask & (np.minimum(d1, d2) <= half_w)
        band = _largest_cc_if_clean(mask, band)
        if band is not None and 0.08 * mask.sum() <= band.sum() <= 0.42 * mask.sum():
            if int(band.sum()) > best_score:
                best_score = int(band.sum())
                best_sleeve = band
    return best_sleeve


def _extract_ink_enclosed_basins(
    mask: np.ndarray,
    ink_mask: np.ndarray,
    subject_area: int,
    preset: str,
    raw_lab: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Split a large garment/limb part along closed ink & colored-lineart seams into substantial
    anatomical shapes (e.g. white stockings in front of white skirt, overlapping forearm over knees),
    while ignoring narrow lace frills and tiny ornament cells!
    """
    if preset == "puzzle" or mask.sum() < max(600, int(subject_area * 0.025)):
        return [mask]

    barrier = ink_mask
    if raw_lab is not None:
        # Thin 1-2px colored anime lineart ridge strictly as a watershed barrier (never alters colors!)
        l_ch = raw_lab[:, :, 0].astype(np.float32)
        closed_l = ndimage.grey_closing(l_ch, size=(5, 5))
        thin_ridge = mask & ((closed_l - l_ch) >= 5.8) & (l_ch < 88.0)
        barrier = ink_mask | thin_ridge

    # Interior free of ink/seam lines; bridge 1px gaps via 2x2 closing
    closed_ink = ndimage.binary_closing(barrier, structure=np.ones((2, 2), dtype=bool))
    open_space = mask & ~closed_ink
    edt = ndimage.distance_transform_edt(open_space)

    min_thickness = 3.8 if preset == "detailed" else 4.6
    min_basin_area = max(110, int(round(subject_area * (0.0038 if preset == "detailed" else 0.0055))))

    cc, count = ndimage.label(open_space, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return [mask]

    markers = np.zeros(mask.shape, dtype=np.int32)
    next_m = 1
    for cid in range(1, count + 1):
        comp = cc == cid
        if int(comp.sum()) < min_basin_area:
            continue
        if float(edt[comp].max()) < min_thickness:
            continue
        # Erode slightly to give clean interior marker seed
        seed = comp & (edt >= 1.8)
        if seed.sum() >= 20:
            markers[seed] = next_m
            next_m += 1

    if next_m <= 2:
        return [mask]
    # Allow up to 24 independent ink-enclosed garment panels (one-piece dresses often span
    # bodice, sleeves, overskirt, petticoat, collar, and gloves simultaneously) so markers never starve!
    if next_m > 25:
        sizes = [(m_id, int((markers == m_id).sum())) for m_id in range(1, next_m)]
        sizes.sort(key=lambda kv: -kv[1])
        keep_ids = {m_id for m_id, _ in sizes[:24]}
        remapped = np.zeros_like(markers)
        idx = 1
        for m_id in range(1, next_m):
            if m_id in keep_ids:
                remapped[markers == m_id] = idx
                idx += 1
        markers = remapped
        next_m = idx

    # Elevation = high on ink lines, negative interior distance elsewhere
    elevation = -edt + closed_ink.astype(np.float64) * 12.0
    ws = watershed(elevation, markers=markers, mask=mask)
    basins = [ws == m_id for m_id in range(1, next_m) if (ws == m_id).sum() >= min_basin_area // 2]
    return basins if len(basins) >= 2 else [mask]


def _partition_part_materials(
    mask: np.ndarray,
    smooth_lab: np.ndarray,
    max_tones: int,
    min_area: int,
    *,
    min_split_de: float = 14.5,
    require_chroma_shift: float = 0.0,
    major_materials_only: bool = False,
) -> list[np.ndarray]:
    total = int(mask.sum())
    if max_tones <= 1 or total < min_area * 3:
        return [mask]

    core = ndimage.binary_erosion(mask, iterations=2)
    if core.sum() < 24:
        core = mask
    samples = smooth_lab[core][::2]
    if len(samples) < 20:
        return [mask]

    centers = [np.median(samples, axis=0)]
    for _ in range(max_tones - 1):
        dists = np.linalg.norm(samples[:, None, :] - np.asarray(centers)[None, :, :], axis=2)
        assign = dists.argmin(axis=1)
        best_split = None
        for idx in range(len(centers)):
            sub = samples[assign == idx]
            if len(sub) < max(24, int(len(samples) * 0.16)):
                continue
            _, vecs = np.linalg.eigh(np.cov(sub.T))
            proj = sub @ vecs[:, -1]
            lo, hi = np.quantile(proj, [0.22, 0.78])
            c_a = np.median(sub[proj <= lo], axis=0)
            c_b = np.median(sub[proj >= hi], axis=0)
            de = float(deltaE_ciede2000(c_a, c_b))
            ab_diff = float(np.hypot(c_a[1] - c_b[1], c_a[2] - c_b[2]))
            if major_materials_only and abs(c_a[0] - c_b[0]) < 2 * min_split_de:
                chromatic_de = float(deltaE_ciede2000([50.0, *c_a[1:]], [50.0, *c_b[1:]]))
                if chromatic_de < min_split_de:
                    continue
            if de >= min_split_de and ab_diff >= require_chroma_shift:
                score = de * np.sqrt(len(sub))
                if best_split is None or score > best_split[0]:
                    best_split = (score, idx, c_a, c_b)
        if best_split is None:
            break
        _, replace_idx, c_a, c_b = best_split
        centers[replace_idx] = c_a
        centers.append(c_b)
        for _ in range(3):
            assign = np.linalg.norm(samples[:, None, :] - np.asarray(centers)[None, :, :], axis=2).argmin(axis=1)
            centers = [
                np.median(samples[assign == k], axis=0) if (assign == k).any() else centers[k]
                for k in range(len(centers))
            ]

    if len(centers) <= 1:
        return [mask]

    centers_arr = np.asarray(centers, dtype=np.float64)
    pixel_ids = np.zeros(mask.shape, dtype=np.int32)
    pixel_ids[mask] = np.linalg.norm(smooth_lab[mask, None, :] - centers_arr[None, :, :], axis=2).argmin(axis=1) + 1

    kept_masks: list[np.ndarray] = []
    occupied = np.zeros_like(mask)
    sub_floor = max(min_area, int(round(total * 0.045)))
    for cid in range(1, len(centers) + 1):
        raw_c = mask & (pixel_ids == cid)
        # Stronger 5x5 closing+opening smooths organic pixel blotches into crisp graphic blocks
        opened = ndimage.binary_opening(
            ndimage.binary_closing(raw_c, structure=np.ones((3, 3), dtype=bool)),
            structure=np.ones((5, 5), dtype=bool),
        ) & mask
        cc, count = ndimage.label(opened, structure=np.ones((3, 3), dtype=np.uint8))
        if count == 0:
            continue
        sizes = np.bincount(cc.ravel())
        valid_ids = [i for i in range(1, count + 1) if sizes[i] >= sub_floor]
        if major_materials_only and valid_ids:
            valid_ids = [max(valid_ids, key=lambda i: sizes[i])]
        raw_cc, raw_count = ndimage.label(raw_c)
        if raw_count >= 7 and sum(sizes[i] for i in valid_ids) < 0.32 * total:
            continue
        for i in valid_ids:
            piece = cc == i
            # Suppress sprawling thin-line trim skeletons (e.g. connected frog-button straps / plaid grids)
            pys, pxs = np.nonzero(piece)
            pb_area = max(1, int((pys.max() - pys.min() + 1) * (pxs.max() - pxs.min() + 1)))
            eroded_p = ndimage.binary_erosion(piece, iterations=2)
            thin_skeleton = eroded_p.sum() < 0.24 * piece.sum()
            sprawling = (piece.sum() / pb_area < 0.45) or (pb_area > 0.16 * total)
            if thin_skeleton and sprawling and piece.sum() < 0.42 * total:
                continue
            kept_masks.append(piece)
            occupied |= piece

    if not kept_masks:
        return [mask]

    unassigned = mask & ~occupied
    if unassigned.any():
        stacked = np.zeros(mask.shape, dtype=np.int32)
        for idx, km in enumerate(kept_masks, start=1):
            stacked[km] = idx
        _, near = ndimage.distance_transform_edt(stacked == 0, return_distances=True, return_indices=True)
        stacked[unassigned] = stacked[near[0][unassigned], near[1][unassigned]]
        kept_masks = [stacked == idx for idx in range(1, len(kept_masks) + 1) if (stacked == idx).any()]

    return kept_masks


def build_planar_facets(
    prep: PreprocessedInput,
    sem: SemanticParse,
    cfg: RenderConfig,
) -> FacetPlan:
    fg = prep.foreground
    smooth_lab = rgb2lab(prep.smooth_rgb)
    raw_lab = rgb2lab(prep.rgb)
    puzzle = cfg.preset == "puzzle"
    material_lab = rgb2lab(prep.ink_free_rgb) if puzzle else smooth_lab
    luma = smooth_lab[:, :, 0]
    subject_area = max(1, int(fg.sum()))
    min_region_px = max(
        20,
        int(round(subject_area * (0.0018 if cfg.preset == "detailed" else 0.0032 if cfg.preset == "standard" else 0.0075))),
    )

    region_map = np.zeros(fg.shape, dtype=np.int32)
    records: dict[int, RegionRecord] = {}
    next_rid = 1
    next_part_uid = max(sem.part_layer.keys(), default=0) + 100
    fold_cuts = 0
    ink_basins_kept = 0

    def register(mask: np.ndarray, pid: int, lid: int, lkey: str, role: str, *, ink_enclosed: bool = False) -> None:
        nonlocal next_rid
        cc, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        for i in range(1, n + 1):
            piece = cc == i
            area = int(piece.sum())
            if area == 0:
                continue
            protect = (lkey in ("accessories", "face")) or (area < subject_area * 0.012)
            region_map[piece] = next_rid
            records[next_rid] = RegionRecord(
                region_id=next_rid,
                part_id=pid,
                layer_index=lid,
                layer_key=lkey,
                role=role,
                area=area,
                protect_fine=protect,
                ink_enclosed=ink_enclosed,
            )
            next_rid += 1

    for pid, lid in sorted(sem.part_layer.items(), key=lambda kv: kv[1]):
        lkey = LAYER_KEY_BY_INDEX[lid]
        pkind = sem.part_kind.get(pid, lkey)
        pmask = sem.part_instances == pid
        parea = int(pmask.sum())
        if parea == 0:
            continue

        # 1. Face plate is ALWAYS a single unified blank polygon
        if lkey == "face":
            register(pmask, pid, lid, lkey, "base")
            continue

        # 2. Neck gets a dedicated shadow skin role under the chin
        if pkind == "neck":
            register(pmask, pid, lid, lkey, "shadow")
            continue

        # 3. Bare skin limbs/shoulders & hands: separate overlapping arms/knees/thighs along ink seams
        #    so pose reads cleanly with cast-shadow separation, without ever doing blotchy skin clustering!
        if lkey == "limbs_skin":
            limb_basins = (
                _extract_ink_enclosed_basins(pmask, prep.ink_mask, subject_area, cfg.preset, raw_lab=raw_lab)
                if (cfg.preset != "puzzle" and parea >= subject_area * 0.030)
                else [pmask]
            )
            if len(limb_basins) >= 2:
                ink_basins_kept += len(limb_basins)
                basin_lumas = [float(np.median(luma[lb])) for lb in limb_basins]
                brightest_l = max(basin_lumas)
                # Ensure overlapping limbs assign `shadow` to recessed/darker limbs
                for lb_idx, lb in enumerate(limb_basins):
                    eff_pid = next_part_uid
                    next_part_uid += 1
                    bl = basin_lumas[lb_idx]
                    skin_role = "shadow" if (bl < brightest_l - 3.2 or bl < sem.face_skin_lab[0] - 8.0) else "base"
                    register(lb, eff_pid, lid, lkey, skin_role, ink_enclosed=True)
                continue

            if cfg.enable_directional_folds and parea >= subject_area * 0.048:
                child, mode = _straight_halfplane_split(
                    pmask,
                    luma,
                    min_child_ratio=0.18,
                    max_child_ratio=0.40,
                    min_luma_span=8.5,
                    min_iou=0.50,
                    allow_flare_fallback=False,
                )
                if child is not None and mode == "illumination_plane":
                    rem = pmask & ~child
                    if float(np.median(luma[child])) < float(np.median(luma[rem])) - 6.0:
                        register(rem, pid, lid, lkey, "base")
                        register(child, pid, lid, lkey, "shadow")
                        fold_cuts += 1
                        continue
            med_l = float(np.median(luma[pmask]))
            skin_role = "shadow" if (med_l < sem.face_skin_lab[0] - 8.5 and deltaE_ciede2000(np.median(smooth_lab[pmask], axis=0), sem.face_skin_lab) < 24.0) else "base"
            register(pmask, pid, lid, lkey, skin_role)
            continue

        # 4. Accessories stay crisp & compact (eyewear frames remain a single unified rim shape)
        if lkey == "accessories":
            if pkind == "eyewear" or cfg.preset == "puzzle":
                register(pmask, pid, lid, lkey, "accent")
                continue
            tones = _partition_part_materials(pmask, smooth_lab, min(2, cfg.max_tones_per_part), max(16, min_region_px // 2), min_split_de=16.0)
            for idx, tm in enumerate(tones):
                register(tm, pid, lid, lkey, "accent" if idx == 0 else "shadow")
            continue

        # 5. Garments, Legwear, and Hair: first split along major closed ink-contour basins
        # (preserving white stockings over white petticoat, puff sleeves next to bodice, etc.)!
        if lkey in ("torso_upper", "lower_garment", "legwear_footwear"):
            basins = _extract_ink_enclosed_basins(pmask, prep.ink_mask, subject_area, cfg.preset, raw_lab=raw_lab)
        else:
            basins = [pmask]

        has_ink_split = len(basins) > 1
        if has_ink_split:
            ink_basins_kept += len(basins)

        for basin in basins:
            eff_pid = next_part_uid if has_ink_split else pid
            if has_ink_split:
                next_part_uid += 1

            is_hair = lkey in ("front_hair", "back_hair")
            # For hair, only cluster if there is a genuine multi-color hue transition (e.g. ombre hair),
            # NEVER turning dark hair specular glare into a giant flat grey blob!
            # Puzzle gives a broad garment material its own base plane when the source supports it.
            if puzzle:
                sub_tones = 1 if is_hair else min(2, cfg.max_tones_per_part)
            else:
                sub_tones = max(1, cfg.max_tones_per_part - int(has_ink_split))
            sub_blocks = _partition_part_materials(
                basin,
                material_lab,
                sub_tones,
                min_region_px,
                min_split_de=19.0 if is_hair else 15.0,
                require_chroma_shift=11.0 if is_hair else 0.0,
                major_materials_only=puzzle,
            )
            block_lumas = [float(np.median(luma[bm])) for bm in sub_blocks]
            main_b_idx = int(np.argmax([bm.sum() for bm in sub_blocks]))
            main_l = block_lumas[main_b_idx]

            for b_idx, bm in enumerate(sub_blocks):
                barea = int(bm.sum())
                bl = block_lumas[b_idx]
                default_role = "shadow" if lkey == "back_hair" else "base"
                if not puzzle and len(sub_blocks) > 1 and b_idx != main_b_idx:
                    if bl < main_l - 6.0:
                        default_role = "shadow"
                    elif bl > main_l + 6.5 and main_l >= 38.0:
                        default_role = "highlight"

                if cfg.enable_directional_folds and barea >= subject_area * 0.038 and len(sub_blocks) <= 2:
                    # 5a. Flaring skirts & lower hems -> crisp apex-anchored radial origami pleats!
                    if lkey == "lower_garment" and barea >= subject_area * 0.042:
                        pleats = _radial_skirt_pleats(bm, luma, num_sectors=4 if cfg.preset == "detailed" else 3)
                        if pleats is not None:
                            for pm_s, r_s in pleats:
                                register(pm_s, eff_pid, lid, lkey, r_s, ink_enclosed=has_ink_split)
                            fold_cuts += len(pleats) - 1
                            continue

                    # 5b. Pose-guided sleeve separation on large dark coats/robes
                    if lkey == "torso_upper" and not has_ink_split:
                        sleeve = _pose_sleeve_cut_on_coat(bm, sem.pose_keypoints)
                        if sleeve is not None:
                            register(bm & ~sleeve, eff_pid, lid, lkey, default_role)
                            register(sleeve, next_part_uid, lid, lkey, "highlight" if bl < 38.0 else "shadow")
                            next_part_uid += 1
                            fold_cuts += 1
                            continue

                    # 5c. Illumination / flare straight-edge fold cuts (never blindly slash dark hair crowns!)
                    allow_flare = lkey in ("lower_garment", "torso_upper")
                    child, _ = _straight_halfplane_split(
                        bm,
                        luma,
                        min_luma_span=12.0 if is_hair else 7.8,
                        min_iou=0.55 if is_hair else 0.47,
                        allow_flare_fallback=allow_flare,
                    )
                    if child is not None:
                        rem = bm & ~child
                        cl, rl = float(np.median(luma[child])), float(np.median(luma[rem]))
                        # Guard dark/mid-dark hair (e.g. charcoal bobs): never fabricate a grey half-head slash!
                        if is_hair and min(cl, rl) < 46.0:
                            register(bm, eff_pid, lid, lkey, default_role, ink_enclosed=has_ink_split)
                            continue
                        child_role = "shadow" if cl <= rl else ("highlight" if rl >= 45.0 else "shadow")
                        register(rem, eff_pid, lid, lkey, default_role, ink_enclosed=has_ink_split)
                        register(child, eff_pid, lid, lkey, child_role, ink_enclosed=has_ink_split)
                        fold_cuts += 1
                        continue

                register(bm, eff_pid, lid, lkey, default_role, ink_enclosed=has_ink_split)

    missing = fg & (region_map == 0)
    if missing.any() and (region_map > 0).any():
        _, near = ndimage.distance_transform_edt(region_map == 0, return_distances=True, return_indices=True)
        region_map[missing] = region_map[near[0][missing], near[1][missing]]

    region_map, records = _contract_small_slivers(
        region_map,
        records,
        material_lab,
        prep.ink_mask,
        target_regions=cfg.target_regions,
        min_area=min_region_px,
        protected_parts={pid for pid, kind in sem.part_kind.items() if kind == "eyewear"},
        scan_budget=puzzle,
    )

    return FacetPlan(
        region_map=region_map,
        records=records,
        metadata={
            "region_count": len(records),
            "directional_fold_cuts": fold_cuts,
            "ink_basins_kept": ink_basins_kept,
        },
    )


def _contract_small_slivers(
    region_map: np.ndarray,
    records: dict[int, RegionRecord],
    smooth_lab: np.ndarray,
    ink_mask: np.ndarray,
    *,
    target_regions: int,
    min_area: int,
    protected_parts: set[int],
    scan_budget: bool,
) -> tuple[np.ndarray, dict[int, RegionRecord]]:
    labels = region_map.copy()
    current_records = dict(records)
    dilated_ink = ndimage.binary_dilation(ink_mask, iterations=1)

    for _ in range(12):
        max_id = int(labels.max())
        if max_id == 0:
            break
        areas = np.bincount(labels.ravel(), minlength=max_id + 1)
        active = [rid for rid in range(1, max_id + 1) if areas[rid] > 0 and rid in current_records]
        if not active:
            break

        adj: dict[int, dict[int, int]] = {rid: {} for rid in active}
        ink_adj: dict[int, dict[int, int]] = {rid: {} for rid in active}

        for a_arr, b_arr, ink_arr in (
            (labels[:, :-1], labels[:, 1:], dilated_ink[:, :-1] | dilated_ink[:, 1:]),
            (labels[:-1, :], labels[1:, :], dilated_ink[:-1, :] | dilated_ink[1:, :]),
        ):
            diff = (a_arr > 0) & (b_arr > 0) & (a_arr != b_arr)
            if diff.any():
                u_vals = np.minimum(a_arr[diff], b_arr[diff])
                v_vals = np.maximum(a_arr[diff], b_arr[diff])
                ink_vals = ink_arr[diff]
                pairs, inv = np.unique(np.stack([u_vals, v_vals], axis=1), axis=0, return_inverse=True)
                counts = np.bincount(inv)
                ink_counts = np.bincount(inv, weights=ink_vals.astype(np.float64))
                for idx_p, (u, v) in enumerate(pairs.tolist()):
                    if u in adj and v in adj:
                        c = int(counts[idx_p])
                        ic = int(round(ink_counts[idx_p]))
                        adj[u][v] = adj[u].get(v, 0) + c
                        adj[v][u] = adj[v].get(u, 0) + c
                        ink_adj[u][v] = ink_adj[u].get(v, 0) + ic
                        ink_adj[v][u] = ink_adj[v].get(u, 0) + ic

        means_lab: dict[int, np.ndarray] = {rid: smooth_lab[labels == rid].mean(axis=0) for rid in active}

        slivers: set[int] = set()
        for rid in active:
            rec = current_records[rid]
            if rec.layer_key == "face" or rec.part_id in protected_parts:
                continue
            floor = max(12, min_area // 3) if rec.layer_key == "accessories" else min_area
            if areas[rid] < floor:
                slivers.add(rid)

        excess = len(active) - target_regions
        candidates = sorted(slivers, key=lambda r: (areas[r], r))
        if (scan_budget or not candidates) and excess > 0:
            mergeable = [
                rid
                for rid in active
                if rid not in slivers and current_records[rid].layer_key not in ("face", "accessories")
            ]
            mergeable.sort(key=lambda r: areas[r])
            candidates.extend(mergeable if scan_budget else mergeable[:excess])

        if not candidates:
            break

        merge_count = 0
        used: set[int] = set()
        remap = np.arange(max_id + 1, dtype=np.int32)

        for src in candidates:
            if src not in slivers and merge_count >= excess:
                break
            if src in used:
                continue
            nbrs = [n for n in adj.get(src, {}) if n not in used]
            if not nbrs:
                continue
            src_rec = current_records[src]
            is_tiny = areas[src] < (min_area // 2)

            def cost(dst: int) -> float:
                dst_rec = current_records[dst]
                if dst_rec.part_id in protected_parts and dst_rec.part_id != src_rec.part_id:
                    return 1e6
                if dst_rec.layer_key == "face" and not is_tiny:
                    return 1e6
                de = float(deltaE_ciede2000(means_lab[src], means_lab[dst]))
                # Never merge distinct design colors (e.g. pink overskirt into white petticoat) unless tiny speck
                if not is_tiny and de > 17.5:
                    return 1e6
                same_layer = dst_rec.layer_index == src_rec.layer_index
                layer_pen = 0.0 if same_layer else (45.0 if is_tiny else 400.0)
                shared_len = max(1, adj[src][dst])
                ink_ratio = ink_adj[src].get(dst, 0) / shared_len
                # Penalize merging across a strong ink line unless region is a tiny sliver
                ink_barrier_pen = (38.0 * ink_ratio) if not is_tiny else 0.0
                shared_bonus = min(18.0, shared_len * 0.12)
                return layer_pen + de + ink_barrier_pen - shared_bonus

            best_dst = min(nbrs, key=cost)
            if cost(best_dst) >= 350.0:
                continue
            remap[src] = best_dst
            used.add(src)
            used.add(best_dst)
            merge_count += 1

        if not merge_count:
            break

        labels = remap[labels]
        unique_ids = [int(x) for x in np.unique(labels) if x > 0]
        dense_lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
        new_records: dict[int, RegionRecord] = {}
        for new_id, old_id in enumerate(unique_ids, start=1):
            dense_lut[old_id] = new_id
            old_rec = current_records[old_id]
            new_area = int((labels == old_id).sum())
            new_records[new_id] = RegionRecord(
                region_id=new_id,
                part_id=old_rec.part_id,
                layer_index=old_rec.layer_index,
                layer_key=old_rec.layer_key,
                role=old_rec.role,
                area=new_area,
                protect_fine=old_rec.protect_fine,
                ink_enclosed=old_rec.ink_enclosed,
            )
        labels = dense_lut[labels]
        current_records = new_records

    return labels, current_records

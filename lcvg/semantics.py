"""Stage 2: Multi-cue semantic layer parsing, head-crop blank-face synthesis,
SAM 2.1 boundary refinement, and general salient accessory discovery.

Crucial invariant: All neural parsers (`SegFormer`, `AnimeFace-UNet`, `DWPose`, `SAM 2.1`)
run on `prep.rgb` (with original lineart and facial features intact!), while color tests use
`prep.smooth_rgb` (ink-erased, L0-smoothed). Within `prep.foreground`, parser background
channel `0` is masked out so foreground probability mass is never lost to background.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.morphology import convex_hull_image
from skimage.segmentation import slic

from lcvg.config import LAYER_INDEX_BY_KEY, LAYER_KEY_BY_INDEX
from lcvg.models import ModelHub
from lcvg.preprocess import PreprocessedInput


@dataclass(frozen=True, slots=True)
class SemanticParse:
    """Pixel-level semantic layer map and structural anchors on the working canvas."""

    layer_map: np.ndarray  # (H, W) uint8 in 0..8 (0 = background, 1..8 = LAYER_SPECS)
    part_instances: np.ndarray  # (H, W) int32 connected semantic part IDs
    part_layer: dict[int, int]  # part_id -> layer_index (1..8)
    part_kind: dict[int, str]  # part_id -> descriptive sub-kind
    face_mask: np.ndarray  # (H, W) bool unified blank face plate
    face_skin_lab: np.ndarray  # (3,) float64 reference skin Lab
    pose_keypoints: np.ndarray | None  # (133, 3) float32 or None
    head_box: tuple[int, int, int, int]
    metadata: dict[str, Any]


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    cc, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    return cc == int(np.argmax(sizes))


def _bbox_of(mask: np.ndarray, fallback: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return fallback
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _dual_scale_segformer(
    rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    hub: ModelHub,
) -> tuple[np.ndarray, list[str]]:
    im = Image.fromarray(rgb, "RGB")
    full_p, names = hub.predict_clothes_probs(im)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    pad = int(round(0.05 * max(x1 - x0, y1 - y0)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    if (cx1 - cx0, cy1 - cy0) != (w, h) and (cx1 - cx0) >= 48 and (cy1 - cy0) >= 48:
        crop_p, _ = hub.predict_clothes_probs(im.crop((cx0, cy0, cx1, cy1)))
        full_p[:, cy0:cy1, cx0:cx1] = 0.40 * full_p[:, cy0:cy1, cx0:cx1] + 0.60 * crop_p
    return full_p, names


def _estimate_head_box(
    fg: np.ndarray,
    bbox: tuple[int, int, int, int],
    seg_p: np.ndarray,
    seg_names: list[str],
    unet_full: np.ndarray,
    pose: np.ndarray | None,
) -> tuple[int, int, int, int]:
    """Tightly localize the character's head region without leaking down into body/skirt."""
    h, w = fg.shape
    x0, y0, x1, y1 = bbox
    char_h = max(1, y1 - y0)
    char_w = max(1, x1 - x0)

    # Priority 1: Confident DWPose head landmarks (nose, eyes, ears) give exact head location & scale
    if pose is not None:
        head_pts = pose[[0, 1, 2, 3, 4], :]
        good = head_pts[head_pts[:, 2] >= 0.28]
        if len(good) >= 2:
            px0, py0 = float(good[:, 0].min()), float(good[:, 1].min())
            px1, py1 = float(good[:, 0].max()), float(good[:, 1].max())
            pt_span = max(px1 - px0, py1 - py0, np.hypot(px1 - px0, py1 - py0))
            # Ear-to-ear span is ~0.65 of full anime head+hair width; eye-to-eye is ~0.38
            has_ears = int((pose[[3, 4], 2] >= 0.28).sum()) >= 2
            mult = 1.35 if has_ears else 2.15
            radius = float(np.clip(pt_span * mult, char_h * 0.14, min(char_h * 0.42, max(char_w, char_h) * 0.45)))
            cx = float(good[:, 0].mean())
            cy = float(good[:, 1].mean()) - 0.06 * radius
            return (
                max(0, int(round(cx - radius))),
                max(0, int(round(cy - radius))),
                min(w, int(round(cx + radius))),
                min(h, int(round(cy + radius * 1.05))),
            )

    # Priority 2: Connected eye+mouth+face core in upper 62% of character bbox
    upper_zone = np.zeros((h, w), dtype=bool)
    upper_zone[y0 : min(h, y0 + int(0.62 * char_h)), x0:x1] = True
    face_idx = seg_names.index("face")
    seed = fg & upper_zone & ((unet_full[2] + unet_full[3] + unet_full[4] >= 0.42) | (seg_p[face_idx] >= 0.45))
    seed = _largest_cc(seed)
    if seed.sum() >= 24:
        sx0, sy0, sx1, sy1 = _bbox_of(seed, bbox)
        fw, fh = sx1 - sx0, sy1 - sy0
        radius = float(np.clip(max(fw, fh) * 0.95, char_h * 0.15, max(char_w, char_h) * 0.46))
        cx, cy = (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5 - 0.06 * radius
        return (
            max(0, int(round(cx - radius))),
            max(0, int(round(cy - radius))),
            min(w, int(round(cx + radius))),
            min(h, int(round(cy + radius * 1.05))),
        )

    # Fallback: upper-center head square (bust/portrait vs full-body adaptive)
    aspect = char_h / max(1.0, float(char_w))
    head_frac = 0.72 if aspect < 1.35 else 0.42
    return (
        max(0, x0 - int(0.04 * char_w)),
        max(0, y0 - int(0.03 * char_h)),
        min(w, x1 + int(0.04 * char_w)),
        min(h, y0 + int(char_h * head_frac)),
    )


def _dual_scale_anime_unet(
    rgb: np.ndarray,
    head_box: tuple[int, int, int, int],
    hub: ModelHub,
) -> tuple[np.ndarray, np.ndarray]:
    im = Image.fromarray(rgb, "RGB")
    full_u = hub.predict_anime_face_probs(im)
    hx0, hy0, hx1, hy1 = head_box
    if (hx1 - hx0) >= 40 and (hy1 - hy0) >= 40 and (hx1 - hx0, hy1 - hy0) != im.size:
        crop_u = hub.predict_anime_face_probs(im.crop((hx0, hy0, hx1, hy1)))
        ch, cw = hy1 - hy0, hx1 - hx0
        wy = np.ones(ch, dtype=np.float32)
        wx = np.ones(cw, dtype=np.float32)
        ramp_y = max(4, ch // 7)
        ramp_x = max(4, cw // 7)
        if hy0 > 0:
            wy[:ramp_y] = np.linspace(0.0, 1.0, ramp_y, dtype=np.float32)
        if hy1 < rgb.shape[0]:
            wy[-ramp_y:] = np.minimum(wy[-ramp_y:], np.linspace(1.0, 0.0, ramp_y, dtype=np.float32))
        if hx0 > 0:
            wx[:ramp_x] = np.linspace(0.0, 1.0, ramp_x, dtype=np.float32)
        if hx1 < rgb.shape[1]:
            wx[-ramp_x:] = np.minimum(wx[-ramp_x:], np.linspace(1.0, 0.0, ramp_x, dtype=np.float32))
        w2d = (wy[:, None] * wx[None, :])[None, :, :] * 0.82
        blended = full_u.copy()
        blended[:, hy0:hy1, hx0:hx1] = (1.0 - w2d) * full_u[:, hy0:hy1, hx0:hx1] + w2d * crop_u
        return full_u, blended
    return full_u, full_u


def _construct_blank_face_and_neck(
    fg: np.ndarray,
    smooth_lab: np.ndarray,
    raw_lab: np.ndarray,
    seg_fg_p: np.ndarray,
    seg_raw_p: np.ndarray,
    seg_names: list[str],
    unet_fg_p: np.ndarray,
    head_box: tuple[int, int, int, int],
    pose: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build clean eye/mouth-free face plate, jaw-separated neck mask, eyewear mask, and skin Lab."""
    h, w = fg.shape
    hx0, hy0, hx1, hy1 = head_box
    in_head = np.zeros((h, w), dtype=bool)
    in_head[hy0:hy1, hx0:hx1] = True

    face_idx = seg_names.index("face")
    hair_idx = seg_names.index("hair")
    glass_idx = seg_names.index("sunglasses")

    unet_face_total = unet_fg_p[2] + unet_fg_p[3] + unet_fg_p[4]
    face_seed = fg & in_head & ((unet_face_total >= 0.42) | (seg_fg_p[face_idx] >= 0.46))
    face_seed = _largest_cc(face_seed)
    if face_seed.sum() < 24:
        face_seed = _largest_cc(fg & in_head & (unet_fg_p[5] + seg_fg_p[face_idx] >= 0.32))
    if not face_seed.any():
        default_lab = np.array([86.0, 5.0, 11.0], dtype=np.float64)
        return np.zeros_like(fg), np.zeros_like(fg), np.zeros_like(fg), default_lab

    non_feature = face_seed & (unet_fg_p[2] < 0.30) & (unet_fg_p[3] < 0.30) & (seg_fg_p[glass_idx] < 0.30)
    if non_feature.sum() < 20:
        non_feature = face_seed
    samples = smooth_lab[non_feature]
    q_lo, q_hi = np.quantile(samples[:, 0], [0.28, 0.90])
    clean = samples[(samples[:, 0] >= q_lo) & (samples[:, 0] <= q_hi)]
    skin_lab = np.median(clean if len(clean) >= 8 else samples, axis=0)

    # Detect eyewear frames BEFORE closing face holes:
    # Real eyeglasses connect across the nose bridge (spanning >= 46% of face width across center x),
    # whereas two anime irises are disconnected across the nose bridge!
    fx0, fy0, fx1, fy1 = _bbox_of(face_seed, head_box)
    fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)
    eye_band = np.zeros((h, w), dtype=bool)
    eye_band[max(0, int(fy0 + 0.10 * fh)) : min(h, int(fy0 + 0.66 * fh)), max(0, fx0 - 8) : min(w, fx1 + 8)] = True
    raw_eyewear_prob = seg_raw_p[glass_idx]
    raw_dist_skin = deltaE_ciede2000(raw_lab, skin_lab[None, None, :])
    raw_chroma = np.hypot(raw_lab[:, :, 1], raw_lab[:, :, 2])
    eyewear_mask = np.zeros_like(fg)

    has_seg_glasses = float(raw_eyewear_prob[eye_band].max(initial=0.0)) >= 0.25
    frame_cand = (
        fg
        & eye_band
        & (raw_dist_skin >= 15.0)
        & ((raw_chroma >= 26.0) | (has_seg_glasses & (raw_eyewear_prob >= 0.12) & (np.abs(raw_lab[:, :, 0] - skin_lab[0]) >= 22.0)))
    )
    frame_cand = ndimage.binary_closing(frame_cand, structure=np.ones((2, 5), dtype=bool))
    ecc, en = ndimage.label(frame_cand)
    face_mid_x = 0.5 * (fx0 + fx1)
    for eid in range(1, en + 1):
        piece = ecc == eid
        ey, ex = np.nonzero(piece)
        px_min, px_max = int(ex.min()), int(ex.max())
        pw = px_max - px_min + 1
        # Must bridge across nose center and span both eye zones (>= 0.46 * fw), eliminating single irises!
        bridges_nose = (px_min < face_mid_x - 0.12 * fw) and (px_max > face_mid_x + 0.12 * fw)
        if piece.sum() >= 24 and pw >= 0.46 * fw and bridges_nose:
            eyewear_mask |= piece

    closed_face = ndimage.binary_fill_holes(
        ndimage.binary_closing(face_seed, structure=np.ones((9, 9), dtype=bool))
    ) & fg & in_head

    smooth_dist_skin = deltaE_ciede2000(smooth_lab, skin_lab[None, None, :])
    skin_compatible = smooth_dist_skin < 13.0

    cx, cy = (fx0 + fx1) * 0.5, (fy0 + fy1) * 0.5
    rx, ry = max(16.0, fw * 0.66), max(18.0, fh * 0.68)
    yy, xx = np.ogrid[:h, :w]
    head_oval = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.15

    confident_hair = (
        ~skin_compatible
        & (
            (unet_fg_p[1] >= 0.48)
            | (seg_fg_p[hair_idx] >= 0.52)
            | ((smooth_dist_skin >= 18.0) & (yy < cy + 0.18 * ry) & (unet_fg_p[1] + seg_fg_p[hair_idx] >= 0.28))
        )
    )
    # Pale pink / blonde bangs vs pale skin: hue/a* difference or strong UNet hair agreement
    hue_shift_skin = np.linalg.norm(smooth_lab[:, :, 1:] - skin_lab[1:], axis=2)
    pale_bangs = (
        (yy < fy0 + 0.62 * fh)
        & (unet_fg_p[1] >= 0.55)
        & (unet_face_total < 0.35)
        & ((smooth_dist_skin >= 7.0) | (hue_shift_skin >= 6.5))
    )
    hair_barrier = confident_hair | pale_bangs

    grown_face = (
        closed_face
        | (fg & in_head & head_oval & skin_compatible & ((seg_fg_p[face_idx] >= 0.22) | (unet_face_total + unet_fg_p[5] >= 0.20)))
    ) & ~hair_barrier
    grown_face = ndimage.binary_fill_holes(
        ndimage.binary_closing(grown_face | eyewear_mask, structure=np.ones((5, 5), dtype=bool))
    ) & fg & in_head & ~eyewear_mask
    grown_face = _largest_cc(grown_face)

    # Jaw-Neck Split: strictly below eyes/mouth and >= 74% down the face oval
    core_features = grown_face & ((unet_fg_p[2] + unet_fg_p[3] >= 0.28) | (seg_fg_p[face_idx] >= 0.60))
    _, cfy0, _, cfy1 = _bbox_of(core_features if core_features.sum() >= 15 else face_seed, (fx0, fy0, fx1, fy1))
    gfx0, gfy0, gfx1, gfy1 = _bbox_of(grown_face, head_box)
    gfh = max(1, gfy1 - gfy0)

    min_jaw_y = max(cfy1 + 3, gfy0 + int(0.74 * gfh))
    jaw_cut_y = gfy1
    if min_jaw_y < gfy1 - 3:
        widths = grown_face[gfy0:gfy1, :].sum(axis=1)
        upper_max_w = float(widths[: max(1, int(0.70 * gfh))].max()) if len(widths) else 1.0
        for r in range(min_jaw_y - gfy0, gfh):
            if widths[r] <= 0.60 * upper_max_w:
                jaw_cut_y = gfy0 + r
                break

    neck_mask = grown_face & (np.arange(h)[:, None] >= jaw_cut_y)
    below_jaw = np.zeros_like(fg)
    below_jaw[jaw_cut_y : min(h, jaw_cut_y + int(0.45 * gfh)), max(0, gfx0) : min(w, gfx1)] = True
    extra_neck = (
        fg
        & below_jaw
        & ~hair_barrier
        & (smooth_dist_skin < 15.0)
        & ((unet_fg_p[5] >= 0.28) | (seg_fg_p[face_idx] >= 0.22))
    )
    neck_mask = (neck_mask | extra_neck) & ~eyewear_mask
    face_plate = _largest_cc((grown_face & (np.arange(h)[:, None] < jaw_cut_y)) & ~eyewear_mask)

    if face_plate.sum() >= 60:
        hull_candidate = (
            convex_hull_image(face_plate)
            & fg
            & ~hair_barrier
            & ~eyewear_mask
            & (np.arange(h)[:, None] < jaw_cut_y)
            & (smooth_dist_skin < 14.5)
        )
        if hull_candidate.sum() <= 1.18 * face_plate.sum():
            face_plate = _largest_cc(face_plate | hull_candidate)

    return face_plate, neck_mask, eyewear_mask, skin_lab


def _discover_salient_accessories(
    fg: np.ndarray,
    layer_map: np.ndarray,
    smooth_lab: np.ndarray,
    face_mask: np.ndarray,
    skin_exclude_mask: np.ndarray,
    head_box: tuple[int, int, int, int],
    pose: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Promote distinctive ribbons, hairpins, collar ties, belts, and held props to accessories."""
    h, w = fg.shape
    subject_area = max(1, int(fg.sum()))
    acc_idx = LAYER_INDEX_BY_KEY["accessories"]
    hair_indices = (LAYER_INDEX_BY_KEY["front_hair"], LAYER_INDEX_BY_KEY["back_hair"])
    torso_idx = LAYER_INDEX_BY_KEY["torso_upper"]
    lower_idx = LAYER_INDEX_BY_KEY["lower_garment"]

    hx0, hy0, hx1, hy1 = head_box
    hh = max(1, hy1 - hy0)
    head_collar_zone = np.zeros((h, w), dtype=bool)
    head_collar_zone[max(0, hy0 - hh // 5) : min(h, hy1 + int(0.55 * hh)), max(0, hx0 - hh // 4) : min(w, hx1 + hh // 4)] = True

    hand_zone = np.zeros((h, w), dtype=bool)
    if pose is not None:
        wrist_pts = pose[[9, 10, 91, 112], :]
        for wx, wy, sc in wrist_pts:
            if sc >= 0.25 and 0 <= int(wx) < w and 0 <= int(wy) < h:
                hand_zone[int(wy), int(wx)] = True
        if hand_zone.any():
            hand_zone = ndimage.binary_dilation(hand_zone, iterations=max(10, int(round(max(h, w) * 0.06))))

    candidates: list[np.ndarray] = []

    for domain_name, host_mask in (
        ("hair", np.isin(layer_map, hair_indices) & ~skin_exclude_mask),
        ("garment", np.isin(layer_map, (torso_idx, lower_idx)) & ~skin_exclude_mask),
    ):
        if host_mask.sum() < 80:
            continue
        host_core = ndimage.binary_erosion(host_mask, iterations=2)
        if not host_core.any():
            host_core = host_mask
        host_median = np.median(smooth_lab[host_core], axis=0)
        de = deltaE_ciede2000(smooth_lab, host_median[None, None, :])
        chroma = np.hypot(smooth_lab[:, :, 1], smooth_lab[:, :, 2])

        if domain_name == "hair":
            salient = host_mask & (de >= 16.5) & ((chroma >= 18.0) | (np.abs(smooth_lab[:, :, 0] - host_median[0]) >= 26.0))
        else:
            hue_diff = np.linalg.norm(smooth_lab[:, :, 1:] - host_median[1:], axis=2)
            in_collar_salient = host_mask & head_collar_zone & (de >= 15.0) & (hue_diff >= 12.0) & (chroma >= 13.5)
            body_salient = host_mask & (de >= 20.5) & (hue_diff >= 17.0) & (chroma >= 21.0)
            salient = in_collar_salient | body_salient

        salient = ndimage.binary_opening(salient, structure=np.ones((2, 2), dtype=bool))
        cc, count = ndimage.label(salient, structure=np.ones((3, 3), dtype=np.uint8))
        if count == 0:
            continue

        pieces: list[tuple[np.ndarray, np.ndarray, int]] = []
        min_px = max(14, int(round(subject_area * 0.00042)))
        max_px = int(round(subject_area * (0.09 if domain_name == "hair" else 0.12)))
        for cid in range(1, count + 1):
            m = cc == cid
            area = int(m.sum())
            if min_px <= area <= max_px:
                pieces.append((m, np.median(smooth_lab[m], axis=0), area))

        used = [False] * len(pieces)
        for i in range(len(pieces)):
            if used[i]:
                continue
            group_idx = [i]
            used[i] = True
            for j in range(i + 1, len(pieces)):
                if not used[j] and float(deltaE_ciede2000(pieces[i][1], pieces[j][1])) < 11.0:
                    group_idx.append(j)
                    used[j] = True

            if domain_name == "garment" and len(group_idx) >= 6:
                continue

            for k in group_idx:
                pm, _, parea = pieces[k]
                if domain_name == "hair":
                    candidates.append(pm)
                else:
                    ys, xs = np.nonzero(pm)
                    ph_box = int(ys.max() - ys.min() + 1)
                    pw_box = int(xs.max() - xs.min() + 1)
                    # Reject sprawling or hollow thin-line trim skeletons (e.g. frog-button combs, plaid grids)
                    bbox_fill_ratio = parea / max(1, ph_box * pw_box)
                    eroded_pm = ndimage.binary_erosion(pm, iterations=2)
                    host_h = max(1, int(np.ptp(np.nonzero(host_mask)[0])))
                    if (ph_box > 0.52 * host_h and bbox_fill_ratio < 0.28) or (
                        eroded_pm.sum() < 0.24 * parea and bbox_fill_ratio < 0.34 and parea > 220
                    ):
                        continue
                    pts = np.column_stack([xs, ys]).astype(np.float64)
                    eigvals = np.linalg.eigvalsh(np.cov(pts.T)) if len(pts) >= 12 else np.array([1.0, 1.0])
                    elongation = float(eigvals[-1] / max(1.0, eigvals[0]))
                    in_collar = bool((pm & head_collar_zone).sum() >= 0.55 * parea) and ph_box <= 0.45 * host_h
                    near_hand = bool((pm & hand_zone).any())
                    spans_waist = (xs.max() - xs.min()) >= 0.22 * max(1, np.ptp(np.nonzero(host_mask)[1])) and ph_box <= 0.35 * host_h
                    if in_collar or (near_hand and elongation >= 4.2) or (spans_waist and len(group_idx) <= 3):
                        candidates.append(pm)

    if not candidates:
        return layer_map, 0

    updated = layer_map.copy()
    accepted = 0
    for cm in candidates:
        safe = cm & fg & ~face_mask
        if safe.sum() >= 14:
            updated[safe] = acc_idx
            accepted += 1
    return updated, accepted


def _snap_boundaries_with_sam2(
    rgb: np.ndarray,
    fg: np.ndarray,
    layer_map: np.ndarray,
    face_mask: np.ndarray,
    hub: ModelHub,
) -> tuple[np.ndarray, int]:
    """Use prompted SAM 2.1 on ORIGINAL `prep.rgb` strictly for local boundary sharpening."""
    subject_area = max(1, int(fg.sum()))
    floor = max(120, int(round(subject_area * 0.006)))
    prompts: list[tuple[np.ndarray, np.ndarray]] = []
    meta_targets: list[tuple[int, np.ndarray]] = []

    target_layers = (
        LAYER_INDEX_BY_KEY["accessories"],
        LAYER_INDEX_BY_KEY["front_hair"],
        LAYER_INDEX_BY_KEY["torso_upper"],
        LAYER_INDEX_BY_KEY["lower_garment"],
        LAYER_INDEX_BY_KEY["legwear_footwear"],
    )
    for lid in target_layers:
        cc, count = ndimage.label(layer_map == lid)
        if count == 0:
            continue
        sizes = np.bincount(cc.ravel())
        order = np.argsort(-sizes[1:])[:3] + 1
        for cid in order:
            min_s = floor // 3 if lid == LAYER_INDEX_BY_KEY["accessories"] else floor
            if sizes[cid] < min_s:
                continue
            seed = cc == cid
            dist = ndimage.distance_transform_edt(seed)
            rmax = float(dist.max())
            if rmax < 2.5:
                continue
            pts: list[tuple[int, int]] = []
            work_d = dist.copy()
            yy, xx = np.indices(seed.shape)
            for _ in range(3):
                py, px = np.unravel_index(np.argmax(work_d), work_d.shape)
                if work_d[py, px] < max(2.0, rmax * 0.42):
                    break
                pts.append((int(px), int(py)))
                work_d[((xx - px) ** 2 + (yy - py) ** 2) < max(9.0, rmax * 1.9) ** 2] = 0.0
            if not pts:
                continue
            pos_n = len(pts)
            rivals = fg & (layer_map != lid)
            ring = ndimage.binary_dilation(seed, iterations=max(5, int(round(rmax * 1.4)))) & ~seed
            neg_pool = (ring & rivals).copy()
            for _ in range(2):
                if not neg_pool.any():
                    break
                ndist = ndimage.distance_transform_edt(neg_pool)
                if ndist.max() < 2.0:
                    break
                ny, nx = np.unravel_index(np.argmax(ndist), ndist.shape)
                pts.append((int(nx), int(ny)))
                neg_pool[((xx - nx) ** 2 + (yy - ny) ** 2) < max(12.0, rmax * 1.8) ** 2] = False
            ext_pool = ring & ~fg
            if ext_pool.any():
                ndist = ndimage.distance_transform_edt(ext_pool)
                if ndist.max() >= 2.0:
                    ny, nx = np.unravel_index(np.argmax(ndist), ndist.shape)
                    pts.append((int(nx), int(ny)))

            prompts.append((
                np.asarray(pts, dtype=np.float32),
                np.asarray([1] * pos_n + [0] * (len(pts) - pos_n), dtype=np.int32),
            ))
            meta_targets.append((lid, seed))

    if not prompts:
        return layer_map, 0

    predictions = hub.sam2_predict_masks(rgb, prompts)
    refined = layer_map.copy()
    accepted = 0
    scored_masks: list[tuple[float, int, np.ndarray]] = []
    for (lid, seed), pred in zip(meta_targets, predictions):
        if pred is None:
            continue
        mask, pred_iou = pred
        collar = ndimage.binary_dilation(seed, iterations=5)
        clipped = mask & collar & fg & ~face_mask
        area = int(clipped.sum())
        seed_area = int(seed.sum())
        if area == 0 or seed_area == 0:
            continue
        area_ratio = area / seed_area
        seed_iou = int((clipped & seed).sum()) / max(1, int((clipped | seed).sum()))
        exterior_leak = int((mask & ~fg).sum()) / max(1, int(mask.sum()))
        if not (0.76 <= area_ratio <= 1.24) or seed_iou < 0.70 or exterior_leak > 0.14:
            continue
        scored_masks.append((float(pred_iou) * seed_iou, lid, clipped))

    scored_masks.sort(key=lambda item: (item[1] == LAYER_INDEX_BY_KEY["accessories"], item[0]))
    for _, lid, clipped in scored_masks:
        refined[clipped] = lid
        accepted += 1
    refined[face_mask] = LAYER_INDEX_BY_KEY["face"]
    refined[~fg] = 0
    return refined, accepted


def _renormalize_foreground_probs(probs: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Zero out background channel 0 inside `fg` and renormalize channels `1..C-1`."""
    out = probs.copy()
    out[0, fg] = 0.0
    fg_sum = np.maximum(1e-6, out[1:, fg].sum(axis=0, keepdims=True))
    out[1:, fg] /= fg_sum
    return out


def parse_character_semantics(
    prep: PreprocessedInput,
    hub: ModelHub,
    *,
    preserve_accessories: bool = True,
    use_sam2: bool = True,
) -> SemanticParse:
    """Decompose character foreground into 8 clean artist-aligned semantic layers."""
    fg = prep.foreground
    h, w = fg.shape
    smooth_lab = rgb2lab(prep.smooth_rgb)
    raw_lab = rgb2lab(prep.rgb)

    # CRITICAL: Run all neural perception models on `prep.rgb` (with lineart & facial features intact!)
    seg_raw_p, seg_names = _dual_scale_segformer(prep.rgb, prep.bbox, hub)
    pose = hub.predict_pose(Image.fromarray(prep.rgb, "RGB"), prep.bbox)
    unet_global_raw = hub.predict_anime_face_probs(Image.fromarray(prep.rgb, "RGB"))

    seg_p = _renormalize_foreground_probs(seg_raw_p, fg)
    unet_global_p = _renormalize_foreground_probs(unet_global_raw, fg)

    head_box = _estimate_head_box(fg, prep.bbox, seg_p, seg_names, unet_global_p, pose)
    _, unet_dual_raw = _dual_scale_anime_unet(prep.rgb, head_box, hub)
    unet_p = _renormalize_foreground_probs(unet_dual_raw, fg)

    cells = slic(prep.smooth_rgb, n_segments=580, compactness=10.0, start_label=0, mask=fg)
    valid_cells = cells >= 0
    if valid_cells.any():
        max_cell = int(cells.max()) + 1
        counts = np.maximum(1, np.bincount(cells[valid_cells].ravel(), minlength=max_cell))
        for c in range(1, seg_p.shape[0]):
            sums = np.bincount(cells[valid_cells].ravel(), weights=seg_p[c][valid_cells].ravel(), minlength=max_cell)
            means = sums / counts
            seg_p[c][valid_cells] = 0.65 * seg_p[c][valid_cells] + 0.35 * means[cells[valid_cells]]

    face_mask, neck_mask, eyewear_mask, skin_lab = _construct_blank_face_and_neck(
        fg, smooth_lab, raw_lab, seg_p, seg_raw_p, seg_names, unet_p, head_box, pose
    )

    # Foreground-only argmax (channels 1..17) so no character pixel is discarded to class 0!
    seg_cls = np.zeros((h, w), dtype=np.int32)
    seg_cls[fg] = 1 + seg_p[1:, fg].argmax(axis=0)

    idx_of = {name: i for i, name in enumerate(seg_names)}
    L = LAYER_INDEX_BY_KEY
    layer_map = np.zeros((h, w), dtype=np.uint8)
    layer_map[fg] = L["torso_upper"]

    dist_skin = deltaE_ciede2000(smooth_lab, skin_lab[None, None, :])
    skin_chroma = float(np.hypot(skin_lab[1], skin_lab[2]))
    pixel_chroma = np.hypot(smooth_lab[:, :, 1], smooth_lab[:, :, 2])
    # Cel-shaded & multi-tone skin locus: preserves warm skin shadows (darker L*, higher C* along same hue angle)
    # and dark skin arms while strictly rejecting greenish-yellow bodices (a*<=1.5), magenta pinks, and white cloth.
    ab_dist_skin = np.hypot(smooth_lab[:, :, 1] - skin_lab[1], smooth_lab[:, :, 2] - skin_lab[2])
    l_ch, a_ch, b_ch = smooth_lab[:, :, 0], smooth_lab[:, :, 1], smooth_lab[:, :, 2]
    skin_hue = float(np.arctan2(skin_lab[2], skin_lab[1]))
    pix_hue = np.arctan2(b_ch, a_ch)
    hue_diff_deg = np.degrees(np.abs(np.arctan2(np.sin(pix_hue - skin_hue), np.cos(pix_hue - skin_hue))))
    cel_skin_shadow = (
        (a_ch >= 2.2)
        & (b_ch >= 4.2)
        & (hue_diff_deg <= 13.5)
        & (l_ch >= skin_lab[0] - 25.0)
        & (l_ch <= skin_lab[0] + 4.0)
        & (pixel_chroma <= skin_chroma + 24.0)
        & (dist_skin < 23.5)
    )
    looks_like_skin = (
        ((dist_skin < 12.5) & (ab_dist_skin < 7.2))
        | cel_skin_shadow
    ) & (pixel_chroma >= max(3.0, skin_chroma * 0.45))

    # 1. Hair: allow full horizontal span in upper head/twin-tail zone so wide twin-tails never clip!
    hx0, hy0, hx1, hy1 = head_box
    hh = max(1, hy1 - hy0)
    hair_unet_zone = np.zeros((h, w), dtype=bool)
    hair_unet_zone[0 : min(h, hy1 + int(0.38 * hh)), :] = True
    in_head_box = np.zeros((h, w), dtype=bool)
    in_head_box[hy0:hy1, hx0:hx1] = True

    row_idx = np.arange(h)[:, None]
    unet_hair_valid = (unet_p[1] >= 0.46) & (
        (row_idx <= hy1) | ((row_idx <= hy1 + int(0.38 * hh)) & (seg_p[idx_of["hair"]] >= 0.14))
    )
    hair_mask = (
        fg
        & ~face_mask
        & ~neck_mask
        & ~eyewear_mask
        & ~(looks_like_skin & (seg_p[idx_of["hair"]] < 0.55))
        & ((seg_cls == idx_of["hair"]) | unet_hair_valid)
    )
    hair_mask = ndimage.binary_closing(hair_mask, structure=np.ones((3, 3), dtype=bool)) & fg & ~face_mask & ~eyewear_mask
    if hair_mask.any():
        hair_l = smooth_lab[:, :, 0][hair_mask]
        med_hl = float(np.median(hair_l))
        _, fy0, _, fy1 = _bbox_of(face_mask, head_box)
        jaw_y = fy1
        is_back = hair_mask & (
            (row_idx > jaw_y + int(0.18 * max(1, fy1 - fy0)))
            | ((smooth_lab[:, :, 0] < med_hl - 8.0) & (row_idx > fy0 + int(0.48 * max(1, fy1 - fy0))))
        )
        layer_map[hair_mask] = L["front_hair"]
        layer_map[is_back] = L["back_hair"]

    # 2. Lower garments: use natural skirt/pants boundaries (never slice one-piece dresses with a synthetic horizontal line!)
    lower_mask = fg & ~hair_mask & ~face_mask & np.isin(seg_cls, [idx_of["skirt"], idx_of["pants"]])
    layer_map[lower_mask] = L["lower_garment"]

    # 3. Limbs, exposed skin (including side-bang-separated ears and cel-shaded thighs/arms), and legwear/footwear
    arm_cls = np.isin(seg_cls, [idx_of["left-arm"], idx_of["right-arm"]])
    leg_cls = np.isin(seg_cls, [idx_of["left-leg"], idx_of["right-leg"]])
    shoe_cls = np.isin(seg_cls, [idx_of["left-shoe"], idx_of["right-shoe"]])

    ear_or_body_skin = (
        fg
        & ~hair_mask
        & ~face_mask
        & (
            (unet_p[5] >= 0.34)
            | (in_head_box & (unet_p[2] + unet_p[3] + unet_p[4] + unet_p[5] >= 0.28))
            | arm_cls
            | leg_cls
        )
        & looks_like_skin
    )
    bare_limbs = fg & ~hair_mask & ~face_mask & ((arm_cls & looks_like_skin) | (leg_cls & looks_like_skin) | ear_or_body_skin | neck_mask)
    # Complete bare arms/legs when SegFormer mislabels part of a bare limb as shirt/pants despite matching face skin
    strict_skin_pool = fg & ~hair_mask & ~face_mask & (dist_skin < 11.5) & (ab_dist_skin < 6.8) & (pixel_chroma >= max(3.0, skin_chroma * 0.45))
    if bare_limbs.any() and strict_skin_pool.any():
        sk_cc, sk_n = ndimage.label(strict_skin_pool | bare_limbs, structure=np.ones((3, 3), dtype=np.uint8))
        touching_ids = np.unique(sk_cc[ndimage.binary_dilation(bare_limbs, iterations=1) & (sk_cc > 0)])
        if len(touching_ids) > 0:
            bare_limbs = bare_limbs | (np.isin(sk_cc, touching_ids) & strict_skin_pool)
    legwear_mask = fg & ~hair_mask & ~face_mask & ~bare_limbs & ((leg_cls & ~looks_like_skin) | shoe_cls)

    layer_map[legwear_mask] = L["legwear_footwear"]
    layer_map[bare_limbs] = L["limbs_skin"]

    if pose is not None:
        gloved = np.zeros_like(fg)
        for w_idx in (9, 10):
            if pose[w_idx, 2] >= 0.28:
                wx, wy = pose[w_idx, 0], pose[w_idx, 1]
                r_hand = max(14.0, 0.075 * (prep.bbox[3] - prep.bbox[1]))
                yy, xx = np.ogrid[:h, :w]
                near_w = ((xx - wx) ** 2 + (yy - wy) ** 2) <= (r_hand ** 2)
                gloved |= fg & arm_cls & near_w & ~looks_like_skin & ~hair_mask & ~face_mask
        if gloved.sum() >= 24:
            layer_map[gloved] = L["limbs_skin"]

    # 4. Explicit & discovered accessories
    explicit_acc = fg & ~face_mask & np.isin(
        seg_cls,
        [idx_of["hat"], idx_of["sunglasses"], idx_of["belt"], idx_of["scarf"], idx_of["bag"]],
    )
    if (explicit_acc & (seg_cls == idx_of["hat"])).any() and hair_mask.any():
        hair_med = np.median(smooth_lab[hair_mask], axis=0)
        false_hat = (seg_cls == idx_of["hat"]) & (deltaE_ciede2000(smooth_lab, hair_med[None, None, :]) < 13.0)
        explicit_acc &= ~false_hat
        layer_map[fg & false_hat & ~face_mask] = L["front_hair"]

    if preserve_accessories:
        layer_map[explicit_acc | eyewear_mask] = L["accessories"]
        layer_map, acc_discovered = _discover_salient_accessories(
            fg, layer_map, smooth_lab, face_mask, looks_like_skin, head_box, pose
        )
    else:
        acc_discovered = 0

    layer_map[face_mask] = L["face"]
    layer_map[~fg] = 0

    sam_snapped = 0
    if use_sam2 and hub.readiness().sam2:
        layer_map, sam_snapped = _snap_boundaries_with_sam2(
            prep.rgb, fg, layer_map, face_mask, hub
        )
        if eyewear_mask.any() and preserve_accessories:
            layer_map[eyewear_mask & fg] = L["accessories"]

    min_part_px = max(16, int(round(fg.sum() * 0.00045)))
    part_instances = np.zeros((h, w), dtype=np.int32)
    part_layer: dict[int, int] = {}
    part_kind: dict[int, str] = {}
    next_pid = 1

    for lid in range(1, len(LAYER_KEY_BY_INDEX) + 1):
        lkey = LAYER_KEY_BY_INDEX[lid]
        floor = 12 if lkey in ("accessories", "face") else min_part_px
        layer_domain = layer_map == lid
        if lkey == "accessories" and eyewear_mask.any() and preserve_accessories:
            ew_clean = layer_domain & eyewear_mask
            if int(ew_clean.sum()) >= 12:
                part_instances[ew_clean] = next_pid
                part_layer[next_pid] = lid
                part_kind[next_pid] = "eyewear"
                next_pid += 1
            layer_domain = layer_domain & ~eyewear_mask
        cc, count = ndimage.label(layer_domain, structure=np.ones((3, 3), dtype=np.uint8))
        for cid in range(1, count + 1):
            comp = cc == cid
            if int(comp.sum()) >= floor:
                part_instances[comp] = next_pid
                part_layer[next_pid] = lid
                part_kind[next_pid] = (
                    "neck"
                    if (lkey == "limbs_skin" and (comp & neck_mask).sum() > 0.45 * comp.sum())
                    else lkey
                )
                next_pid += 1

    unassigned = fg & (part_instances == 0)
    if unassigned.any() and (part_instances > 0).any():
        _, near = ndimage.distance_transform_edt(part_instances == 0, return_distances=True, return_indices=True)
        part_instances[unassigned] = part_instances[near[0][unassigned], near[1][unassigned]]
        for pid, lid in part_layer.items():
            layer_map[part_instances == pid] = lid

    return SemanticParse(
        layer_map=layer_map,
        part_instances=part_instances,
        part_layer=part_layer,
        part_kind=part_kind,
        face_mask=face_mask,
        face_skin_lab=skin_lab,
        pose_keypoints=pose,
        head_box=head_box,
        metadata={
            "part_count": len(part_layer),
            "accessories_discovered": acc_discovered,
            "sam2_snapped_masks": sam_snapped,
            "face_px": int(face_mask.sum()),
            "neck_px": int(neck_mask.sum()),
            "eyewear_px": int(eyewear_mask.sum()),
        },
    )

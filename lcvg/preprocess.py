"""Stage 1: Foreground isolation, detached clutter removal, ink-line erasure, and L0 smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import fft, ndimage
from skimage.color import deltaE_ciede2000, rgb2lab

from lcvg.models import ModelHub


@dataclass(frozen=True, slots=True)
class PreprocessedInput:
    source_size: tuple[int, int]  # (orig_w, orig_h)
    working_size: tuple[int, int]  # (work_w, work_h)
    rgb: np.ndarray  # (H, W, 3) uint8 composite on white
    ink_free_rgb: np.ndarray  # (H, W, 3) uint8 after lineart inpainting
    smooth_rgb: np.ndarray  # (H, W, 3) uint8 after L0 gradient smoothing
    foreground: np.ndarray  # (H, W) bool primary character + attached props
    ink_mask: np.ndarray  # (H, W) bool detected thin lineart strokes
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) of foreground
    metadata: dict[str, Any]
    roi_box: tuple[int, int, int, int] | None = None  # (rx0, ry0, rx1, ry1) in source canvas


def _unpremultiply_rgba_on_white(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Composite RGBA onto white while preventing dark halo fringes on semi-transparent edges."""
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    comp = rgb * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8), rgba[:, :, 3]


def resize_working(
    image: Image.Image,
    working_side: int,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int], tuple[int, int, int, int]]:
    orig_size = image.size
    w, h = orig_size
    roi_box = (0, 0, w, h)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if has_alpha:
        rgba_im = image.convert("RGBA")
        alpha_extrema = rgba_im.getchannel("A").getextrema()
        if alpha_extrema[1] <= 32:
            raise ValueError("输入图像的透明通道完全为空，请检查图片内容。")
        use_alpha = alpha_extrema[0] < 48
    else:
        rgba_im = None
        use_alpha = False

    # Subject-scale-normalized ROI: when an RGBA asset carries generous transparent margin,
    # allocate working resolution based on the character's actual occupied region so adding
    # transparent padding never shrinks the character or inflates lineart ratios!
    work_src_rgba = rgba_im
    work_src_rgb: Image.Image | None = None
    if use_alpha and rgba_im is not None:
        alpha_arr = np.asarray(rgba_im.getchannel("A"), dtype=np.uint8)
        nz_y, nz_x = np.nonzero(alpha_arr >= 16)
        if len(nz_x) > 0:
            ax0, ax1 = int(nz_x.min()), int(nz_x.max()) + 1
            ay0, ay1 = int(nz_y.min()), int(nz_y.max()) + 1
            aw, ah = ax1 - ax0, ay1 - ay0
            if aw < int(0.80 * w) or ah < int(0.80 * h):
                pad = max(6, int(round(0.06 * max(aw, ah))))
                rx0, ry0 = max(0, ax0 - pad), max(0, ay0 - pad)
                rx1, ry1 = min(w, ax1 + pad), min(h, ay1 + pad)
                roi_box = (rx0, ry0, rx1, ry1)
                work_src_rgba = rgba_im.crop(roi_box)
    else:
        work_src_rgb = image.convert("RGB")

    rw_src = roi_box[2] - roi_box[0]
    rh_src = roi_box[3] - roi_box[1]
    scale = min(1.0, float(working_side) / float(max(rw_src, rh_src))) if max(rw_src, rh_src) > working_side else 1.0
    # Also upscale very tiny pixel-art sprites (e.g. 144x144) moderately so polygonal grid has clean resolution
    if max(rw_src, rh_src) < 360:
        scale = float(480) / float(max(rw_src, rh_src))
        resample_rgb = Image.Resampling.NEAREST if max(rw_src, rh_src) <= 220 else Image.Resampling.LANCZOS
    else:
        resample_rgb = Image.Resampling.LANCZOS

    ww, wh = max(32, int(round(rw_src * scale))), max(32, int(round(rh_src * scale)))
    if use_alpha and work_src_rgba is not None:
        resized_rgba = np.asarray(work_src_rgba.resize((ww, wh), resample_rgb), dtype=np.uint8)
        rgb, alpha = _unpremultiply_rgba_on_white(resized_rgba)
        return rgb, alpha, orig_size, roi_box
    assert work_src_rgb is not None
    rgb_im = work_src_rgb.resize((ww, wh), resample_rgb)
    return np.asarray(rgb_im, dtype=np.uint8), None, orig_size, roi_box


def _estimate_flat_border_background(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect uniform background color supported by >=3 canvas borders."""
    h, w = rgb.shape[:2]
    pad = max(2, min(6, min(h, w) // 40))
    lab = rgb2lab(rgb)
    strips = [
        lab[:pad, :, :].reshape(-1, 3),
        lab[-pad:, :, :].reshape(-1, 3),
        lab[:, :pad, :].reshape(-1, 3),
        lab[:, -pad:, :].reshape(-1, 3),
    ]
    medians = np.array([np.median(s, axis=0) for s in strips])
    stds = np.array([np.linalg.norm(np.std(s, axis=0)) for s in strips])
    # Pairwise consistency among clean borders
    best_group: list[int] = []
    for i in range(4):
        if stds[i] > 9.5:
            continue
        group = [j for j in range(4) if stds[j] <= 11.0 and float(deltaE_ciede2000(medians[i], medians[j])) < 4.5]
        if len(group) > len(best_group):
            best_group = group
    if len(best_group) < 3:
        return None, None
    bg_lab = np.median(np.vstack([strips[j] for j in best_group]), axis=0)
    dist = deltaE_ciede2000(lab, bg_lab[None, None, :])
    # Flood-fill exterior background connected to image borders
    seed_bg = dist < 6.5
    border = np.zeros((h, w), dtype=bool)
    border[:pad, :] = True
    border[-pad:, :] = True
    border[:, :pad] = True
    border[:, -pad:] = True
    exterior_bg = ndimage.binary_propagation(border & seed_bg, mask=seed_bg)
    return bg_lab, ~exterior_bg


def isolate_character_foreground(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    hub: ModelHub,
    user_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Isolate the primary character + attached/held props, removing scene clutter."""
    h, w = rgb.shape[:2]
    work_im = Image.fromarray(rgb, "RGB")
    meta: dict[str, Any] = {}

    if user_mask is not None:
        raw_fg = user_mask.astype(bool)
        meta["source"] = "user_mask"
    elif alpha is not None:
        raw_fg = alpha >= 108
        meta["source"] = "alpha_channel"
    else:
        prob = hub.predict_foreground_prob(work_im)
        raw_fg = prob >= 0.46
        meta["source"] = "anime_seg"
        bg_lab, flat_non_bg = _estimate_flat_border_background(rgb)
        if flat_non_bg is not None:
            # Verify against semantic parsers so flat-bg rescue recovers missed pixel-art heads/limbs
            # without pulling in text watermarks or frames at corners.
            unet_p = hub.predict_anime_face_probs(work_im)
            parser_fg = (1.0 - unet_p[0]) > 0.42
            clothes_p, _ = hub.predict_clothes_probs(work_im)
            clothes_fg = (1.0 - clothes_p[0]) > 0.50
            semantic_support = parser_fg | clothes_fg
            if not raw_fg.any() or (flat_non_bg & semantic_support & ~raw_fg).sum() > max(60, 0.04 * max(1, raw_fg.sum())):
                rescued = flat_non_bg & (ndimage.binary_dilation(raw_fg | semantic_support, iterations=6))
                raw_fg = raw_fg | rescued
                meta["flat_bg_rescued_px"] = int((rescued & ~(prob >= 0.46)).sum())
            # Strip exterior border-connected flat background halo that AnimeSeg mistakenly bridges across
            # raised arms, pigtails, and legs
            ext_flat_leak = raw_fg & ~flat_non_bg & (prob < 0.94)
            if ext_flat_leak.any():
                raw_fg = raw_fg & ~ext_flat_leak
                meta["pruned_flat_bg_px"] = int(ext_flat_leak.sum())
        if not raw_fg.any():
            clothes_p, _ = hub.predict_clothes_probs(work_im)
            raw_fg = (1.0 - clothes_p[0]) >= 0.55
            meta["source"] = "segformer_fallback"
        else:
            # Semantic scene-prop pruning: when AnimeSeg spans >=3 canvas borders or >52% of frame
            # (e.g. character seated on a sofa/swim-ring), prune peripheral background furniture lobes
            # that have near-zero human/clothing/face parser probability.
            borders_touched = int(raw_fg[0, :].any()) + int(raw_fg[-1, :].any()) + int(raw_fg[:, 0].any()) + int(raw_fg[:, -1].any())
            fg_ratio = float(raw_fg.sum()) / float(max(1, h * w))
            if (borders_touched >= 3 and fg_ratio > 0.38) or fg_ratio > 0.54:
                clothes_p, _ = hub.predict_clothes_probs(work_im)
                unet_p = hub.predict_anime_face_probs(work_im)
                semantic_char = ((1.0 - clothes_p[0]) >= 0.38) | ((1.0 - unet_p[0]) >= 0.35)
                if semantic_char.sum() >= max(200, int(0.28 * raw_fg.sum())):
                    # Keep semantic character + tightly attached hair/ear/prop margin, drop distant sofa/water lobes
                    margin_px = max(14, int(round(max(h, w) * 0.042)))
                    char_reach = ndimage.binary_dilation(semantic_char, iterations=margin_px)
                    strong_bg_prop = raw_fg & ~char_reach & (clothes_p[0] >= 0.72) & (unet_p[0] >= 0.72)
                    if strong_bg_prop.any():
                        raw_fg = raw_fg & ~strong_bg_prop
                        meta["pruned_scene_prop_px"] = int(strong_bg_prop.sum())

    # Morphological cleanup of single-pixel burrs without sealing genuine arm/leg cutouts
    raw_fg = ndimage.binary_closing(raw_fg, structure=np.ones((3, 3), dtype=bool))
    # Punch out enclosed flat-background negative-space cutouts (e.g. gap between bent arm and waist on white bg)
    if alpha is None and user_mask is None:
        bg_lab, _ = _estimate_flat_border_background(rgb)
        if bg_lab is not None:
            lab_all = rgb2lab(rgb)
            bg_de = deltaE_ciede2000(lab_all, bg_lab[None, None, :])
            flat_pocket = raw_fg & (bg_de < 2.8) & (prob < 0.78)
            pcc, pn = ndimage.label(ndimage.binary_opening(flat_pocket, structure=np.ones((3, 3), dtype=bool)))
            min_cutout = max(80, int(round(raw_fg.sum() * 0.0025)))
            max_cutout = int(round(raw_fg.sum() * 0.12))
            for pid in range(1, pn + 1):
                pm = pcc == pid
                if min_cutout <= int(pm.sum()) <= max_cutout and float(prob[pm].mean()) < 0.62:
                    raw_fg[pm] = False

    # Fill tiny pinholes (< 0.08% of canvas) inside foreground
    inv = ~raw_fg
    hole_cc, n_holes = ndimage.label(inv)
    if n_holes > 0:
        border_ids = set(np.unique(hole_cc[0, :])) | set(np.unique(hole_cc[-1, :])) | set(np.unique(hole_cc[:, 0])) | set(np.unique(hole_cc[:, -1]))
        hole_sizes = np.bincount(hole_cc.ravel())
        pinhole_limit = max(24, int(round(h * w * 0.0006)))
        for hid in range(1, n_holes + 1):
            if hid not in border_ids and hole_sizes[hid] <= pinhole_limit:
                raw_fg[hole_cc == hid] = True

    # Connected component filtering: keep primary character + closely attached hair/props,
    # omit detached floor clutter (e.g. scattered shoes far from the character body).
    cc, count = ndimage.label(raw_fg, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("未能识别出角色前景，请提供主体轮廓清晰的单角色图像或透明 PNG。")
    areas = np.bincount(cc.ravel())
    areas[0] = 0
    # Score components by area weighted by proximity to canvas center
    cy, cx = h * 0.5, w * 0.5
    best_id = 1
    best_score = -1.0
    for cid in range(1, count + 1):
        if areas[cid] < 32:
            continue
        ys, xs = np.nonzero(cc == cid)
        dist_center = np.hypot(xs.mean() - cx, ys.mean() - cy) / max(1.0, np.hypot(cx, cy))
        score = float(areas[cid]) * (1.25 - 0.55 * dist_center)
        if score > best_score:
            best_score = score
            best_id = cid

    main_mask = cc == best_id
    ys, xs = np.nonzero(main_mask)
    char_h = max(1, int(ys.max() - ys.min() + 1))
    max_attach_gap = max(3.0, 0.014 * char_h)
    dist_to_main = ndimage.distance_transform_edt(~main_mask)

    kept = main_mask.copy()
    omitted_components = 0
    for cid in range(1, count + 1):
        if cid == best_id:
            continue
        comp = cc == cid
        if areas[cid] < max(16, int(0.00025 * main_mask.sum())):
            omitted_components += 1
            continue
        min_gap = float(dist_to_main[comp].min())
        if min_gap <= max_attach_gap:
            kept |= comp
        else:
            omitted_components += 1

    meta["kept_px"] = int(kept.sum())
    meta["omitted_detached_components"] = omitted_components
    return kept, meta


def erase_ink_lines(rgb: np.ndarray, foreground: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Detect thin dark lineart strokes and inpaint them from surrounding non-ink pixels.

    Solid dark regions (black hair, dark coats, dark boots) have morphological closing L*
    nearly equal to raw L* and are therefore preserved intact.
    """
    if strength <= 0.0:
        return rgb.copy(), np.zeros(foreground.shape, dtype=bool)

    h, w = foreground.shape
    lab = rgb2lab(rgb)
    luma = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])

    # Strictly thin kernel (radius 2-3 px) so lineart inpainting erases 1-4px strokes ONLY,
    # NEVER erasing thin dark hair locks/pigtails or narrow colored trims!
    radius = max(2, min(3, int(round(max(h, w) * 0.0038))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    # Pad outside foreground with median foreground luma so silhouette edges don't trigger false ink against white paper
    fg_median_l = float(np.median(luma[foreground])) if foreground.any() else 70.0
    work_l = np.where(foreground, luma.astype(np.float32), fg_median_l)
    closed_l = cv2.morphologyEx(work_l, cv2.MORPH_CLOSE, kernel)
    dip = closed_l - work_l

    thresh = 11.2 / max(0.35, float(strength))
    # 1. Thin dark lineart strokes (low-to-moderate chroma)
    ink = foreground & (dip >= thresh) & (luma < 64.0) & (chroma < 40.0)
    # 2. Dark silhouette outline strokes right on the outer rim of pale/mid-tone parts
    inner_fg = ndimage.binary_erosion(foreground, iterations=max(2, radius))
    eroded_fill_l = cv2.dilate(np.where(inner_fg, work_l, 0.0), kernel)
    rim_ink = foreground & ~inner_fg & (eroded_fill_l - work_l >= thresh * 1.15) & (luma < 50.0) & (chroma < 32.0)
    ink = ink | rim_ink

    # Slight dilation ensures antialiased lineart halos are also replaced from pure interior fills
    ink = ndimage.binary_dilation(ink, structure=np.ones((3, 3), dtype=bool)) & foreground
    donor_safe = foreground & ~ndimage.binary_dilation(ink, iterations=1)
    if not donor_safe.any():
        donor_safe = foreground & ~ink
    if not donor_safe.any() or not ink.any():
        return rgb.copy(), np.zeros_like(foreground)

    # Nearest clean interior foreground donor followed by small masked bilateral smoothing
    _, nearest_idx = ndimage.distance_transform_edt(~donor_safe, return_distances=True, return_indices=True)
    filled = rgb.copy()
    filled[ink] = rgb[nearest_idx[0][ink], nearest_idx[1][ink]]
    blurred = cv2.bilateralFilter(filled, d=5, sigmaColor=20, sigmaSpace=4)
    filled[ink] = blurred[ink]
    return filled, ink


def l0_structure_smooth(
    rgb: np.ndarray,
    foreground: np.ndarray,
    strength: float = 0.042,
    kappa: float = 2.0,
    beta_max: float = 1e4,
) -> np.ndarray:
    """Fast FFT L0 gradient smoothing restricted inside character foreground."""
    # Fill exterior with nearest foreground pixel first so paper white never bleeds into character edges
    if foreground.any() and not foreground.all():
        _, idx = ndimage.distance_transform_edt(~foreground, return_distances=True, return_indices=True)
        padded = rgb[idx[0], idx[1]].astype(np.float32) / 255.0
    else:
        padded = rgb.astype(np.float32) / 255.0

    h, w = padded.shape[:2]
    wx = 2.0 * np.pi * np.fft.fftfreq(w)
    wy = 2.0 * np.pi * np.fft.fftfreq(h)
    denom_grad = (np.abs(np.exp(1j * wy) - 1.0) ** 2)[:, None] + (np.abs(np.exp(1j * wx) - 1.0) ** 2)[None, :]
    src_fft = fft.fft2(padded, axes=(0, 1))
    smooth = padded.copy()
    beta = max(2.0 * float(strength), 1e-4)

    while beta < beta_max:
        hx = np.roll(smooth, -1, axis=1) - smooth
        vy = np.roll(smooth, -1, axis=0) - smooth
        small = np.sum(hx * hx + vy * vy, axis=2) < (strength / beta)
        hx[small] = 0.0
        vy[small] = 0.0
        div = (np.roll(hx, 1, axis=1) - hx) + (np.roll(vy, 1, axis=0) - vy)
        smooth = np.real(
            fft.ifft2((src_fft + beta * fft.fft2(div, axes=(0, 1))) / (1.0 + beta * denom_grad[:, :, None]), axes=(0, 1))
        ).astype(np.float32)
        beta *= kappa

    result = np.clip( np.rint(smooth * 255.0), 0, 255 ).astype(np.uint8)
    result[~foreground] = 255
    return result


def preprocess_image(
    image: Image.Image,
    hub: ModelHub,
    *,
    working_side: int = 768,
    l0_strength: float = 0.042,
    ink_removal_strength: float = 1.0,
    user_mask: Image.Image | None = None,
) -> PreprocessedInput:
    rgb, alpha, orig_size, roi_box = resize_working(image, working_side)
    wh, ww = rgb.shape[:2]
    mask_arr: np.ndarray | None = None
    if user_mask is not None:
        mask_l = user_mask.convert("L")
        if roi_box != (0, 0, orig_size[0], orig_size[1]):
            mask_l = mask_l.crop(roi_box)
        mask_arr = np.asarray(mask_l.resize((ww, wh), Image.Resampling.NEAREST)) > 127

    foreground, fg_meta = isolate_character_foreground(rgb, alpha, hub, user_mask=mask_arr)
    ys, xs = np.nonzero(foreground)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    ink_free, ink_mask = erase_ink_lines(rgb, foreground, strength=ink_removal_strength)
    smooth = l0_structure_smooth(ink_free, foreground, strength=l0_strength)

    fg_meta["ink_erased_px"] = int(ink_mask.sum())
    fg_meta["ink_fraction"] = round(float(ink_mask.sum()) / max(1, int(foreground.sum())), 4)
    fg_meta["roi_box"] = list(roi_box)
    return PreprocessedInput(
        source_size=orig_size,
        working_size=(ww, wh),
        rgb=rgb,
        ink_free_rgb=ink_free,
        smooth_rgb=smooth,
        foreground=foreground,
        ink_mask=ink_mask,
        bbox=bbox,
        metadata=fg_meta,
        roi_box=roi_box,
    )

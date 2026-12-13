"""Stage 4: Exact shared-edge planar coverage and scale-adaptive straight-edge polygonalization.

By including label ``0`` (background paper canvas) in the planar coverage during simplification,
silhouette edges between large character parts and background become internal edges of two-polygon
subcoverages ``{part, 0}`` while T-junctions with fine accessories remain locked and crack-free.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import atan2, degrees, hypot
from typing import Any, Mapping, Sequence

import numpy as np
import shapely

from lcvg.config import RenderConfig
from lcvg.facets import RegionRecord

Point = tuple[float, float]
Ring = tuple[Point, ...]


class TopologyError(ValueError):
    """Raised when planar polygon coverage invariants fail."""


@dataclass(frozen=True, slots=True)
class PlanarCoverage:
    width: float
    height: float
    rings_by_label: dict[int, tuple[Ring, ...]]
    is_simplified: bool = False

    @property
    def foreground_labels(self) -> tuple[int, ...]:
        return tuple(sorted(k for k in self.rings_by_label if k > 0))

    def to_shapely(self, *, densify_grid: bool | None = None) -> dict[int, Any]:
        use_densify = (not self.is_simplified) if densify_grid is None else densify_grid
        return {
            label: _rings_to_geom(rings, densify_grid=use_densify)
            for label, rings in self.rings_by_label.items()
        }

    def is_valid(self, *, include_zero: bool = True) -> bool:
        geoms = self.to_shapely()
        keys = sorted(geoms) if include_zero else [k for k in sorted(geoms) if k > 0]
        if not keys:
            return False
        arr = np.asarray([geoms[k] for k in keys], dtype=object)
        return bool(np.all(shapely.is_valid(arr))) and bool(shapely.coverage_is_valid(arr))

    def scale_to(
        self,
        target_width: int,
        target_height: int,
        roi_box: tuple[int, int, int, int] | None = None,
    ) -> PlanarCoverage:
        rx0, ry0, rx1, ry1 = roi_box if roi_box is not None else (0, 0, target_width, target_height)
        roi_w = max(1.0, float(rx1 - rx0))
        roi_h = max(1.0, float(ry1 - ry0))
        if (
            rx0 == 0
            and ry0 == 0
            and abs(self.width - target_width) < 1e-6
            and abs(self.height - target_height) < 1e-6
            and abs(roi_w - target_width) < 1e-6
            and abs(roi_h - target_height) < 1e-6
        ):
            return self
        sx = roi_w / float(self.width)
        sy = roi_h / float(self.height)
        scaled = {
            label: tuple(
                tuple((round(rx0 + pt[0] * sx, 2), round(ry0 + pt[1] * sy, 2)) for pt in ring)
                for ring in rings
            )
            for label, rings in self.rings_by_label.items()
            if label > 0
        }
        return PlanarCoverage(float(target_width), float(target_height), scaled, is_simplified=True)


def _signed_area2(ring: Sequence[Point]) -> float:
    pts = np.asarray(ring, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _remove_collinear_grid(points: list[tuple[int, int]]) -> Ring:
    n = len(points)
    if n <= 3:
        return tuple((float(p[0]), float(p[1])) for p in points)
    out: list[Point] = []
    for i in range(n):
        prv = points[i - 1]
        cur = points[i]
        nxt = points[(i + 1) % n]
        dx1, dy1 = cur[0] - prv[0], cur[1] - prv[1]
        dx2, dy2 = nxt[0] - cur[0], nxt[1] - cur[1]
        if (dx1 * dy2 - dy1 * dx2) != 0 or (dx1 * dx2 + dy1 * dy2) <= 0:
            out.append((float(cur[0]), float(cur[1])))
    return tuple(out)


def _densify_grid_ring(ring: Ring) -> Ring:
    pts: list[Point] = []
    n = len(ring)
    for i in range(n):
        s = ring[i]
        e = ring[(i + 1) % n]
        dx, dy = e[0] - s[0], e[1] - s[1]
        axis_aligned = (abs(dx) < 1e-9) != (abs(dy) < 1e-9)
        integral = abs(s[0] - round(s[0])) < 1e-9 and abs(s[1] - round(s[1])) < 1e-9 and abs(e[0] - round(e[0])) < 1e-9 and abs(e[1] - round(e[1])) < 1e-9
        if not axis_aligned or not integral:
            pts.append(s)
            continue
        sx_i, sy_i = int(round(s[0])), int(round(s[1]))
        ex_i, ey_i = int(round(e[0])), int(round(e[1]))
        steps = abs(ex_i - sx_i) + abs(ey_i - sy_i)
        step_x = 0 if ex_i == sx_i else (1 if ex_i > sx_i else -1)
        step_y = 0 if ey_i == sy_i else (1 if ey_i > sy_i else -1)
        for k in range(steps):
            pts.append((float(sx_i + k * step_x), float(sy_i + k * step_y)))
    return tuple(pts)


def _rings_to_geom(rings: Sequence[Ring], *, densify_grid: bool) -> Any:
    if densify_grid:
        rings = tuple(_densify_grid_ring(r) for r in rings)
    outers = [r for r in rings if _signed_area2(r) > 0]
    holes = [r for r in rings if _signed_area2(r) < 0]
    if not outers:
        raise TopologyError("Region has no outer clockwise ring")
    outer_polys = [shapely.Polygon(r) for r in outers]
    hole_buckets: list[list[Ring]] = [[] for _ in outers]
    for hr in holes:
        hp = shapely.Polygon(hr)
        owners = [idx for idx, op in enumerate(outer_polys) if op.covers(hp)]
        if not owners:
            pt = hp.representative_point()
            owners = [idx for idx, op in enumerate(outer_polys) if op.covers(pt)]
        if owners:
            owner = min(owners, key=lambda idx: outer_polys[idx].area)
            hole_buckets[owner].append(hr)
    polys = [shapely.Polygon(shell, holes=hole_buckets[i]) for i, shell in enumerate(outers)]
    geom = polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)
    if not bool(shapely.is_valid(geom)):
        geom = shapely.make_valid(geom, method="structure")
        if geom.geom_type == "GeometryCollection":
            parts = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 0]
            geom = shapely.union_all(parts)
    return geom


def _geom_to_rings(geom: Any) -> tuple[Ring, ...]:
    if geom.is_empty:
        return ()
    polys = (geom,) if geom.geom_type == "Polygon" else tuple(geom.geoms) if geom.geom_type == "MultiPolygon" else ()
    rings: list[Ring] = []
    for poly in polys:
        ext = _clean_coords(poly.exterior.coords)
        if len(ext) >= 3:
            rings.append(ext if _signed_area2(ext) > 0 else tuple(reversed(ext)))
        for hole in poly.interiors:
            hr = _clean_coords(hole.coords)
            if len(hr) >= 3:
                rings.append(hr if _signed_area2(hr) < 0 else tuple(reversed(hr)))
    rings.sort(key=lambda r: -abs(_signed_area2(r)))
    return tuple(rings)


def _clean_coords(coords: Sequence[Sequence[float]]) -> Ring:
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    out: list[Point] = []
    for x, y in pts:
        rx, ry = round(float(x), 4), round(float(y), 4)
        if not out or (rx, ry) != out[-1]:
            out.append((rx, ry))
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return tuple(out)


def build_grid_coverage(label_map: np.ndarray) -> PlanarCoverage:
    """Fast vectorized boundary extraction from a 2D integer label map (including 0)."""
    labels = np.asarray(label_map, dtype=np.int32)
    h, w = labels.shape
    directed: dict[int, list[tuple[tuple[int, int], tuple[int, int]]]] = defaultdict(list)

    # Top and bottom image frame edges
    for x in range(w):
        top_lbl = int(labels[0, x])
        directed[top_lbl].append(((x, 0), (x + 1, 0)))
        bot_lbl = int(labels[h - 1, x])
        directed[bot_lbl].append(((x + 1, h), (x, h)))

    # Left and right image frame edges
    for y in range(h):
        left_lbl = int(labels[y, 0])
        directed[left_lbl].append(((0, y + 1), (0, y)))
        right_lbl = int(labels[y, w - 1])
        directed[right_lbl].append(((w, y), (w, y + 1)))

    # Interior horizontal grid lines (between row y-1 above and row y below)
    hy, hx = np.nonzero(labels[:-1, :] != labels[1:, :])
    above_vals = labels[hy, hx]
    below_vals = labels[hy + 1, hx]
    for y_i, x_i, ab, bl in zip(hy.tolist(), hx.tolist(), above_vals.tolist(), below_vals.tolist()):
        gy = y_i + 1
        # Clockwise in screen coords (x right, y down):
        # Region below walks eastward (x -> x+1); region above walks westward (x+1 -> x).
        directed[bl].append(((x_i, gy), (x_i + 1, gy)))
        directed[ab].append(((x_i + 1, gy), (x_i, gy)))

    # Interior vertical grid lines (between col x-1 left and col x right)
    vy, vx = np.nonzero(labels[:, :-1] != labels[:, 1:])
    left_vals = labels[vy, vx]
    right_vals = labels[vy, vx + 1]
    for y_i, x_i, lf, rt in zip(vy.tolist(), vx.tolist(), left_vals.tolist(), right_vals.tolist()):
        gx = x_i + 1
        # Left region walks southward (y -> y+1); right region walks northward (y+1 -> y).
        directed[lf].append(((gx, y_i), (gx, y_i + 1)))
        directed[rt].append(((gx, y_i + 1), (gx, y_i)))

    rings_by_label: dict[int, tuple[Ring, ...]] = {}
    dir_code = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
    turn_prio = {1: 0, 0: 1, 3: 2, 2: 3}  # right turn first keeps diagonal pinch separate

    for lbl, edge_list in directed.items():
        unused = set(edge_list)
        outgoing: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for s, e in unused:
            outgoing[s].append(e)
        rings: list[Ring] = []
        while unused:
            s0, e0 = min(unused)
            unused.remove((s0, e0))
            chain = [s0, e0]
            prv, cur = s0, e0
            while cur != s0:
                cands = [nxt for nxt in outgoing[cur] if (cur, nxt) in unused]
                if not cands:
                    raise TopologyError(f"Unclosed grid boundary for label {lbl} at {cur}")
                if len(cands) == 1:
                    nxt = cands[0]
                else:
                    in_d = dir_code[(cur[0] - prv[0], cur[1] - prv[1])]
                    nxt = min(
                        cands,
                        key=lambda c: (turn_prio[(dir_code[(c[0] - cur[0], c[1] - cur[1])] - in_d) % 4], c),
                    )
                unused.remove((cur, nxt))
                chain.append(nxt)
                prv, cur = cur, nxt
            ring = _remove_collinear_grid(chain[:-1])
            if len(ring) >= 3 and abs(_signed_area2(ring)) > 0:
                rings.append(ring)
        rings.sort(key=lambda r: -abs(_signed_area2(r)))
        rings_by_label[int(lbl)] = tuple(rings)

    return PlanarCoverage(float(w), float(h), rings_by_label)


def _collapse_degree2_vertices(
    coverage: PlanarCoverage,
    *,
    collinear_turn_deg: float,
    short_edge_px: float,
    max_tri_area_px: float,
) -> PlanarCoverage:
    """Collapse shared degree-2 vertices that are nearly collinear or form tiny staircase wedges,
    with strict GEOS coverage rollback if any collapsed vertex causes self-intersection.
    """
    edge_counts: dict[tuple[Point, Point], int] = defaultdict(int)
    neighbors: dict[Point, set[Point]] = defaultdict(set)
    occ: dict[Point, int] = defaultdict(int)
    canvas_corners = {(0.0, 0.0), (coverage.width, 0.0), (coverage.width, coverage.height), (0.0, coverage.height)}

    for rings in coverage.rings_by_label.values():
        for ring in rings:
            n = len(ring)
            for i, pt in enumerate(ring):
                occ[pt] += 1
                nxt = ring[(i + 1) % n]
                key = (pt, nxt) if pt <= nxt else (nxt, pt)
                edge_counts[key] += 1
                neighbors[pt].add(nxt)
                neighbors[nxt].add(pt)

    candidates: list[tuple[float, Point, Point, Point]] = []
    for pt, adj in neighbors.items():
        if pt in canvas_corners or len(adj) != 2 or occ[pt] != 2:
            continue
        a, b = tuple(adj)
        ka = (a, pt) if a <= pt else (pt, a)
        kb = (pt, b) if pt <= b else (b, pt)
        if edge_counts[ka] != 2 or edge_counts[kb] != 2:
            continue
        len_a = hypot(pt[0] - a[0], pt[1] - a[1])
        len_b = hypot(b[0] - pt[0], b[1] - pt[1])
        v1 = (pt[0] - a[0], pt[1] - a[1])
        v2 = (b[0] - pt[0], b[1] - pt[1])
        turn = abs(degrees(atan2(v1[0] * v2[1] - v1[1] * v2[0], v1[0] * v2[0] + v1[1] * v2[1])))
        tri_area = 0.5 * abs((a[0] - pt[0]) * (b[1] - pt[1]) - (a[1] - pt[1]) * (b[0] - pt[0]))

        # Lock acute sculptural corners (sharp V-bang tips, hair points, bow corners, skirt tips)!
        if turn >= 54.0 and min(len_a, len_b) >= max(3.5, 0.35 * short_edge_px):
            continue

        is_near_collinear = turn <= collinear_turn_deg and tri_area <= max_tri_area_px * 2.4
        is_short_wedge = min(len_a, len_b) <= short_edge_px and turn < 50.0 and tri_area <= max_tri_area_px * 1.4
        if is_near_collinear or is_short_wedge:
            candidates.append((tri_area, pt, a, b))

    if not candidates:
        return coverage

    # Select independent set (no two collapsed vertices adjacent)
    candidates.sort(key=lambda item: item[0])
    chosen: set[Point] = set()
    blocked: set[Point] = set()
    for _, pt, a, b in candidates:
        if pt in blocked or a in blocked or b in blocked:
            continue
        chosen.add(pt)
        blocked.update((pt, a, b))

    def try_remove(base: PlanarCoverage, pts_to_drop: set[Point]) -> PlanarCoverage | None:
        if not pts_to_drop:
            return base
        new_rings_map: dict[int, tuple[Ring, ...]] = {}
        for lbl, rings in base.rings_by_label.items():
            updated_rings: list[Ring] = []
            for ring in rings:
                kept_pts = tuple(p for p in ring if p not in pts_to_drop)
                if len(kept_pts) < 3 or abs(_signed_area2(kept_pts)) < 1e-4:
                    return None
                updated_rings.append(kept_pts)
            new_rings_map[lbl] = tuple(updated_rings)
        trial = PlanarCoverage(base.width, base.height, new_rings_map, is_simplified=base.is_simplified)
        try:
            if trial.is_valid(include_zero=(0 in trial.rings_by_label)):
                return trial
        except Exception:
            return None
        return None

    ordered_pts = sorted(chosen)
    current = coverage

    def apply_bisect(subset: list[Point]) -> None:
        nonlocal current
        if not subset:
            return
        res = try_remove(current, set(subset))
        if res is not None:
            current = res
            return
        if len(subset) == 1:
            return
        mid = len(subset) // 2
        apply_bisect(subset[:mid])
        apply_bisect(subset[mid:])

    apply_bisect(ordered_pts)
    return current


def polygonize_facets(
    region_map: np.ndarray,
    records: Mapping[int, RegionRecord],
    bbox: tuple[int, int, int, int],
    cfg: RenderConfig,
) -> tuple[PlanarCoverage, dict[str, Any]]:
    """Convert planar raster labels into crisp, crack-free straight-edge polygon coverage."""
    raw_cov = build_grid_coverage(region_map)
    x0, y0, x1, y1 = bbox
    char_diag = float(hypot(max(1, x1 - x0), max(1, y1 - y0)))

    tol_fine = max(2.2, round(char_diag * cfg.polygon_fine_tol_ratio, 2))
    tol_main = max(tol_fine + 1.5, round(char_diag * cfg.polygon_main_tol_ratio, 2))
    tol_silhouette = max(tol_fine, round(0.76 * tol_main, 2))

    # Step 1: Global synchronous silhouette + interior polygonalization (eliminates all pixel staircases!)
    geoms_0 = raw_cov.to_shapely(densify_grid=True)
    labels_order = sorted(geoms_0)
    arr_0 = np.asarray([geoms_0[k] for k in labels_order], dtype=object)
    simplified_base = shapely.coverage_simplify(arr_0, tolerance=tol_silhouette, simplify_boundary=False)
    if not (bool(np.all(shapely.is_valid(simplified_base))) and bool(shapely.coverage_is_valid(simplified_base))):
        simplified_base = shapely.coverage_simplify(arr_0, tolerance=tol_fine, simplify_boundary=False)

    current_geoms = {lbl: simplified_base[i] for i, lbl in enumerate(labels_order)}

    # Build static region adjacency set from grid label_map so validation only checks local neighbors!
    adj_map: dict[int, set[int]] = defaultdict(set)
    for a_arr, b_arr in ((region_map[:, :-1], region_map[:, 1:]), (region_map[:-1, :], region_map[1:, :])):
        diff = a_arr != b_arr
        if diff.any():
            pairs = np.unique(
                np.stack([np.minimum(a_arr[diff], b_arr[diff]), np.maximum(a_arr[diff], b_arr[diff])], axis=1),
                axis=0,
            )
            for u, v in pairs.tolist():
                adj_map[int(u)].add(int(v))
                adj_map[int(v)].add(int(u))

    # Step 2: Pairwise coarse polygonal simplification for non-protected major parts
    coarse_targets = {
        rid
        for rid, rec in records.items()
        if not rec.protect_fine and rid in current_geoms
    }
    coarse_pairs_applied = 0
    if coarse_targets and tol_main > tol_silhouette + 0.5:
        processed_pairs: set[tuple[int, int]] = set()
        for target in sorted(coarse_targets):
            for other in sorted(adj_map.get(target, ())):
                other_is_fine = other > 0 and records.get(other, RegionRecord(other, 0, 1, "", "", 0, True)).protect_fine
                if other_is_fine or other not in current_geoms:
                    continue
                pair = (min(target, other), max(target, other))
                if pair in processed_pairs:
                    continue
                processed_pairs.add(pair)
                sub_arr = np.asarray([current_geoms[pair[0]], current_geoms[pair[1]]], dtype=object)
                if not bool(shapely.coverage_is_valid(sub_arr)):
                    continue
                sub_simp = shapely.coverage_simplify(sub_arr, tolerance=tol_main, simplify_boundary=False)
                if (
                    bool(np.all(shapely.is_valid(sub_simp)))
                    and bool(shapely.coverage_is_valid(sub_simp))
                    and not sub_simp[0].is_empty
                    and not sub_simp[1].is_empty
                ):
                    backup_a, backup_b = current_geoms[pair[0]], current_geoms[pair[1]]
                    current_geoms[pair[0]], current_geoms[pair[1]] = sub_simp[0], sub_simp[1]
                    local_ids = sorted({pair[0], pair[1]} | adj_map[pair[0]] | adj_map[pair[1]])
                    local_arr = np.asarray([current_geoms[k] for k in local_ids if k in current_geoms], dtype=object)
                    if bool(shapely.coverage_is_valid(local_arr)):
                        coarse_pairs_applied += 1
                    else:
                        current_geoms[pair[0]], current_geoms[pair[1]] = backup_a, backup_b

    # Validate overall coverage; fallback cleanly to base-simplified if any global edge anomaly occurred
    test_arr = np.asarray([current_geoms[k] for k in labels_order], dtype=object)
    if not (bool(np.all(shapely.is_valid(test_arr))) and bool(shapely.coverage_is_valid(test_arr))):
        current_geoms = {lbl: simplified_base[i] for i, lbl in enumerate(labels_order)}

    rings_map = {
        lbl: _geom_to_rings(geom)
        for lbl, geom in current_geoms.items()
        if not geom.is_empty
    }
    cov = PlanarCoverage(raw_cov.width, raw_cov.height, rings_map, is_simplified=True)

    # Step 3: Multi-pass corner-locked degree-2 straightening into long sculptural origami chords
    fg_area = float(np.count_nonzero(region_map > 0))
    for _ in range(4):
        prev_verts = sum(len(r) for rings in cov.rings_by_label.values() for r in rings)
        cov = _collapse_degree2_vertices(
            cov,
            collinear_turn_deg=cfg.collinear_turn_deg,
            short_edge_px=char_diag * cfg.short_edge_diag_ratio,
            max_tri_area_px=max(14.0, fg_area * 0.0012),
        )
        new_verts = sum(len(r) for rings in cov.rings_by_label.values() for r in rings)
        if new_verts >= prev_verts:
            break

    # Compute clean geometry statistics on foreground polygons
    fg_cov = PlanarCoverage(cov.width, cov.height, {k: v for k, v in cov.rings_by_label.items() if k > 0}, is_simplified=True)
    stats = compute_geometry_stats(fg_cov)
    stats.update(
        tol_fine_px=tol_fine,
        tol_main_px=tol_main,
        coarse_pairs_applied=coarse_pairs_applied,
        coverage_valid=fg_cov.is_valid(include_zero=False),
    )
    return fg_cov, stats


def compute_geometry_stats(coverage: PlanarCoverage) -> dict[str, Any]:
    diag = hypot(coverage.width, coverage.height)
    edge_lengths: list[float] = []
    vertices = 0
    ring_count = 0
    for lbl in coverage.foreground_labels:
        for ring in coverage.rings_by_label[lbl]:
            pts = np.asarray(ring, dtype=np.float64)
            if len(pts) < 3:
                continue
            ring_count += 1
            vertices += len(pts)
            segs = np.roll(pts, -1, axis=0) - pts
            lens = np.hypot(segs[:, 0], segs[:, 1])
            edge_lengths.extend(lens.tolist())
    arr = np.asarray(edge_lengths) if edge_lengths else np.zeros(1)
    long_thr = 0.035 * diag
    return {
        "region_count": len(coverage.foreground_labels),
        "ring_count": ring_count,
        "vertex_count": vertices,
        "median_edge_px": round(float(np.median(arr)), 2),
        "long_edge_length_share": round(float(arr[arr >= long_thr].sum() / max(1e-6, arr.sum())), 4),
    }

"""End-to-end orchestrator with a shared perception cache and preset synthesis.

Input files are strictly read-only. Outputs are written to explicit output paths
without modifying source assets or leaving temporary directories behind.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from lcvg.config import (
    LAYER_SPECS,
    OUTPUT_DIR,
    PERCEPTION_L0_STRENGTH,
    WORK_DIR,
    RenderConfig,
    resolve_config,
)
from lcvg.facets import build_planar_facets
from lcvg.geometry import polygonize_facets
from lcvg.models import GLOBAL_HUB, ModelHub
from lcvg.palette import assign_graphic_palette
from lcvg.preprocess import PreprocessedInput, l0_structure_smooth, preprocess_image
from lcvg.semantics import SemanticParse, parse_character_semantics
from lcvg.svg_export import export_layered_svg, render_coverage_png

CACHE_SCHEMA_VERSION = "v13"


def _publish_cache_file(path: Path, data: bytes) -> None:
    pending = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    pending.write_bytes(data)
    pending.replace(path)


@dataclass(frozen=True, slots=True)
class RenderResult:
    work_id: str
    preset: str
    width: int
    height: int
    svg: str
    neutral_svg: str
    preview: Image.Image
    neutral_preview: Image.Image
    layers_summary: list[dict[str, Any]]
    stats: dict[str, Any]

    def save_bundle(self, out_dir: Path, stem: str = "character") -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        svg_path = out_dir / f"{stem}.svg"
        neutral_svg_path = out_dir / f"{stem}-neutral.svg"
        png_path = out_dir / f"{stem}.png"
        neutral_png_path = out_dir / f"{stem}-neutral.png"
        meta_path = out_dir / f"{stem}-manifest.json"

        svg_path.write_text(self.svg, encoding="utf-8")
        neutral_svg_path.write_text(self.neutral_svg, encoding="utf-8")
        self.preview.save(png_path, format="PNG", optimize=True)
        self.neutral_preview.save(neutral_png_path, format="PNG", optimize=True)
        meta_path.write_text(
            json.dumps(
                {
                    "work_id": self.work_id,
                    "preset": self.preset,
                    "size": [self.width, self.height],
                    "layers": self.layers_summary,
                    "stats": self.stats,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return {
            "svg": svg_path,
            "neutral_svg": neutral_svg_path,
            "png": png_path,
            "neutral_png": neutral_png_path,
            "manifest": meta_path,
        }


class CharacterVectorPipeline:
    """High-speed, cache-backed layered character vectorization pipeline."""

    def __init__(
        self,
        hub: ModelHub = GLOBAL_HUB,
        work_dir: Path = WORK_DIR,
        output_dir: Path = OUTPUT_DIR,
    ) -> None:
        self.hub = hub
        self.work_dir = Path(work_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_bytes_id(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    def _cache_folder(self, work_id: str) -> Path:
        return self.work_dir / work_id

    def _perception_cache_path(self, work_id: str, cfg: RenderConfig) -> Path:
        profile = (cfg.working_side, cfg.ink_removal_strength, cfg.preserve_accessories, cfg.use_sam2)
        signature = hashlib.sha256(json.dumps(profile).encode("ascii")).hexdigest()[:16]
        return self._cache_folder(work_id) / f"perception-{CACHE_SCHEMA_VERSION}-{signature}.npz"

    def has_perception_cache(self, work_id: str) -> bool:
        return self._perception_cache_path(work_id, resolve_config()).is_file()

    def _save_perception_cache(
        self,
        work_id: str,
        raw_bytes: bytes | None,
        ext: str,
        prep: PreprocessedInput,
        sem: SemanticParse,
        cfg: RenderConfig,
    ) -> None:
        cache_path = self._perception_cache_path(work_id, cfg)
        folder = cache_path.parent
        folder.mkdir(parents=True, exist_ok=True)
        if raw_bytes is not None:
            src_file = folder / f"source.{ext}"
            if not src_file.is_file():
                _publish_cache_file(src_file, raw_bytes)

        meta = {
            "source_size": list(prep.source_size),
            "working_size": list(prep.working_size),
            "roi_box": list(prep.roi_box) if prep.roi_box is not None else [0, 0, prep.source_size[0], prep.source_size[1]],
            "bbox": list(prep.bbox),
            "head_box": list(sem.head_box),
            "part_layer": {str(k): int(v) for k, v in sem.part_layer.items()},
            "part_kind": {str(k): str(v) for k, v in sem.part_kind.items()},
            "preprocess_meta": prep.metadata,
            "semantic_meta": sem.metadata,
        }
        pose_arr = sem.pose_keypoints if sem.pose_keypoints is not None else np.empty((0, 3), dtype=np.float32)
        with io.BytesIO() as buffer:
            np.savez_compressed(
                buffer,
                metadata=json.dumps(meta, ensure_ascii=False),
                rgb=prep.rgb,
                ink_free_rgb=prep.ink_free_rgb,
                smooth_rgb=prep.smooth_rgb,
                foreground=prep.foreground,
                ink_mask=prep.ink_mask,
                layer_map=sem.layer_map,
                part_instances=sem.part_instances,
                face_mask=sem.face_mask,
                face_skin_lab=sem.face_skin_lab,
                pose_keypoints=pose_arr,
            )
            _publish_cache_file(cache_path, buffer.getvalue())

    def _load_perception_cache(self, work_id: str, cfg: RenderConfig) -> tuple[PreprocessedInput, SemanticParse] | None:
        try:
            data = self._perception_cache_path(work_id, cfg).read_bytes()
            with np.load(io.BytesIO(data), allow_pickle=False) as pack:
                meta = json.loads(pack["metadata"].item())
                pose = pack["pose_keypoints"]
                prep = PreprocessedInput(
                    source_size=tuple(meta["source_size"]),
                    working_size=tuple(meta["working_size"]),
                    rgb=pack["rgb"],
                    ink_free_rgb=pack["ink_free_rgb"],
                    smooth_rgb=pack["smooth_rgb"],
                    foreground=pack["foreground"],
                    ink_mask=pack["ink_mask"],
                    bbox=tuple(meta["bbox"]),
                    metadata=meta["preprocess_meta"],
                    roi_box=tuple(meta["roi_box"]) if "roi_box" in meta else None,
                )
                sem = SemanticParse(
                    layer_map=pack["layer_map"],
                    part_instances=pack["part_instances"],
                    part_layer={int(k): int(v) for k, v in meta["part_layer"].items()},
                    part_kind={int(k): str(v) for k, v in meta["part_kind"].items()},
                    face_mask=pack["face_mask"],
                    face_skin_lab=pack["face_skin_lab"],
                    pose_keypoints=pose if pose.size > 0 else None,
                    head_box=tuple(meta["head_box"]),
                    metadata=meta["semantic_meta"],
                )
        except (OSError, ValueError, KeyError, BadZipFile):
            return None
        return prep, sem

    def run_bytes(
        self,
        payload: bytes,
        config: RenderConfig | None = None,
        *,
        use_cache: bool = True,
        auto_download: bool | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RenderResult:
        cfg = config or resolve_config("standard")
        work_id = self.compute_bytes_id(payload)
        with Image.open(io.BytesIO(payload)) as opened:
            ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}.get(opened.format or "", "png")
            opened.load()
            image = opened.copy()
        return self._execute(
            work_id,
            image,
            payload,
            ext,
            cfg,
            use_cache=use_cache,
            auto_download=auto_download,
            progress_cb=progress_cb,
        )

    def run_file(
        self,
        source_path: str | Path,
        config: RenderConfig | None = None,
        *,
        use_cache: bool = True,
        auto_download: bool | None = None,
        user_mask_path: str | Path | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RenderResult:
        path = Path(source_path).resolve()
        raw_bytes = path.read_bytes()
        mask_bytes = Path(user_mask_path).read_bytes() if user_mask_path else b""
        work_id = hashlib.sha256(raw_bytes + mask_bytes).hexdigest()
        cfg = config or resolve_config("standard")
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}.get(opened.format or "", path.suffix.lstrip(".") or "png")
            opened.load()
            image = opened.copy()
        user_mask = Image.open(io.BytesIO(mask_bytes)).copy() if mask_bytes else None
        return self._execute(
            work_id,
            image,
            raw_bytes,
            ext,
            cfg,
            use_cache=use_cache and user_mask is None,
            auto_download=auto_download,
            user_mask=user_mask,
            progress_cb=progress_cb,
        )

    def restylize_cached(
        self,
        work_id: str,
        config: RenderConfig,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RenderResult:
        t0 = time.perf_counter()
        cached = self._load_perception_cache(work_id, config)
        if cached is None:
            # Fallback to stored source image if present
            folder = self._cache_folder(work_id)
            sources = list(folder.glob("source.*"))
            if not sources:
                raise FileNotFoundError(f"未找到作品缓存 {work_id}，请重新上传原图。")
            return self.run_file(sources[0], config, use_cache=True, progress_cb=progress_cb)
        prep, sem = cached
        return self._synthesize_from_perception(work_id, prep, sem, config, t0, cache_hit=True, progress_cb=progress_cb)

    def _execute(
        self,
        work_id: str,
        image: Image.Image,
        raw_bytes: bytes | None,
        ext: str,
        cfg: RenderConfig,
        *,
        use_cache: bool = True,
        auto_download: bool | None = None,
        user_mask: Image.Image | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RenderResult:
        t0 = time.perf_counter()
        cached = self._load_perception_cache(work_id, cfg) if use_cache else None
        if cached is not None:
            prep, sem = cached
            return self._synthesize_from_perception(work_id, prep, sem, cfg, t0, cache_hit=True, progress_cb=progress_cb)

        self.hub.ensure_models(
            include_optional=True,
            include_sam2=None if cfg.use_sam2 else False,
            auto_download=auto_download,
            progress_cb=progress_cb,
        )

        if progress_cb:
            progress_cb("正在分离角色前景并消融线稿…")
        prep = preprocess_image(
            image,
            self.hub,
            working_side=cfg.working_side,
            l0_strength=PERCEPTION_L0_STRENGTH,
            ink_removal_strength=cfg.ink_removal_strength,
            user_mask=user_mask,
        )

        if progress_cb:
            progress_cb("正在解析八层角色语义与空白脸…")
        sem = parse_character_semantics(
            prep,
            self.hub,
            preserve_accessories=cfg.preserve_accessories,
            use_sam2=cfg.use_sam2,
        )

        if use_cache:
            self._save_perception_cache(work_id, raw_bytes, ext, prep, sem, cfg)

        return self._synthesize_from_perception(work_id, prep, sem, cfg, t0, cache_hit=False, progress_cb=progress_cb)

    def _synthesize_from_perception(
        self,
        work_id: str,
        prep: PreprocessedInput,
        sem: SemanticParse,
        cfg: RenderConfig,
        t0: float,
        *,
        cache_hit: bool,
        progress_cb: Callable[[str], None] | None = None,
    ) -> RenderResult:
        t_geom_start = time.perf_counter()
        if progress_cb:
            progress_cb("正在构造部件切面与直边多边形网格…")
        if cfg.l0_strength != PERCEPTION_L0_STRENGTH:
            prep = replace(
                prep,
                smooth_rgb=l0_structure_smooth(prep.ink_free_rgb, prep.foreground, strength=cfg.l0_strength),
            )
        facet_plan = build_planar_facets(prep, sem, cfg)
        work_cov, geom_stats = polygonize_facets(
            facet_plan.region_map,
            facet_plan.records,
            prep.bbox,
            cfg,
        )

        if progress_cb:
            progress_cb("正在计算角色色板与邻接对比度…")
        palette = assign_graphic_palette(
            prep,
            sem,
            facet_plan.region_map,
            facet_plan.records,
            cfg,
        )

        orig_w, orig_h = prep.source_size
        final_cov = work_cov.scale_to(orig_w, orig_h, roi_box=prep.roi_box)

        if progress_cb:
            progress_cb("正在导出分层 SVG 与抗锯齿预览…")
        svg = export_layered_svg(
            final_cov,
            facet_plan.records,
            palette.color_by_region,
            cfg,
            is_neutral_proof=False,
        )
        neutral_svg = export_layered_svg(
            final_cov,
            facet_plan.records,
            palette.neutral_by_region,
            cfg,
            is_neutral_proof=True,
        )
        preview = render_coverage_png(
            final_cov,
            facet_plan.records,
            palette.color_by_region,
            cfg,
            scale=2,
            is_neutral_proof=False,
        )
        neutral_preview = render_coverage_png(
            final_cov,
            facet_plan.records,
            palette.neutral_by_region,
            cfg,
            scale=2,
            is_neutral_proof=True,
        )

        # Summarize active semantic layers for UI & manifest
        layers_summary: list[dict[str, Any]] = []
        for spec in LAYER_SPECS:
            rids = [
                rid
                for rid in final_cov.foreground_labels
                if facet_plan.records.get(rid) and facet_plan.records[rid].layer_key == spec.key
            ]
            if not rids:
                continue
            swatches = sorted({f"#{c[0]:02X}{c[1]:02X}{c[2]:02X}" for c in (palette.color_by_region[r] for r in rids)})
            layers_summary.append(
                {
                    "key": spec.key,
                    "svg_id": spec.svg_id,
                    "label_zh": spec.label_zh,
                    "region_count": len(rids),
                    "swatches": swatches,
                }
            )

        elapsed_total = round(time.perf_counter() - t0, 3)
        elapsed_synth = round(time.perf_counter() - t_geom_start, 3)
        stats = {
            "elapsed_seconds": elapsed_total,
            "synthesis_seconds": elapsed_synth,
            "perception_cached": cache_hit,
            "render_config": cfg.to_dict(),
            **prep.metadata,
            **sem.metadata,
            **facet_plan.metadata,
            **geom_stats,
            **palette.metadata,
        }

        return RenderResult(
            work_id=work_id,
            preset=cfg.preset,
            width=orig_w,
            height=orig_h,
            svg=svg,
            neutral_svg=neutral_svg,
            preview=preview,
            neutral_preview=neutral_preview,
            layers_summary=layers_summary,
            stats=stats,
        )

    def storage_info(self) -> dict[str, Any]:
        def _dir_stats(folder: Path) -> dict[str, Any]:
            if not folder.is_dir():
                return {"path": str(folder), "files": 0, "megabytes": 0.0}
            files = [p for p in folder.rglob("*") if p.is_file()]
            total_b = sum(p.stat().st_size for p in files)
            return {
                "path": str(folder),
                "files": len(files),
                "megabytes": round(total_b / (1024 * 1024), 2),
            }

        return {
            "work_cache": _dir_stats(self.work_dir),
            "outputs": _dir_stats(self.output_dir),
            "cached_characters": len({p.parent for p in self.work_dir.glob(f"*/perception-{CACHE_SCHEMA_VERSION}-*.npz")}),
        }

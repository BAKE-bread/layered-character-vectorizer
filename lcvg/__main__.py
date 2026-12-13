"""Command-line entrypoint for `python -m lcvg`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from PIL import Image

from lcvg.config import OUTPUT_DIR, PRESETS, resolve_config
from lcvg.evaluate import save_montage, verify_layered_svg
from lcvg.models import GLOBAL_HUB
from lcvg.pipeline import CharacterVectorPipeline


def _parse_hex_rgb(value: str) -> tuple[int, int, int]:
    clean = value.strip().lstrip("#")
    if len(clean) != 6:
        raise argparse.ArgumentTypeError(f"背景色应为 6 位十六进制，收到: {value}")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lcvg",
        description="纸形 PaperCut · 分层角色矢量化工具 (Layered Character Vectorizer)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. render: single image -> SVG + PNG + Neutral proof
    p_render = sub.add_parser("render", help="将单张角色图像转换为分层 SVG 与预览图")
    p_render.add_argument("source", type=Path, help="输入图像路径 (PNG/JPG/WebP)")
    p_render.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR / "single", help="输出目录")
    p_render.add_argument("--preset", choices=list(PRESETS), default="standard", help="设计抽象档位")
    p_render.add_argument("--regions", type=int, help="目标多边形区域预算上限")
    p_render.add_argument("--tolerance", type=float, help="主轮廓折线简化比例 (例如 0.012)")
    p_render.add_argument("--background", type=_parse_hex_rgb, help="背景纸色，例如 #FAF7F0")
    p_render.add_argument("--transparent", action="store_true", help="输出透明底 SVG 与 PNG")
    p_render.add_argument("--mask", type=Path, help="可选外部前景灰度蒙版")
    p_render.add_argument("--no-sam2", action="store_true", help="跳过 SAM 2.1 边界精修以加速 CPU 推理")
    p_render.add_argument("--no-cache", action="store_true", help="忽略并跳过 work/ 缓存")

    # 2. batch: read-only directory/list -> output bundles + comparison montage
    p_batch = sub.add_parser("batch", help="批量转换多张角色图并生成总览对照图（不修改原文件）")
    p_batch.add_argument("inputs", nargs="+", type=Path, help="输入文件或文件夹列表")
    p_batch.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR / "batch", help="批量输出目录")
    p_batch.add_argument("--presets", nargs="+", choices=list(PRESETS), default=["standard"], help="同时导出的预设列表")
    p_batch.add_argument("--no-sam2", action="store_true")

    # 3. check: model & storage readiness
    sub.add_parser("check", help="检查本地模型就绪状态、硬件加速与缓存目录")

    # 4. serve: launch local Web Studio
    p_serve = sub.add_parser("serve", help="启动本地角色分层矢量工作台")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7870)
    p_serve.add_argument("--no-browser", action="store_true")

    return parser


def _collect_images(paths: Sequence[Path]) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    found: list[Path] = []
    for p in paths:
        if p.is_file() and p.suffix.lower() in exts:
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts))
    return found


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipe = CharacterVectorPipeline()

    if args.command == "check":
        info = {
            "models": GLOBAL_HUB.readiness().to_dict(),
            "storage": pipe.storage_info(),
        }
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.command == "render":
        cfg = resolve_config(
            args.preset,
            target_regions=args.regions,
            polygon_main_tol_ratio=args.tolerance,
            background_rgb=args.background,
            transparent_background=True if args.transparent else None,
            use_sam2=False if args.no_sam2 else None,
        )
        res = pipe.run_file(
            args.source,
            cfg,
            use_cache=not args.no_cache,
            user_mask_path=args.mask,
            progress_cb=lambda msg: print(f"[lcvg] {msg}", file=sys.stderr),
        )
        saved = res.save_bundle(args.output_dir, stem=f"{args.source.stem}-{cfg.preset}")
        svg_check = verify_layered_svg(res.svg)
        print(
            json.dumps(
                {
                    "svg": str(saved["svg"]),
                    "png": str(saved["png"]),
                    "neutral_svg": str(saved["neutral_svg"]),
                    "stats": res.stats,
                    "svg_verification": svg_check,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "batch":
        files = _collect_images(args.inputs)
        if not files:
            print("未找到输入图片文件。", file=sys.stderr)
            return 1
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        montage_rows = []
        summary = []
        stem_counts: dict[str, int] = {}
        for f in files:
            stem_counts[f.stem] = stem_counts.get(f.stem, 0) + 1

        for idx, fpath in enumerate(files, start=1):
            print(f"[{idx}/{len(files)}] {fpath.name} ...", flush=True)
            raw_id = pipe.compute_bytes_id(fpath.read_bytes())[:8]
            out_folder_name = f"{fpath.stem}-{raw_id}" if stem_counts[fpath.stem] > 1 else fpath.stem
            item_summary: dict[str, object] = {
                "file": fpath.name,
                "source": str(fpath),
                "hash_prefix": raw_id,
                "status": "ok",
                "variants": {},
            }
            try:
                with Image.open(fpath) as src_im:
                    src_copy = src_im.copy()
                cols: list[tuple[str, Image.Image]] = [("Source", src_copy)]

                for p_idx, preset_name in enumerate(args.presets):
                    cfg = resolve_config(preset_name, use_sam2=False if args.no_sam2 else None)
                    res = pipe.run_file(fpath, cfg, use_cache=True)
                    saved = res.save_bundle(out_root / out_folder_name, stem=preset_name)
                    cols.append((preset_name.capitalize(), res.preview))
                    if p_idx == 0:
                        cols.append(("Neutral", res.neutral_preview))
                    check = verify_layered_svg(res.svg)
                    item_summary["variants"][preset_name] = {  # type: ignore[index]
                        "svg": str(saved["svg"]),
                        "elapsed_s": res.stats["elapsed_seconds"],
                        "regions": res.stats["region_count"],
                        "vertices": res.stats["vertex_count"],
                        "colors": res.stats["unique_colors"],
                        "layers": check["semantic_group_count"],
                    }
                montage_rows.append((out_folder_name[:22], cols))
            except Exception as exc:
                item_summary["status"] = "failed"
                item_summary["error"] = str(exc)
                print(f"  [!] 跳过失败项 {fpath.name}: {exc}", file=sys.stderr)
            summary.append(item_summary)

        if montage_rows:
            montage_path = save_montage(montage_rows, out_root / "comparison_montage.jpg")
            print(f"Batch complete. Montage: {montage_path}")
        (out_root / "batch_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return 0 if any(item["status"] == "ok" for item in summary) else 1

    if args.command == "serve":
        from lcvg.server import run_server

        return run_server(host=args.host, port=args.port, open_browser=not args.no_browser)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

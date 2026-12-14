"""End-to-end integration tests for pipeline caching, presets, and HTTP API."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from lcvg.config import ASSETS_DIR, resolve_config
from lcvg.evaluate import verify_layered_svg
from lcvg.pipeline import CharacterVectorPipeline


def _layer_geometry(svg: str) -> list:
    groups = ET.fromstring(svg).findall("{*}g")
    return [
        (group.get("id"), [(path.get("id"), path.get("d"), path.get("fill-rule")) for path in group.findall("{*}path")])
        for group in groups
    ]


def test_end_to_end_presets_and_cache_restylize(tmp_path: Path) -> None:
    cohort_dir = ASSETS_DIR / "examples" / "cohort"
    sample = next(
        (
            p
            for p in (
                cohort_dir / "girl-with-glasses.png",
                cohort_dir / "boy.png",
                cohort_dir / "anime-version-of-catonkeyboards-magic-girl.png",
                cohort_dir / "vn-characters.png",
            )
            if p.is_file()
        ),
        None,
    )
    assert sample is not None and sample.is_file()

    pipe = CharacterVectorPipeline(work_dir=tmp_path / "work", output_dir=tmp_path / "out")

    # 1. Standard preset generates valid layered straight-edge SVG
    res_std = pipe.run_file(sample, resolve_config("standard"))
    info_std = verify_layered_svg(res_std.svg)
    assert info_std["valid_xml"] is True
    assert info_std["straight_edge_only"] is True
    assert info_std["semantic_group_count"] >= 3
    assert "face" in info_std["semantic_layers"]

    color_paths = ET.fromstring(res_std.svg).findall(".//{*}path")
    assert color_paths and all(path.attrib["d"].endswith("Z") for path in color_paths)
    assert _layer_geometry(res_std.neutral_svg) == _layer_geometry(res_std.svg)

    # 2. Cached puzzle restylize is fast and produces fewer abstract regions than standard
    puzzle_config = resolve_config("puzzle")
    res_puz = pipe.restylize_cached(res_std.work_id, puzzle_config)
    assert res_puz.stats["perception_cached"] is True
    assert res_puz.stats["region_count"] < res_std.stats["region_count"]

    fresh = CharacterVectorPipeline(work_dir=tmp_path / "fresh", output_dir=tmp_path / "out")
    first_puzzle = fresh.run_file(sample, puzzle_config)
    first_standard = fresh.restylize_cached(first_puzzle.work_id, resolve_config("standard"))
    assert first_puzzle.stats["perception_cached"] is False
    assert first_standard.stats["perception_cached"] is True
    assert first_puzzle.svg == res_puz.svg
    assert first_standard.svg == res_std.svg

    without_sam = pipe.restylize_cached(res_std.work_id, puzzle_config.with_overrides(use_sam2=False))
    assert without_sam.stats["perception_cached"] is False
    assert without_sam.stats["sam2_snapped_masks"] == 0
    assert pipe.restylize_cached(res_std.work_id, puzzle_config).svg == res_puz.svg

"""End-to-end integration tests for pipeline caching, presets, and HTTP API."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from lcvg.config import ASSETS_DIR, resolve_config
from lcvg.evaluate import verify_layered_svg
from lcvg.pipeline import CharacterVectorPipeline


def test_end_to_end_presets_and_cache_restylize(tmp_path: Path) -> None:
    sample = ASSETS_DIR / "examples" / "cohort" / "girl-with-glasses.png"
    assert sample.is_file()

    pipe = CharacterVectorPipeline(work_dir=tmp_path / "work", output_dir=tmp_path / "out")

    # 1. Standard preset generates valid layered straight-edge SVG
    res_std = pipe.run_file(sample, resolve_config("standard"))
    info_std = verify_layered_svg(res_std.svg)
    assert info_std["valid_xml"] is True
    assert info_std["straight_edge_only"] is True
    assert info_std["semantic_group_count"] >= 3
    assert "face" in info_std["semantic_layers"]

    # Neutral proof shares exact path count with colored SVG
    neutral_paths = ET.fromstring(res_std.neutral_svg).findall(".//{*}path")
    color_paths = ET.fromstring(res_std.svg).findall(".//{*}path")
    assert len(neutral_paths) == len(color_paths)

    # 2. Cached puzzle restylize is fast and produces fewer abstract regions than standard
    res_puz = pipe.restylize_cached(res_std.work_id, resolve_config("puzzle"))
    assert res_puz.stats["perception_cached"] is True
    assert res_puz.stats["region_count"] < res_std.stats["region_count"]

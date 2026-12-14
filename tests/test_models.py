"""Unit tests for pinned model manifest, SHA-256 verification, and auto-download."""

from __future__ import annotations

import hashlib
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from lcvg.models import GLOBAL_HUB, ModelAssetSpec, ModelHub


def test_workspace_pinned_models_pass_sha256_verification() -> None:
    report = GLOBAL_HUB.verify_models(include_optional=True)
    assert report
    for rel_path, item in report.items():
        assert item["status"] == "ok", f"{rel_path} failed verify_models: {item}"


def test_readiness_requires_all_segformer_config_files(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "anime_seg").mkdir(parents=True)
    (models_dir / "clothes_segformer").mkdir(parents=True)
    (models_dir / "anime_face_unet").mkdir(parents=True)

    (models_dir / "anime_seg" / "isnetis.onnx").write_bytes(b"a")
    (models_dir / "anime_face_unet" / "UNet.pth").write_bytes(b"b")
    (models_dir / "clothes_segformer" / "model.onnx").write_bytes(b"c")

    hub = ModelHub(models_dir=models_dir)
    r1 = hub.readiness()
    assert r1.clothes_segformer is False
    assert "models/clothes_segformer/config.json" in r1.missing_dependencies

    (models_dir / "clothes_segformer" / "config.json").write_text("{}", encoding="utf-8")
    (models_dir / "clothes_segformer" / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    r2 = hub.readiness()
    assert r2.clothes_segformer is True
    assert r2.weights_ready is True


def test_ensure_models_downloads_verifies_and_caches(tmp_path: Path) -> None:
    payload_a = b"mock-anime-seg-onnx-bytes"
    payload_b = b"mock-dwpose-onnx-bytes"
    sha_a = hashlib.sha256(payload_a).hexdigest()
    sha_b = hashlib.sha256(payload_b).hexdigest()

    serve_dir = tmp_path / "remote"
    serve_dir.mkdir()
    (serve_dir / "isnetis.onnx").write_bytes(payload_a)
    (serve_dir / "dw-ll_ucoco_384.onnx").write_bytes(payload_b)

    class _QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        specs = (
            ModelAssetSpec(
                group="core",
                rel_path="anime_seg/isnetis.onnx",
                required=True,
                urls=(f"http://127.0.0.1:{port}/isnetis.onnx",),
                accepted_sha256=(sha_a,),
                expected_bytes=len(payload_a),
                description="test core",
            ),
            ModelAssetSpec(
                group="dwpose",
                rel_path="dwpose/dw-ll_ucoco_384.onnx",
                required=False,
                urls=(f"http://127.0.0.1:{port}/dw-ll_ucoco_384.onnx",),
                accepted_sha256=(sha_b,),
                expected_bytes=len(payload_b),
                description="test dwpose",
            ),
        )
        models_dir = tmp_path / "models"
        hub = ModelHub(models_dir=models_dir, assets=specs)

        # Offline mode fails explicitly before downloading
        with pytest.raises(FileNotFoundError, match="anime_seg/isnetis.onnx"):
            hub.ensure_models(auto_download=False)

        # Automatic download places files into exact layout & verifies SHA-256
        messages: list[str] = []
        res1 = hub.ensure_models(include_optional=True, auto_download=True, progress_cb=messages.append)
        assert res1["downloaded"] == ["anime_seg/isnetis.onnx", "dwpose/dw-ll_ucoco_384.onnx"]
        assert (models_dir / "anime_seg" / "isnetis.onnx").read_bytes() == payload_a
        assert (models_dir / "dwpose" / "dw-ll_ucoco_384.onnx").read_bytes() == payload_b
        assert messages

        # Subsequent run performs zero downloads
        res2 = hub.ensure_models(include_optional=True, auto_download=False)
        assert res2["downloaded"] == []
        assert len(res2["present"]) == 2
    finally:
        server.shutdown()
        server.server_close()


def test_ensure_models_rejects_mismatched_sha256(tmp_path: Path) -> None:
    serve_dir = tmp_path / "remote_bad"
    serve_dir.mkdir()
    (serve_dir / "UNet.pth").write_bytes(b"corrupted-or-wrong-version")

    class _QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        specs = (
            ModelAssetSpec(
                group="core",
                rel_path="anime_face_unet/UNet.pth",
                required=True,
                urls=(f"http://127.0.0.1:{port}/UNet.pth",),
                accepted_sha256=("0" * 64,),
                expected_bytes=1024,
                description="bad hash test",
            ),
        )
        models_dir = tmp_path / "models_bad"
        hub = ModelHub(models_dir=models_dir, assets=specs)
        with pytest.raises(RuntimeError, match="SHA-256"):
            hub.ensure_models(include_optional=False, auto_download=True)
        assert not (models_dir / "anime_face_unet" / "UNet.pth").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_candidate_urls_include_mirror_and_fallback() -> None:
    urls = ModelHub._candidate_urls(
        ("https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",),
        mirror="https://mirror.example.org",
    )
    assert urls == [
        "https://mirror.example.org/skytnt/anime-seg/resolve/main/isnetis.onnx",
        "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",
        "https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx",
    ]

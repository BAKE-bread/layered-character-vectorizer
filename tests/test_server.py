"""HTTP server API tests for StudioState and StudioHandler."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from lcvg.pipeline import CharacterVectorPipeline
from lcvg.server import StudioState, create_handler


def test_studio_server_status_and_showcase_lifecycle(tmp_path: Path) -> None:
    pipe = CharacterVectorPipeline(work_dir=tmp_path / "work", output_dir=tmp_path / "out")
    state = StudioState(pipeline=pipe)
    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
            status = json.loads(r.read().decode("utf-8"))
        assert status["ok"] is True
        assert status["models"]["core_ready"] is True
        assert len(status["examples"]) >= 2
        assert "work_cache" in status["storage"]

        # Trigger showcase job
        slug = status["examples"][-1]["slug"]
        req = urllib.request.Request(f"{base}/api/showcase/{slug}?preset=puzzle", method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=5) as r:
            job = json.loads(r.read().decode("utf-8"))
        job_id = job["job_id"]

        # Poll job completion
        deadline = time.time() + 45.0
        final_job = None
        while time.time() < deadline:
            with urllib.request.urlopen(f"{base}/api/jobs/{job_id}", timeout=5) as r:
                cur = json.loads(r.read().decode("utf-8"))
            if cur["status"] in ("ready", "failed"):
                final_job = cur
                break
            time.sleep(0.3)

        assert final_job is not None and final_job["status"] == "ready", final_job
        res = final_job["result"]
        work_id = res["work_id"]

        # Fetch rendered SVG
        with urllib.request.urlopen(f"{base}{res['assets']['svg']}", timeout=5) as r:
            svg_text = r.read().decode("utf-8")
        assert "<g id=" in svg_text

        # Sub-second restylize from cached perception
        body = json.dumps({"preset": "standard", "regions": 44}).encode("utf-8")
        req_re = urllib.request.Request(
            f"{base}/api/restylize/{work_id}",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_re, timeout=15) as r:
            re_out = json.loads(r.read().decode("utf-8"))
        assert re_out["preset"] == "standard"
        assert re_out["stats"]["perception_cached"] is True

        # Saving twice within the same second produces two distinct files under pipeline.output_dir
        save_payload = json.dumps({"name": "same_name", "svg": svg_text}).encode("utf-8")
        paths = []
        for _ in range(2):
            req_save = urllib.request.Request(
                f"{base}/api/save",
                method="POST",
                data=save_payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_save, timeout=5) as r:
                saved = json.loads(r.read().decode("utf-8"))
            assert saved["ok"] is True
            p = Path(saved["path"])
            assert p.is_file()
            assert p.is_relative_to(pipe.output_dir)
            paths.append(p)
        assert paths[0] != paths[1]

        # Customize showcase slot 0 with a tiny valid PNG and then reset back to default
        from PIL import Image
        import io as _io

        buf = _io.BytesIO()
        Image.new("RGB", (64, 64), (220, 140, 160)).save(buf, format="PNG")
        req_slot = urllib.request.Request(
            f"{base}/api/showcase-slot/0?title=my_custom_hero.png",
            method="POST",
            data=buf.getvalue(),
        )
        with urllib.request.urlopen(req_slot, timeout=5) as r:
            slot_res = json.loads(r.read().decode("utf-8"))
        assert slot_res["ok"] is True
        assert slot_res["examples"][0]["is_custom"] is True
        assert slot_res["examples"][0]["title"] == "my_custom_hero"

        req_reset = urllib.request.Request(f"{base}/api/showcase-slot/0/reset", method="POST", data=b"")
        with urllib.request.urlopen(req_reset, timeout=5) as r:
            rst_res = json.loads(r.read().decode("utf-8"))
        assert rst_res["ok"] is True
        assert rst_res["examples"][0]["is_custom"] is False
    finally:
        server.shutdown()
        server.server_close()

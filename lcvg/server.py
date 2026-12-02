"""Local HTTP server for the Layered Character Vector Studio.

Provides:
- `/api/status`: model readiness, preset metadata, showcase examples, and local disk storage paths/sizes.
- `/api/jobs`: non-blocking character upload & perception-backed generation.
- `/api/restylize/<work_id>`: sub-second geometric/preset re-synthesis from cached perception.
- `/api/art/<work_id>/<asset>`: serves source, layered SVG, neutral proof SVG, and antialiased PNGs.
- `/api/save`: persists user-recolored SVGs into `output/studio/` with explicit file path feedback.
"""

from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image, UnidentifiedImageError

from lcvg.config import ASSETS_DIR, LAYER_SPECS, OUTPUT_DIR, PRESETS, WEB_DIR, resolve_config
from lcvg.models import GLOBAL_HUB
from lcvg.pipeline import CharacterVectorPipeline, RenderResult

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json; charset=utf-8",
}

PRESET_CATALOG = [
    {
        "id": "standard",
        "label": "标准层构",
        "subtitle": "均衡保留发型、服饰折面与标志性配饰（约 35–55 面）",
    },
    {
        "id": "detailed",
        "label": "精细折面",
        "subtitle": "保留更丰富的衣褶层次、发束切面与局部装饰（约 60–85 面）",
    },
    {
        "id": "puzzle",
        "label": "印象谜题",
        "subtitle": "大块几何概括，突出代表色与核心特征，适合猜角色或极简海报（约 16–26 面）",
    },
]

SHOWCASE_CANDIDATES: tuple[tuple[str, str, str, str], ...] = (
    ("madoka_seated", "坐姿双马尾角色", "assets/examples/dev/input-example.jpg", ""),
    ("sailor_lean", "俯身水手服角色", "assets/examples/dev/input-example4.jpg", ""),
    ("staff_mage", "持杖黑袍角色", "assets/examples/cohort/anime-version-of-catonkeyboards-magic-girl.png", "原作 Spring Spring (CC BY 4.0)"),
    ("glasses_shirt", "粉框眼镜半身像", "assets/examples/cohort/girl-with-glasses.png", "OpenGameArt 公开许可"),
)


def _hex_to_rgb(val: str | None) -> tuple[int, int, int] | None:
    if not val:
        return None
    s = val.strip().lstrip("#")
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return None
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


class StudioState:
    def __init__(self, pipeline: CharacterVectorPipeline | None = None) -> None:
        self.pipeline = pipeline or CharacterVectorPipeline()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lcvg-studio")
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.renders: OrderedDict[str, RenderResult] = OrderedDict()
        self.max_renders = 32
        self.showcase_map: dict[str, dict[str, Any]] = {}
        self._index_showcase()

    def _index_showcase(self) -> None:
        root = ASSETS_DIR.parent
        for slug, title, rel_path, credit in SHOWCASE_CANDIDATES:
            fpath = (root / rel_path).resolve()
            if fpath.is_file():
                work_id = self.pipeline.compute_bytes_id(fpath.read_bytes())
                self.showcase_map[slug] = {
                    "slug": slug,
                    "work_id": work_id,
                    "title": title,
                    "credit": credit,
                    "source_path": fpath,
                }

    def remember_render(self, result: RenderResult) -> str:
        key = f"{result.work_id}:{result.preset}:{uuid.uuid4().hex[:8]}"
        with self.lock:
            self.renders[key] = result
            self.renders.move_to_end(key)
            # Also store latest default key per work_id
            self.renders[result.work_id] = result
            self.renders.move_to_end(result.work_id)
            while len(self.renders) > self.max_renders:
                self.renders.popitem(last=False)
        return key

    def get_source_bytes(self, work_id: str) -> tuple[bytes, str] | None:
        for item in self.showcase_map.values():
            if item["work_id"] == work_id:
                p: Path = item["source_path"]
                return p.read_bytes(), MIME_TYPES.get(p.suffix.lower(), "image/png")
        folder = self.pipeline.work_dir / work_id
        for p in folder.glob("source.*"):
            return p.read_bytes(), MIME_TYPES.get(p.suffix.lower(), "image/png")
        return None

    def serialize_result(self, res: RenderResult, render_key: str, title: str = "角色作品", credit: str = "") -> dict[str, Any]:
        return {
            "work_id": res.work_id,
            "render_key": render_key,
            "title": title,
            "credit": credit,
            "preset": res.preset,
            "width": res.width,
            "height": res.height,
            "layers": res.layers_summary,
            "stats": res.stats,
            "assets": {
                "source": f"/api/art/{res.work_id}/source",
                "svg": f"/api/render/{render_key}/svg",
                "neutral_svg": f"/api/render/{render_key}/neutral_svg",
                "png": f"/api/render/{render_key}/png",
                "neutral_png": f"/api/render/{render_key}/neutral_png",
            },
        }

    def submit_upload(self, payload: bytes, filename: str, cfg_params: dict[str, Any]) -> dict[str, Any]:
        with Image.open(io.BytesIO(payload)) as im:
            if (im.format or "") not in ("PNG", "JPEG", "WEBP"):
                raise ValueError("请上传 PNG、JPG 或 WebP 格式图像。")
            if im.width * im.height > 36_000_000:
                raise ValueError("图像分辨率超过 3600 万像素上限，请适当缩小后再试。")
            im.verify()

        job_id = uuid.uuid4().hex[:16]
        work_id = self.pipeline.compute_bytes_id(payload)
        cfg = resolve_config(**cfg_params)
        job = {
            "job_id": job_id,
            "work_id": work_id,
            "title": filename or "未命名角色",
            "status": "queued",
            "message": "已加入本机处理队列…",
            "created_at": time.time(),
        }
        with self.lock:
            self.jobs[job_id] = job

        def _worker() -> None:
            def _progress(msg: str) -> None:
                with self.lock:
                    self.jobs[job_id]["status"] = "running"
                    self.jobs[job_id]["message"] = msg

            try:
                _progress("正在准备本机推理管线…")
                result = self.pipeline.run_bytes(payload, cfg, use_cache=True, progress_cb=_progress)
                rkey = self.remember_render(result)
                # Also write durable bundle under output/studio/<work_id[:12]>/
                bundle_dir = self.pipeline.output_dir / "studio" / f"{work_id[:12]}"
                saved = result.save_bundle(bundle_dir, stem=result.preset)
                serialized = self.serialize_result(result, rkey, title=filename or "角色作品")
                serialized["saved_svg"] = str(saved["svg"])
                with self.lock:
                    self.jobs[job_id].update(
                        status="ready",
                        message="已完成分层多边形重构。",
                        result=serialized,
                    )
            except Exception as exc:
                with self.lock:
                    self.jobs[job_id].update(
                        status="failed",
                        message=f"生成未完成：{exc}",
                    )

        self.executor.submit(_worker)
        return job

    def open_showcase(self, slug: str, preset: str = "standard") -> dict[str, Any]:
        if slug not in self.showcase_map:
            raise KeyError(f"未知示例：{slug}")
        info = self.showcase_map[slug]
        fpath: Path = info["source_path"]
        payload = fpath.read_bytes()
        job = self.submit_upload(payload, info["title"], {"preset": preset})
        with self.lock:
            self.jobs[job["job_id"]]["credit"] = info["credit"]
        return job


def create_handler(state: StudioState):
    class StudioHandler(BaseHTTPRequestHandler):
        server_version = "LCVGStudio/0.2"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(
            self,
            body: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), MIME_TYPES[".json"], status)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/status":
                examples = [
                    {
                        "slug": item["slug"],
                        "work_id": item["work_id"],
                        "title": item["title"],
                        "credit": item["credit"],
                        "cached": state.pipeline.has_perception_cache(item["work_id"]),
                        "thumb": f"/api/art/{item['work_id']}/source",
                    }
                    for item in state.showcase_map.values()
                ]
                self._json(
                    {
                        "ok": True,
                        "models": GLOBAL_HUB.readiness().to_dict(),
                        "presets": PRESET_CATALOG,
                        "layers": [
                            {"key": s.key, "svg_id": s.svg_id, "label": s.label_zh}
                            for s in LAYER_SPECS
                        ],
                        "examples": examples,
                        "storage": state.pipeline.storage_info(),
                    }
                )
                return

            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with state.lock:
                    job = dict(state.jobs.get(job_id, {}))
                if not job:
                    self._json({"error": "未找到该任务记录"}, HTTPStatus.NOT_FOUND)
                    return
                if job.get("status") == "ready" and job.get("credit") and "result" in job:
                    job["result"]["credit"] = job["credit"]
                self._json(job)
                return

            if path.startswith("/api/art/"):
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[3] == "source":
                    src = state.get_source_bytes(parts[2])
                    if src is None:
                        self._json({"error": "未找到原图"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send(src[0], src[1])
                    return

            if path.startswith("/api/render/"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    rkey, kind = parts[2], parts[3]
                    with state.lock:
                        res = state.renders.get(rkey)
                    if res is None:
                        self._json({"error": "渲染缓存已过期，请点击重新应用档位"}, HTTPStatus.NOT_FOUND)
                        return
                    if kind == "svg":
                        self._send(res.svg.encode("utf-8"), MIME_TYPES[".svg"])
                        return
                    if kind == "neutral_svg":
                        self._send(res.neutral_svg.encode("utf-8"), MIME_TYPES[".svg"])
                        return
                    if kind in ("png", "neutral_png"):
                        im = res.preview if kind == "png" else res.neutral_preview
                        buf = io.BytesIO()
                        im.save(buf, format="PNG")
                        self._send(buf.getvalue(), MIME_TYPES[".png"])
                        return

            rel = "index.html" if path == "/" else path.lstrip("/")
            candidate = (WEB_DIR / rel).resolve()
            try:
                candidate.relative_to(WEB_DIR.resolve())
            except ValueError:
                self._json({"error": "请求路径越界"}, HTTPStatus.BAD_REQUEST)
                return
            if not candidate.is_file():
                self._json({"error": "资源不存在"}, HTTPStatus.NOT_FOUND)
                return
            self._send(candidate.read_bytes(), MIME_TYPES.get(candidate.suffix.lower(), "application/octet-stream"))

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > MAX_UPLOAD_BYTES:
                self._json({"error": "上传内容超过 25 MB 限制"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            body = self.rfile.read(length) if length > 0 else b""

            try:
                if path == "/api/jobs":
                    if not body:
                        self._json({"error": "未收到图像字节流"}, HTTPStatus.BAD_REQUEST)
                        return
                    preset = query.get("preset", ["standard"])[0]
                    filename = query.get("filename", ["角色插画"])[0]
                    regions = int(query["regions"][0]) if "regions" in query else None
                    tol = float(query["tolerance"][0]) if "tolerance" in query else None
                    bg = _hex_to_rgb(query.get("background", [None])[0])
                    transparent = query.get("transparent", ["0"])[0] in ("1", "true")
                    job = state.submit_upload(
                        body,
                        filename,
                        {
                            "preset": preset,
                            "target_regions": regions,
                            "polygon_main_tol_ratio": tol,
                            "background_rgb": bg,
                            "transparent_background": True if transparent else None,
                        },
                    )
                    self._json(job, HTTPStatus.ACCEPTED)
                    return

                if path.startswith("/api/showcase/"):
                    slug = path.rsplit("/", 1)[-1]
                    preset = query.get("preset", ["standard"])[0]
                    job = state.open_showcase(slug, preset=preset)
                    self._json(job, HTTPStatus.ACCEPTED)
                    return

                if path.startswith("/api/restylize/"):
                    work_id = path.rsplit("/", 1)[-1]
                    req = json.loads(body.decode("utf-8")) if body else {}
                    preset = str(req.get("preset", "standard"))
                    regions = int(req["regions"]) if req.get("regions") is not None else None
                    tol = float(req["tolerance"]) if req.get("tolerance") is not None else None
                    bg = _hex_to_rgb(req.get("background"))
                    transparent = bool(req.get("transparent", False))
                    cfg = resolve_config(
                        preset,
                        target_regions=regions,
                        polygon_main_tol_ratio=tol,
                        background_rgb=bg,
                        transparent_background=transparent,
                    )
                    res = state.pipeline.restylize_cached(work_id, cfg)
                    rkey = state.remember_render(res)
                    bundle_dir = state.pipeline.output_dir / "studio" / f"{work_id[:12]}"
                    saved = res.save_bundle(bundle_dir, stem=res.preset)
                    out = state.serialize_result(res, rkey, title=str(req.get("title", "角色作品")))
                    out["saved_svg"] = str(saved["svg"])
                    self._json(out, HTTPStatus.OK)
                    return

                if path == "/api/save":
                    req = json.loads(body.decode("utf-8"))
                    svg_text = str(req.get("svg", ""))
                    name = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", str(req.get("name", "character"))).strip("_") or "character"
                    if not svg_text.lstrip().startswith("<?xml") and "<svg" not in svg_text[:300]:
                        raise ValueError("无效的 SVG 内容")
                    dest_dir = OUTPUT_DIR / "saved"
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    out_svg = dest_dir / f"{name}-{stamp}.svg"
                    out_svg.write_text(svg_text, encoding="utf-8")
                    self._json({"ok": True, "path": str(out_svg)})
                    return

                self._json({"error": "未知接口"}, HTTPStatus.NOT_FOUND)
            except (UnidentifiedImageError, ValueError) as err:
                self._json({"error": str(err)}, HTTPStatus.UNPROCESSABLE_ENTITY)
            except KeyError as err:
                self._json({"error": str(err)}, HTTPStatus.NOT_FOUND)
            except Exception as err:
                self._json({"error": f"本机服务处理异常：{err}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return StudioHandler


def run_server(host: str = "127.0.0.1", port: int = 7870, open_browser: bool = True) -> int:
    state = StudioState()
    server = ThreadingHTTPServer((host, port), create_handler(state))
    url = f"http://{host}:{port}/"
    print(f"\nLayered Character Vector Studio 已启动：{url}")
    print(f"感知缓存目录：{state.pipeline.work_dir}")
    print(f"成品输出目录：{state.pipeline.output_dir}")
    print("按 Ctrl+C 结束本机服务。\n", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")
    finally:
        server.server_close()
    return 0

"""FastAPI application factory and Browser API routes for ExhibitFlow CPU backend."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .artifacts import ArtifactStore, create_artifact_store, validate_key
from .auth import AuthManager, require_header_auth, require_header_or_stream_ticket
from .config import Settings, load_settings
from .dispatcher import JobDispatcher
from .gpu_client import GPUClient, GPUClientError, compute_gpu_ready
from .metrics import MetricsRegistry, PrometheusASGIMiddleware
from .models import (
    DEFAULT_STAGES,
    SITE_STAGES,
    SITE_STAGES_EV,
    AlertReviewUpdate,
    GpuConfigResponse,
    GpuConfigUpdate,
)
from .preview_recorder import (
    LatestFrameSlot,
    PreviewRecordingManager,
    drain_stderr_bg,
    extract_latest_jpeg,
    mask_stream_url,
    mjpeg_part,
    read_first_jpeg,
    terminate_subprocess,
)
from .raw_recorder import RawRecordingManager
from .sse import EventBroker, format_sse
from .store import StateStore, create_state_store

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _sniff_video_ext(head: bytes) -> str | None:
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return ".mov" if head[8:12] == b"qt  " else ".mp4"
    if head[:4] == bytes.fromhex("1a45dfa3"):
        return ".mkv"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return ".avi"
    return None


def _safe_filename(name: str | None, fallback: str) -> str:
    raw = Path(name or fallback).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return cleaned or fallback


def _camera_preset_key(source: str) -> str:
    """Build a deterministic artifact key for a camera URL (with credentials stripped)."""
    raw = (source or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        canonical = f"{parsed.scheme.lower()}://{host}{port}{parsed.path or ''}"
    else:
        canonical = raw
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"camera_presets/{digest}.json"


def _backend_system_stats() -> dict[str, Any]:
    cpu_pct = psutil.cpu_percent(interval=None)
    try:
        load_1 = os.getloadavg()[0]
    except (AttributeError, OSError):
        load_1 = round(cpu_pct / 100.0 * (os.cpu_count() or 1), 2)
    vm = psutil.virtual_memory()
    return {
        "cpu": {"load": round(float(load_1), 2), "pct": round(float(cpu_pct), 1)},
        "ram": {
            "used_gb": round(vm.used / (1024**3), 1),
            "total_gb": round(vm.total / (1024**3), 1),
        },
        "cores": {
            "logical": os.cpu_count() or 1,
            "usable": os.cpu_count() or 1,
        },
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the ExhibitFlow CPU FastAPI application."""
    cfg = settings or load_settings()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    store: StateStore = create_state_store(cfg)
    artifacts: ArtifactStore = create_artifact_store(cfg)

    persisted_url = store.get_setting("gpu_url")
    persisted_token = store.get_setting("gpu_token")
    gpu_url = str(persisted_url if persisted_url is not None else cfg.gpu_worker_url).strip().rstrip("/")
    gpu_token = str(persisted_token if persisted_token is not None else cfg.gpu_token)

    gpu = GPUClient(base_url=gpu_url, token=gpu_token)
    broker = EventBroker()
    auth = AuthManager(api_key=cfg.backend_api_key, stream_ttl_s=cfg.stream_token_ttl_s)
    metrics = MetricsRegistry()
    preview_recorder = PreviewRecordingManager(
        store=store,
        artifacts=artifacts,
        gpu=gpu,
        broker=broker,
    )
    raw_recorder = RawRecordingManager(artifacts=artifacts)
    dispatcher = JobDispatcher(
        settings=cfg,
        store=store,
        artifacts=artifacts,
        gpu=gpu,
        broker=broker,
        raw_recorder=raw_recorder,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await dispatcher.start()
        try:
            yield
        finally:
            await raw_recorder.close_all()
            await preview_recorder.close_all()
            await dispatcher.stop()
            await gpu.aclose()
            store.close()

    app = FastAPI(title="ExhibitFlow Backend API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_methods=["*"],
        allow_headers=[
            "Authorization",
            "X-Backend-Key",
            "Content-Type",
            "Range",
            "ngrok-skip-browser-warning",
        ],
        expose_headers=[
            "Content-Range",
            "Accept-Ranges",
            "Content-Length",
            "Content-Disposition",
        ],
    )

    app.state.settings = cfg
    app.state.store = store
    app.state.artifacts = artifacts
    app.state.gpu = gpu
    app.state.broker = broker
    app.state.auth = auth
    app.state.metrics = metrics
    app.state.dispatcher = dispatcher
    app.state.preview_recorder = preview_recorder
    app.state.raw_recorder = raw_recorder

    app.add_middleware(PrometheusASGIMiddleware, metrics=metrics)

    hdr_auth = [Depends(require_header_auth)]
    media_auth = [Depends(require_header_or_stream_ticket)]

    # ---- Helpers ----
    def _enrich_job(job: dict[str, Any]) -> dict[str, Any]:
        out = dict(job)
        if out.get("status") == "queued":
            out["queue_position"] = store.queue_position(out["job_id"])
        else:
            out["queue_position"] = None
        out.setdefault("stages", DEFAULT_STAGES)
        out.setdefault("stage", 0)
        out.setdefault("progress", 0.0)
        out.setdefault("key", None)
        out.setdefault("error", None)
        out.setdefault("realtime", False)
        out.setdefault("job_type", "single")
        out.setdefault("artifacts_synced", False)
        out.setdefault("n_alerts", 0)
        out.setdefault("summary", None)
        out.setdefault("site_id", None)
        out.setdefault("cameras", None)
        out.setdefault("log", [])
        return out

    def _get_job_or_404(job_id: str) -> dict[str, Any]:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(404, "Không tìm thấy job này")
        return job

    def _serve_artifact(
        art_key: str,
        media_type: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> Response:
        try:
            norm = validate_key(art_key)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        lp = artifacts.local_path(norm)
        if lp is not None:
            return FileResponse(lp, media_type=media_type, headers=headers)
        if artifacts.exists(norm):
            st = artifacts.stat(norm)
            ct = media_type or (st.content_type if st else "application/octet-stream")
            return StreamingResponse(
                artifacts.open_stream(norm), media_type=ct, headers=headers
            )
        raise HTTPException(404, "Không tìm thấy file artifact")

    async def _save_upload_to_store(
        upload: UploadFile, dst_key: str, validate_video: bool = True
    ) -> tuple[str, str]:
        orig_name = upload.filename or "upload.mp4"
        ext = Path(orig_name).suffix.lower()
        head = b""
        if validate_video and ext not in ALLOWED_VIDEO_EXTS:
            head = await upload.read(1 << 16)
            ext = _sniff_video_ext(head) or ext
            if ext not in ALLOWED_VIDEO_EXTS:
                raise HTTPException(
                    400,
                    f"Định dạng video không hỗ trợ ({ext or 'không có đuôi'}). Dùng: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
                )
        fd, tmp_name = tempfile.mkstemp(prefix="ef_recv_", suffix=ext or ".bin")
        tmp_path = Path(tmp_name)
        total_size = 0
        try:
            with os.fdopen(fd, "wb") as fh:
                if head:
                    fh.write(head)
                    total_size += len(head)
                    if total_size > cfg.max_upload_bytes:
                        raise HTTPException(
                            413, f"File vượt quá giới hạn {cfg.max_upload_mb} MB"
                        )
                while chunk := await upload.read(1 << 20):
                    total_size += len(chunk)
                    if total_size > cfg.max_upload_bytes:
                        raise HTTPException(
                            413, f"File vượt quá giới hạn {cfg.max_upload_mb} MB"
                        )
                    fh.write(chunk)
            stored_key = artifacts.put_file(
                dst_key,
                tmp_path,
                content_type=upload.content_type or None,
            )
            return stored_key, orig_name
        finally:
            tmp_path.unlink(missing_ok=True)

    # ---- Health, Auth, System, Config, Metadata ----
    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        store_kind = "redis" if cfg.redis_url else "sqlite"
        authenticated = auth.verify_request_header(request)
        if auth.enabled and not authenticated:
            return {
                "ok": True,
                "version": __version__,
                "auth_required": True,
                "authenticated": False,
                "store": store_kind,
                "artifact_store": cfg.artifact_store,
            }
        cached_gpu = store.get_setting("gpu_health")
        if cached_gpu is None:
            cached_gpu = await dispatcher.probe_health_once()
        saved_det_conf = store.get_setting("det_conf")
        det_conf = cached_gpu.get("det_conf") if cached_gpu.get("online") else saved_det_conf
        det_default = float(cached_gpu.get("det_conf_default") or 0.01)
        det_effective = det_default if det_conf is None else float(det_conf)
        saved_vlm_sync = store.get_setting("vlm_sync")
        if cached_gpu.get("online") and "vlm_sync" in cached_gpu:
            vlm_sync = bool(cached_gpu["vlm_sync"])
        else:
            vlm_sync = bool(saved_vlm_sync) if saved_vlm_sync is not None else False
        gpu_block = {
            "online": bool(cached_gpu.get("online")),
            "ready": compute_gpu_ready(cached_gpu),
            "busy": bool(cached_gpu.get("busy")),
            "demo": bool(cached_gpu.get("demo")),
            "cli_mode": cached_gpu.get("cli_mode") or "full",
            "pipeline_mode": cached_gpu.get("pipeline_mode") or cached_gpu.get("cli_mode") or "full",
            "models": cached_gpu.get("models") or {"state": "unknown", "msg": ""},
            "vlm": cached_gpu.get("vlm") or {"state": "unknown"},
            "error": cached_gpu.get("error"),
            "url": cached_gpu.get("url") or gpu.base_url,
        }
        return {
            "ok": True,
            "version": __version__,
            "auth_required": auth.enabled,
            "authenticated": True,
            "gpu": gpu_block,
            "det_conf": det_conf,
            "det_conf_default": det_default,
            "det_conf_effective": det_effective,
            "vlm_sync": vlm_sync,
            "vlm_enabled": bool(cached_gpu.get("vlm_enabled", True)) if cached_gpu.get("online") else True,
            "queue_length": store.queue_length(),
            "store": store_kind,
            "artifact_store": cfg.artifact_store,
        }

    @app.post("/api/auth/verify", dependencies=hdr_auth)
    def verify_auth() -> dict[str, Any]:
        return {
            "ok": True,
            "auth_required": auth.enabled,
            "authenticated": True,
        }

    @app.post("/api/auth/stream-token", dependencies=hdr_auth)
    def create_stream_token() -> dict[str, Any]:
        return auth.issue_stream_ticket()

    @app.get("/api/system", dependencies=hdr_auth)
    async def system_stats() -> dict[str, Any]:
        be = _backend_system_stats()
        gpu_health = store.get_setting("gpu_health") or {}
        gpu_sys = None
        if gpu_health.get("online"):
            gpu_sys = await gpu.system()
            if gpu_sys is not None:
                store.set_setting("gpu_system", gpu_sys)
        if gpu_sys is None:
            gpu_sys = store.get_setting("gpu_system") or {}
        return {
            "cpu": be["cpu"],
            "ram": be["ram"],
            "gpus": gpu_sys.get("gpus") or [],
            "cores": be["cores"],
            "backend": be,
            "gpu": gpu_sys if gpu_sys else None,
        }

    @app.get("/api/config/gpu", response_model=GpuConfigResponse, dependencies=hdr_auth)
    def get_gpu_config() -> GpuConfigResponse:
        return GpuConfigResponse(url=gpu.base_url, has_token=bool(gpu.token))

    @app.put("/api/config/gpu", dependencies=hdr_auth)
    async def update_gpu_config(payload: GpuConfigUpdate) -> dict[str, Any]:
        new_url = (payload.url or "").strip().rstrip("/")
        if new_url:
            parsed = urlparse(new_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise HTTPException(400, "GPU Worker URL phải là http:// hoặc https:// hợp lệ")

        if payload.clear_token:
            new_token = ""
        elif payload.token is not None and payload.token != "":
            new_token = payload.token
        else:
            new_token = gpu.token

        store.set_setting("gpu_url", new_url)
        store.set_setting("gpu_token", new_token)
        gpu.configure(new_url, new_token)
        gpu_health = await dispatcher.probe_health_once()
        saved_det_conf = store.get_setting("det_conf")
        saved_vlm_sync = store.get_setting("vlm_sync")
        sync_payload: dict[str, Any] = {}
        if saved_det_conf is not None:
            sync_payload["det_conf"] = saved_det_conf
        if saved_vlm_sync is not None:
            sync_payload["vlm_sync"] = bool(saved_vlm_sync)
        if gpu_health.get("online") and sync_payload:
            try:
                await gpu.set_config(sync_payload)
                gpu_health = await dispatcher.probe_health_once()
            except GPUClientError:
                pass
        return {
            "ok": True,
            "url": gpu.base_url,
            "has_token": bool(gpu.token),
            "gpu": gpu_health,
        }

    @app.post("/api/config", dependencies=hdr_auth)
    async def set_config(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, "Body phải là JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "Body phải là JSON")
        forward: dict[str, Any] = {}
        parsed: float | None = store.get_setting("det_conf")
        if "det_conf" in body:
            raw_val = body["det_conf"]
            parsed = None
            if raw_val is not None:
                if isinstance(raw_val, bool):
                    raise HTTPException(400, "det_conf phải nằm trong [0.001, 0.99] hoặc null")
                try:
                    c = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(400, "det_conf phải nằm trong [0.001, 0.99] hoặc null") from exc
                if not (0.001 <= c <= 0.99):
                    raise HTTPException(400, "det_conf phải nằm trong [0.001, 0.99] hoặc null")
                parsed = c
            store.set_setting("det_conf", parsed)
            forward["det_conf"] = parsed
        saved_vs = store.get_setting("vlm_sync")
        vlm_sync = bool(saved_vs) if saved_vs is not None else False
        if "vlm_sync" in body:
            if not isinstance(body["vlm_sync"], bool):
                raise HTTPException(400, "vlm_sync phải là boolean")
            vlm_sync = body["vlm_sync"]
            store.set_setting("vlm_sync", vlm_sync)
            forward["vlm_sync"] = vlm_sync
        cached_gpu = store.get_setting("gpu_health")
        vlm_enabled = bool(cached_gpu.get("vlm_enabled", True)) if isinstance(cached_gpu, dict) else True
        if "vlm_enabled" in body:
            if not isinstance(body["vlm_enabled"], bool):
                raise HTTPException(400, "vlm_enabled phải là boolean")
            vlm_enabled = body["vlm_enabled"]
            forward["vlm_enabled"] = vlm_enabled

        applied_now = False
        det_default = 0.01
        det_effective = det_default if parsed is None else parsed
        if gpu.base_url and forward:
            try:
                res = await gpu.set_config(forward)
                applied_now = bool(res.get("applied_now"))
                det_default = float(res.get("det_conf_default") or 0.01)
                det_effective = float(res.get("det_conf_effective") or det_effective)
                vlm_sync = bool(res.get("vlm_sync", vlm_sync))
                vlm_enabled = bool(res.get("vlm_enabled", vlm_enabled))
                gpu_health = store.get_setting("gpu_health")
                if isinstance(gpu_health, dict):
                    gpu_health = {
                        **gpu_health,
                        "det_conf": parsed,
                        "det_conf_default": det_default,
                        "det_conf_effective": det_effective,
                        "vlm_sync": vlm_sync,
                        "vlm_enabled": vlm_enabled,
                    }
                    store.set_setting("gpu_health", gpu_health)
            except GPUClientError:
                applied_now = False
        return {
            "det_conf": parsed,
            "det_conf_default": det_default,
            "det_conf_effective": det_effective,
            "vlm_sync": vlm_sync,
            "vlm_enabled": vlm_enabled,
            "applied_now": applied_now,
        }

    @app.get("/api/tuning/schema", dependencies=hdr_auth)
    async def get_tuning_schema() -> dict[str, Any]:
        cached_health = store.get_setting("gpu_health") or {}
        if cached_health.get("online"):
            live = await gpu.tuning_schema()
            if live is not None:
                store.set_setting("tuning_schema", live)
                return live
        return store.get_setting("tuning_schema") or {}

    @app.get("/api/sites", dependencies=hdr_auth)
    async def get_sites() -> list[dict[str, Any]]:
        cached_health = store.get_setting("gpu_health") or {}
        if cached_health.get("online"):
            live = await gpu.sites()
            if live is not None:
                store.set_setting("sites", live)
                return live
        cached = store.get_setting("sites")
        return cached if isinstance(cached, list) else []

    # ---- Global SSE ----
    @app.get("/api/events", dependencies=media_auth)
    async def global_events() -> StreamingResponse:
        cached_gpu = store.get_setting("gpu_health")
        initial = [("gpu_status", cached_gpu)] if cached_gpu is not None else None
        return StreamingResponse(
            broker.subscribe("global", initial=initial),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---- Single-cam Jobs ----
    @app.post("/api/jobs", dependencies=hdr_auth)
    async def create_job(
        video: UploadFile | None = File(None),
        calibration: UploadFile | None = File(None),
        source: str = Form(""),
        options: str = Form("{}"),
    ) -> dict[str, Any]:
        try:
            opts = json.loads(options or "{}")
            if not isinstance(opts, dict):
                opts = {}
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"options không phải JSON hợp lệ: {exc}") from exc

        src_clean = (source or "").strip()
        if (video is None or not video.filename) and not src_clean:
            raise HTTPException(400, "Cần gửi file video hoặc đường dẫn / URL nguồn")

        job_id = uuid.uuid4().hex[:12]
        upload_key: str | None = None
        if video is not None and video.filename:
            safe_name = _safe_filename(video.filename, "video.mp4")
            upload_key, job_name = await _save_upload_to_store(
                video, f"uploads/{job_id}/{safe_name}", validate_video=True
            )
        else:
            parsed = urlparse(src_clean)
            job_name = Path(parsed.path or src_clean).name or src_clean[:60]

        calib_key: str | None = None
        calib_name: str | None = None
        if calibration is not None and calibration.filename:
            safe_cal = _safe_filename(calibration.filename, "calibration.json")
            calib_key, calib_name = await _save_upload_to_store(
                calibration, f"uploads/{job_id}/calib/{safe_cal}", validate_video=False
            )
            try:
                raw_cal = json.loads(artifacts.get_bytes(calib_key).decode("utf-8-sig"))
                if not isinstance(raw_cal, (dict, list)):
                    raise ValueError("calibration must be a JSON object or array")
            except Exception as exc:
                artifacts.delete_prefix(f"uploads/{job_id}/")
                raise HTTPException(400, f"calibration không phải JSON hợp lệ: {exc}") from exc

        now = time.time()
        record = {
            "job_id": job_id,
            "job_type": "single",
            "status": "queued",
            "stage": 0,
            "stages": list(DEFAULT_STAGES),
            "progress": 0.0,
            "key": None,
            "error": None,
            "name": job_name,
            "source": src_clean,
            "upload_key": upload_key,
            "calibration_key": calib_key,
            "calibration_name": calib_name,
            "options": opts,
            "realtime": bool(opts.get("realtime")),
            "artifacts_synced": False,
            "n_alerts": 0,
            "summary": None,
            "site_id": None,
            "cameras": None,
            "log": [],
            "created_at": now,
            "finished_at": None,
        }
        store.create_job(record)
        pos = store.enqueue_job(job_id)
        enriched = _enrich_job(record)
        enriched["queue_position"] = pos
        broker.publish("global", "job_update", enriched)
        dispatcher.notify()
        return {"job_id": job_id, "status": "queued", "queue_position": pos}

    @app.get("/api/jobs", dependencies=hdr_auth)
    def list_jobs(
        status: str | None = None,
        job_type: str | None = None,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        items, total = store.list_jobs(
            status=status, job_type=job_type, q=q, limit=limit, offset=offset
        )
        return {"items": [_enrich_job(j) for j in items], "total": total}

    @app.get("/api/jobs/{job_id}", dependencies=hdr_auth)
    def get_job(job_id: str) -> dict[str, Any]:
        return _enrich_job(_get_job_or_404(job_id))

    @app.delete("/api/jobs/{job_id}", dependencies=hdr_auth)
    def delete_job(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        if job.get("status") in ("running", "syncing"):
            raise HTTPException(
                409, "Job đang chạy hoặc đang đồng bộ; hãy hủy trước khi xoá."
            )
        store.remove_from_queue(job_id)
        store.delete_job_alerts(job_id)
        artifacts.delete_prefix(f"jobs/{job_id}/")
        artifacts.delete_prefix(f"site_jobs/{job_id}/")
        artifacts.delete_prefix(f"uploads/{job_id}/")
        store.delete_job(job_id)
        broker.publish("global", "job_update", {"job_id": job_id, "deleted": True})
        return {"deleted": True, "job_id": job_id}

    @app.post("/api/jobs/{job_id}/cancel", dependencies=hdr_auth)
    async def cancel_job(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        st = job.get("status")
        if st in ("done", "error", "cancelled"):
            return {"status": st}
        if st == "queued":
            store.remove_from_queue(job_id)
            updated = store.update_job(
                job_id, status="cancelled", finished_at=time.time()
            )
            if updated:
                enriched = _enrich_job(updated)
                broker.publish("global", "job_update", enriched)
                broker.publish(f"job:{job_id}", "status", enriched)
                broker.publish(f"job:{job_id}", "done", enriched)
            return {"status": "cancelled"}
        if preview_recorder.has_session(job_id):
            await preview_recorder.finish_session(job_id, cancel=True)
            return {"status": "cancelled"}
        if (job.get("options") or {}).get("record_only"):
            updated = store.update_job(
                job_id, status="cancelled", finished_at=time.time()
            )
            if updated:
                enriched = _enrich_job(updated)
                broker.publish("global", "job_update", enriched)
                broker.publish(f"job:{job_id}", "status", enriched)
                broker.publish(f"job:{job_id}", "done", enriched)
            return {"status": "cancelled"}
        await gpu.cancel_job(job_id)
        if raw_recorder.has_session(job_id):
            raw_key = await raw_recorder.stop_and_finalize(job_id)
            if raw_key:
                store.update_job(job_id, raw_video_key=raw_key)
        return {"status": "cancelling"}

    @app.post("/api/jobs/{job_id}/finish", dependencies=hdr_auth)
    async def finish_job(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        st = job.get("status")
        if st in ("done", "error", "cancelled"):
            return {"status": st}
        if preview_recorder.has_session(job_id):
            updated = await preview_recorder.finish_session(job_id, cancel=False)
            return {"status": (updated or {}).get("status") or "done"}
        if (job.get("options") or {}).get("record_only"):
            updated = store.update_job(
                job_id, status="cancelled", finished_at=time.time()
            )
            if updated:
                enriched = _enrich_job(updated)
                broker.publish("global", "job_update", enriched)
                broker.publish(f"job:{job_id}", "status", enriched)
                broker.publish(f"job:{job_id}", "done", enriched)
            return {"status": "cancelled"}
        if st == "running":
            await gpu.finish_job(job_id)
            return {"status": "finishing"}
        return {"status": st}

    # ---- Per-Job Live & SSE ----
    @app.get("/api/jobs/{job_id}/events", dependencies=media_auth)
    async def job_events(job_id: str) -> StreamingResponse:
        job = _enrich_job(_get_job_or_404(job_id))
        if job["status"] in ("done", "error", "cancelled"):
            async def _terminal_stream():
                yield format_sse("status", job)
                yield format_sse("done", job)

            return StreamingResponse(
                _terminal_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        initial: list[tuple[str, Any]] = [("status", job)]
        return StreamingResponse(
            broker.subscribe(f"job:{job_id}", initial=initial),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _live_frame_response(job_id: str, is_site: bool = False) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("status") != "running":
            raise HTTPException(404, "Job không ở trạng thái đang chạy")
        jpg = await gpu.live_frame(job_id, is_site=is_site)
        if not jpg:
            raise HTTPException(404, "Chưa có khung hình")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def _live_stream_response(job_id: str, is_site: bool = False) -> StreamingResponse:
        _get_job_or_404(job_id)

        def _is_active() -> bool:
            cur = store.get_job(job_id)
            return cur is not None and cur.get("status") in ("queued", "running")

        async def _proxy_stream():
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                cur = store.get_job(job_id)
                if cur is None or cur.get("status") in ("done", "error", "cancelled"):
                    return
                if cur.get("status") == "running":
                    break
                await asyncio.sleep(0.1)
            async for chunk in gpu.stream_mjpeg(
                job_id, is_site=is_site, should_continue=_is_active
            ):
                yield chunk

        return StreamingResponse(
            _proxy_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/live", dependencies=media_auth)
    async def live_frame(job_id: str) -> Response:
        return await _live_frame_response(job_id, is_site=False)

    @app.get("/api/jobs/{job_id}/live/stream", dependencies=media_auth)
    async def live_stream(job_id: str) -> StreamingResponse:
        return await _live_stream_response(job_id, is_site=False)

    @app.websocket("/api/jobs/{job_id}/live/ws")
    async def live_ws(ws: WebSocket, job_id: str, st: str | None = None) -> None:
        await _serve_job_live_ws(ws, job_id, is_site=False, st=st)

    @app.get("/api/jobs/{job_id}/live/events", dependencies=hdr_auth)
    async def live_events(job_id: str, after: int = 0) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        if job.get("status") in ("running", "syncing"):
            res = await gpu.live_events(job_id, after=after)
            if res is not None:
                return res
        return {"meta": None, "status": None, "events": [], "job": job.get("status")}

    def _raise_gpu_http(exc: GPUClientError) -> None:
        raise HTTPException(exc.status_code if 400 <= exc.status_code < 600 else 502, exc.detail)

    @app.get("/api/jobs/{job_id}/masks", dependencies=hdr_auth)
    async def get_job_masks(job_id: str) -> dict[str, Any]:
        _get_job_or_404(job_id)
        try:
            return await gpu.get_job_masks(job_id)
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.post("/api/jobs/{job_id}/masks/add", dependencies=hdr_auth)
    async def add_job_mask(job_id: str, request: Request) -> dict[str, Any]:
        _get_job_or_404(job_id)
        body = await request.json()
        try:
            return await gpu.add_job_mask(job_id, body or {})
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.delete("/api/jobs/{job_id}/masks/{artifact_id}", dependencies=hdr_auth)
    async def delete_job_mask(job_id: str, artifact_id: int) -> dict[str, Any]:
        _get_job_or_404(job_id)
        try:
            return await gpu.delete_job_mask(job_id, artifact_id)
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.post("/api/jobs/{job_id}/masks/clear", dependencies=hdr_auth)
    async def clear_job_masks(job_id: str) -> dict[str, Any]:
        _get_job_or_404(job_id)
        try:
            return await gpu.clear_job_masks(job_id)
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.post("/api/jobs/{job_id}/masks/resegment", dependencies=hdr_auth)
    async def resegment_job_masks(job_id: str) -> dict[str, Any]:
        _get_job_or_404(job_id)
        try:
            return await gpu.resegment_job_masks(job_id)
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.post("/api/jobs/{job_id}/masks/preset/save", dependencies=hdr_auth)
    async def save_job_mask_preset(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        src = (job.get("source") or job.get("name") or job_id).strip()
        try:
            masks_data = await gpu.get_job_masks(job_id)
        except GPUClientError as exc:
            _raise_gpu_http(exc)
        preset_key = _camera_preset_key(src)
        preset_obj = {
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source_masked": mask_stream_url(src),
            "width": masks_data.get("width", 960),
            "height": masks_data.get("height", 540),
            "artifacts": masks_data.get("artifacts") or [],
        }
        artifacts.put_bytes(
            preset_key,
            json.dumps(preset_obj, ensure_ascii=False, indent=2).encode("utf-8"),
            content_type="application/json",
        )
        return {
            "ok": True,
            "count": len(preset_obj["artifacts"]),
            "saved_at": preset_obj["saved_at"],
        }

    @app.post("/api/jobs/{job_id}/masks/preset/load", dependencies=hdr_auth)
    async def load_job_mask_preset(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        src = (job.get("source") or job.get("name") or job_id).strip()
        preset_key = _camera_preset_key(src)
        if not artifacts.exists(preset_key):
            raise HTTPException(404, "Chưa có preset mask nào được lưu cho camera này")
        preset_obj = json.loads(artifacts.get_bytes(preset_key).decode("utf-8"))
        try:
            return await gpu.apply_job_masks(job_id, preset_obj.get("artifacts") or [])
        except GPUClientError as exc:
            _raise_gpu_http(exc)

    @app.get("/api/camera-presets", dependencies=hdr_auth)
    def get_camera_preset_info(source: str = "") -> dict[str, Any]:
        src = (source or "").strip()
        if not src:
            return {"exists": False, "count": 0, "saved_at": None}
        preset_key = _camera_preset_key(src)
        if not artifacts.exists(preset_key):
            return {"exists": False, "count": 0, "saved_at": None}
        try:
            obj = json.loads(artifacts.get_bytes(preset_key).decode("utf-8"))
            return {
                "exists": True,
                "count": len(obj.get("artifacts") or []),
                "saved_at": obj.get("saved_at"),
            }
        except Exception:  # noqa: BLE001
            return {"exists": False, "count": 0, "saved_at": None}

    async def _slice_alert_clip_from_video(
        job_id: str,
        job: dict[str, Any],
        alert_ref: str,
        matched: dict[str, Any] | None,
    ) -> str | None:
        """On-demand H.264 clip fallback using ffmpeg when GPU worker didn't pre-export clip.mp4."""
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            return None

        key = job.get("key")
        task_name = matched.get("task") if matched else None
        start_s = matched.get("start_s") if matched else None
        end_s = matched.get("end_s") if matched else None

        if (start_s is None or end_s is None) and artifacts.exists(f"jobs/{job_id}/result.json"):
            try:
                res = json.loads(artifacts.get_bytes(f"jobs/{job_id}/result.json").decode("utf-8"))
                for idx, ev in enumerate(res.get("events") or []):
                    ev_id_str = str(ev.get("event_id") if ev.get("event_id") is not None else "")
                    norm_ev_id = str(ev.get("event_id") or f"e{idx + 1}")
                    ev_task = str(ev.get("task") or "")
                    if alert_ref in (ev_id_str, norm_ev_id, ev_task) or (task_name and ev_task == task_name):
                        task_name = task_name or ev_task or None
                        start_s = ev.get("start_time_s", ev.get("start_s"))
                        end_s = ev.get("end_time_s", ev.get("end_s"))
                        break
            except Exception:  # noqa: BLE001
                pass

        if start_s is None and end_s is None:
            return None
        s_val = float(start_s if start_s is not None else end_s)
        e_val = float(end_s if end_s is not None else start_s)
        if e_val < s_val:
            s_val, e_val = e_val, s_val
        t0 = max(0.0, s_val - 0.5)
        dur = max(1.5, min(30.0, (e_val - s_val) + 1.0))

        cache_key = (
            f"jobs/{job_id}/files/{key}/vlm_inputs/{task_name}/clip.mp4"
            if (key and task_name)
            else f"jobs/{job_id}/alerts/{alert_ref}/clip.mp4"
        )
        if artifacts.exists(cache_key):
            return cache_key

        src_key = None
        for cand_vid in (
            f"jobs/{job_id}/live.mp4",
            f"jobs/{job_id}/raw.mp4",
            f"jobs/{job_id}/raw_live.mp4",
            job.get("upload_key"),
        ):
            if cand_vid and artifacts.exists(cand_vid):
                src_key = cand_vid
                break
        if not src_key:
            return None

        local_src = artifacts.local_path(src_key)
        with tempfile.TemporaryDirectory(prefix="ef_clip_") as td:
            td_p = Path(td)
            if local_src is None or not local_src.is_file():
                in_path = td_p / "input.mp4"
                in_path.write_bytes(artifacts.get_bytes(src_key))
            else:
                in_path = local_src
            out_path = td_p / "clip.mp4"
            cmd = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{t0:.3f}",
                "-i",
                str(in_path),
                "-t",
                f"{dur:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-y",
                str(out_path),
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                await asyncio.wait_for(proc.communicate(), timeout=20.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
                return None
            if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
                return None
            artifacts.put_bytes(cache_key, out_path.read_bytes(), content_type="video/mp4")
        return cache_key

    async def _serve_alert_media(
        job_id: str, alert_ref: str, filename: str, media_type: str
    ) -> Response:
        if (
            not alert_ref
            or any(c in alert_ref for c in ("/", "\\", "\x00"))
            or alert_ref in (".", "..")
        ):
            raise HTTPException(400, "Mã cảnh báo không hợp lệ")
        job = _get_job_or_404(job_id)
        if job.get("artifacts_synced"):
            key = job.get("key")
            cands: list[str] = []
            if key:
                cands.append(f"jobs/{job_id}/files/{key}/vlm_inputs/{alert_ref}/{filename}")
            alerts_list, _, _ = store.list_alerts(job_id=job_id, limit=1000, offset=0)
            matched = next(
                (
                    a
                    for a in alerts_list
                    if str(a.get("event_id")) == alert_ref
                    or str(a.get("task")) == alert_ref
                    or str(a.get("alert_id")) == alert_ref
                ),
                None,
            )
            if matched is None and alert_ref.isdigit():
                idx_1 = int(alert_ref) - 1
                review_alerts = [
                    a
                    for a in alerts_list
                    if str(a.get("decision") or "").upper() in ("ANOMALY", "CANDIDATE")
                ]
                if 0 <= idx_1 < len(review_alerts):
                    matched = review_alerts[idx_1]
                else:
                    anoms = [a for a in alerts_list if str(a.get("decision") or "").upper() == "ANOMALY"]
                    if 0 <= idx_1 < len(anoms):
                        matched = anoms[idx_1]
                    elif 0 <= idx_1 < len(alerts_list):
                        matched = alerts_list[idx_1]
            if matched:
                task_name = matched.get("task")
                if task_name and key:
                    cands.append(f"jobs/{job_id}/files/{key}/vlm_inputs/{task_name}/{filename}")
                if filename == "clip.mp4" and matched.get("clip_url"):
                    prefix = f"/api/jobs/{job_id}/files/"
                    if str(matched["clip_url"]).startswith(prefix):
                        rel = str(matched["clip_url"])[len(prefix) :]
                        cands.append(f"jobs/{job_id}/files/{rel}")
            cands.append(f"jobs/{job_id}/alerts/{alert_ref}/{filename}")
            for cand in cands:
                if artifacts.exists(cand):
                    return _serve_artifact(
                        cand, media_type=media_type, headers={"Cache-Control": "no-store"}
                    )
            suffix = f"/vlm_inputs/{alert_ref}/{filename}"
            for k in artifacts.list_keys(f"jobs/{job_id}/files/"):
                if k.endswith(suffix):
                    return _serve_artifact(
                        k, media_type=media_type, headers={"Cache-Control": "no-store"}
                    )
            if filename == "clip.mp4":
                sliced_key = await _slice_alert_clip_from_video(job_id, job, alert_ref, matched)
                if sliced_key and artifacts.exists(sliced_key):
                    return _serve_artifact(
                        sliced_key, media_type=media_type, headers={"Cache-Control": "no-store"}
                    )
            raise HTTPException(404, f"Không tìm thấy {filename} cho cảnh báo này")

        if job.get("status") in ("running", "syncing"):
            raw = await (
                gpu.alert_clip(job_id, alert_ref)
                if filename == "clip.mp4"
                else gpu.alert_sheet(job_id, alert_ref)
            )
            if raw is not None:
                return Response(
                    raw, media_type=media_type, headers={"Cache-Control": "no-store"}
                )
        raise HTTPException(404, f"Chưa có {filename} cho cảnh báo này")

    @app.get("/api/jobs/{job_id}/alerts/{alert_ref}/clip", dependencies=media_auth)
    async def job_alert_clip(job_id: str, alert_ref: str) -> Response:
        return await _serve_alert_media(job_id, alert_ref, "clip.mp4", "video/mp4")

    @app.get("/api/jobs/{job_id}/alerts/{alert_ref}/sheet", dependencies=media_auth)
    async def job_alert_sheet(job_id: str, alert_ref: str) -> Response:
        return await _serve_alert_media(job_id, alert_ref, "sheet.jpg", "image/jpeg")

    async def _open_preview_ffmpeg(
        ffmpeg_exe: str,
        src: str,
        transport: str | None,
        timeout_s: float = 8.0,
    ) -> tuple[asyncio.subprocess.Process | None, bytes | None, bytearray, str]:
        cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
        if transport:
            cmd += ["-rtsp_transport", transport]
        cmd += [
            "-probesize",
            "131072",
            "-analyzeduration",
            "300000",
            "-flags",
            "low_delay",
            "-flush_packets",
            "1",
            "-i",
            src,
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "scale='min(720,iw)':-2",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "8",
            "pipe:1",
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        buf = bytearray()
        first_jpg = await read_first_jpeg(proc, buf, timeout_s=timeout_s)
        if first_jpg:
            return proc, first_jpg, buf, ""
        await terminate_subprocess(proc)
        stderr_txt = ""
        if proc.stderr is not None:
            with contextlib.suppress(Exception):
                raw_err = await asyncio.wait_for(proc.stderr.read(4096), timeout=1.0)
                stderr_txt = mask_stream_url(raw_err.decode("utf-8", "replace").strip())
        if not stderr_txt:
            stderr_txt = f"Timed out or no frames received from {mask_stream_url(src)}"
        else:
            stderr_txt = " ".join(stderr_txt.splitlines())[:280]
        return None, None, bytearray(), stderr_txt

    def _verify_ws_auth(ws: WebSocket, st: str | None) -> bool:
        if not auth.enabled:
            return True
        if st and auth.verify_stream_ticket(st):
            return True
        auth_hdr = ws.headers.get("authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            tok = auth_hdr[7:].strip()
            if tok and auth.verify_header_token(tok):
                return True
        x_key = (ws.headers.get("x-backend-key") or "").strip()
        if x_key and auth.verify_header_token(x_key):
            return True
        return False

    async def _serve_ws_latest_frames(
        ws: WebSocket,
        slot: LatestFrameSlot,
        stop_ev: asyncio.Event,
        *,
        finish_slot: bool = True,
    ) -> None:
        credits = 2
        credit_ev = asyncio.Event()

        async def _recv_loop() -> None:
            nonlocal credits
            try:
                while not stop_ev.is_set():
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        stop_ev.set()
                        return
                    txt = msg.get("text")
                    if txt == "a":
                        credits = min(2, credits + 1)
                        credit_ev.set()
            except (WebSocketDisconnect, RuntimeError):
                stop_ev.set()
            except Exception:  # noqa: BLE001
                stop_ev.set()

        recv_task = asyncio.create_task(_recv_loop())
        last_seq = 0
        try:
            while not stop_ev.is_set():
                if credits <= 0:
                    credit_ev.clear()
                    if credits <= 0 and not stop_ev.is_set():
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(credit_ev.wait(), timeout=0.6)
                        if credits <= 0 and not stop_ev.is_set():
                            credits = 1
                if stop_ev.is_set():
                    break
                jpg, seq, done = await slot.wait_next(last_seq, timeout=15.0)
                if stop_ev.is_set():
                    break
                if jpg is not None and seq != last_seq:
                    await asyncio.wait_for(ws.send_bytes(jpg), timeout=8.0)
                    last_seq = seq
                    credits = max(0, credits - 1)
                if done:
                    break
        except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
            pass
        finally:
            stop_ev.set()
            if finish_slot:
                slot.finish()
            recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await recv_task

    async def _open_preview_source(src: str) -> tuple[
        asyncio.subprocess.Process | None,
        bytes | None,
        bytearray,
        Any,
        bytes | None,
        str,
    ]:
        parsed = urlparse(src)
        scheme = (parsed.scheme or "").lower()
        allowed_schemes = {"rtsp", "rtsps", "rtmp", "rtmps", "http", "https"}
        if scheme not in allowed_schemes and not gpu.base_url:
            raise HTTPException(400, "Preview URL must use rtsp://, rtmp://, or http(s)://")

        ffmpeg_exe = shutil.which("ffmpeg") if scheme in allowed_schemes else None
        if not ffmpeg_exe and not gpu.base_url:
            raise HTTPException(503, "ffmpeg is not installed on backend and GPU Worker is not configured")

        proc: asyncio.subprocess.Process | None = None
        first_jpg: bytes | None = None
        buf = bytearray()
        last_err = ""

        if ffmpeg_exe:
            transports: list[str | None] = ["udp", "tcp"] if scheme in ("rtsp", "rtsps") else [None]
            for tr in transports:
                proc, first_jpg, buf, err_txt = await _open_preview_ffmpeg(ffmpeg_exe, src, tr, timeout_s=6.0)
                if proc is not None and first_jpg is not None:
                    break
                last_err = err_txt
                low = err_txt.lower()
                if any(tok in low for tok in ("401", "unauthorized", "connection refused", "name or service not known", "no route to host")):
                    break

        gpu_iter = None
        first_gpu_chunk: bytes | None = None
        if proc is None and gpu.base_url:
            try:
                it = gpu.stream_preview_mjpeg(src).__aiter__()
                first_gpu_chunk = await asyncio.wait_for(it.__anext__(), timeout=12.0)
                gpu_iter = it
            except StopAsyncIteration:
                last_err = last_err or "GPU Worker returned empty preview stream"
            except Exception as exc:  # noqa: BLE001
                last_err = last_err or f"GPU Worker preview failed: {exc}"

        return proc, first_jpg, buf, gpu_iter, first_gpu_chunk, last_err

    async def _serve_job_live_ws(
        ws: WebSocket, job_id: str, *, is_site: bool = False, st: str | None = None
    ) -> None:
        if not _verify_ws_auth(ws, st):
            await ws.close(code=4401)
            return
        await ws.accept()
        job = store.get_job(job_id)
        if job is None or (is_site and job.get("job_type") != "site"):
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({"error": "Job not found"}))
                await ws.close(code=4404)
            return

        stop_ev = asyncio.Event()
        slot = LatestFrameSlot()

        def _is_active() -> bool:
            if stop_ev.is_set():
                return False
            cur = store.get_job(job_id)
            return cur is not None and cur.get("status") in ("queued", "running")

        async def _producer() -> None:
            buf = bytearray()
            try:
                deadline = time.monotonic() + 120.0
                while time.monotonic() < deadline and not stop_ev.is_set():
                    cur = store.get_job(job_id)
                    if cur is None or cur.get("status") in ("done", "error", "cancelled"):
                        return
                    if cur.get("status") == "running":
                        break
                    await asyncio.sleep(0.1)
                async for chunk in gpu.stream_mjpeg(
                    job_id, is_site=is_site, should_continue=_is_active
                ):
                    if stop_ev.is_set():
                        return
                    buf.extend(chunk)
                    jpg = extract_latest_jpeg(buf)
                    if jpg is not None:
                        slot.put(jpg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                slot.finish(str(exc))
                return
            finally:
                slot.finish()

        prod_task = asyncio.create_task(_producer())
        try:
            await _serve_ws_latest_frames(ws, slot, stop_ev)
        finally:
            stop_ev.set()
            prod_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prod_task
            with contextlib.suppress(Exception):
                await ws.close()

    @app.post("/api/realtime/preview/jobs", dependencies=hdr_auth)
    async def start_preview_recording_job(payload: dict[str, Any]) -> dict[str, Any]:
        src = str((payload or {}).get("source") or "").strip()
        name = str((payload or {}).get("name") or "").strip()
        session = await preview_recorder.start_session(src, name=name)
        return {"job_id": session.job_id, "status": "running", "name": session.name}

    def _get_active_preview_session(job_id: str):
        session = preview_recorder.get_session(job_id)
        if session is not None:
            return session
        job = store.get_job(job_id)
        if job is not None:
            raise HTTPException(409, "Preview recording session has already ended")
        raise HTTPException(404, "Preview recording session not found")

    @app.get("/api/realtime/preview/stream", dependencies=media_auth)
    async def realtime_preview_stream(source: str = "", job_id: str = "") -> StreamingResponse:
        jid = (job_id or "").strip()
        if jid:
            session = _get_active_preview_session(jid)

            async def _stream_session_mjpeg():
                session.attach()
                last_seq = 0
                try:
                    while True:
                        jpg, seq, done = await session.slot.wait_next(last_seq, timeout=15.0)
                        if jpg is not None and seq != last_seq:
                            last_seq = seq
                            yield mjpeg_part(jpg)
                        if done:
                            break
                finally:
                    session.detach()

            return StreamingResponse(
                _stream_session_mjpeg(),
                media_type="multipart/x-mixed-replace; boundary=frame",
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                    "Pragma": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        src = (source or "").strip()
        if not src:
            raise HTTPException(400, "Missing camera source URL for preview")
        proc, first_jpg, buf, gpu_iter, first_gpu_chunk, last_err = await _open_preview_source(src)

        if proc is None and first_gpu_chunk is None:
            raise HTTPException(
                502,
                f"Cannot open camera preview ({mask_stream_url(src)}): {last_err or 'connection failed'}",
            )

        async def _stream_mjpeg():
            if proc is not None and first_jpg is not None:
                stderr_task = drain_stderr_bg(proc)
                yield mjpeg_part(first_jpg)
                try:
                    assert proc.stdout is not None
                    while True:
                        jpg = extract_latest_jpeg(buf)
                        if jpg is not None:
                            yield mjpeg_part(jpg)
                        try:
                            chunk = await asyncio.wait_for(proc.stdout.read(8192), timeout=15.0)
                        except asyncio.TimeoutError:
                            break
                        if not chunk:
                            break
                        buf.extend(chunk)
                finally:
                    stderr_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await stderr_task
                    await terminate_subprocess(proc)
            elif gpu_iter is not None and first_gpu_chunk is not None:
                yield first_gpu_chunk
                async for chunk in gpu_iter:
                    yield chunk

        return StreamingResponse(
            _stream_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/api/realtime/preview/ws")
    async def realtime_preview_ws(
        ws: WebSocket, source: str = "", job_id: str = "", st: str | None = None
    ) -> None:
        if not _verify_ws_auth(ws, st):
            await ws.close(code=4401)
            return
        await ws.accept()
        jid = (job_id or "").strip()
        if jid:
            try:
                session = _get_active_preview_session(jid)
            except HTTPException as exc:
                with contextlib.suppress(Exception):
                    await ws.send_text(json.dumps({"error": str(exc.detail)}))
                    await ws.close(code=4400 if exc.status_code < 500 else 4503)
                return

            stop_ev = asyncio.Event()
            session.attach()
            try:
                await _serve_ws_latest_frames(ws, session.slot, stop_ev, finish_slot=False)
            finally:
                session.detach()
                with contextlib.suppress(Exception):
                    await ws.close()
            return

        src = (source or "").strip()
        if not src:
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({"error": "Missing camera source URL for preview"}))
                await ws.close(code=4400)
            return

        try:
            proc, first_jpg, buf, gpu_iter, first_gpu_chunk, last_err = await _open_preview_source(src)
        except HTTPException as exc:
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({"error": str(exc.detail)}))
                await ws.close(code=4400 if exc.status_code < 500 else 4503)
            return

        if proc is None and first_gpu_chunk is None:
            msg = f"Cannot open camera preview ({mask_stream_url(src)}): {last_err or 'connection failed'}"
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({"error": msg}))
                await ws.close(code=4502)
            return

        slot = LatestFrameSlot()
        stop_ev = asyncio.Event()
        stderr_task: asyncio.Task[None] | None = None

        async def _producer() -> None:
            try:
                if proc is not None and first_jpg is not None:
                    slot.put(first_jpg)
                    assert proc.stdout is not None
                    while not stop_ev.is_set():
                        jpg = extract_latest_jpeg(buf)
                        if jpg is not None:
                            slot.put(jpg)
                        try:
                            chunk = await asyncio.wait_for(proc.stdout.read(8192), timeout=15.0)
                        except asyncio.TimeoutError:
                            break
                        if not chunk:
                            break
                        buf.extend(chunk)
                elif gpu_iter is not None and first_gpu_chunk is not None:
                    gbuf = bytearray(first_gpu_chunk)
                    jpg0 = extract_latest_jpeg(gbuf)
                    if jpg0 is not None:
                        slot.put(jpg0)
                    async for chunk in gpu_iter:
                        if stop_ev.is_set():
                            break
                        gbuf.extend(chunk)
                        jpg = extract_latest_jpeg(gbuf)
                        if jpg is not None:
                            slot.put(jpg)
            except asyncio.CancelledError:
                raise
            finally:
                slot.finish()

        if proc is not None:
            stderr_task = drain_stderr_bg(proc)
        prod_task = asyncio.create_task(_producer())
        try:
            await _serve_ws_latest_frames(ws, slot, stop_ev)
        finally:
            stop_ev.set()
            prod_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prod_task
            if stderr_task is not None:
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stderr_task
            if proc is not None:
                await terminate_subprocess(proc)
            with contextlib.suppress(Exception):
                await ws.close()

    # ---- Synced Single-Cam Replay Artifacts ----
    @app.get("/api/jobs/{job_id}/result", dependencies=hdr_auth)
    async def job_result(job_id: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("artifacts_synced"):
            return _serve_artifact(f"jobs/{job_id}/result.json", media_type="application/json")
        if job.get("status") == "done":
            raise HTTPException(404, "Không tìm thấy result.json")
        raise HTTPException(409, "Job chưa xong")

    @app.get("/api/jobs/{job_id}/video", dependencies=media_auth)
    async def job_video(job_id: str, kind: str = "live") -> Response:
        job = _get_job_or_404(job_id)
        upload_key = job.get("upload_key")
        raw_key = f"jobs/{job_id}/raw.mp4"
        raw_live_key = f"jobs/{job_id}/raw_live.mp4"
        if kind in ("original", "raw"):
            if artifacts.exists(raw_key):
                return _serve_artifact(raw_key, media_type="video/mp4")
            if artifacts.exists(raw_live_key):
                return _serve_artifact(raw_live_key, media_type="video/mp4")
            if upload_key and artifacts.exists(upload_key):
                return _serve_artifact(upload_key, media_type="video/mp4")
            raise HTTPException(404, "Không còn video gốc")

        live_key = f"jobs/{job_id}/live.mp4"
        if job.get("artifacts_synced"):
            if artifacts.exists(live_key):
                return _serve_artifact(live_key, media_type="video/mp4")
            if artifacts.exists(raw_key):
                return _serve_artifact(raw_key, media_type="video/mp4")
            if upload_key and artifacts.exists(upload_key):
                return _serve_artifact(upload_key, media_type="video/mp4")
            raise HTTPException(404, "Không có video kết quả")

        if job.get("status") in ("running", "syncing"):
            raw = await gpu.fetch_artifact_bytes(job_id, "live.mp4")
            if raw is not None:
                return Response(raw, media_type="video/mp4")
        if artifacts.exists(raw_key):
            return _serve_artifact(raw_key, media_type="video/mp4")
        if upload_key and artifacts.exists(upload_key):
            return _serve_artifact(upload_key, media_type="video/mp4")
        raise HTTPException(404, "Chưa có video")

    @app.get("/api/jobs/{job_id}/map", dependencies=media_auth)
    async def job_map(job_id: str) -> Response:
        job = _get_job_or_404(job_id)
        map_key = f"jobs/{job_id}/map.png"
        if job.get("artifacts_synced"):
            if artifacts.exists(map_key):
                return _serve_artifact(
                    map_key,
                    media_type="image/png",
                    headers={"Cache-Control": "no-store"},
                )
            raise HTTPException(404, "Không có ảnh map")
        if job.get("status") in ("running", "syncing"):
            png = await gpu.live_map(job_id)
            if png:
                return Response(
                    png, media_type="image/png", headers={"Cache-Control": "no-store"}
                )
        raise HTTPException(404, "Chưa có map")

    @app.get("/api/jobs/{job_id}/map/data", dependencies=hdr_auth)
    async def job_map_data(job_id: str, full: int = 0) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        md_key = f"jobs/{job_id}/map_data.json"
        if job.get("artifacts_synced") and artifacts.exists(md_key):
            data = json.loads(artifacts.get_bytes(md_key).decode("utf-8"))
            if not full and isinstance(data, dict) and "frames" in data:
                data = {k: v for k, v in data.items() if k != "frames"}
            return data
        if job.get("status") in ("running", "syncing"):
            live_md = await gpu.live_map_data(job_id, full=full)
            if live_md is not None:
                return live_md
        return {
            "has_map": False,
            "version": 0,
            "fps": 25.0,
            "people": [],
            "artifacts": [],
        }

    @app.get("/api/jobs/{job_id}/files/{path:path}", dependencies=media_auth)
    async def job_file(job_id: str, path: str) -> Response:
        job = _get_job_or_404(job_id)
        try:
            rel = validate_key(path)
        except ValueError as exc:
            raise HTTPException(400, f"Đường dẫn không hợp lệ: {exc}") from exc

        if job.get("artifacts_synced"):
            cand1 = f"jobs/{job_id}/files/{rel}"
            if artifacts.exists(cand1):
                return _serve_artifact(cand1)
            cand2 = f"jobs/{job_id}/{rel}"
            if artifacts.exists(cand2):
                return _serve_artifact(cand2)
            raise HTTPException(404, "Không tìm thấy file")

        if job.get("status") in ("running", "syncing"):
            raw = await gpu.fetch_artifact_bytes(job_id, f"files/{rel}")
            if raw is None:
                raw = await gpu.fetch_artifact_bytes(job_id, rel)
            if raw is not None:
                return Response(raw)
        raise HTTPException(404, "Chưa có kết quả")

    # ---- Alerts & Review ----
    @app.get("/api/alerts/export.csv", dependencies=media_auth)
    def export_alerts_csv(
        job_id: str | None = None,
        decision: str | None = None,
        behavior: str | None = None,
        review: str | None = None,
        min_conf: float | None = None,
        q: str | None = None,
    ) -> Response:
        items, _, _ = store.list_alerts(
            job_id=job_id,
            decision=decision,
            behavior=behavior,
            review=review,
            min_conf=min_conf,
            q=q,
            limit=10000,
            offset=0,
        )
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
        writer.writerow(
            [
                "alert_id",
                "job_id",
                "job_name",
                "event_id",
                "cam",
                "track_id",
                "artifact_id",
                "decision",
                "behavior",
                "confidence",
                "start_s",
                "end_s",
                "review",
                "evidence",
            ]
        )
        for a in items:
            writer.writerow(
                [
                    a.get("alert_id", ""),
                    a.get("job_id", ""),
                    a.get("job_name", ""),
                    a.get("event_id", ""),
                    a.get("cam", ""),
                    a.get("track_id", ""),
                    a.get("artifact_id", ""),
                    a.get("decision", ""),
                    a.get("behavior", ""),
                    "" if a.get("confidence") is None else a.get("confidence"),
                    "" if a.get("start_s") is None else a.get("start_s"),
                    "" if a.get("end_s") is None else a.get("end_s"),
                    a.get("review") or "",
                    a.get("evidence", ""),
                ]
            )
        return Response(
            content=buf.getvalue().encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="alerts.csv"'},
        )

    @app.get("/api/alerts", dependencies=hdr_auth)
    def list_alerts(
        job_id: str | None = None,
        decision: str | None = None,
        behavior: str | None = None,
        review: str | None = None,
        min_conf: float | None = None,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        items, total, counts = store.list_alerts(
            job_id=job_id,
            decision=decision,
            behavior=behavior,
            review=review,
            min_conf=min_conf,
            q=q,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "total": total, "counts": counts}

    @app.patch("/api/alerts/{alert_id}", dependencies=hdr_auth)
    def review_alert(alert_id: str, payload: AlertReviewUpdate) -> dict[str, Any]:
        updated = store.update_alert_review(alert_id, payload.review)
        if updated is None:
            raise HTTPException(404, "Không tìm thấy cảnh báo")
        broker.publish(
            "global",
            "alert_reviewed",
            {
                "alert_id": updated["alert_id"],
                "job_id": updated["job_id"],
                "event_id": updated["event_id"],
                "review": updated["review"],
            },
        )
        return updated

    # ---- Calibrated Site Jobs ----
    @app.post("/api/site-jobs", dependencies=hdr_auth)
    async def create_site_job(request: Request) -> dict[str, Any]:
        form = await request.form()
        site_id = str(form.get("site") or "").strip()
        if not site_id:
            raise HTTPException(400, "Thiếu trường site")
        events_flag = str(form.get("events", "1")) != "0"

        job_id = uuid.uuid4().hex[:12]
        site_form: dict[str, str] = {"site": site_id, "events": "1" if events_flag else "0"}
        site_files: dict[str, dict[str, str]] = {}
        cam_videos: dict[str, str] = {}

        for field_name, val in form.multi_items():
            if field_name in ("site", "events"):
                continue
            if hasattr(val, "read") and getattr(val, "filename", None):
                is_calib = field_name == "calib_all" or field_name.startswith("calib_")
                safe_name = _safe_filename(val.filename, f"{field_name}.bin")
                sub = "calib" if is_calib else "cams"
                art_key = f"uploads/{job_id}/{sub}/{_safe_filename(field_name, 'f')}_{safe_name}"
                stored_key, orig_name = await _save_upload_to_store(
                    val, art_key, validate_video=not is_calib
                )
                site_files[field_name] = {
                    "key": stored_key,
                    "filename": orig_name,
                    "content_type": val.content_type or "application/octet-stream",
                }
                if not is_calib:
                    cam_id = (
                        f"C{len(cam_videos) + 1}"
                        if field_name.startswith("cam_")
                        else field_name
                    )
                    cam_videos[cam_id] = stored_key
            else:
                site_form[field_name] = str(val)

        if not cam_videos:
            artifacts.delete_prefix(f"uploads/{job_id}/")
            raise HTTPException(400, "Cần ít nhất một video camera cho site-job")

        cameras = list(cam_videos.keys())
        stages = list(SITE_STAGES_EV if events_flag else SITE_STAGES)
        now = time.time()
        record = {
            "job_id": job_id,
            "job_type": "site",
            "status": "queued",
            "stage": 0,
            "stages": stages,
            "progress": 0.0,
            "key": None,
            "error": None,
            "name": f"Site {site_id} ({len(cameras)} cam)",
            "source": "",
            "upload_key": None,
            "options": {"events": events_flag},
            "realtime": False,
            "artifacts_synced": False,
            "n_alerts": 0,
            "summary": None,
            "site_id": site_id,
            "cameras": cameras,
            "cam_videos": cam_videos,
            "site_form": site_form,
            "site_files": site_files,
            "log": [],
            "created_at": now,
            "finished_at": None,
        }
        store.create_job(record)
        pos = store.enqueue_job(job_id)
        enriched = _enrich_job(record)
        enriched["queue_position"] = pos
        broker.publish("global", "job_update", enriched)
        dispatcher.notify()
        return {
            "job_id": job_id,
            "status": "queued",
            "queue_position": pos,
            "cameras": cameras,
            "events": events_flag,
        }

    @app.get("/api/site-jobs/{job_id}", dependencies=hdr_auth)
    def get_site_job(job_id: str) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        enriched = _enrich_job(job)
        end_t = job.get("finished_at") or time.time()
        enriched["elapsed"] = max(0, round(float(end_t) - float(job.get("created_at") or end_t)))
        return enriched

    @app.get("/api/site-jobs/{job_id}/result", dependencies=hdr_auth)
    def site_job_result(job_id: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        if job.get("artifacts_synced"):
            return _serve_artifact(
                f"site_jobs/{job_id}/site_result.json", media_type="application/json"
            )
        if job.get("status") == "done":
            raise HTTPException(404, "Không tìm thấy site_result.json")
        raise HTTPException(409, "Job chưa xong")

    @app.get("/api/site-jobs/{job_id}/result/{cam}", dependencies=hdr_auth)
    def site_job_cam_result(job_id: str, cam: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        try:
            safe_cam = validate_key(cam)
        except ValueError as exc:
            raise HTTPException(400, f"Tên camera không hợp lệ: {exc}") from exc
        if "/" in safe_cam:
            raise HTTPException(400, "Tên camera không hợp lệ")
        key = f"site_jobs/{job_id}/cams/{safe_cam}/result.json"
        if job.get("artifacts_synced") and artifacts.exists(key):
            return _serve_artifact(key, media_type="application/json")
        raise HTTPException(404, "Chưa có kết quả engine cho camera này")

    @app.get("/api/site-jobs/{job_id}/files/{cam}/{path:path}", dependencies=media_auth)
    def site_job_cam_file(job_id: str, cam: str, path: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        try:
            safe_cam = validate_key(cam)
            safe_rel = validate_key(path)
        except ValueError as exc:
            raise HTTPException(400, f"Đường dẫn không hợp lệ: {exc}") from exc
        if "/" in safe_cam:
            raise HTTPException(400, "Tên camera không hợp lệ")
        key = f"site_jobs/{job_id}/cams/{safe_cam}/{safe_rel}"
        if job.get("artifacts_synced") and artifacts.exists(key):
            return _serve_artifact(key)
        raise HTTPException(404, "Không có file")

    @app.get("/api/site-jobs/{job_id}/cams/{cam}/alerts/{alert_ref}/clip", dependencies=media_auth)
    async def site_job_cam_alert_clip(job_id: str, cam: str, alert_ref: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        try:
            safe_cam = validate_key(cam)
        except ValueError as exc:
            raise HTTPException(400, f"Tên camera không hợp lệ: {exc}") from exc
        if "/" in safe_cam:
            raise HTTPException(400, "Tên camera không hợp lệ")
        if (
            not alert_ref
            or any(c in alert_ref for c in ("/", "\\", "\x00"))
            or alert_ref in (".", "..")
        ):
            raise HTTPException(400, "Mã cảnh báo không hợp lệ")
        if not job.get("artifacts_synced"):
            raise HTTPException(404, "Chưa đồng bộ clip cảnh báo cho site-job này")

        cam_prefix = f"site_jobs/{job_id}/cams/{safe_cam}"
        task_name: str | None = None
        start_s: Any = None
        end_s: Any = None

        cam_res_key = f"{cam_prefix}/result.json"
        if artifacts.exists(cam_res_key):
            try:
                cam_res = json.loads(artifacts.get_bytes(cam_res_key).decode("utf-8"))
                for idx, ev in enumerate(cam_res.get("events") or []):
                    ev_id_str = str(ev.get("event_id") if ev.get("event_id") is not None else "")
                    norm_ev_id = str(ev.get("event_id") or f"e{idx + 1}")
                    ev_task = str(ev.get("task") or "")
                    if alert_ref in (ev_id_str, norm_ev_id, ev_task):
                        task_name = ev_task or None
                        start_s = ev.get("start_time_s", ev.get("start_s"))
                        end_s = ev.get("end_time_s", ev.get("end_s"))
                        break
            except Exception:  # noqa: BLE001
                pass

        if start_s is None and end_s is None:
            site_res_key = f"site_jobs/{job_id}/site_result.json"
            if artifacts.exists(site_res_key):
                try:
                    site_res = json.loads(artifacts.get_bytes(site_res_key).decode("utf-8"))
                    for ev in site_res.get("events") or []:
                        if str(ev.get("id")) == alert_ref:
                            start_s = ev.get("t0")
                            end_s = ev.get("t1")
                            break
                except Exception:  # noqa: BLE001
                    pass

        cands = [f"{cam_prefix}/vlm_inputs/{alert_ref}/clip.mp4"]
        if task_name:
            cands.append(f"{cam_prefix}/vlm_inputs/{task_name}/clip.mp4")
        cands.append(f"{cam_prefix}/alerts/{alert_ref}/clip.mp4")
        for cand in cands:
            if artifacts.exists(cand):
                return _serve_artifact(
                    cand, media_type="video/mp4", headers={"Cache-Control": "no-store"}
                )

        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe and (start_s is not None or end_s is not None):
            s_val = float(start_s if start_s is not None else end_s)
            e_val = float(end_s if end_s is not None else start_s)
            if e_val < s_val:
                s_val, e_val = e_val, s_val
            t0 = max(0.0, s_val - 0.5)
            dur = max(1.5, min(30.0, (e_val - s_val) + 1.0))

            src_key: str | None = None
            vid_cands = [f"{cam_prefix}/live.mp4", f"site_jobs/{job_id}/videos/{safe_cam}.mp4"]
            for k in artifacts.list_keys(f"site_jobs/{job_id}/videos/"):
                if Path(k).stem == safe_cam:
                    vid_cands.append(k)
            cam_videos = job.get("cam_videos") or {}
            if safe_cam in cam_videos:
                vid_cands.append(cam_videos[safe_cam])
            for vc in vid_cands:
                if vc and artifacts.exists(vc):
                    src_key = vc
                    break

            if src_key:
                cache_key = (
                    f"{cam_prefix}/vlm_inputs/{task_name}/clip.mp4"
                    if task_name
                    else f"{cam_prefix}/alerts/{alert_ref}/clip.mp4"
                )
                local_src = artifacts.local_path(src_key)
                with tempfile.TemporaryDirectory(prefix="ef_site_clip_") as td:
                    td_p = Path(td)
                    if local_src is None or not local_src.is_file():
                        in_path = td_p / "input.mp4"
                        in_path.write_bytes(artifacts.get_bytes(src_key))
                    else:
                        in_path = local_src
                    out_path = td_p / "clip.mp4"
                    cmd = [
                        ffmpeg_exe,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{t0:.3f}",
                        "-i",
                        str(in_path),
                        "-t",
                        f"{dur:.3f}",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-y",
                        str(out_path),
                    ]
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    try:
                        await asyncio.wait_for(proc.communicate(), timeout=20.0)
                    except asyncio.TimeoutError:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        with contextlib.suppress(Exception):
                            await proc.wait()
                        proc = None
                    if (
                        proc is not None
                        and proc.returncode == 0
                        and out_path.is_file()
                        and out_path.stat().st_size > 0
                    ):
                        artifacts.put_bytes(
                            cache_key, out_path.read_bytes(), content_type="video/mp4"
                        )
                        return _serve_artifact(
                            cache_key,
                            media_type="video/mp4",
                            headers={"Cache-Control": "no-store"},
                        )

        raise HTTPException(404, "Không tìm thấy clip.mp4 cho cảnh báo này")

    @app.get("/api/site-jobs/{job_id}/live", dependencies=media_auth)
    async def site_live_frame(job_id: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        return await _live_frame_response(job_id, is_site=True)

    @app.get("/api/site-jobs/{job_id}/live/stream", dependencies=media_auth)
    async def site_live_stream(job_id: str) -> StreamingResponse:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        return await _live_stream_response(job_id, is_site=True)

    @app.websocket("/api/site-jobs/{job_id}/live/ws")
    async def site_live_ws(ws: WebSocket, job_id: str, st: str | None = None) -> None:
        await _serve_job_live_ws(ws, job_id, is_site=True, st=st)

    @app.get("/api/site-jobs/{job_id}/map", dependencies=media_auth)
    async def site_job_map(job_id: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        map_key = f"site_jobs/{job_id}/global_2d_map.png"
        if job.get("artifacts_synced"):
            if artifacts.exists(map_key):
                return _serve_artifact(
                    map_key, media_type="image/png", headers={"Cache-Control": "no-store"}
                )
            raise HTTPException(404, "Không có ảnh mặt bằng")
        if job.get("status") in ("running", "syncing"):
            png = await gpu.live_map(job_id, is_site=True)
            if png:
                return Response(
                    png, media_type="image/png", headers={"Cache-Control": "no-store"}
                )
        raise HTTPException(404, "Không có ảnh mặt bằng")

    @app.get("/api/site-jobs/{job_id}/map/data", dependencies=hdr_auth)
    async def site_job_map_data(job_id: str, init: int = 0) -> dict[str, Any]:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        if job.get("artifacts_synced"):
            res_key = f"site_jobs/{job_id}/site_result.json"
            if artifacts.exists(res_key):
                data = json.loads(artifacts.get_bytes(res_key).decode("utf-8"))
                if isinstance(data, dict):
                    data.setdefault("ready", True)
                    data.setdefault(
                        "has_map", artifacts.exists(f"site_jobs/{job_id}/global_2d_map.png")
                    )
                    return data
        if job.get("status") in ("running", "syncing"):
            live_md = await gpu.live_map_data(job_id, is_site=True, init=init)
            if live_md is not None:
                return live_md
        return {"ready": False, "has_map": False, "has_frame": False, "t": 0.0, "events": []}

    @app.get("/api/site-jobs/{job_id}/video/{cam}", dependencies=media_auth)
    def site_job_video(job_id: str, cam: str) -> Response:
        job = _get_job_or_404(job_id)
        if job.get("job_type") != "site":
            raise HTTPException(404, "Không tìm thấy site-job này")
        try:
            safe_cam = validate_key(cam)
        except ValueError as exc:
            raise HTTPException(400, f"Tên camera không hợp lệ: {exc}") from exc

        if "/" in safe_cam:
            raise HTTPException(400, "Tên camera không hợp lệ")

        if job.get("artifacts_synced"):
            exact = f"site_jobs/{job_id}/videos/{safe_cam}.mp4"
            if artifacts.exists(exact):
                return _serve_artifact(exact, media_type="video/mp4")
            for k in artifacts.list_keys(f"site_jobs/{job_id}/videos/"):
                if Path(k).stem == safe_cam:
                    return _serve_artifact(k, media_type="video/mp4")

        cam_videos = job.get("cam_videos") or {}
        if safe_cam in cam_videos and artifacts.exists(cam_videos[safe_cam]):
            return _serve_artifact(cam_videos[safe_cam], media_type="video/mp4")

        raise HTTPException(404, "Không có video camera này")

    @app.get("/metrics")
    def prometheus_metrics(request: Request) -> Response:
        if auth.enabled and not cfg.metrics_public and not auth.verify_request_header(request):
            raise HTTPException(
                status_code=401,
                detail="Cần xác thực Backend (Authorization: Bearer hoặc X-Backend-Key)",
                headers={"WWW-Authenticate": "Bearer"},
            )
        payload = metrics.render_prometheus(
            store=store,
            broker=broker,
            gpu_ready_fn=compute_gpu_ready,
        )
        return Response(
            content=payload,
            media_type="text/plain; version=0.0.4; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    # Mount static web UI AFTER all /api routes
    if cfg.web_dir is not None and cfg.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(cfg.web_dir), html=True), name="web")

    return app


app = create_app()

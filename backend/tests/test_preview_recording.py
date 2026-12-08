"""Tests for CPU-only camera preview + MP4 recording when GPU is turned off."""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def _make_sample_jpeg() -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg is required for preview recording tests"
    return subprocess.check_output(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=10",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
    )


def _start_mjpeg_server(jpg: bytes):
    stop_ev = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            part = (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpg)).encode("ascii")
                + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )
            try:
                while not stop_ev.is_set():
                    self.wfile.write(part)
                    self.wfile.flush()
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/live.mjpeg", stop_ev


def _build_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        data_dir=tmp_path / "be_data",
        gpu_worker_url="",
        gpu_token="",
        artifact_store="local",
        redis_url="",
        poll_interval_s=0.1,
        health_interval_s=60.0,
    )
    app = create_app(cfg)
    return TestClient(app)


def test_preview_recording_without_gpu_saves_playable_mp4(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    jpg = _make_sample_jpeg()
    server, stream_url, stop_ev = _start_mjpeg_server(jpg)
    try:
        with _build_client(tmp_path) as client:
            r_start = client.post(
                "/api/realtime/preview/jobs",
                json={"source": stream_url, "name": "CAM 1 · Hall"},
            )
            assert r_start.status_code == 200, r_start.text
            job_id = r_start.json()["job_id"]
            assert r_start.json()["status"] == "running"

            # Connect via WebSocket and verify live JPEG frames arrive
            with client.websocket_connect(
                f"/api/realtime/preview/ws?source={stream_url}&job_id={job_id}"
            ) as ws:
                frame1 = ws.receive_bytes()
                assert frame1.startswith(b"\xff\xd8")
                ws.send_text("a")
                frame2 = ws.receive_bytes()
                assert frame2.startswith(b"\xff\xd8")

            # Let a few more frames record
            time.sleep(0.45)

            # Finish recording and verify saved job, result.json, and playable MP4
            r_fin = client.post(f"/api/jobs/{job_id}/finish")
            assert r_fin.status_code == 200, r_fin.text

            job_info = client.get(f"/api/jobs/{job_id}").json()
            assert job_info["status"] == "done"
            assert job_info["artifacts_synced"] is True
            assert job_info["options"]["gpu"] is False
            assert job_info["options"]["record_only"] is True

            r_res = client.get(f"/api/jobs/{job_id}/result")
            assert r_res.status_code == 200, r_res.text
            res_json = r_res.json()
            assert res_json["gpu_enabled"] is False
            assert res_json["record_only"] is True
            assert res_json["video"]["width"] == 320
            assert res_json["video"]["height"] == 240
            assert res_json["video"]["n_frames"] >= 1

            r_vid = client.get(f"/api/jobs/{job_id}/video")
            assert r_vid.status_code == 200
            assert r_vid.headers["content-type"].startswith("video/mp4")
            assert len(r_vid.content) > 512
            assert b"ftyp" in r_vid.content[:64]

            saved_mp4 = tmp_path / "saved.mp4"
            saved_mp4.write_bytes(r_vid.content)
            if shutil.which("ffprobe"):
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_name,width,height",
                        "-of",
                        "json",
                        str(saved_mp4),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert '"codec_name": "h264"' in probe.stdout
    finally:
        stop_ev.set()
        server.shutdown()
        server.server_close()


def test_preview_recording_cancel_stops_without_saving(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    jpg = _make_sample_jpeg()
    server, stream_url, stop_ev = _start_mjpeg_server(jpg)
    try:
        with _build_client(tmp_path) as client:
            r_start = client.post(
                "/api/realtime/preview/jobs",
                json={"source": stream_url, "name": "CAM Cancel"},
            )
            assert r_start.status_code == 200
            job_id = r_start.json()["job_id"]

            r_cancel = client.post(f"/api/jobs/{job_id}/cancel")
            assert r_cancel.status_code == 200
            assert r_cancel.json()["status"] == "cancelled"

            job_info = client.get(f"/api/jobs/{job_id}").json()
            assert job_info["status"] == "cancelled"
            assert client.get(f"/api/jobs/{job_id}/video").status_code == 404
    finally:
        stop_ev.set()
        server.shutdown()
        server.server_close()


def test_preview_mjpeg_stream_and_finish_saves_mp4(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    jpg = _make_sample_jpeg()
    server, stream_url, stop_ev = _start_mjpeg_server(jpg)
    try:
        with _build_client(tmp_path) as client:
            r_start = client.post(
                "/api/realtime/preview/jobs",
                json={"source": stream_url, "name": "CAM MJPEG"},
            )
            assert r_start.status_code == 200
            job_id = r_start.json()["job_id"]

            def _finish_soon() -> None:
                time.sleep(0.35)
                client.post(f"/api/jobs/{job_id}/finish")

            fin_thread = threading.Thread(target=_finish_soon, daemon=True)
            fin_thread.start()
            r_mjpeg = client.get(
                f"/api/realtime/preview/stream?source={stream_url}&job_id={job_id}"
            )
            fin_thread.join(timeout=10.0)
            assert r_mjpeg.status_code == 200
            assert "multipart/x-mixed-replace" in r_mjpeg.headers["content-type"]
            assert b"--frame" in r_mjpeg.content
            assert b"\xff\xd8" in r_mjpeg.content

            r_vid = client.get(f"/api/jobs/{job_id}/video")
            assert r_vid.status_code == 200
            assert b"ftyp" in r_vid.content[:64]
    finally:
        stop_ev.set()
        server.shutdown()
        server.server_close()

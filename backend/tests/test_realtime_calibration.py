"""Tests for uploading calibration JSON with single-cam / realtime jobs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "GPU_server") not in sys.path:
    sys.path.insert(0, str(ROOT / "GPU_server"))

from backend.app.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from GPU_server.worker.app import create_worker_app as create_gpu_app  # noqa: E402


def test_realtime_job_with_calibration_upload_and_invalid_json(tmp_path: Path, monkeypatch) -> None:
    gpu_app = create_gpu_app(data_dir=tmp_path / "gpu_data", demo=True, preload=False, token="")
    be_cfg = Settings(
        data_dir=tmp_path / "be_data",
        gpu_worker_url="http://demo-gpu",
        gpu_token="",
        backend_api_key="",
        poll_interval_s=0.05,
        health_interval_s=0.2,
    )
    be_app = create_app(be_cfg)

    with TestClient(gpu_app) as gpu_client:
        # Patch backend's GPU httpx client to route directly to the in-process demo GPU app
        gpu_obj = be_app.state.gpu
        old_client = gpu_obj._client

        import httpx

        gpu_obj._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gpu_app),
            base_url="http://demo-gpu",
        )
        try:
            with TestClient(be_app) as client:
                # 1. Invalid calibration JSON returns 400
                bad_res = client.post(
                    "/api/jobs",
                    data={
                        "source": "demo",
                        "options": json.dumps({"realtime": True, "camera": True}),
                    },
                    files={"calibration": ("bad.json", b"{not-valid-json", "application/json")},
                )
                assert bad_res.status_code == 400

                # 2. Valid calibration JSON is accepted, stored, and forwarded to GPU worker
                calib_payload = json.dumps(
                    {
                        "K": [[800, 0, 480], [0, 800, 270], [0, 0, 1]],
                        "R_world_to_camera": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                        "t_world_to_camera": [0, 0, 4],
                    }
                ).encode("utf-8")
                ok_res = client.post(
                    "/api/jobs",
                    data={
                        "source": "demo",
                        "options": json.dumps(
                            {
                                "realtime": True,
                                "camera": True,
                                "camera_name": "CAM 1 · Main Hall",
                                "camera_key": "c0",
                                "demo_duration_s": 0.4,
                            }
                        ),
                    },
                    files={"calibration": ("cam1.json", calib_payload, "application/json")},
                )
                assert ok_res.status_code == 200
                jid = ok_res.json()["job_id"]

                # Wait briefly for dispatcher to submit & complete on demo GPU worker
                deadline = time.monotonic() + 10.0
                job_data = None
                while time.monotonic() < deadline:
                    r = client.get(f"/api/jobs/{jid}")
                    assert r.status_code == 200
                    job_data = r.json()
                    if job_data["status"] in ("done", "error"):
                        break
                    time.sleep(0.1)

                assert job_data is not None
                assert job_data["status"] == "done"

                # Verify GPU worker received calibration and marked map data as calibrated
                g_map = gpu_client.get(f"/internal/jobs/{jid}/map/data").json()
                assert g_map["calibrated"] is True
        finally:
            import asyncio

            asyncio.run(gpu_obj._client.aclose())
            gpu_obj._client = old_client

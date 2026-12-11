"""Tests for CPU-side raw RTSP recording preservation and live mask/preset APIs."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.artifacts.local import LocalArtifactStore  # noqa: E402
from app.raw_recorder import RawRecordingManager, build_raw_ffmpeg_cmd  # noqa: E402


class TestRawRecorderAndMasks(unittest.TestCase):
    def test_build_raw_ffmpeg_cmd_uses_frag_mp4_stream_copy(self):
        cmd = build_raw_ffmpeg_cmd(
            "ffmpeg",
            "rtsp://user:pass@10.0.0.1:554/stream1",
            Path("/tmp/raw_live.mp4"),
            transport="tcp",
            transcode=False,
        )
        self.assertIn("-rtsp_transport", cmd)
        self.assertIn("tcp", cmd)
        self.assertIn("copy", cmd)
        self.assertIn("frag_keyframe+empty_moov+default_base_moof", cmd)

    def test_stop_and_finalize_preserves_raw_mp4_in_artifact_store(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                store = LocalArtifactStore(td)
                mgr = RawRecordingManager(artifacts=store)
                job_dir = Path(td) / "jobs" / "job123"
                job_dir.mkdir(parents=True, exist_ok=True)
                frag = job_dir / "raw_live.mp4"
                frag.write_bytes(b"ftypmp42" + b"\x00" * 128)

                class _DummyProc:
                    returncode = None
                    stdin = None

                    async def wait(self):
                        self.returncode = 0
                        return 0

                    async def communicate(self):
                        self.returncode = 0
                        return b"", b""

                from app.raw_recorder import RawRecordingSession

                sess = RawRecordingSession("job123", "rtsp://10.0.0.1/stream1", job_dir, None, "ffmpeg")
                sess.proc = _DummyProc()
                mgr.sessions["job123"] = sess

                async def _fake_remux(*_a, **_kw):
                    sess.final_path.write_bytes(b"ftypisom" + b"\x00" * 256)
                    return _DummyProc()

                with mock.patch("asyncio.create_subprocess_exec", side_effect=_fake_remux):
                    key = await mgr.stop_and_finalize("job123")

                self.assertEqual(key, "jobs/job123/raw.mp4")
                self.assertTrue(store.exists("jobs/job123/raw.mp4"))
                self.assertFalse(frag.exists())

        asyncio.run(_run())

    def test_mask_proxy_and_camera_preset_endpoints(self):
        from fastapi.testclient import TestClient
        from app.config import Settings
        from app.main import create_app

        with tempfile.TemporaryDirectory() as td:
            cfg = Settings(data_dir=Path(td), gpu_worker_url="http://gpu.local", gpu_token="tok")
            app = create_app(cfg)
            app.state.store.create_job(
                {
                    "job_id": "j1",
                    "job_type": "single",
                    "status": "running",
                    "source": "rtsp://user:secret@10.3.83.214:554/stream1",
                    "name": "stream1",
                    "options": {"realtime": True, "camera": True},
                    "created_at": 1.0,
                }
            )
            sample_masks = {
                "width": 960,
                "height": 540,
                "count": 1,
                "artifacts": [
                    {
                        "id": 0,
                        "label": "painting",
                        "score": 0.9,
                        "pedestal": False,
                        "box_norm": [0.5, 0.2, 0.6, 0.3],
                        "contours_norm": [[[0.5, 0.2], [0.6, 0.2], [0.6, 0.3], [0.5, 0.3]]],
                    }
                ],
            }
            with mock.patch.object(app.state.gpu, "get_job_masks", return_value=sample_masks), \
                 mock.patch.object(app.state.gpu, "add_job_mask", return_value=sample_masks), \
                 mock.patch.object(app.state.gpu, "apply_job_masks", return_value=sample_masks):
                client = TestClient(app)
                r1 = client.post("/api/jobs/j1/masks/add", json={"mode": "point", "x": 0.55, "y": 0.25})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["count"], 1)

                r2 = client.post("/api/jobs/j1/masks/preset/save")
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["count"], 1)

                r3 = client.get("/api/camera-presets?source=rtsp://other:pw@10.3.83.214:554/stream1")
                self.assertEqual(r3.status_code, 200)
                self.assertTrue(r3.json()["exists"])
                self.assertEqual(r3.json()["count"], 1)

                r4 = client.post("/api/jobs/j1/masks/preset/load")
                self.assertEqual(r4.status_code, 200)
                self.assertEqual(r4.json()["count"], 1)


if __name__ == "__main__":
    unittest.main()

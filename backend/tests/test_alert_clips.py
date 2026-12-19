"""Unit tests for CANDIDATE alert clip resolution, raw.mp4 ffmpeg fallback, and syncing proxy."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


class AlertClipTests(unittest.TestCase):
    def _make_app(self, tmp_dir: Path):
        cfg = Settings(
            data_dir=tmp_dir / "be_data",
            backend_api_key="",
            gpu_token="",
            gpu_worker_url="",
        )
        return create_app(cfg)

    def test_candidate_alert_clip_lookup_by_task_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(Path(td))
            store = app.state.store
            artifacts = app.state.artifacts
            jid = "job_cand_1"
            store.create_job(
                {
                    "job_id": jid,
                    "job_type": "single",
                    "status": "done",
                    "name": "cam1.mp4",
                    "key": "cam1",
                    "artifacts_synced": True,
                    "created_at": time.time(),
                }
            )
            store.save_alerts(
                jid,
                [
                    {
                        "event_id": "0",
                        "job_name": "cam1.mp4",
                        "job_type": "single",
                        "cam": "cam1.mp4",
                        "track_id": 6,
                        "artifact_id": 19,
                        "decision": "CANDIDATE",
                        "behavior": "uncertain",
                        "confidence": 0.5,
                        "evidence": "Needs review",
                        "start_s": 1.0,
                        "end_s": 2.0,
                        "task": "seg_000_id6_ex19_f10-20",
                        "clip_url": f"/api/jobs/{jid}/files/cam1/vlm_inputs/seg_000_id6_ex19_f10-20/clip.mp4",
                    }
                ],
            )
            clip_bytes = b"fake-mp4-candidate"
            artifacts.put_bytes(
                f"jobs/{jid}/files/cam1/vlm_inputs/seg_000_id6_ex19_f10-20/clip.mp4",
                clip_bytes,
                content_type="video/mp4",
            )

            client = TestClient(app)
            r_task = client.get(f"/api/jobs/{jid}/alerts/seg_000_id6_ex19_f10-20/clip")
            self.assertEqual(r_task.status_code, 200)
            self.assertEqual(r_task.content, clip_bytes)

            r_idx = client.get(f"/api/jobs/{jid}/alerts/1/clip")
            self.assertEqual(r_idx.status_code, 200)
            self.assertEqual(r_idx.content, clip_bytes)

    def test_slice_fallback_uses_raw_mp4_when_live_mp4_missing(self) -> None:
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            self.skipTest("ffmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_mp4 = td_p / "src.mp4"
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=64x64:d=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-y",
                    str(raw_mp4),
                ],
                check=True,
            )

            app = self._make_app(td_p)
            store = app.state.store
            artifacts = app.state.artifacts
            jid = "job_raw_fallback"
            store.create_job(
                {
                    "job_id": jid,
                    "job_type": "single",
                    "status": "done",
                    "name": "rtsp_cam",
                    "key": "rtsp_cam",
                    "artifacts_synced": True,
                    "created_at": time.time(),
                }
            )
            store.save_alerts(
                jid,
                [
                    {
                        "event_id": "0",
                        "job_name": "rtsp_cam",
                        "job_type": "single",
                        "cam": "rtsp_cam",
                        "track_id": 1,
                        "artifact_id": 2,
                        "decision": "CANDIDATE",
                        "behavior": "uncertain",
                        "start_s": 0.2,
                        "end_s": 1.2,
                        "task": "seg_000_id1_ex2_f5-30",
                    }
                ],
            )
            artifacts.put_bytes(f"jobs/{jid}/raw.mp4", raw_mp4.read_bytes(), content_type="video/mp4")

            client = TestClient(app)
            r = client.get(f"/api/jobs/{jid}/alerts/seg_000_id1_ex2_f5-30/clip")
            self.assertEqual(r.status_code, 200)
            self.assertGreater(len(r.content), 0)
            self.assertTrue(
                artifacts.exists(f"jobs/{jid}/files/rtsp_cam/vlm_inputs/seg_000_id1_ex2_f5-30/clip.mp4")
            )

    def test_syncing_job_proxies_alert_clip_to_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(Path(td))
            store = app.state.store
            jid = "job_syncing_1"
            store.create_job(
                {
                    "job_id": jid,
                    "job_type": "single",
                    "status": "syncing",
                    "name": "cam1.mp4",
                    "artifacts_synced": False,
                    "created_at": time.time(),
                }
            )
            client = TestClient(app)
            with patch.object(
                app.state.gpu,
                "alert_clip",
                new=AsyncMock(return_value=b"proxied-clip-bytes"),
            ) as mock_clip:
                r = client.get(f"/api/jobs/{jid}/alerts/seg_000/clip")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.content, b"proxied-clip-bytes")
                mock_clip.assert_awaited_once_with(jid, "seg_000")

    def test_site_job_cam_alert_clip_preexported_and_ffmpeg_fallback(self) -> None:
        import json as _json

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            app = self._make_app(td_p)
            store = app.state.store
            artifacts = app.state.artifacts
            jid = "site_clip_1"
            store.create_job(
                {
                    "job_id": jid,
                    "job_type": "site",
                    "status": "done",
                    "name": "Site 1",
                    "artifacts_synced": True,
                    "created_at": time.time(),
                }
            )
            artifacts.put_bytes(
                f"site_jobs/{jid}/cams/C1/result.json",
                _json.dumps(
                    {
                        "events": [
                            {
                                "event_id": 0,
                                "task": "seg_000_id1_ex2_f10-30",
                                "start_time_s": 0.4,
                                "end_time_s": 1.2,
                            },
                            {
                                "event_id": 1,
                                "task": "seg_001_id2_ex3_f35-55",
                                "start_time_s": 0.5,
                                "end_time_s": 1.5,
                            },
                        ]
                    }
                ).encode("utf-8"),
                content_type="application/json",
            )
            artifacts.put_bytes(
                f"site_jobs/{jid}/cams/C1/vlm_inputs/seg_000_id1_ex2_f10-30/clip.mp4",
                b"site-preexported-clip",
                content_type="video/mp4",
            )

            client = TestClient(app)
            r1 = client.get(f"/api/site-jobs/{jid}/cams/C1/alerts/seg_000_id1_ex2_f10-30/clip")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.content, b"site-preexported-clip")

            ffmpeg_exe = shutil.which("ffmpeg")
            if ffmpeg_exe:
                vid_p = td_p / "c1.mp4"
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=green:s=64x64:d=2",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-y",
                        str(vid_p),
                    ],
                    check=True,
                )
                artifacts.put_bytes(
                    f"site_jobs/{jid}/videos/C1.mp4", vid_p.read_bytes(), content_type="video/mp4"
                )
                r2 = client.get(f"/api/site-jobs/{jid}/cams/C1/alerts/seg_001_id2_ex3_f35-55/clip")
                self.assertEqual(r2.status_code, 200)
                self.assertGreater(len(r2.content), 0)
                self.assertTrue(
                    artifacts.exists(
                        f"site_jobs/{jid}/cams/C1/vlm_inputs/seg_001_id2_ex3_f35-55/clip.mp4"
                    )
                )


if __name__ == "__main__":
    unittest.main()

"""Unit tests for GPU_server/scripts/fetch_weights.py."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

GPU_SERVER_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = GPU_SERVER_DIR / "scripts" / "fetch_weights.py"


def _load_fetch_weights():
    spec = importlib.util.spec_from_file_location("fetch_weights", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FetchWeightsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fw = _load_fetch_weights()

    def test_required_weights_reads_from_settings_models(self) -> None:
        if str(GPU_SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(GPU_SERVER_DIR))
        import exhibitflow_gpu.settings as ef_settings

        expected_ckpt = ef_settings.MODELS["detector"]["ckpt"]
        weights = self.fw.required_weights()
        self.assertIn(expected_ckpt, weights)
        self.assertEqual(expected_ckpt, "best_ckpt_old.pth")
        self.assertNotIn("best_ckpt.pth", weights)
        self.assertEqual(
            weights,
            [
                "best_ckpt_old.pth",
                "osnet_x0_25.pth",
                "ltc_motion_mot17.pth",
                "dma_gbm_mot17.gbm",
            ],
        )

    def test_required_weights_variants_and_dedup(self) -> None:
        models = {
            "detector": {"backend": "yolox", "ckpt": "custom_yolox.pth"},
            "tracker": {
                "backend": "bytetrack_dma_ltc_proc",
                "with_reid": True,
                "reid_ckpt": "osnet_x1_0.pth",
                "ltc_ckpt": "ltc_motion_mot17.pth",
                "dma_ckpt": "dma_gbm_mot17.gbm",
            },
        }
        self.assertEqual(
            self.fw.required_weights(models),
            ["custom_yolox.pth", "osnet_x1_0.pth", "ltc_motion_mot17.pth", "dma_gbm_mot17.gbm"],
        )

        no_reid_models = {
            "detector": {"backend": "ultralytics", "weights": "yolo11n.pt"},
            "tracker": {
                "backend": "bytetrack_dma_ltc",
                "with_reid": False,
                "reid_ckpt": "osnet_x0_25.pth",
                "ltc_ckpt": "ltc_motion_mot17.pth",
                "dma_ckpt": "ltc_motion_mot17.pth",
            },
        }
        self.assertEqual(self.fw.required_weights(no_reid_models), ["ltc_motion_mot17.pth"])

    def test_main_skips_download_when_configured_weights_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for name in ["best_ckpt_old.pth", "osnet_x0_25.pth", "ltc_motion_mot17.pth", "dma_gbm_mot17.gbm"]:
                (dst / name).write_bytes(b"ok")

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = mock.MagicMock()

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                self.fw.main([str(dst)])

            fake_hf.snapshot_download.assert_not_called()

    def test_main_downloads_only_missing_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for name in ["osnet_x0_25.pth", "ltc_motion_mot17.pth", "dma_gbm_mot17.gbm"]:
                (dst / name).write_bytes(b"ok")

            def _fake_download(repo_id: str, *, local_dir: str, allow_patterns=None, token=None):
                (Path(local_dir) / "best_ckpt_old.pth").write_bytes(b"downloaded")

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = mock.MagicMock(side_effect=_fake_download)

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                self.fw.main([str(dst), "owner/repo"])

            fake_hf.snapshot_download.assert_called_once()
            _, kwargs = fake_hf.snapshot_download.call_args
            self.assertEqual(kwargs["allow_patterns"], ["best_ckpt_old.pth", "**/best_ckpt_old.pth"])
            self.assertTrue((dst / "best_ckpt_old.pth").is_file())

    def test_has_weight_accepts_explicit_existing_path_outside_dst(self) -> None:
        with tempfile.TemporaryDirectory() as dst_tmp, tempfile.TemporaryDirectory() as ext_tmp:
            dst = Path(dst_tmp)
            ext_file = Path(ext_tmp) / "custom_yolox.pth"
            ext_file.write_bytes(b"weights")

            self.assertTrue(self.fw._has_weight(dst, str(ext_file)))
            self.assertEqual(self.fw.missing_weights(dst, [str(ext_file)]), [])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for floorplan device patch, ReID stride gating, and hot-engine preservation."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            return None

    class FakeBackends:
        mps = None

    class FakeDevice:
        def __init__(self, dev: str = "cpu") -> None:
            self.type = str(dev).split(":")[0]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, FakeDevice) and self.type == other.type

    class FakeTensor:
        def __init__(self, device: str = "cpu") -> None:
            self.device = FakeDevice(device)

        def to(self, device):
            return FakeTensor(getattr(device, "type", str(device)))

    class FakeModule:
        def __init__(self, *args, **kwargs) -> None:
            self._device = FakeDevice("cpu")

        def parameters(self):
            return iter([FakeTensor(self._device.type)])

        def state_dict(self):
            return {}

        def load_state_dict(self, sd):
            return None

        def to(self, dev):
            self._device = FakeDevice(dev)
            return self

        def eval(self):
            return self

    mod.nn = types.SimpleNamespace(Module=FakeModule, Parameter=lambda x: x)
    mod.cuda = FakeCuda()
    mod.backends = FakeBackends()
    mod.float32 = "float32"
    mod.zeros = lambda *a, **kw: FakeTensor("cpu")
    mod.load = lambda *a, **kw: {}
    return mod


def test_patch_structural_backends_aligns_devices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = _make_fake_torch()
        monkeypatch.setitem(sys.modules, "torch", torch)

    from exhibitflow_gpu.floorplan import _repo_patch

    class FakeModel(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            if hasattr(torch.nn, "Parameter") and isinstance(self, getattr(torch.nn, "Module", object)):
                try:
                    self.w = torch.nn.Parameter(torch.zeros(1))
                except TypeError:
                    pass

        def eval(self):
            return self

    class FakeDepthAnythingV2(FakeModel):
        @staticmethod
        def image2tensor(net, raw_image, input_size=518):
            return torch.zeros((1, 3, 2, 2), dtype=torch.float32), (2, 2)

    class MetricDepthBackend:
        def __init__(self) -> None:
            self.vendor = tmp_path
            self.checkpoint = str(tmp_path / "depth.pth")
            self.model = None

        def infer(self, image, name):
            assert next(self.model.parameters()).device.type == "cpu"
            t, hw = FakeDepthAnythingV2.image2tensor(self.model, image)
            assert t.device == next(self.model.parameters()).device
            return hw

    class SemanticBackend:
        def __init__(self) -> None:
            self.model_path = str(tmp_path)
            self.model = None
            self.processor = None
            self.device = "cuda"

        def infer(self, image, name):
            assert self.device == "cpu"
            assert next(self.model.parameters()).device.type == "cpu"
            return "ok"

    fake_src = types.ModuleType("src")
    fake_st = types.ModuleType("src.structure")
    fake_st.MetricDepthBackend = MetricDepthBackend
    fake_sem = types.ModuleType("src.semantics")
    fake_sem.SemanticBackend = SemanticBackend

    fake_da_pkg = types.ModuleType("depth_anything_v2")
    fake_da_dpt = types.ModuleType("depth_anything_v2.dpt")
    fake_da_dpt.DepthAnythingV2 = FakeDepthAnythingV2

    fake_tf = types.ModuleType("transformers")

    class FakeProc:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    class FakeSeg:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

    fake_tf.SegformerImageProcessor = FakeProc
    fake_tf.SegformerForSemanticSegmentation = FakeSeg

    monkeypatch.setitem(sys.modules, "src", fake_src)
    monkeypatch.setitem(sys.modules, "src.structure", fake_st)
    monkeypatch.setitem(sys.modules, "src.semantics", fake_sem)
    monkeypatch.setitem(sys.modules, "depth_anything_v2", fake_da_pkg)
    monkeypatch.setitem(sys.modules, "depth_anything_v2.dpt", fake_da_dpt)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: FakeModel().state_dict())

    dev = _repo_patch.patch_structural_backends("cpu")
    assert dev == "cpu"

    d_back = MetricDepthBackend()
    assert d_back.infer(None, "f1") == (2, 2)

    s_back = SemanticBackend()
    assert s_back.infer(None, "f1") == "ok"


def test_bytetrack_reid_stride_and_close_boxes() -> None:
    from exhibitflow_gpu.perception import ByteTrackDMALTC, _has_close_boxes

    far = np.array([[0.0, 0.0, 40.0, 100.0], [300.0, 0.0, 340.0, 100.0]], dtype=np.float32)
    close = np.array([[0.0, 0.0, 40.0, 100.0], [45.0, 0.0, 85.0, 100.0]], dtype=np.float32)
    assert _has_close_boxes(far, pad_frac=0.15) is False
    assert _has_close_boxes(close, pad_frac=0.15) is True

    calls: list[int] = []

    class FakeTracker:
        def __init__(self) -> None:
            self.with_reid = True
            self.reid_extractor = object()
            self.frame_id = 0
            self.tracked_stracks = [SimpleNamespace(is_activated=True), SimpleNamespace(is_activated=True)]
            self.lost_stracks: list[object] = []

        def _extract_reid_features(self, frame, tlbrs):
            calls.append(self.frame_id)
            return [np.ones(4, dtype=np.float32) for _ in tlbrs]

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj.reid_stride = 2
    obj._crop_scale = 1.0
    obj._wrap_reid()

    img = np.zeros((120, 400, 3), dtype=np.uint8)

    # Frame 1: first call runs ReID, 2nd call in same frame (dets_second) is skipped
    obj.tracker.frame_id = 1
    f1a = obj.tracker._extract_reid_features(img, far)
    f1b = obj.tracker._extract_reid_features(img, far)
    assert len(f1a) == 2 and all(v is not None for v in f1a)
    assert f1b == [None, None]
    assert calls == [1]

    # Frame 2 (calm: even frame_id, no lost_stracks, count unchanged, far boxes) -> skipped
    obj.tracker.frame_id = 2
    f2 = obj.tracker._extract_reid_features(img, far)
    assert f2 == [None, None]
    assert calls == [1]

    # Frame 3: stride runs again
    obj.tracker.frame_id = 3
    f3 = obj.tracker._extract_reid_features(img, far)
    assert all(v is not None for v in f3)
    assert calls == [1, 3]

    # Frame 4: calm frame EXCEPT lost_stracks is non-empty -> runs
    obj.tracker.frame_id = 4
    obj.tracker.lost_stracks = [object()]
    f4 = obj.tracker._extract_reid_features(img, far)
    assert all(v is not None for v in f4)
    assert calls == [1, 3, 4]

    # Frame 6: calm frame EXCEPT close boxes -> runs
    obj.tracker.frame_id = 6
    obj.tracker.lost_stracks = []
    f6 = obj.tracker._extract_reid_features(img, close)
    assert all(v is not None for v in f6)
    assert calls == [1, 3, 4, 6]


def test_site_events_stage_keeps_engine_open_when_parallel_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import worker.runtime as wr

    monkeypatch.delenv("EXHIBITFLOW_SITE_PARALLEL", raising=False)

    closed = {"count": 0}
    analyzed: list[Path] = []
    par_called = {"count": 0}

    class FakeEngine:
        models = {}

        def close(self) -> None:
            closed["count"] += 1

    rt = object.__new__(wr.RealRuntime)
    rt.runner = SimpleNamespace(engine=FakeEngine(), loading=lambda: False)
    rt.state = SimpleNamespace(root=tmp_path, settings={}, save_settings=lambda *a, **kw: None)
    rt.det_conf = 0.25
    rt._preload_enabled = True
    rt._parallel_vram_yielded = False
    rt._app_site_ids = {"labeler": None, "votes": {}}

    def fake_analyze(path: Path) -> dict:
        analyzed.append(path)
        return {"width": 640, "height": 480, "fps": 25.0, "frames": {}, "events": []}

    monkeypatch.setattr(rt, "_analyze_video", fake_analyze)
    monkeypatch.setattr(wr, "_video_info", lambda p: {"width": 640, "height": 480, "fps": 25.0})
    monkeypatch.setattr(wr, "fit_to_video", lambda spec, w, h: {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], **spec})
    monkeypatch.setattr(wr, "floor_mapper", lambda spec: (lambda x, y: (0.0, 0.0)))
    monkeypatch.setattr(wr, "engine_events", lambda tl, mp, cam: [])
    monkeypatch.setattr(wr, "engine_summary", lambda tl, run: {"visitors": 0, "anomalies": 0})
    monkeypatch.setattr(wr.site_parallel, "run", lambda *a, **kw: par_called.__setitem__("count", par_called["count"] + 1) or {})

    out_dir = tmp_path / "site_out"
    out_dir.mkdir()
    (out_dir / "site_result.json").write_text(
        json.dumps({"cameras": [{"id": "C1"}, {"id": "C2"}], "frames": []}),
        encoding="utf-8",
    )

    v1 = tmp_path / "C1.mp4"
    v2 = tmp_path / "C2.mp4"
    v1.write_bytes(b"")
    v2.write_bytes(b"")

    job = {
        "id": "sj-hot",
        "out": out_dir,
        "videos": {"C1": v1, "C2": v2},
        "log": [],
        "stage": 1,
    }
    site = {
        "cameras": {
            "C1": {"label": "Cam 1", "w": 640, "h": 480},
            "C2": {"label": "Cam 2", "w": 640, "h": 480},
        }
    }

    rt._site_events_stage(job, site)
    assert os.environ.get("EXHIBITFLOW_SITE_PARALLEL") is None
    assert par_called["count"] == 0
    assert closed["count"] == 0, "Expected runner.engine to stay loaded by default during site job"
    assert analyzed == [v1, v2]


def test_single_cam_render_clean_floorplan_draws_no_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2
    from exhibitflow_gpu.floorplan.single_cam import _render_clean_floorplan

    fake_src = types.ModuleType("src")
    fake_geom = types.ModuleType("src.geometry")
    fake_geom.project = lambda matrix, pts: np.asarray(
        [[matrix[0][0] * p[0] + matrix[0][2], matrix[1][1] * p[1] + matrix[1][2]] for p in pts],
        dtype=float,
    )
    monkeypatch.setitem(sys.modules, "src", fake_src)
    monkeypatch.setitem(sys.modules, "src.geometry", fake_geom)
    monkeypatch.setattr(cv2, "putText", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("putText should not be called")))

    cfg = {
        "canvas_size": [320, 240],
        "T_map_to_canvas": [[30.0, 0.0, 40.0], [0.0, -30.0, 200.0], [0.0, 0.0, 1.0]],
        "rooms": [
            {
                "id": "scene",
                "polygon": [[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]],
                "doors": [],
                "walls": [
                    {"start": [0.0, 0.0], "end": [6.0, 0.0], "length_m": 6.0, "outward_normal": [0.0, -1.0], "openings": []},
                    {"start": [6.0, 0.0], "end": [6.0, 5.0], "length_m": 5.0, "outward_normal": [1.0, 0.0], "kind": "open_scene_limit", "openings": []},
                ],
            }
        ],
    }
    img = _render_clean_floorplan(cfg)
    assert img.shape == (240, 320, 3)
    assert np.any(img != 249)

    sd_src = (Path(__file__).resolve().parents[1] / "exhibitflow_gpu" / "floorplan" / "site_driver.py").read_text(encoding="utf-8")
    assert "render_clean_floorplan(config)" in sd_src
    assert "draw_floorplan(" not in sd_src


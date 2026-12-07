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


def test_merged_pose_hand_defaults_and_batched_wholebody() -> None:
    from exhibitflow_gpu import perception as ep, runner as er, settings as es

    assert es.MODELS["pose"]["backend"] == "rtmw_wholebody"
    assert es.MODELS["hand"]["backend"] == "none"
    assert ep.NoHand.enabled is False

    ov = er.overrides_from_settings(er.DEFAULT_SETTINGS)
    assert ov["models"]["pose"]["backend"] == "rtmw_wholebody"
    assert ov["models"]["hand"] == {}

    inst = ep.RTMWWholebodyPose.__new__(ep.RTMWWholebodyPose)
    inst._smoother = None
    batched_calls = []

    def fake_pose_all(items):
        batched_calls.append(len(items))
        return [(np.zeros((1, 133, 2), np.float32), np.ones((1, 133), np.float32)) for _ in items]

    inst._pose_all = fake_pose_all
    native = np.zeros((360, 640, 3), np.uint8)
    recs = [{"id": 1, "box": [10, 20, 80, 200]}, {"id": 2, "box": [120, 20, 200, 220]}]
    inst(native, recs, 1.0)
    assert batched_calls == [2]
    assert all("kp" in r and "hand_kp" in r and len(r["kp"]) == 17 for r in recs)


def test_async_export_offloaded_to_vlm_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from exhibitflow_gpu import interaction as ei, vlm as ev
    from exhibitflow_gpu.engine import FrameStore

    store = FrameStore(capacity=16, native_wh=(320, 180), store_long=320)
    for fi in range(5):
        store.put(fi, np.full((180, 320, 3), fi * 20, np.uint8))

    ctx = SimpleNamespace(
        exp="exp1",
        key="cam1",
        fps=10.0,
        Sst=1.0,
        dir=tmp_path,
        store=store,
        ref_frames={0: store.get(0)},
        tracks={fi: [{"id": 7, "box": [40, 30, 100, 150]}] for fi in range(5)},
        artifact_by_id={1: {"id": 1, "box": [90, 40, 130, 90]}},
        art=SimpleNamespace(contours={1: [np.array([[90, 40], [130, 40], [130, 90], [90, 90]])]}),
        scene_at=lambda fi: {"ref_idx": 0, "start": 0},
        get_ref_frame=lambda fi: (0, store.get(0)),
    )
    g = {"tid": 7, "name": "seg_000_id7_ex1_f1-4", "artifact_ids": [1], "start": 1, "end": 4, "window": [1, 4]}

    task = ei.prepare_task_for_vlm(ctx, g, async_export=True)
    # Sync caller did NOT write images/sheet.jpg yet
    assert callable(task.get("_export"))
    assert not (tmp_path / "vlm_inputs" / g["name"] / "sheet.jpg").exists()

    seen = {}

    class FakeModel:
        devices = []

        def infer(self, t):
            seen["n_images"] = len(t["images"])
            return '{"label": "touching", "confidence": 0.9}', 100, {}

    w = ev.VLMWorker({"backend": "dry_run"})
    monkeypatch.setattr(ev, "build", lambda kind, spec: FakeModel())
    monkeypatch.setattr(ev, "adapt_task", lambda t, spec: t)
    w.start()
    try:
        done = {}
        w.submit(task, lambda t, rec: done.update(task=t, rec=rec))
        w.drain()
    finally:
        w.stop()

    assert seen["n_images"] == 5
    assert done["rec"]["n_images"] == 5
    assert done["rec"]["label"] == "touching"
    assert (tmp_path / "vlm_inputs" / g["name"] / "sheet.jpg").is_file()
    assert (tmp_path / "vlm_inputs" / g["name"] / "prompt.txt").is_file()


def test_vast_launcher_enables_parallel_and_runtime_streams_par_live(tmp_path: Path) -> None:
    import worker.runtime as wr

    vast_sh = (Path(__file__).resolve().parents[1] / "start_vast.sh").read_text(encoding="utf-8")
    assert "EXHIBITFLOW_SITE_PARALLEL" in vast_sh

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "site_result.json").write_text(
        json.dumps({"bounds": [-2, -2, 2, 2], "cameras": [], "fps": 25.0, "frames": [{"t": 0.0, "people": []}, {"t": 10.0, "people": []}]}),
        encoding="utf-8",
    )
    rt = object.__new__(wr.RealRuntime)
    rt.runner = SimpleNamespace(running=lambda: False)
    rt._site_jobs = {
        "sj": {
            "id": "sj",
            "out": out_dir,
            "stage": 2,
            "status": "running",
            "cur_cam": "C1",
            "par_live": {
                "cam": "C1",
                "fps": 25.0,
                "fi": 50,
                "seq": 9,
                "jpg": b"\xff\xd8\xff\xd9",
                "people": [{"id": 2, "x": 0.5, "y": -0.3, "state": "idle"}],
                "alerts": [],
            },
        }
    }
    seq, jpg, st = rt.get_site_live_frame_with_seq("sj")
    assert seq == 9 and jpg == b"\xff\xd8\xff\xd9" and st == "running"
    md = rt.get_site_map_data("sj", init=0)
    assert md["has_frame"] is True and md["seq"] == 9 and md["t"] == 2.0
    assert md["people"] == [{"id": 2, "x": 0.5, "y": -0.3, "state": "idle"}]


def test_live_resize_ring_buffer_and_cam_worker_order(tmp_path: Path) -> None:
    import collections
    import cv2
    from exhibitflow_gpu import cam_worker
    import exhibitflow_gpu.runner as ef_runner
    import worker.runtime as wr

    st = ef_runner.State(tmp_path)
    big = np.zeros((720, 1280, 3), dtype=np.uint8)
    st.set_frame(big, [], (1280, 720), idx=10, n=100, fps=30.0, e2e=20.0, force=True, people=[])
    assert st.last_bgr.shape == (720, 1280, 3)
    arr = np.frombuffer(st.frame_jpeg, dtype=np.uint8)
    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert dec.shape[1] == ef_runner.LIVE_MAX_WIDTH and dec.shape[0] == 540

    small = np.zeros((360, 640, 3), dtype=np.uint8)
    st.set_frame(small, [], (640, 360), idx=11, n=100, fps=30.0, e2e=20.0, force=True, people=[])
    st.set_frame(small, [], (640, 360), idx=12, n=100, fps=30.0, e2e=20.0, force=True, people=[])
    dec_small = cv2.imdecode(np.frombuffer(st.frame_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec_small.shape == (360, 640, 3)

    latest_only, _ = st.get_ring_frames(-1)
    assert len(latest_only) == 1 and latest_only[0][0] == 3
    after_first, _ = st.get_ring_frames(1)
    assert [s for s, _j, _t in after_first] == [2, 3]

    cam = cam_worker._Cam()
    cam.state = st
    cam.runner = SimpleNamespace(running=lambda: True)
    snap = cam.frame(-1)
    assert snap["seq"] == 3 and snap["jpg"] is not None
    step1 = cam.frame(1)
    assert step1["seq"] == 2 and step1["jpg"] is not None
    step2 = cam.frame(2)
    assert step2["seq"] == 3 and step2["jpg"] is not None

    rt = object.__new__(wr.RealRuntime)
    rt.runner = SimpleNamespace(running=lambda: False)
    rt._site_jobs = {
        "sj": {
            "stage": 2,
            "status": "running",
            "par_ring": collections.deque([(10, b"a", 1.0), (11, b"b", 1.1)]),
            "par_live": {"seq": 11, "jpg": b"b"},
        }
    }
    frames_after, status = rt.get_site_live_frame_ring("sj", after_seq=10)
    assert status == "running" and [f[0] for f in frames_after] == [11]

    # Sequential multi-cam reset: frame_seq resets per cam, while stream_seq & ring stay monotonic
    st.reset()
    assert st.frame_seq == 0 and st.stream_seq == 3
    st.set_frame(small, [], (640, 360), idx=0, n=100, fps=30.0, e2e=20.0, force=True, people=[])
    assert st.frame_seq == 1 and st.stream_seq == 4
    c2_frames, _ = st.get_ring_frames(3)
    assert [s for s, _j, _t in c2_frames] == [4]


def test_suspect_missing_selects_3_to_4_images_with_closest_person(tmp_path: Path) -> None:
    import types
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as ev

    assert es.RT["missing_detect"]["person_range_norm"] == 1.5
    assert ei._missing_detect_cfg()["person_range_norm"] == 1.5

    ref_img = np.zeros((180, 320, 3), dtype=np.uint8)
    frames = {fi: ref_img for fi in range(10, 31)}
    store = SimpleNamespace(
        size=(320, 180),
        oldest=lambda: 10,
        get=lambda fi: frames.get(fi),
    )
    # Person moves: far at f=10, touches artifact (x=200..240) at f=18, away at f=30
    tracks = {}
    for fi in range(10, 31):
        if fi == 18:
            box = [195.0, 40.0, 235.0, 160.0]  # touching artifact box [200, 60, 240, 120]
        elif fi == 14:
            box = [170.0, 40.0, 210.0, 160.0]  # second closest
        else:
            box = [20.0, 40.0, 60.0, 160.0]    # far away
        tracks[fi] = [{"id": 3, "box": box}]

    gdir_root = tmp_path / "run"
    ctx = types.SimpleNamespace(
        dir=gdir_root,
        exp="exp",
        key="cam1",
        Sst=1.0,
        fps=30.0,
        store=store,
        tracks=tracks,
        artifact_by_id={0: {"id": 0, "box": [200.0, 60.0, 240.0, 120.0]}},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, ref_img),
    )
    g = {
        "name": "seg_000_id3_ex0_f10-30",
        "tid": 3,
        "artifact_ids": [0],
        "start": 10,
        "end": 30,
        "peak": 18,
        "window": [10, 30],
        "missing": True,
        "event_type": "suspect_missing",
    }
    task = ei.prepare_task_for_vlm(ctx, g, async_export=False)
    # 1 BEFORE + 3 frames (including closest f=18 and AFTER f=30) = 4 images total
    assert len(task["images"]) == 4
    assert 18 in g["samples"] and 30 in g["samples"]
    assert "The 4 images" in task["prompt"]

    adapted = ev.adapt_task(task, {"n_images": 8, "max_side": 512, "short_json": True})
    assert len(adapted["images"]) == 4
    assert "The 4 images" in adapted["prompt"]


def test_mask_regions_disjoint_skip_and_ref_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import exhibitflow_gpu.common as ec
    import exhibitflow_gpu.interaction as ei
    from exhibitflow_gpu.engine import FrameStore

    # MASK_REGIONS default is bottom-right corner [[0.855, 0.925, 0.995, 0.990]]
    assert ec.crop_intersects_mask_regions([0, 0, 100, 100], (180, 320, 3)) is False
    assert ec.crop_intersects_mask_regions([260, 160, 320, 180], (180, 320, 3)) is True

    store = FrameStore(capacity=16, native_wh=(320, 180), store_long=320)
    ref = np.full((180, 320, 3), 40, np.uint8)
    store.put(0, ref)
    for fi in range(1, 5):
        store.put(fi, np.full((180, 320, 3), 50 + fi * 10, np.uint8))

    calls = []
    orig_mask = ei.mask_regions

    def counted_mask(img):
        calls.append(img.shape)
        return orig_mask(img)

    monkeypatch.setattr(ei, "mask_regions", counted_mask)

    # 1. Crop disjoint from bottom-right MASK_REGIONS -> 0 mask_regions calls
    ctx = SimpleNamespace(
        exp="exp1",
        key="cam1",
        fps=10.0,
        Sst=1.0,
        dir=tmp_path / "disjoint",
        store=store,
        tracks={fi: [{"id": 1, "box": [10, 10, 80, 100]}] for fi in range(5)},
        artifact_by_id={1: {"id": 1, "box": [60, 20, 100, 80]}},
        art=SimpleNamespace(contours={1: []}),
        get_ref_frame=lambda _fi: (0, store.get(0)),
    )
    g1 = {"tid": 1, "name": "seg_disjoint", "artifact_ids": [1], "start": 1, "end": 4, "window": [1, 4]}
    ei.prepare_task_for_vlm(ctx, g1, async_export=False)
    assert calls == [], f"Expected 0 mask_regions calls for disjoint crop, got {len(calls)}"

    # 2. Crop intersecting bottom-right MASK_REGIONS -> ref_img masked ONCE across two tasks on same ctx
    ctx2 = SimpleNamespace(
        exp="exp1",
        key="cam1",
        fps=10.0,
        Sst=1.0,
        dir=tmp_path / "overlap",
        store=store,
        tracks={fi: [{"id": 2, "box": [240, 100, 318, 178]}] for fi in range(5)},
        artifact_by_id={2: {"id": 2, "box": [270, 140, 319, 179]}},
        art=SimpleNamespace(contours={2: []}),
        get_ref_frame=lambda _fi: (0, store.get(0)),
    )
    g2a = {"tid": 2, "name": "seg_ov_a", "artifact_ids": [2], "start": 1, "end": 2, "window": [1, 2]}
    g2b = {"tid": 2, "name": "seg_ov_b", "artifact_ids": [2], "start": 3, "end": 4, "window": [3, 4]}
    ei.prepare_task_for_vlm(ctx2, g2a, async_export=False)
    first_count = len(calls)
    assert first_count == 3  # 1 ref + 2 seq frames
    ei.prepare_task_for_vlm(ctx2, g2b, async_export=False)
    # ref_img was cached -> only 2 seq frames masked on 2nd task!
    assert len(calls) == first_count + 2


def test_deferred_io_export_and_vlm_drain_guarantee(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.vlm as ev
    from exhibitflow_gpu.engine import FrameStore

    store = FrameStore(capacity=32, native_wh=(320, 180), store_long=320)
    for fi in range(13):
        store.put(fi, np.full((180, 320, 3), fi * 15, np.uint8))

    ctx = SimpleNamespace(
        exp="exp1",
        key="cam1",
        fps=10.0,
        Sst=1.0,
        dir=tmp_path,
        store=store,
        vlm=SimpleNamespace(spec={"n_images": 8}),
        tracks={fi: [{"id": 5, "box": [20, 20, 90, 140]}] for fi in range(13)},
        artifact_by_id={1: {"id": 1, "box": [80, 30, 120, 90]}},
        art=SimpleNamespace(contours={1: []}),
        get_ref_frame=lambda _fi: (0, store.get(0)),
    )
    g = {"tid": 5, "name": "seg_defer_12", "artifact_ids": [1], "start": 1, "end": 12, "window": [1, 12]}
    task = ei.prepare_task_for_vlm(ctx, g, async_export=True)
    exported = task["_export"](defer_io=True)
    assert callable(exported.get("_deferred_io"))
    # Full length preserved (1 before + 12 seq = 13) so adapt_task computes identical idx/dt
    assert len(exported["images"]) == 13
    gdir = tmp_path / "vlm_inputs" / g["name"]
    marked_sync = list((gdir / "marked").glob("*.jpg"))
    # Only BEFORE + 8 selected frames written on critical path
    assert len(marked_sync) == 9
    assert not (gdir / "clean").exists()
    assert not (gdir / "sheet.jpg").exists()
    assert not (gdir / "prompt.txt").exists()

    # adapt_task only touches the 9 synchronously written files
    merged_task = {**task, **exported}
    adapted = ev.adapt_task(merged_task, {"n_images": 8, "max_side": 512, "short_json": True})
    assert len(adapted["images"]) == 9
    assert all(Path(p).is_file() for p in adapted["images"])

    # Executing deferred IO completes remaining 4 marked frames, all 13 clean frames, sheet.jpg, prompt.txt
    exported["_deferred_io"]()
    assert len(list((gdir / "marked").glob("*.jpg"))) == 13
    assert len(list((gdir / "clean").glob("*.jpg"))) == 13
    assert (gdir / "sheet.jpg").is_file()
    assert (gdir / "prompt.txt").is_file()

    # Backwards compatibility: defer_io=False writes everything synchronously with no _deferred_io key
    g_sync = {"tid": 5, "name": "seg_sync_12", "artifact_ids": [1], "start": 1, "end": 12, "window": [1, 12]}
    task_sync = ei.prepare_task_for_vlm(ctx, g_sync, async_export=True)
    exp_sync = task_sync["_export"]()
    assert "_deferred_io" not in exp_sync
    gdir_sync = tmp_path / "vlm_inputs" / g_sync["name"]
    assert (gdir_sync / "sheet.jpg").is_file()
    assert (gdir_sync / "prompt.txt").is_file()


def test_on_vlm_result_async_clip_and_alert_hook_ordering(tmp_path: Path) -> None:
    import threading
    import time
    from exhibitflow_gpu.engine import AlarmBoard, VideoRun

    ctx = object.__new__(VideoRun)
    ctx.pending_clips = {}
    ctx.pending_clips_lock = threading.Lock()
    ctx._clip_exec = None
    ctx.board = AlarmBoard(persist=True)
    ctx.last_frame = 42
    ctx.inter = SimpleNamespace(tasks=[{"task_id": "t1", "artifact_ids": [3]}])

    clip_started = threading.Event()
    allow_clip_finish = threading.Event()
    order = []
    hook_seen = {}

    def fake_export(clip_snap, decision, behavior):
        clip_started.set()
        allow_clip_finish.wait(timeout=2.0)
        out = Path(clip_snap["gdir"]) / "clip.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake-mp4")
        order.append("clip")
        return out

    class FakeRunner:
        def __init__(self):
            self.frame_idx = 42

        def snapshot_alert_frame(self):
            return (np.zeros((20, 20, 3), np.uint8), [{"id": 7, "box": [0, 0, 10, 10]}], self.frame_idx)

        def alert_hook(self, _ctx, task, rec, behavior, conf):
            clip_p = Path(task["gdir"]) / "clip.mp4"
            hook_seen["clip_exists"] = clip_p.is_file()
            hook_seen["snap_fidx"] = task.get("_alert_frame_snap", (None, None, -1))[2]
            order.append("hook")

    runner = FakeRunner()
    ctx._export_alert_clip = fake_export
    ctx.rt = {"alert_hook": runner.alert_hook}
    gdir = tmp_path / "vlm_inputs" / "seg1"
    ctx.pending_clips["t1"] = {"gdir": gdir, "tid": 7, "frames": []}

    t0 = time.perf_counter()
    ctx.on_vlm_result(
        {"task_id": "t1", "tid": 7, "segment": "seg1", "gdir": gdir},
        {"label": "touching", "parsed": {"confidence": 0.9}, "t_done": 1.0},
    )
    elapsed = time.perf_counter() - t0

    # Returns immediately without waiting for clip export; board is updated synchronously!
    assert elapsed < 0.2
    assert len(ctx.board.alarms) == 1
    assert 7 in ctx.board.flagged
    assert clip_started.wait(timeout=1.0)
    # Simulate frame advancing while ffmpeg runs
    runner.frame_idx = 99
    allow_clip_finish.set()
    ctx.drain_clips()

    assert order == ["clip", "hook"]
    assert hook_seen["clip_exists"] is True
    assert hook_seen["snap_fidx"] == 42


def test_vlm_sync_wait_uses_wait_until_idle() -> None:
    import threading
    from exhibitflow_gpu.engine import VideoRun

    class FakeVLM:
        def __init__(self):
            self._pending = 1
            self.wait_calls = 0

        def pending(self):
            return self._pending

        def wait_until_idle(self, timeout=None):
            self.wait_calls += 1
            self._pending = 0
            return True

    ctx = object.__new__(VideoRun)
    ctx.vlm = FakeVLM()
    ctx.rt = {"vlm_sync_timeout_s": 5.0}
    ctx.vlm_hold = threading.Event()
    ctx.stop = threading.Event()
    ctx.pauses = []

    ctx.vlm_sync_wait()
    assert ctx.vlm.wait_calls == 1
    assert len(ctx.pauses) == 1
    assert not ctx.vlm_hold.is_set()


def test_encode_browser_mp4_caps_ffmpeg_threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import exhibitflow_gpu.common as ec

    seen_cmds = []

    def fake_run(cmd, **_kw):
        seen_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"h264")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ec, "_find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ec.subprocess, "run", fake_run)
    monkeypatch.delenv("EXHIBITFLOW_FFMPEG_THREADS", raising=False)

    tmp1 = tmp_path / "raw1.mp4"
    out1 = tmp_path / "out1.mp4"
    tmp1.write_bytes(b"raw")
    ec.encode_browser_mp4(tmp1, out1)
    assert "-threads" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("-threads") + 1] == "2"

    monkeypatch.setenv("EXHIBITFLOW_FFMPEG_THREADS", "4")
    tmp2 = tmp_path / "raw2.mp4"
    out2 = tmp_path / "out2.mp4"
    tmp2.write_bytes(b"raw")
    ec.encode_browser_mp4(tmp2, out2)
    assert seen_cmds[1][seen_cmds[1].index("-threads") + 1] == "4"

    tmp3 = tmp_path / "raw3.mp4"
    out3 = tmp_path / "out3.mp4"
    tmp3.write_bytes(b"raw")
    ec.encode_browser_mp4(tmp3, out3, threads=1)
    assert seen_cmds[2][seen_cmds[2].index("-threads") + 1] == "1"


def test_video_result_and_save_run_preserve_vlm_timings(tmp_path: Path) -> None:
    import exhibitflow_gpu.pipeline as ep
    import exhibitflow_gpu.runner as er
    from exhibitflow_gpu.engine import LatencyRecorder

    rec = LatencyRecorder()
    rec.add("detect", 0, 0.0, 5.0)
    ctx = SimpleNamespace(
        key="cam1",
        fps=25.0,
        n=10,
        rec=rec,
        frame_log=[{"frame": 0, "t_cap": 0.0, "t_out": 0.04, "e2e_ms": 40.0}],
        pauses=[],
        pause_overlap=lambda a, b: 0.0,
        wall_s=1.0,
        wall_with_vlm_s=1.5,
        dropped=[],
        gpu_peak_gb={"cuda:0": 1.2},
        M=SimpleNamespace(tracker=None, pose=None, hand=None),
        tracks={0: [{"id": 1, "box": [0, 0, 10, 20]}]},
        art=SimpleNamespace(artifacts=[], scenes=[], error=None),
        inter=SimpleNamespace(
            events=[],
            tasks=[
                {
                    "name": "seg_000",
                    "task_id": "run/cam1/seg_000",
                    "tid": 1,
                    "artifact_ids": [1],
                    "window": [0, 9],
                    "vlm_status": "ok",
                    "decision": "ANOMALY",
                    "vlm_conf": 0.92,
                    "vlm_evidence": "touch",
                    "export_ms": 18.5,
                }
            ],
        ),
    )
    vlm_records = [
        {
            "task_id": "run/cam1/seg_000",
            "status": "ok",
            "label": "touching",
            "raw": '{"label":"touching"}',
            "n_images": 8,
            "n_input_tokens": 1800,
            "n_output_tokens": 12,
            "latency_s": 0.95,
            "infer_s": 0.90,
            "prefill_s": 0.35,
            "prep_s": 0.005,
            "generate_s": 0.85,
            "prompt_ms": 350.0,
            "predicted_ms": 140.0,
            "cache_n": 64,
            "prompt_n": 1736,
            "predicted_n": 12,
            "prompt_tok_per_s": 4960.0,
            "output_tok_per_s": 85.7,
            "queue_wait_s": 0.05,
        }
    ]
    models = {
        "detector": {"backend": "yolox"},
        "tracker": {"backend": "bytetrack_dma_ltc"},
        "pose": {"backend": "rtmw_wholebody"},
        "hand": {"backend": "none"},
        "segmenter": {"backend": "gdino_sam"},
        "vlm": {"backend": "llama_cpp"},
    }
    res = ep.video_result(ctx, tmp_path / "v.mp4", {"NW": 640, "NH": 360}, models, vlm_records, {})
    assert res["performance"]["vlm"]["prep_mean_s"] == 0.005
    assert res["performance"]["vlm"]["generate_mean_s"] == 0.85
    t0 = res["vlm_tasks"][0]
    for k, expected in (
        ("prep_s", 0.005),
        ("generate_s", 0.85),
        ("prompt_ms", 350.0),
        ("predicted_ms", 140.0),
        ("cache_n", 64),
        ("prompt_n", 1736),
        ("predicted_n", 12),
        ("output_tok_per_s", 85.7),
        ("n_output_tokens", 12),
        ("export_ms", 18.5),
    ):
        assert t0[k] == expected, f"Mismatch for {k}: {t0.get(k)} != {expected}"

    # Also check PipelineRunner._save_run propagates all detailed timing keys to run.json
    st = er.State(tmp_path / "state")
    runner = er.PipelineRunner(st)
    vfile = tmp_path / "v.mp4"
    vfile.write_bytes(b"0" * 100)
    runner._save_run(str(vfile), res, st.settings)
    run_json = json.loads((st.root / "runs" / st.run_id / "run.json").read_text(encoding="utf-8"))
    rt0 = run_json["vlm_tasks"][0]
    for k in ("prep_s", "generate_s", "prompt_ms", "predicted_ms", "cache_n", "prompt_n", "predicted_n", "output_tok_per_s", "export_ms"):
        assert rt0[k] == t0[k], f"run.json missing/mismatched {k}"
    vlm_info = next(m for m in run_json["models"] if m["role"] == "VLM")
    assert "ctx None" not in vlm_info["detail"]
    assert "ctx " in vlm_info["detail"]


def test_rtmw_warmup_cudnn_fallback_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    import exhibitflow_gpu.perception as ep

    def _make_fake_pm(want_gpu: bool, algo_search: str):
        class _FakeSess:
            def get_providers(self):
                return ["CUDAExecutionProvider", "CPUExecutionProvider"] if want_gpu else ["CPUExecutionProvider"]

        pm = SimpleNamespace(
            session=_FakeSess(),
            backend="onnxruntime",
            device="cuda" if want_gpu else "cpu",
            to_openpose=False,
            algo_search=algo_search,
        )
        return pm

    def _make_inst(require_gpu: bool = False):
        inst = ep.RTMWWholebodyPose.__new__(ep.RTMWWholebodyPose)
        inst.batch = True
        inst._algo_search = "HEURISTIC"
        inst._rtmw_cfg = dict(mode="lightweight", device="cuda:0", want_gpu=True, threads=2, require_gpu=require_gpu)
        inst.pose_model = _make_fake_pm(True, "HEURISTIC")
        inst._update_on_gpu()
        inst._smoother = None
        return inst

    # Tier 1: HEURISTIC fails with CUDNN_FE failure 8 -> DEFAULT succeeds on GPU with batch=True
    calls_t1: list[tuple[bool, str, bool]] = []
    inst1 = _make_inst(require_gpu=True)
    monkeypatch.setattr(
        inst1,
        "_build_pose_model",
        lambda mode, dev, want_gpu, threads, algo_search="HEURISTIC": _make_fake_pm(want_gpu, algo_search),
    )

    def _run_t1():
        calls_t1.append((inst1.on_gpu, inst1._algo_search, inst1.batch))
        if inst1.on_gpu and inst1._algo_search == "HEURISTIC":
            raise RuntimeError("CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED ; GPU=0")

    monkeypatch.setattr(inst1, "_run_warmup_once", _run_t1)
    inst1.warmup()
    assert inst1.on_gpu is True
    assert inst1._algo_search == "DEFAULT"
    assert inst1.batch is True
    assert calls_t1 == [(True, "HEURISTIC", True), (True, "DEFAULT", True)]

    # Tier 2: HEURISTIC and DEFAULT with batch=True fail on b=4 -> DEFAULT with batch=False (b=1) succeeds on GPU
    calls_t2: list[tuple[bool, str, bool]] = []
    inst2 = _make_inst(require_gpu=True)
    monkeypatch.setattr(
        inst2,
        "_build_pose_model",
        lambda mode, dev, want_gpu, threads, algo_search="HEURISTIC": _make_fake_pm(want_gpu, algo_search),
    )

    def _run_t2():
        calls_t2.append((inst2.on_gpu, inst2._algo_search, inst2.batch))
        if inst2.on_gpu and inst2.batch:
            raise RuntimeError("OP not supported by CUDNN Frontend: CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED")

    monkeypatch.setattr(inst2, "_run_warmup_once", _run_t2)
    inst2.warmup()
    assert inst2.on_gpu is True
    assert inst2._algo_search == "DEFAULT"
    assert inst2.batch is False
    assert calls_t2 == [
        (True, "HEURISTIC", True),
        (True, "DEFAULT", True),
        (True, "DEFAULT", False),
    ]

    # Tier 3a: GPU fails even at b=1 -> falls back to CPU when require_gpu=False
    inst3 = _make_inst(require_gpu=False)
    monkeypatch.setattr(
        inst3,
        "_build_pose_model",
        lambda mode, dev, want_gpu, threads, algo_search="HEURISTIC": _make_fake_pm(want_gpu, algo_search),
    )

    def _run_t3():
        if inst3.on_gpu:
            raise RuntimeError("Non-zero status code returned while running Conv node. ExecuteKernel CUDNN_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(inst3, "_run_warmup_once", _run_t3)
    inst3.warmup()
    assert inst3.on_gpu is False
    assert inst3.pose_model.device == "cpu"

    # Tier 3b: GPU fails even at b=1 with require_gpu=True -> re-raises
    inst4 = _make_inst(require_gpu=True)
    monkeypatch.setattr(
        inst4,
        "_build_pose_model",
        lambda mode, dev, want_gpu, threads, algo_search="HEURISTIC": _make_fake_pm(want_gpu, algo_search),
    )

    def _run_t4():
        if inst4.on_gpu:
            raise RuntimeError("CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED")

    monkeypatch.setattr(inst4, "_run_warmup_once", _run_t4)
    with pytest.raises(RuntimeError, match="HEURISTIC_QUERY_FAILED"):
        inst4.warmup()


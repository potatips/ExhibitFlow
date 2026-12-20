"""Unit tests for FloorplanService and calibration math."""
from __future__ import annotations

import math

import pytest


def test_floorplan_service_imports_and_calibration_math() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    from exhibitflow_gpu.floorplan import (
        CalibrationError,
        FloorplanService,
        build_incidents,
        fit_to_video,
        floor_mapper,
        homography_mapper,
        normalize_calibration,
        room_bounds_from,
        split_calibration,
    )

    assert hasattr(FloorplanService, "generate_single_cam")
    assert hasattr(FloorplanService, "run_calibrated_multicam")
    assert isinstance(FloorplanService.list_sites(), dict)

    # Valid overhead camera looking down at Z=0 floor from Z=4m
    # Xcam = R @ Xworld + t ; camera at (0, 0, 4) looking down (-Z world -> +Z cam)
    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    t = [0.0, 0.0, 4.0]
    K = [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]]
    raw = {
        "K": K,
        "R_world_to_camera": R,
        "t_world_to_camera": t,
        "image_width": 960,
        "image_height": 540,
        "label": "CAM_TEST",
    }

    norm = normalize_calibration(raw, "CAM_TEST")
    assert norm["label"] == "CAM_TEST"
    assert norm["width"] == 960
    assert norm["height"] == 540

    # Principal point (480, 270) maps straight down to (0, 0) on the floor
    mapper = floor_mapper(norm)
    pts = mapper([(480.0, 270.0), (880.0, 270.0)])
    assert pts.shape == (2, 2)
    assert math.isclose(float(pts[0, 0]), 0.0, abs_tol=1e-4)
    assert math.isclose(float(pts[0, 1]), 0.0, abs_tol=1e-4)
    # Offset by fx/2 = 400px at height 4m -> X = 2.0m
    assert math.isclose(float(pts[1, 0]), 2.0, abs_tol=1e-4)

    # Fit to half-resolution video (480x270) scales K by 0.5
    scaled = fit_to_video(norm, 480, 270)
    assert math.isclose(scaled["K"][0][0], 400.0, rel_tol=1e-6)
    assert math.isclose(scaled["K"][1][2], 135.0, rel_tol=1e-6)

    # Homography mapper with identity
    hm = homography_mapper(np.eye(3).tolist(), K)
    h_pts = hm([(1.5, 2.5)])
    assert math.isclose(float(h_pts[0, 0]), 1.5, abs_tol=1e-4)
    assert math.isclose(float(h_pts[0, 1]), 2.5, abs_tol=1e-4)

    # Split calibration + room bounds
    items = split_calibration({"cameras": {"C1": raw}, "room_bounds": [-5, -4, 5, 4]})
    assert len(items) == 1 and items[0][0] == "C1"
    assert room_bounds_from({"room_bounds": [-5, -4, 5, 4]}) == [-5.0, -4.0, 5.0, 4.0]

    # Invalid R (non-orthonormal) raises CalibrationError
    bad = dict(raw, R_world_to_camera=[[2.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(CalibrationError):
        normalize_calibration(bad, "BAD_CAM")

    # Incident clustering across 2 cameras
    inc = build_incidents(
        [
            {"cam": "C1", "track": 1, "behavior": "touching", "conf": 0.7, "artifact": 1, "evidence": "a", "t0": 1.0, "t1": 2.0, "x": 1.0, "y": 1.0, "path": [[1.0, 1.0, 1.0], [2.0, 1.1, 1.0]]},
            {"cam": "C2", "track": 3, "behavior": "stealing", "conf": 0.9, "artifact": 1, "evidence": "b", "t0": 1.2, "t1": 2.2, "x": 1.2, "y": 1.1, "path": [[1.2, 1.2, 1.1], [2.2, 1.2, 1.1]]},
        ],
        frames=[{"t": 1.5, "people": [{"id": 7, "x": 1.1, "y": 1.05}]}],
    )
    assert len(inc) == 1
    assert inc[0]["behavior"] == "stealing"
    assert inc[0]["person_id"] == 7
    assert inc[0]["cams"] == ["C1", "C2"]


def test_single_cam_calibration_selection_and_map_builder(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    from exhibitflow_gpu.floorplan import (
        FloorplanService,
        make_calibrated_norm_projector,
        select_single_cam_calibration,
    )

    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    cam1 = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
        "image_width": 960,
        "image_height": 540,
    }
    cam2 = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [-2.0, -1.0, 4.0],
        "image_width": 960,
        "image_height": 540,
    }
    multi_raw = {"cameras": {"C1": cam1, "C2": cam2}, "room_bounds": [-4, -4, 6, 4]}

    spec_single, rb_single = select_single_cam_calibration(cam1, label="CAM 1 · Main Hall")
    assert rb_single is None
    assert spec_single["label"] == "CAM 1 · Main Hall"

    spec_c2, rb_c2 = select_single_cam_calibration(
        multi_raw, label="CAM 2 · Ceramics Room", cam_key="c1"
    )
    assert rb_c2 == [-4.0, -4.0, 6.0, 4.0]
    assert math.isclose(spec_c2["t_world_to_camera"][0], -2.0, abs_tol=1e-6)

    out_dir = tmp_path / "calib_map"
    info = FloorplanService.generate_calibrated_single_cam(
        spec_c2, out_dir, room_bounds=rb_c2, log=lambda _m: None
    )
    assert (out_dir / "map.png").is_file()
    assert (out_dir / "map_info.json").is_file()
    assert info["method"] == "calibrated"
    assert len(info["homography"]) == 3

    proj = make_calibrated_norm_projector(spec_c2, info["T_world_to_norm"])
    uv = proj([[0.5, 0.5]])
    assert uv.shape == (1, 2)
    assert np.isfinite(uv).all()
    assert 0.0 <= float(uv[0, 0]) <= 1.0
    assert 0.0 <= float(uv[0, 1]) <= 1.0


def test_site_driver_build_inputs_uses_room_bounds_and_renders_clean_map(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")

    gpu_root = Path(__file__).resolve().parents[1]
    repo_root = gpu_root / "external" / "multicam-2d-floorplan-tracker"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from exhibitflow_gpu.floorplan import site_driver
    from exhibitflow_gpu.floorplan._repo_patch import render_clean_floorplan

    # Camera at (7.7, 0.0, 2.3) looking toward (4.6, 8.0, 0.0) in Z-up world
    R = [
        [0.9805, 0.1883, 0.0554],
        [0.1073, -0.2780, -0.9546],
        [-0.1644, 0.9419, -0.2928],
    ]
    C = np.array([7.7, 0.001, 2.3])
    t = (-np.asarray(R) @ C).tolist()
    K = [[688.74, 0.0, 480.0], [0.0, 688.74, 270.0], [0.0, 0.0, 1.0]]

    class _DummyDataset:
        manifest = {"room_id": "custom", "room_bounds": [0.0, 0.0, 9.2, 10.6]}
        cameras = [{
            "id": "C1",
            "room_id": "custom",
            "width": 960,
            "height": 540,
            "fps": 4.0,
            "K": K,
            "R_world_to_camera": R,
            "t_world_to_camera": t,
        }]

        @staticmethod
        def profile():
            return {"room_id": "custom", "cameras": _DummyDataset.cameras}

    out_dir = tmp_path / "site_out"
    out_dir.mkdir()
    transforms, config = site_driver.build_inputs(_DummyDataset(), out_dir)

    assert (out_dir / "transforms.json").is_file()
    assert (out_dir / "map_config.json").is_file()
    assert config["metric_status"] == "calibrated"
    assert config["rooms"][0]["polygon"] == [[0.0, 0.0], [9.2, 0.0], [9.2, 10.6], [0.0, 10.6]]
    assert len(config["rooms"][0]["walls"]) == 4
    assert all(w["kind"] == "observed_wall" for w in config["rooms"][0]["walls"])
    T = config["T_map_to_canvas"]
    assert abs(T[0][1]) < 1e-9 and abs(T[1][0]) < 1e-9
    assert "K_estimated" in transforms["cameras"]["C1"]

    img = render_clean_floorplan(config)
    assert img.shape == (config["canvas_size"][1], config["canvas_size"][0], 3)
    assert np.any(img != 249)
    assert cv2.imwrite(str(out_dir / "global_2d_map.png"), img)
    assert (out_dir / "global_2d_map.png").is_file()


def test_worker_custom_site_job_extracts_room_bounds_from_per_cam_calib(tmp_path, monkeypatch) -> None:
    import io
    import json
    from fastapi.testclient import TestClient
    import worker.app as wa

    captured = {}

    class _FakeRuntime:
        def __init__(self, root, **_kw):
            self.root = root

        @staticmethod
        def health_info():
            return {"models": {"state": "ready"}, "busy": False}

        @staticmethod
        def normalize_custom_cam(k, label, filename, raw, allcal, pos):
            return {
                "K": raw["K"],
                "R_world_to_camera": raw["R"],
                "t_world_to_camera": raw["t"],
                "width": 960,
                "height": 540,
                "label": label,
            }

        @staticmethod
        def extract_room_bounds(raw):
            rb = raw.get("room_bounds") if isinstance(raw, dict) else None
            return [float(v) for v in rb] if rb else None

        @staticmethod
        def submit_site_job(jid, sid, site_def, videos, events_enabled, live_mode=False):
            captured["site_def"] = site_def
            return {"job_id": jid, "cameras": list(videos.keys()), "events": events_enabled}

    monkeypatch.setattr(wa, "DemoRuntime", _FakeRuntime)
    app = wa.create_worker_app(data_dir=tmp_path, demo=True, preload=False, token="test-tok")
    client = TestClient(app)

    calib = {
        "room_bounds": [0.0, 0.0, 9.2, 10.6],
        "cameras": {
            "camera_1": {
                "K": [[688.74, 0.0, 480.0], [0.0, 688.74, 270.0], [0.0, 0.0, 1.0]],
                "R": [[0.9805, 0.1883, 0.0554], [0.1073, -0.2780, -0.9546], [-0.1644, 0.9419, -0.2928]],
                "t": [-7.6778, 1.3692, 1.9382],
                "image_width": 960,
                "image_height": 540,
            }
        },
    }
    resp = client.post(
        "/internal/site-jobs",
        headers={"X-GPU-Token": "test-tok"},
        data={"site": "__custom__", "label_0": "CAM 1"},
        files={
            "cam_0": ("cam1.mp4", io.BytesIO(b"\x00\x00\x00\x18ftypmp42"), "video/mp4"),
            "calib_0": ("calib.json", io.BytesIO(json.dumps(calib).encode("utf-8")), "application/json"),
        },
    )
    assert resp.status_code == 200, resp.text
    assert captured["site_def"]["room_bounds"] == [0.0, 0.0, 9.2, 10.6]


def test_floor_elevation_piecewise_x_and_plane_projection() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    from exhibitflow_gpu.floorplan import (
        clamp_to_room,
        floor_elevation_from,
        floor_mapper,
        project_rays_to_floor,
    )

    assert floor_elevation_from({}) is None
    assert floor_elevation_from({"floor_elevation": {"type": "piecewise_x", "points": [[1.0, 0.0]]}}) is None

    fe_pw = floor_elevation_from({"floor_elevation": {"type": "piecewise_x", "points": [[8.5, 0.2], [3.0, -0.665]]}})
    assert fe_pw == {"type": "piecewise_x", "points": [[3.0, -0.665], [8.5, 0.2]]}

    # Overhead camera at (5.0, 5.0, 4.0) looking straight down (-Z)
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    C = np.array([5.0, 5.0, 4.0])
    t = -R @ C
    K = np.array([[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]])

    # Ray shifted +200 px in X: at Z=0, distance=4m -> X = 5 + 4*(200/800) = 6.0; at Z=-1.0 (plane), distance=5m -> X = 6.25
    xy_plane = project_rays_to_floor([(680.0, 270.0)], K, R, t, floor_elevation={"type": "plane", "a": 0.0, "b": 0.0, "c": -1.0})
    assert math.isclose(float(xy_plane[0, 0]), 6.25, abs_tol=1e-4)
    assert math.isclose(float(xy_plane[0, 1]), 5.0, abs_tol=1e-4)

    # Piecewise X: at X <= 3.0, Z=-0.665 -> distance=4.665m. Ray at u=480-400=80 has r_x/r_z = +0.5 => X = 5 - 0.5*4.665 = 2.6675
    spec = {
        "K": K.tolist(),
        "R_world_to_camera": R.tolist(),
        "t_world_to_camera": t.tolist(),
        "floor_elevation": fe_pw,
    }
    mp = floor_mapper(spec)
    xy_pw = mp([(80.0, 270.0)])
    assert math.isclose(float(xy_pw[0, 0]), 2.6675, abs_tol=1e-3)

    # Clamp to room bounds with 0.20m wall inset
    cx, cy = clamp_to_room(8.5, 11.1, [0.0, 0.0, 9.2, 10.6], inset=0.20)
    assert math.isclose(cx, 8.5, abs_tol=1e-6)
    assert math.isclose(cy, 10.4, abs_tol=1e-6)


def test_stitch_ids_merges_stationary_long_gaps_and_engine_backfill() -> None:
    from exhibitflow_gpu.floorplan import backfill_site_frames_from_engine, floor_mapper, stitch_ids

    # Stationary seated person breaks into fragments separated by 4.0s and 5.0s gaps
    frames = [
        {"t": 0.0, "people": [{"id": 2, "x": 1.74, "y": 10.35, "cams": ["C1"]}]},
        {"t": 1.0, "people": [{"id": 2, "x": 1.75, "y": 10.36, "cams": ["C1"]}]},
        {"t": 5.0, "people": [{"id": 4, "x": 1.78, "y": 10.32, "cams": ["C1"]}]},
        {"t": 10.0, "people": [{"id": 8, "x": 1.73, "y": 10.38, "cams": ["C1"]}]},
    ]
    stitched = stitch_ids(frames)
    ids = {p["id"] for fr in stitched for p in fr["people"]}
    assert ids == {1}

    # Engine timeline keeps tracking local tid=2 at t=3.0 (missing from Stage 1 frames)
    sample_frames = [
        {"t": 0.0, "people": [{"id": 2, "x": 1.74, "y": 10.35, "cams": ["C1"]}]},
        {"t": 3.0, "people": []},
        {"t": 5.0, "people": [{"id": 2, "x": 1.78, "y": 10.33, "cams": ["C1"]}]},
    ]
    tl = {
        "fps": 10.0,
        "width": 960,
        "height": 540,
        "frames": {
            "0": [[[2, 0.25, 0.28, 0.30, 0.36, 0]]],
            "30": [[[2, 0.25, 0.28, 0.30, 0.36, 0]]],
            "50": [[[2, 0.25, 0.28, 0.30, 0.36, 0]]],
        },
    }
    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    spec = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
    }
    filled = backfill_site_frames_from_engine(
        sample_frames,
        {"C1": tl},
        {"C1": {2: 2}},
        {"C1": floor_mapper(spec)},
        room_bounds=[0.0, 0.0, 9.2, 10.6],
    )
    assert len(filled[1]["people"]) == 1
    p_mid = filled[1]["people"][0]
    assert p_mid["id"] == 2
    assert math.isclose(p_mid["x"], 1.764, abs_tol=0.02)
    assert math.isclose(p_mid["y"], 10.338, abs_tol=0.02)


def test_site_driver_floor_elevation_and_wall_clamping(tmp_path, monkeypatch) -> None:
    import io
    import json
    import sys
    from pathlib import Path
    from fastapi.testclient import TestClient
    import worker.app as wa

    gpu_root = Path(__file__).resolve().parents[1]
    repo_root = gpu_root / "external" / "multicam-2d-floorplan-tracker"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from exhibitflow_gpu.floorplan import site_driver

    # Off-wall detection at Y=10.95 (within 1.0m margin) should be kept and clamped to 10.40 (10.6 - 0.20)
    records = [
        {
            "time_seconds": float(i) * 0.25,
            "detections": [{
                "camera": "C1",
                "detection_id": f"{i}:C1:0",
                "display_accepted": True,
                "xy": [8.40, 10.95],
            }],
            "fused_people": [],
        }
        for i in range(4)
    ]
    frames = site_driver.collect_people(
        records,
        cam_polys={"C1": [[0.0, 0.0], [9.2, 0.0], [9.2, 10.6], [0.0, 10.6]]},
        room_bounds=[0.0, 0.0, 9.2, 10.6],
    )
    assert len(frames) == 4
    assert all(len(fr["people"]) == 1 for fr in frames)
    assert math.isclose(frames[0]["people"][0]["y"], 10.40, abs_tol=1e-6)

    # Verify create_site_job extracts floor_elevation from calib_0
    captured = {}

    class _FakeRuntime:
        def __init__(self, root, **_kw):
            self.root = root

        @staticmethod
        def health_info():
            return {"models": {"state": "ready"}, "busy": False}

        @staticmethod
        def normalize_custom_cam(k, label, filename, raw, allcal, pos):
            return {
                "K": raw["K"],
                "R_world_to_camera": raw["R"],
                "t_world_to_camera": raw["t"],
                "width": 960,
                "height": 540,
                "label": label,
            }

        @staticmethod
        def extract_room_bounds(raw):
            rb = raw.get("room_bounds") if isinstance(raw, dict) else None
            return [float(v) for v in rb] if rb else None

        @staticmethod
        def extract_floor_elevation(raw):
            return raw.get("floor_elevation") if isinstance(raw, dict) else None

        @staticmethod
        def submit_site_job(jid, sid, site_def, videos, events_enabled, live_mode=False):
            captured["site_def"] = site_def
            return {"job_id": jid, "cameras": list(videos.keys()), "events": events_enabled}

    monkeypatch.setattr(wa, "DemoRuntime", _FakeRuntime)
    app = wa.create_worker_app(data_dir=tmp_path, demo=True, preload=False, token="test-tok")
    client = TestClient(app)

    calib = {
        "room_bounds": [0.0, 0.0, 9.2, 10.6],
        "floor_elevation": {"type": "piecewise_x", "points": [[3.0, -0.665], [8.5, 0.2]]},
        "cameras": {
            "camera_1": {
                "K": [[688.74, 0.0, 480.0], [0.0, 688.74, 270.0], [0.0, 0.0, 1.0]],
                "R": [[0.9805, 0.1883, 0.0554], [0.1073, -0.2780, -0.9546], [-0.1644, 0.9419, -0.2928]],
                "t": [-7.6778, 1.3692, 1.9382],
                "image_width": 960,
                "image_height": 540,
            }
        },
    }
    resp = client.post(
        "/internal/site-jobs",
        headers={"X-GPU-Token": "test-tok"},
        data={"site": "__custom__", "label_0": "CAM 1"},
        files={
            "cam_0": ("cam1.mp4", io.BytesIO(b"\x00\x00\x00\x18ftypmp42"), "video/mp4"),
            "calib_0": ("calib.json", io.BytesIO(json.dumps(calib).encode("utf-8")), "application/json"),
        },
    )
    assert resp.status_code == 200, resp.text
    assert captured["site_def"]["floor_elevation"] == {"type": "piecewise_x", "points": [[3.0, -0.665], [8.5, 0.2]]}


def test_smooth_tracks_removes_spikes_clamps_velocity_and_locks_stationary() -> None:
    from exhibitflow_gpu.floorplan import smooth_tracks

    # Stationary visitor at (2.0, 5.0) with a 1.3m single-frame spike at t=0.75
    frames = [
        {"t": 0.00, "people": [{"id": 1, "x": 2.00, "y": 5.00, "cams": ["C1"]}]},
        {"t": 0.25, "people": [{"id": 1, "x": 2.04, "y": 5.02, "cams": ["C1"]}]},
        {"t": 0.50, "people": [{"id": 1, "x": 1.98, "y": 4.99, "cams": ["C1"]}]},
        {"t": 0.75, "people": [{"id": 1, "x": 3.30, "y": 5.05, "cams": ["C1"]}]},
        {"t": 1.00, "people": [{"id": 1, "x": 2.01, "y": 5.01, "cams": ["C1"]}]},
        {"t": 1.25, "people": [{"id": 1, "x": 1.99, "y": 4.98, "cams": ["C1"]}]},
        {"t": 1.50, "people": [{"id": 1, "x": 2.02, "y": 5.00, "cams": ["C1"]}]},
    ]
    sm = smooth_tracks(frames, room_bounds=[0.0, 0.0, 9.2, 10.6])
    xs = [fr["people"][0]["x"] for fr in sm]
    assert max(abs(x - 2.0) for x in xs) < 0.15


def test_occluded_foot_3d_knee_hip_projection_and_height_calibration() -> None:
    import sys
    from pathlib import Path
    np = pytest.importorskip("numpy")

    gpu_root = Path(__file__).resolve().parents[1]
    repo_root = gpu_root / "external" / "multicam-2d-floorplan-tracker"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from exhibitflow_gpu.floorplan import site_driver

    # Side-angled camera at (5.0, 0.0, 3.0) looking toward +Y, pitched down ~25 deg
    pitch = math.radians(-25.0)
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.sin(pitch), -math.cos(pitch)],
        [0.0, math.cos(pitch), math.sin(pitch)],
    ])
    C = np.array([5.0, 0.0, 3.0])
    t = -R @ C
    K = np.array([[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]])

    def proj_world(X, Y, Z):
        p = K @ (R @ np.array([X, Y, Z]) + t)
        return [float(p[0] / p[2]), float(p[1] / p[2])]

    # Tall person standing at (5.0, 6.0) whose hip height is 1.05m (above default 0.90m)
    ank_uv = proj_world(5.0, 6.0, 0.0)
    hip_uv = proj_world(5.0, 6.0, 1.05)

    def make_kp(ank_vis=True):
        kp = [[480.0, 200.0, 0.0] for _ in range(17)]
        kp[11] = [hip_uv[0], hip_uv[1], 0.9]
        kp[12] = [hip_uv[0], hip_uv[1], 0.9]
        if ank_vis:
            kp[15] = [ank_uv[0], ank_uv[1], 0.95]
            kp[16] = [ank_uv[0], ank_uv[1], 0.95]
        return kp

    records = []
    kp_by_id = {}
    for i in range(4):
        did = f"{i}:C1:0"
        clear = i < 3
        kp = make_kp(ank_vis=clear)
        kp_by_id[did] = kp
        records.append({
            "time_seconds": i * 0.25,
            "detections": [{
                "camera": "C1",
                "detection_id": did,
                "method": "ankles" if clear else "shoulders_x5",
                "uv": ank_uv if clear else [ank_uv[0], 900.0],
                "bbox": [460.0, 140.0, 500.0, 400.0],
                "ankle_confidence": 0.95 if clear else 0.0,
                "ankle_censored": False,
                "xy": [5.0, 6.0],
            }],
        })

    transforms = {
        "cameras": {
            "C1": {
                "K": K.tolist(),
                "R_world_to_camera": R.tolist(),
                "t_world_to_camera": t.tolist(),
                "calibration_image_size": [960, 540],
            }
        }
    }
    poly = [[0.0, 0.0], [10.0, 0.0], [10.0, 12.0], [0.0, 12.0]]
    site_driver._reproject_detections(records, transforms, poly, min_clearance=-1.0, keypoints_by_id=kp_by_id)
    site_driver._calibrate_track_joint_heights(records, transforms, room_bounds=[0.0, 0.0, 10.0, 12.0])

    occ_xy = records[3]["detections"][0]["xy"]
    assert math.isclose(occ_xy[0], 5.0, abs_tol=0.10)
    assert math.isclose(occ_xy[1], 6.0, abs_tol=0.15)


def test_global_id_labeler_matches_seated_desk_person_and_backfill_prevents_ghosts() -> None:
    from exhibitflow_gpu.floorplan import GlobalIdLabeler, backfill_site_frames_from_engine, floor_mapper

    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    spec = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
    }
    mp = floor_mapper(spec)
    rb = [-2.0, -2.0, 2.0, 2.0]

    # Seated person in Stage 1 clamped at (0.0, 1.8). Engine short bbox projects to (0.0, 2.3) outside wall -> clamped to (0.0, 1.8)
    frames = [{"t": 0.0, "people": [{"id": 2, "x": 0.0, "y": 1.8, "cams": ["C1"]}]}]
    lab = GlobalIdLabeler(frames, mp, 10.0, (960, 540), room_bounds=rb)
    # u=480->X=0, v=270 - 0.575*800? Wait: y_world = 4.0 * (270 - v)/800 = 2.3 => v = 270 - 460 = -190? Let's use valid v inside image and rb=[0,0,2,2]
    rb2 = [0.0, 0.0, 2.0, 2.0]
    frames2 = [{"t": 0.0, "people": [{"id": 2, "x": 0.2, "y": 1.8, "cams": ["C1"]}]}]
    lab2 = GlobalIdLabeler(frames2, mp, 10.0, (960, 540), room_bounds=rb2)
    # v=150 -> Y = 4*(270-150)/800 = 0.6; wait Y=-4*(v-270)/800: at v=270, Y=0. At v=70, Y=+1.0. At X=0.2 -> u=480+40=520.
    # For outside wall Y=2.4 -> v = 270 - 2.4*200 = -210; wait if Z=8m, scale is 100px/m. With K/R/t above, use rb3=[0, 0, 1, 0.8] and v=70 (Y=1.0 > 0.8)
    rb3 = [0.0, 0.0, 1.0, 0.8]
    frames3 = [{"t": 0.0, "people": [{"id": 2, "x": 0.2, "y": 0.6, "cams": ["C1"]}]}]
    lab3 = GlobalIdLabeler(frames3, mp, 10.0, (960, 540), room_bounds=rb3)
    matched = lab3.labels(0, [{"id": 99, "box": [500, 10, 540, 70]}], (960, 540))
    assert matched.get(99) == 2

    # Backfill must NOT duplicate a person already present within 1.0m (ID 5 present at (8.5, 4.0))
    bf_frames = [
        {"t": 0.0, "people": [{"id": 5, "x": 8.5, "y": 4.0, "cams": ["C1"]}]},
        {"t": 0.25, "people": [{"id": 6, "x": 8.55, "y": 4.2, "cams": ["C1"]}]},
    ]
    tl = {
        "fps": 4.0,
        "width": 960,
        "height": 540,
        "frames": {
            "0": [[[5, 0.6, 0.2, 0.7, 0.6, 0]]],
            "1": [[[5, 0.6, 0.2, 0.7, 0.6, 0]]],
        },
    }
    filled = backfill_site_frames_from_engine(bf_frames, {"C1": tl}, {"C1": {5: 5}}, {"C1": mp}, room_bounds=[0.0, 0.0, 9.2, 10.6])
    assert [p["id"] for p in filled[1]["people"]] == [6]


def test_global_id_labeler_sticky_lock_and_no_duplicate_display_ids() -> None:
    from exhibitflow_gpu.floorplan import GlobalIdLabeler, floor_mapper

    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    spec = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
    }
    mp = floor_mapper(spec)
    # Person gid=5 at x=0.0, y=0.0 (maps to u=480, v=270); gid=9 at x=0.5, y=0.0 (u=580, v=270)
    frames = [
        {"t": float(k) * 0.1, "people": [{"id": 5, "x": 0.0, "y": 0.0}, {"id": 9, "x": 0.5, "y": 0.0}]}
        for k in range(10)
    ]
    lab = GlobalIdLabeler(frames, mp, 10.0, (960, 540), lock_votes=3, switch_confirm=5)

    # Local tid=2 stays at gid=5 for 3 frames -> becomes locked to gid=5
    rec_t2 = {"id": 2, "box": [460, 150, 500, 270]}
    for f in range(3):
        m = lab.labels(f, [rec_t2], (960, 540))
        assert m.get(2) == 5
    assert lab.locked.get(2) == 5

    # Noisy 1-frame jump toward gid=9 (e.g. u=580) must NOT flicker locked tid=2 away from gid=5
    noisy_t2 = {"id": 2, "box": [560, 150, 600, 270]}
    m_noisy = lab.labels(3, [noisy_t2], (960, 540))
    assert m_noisy.get(2) == 5

    # Collision avoidance: local tid=2 maps to gid=5 while unmapped local tid=5 is far away on same frame
    unmapped_t5 = {"id": 5, "box": [860, 150, 900, 270]}
    recs = [rec_t2, unmapped_t5]
    mapped = lab.labels(4, recs, (960, 540))
    assert mapped.get(2) == 5
    assert 5 not in mapped
    disp = lab.display_map(recs, mapped)
    assert disp[2] == 5
    assert disp[5] != 5
    assert len(set(disp.values())) == 2


def test_rebuild_single_cam_frames_from_engine_preserves_native_ids() -> None:
    from exhibitflow_gpu.floorplan import floor_mapper, rebuild_single_cam_frames_from_engine

    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    spec = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
    }
    mp = floor_mapper(spec)
    noisy_stage1 = [
        {"t": 0.0, "people": [{"id": 91, "x": 0.0, "y": 0.0, "cams": ["C1"]}]},
        {"t": 0.25, "people": [{"id": 92, "x": 0.0, "y": 0.0, "cams": ["C1"]}]},
    ]
    tl = {
        "fps": 4.0,
        "width": 960,
        "height": 540,
        "frames": {
            "0": [[[3, 460 / 960.0, 150 / 540.0, 500 / 960.0, 270 / 540.0, 0]]],
            "1": [[[3, 460 / 960.0, 150 / 540.0, 500 / 960.0, 270 / 540.0, 0]]],
        },
    }
    rebuilt = rebuild_single_cam_frames_from_engine(noisy_stage1, "C1", tl, mp, room_bounds=[-2.0, -2.0, 2.0, 2.0])
    assert len(rebuilt) == 2
    assert [p["id"] for p in rebuilt[0]["people"]] == [3]
    assert [p["id"] for p in rebuilt[1]["people"]] == [3]


def test_tapo_calibration_select_and_clean_map_style(tmp_path) -> None:
    import json
    from pathlib import Path

    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")

    from exhibitflow_gpu.floorplan import (
        FloorplanService,
        make_calibrated_norm_projector,
        select_single_cam_calibration,
    )

    calib_path = Path(__file__).resolve().parents[2] / "calibration_tapo_room.json"
    raw = json.loads(calib_path.read_text(encoding="utf-8"))

    spec, rb = select_single_cam_calibration(raw, label="Tapo_Room_Cam1")
    assert rb == [0.0, 0.0, 9.2, 10.6]
    assert isinstance(spec.get("floor_elevation"), dict)
    assert spec["floor_elevation"]["type"] == "piecewise_x"

    out_dir = tmp_path / "tapo_clean_map"
    info = FloorplanService.generate_calibrated_single_cam(spec, out_dir, room_bounds=rb, log=lambda _m: None)
    img = cv2.imread(str(out_dir / "map.png"))
    assert img is not None
    assert img.shape == (info["canvas"][1], info["canvas"][0], 3)

    # Clean style from render_clean_floorplan:
    # - background (249, 248, 244)
    # - room floor fill (237, 231, 216)
    # - dark walls (58, 57, 45)
    # - NO FOV blue tint (236, 226, 208) or camera arrow (190, 110, 50)
    bg_mask = np.all(img == [249, 248, 244], axis=-1)
    floor_mask = np.all(img == [237, 231, 216], axis=-1)
    wall_mask = np.all(img == [58, 57, 45], axis=-1)
    fov_mask = np.all(img == [236, 226, 208], axis=-1)
    arrow_mask = np.all(img == [190, 110, 50], axis=-1)

    assert int(bg_mask.sum()) > 0
    assert int(floor_mask.sum()) > 0
    assert int(wall_mask.sum()) > 0
    assert int(fov_mask.sum()) == 0
    assert int(arrow_mask.sum()) == 0

    # Projector uses floor_elevation and clamps into room_bounds (inset 0.20m)
    proj_fe = make_calibrated_norm_projector(
        spec,
        info["T_world_to_norm"],
        room_bounds=rb,
        floor_elevation=spec["floor_elevation"],
    )
    spec_flat = {k: v for k, v in spec.items() if k != "floor_elevation"}
    proj_flat = make_calibrated_norm_projector(spec_flat, info["T_world_to_norm"])

    # Left-side door area has Z = -0.665m vs Z = 0m -> different projected norm coordinates
    uv_fe = proj_fe([[0.15, 0.70]])
    uv_flat = proj_flat([[0.15, 0.70]])
    assert np.isfinite(uv_fe).all()
    assert not np.allclose(uv_fe, uv_flat, atol=1e-3)

    # Very bottom-right corner projects outside room_bounds -> must be clamped inside [0.20..9.00, 0.20..10.40]
    uv_edge = proj_fe([[0.99, 0.99]])
    assert np.isfinite(uv_edge).all()
    T = np.asarray(info["T_world_to_norm"], float)
    T_inv = np.linalg.inv(T)
    world_hom = T_inv @ np.array([uv_edge[0, 0], uv_edge[0, 1], 1.0])
    wx, wy = world_hom[0] / world_hom[2], world_hom[1] / world_hom[2]
    assert 0.20 - 1e-3 <= wx <= 9.2 - 0.20 + 1e-3
    assert 0.20 - 1e-3 <= wy <= 10.6 - 0.20 + 1e-3


def test_build_calibrated_map_without_room_bounds_uses_clean_open_scene(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")

    from exhibitflow_gpu.floorplan import build_calibrated_map

    R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    spec = {
        "K": [[800.0, 0.0, 480.0], [0.0, 800.0, 270.0], [0.0, 0.0, 1.0]],
        "R_world_to_camera": R,
        "t_world_to_camera": [0.0, 0.0, 4.0],
        "width": 960,
        "height": 540,
        "label": "CAM 1",
    }
    out_dir = tmp_path / "open_scene_map"
    info = build_calibrated_map(spec, out_dir, room_bounds=None, log=lambda _m: None)
    assert info["room_bounds"] is None
    img = cv2.imread(str(out_dir / "map.png"))
    assert img is not None
    # Dashed open_scene_limit border color (150, 140, 120) and clean floor (237, 231, 216)
    assert np.any(np.all(img == [237, 231, 216], axis=-1))
    assert np.any(np.all(img == [150, 140, 120], axis=-1))


def test_calibrated_artifact_projector_maps_wall_paintings_to_back_wall(tmp_path) -> None:
    import json
    from pathlib import Path

    np = pytest.importorskip("numpy")

    from exhibitflow_gpu.floorplan import (
        FloorplanService,
        make_calibrated_artifact_projector,
        select_single_cam_calibration,
    )

    calib_path = Path(__file__).resolve().parents[2] / "calibration_tapo_room.json"
    raw = json.loads(calib_path.read_text(encoding="utf-8"))
    spec, rb = select_single_cam_calibration(raw, label="Tapo_Room_Cam1")
    info = FloorplanService.generate_calibrated_single_cam(
        spec, tmp_path / "tapo_art_map", room_bounds=rb, log=lambda _m: None
    )

    art_proj = make_calibrated_artifact_projector(
        spec,
        info["T_world_to_norm"],
        room_bounds=rb,
        floor_elevation=spec["floor_elevation"],
    )
    T_inv = np.linalg.inv(np.asarray(info["T_world_to_norm"], float))

    # Wall-mounted painting (#6 on back wall of Tapo room)
    uv_wall = art_proj(0.49, 0.21, 0.25, pedestal=False)
    assert np.isfinite(uv_wall).all()
    wh = T_inv @ np.array([uv_wall[0], uv_wall[1], 1.0])
    wx, wy = wh[0] / wh[2], wh[1] / wh[2]
    assert 0.0 <= wx <= 9.2
    assert abs(wy - 10.6) < 0.1

    # Pedestal artifact falls back to floor projection inside room_bounds
    uv_ped = art_proj(0.50, 0.65, 0.72, pedestal=True)
    assert np.isfinite(uv_ped).all()
    ph = T_inv @ np.array([uv_ped[0], uv_ped[1], 1.0])
    px, py = ph[0] / ph[2], ph[1] / ph[2]
    assert 0.20 - 1e-3 <= px <= 9.2 - 0.20 + 1e-3
    assert 0.20 - 1e-3 <= py <= 10.6 - 0.20 + 1e-3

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

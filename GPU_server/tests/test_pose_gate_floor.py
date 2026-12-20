"""Unit tests cho Map-aware Pose Gate (2D + khoảng cách sàn phòng chữ nhật) và cấu hình liên quan."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

GPU_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = GPU_ROOT.parent
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

from exhibitflow_gpu import engine as ee  # noqa: E402
from exhibitflow_gpu import runner as er  # noqa: E402
from exhibitflow_gpu import tuning as et  # noqa: E402
from exhibitflow_gpu.floorplan import art_match as am  # noqa: E402
from exhibitflow_gpu.floorplan.calibration import select_single_cam_calibration  # noqa: E402
from exhibitflow_gpu.floorplan.pose_gate import FloorPoseGate, build_floor_pose_gate  # noqa: E402


CALIB_PATH = REPO_ROOT / 'calibration_tapo_room.json'
JOB_RESULT_PATH = REPO_ROOT / 'backend_data' / 'artifacts' / 'jobs' / 'ccce811a5044' / 'result.json'


def _load_tapo_bundle():
    raw = json.loads(CALIB_PATH.read_text(encoding='utf-8'))
    spec, rb = select_single_cam_calibration(raw)
    return dict(spec=spec, room_bounds=rb, floor_elevation=spec.get('floor_elevation'))


def _mask_from_box(box, w=960, h=540):
    mk = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    mk[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
    return mk


def _make_mock_ctx(artifacts, masks, calibration=None, rt_overrides=None, work_wh=(960, 540)):
    w, h = work_wh
    rt = dict(
        pose_gate_norm_dist=1.5,
        pose_gate_floor_enabled=True,
        pose_gate_floor_m=2.0,
        hand_gate_norm_dist=0.85,
        pose_gate_calibration=calibration,
    )
    if rt_overrides:
        rt.update(rt_overrides)

    pose_calls = []

    def pose_fn(native, recs, S):
        pose_calls.append([r['id'] for r in recs])
        for r in recs:
            r['kp'] = np.zeros((17, 2), dtype=np.float32)
            r['kc'] = np.ones(17, dtype=np.float32)

    ctx = SimpleNamespace(
        d={'W': w, 'H': h, 'S': 1.0},
        S=1.0,
        rt=rt,
        M=SimpleNamespace(pose=pose_fn, hand=SimpleNamespace(enabled=False)),
        person_filter=SimpleNamespace(filter_post_pose=lambda tracks, posed_ids=None, frame_idx=0: tracks),
        inter=SimpleNamespace(set_artifacts=lambda *a, **kw: None),
        cur_scene=0,
        scene_starts=[0],
        ref_frames={},
        store=SimpleNamespace(size=(w, h)),
        artifact_by_id={a['id']: a for a in artifacts},
        art=SimpleNamespace(artifacts=list(artifacts), masks=dict(masks), contours={}),
        _scene_mask_lock=ee.threading.Lock(),
        pose_gate_2d_passed=0,
        pose_gate_floor_skipped=0,
        pose_gate_floor_failopen=0,
    )
    ctx.scene_index = lambda idx: 0
    ctx._floor_gate = build_floor_pose_gate(rt.get('pose_gate_calibration'), (w, h))
    ctx._build_scene_gate_cache = lambda arts, mks: ee.VideoRun._build_scene_gate_cache(ctx, arts, mks)
    ctx.get_scene_snapshot = lambda idx: ee.VideoRun.get_scene_snapshot(ctx, idx)
    ctx.get_pose_gate_snapshot = lambda idx: ee.VideoRun.get_pose_gate_snapshot(ctx, idx)
    ctx.replace_scene_artifacts = lambda arts, mks, scene_idx=0, ref_frame=None: ee.VideoRun.replace_scene_artifacts(
        ctx, arts, mks, scene_idx=scene_idx, ref_frame=ref_frame
    )

    import cv2

    union = np.zeros((h, w), dtype=bool)
    for mk in masks.values():
        union |= mk
    dist = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5) if union.any() else None
    d_by_aid, fps = ctx._build_scene_gate_cache(artifacts, masks)
    ctx.scenes = [
        dict(
            start=0,
            ref_idx=0,
            artifacts=list(artifacts),
            masks=dict(masks),
            union=union,
            dist=dist,
            active_aids={int(a['id']) for a in artifacts},
            mask_version=0,
            dist_by_aid=d_by_aid,
            floor_footprints=fps,
        )
    ]
    return ctx, pose_calls


def test_room_point_with_lens_distortion_tapo_job():
    bundle = _load_tapo_bundle()
    res = json.loads(JOB_RESULT_PATH.read_text(encoding='utf-8'))
    gate = build_floor_pose_gate(bundle, (960, 540))
    assert gate is not None

    xs_center = {}
    for a in res['artifacts']:
        fp = gate.artifact_footprint(a)
        assert fp is not None and len(fp) == 3, f"Artifact {a['id']} footprint invalid: {fp}"
        # Cả 4 bức tranh đều nằm trên tường Y = 10.6 m
        assert np.allclose(fp[:, 1], 10.6, atol=0.05), f"Artifact {a['id']} Y={fp[:, 1]}"
        xs_center[a['id']] = float(fp[1, 0])

        bx = a['box']
        p = am.room_point(gate.spec_work, 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]), bundle['room_bounds'])
        assert p is not None and 1.2 <= float(p[2]) <= 2.5

    assert xs_center[7] < xs_center[6] < xs_center[5] < xs_center[8]


def test_pedestal_footprint_and_segment_distance():
    bundle = _load_tapo_bundle()
    gate = build_floor_pose_gate(bundle, (960, 540))
    assert gate is not None

    # Chọn điểm sàn (5.0, 5.0, z_floor) rồi chiếu ngược lên ảnh work 960x540
    spec_w = gate.spec_work
    K = np.asarray(spec_w['K'], float)
    R = np.asarray(spec_w['R_world_to_camera'], float)
    t = np.asarray(spec_w['t_world_to_camera'], float)
    fe = bundle.get('floor_elevation') or {}
    if fe.get('type') == 'piecewise_x' and fe.get('points'):
        pts = sorted(fe['points'], key=lambda p: p[0])
        z_floor = float(np.interp(5.0, [p[0] for p in pts], [p[1] for p in pts]))
    else:
        z_floor = 0.0
    cam_pt = R @ np.array([5.0, 5.0, z_floor]) + t
    uv = (K @ cam_pt)[:2] / cam_pt[2]
    # Tạo box giả lập bệ tượng có cạnh đáy gần uv (không có distortion để kiểm tra sai số nhỏ)
    ped_art = dict(id=99, box=[uv[0] - 15, uv[1] - 60, uv[0] + 15, uv[1]], pedestal=True)
    ped_mask = _mask_from_box(ped_art['box'])
    fp = gate.artifact_footprint(ped_art, ped_mask)
    assert fp is not None and len(fp) >= 1
    assert gate.point_to_footprint_dist_m(5.0, 5.0, fp) < 0.8

    # Kiểm tra công thức khoảng cách điểm -> đoạn thẳng
    seg = np.array([[2.0, 10.6], [4.0, 10.6]])
    assert abs(FloorPoseGate.point_to_footprint_dist_m(3.0, 8.6, seg) - 2.0) < 1e-6
    assert abs(FloorPoseGate.point_to_footprint_dist_m(1.0, 10.6, seg) - 1.0) < 1e-6
    assert abs(FloorPoseGate.point_to_footprint_dist_m(5.0, 9.6, seg) - np.hypot(1.0, 1.0)) < 1e-6


def _pkt(idx, tracks):
    return SimpleNamespace(idx=idx, tracks=tracks, n_pose=0, native=None)


def test_pose_gate_blocks_far_person_passes_close_person_on_tapo():
    bundle = _load_tapo_bundle()
    res = json.loads(JOB_RESULT_PATH.read_text(encoding='utf-8'))
    artifacts = res['artifacts']
    masks = {a['id']: _mask_from_box(a['box']) for a in artifacts}

    ctx, pose_calls = _make_mock_ctx(artifacts, masks, calibration=bundle)
    stage_map = {name: fn for name, fn, _ in ee._stage_fns(ctx)}
    pose_stage = stage_map['pose']

    # Frame 549 trong ccce811a5044:
    # - ID 1 đứng xa ở khu vực sàn thấp bên trái (gần Ex #7 trên ảnh 2D <= 1.5*h nhưng chân trên sàn cách tường > 4m)
    # - ID 6 đứng sát tường ngay dưới Ex #7 (box gần/trùm Ex #7)
    id1_far = {'id': 1, 'box': [178.0, 184.0, 240.0, 340.0]}
    id6_close = {'id': 6, 'box': [440.0, 90.0, 490.0, 210.0]}
    pkt = _pkt(549, [id1_far, id6_close])
    pose_stage(pkt)

    assert pose_calls == [[6]], f'Expected only close track #6 to run pose, got {pose_calls}'
    assert pkt.n_pose == 1
    assert ctx.pose_gate_2d_passed == 2
    assert ctx.pose_gate_floor_skipped == 1
    assert ctx.pose_gate_floor_failopen == 0


def test_pose_gate_per_exhibit_paired_and():
    bundle = _load_tapo_bundle()
    # 2 tranh xa nhau trên tường Y=10.6: Ex 1 ở trái (X~5.4m), Ex 2 ở phải (X~8.4m)
    res = json.loads(JOB_RESULT_PATH.read_text(encoding='utf-8'))
    art_left = next(a for a in res['artifacts'] if a['id'] == 7)
    far_right_box = [850.0, 80.0, 900.0, 120.0]

    # Tạo case tổng hợp: Ex 10 có box 2D sát người nhưng footprint sàn đặt xa (X=0.5, Y=0.5);
    # Ex 20 có footprint sàn sát người nhưng box 2D ở góc xa ảnh (x=850..900, cách rec > 360px > 1.5*h).
    masks = {
        10: _mask_from_box(art_left['box']),
        20: _mask_from_box(far_right_box),
    }
    artifacts = [
        dict(id=10, box=art_left['box'], pedestal=False),
        dict(id=20, box=far_right_box, pedestal=False),
    ]
    ctx, pose_calls = _make_mock_ctx(artifacts, masks, calibration=bundle)
    # Ghi đè footprint để test đúng logic ghép cặp: người đứng gần Ex 20 trên sàn, nhưng 2D chỉ gần Ex 10
    ctx.scenes[0]['floor_footprints'][10] = np.array([[0.5, 0.5], [1.0, 0.5]])
    ctx.scenes[0]['floor_footprints'][20] = np.array([[5.2, 10.6], [5.6, 10.6]])

    stage_map = {name: fn for name, fn, _ in ee._stage_fns(ctx)}
    # Người có bbox sát Ex 10 trên 2D và chân ở ngay dưới Ex 7 (X~5.4, Y~9.5) -> gần Ex 20 trên sàn nhưng xa Ex 10 trên sàn
    rec = {'id': 77, 'box': [440.0, 90.0, 490.0, 210.0]}
    pkt = _pkt(10, [rec])
    stage_map['pose'](pkt)

    assert pose_calls == [], 'Per-exhibit paired AND must block when 2D-near exhibit != floor-near exhibit'
    assert ctx.pose_gate_floor_skipped == 1


def test_pose_gate_fail_open_conditions():
    bundle = _load_tapo_bundle()
    res = json.loads(JOB_RESULT_PATH.read_text(encoding='utf-8'))
    artifacts = res['artifacts']
    masks = {a['id']: _mask_from_box(a['box']) for a in artifacts}
    far_rec = {'id': 1, 'box': [178.0, 184.0, 240.0, 340.0]}

    # 1. Không có calibration -> fail-open (2D gate cho qua)
    ctx1, calls1 = _make_mock_ctx(artifacts, masks, calibration=None)
    {n: fn for n, fn, _ in ee._stage_fns(ctx1)}['pose'](_pkt(0, [dict(far_rec)]))
    assert calls1 == [[1]]

    # 2. Tắt pose_gate_floor_enabled -> fail-open
    ctx2, calls2 = _make_mock_ctx(artifacts, masks, calibration=bundle, rt_overrides={'pose_gate_floor_enabled': False})
    {n: fn for n, fn, _ in ee._stage_fns(ctx2)}['pose'](_pkt(0, [dict(far_rec)]))
    assert calls2 == [[1]]

    # 3. Chân người chạm sát mép dưới ảnh (y2 >= 0.96 * 540 = 518.4) -> fail-open
    ctx3, calls3 = _make_mock_ctx(artifacts, masks, calibration=bundle)
    cut_foot = {'id': 2, 'box': [440.0, 300.0, 500.0, 525.0]}
    # Đặt box vừa chạm 2D gate (mở rộng ngưỡng 2D) nhưng y2 sát đáy ảnh
    ctx3.rt['pose_gate_norm_dist'] = 3.0
    {n: fn for n, fn, _ in ee._stage_fns(ctx3)}['pose'](_pkt(0, [cut_foot]))
    assert calls3 == [[2]] and ctx3.pose_gate_floor_failopen == 1

    # 4. Live edit mask (replace_scene_artifacts) cập nhật ngay floor_footprints mới
    ctx4, calls4 = _make_mock_ctx(artifacts, masks, calibration=bundle)
    # Thay bằng 1 mask mới đặt ở vùng không có footprint hợp lệ -> fail-open cho hiện vật mới
    new_art = [dict(id=50, box=[178.0, 184.0, 240.0, 340.0], pedestal=False)]
    new_mk = {50: _mask_from_box([180, 150, 230, 180])}
    ctx4.replace_scene_artifacts(new_art, new_mk, scene_idx=0)
    assert 50 in ctx4.scenes[0]['dist_by_aid']
    assert 50 in ctx4.scenes[0]['floor_footprints']
    # Xoá footprint của hiện vật 50 để test fail-open cho riêng hiện vật không chiếu được
    ctx4.scenes[0]['floor_footprints'][50] = None
    {n: fn for n, fn, _ in ee._stage_fns(ctx4)}['pose'](_pkt(0, [dict(far_rec)]))
    assert calls4 == [[1]]


def test_tuning_and_runner_overrides_propagation():
    schema_keys = {p['key'] for p in et.schema()['params']}
    assert 'pose_gate_floor_enabled' in schema_keys
    assert 'pose_gate_floor_m' in schema_keys

    # Tuning UI chỉnh pose_gate_floor_m = 2.7 và pose_gate_floor_enabled = False
    # -> không bị DEFAULT_SETTINGS đè mất trong overrides_from_settings
    s = dict(er.DEFAULT_SETTINGS, tuning={'pose_gate_floor_enabled': False, 'pose_gate_floor_m': 2.7})
    ov = er.overrides_from_settings(s)
    assert ov['rt']['pose_gate_floor_enabled'] is False
    assert abs(ov['rt']['pose_gate_floor_m'] - 2.7) < 1e-6

    # Runtime PIPE_OPTS chấp nhận cả 2 tham số
    from worker import runtime as wr

    parsed = wr._pipe_of({'pose_gate_floor_enabled': False, 'pose_gate_floor_m': 3.2})
    assert parsed == {'pose_gate_floor_enabled': False, 'pose_gate_floor_m': 3.2}


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for fn in tests:
        fn()
        print(f'PASS: {fn.__name__}')
    print(f'All {len(tests)} tests passed.')

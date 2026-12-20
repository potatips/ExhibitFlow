"""Unit tests for real-world ExhibitFlow fixes and YOLOX auto-labeling helpers."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

SCRIPTS_DIR = GPU_ROOT / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _painting_frame(h=180, w=320, has_painting=True):
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    if has_painting:
        img[40:100, 100:160] = (30, 60, 180)
        img[50:90, 110:150] = (20, 190, 220)
    return img


def test_missing_detector_removes_locks_and_restores_and_attributes_multiple():
    import exhibitflow_gpu.interaction as ei

    det = ei.MissingArtifactDetector(fps=10.0)
    mk = np.zeros((180, 320), dtype=bool)
    mk[40:100, 100:160] = True
    ref_img = _painting_frame(has_painting=True)
    det.reset_scene([{'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}], {0: mk}, ref_idx=0, ref_frame=ref_img)

    # 2 people near artifact at f=5
    recs_near = [
        {'id': 1, 'box': [70.0, 30.0, 115.0, 160.0]},
        {'id': 2, 'box': [145.0, 30.0, 195.0, 160.0]},
    ]
    det.step(5, recs_near, work=ref_img)

    # Painting disappears and people step aside
    empty_img = _painting_frame(has_painting=False)
    hits = []
    for fi in (10, 15, 20, 25):
        hits.extend(det.step(fi, [], work=empty_img))
    rem, res = det.consume_mask_updates()
    assert rem == [0]
    assert res == []
    assert {h['track_id'] for h in hits} == {1, 2}

    # Subsequent frames on empty wall must NOT fire duplicate suspect_missing
    hits_later = []
    for fi in (30, 35, 40, 45, 50, 70):
        hits_later.extend(det.step(fi, recs_near, work=empty_img))
    assert hits_later == []

    # Painting reappears -> mask auto-restores
    for fi in (75, 80, 85, 90):
        det.step(fi, [], work=ref_img)
    rem2, res2 = det.consume_mask_updates()
    assert rem2 == []
    assert res2 == [0]


def test_dynamic_mask_removal_missing_prompt_and_auto_promotion(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as ev

    mk0 = np.zeros((180, 320), dtype=bool)
    mk0[40:100, 100:160] = True
    mk1 = np.zeros((180, 320), dtype=bool)
    mk1[40:100, 220:270] = True

    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=200,
        cur_scene=0,
        last_frame=20,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={10: [{'id': 1, 'box': [90.0, 30.0, 130.0, 160.0]}]},
        artifact_by_id={0: {'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame(has_painting=True)),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, submit=lambda *a, **k: None),
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [{'id': 0}, {'id': 1}], 'masks': {0: mk0, 1: mk1},
                 'union': mk0 | mk1, 'dist': None}],
        _scene_mask_lock= __import__('threading').Lock(),
    )
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)

    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts(
        [{'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}, {'id': 1, 'box': [220.0, 40.0, 270.0, 100.0]}],
        {0: mk0, 1: mk1},
        ref_idx=0,
        ref_frame=_painting_frame(has_painting=True),
    )

    # Test MISSING_PROMPT_TEMPLATE preserved through adapt_task(short_json=True)
    g = {
        'name': 'seg_000_id1_ex0_f10-20',
        'task_id': 'exp/cam1/seg_000_id1_ex0_f10-20',
        'tid': 1,
        'artifact_ids': [0],
        'start': 10,
        'end': 20,
        'peak': 15,
        'window': [10, 20],
        'missing': True,
        'event_type': 'suspect_missing',
    }
    task = ei.prepare_task_for_vlm(ctx, g, async_export=False)
    assert task['missing'] is True
    assert 'MISSING/removed' in task['prompt']
    adapted = ev.adapt_task(task, {'n_images': 8, 'max_side': 512, 'short_json': True})
    assert 'MISSING/removed' in adapted['prompt']
    assert f"The {len(adapted['images'])} images" in adapted['prompt']

    # Deactivate artifact 0 -> removed from dist_maps and scene['union']
    assert inter.deactivate_artifact(0) is True
    assert 0 not in inter.dist_maps
    assert 1 in inter.dist_maps
    assert not ctx.scenes[0]['union'][40:100, 100:160].any()
    assert ctx.scenes[0]['union'][40:100, 220:270].any()

    # Auto-promotion: VLM says 'touching' on already-removed artifact 0 -> promoted to 'stealing'
    inter.tasks.append(g)
    rec = {'task_id': task['task_id'], 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.99}}
    dec, beh = inter.on_vlm_decision(task, rec, 'ANOMALY', 'touching')
    assert dec == 'ANOMALY' and beh == 'stealing'
    assert rec['label'] == 'stealing' and g['promoted_behavior'] == 'stealing'

    # Retroactive promotion when artifact disappears after touching
    g2 = {
        'name': 'seg_001_id2_ex1_f30-40',
        'task_id': 'exp/cam1/seg_001_id2_ex1_f30-40',
        'tid': 2,
        'artifact_ids': [1],
        'start': 30,
        'end': 40,
        'peak': 35,
        'window': [30, 40],
        'missing': False,
    }
    inter.tasks.append(g2)
    rec2 = {'task_id': g2['task_id'], 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.95}}
    ctx.vlm.results[g2['task_id']] = rec2
    inter.on_vlm_decision({'task_id': g2['task_id'], 'tid': 2, 'artifact_ids': [1]}, rec2, 'ANOMALY', 'touching')
    inter._promote_existing_to_stealing(1, frame_idx=60)
    assert g2['promoted_behavior'] == 'stealing'
    assert ctx.board.flagged[2]['behavior'] == 'stealing'
    assert es.CFG['max_tasks_per_video'] == 0


def test_per_track_consecutive_same_artifact_suppression_and_unlimited_tasks(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=200,
        cur_scene=0,
        last_frame=0,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={},
        artifact_by_id={1: {'id': 1, 'box': [50.0, 40.0, 90.0, 100.0]}, 2: {'id': 2, 'box': [150.0, 40.0, 190.0, 100.0]}},
        art=types.SimpleNamespace(contours={1: [], 2: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [], 'masks': {}}],
    )
    inter = ei.OnlineInteraction(ctx)

    def make_g(aid, start, missing=False):
        return {
            'tid': 1,
            'events': [],
            'artifact_ids': [aid],
            'start': start,
            'end': start + 10,
            'peak': start + 5,
            'window': [start, start + 10],
            'missing': missing,
        }

    # 1. Submit on aid=1 -> VLM returns ANOMALY touching
    g1 = make_g(1, 10)
    inter._submit(g1)
    assert len(submitted) == 1
    inter.on_vlm_decision(submitted[-1], {'parsed': {'confidence': 0.9}}, 'ANOMALY', 'touching')

    # 2. Repeat contact on aid=1 -> suppressed!
    g2 = make_g(1, 30)
    inter._submit(g2)
    assert len(submitted) == 1
    assert g2['vlm_status'] == 'suppressed_same_artifact'

    # 3. However, suspect_missing on aid=1 is NOT suppressed (unless already stealing)
    g2_miss = make_g(1, 40, missing=True)
    inter._submit(g2_miss)
    assert len(submitted) == 2

    # 4. Track moves to aid=2 -> allowed AND clears suppression on aid=1
    g3 = make_g(2, 60)
    inter._submit(g3)
    assert len(submitted) == 3

    # 5. Track returns to aid=1 -> allowed again!
    g4 = make_g(1, 80)
    inter._submit(g4)
    assert len(submitted) == 4


def test_alarm_board_active_keeps_highest_severity():
    import exhibitflow_gpu.engine as ee

    board = ee.AlarmBoard(persist=True)
    board.add({'tid': 1, 'behavior': 'stealing', 'shown_from': 10})
    board.add({'tid': 1, 'behavior': 'touching', 'shown_from': 20})
    active = board.active(25, hold_frames=40, persist=True)
    assert active[1]['behavior'] == 'stealing'


def test_auto_label_yolox_helpers(tmp_path: Path):
    al = pytest.importorskip('auto_label_yolox')

    # WBF consensus: 2 teachers agree -> auto_accepted; 1 teacher low conf -> review
    t_boxes = {
        'yolo11x': [[100, 50, 200, 300, 0.88], [300, 80, 360, 220, 0.50]],
        'rtdetr': [[102, 52, 198, 298, 0.82]],
    }
    acc, rev = al.wbf_merge_boxes(t_boxes, iou_thr=0.55, conf_low=0.25, conf_accept=0.70)
    assert len(acc) == 1 and acc[0]['n_teachers'] == 2
    assert len(rev) == 1 and rev[0]['reason'] == 'teacher_disagreement'

    # Temporal continuity filter keeps 2+ hit single-teacher dets, drops 1-frame flicker
    f_dets = [
        [{'box': [10, 10, 50, 100], 'conf': 0.8, 'n_teachers': 1}],
        [{'box': [12, 12, 52, 102], 'conf': 0.8, 'n_teachers': 1}, {'box': [200, 20, 240, 90], 'conf': 0.75, 'n_teachers': 1}],
        [],
    ]
    kept = al.temporal_continuity_filter(f_dets, min_hits=2)
    assert len(kept[0]) == 1 and len(kept[1]) == 1

    # Static artwork filter drops box inside painting with no motion
    ref = _painting_frame(has_painting=True)
    mk = np.zeros((180, 320), dtype=bool)
    mk[40:100, 100:160] = True
    filtered = al.filter_static_artwork_boxes(
        [{'box': [100, 40, 160, 100], 'conf': 0.8}],
        {0: mk},
        ref.copy(),
        ref,
    )
    assert filtered == []

    # Video-level split + COCO + YOLO txt export
    vids = [Path(f'v{i}.mp4') for i in range(5)]
    tr, va = al.split_videos_train_val(vids, val_ratio=0.2, seed=42)
    assert len(tr) == 4 and len(va) == 1 and set(tr).isdisjoint(set(va))

    coco = al.build_coco_dict([{'file_name': 'train/v0_f000000.jpg', 'width': 320, 'height': 180, 'boxes': acc}])
    assert coco['categories'] == [{'id': 1, 'name': 'pedestrian'}]
    assert len(coco['images']) == 1 and len(coco['annotations']) == 1
    al.write_yolo_txt(tmp_path / 'lbl.txt', acc, 320, 180)
    assert (tmp_path / 'lbl.txt').read_text().strip().startswith('0 ')


def test_single_artifact_per_task_never_merges_distinct_exhibits(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=200,
        cur_scene=0,
        last_frame=0,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={},
        artifact_by_id={1: {'id': 1, 'box': [50.0, 40.0, 90.0, 100.0]}, 2: {'id': 2, 'box': [150.0, 40.0, 190.0, 100.0]}},
        art=types.SimpleNamespace(contours={1: [], 2: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda *a, **k: None),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [], 'masks': {}}],
    )
    inter = ei.OnlineInteraction(ctx)
    e1 = {
        'track_id': 1, 'artifact_id': 1, 'start_frame': 10, 'end_frame': 25,
        'contact_frames': list(range(12, 25)), '_hands': {'left'}, 'min_norm_dist': 0.1, 'peak': 18, 'group': None,
    }
    e2 = {
        'track_id': 1, 'artifact_id': 2, 'start_frame': 12, 'end_frame': 26,
        'contact_frames': list(range(13, 26)), '_hands': {'right'}, 'min_norm_dist': 0.12, 'peak': 19, 'group': None,
    }
    inter._close(e1)
    inter._close(e2)
    assert len(inter.pending) == 2
    assert [g['artifact_ids'] for g in inter.pending] == [[1], [2]]

    st = {
        'active': True, 'start_frame': 40, 'last_frame': 60, 'near_count': 20,
        'min_norm_dist': 0.2, 'peak': 50, 'aid': 2, 'aids': {1, 2}, 'hands': {'left'}, 'last_emit': None,
    }
    import exhibitflow_gpu.settings as es
    old_p = dict(es.RT['periodic_vlm'])
    try:
        es.RT['periodic_vlm']['enabled'] = True
        assert inter._flush_near_streak(7, st, es.RT['periodic_vlm']) is True
        assert inter.pending[-1]['artifact_ids'] == [2]
    finally:
        es.RT['periodic_vlm'].update(old_p)


def test_two_person_same_artifact_both_reach_vlm_and_head_gate(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.settings as es

    assert es.CFG['state_contact_thr'] == 0.35
    assert es.CFG['self_touch_head_frac'] == 0.10

    # Back-turned visitor with hands raised to painting/head height must NOT be rejected by hand_at_own_head
    rec_back = {
        'box': [100.0, 100.0, 180.0, 300.0],
        'kp': [[0.0, 0.0]] * 5 + [[115.0, 150.0], [165.0, 150.0]] + [[0.0, 0.0]] * 10,
        'kc': [0.05] * 5 + [0.9, 0.9] + [0.0] * 10,
    }
    assert ei.hand_at_own_head(rec_back, (140.0, 110.0)) is False
    assert ei.contact_gate(rec_back, 'left', (140.0, 110.0), 0, {}) is None

    # When Person #1 steals aid=0, Person #2's short open event AND Person #3 nearby in near_hist both get flushed to VLM!
    submitted = []
    mk0 = np.zeros((180, 320), dtype=bool)
    mk0[40:100, 100:160] = True
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=200,
        cur_scene=0,
        last_frame=40,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={},
        artifact_by_id={0: {'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [{'id': 0}], 'masks': {0: mk0}, 'union': mk0, 'dist': None}],
        _scene_mask_lock=__import__('threading').Lock(),
    )
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)
    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts([{'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}], {0: mk0}, ref_idx=0, ref_frame=_painting_frame())

    # Person #1 task
    g1 = {'tid': 1, 'events': [], 'artifact_ids': [0], 'start': 10, 'end': 30, 'peak': 20, 'window': [5, 35], 'missing': False}
    inter._submit(g1)
    # Person #2 has short 3-frame open event (< event_min_frames) on aid=0
    inter.open_ev[(2, 0)] = {
        'track_id': 2, 'artifact_id': 0, 'start_frame': 37, 'end_frame': 40,
        'contact_frames': [38, 39, 40], '_hands': {'left'}, 'min_norm_dist': 0.15, 'peak': 39, 'group': None,
    }
    # Person #3 was near aid=0 in missing_detector.near_hist without an open event
    inter.missing_detector.near_hist[0].append((35, 0.25, 3))

    inter.on_vlm_decision(submitted[0], {'parsed': {'confidence': 0.99}}, 'ANOMALY', 'stealing')
    submitted_tids = {int(t['tid']) for t in submitted}
    assert submitted_tids == {1, 2, 3}
    assert 0 not in inter.dist_maps


def test_vlm_no_exhibit_text_reason_first_and_peak_6_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import cv2
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.vlm as ev

    # Verify reason-first short prompt and parse_response reading 'reason'
    s_tmpl = ev._short_template(missing=False)
    assert '"reason"' in s_tmpl and '"label"' in s_tmpl
    parsed = ev.parse_response('{"reason": "visitor pointing in mid-air", "label": "normal", "confidence": 0.9}')
    assert parsed['label'] == 'normal'
    assert parsed['evidence'] == 'visitor pointing in mid-air'

    # Verify render_crop does NOT draw 'EXHIBIT' text
    calls = []
    orig_put_label = ei.put_label
    monkeypatch.setattr(ei, 'put_label', lambda img, text, *a, **k: calls.append(text) or orig_put_label(img, text, *a, **k))
    ctx = types.SimpleNamespace(
        Sst=1.0,
        fps=15.0,
        tracks={10: [{'id': 3, 'box': [40.0, 30.0, 100.0, 150.0]}]},
        artifact_by_id={1: {'id': 1, 'box': [90.0, 40.0, 130.0, 90.0]}},
        art=types.SimpleNamespace(contours={1: [np.array([[90, 40], [130, 40], [130, 90], [90, 90]])]}),
    )
    g = {'tid': 3, 'artifact_ids': [1], 'window': [5, 15], 'crop': [0, 0, 320, 180], 'scale': 1.0}
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    ei.render_crop(img, 10, g, ctx, marked=True, before=False)
    assert not any('EXHIBIT' in c for c in calls)
    assert any('ID 3' in c for c in calls)

    # Verify _select_peak_samples concentrates 5 frames around peak (+ 1 BEFORE = 6 total)
    frames = {fi: img for fi in range(0, 60)}
    ctx_peak = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=15.0,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda f: frames.get(f)),
        tracks={},
        artifact_by_id={1: {'id': 1, 'box': [90.0, 40.0, 130.0, 90.0]}},
        art=types.SimpleNamespace(contours={1: []}),
        get_ref_frame=lambda _idx: (0, img),
    )
    g_peak = {
        'name': 'seg_000_id3_ex1_f15-40',
        'tid': 3,
        'artifact_ids': [1],
        'start': 15,
        'end': 40,
        'peak': 30,
        'window': [0, 59],
        'events': [{'contact_frames': list(range(22, 39))}],
    }
    task = ei.prepare_task_for_vlm(ctx_peak, g_peak, async_export=False)
    assert len(task['images']) == 6  # 1 BEFORE + 5 peak frames
    assert 30 in g_peak['samples']
    assert min(g_peak['samples']) >= 10 and max(g_peak['samples']) <= 50


def test_bytetrack_occlusion_freeze_and_reid_recovery():
    from exhibitflow_gpu.perception import ByteTrackDMALTC, _pairwise_max_iou, ensure_tracker_repo
    try:
        ensure_tracker_repo()
        from yolox.tracker.basetrack import TrackState
    except Exception:
        TrackState = SimpleNamespace(Tracked=1, Lost=2)
        sys.modules.setdefault('yolox', types.ModuleType('yolox'))
        sys.modules.setdefault('yolox.tracker', types.ModuleType('yolox.tracker'))
        bt = types.ModuleType('yolox.tracker.basetrack')
        bt.TrackState = TrackState
        sys.modules['yolox.tracker.basetrack'] = bt

    # Pairwise IoU check
    ious = _pairwise_max_iou([[0, 0, 100, 200], [10, 0, 110, 200], [300, 0, 380, 200]])
    assert ious[0] > 0.7 and ious[1] > 0.7 and ious[2] == 0.0

    f_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    f_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    f_mix = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32)

    class FakeTrack:
        def __init__(self, tid, tlbr, smooth, curr=None, start_frame=1, state=TrackState.Tracked):
            self.track_id = tid
            self._tlbr = np.array(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.smooth_feat = smooth
            self.curr_feat = curr
            self.features = [smooth] if smooth is not None else []
            self.start_frame = start_frame
            self.frame_id = start_frame
            self.state = state
            self.is_activated = True
            self.score = 0.9
            self.tracklet_len = 5
            self.mean = None
            self.covariance = None

        @property
        def tlbr(self):
            return self._tlbr

        @staticmethod
        def tlwh_to_xyah(tlwh):
            return tlwh

    # Case 1: Overlapping tracks -> smooth_feat frozen to pre-frame clean embedding
    t1 = FakeTrack(1, [0, 0, 80, 200], f_a.copy(), start_frame=1)
    t2 = FakeTrack(2, [20, 0, 100, 200], f_b.copy(), start_frame=1)

    # Case 2: Lost track 7 reappears shifted (IoU=0) as new track 99 with matching ReID -> recovers ID 7
    lt7 = FakeTrack(7, [50, 0, 130, 200], f_a.copy(), start_frame=1, state=TrackState.Lost)
    nt99 = FakeTrack(99, [260, 0, 340, 200], f_a.copy(), curr=f_a.copy(), start_frame=10, state=TrackState.Tracked)

    class FakeKF:
        @staticmethod
        def initiate(xyah):
            return np.zeros(8), np.eye(8)

    class FakeTracker:
        def __init__(self):
            self.with_reid = True
            self.frame_id = 10
            self.kalman_filter = FakeKF()
            self.tracked_stracks = [t1, t2]
            self.lost_stracks = [lt7]

        def update(self, output_results, img_info, img_size, frame=None):
            # Simulate ByteTrack corrupting overlapping smooth_feat and spawning nt99
            t1.smooth_feat = f_mix.copy()
            t1.features.append(f_mix.copy())
            self.tracked_stracks = [t1, t2, nt99]
            return [t1, t2, nt99]

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj.reid_occ_iou_thr = 0.30
    obj.reid_recover_thresh = 0.35
    obj.reid_recover_margin = 0.06
    obj._wrap_occlusion_reid()

    online = obj.tracker.update(np.empty((0, 5)), (540, 960), (540, 960))
    assert np.allclose(t1.smooth_feat, f_a)
    assert len(t1.features) == 1
    online_ids = [t.track_id for t in online]
    assert 7 in online_ids and 99 not in online_ids
    assert lt7 not in obj.tracker.lost_stracks


def test_group1_and_group2_vlm_latency_optimizations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import base64
    from PIL import Image
    import exhibitflow_gpu.common as ec
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as ev

    # 1. crop_intersects_mask_regions skips inpaint when crop doesn't touch bottom-right watermark
    assert ec.crop_intersects_mask_regions([0, 0, 500, 400], 1280, 720) is False
    assert ec.crop_intersects_mask_regions([900, 600, 1280, 720], 1280, 720) is True

    # 2. Raw JPEG passthrough encodes identical bytes without PIL re-encode
    jpg_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (120, 80), (40, 80, 120)).save(jpg_path, format='JPEG', quality=90)
    raw = jpg_path.read_bytes()
    assert ev._jpeg_size(raw) == (120, 80)
    b64 = ev._encode_image_b64(jpg_path, max_pixels=589824, raw_passthrough=True)
    assert base64.b64decode(b64) == raw

    # 3. parse_response handles early-stopped JSON (missing closing quote/brace)
    p1 = ev.parse_response('{"reason": "pointing in air", "label": "normal')
    assert p1['label'] == 'normal' and p1['evidence'] == 'pointing in air'
    p2 = ev.parse_response('{"reason": "hand on frame", "label": "touching"')
    assert p2['label'] == 'touching' and p2['evidence'] == 'hand on frame'

    # 4. hoist_static_prompt moves static rules into system while keeping required phrases in prompt
    task_contact = {
        'tid': 2,
        'images': [str(jpg_path)],
        'times': [0.5],
        'has_before': False,
        'missing': False,
        'prompt': es.PROMPT_TEMPLATE.format(n=1, dt=0.3, tid=2),
        'system': es.SYSTEM_PROMPT,
    }
    ad_c = ev.adapt_task(task_contact, {'n_images': 5, 'max_side': 512, 'short_json': True, 'hoist_static_prompt': True})
    assert 'Important rules:' in ad_c['system']
    assert 'Important rules:' not in ad_c['prompt']
    assert 'The 1 images' in ad_c['prompt']

    task_miss = {
        'tid': 2,
        'images': [str(jpg_path), str(jpg_path)],
        'times': [None, 0.5],
        'has_before': True,
        'missing': True,
        'prompt': es.MISSING_PROMPT_TEMPLATE.format(n=2, dt=0.3, tid=2, before_note=es.BEFORE_NOTE),
        'system': es.SYSTEM_PROMPT,
    }
    ad_m = ev.adapt_task(task_miss, {'n_images': 5, 'max_side': 512, 'short_json': True, 'hoist_static_prompt': True})
    assert 'Classify ONLY' in ad_m['system']
    assert 'MISSING/removed' in ad_m['prompt']

    # 5. assistant_prefill='missing_only' + early_stop_label + measure_gpu_mem='once'
    seen_reqs = []
    vlm = object.__new__(ev.LlamaCppVLM)
    vlm.server_url = 'http://127.0.0.1:8089'
    vlm.cache_prompt = True
    vlm.raw_jpeg_passthrough = True
    vlm.measure_gpu_mem = 'once'
    vlm.early_stop_label = True
    vlm.stop_brace = True
    vlm.assistant_prefill = 'missing_only'
    vlm.hoist_static_prompt = True
    vlm._prefill_supported = True
    vlm._cached_gpu_mem_gb = None
    vlm._gpu_mem_measured = False
    vlm._http_conn = None
    vlm._http_lock = __import__('threading').Lock()
    vlm.max_new_tokens = 96
    vlm.max_pixels = 589824
    vlm.gpus = ['0']

    smi_calls = {'n': 0}
    monkeypatch.setattr(ev.subprocess, 'run', lambda *a, **k: smi_calls.__setitem__('n', smi_calls['n'] + 1) or SimpleNamespace(stdout='4096\n'))

    def fake_post(path, body, timeout=900):
        req = __import__('json').loads(body.decode())
        seen_reqs.append(req)
        if req['messages'][-1]['role'] == 'assistant':
            return {'choices': [{'message': {'content': 'stealing'}}], 'usage': {'prompt_tokens': 50, 'completion_tokens': 2}, 'timings': {}}
        return {'choices': [{'message': {'content': '{"reason": "clear contact", "label": "touching'}}], 'usage': {'prompt_tokens': 80, 'completion_tokens': 12}, 'timings': {}}

    monkeypatch.setattr(vlm, '_post_json', fake_post)
    txt_c, _, _ = vlm.infer(ad_c)
    assert seen_reqs[0]['messages'][-1]['role'] == 'user'
    assert '", "confidence"' in seen_reqs[0]['stop']
    assert ev.parse_response(txt_c)['label'] == 'touching'

    txt_m, _, _ = vlm.infer(ad_m)
    assert seen_reqs[1]['messages'][-1] == {'role': 'assistant', 'content': '{"label": "'}
    assert seen_reqs[1]['max_tokens'] == 6
    assert ev.parse_response(txt_m)['label'] == 'stealing'
    assert smi_calls['n'] == 1


def test_missing_detector_pose_tight_mask_avoids_bbox_corner_occlusion():
    import exhibitflow_gpu.interaction as ei

    sh, sw = 90, 160
    sx, sy = 160 / 960.0, 90 / 540.0
    # Painting at small coords (16, 15) -> (28, 30) (work coords: x=96..168, y=90..180)
    mk_art = np.zeros((sh, sw), dtype=bool)
    mk_art[15:30, 16:28] = True

    # Person bbox covers x=90..360, y=60..480 (so bbox top-left corner overlaps painting!),
    # while actual pose skeleton stands to the right (x=240..330)
    kp = np.zeros((17, 2), dtype=np.float32)
    kc = np.full(17, 0.9, dtype=np.float32)
    kp[0] = [285, 95]
    kp[5], kp[6] = [265, 145], [305, 145]
    kp[7], kp[8] = [260, 210], [310, 210]
    kp[9], kp[10] = [260, 260], [310, 260]
    kp[11], kp[12] = [270, 275], [300, 275]
    kp[13], kp[14] = [270, 365], [300, 365]
    kp[15], kp[16] = [270, 455], [300, 455]

    pm_pose = ei.MissingArtifactDetector._person_mask_small(
        [{'id': 1, 'box': [90.0, 60.0, 360.0, 480.0], 'kp': kp, 'kc': kc}],
        sh, sw, sx, sy,
    )
    occ_pose = float((mk_art & pm_pose).sum()) / float(mk_art.sum())
    assert occ_pose == 0.0

    # When pose torso directly overlaps painting -> occ > 0.25
    kp_overlap = kp.copy()
    kp_overlap[:, 0] -= 155.0
    pm_overlap = ei.MissingArtifactDetector._person_mask_small(
        [{'id': 1, 'box': [90.0, 60.0, 360.0, 480.0], 'kp': kp_overlap, 'kc': kc}],
        sh, sw, sx, sy,
    )
    occ_overlap = float((mk_art & pm_overlap).sum()) / float(mk_art.sum())
    assert occ_overlap > 0.25

    # Missing pose -> falls back to full bbox rectangle
    pm_nopose = ei.MissingArtifactDetector._person_mask_small(
        [{'id': 1, 'box': [90.0, 60.0, 360.0, 480.0], 'kp': None, 'kc': None}],
        sh, sw, sx, sy,
    )
    assert float((mk_art & pm_nopose).sum()) / float(mk_art.sum()) == 1.0


def test_stealing_promotion_suppressed_repeat_and_bystander_filter(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=1000,
        cur_scene=0,
        last_frame=600,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={},
        artifact_by_id={
            8: {'id': 8, 'box': [100.0, 40.0, 140.0, 90.0]},
            3: {'id': 3, 'box': [220.0, 40.0, 260.0, 90.0]},
        },
        art=types.SimpleNamespace(contours={8: [], 3: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [], 'masks': {}}],
    )
    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts(
        [
            {'id': 8, 'box': [100.0, 40.0, 140.0, 90.0]},
            {'id': 3, 'box': [220.0, 40.0, 260.0, 90.0]},
        ],
        {8: np.ones((180, 320), bool), 3: np.ones((180, 320), bool)},
        ref_idx=0,
        ref_frame=_painting_frame(),
    )

    # 1. Suppressed repeat-toucher (ID 13) whose first task ended >15s ago (frame 200 vs 600),
    #    but whose _track_contact_aids shows ongoing contact at frame 580 -> still promotes to stealing!
    g13 = {
        'name': 'seg_000_id13_ex8_f180-200',
        'task_id': 'exp/cam1/seg_000_id13_ex8_f180-200',
        'tid': 13,
        'artifact_ids': [8],
        'start': 180,
        'end': 200,
        'peak': 190,
        'window': [170, 215],
        'missing': False,
        'vlm_decision': 'ANOMALY',
        'vlm_behavior': 'touching',
        'vlm_conf': 0.9,
    }
    inter.tasks.append(g13)
    inter._track_contact_aids[(13, 8)] = 580
    inter._track_contact_aids[(10, 3)] = 590  # Bystander ID 10 is interacting with ex3

    inter._promote_existing_to_stealing(8, frame_idx=600)
    assert g13['promoted_behavior'] == 'stealing'
    assert 8 in inter._track_stealing_aids[13]
    assert ctx.board.flagged[13]['behavior'] == 'stealing'

    # 2. Bystander ID 10 (interacting with ex3, far from ex8) is filtered out when missing_detector emits for ex8
    inter.missing_detector.step = lambda *_a, **_k: [
        {'track_id': 13, 'artifact_id': 8, 'start_frame': 590, 'end_frame': 600, 'peak_frame': 598, 'min_norm_dist': 0.2, 'score': 0.6, 'carry': False},
        {'track_id': 10, 'artifact_id': 8, 'start_frame': 590, 'end_frame': 600, 'peak_frame': 598, 'min_norm_dist': 0.9, 'score': 0.6, 'carry': False},
    ]
    inter.missing_detector.consume_mask_updates = lambda: ([], [])
    inter._update_missing_detect(600, [], work=_painting_frame())
    assert [(h['tid'], h['artifact_ids']) for h in inter.pending] == [(13, [8])]

    # 3. Even if a bystander missing task for ID 10 on ex8 reaches on_vlm_decision as 'touching', it is downgraded to 'normal'
    g10_miss = {'task_id': 'exp/cam1/seg_miss_id10_ex8', 'tid': 10, 'artifact_ids': [8], 'missing': True}
    inter.tasks.append(g10_miss)
    rec10 = {'task_id': g10_miss['task_id'], 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.8}}
    dec, beh = inter.on_vlm_decision({'task_id': g10_miss['task_id'], 'tid': 10, 'artifact_ids': [8], 'missing': True}, rec10, 'ANOMALY', 'touching')
    assert dec == 'NORMAL' and beh == 'normal' and rec10['label'] == 'normal'


def test_peak_samples_and_small_exhibit_upper_body_crop(tmp_path: Path):
    import exhibitflow_gpu.interaction as ei

    # 1. _select_peak_samples places >= 4/5 frames at/inside [c0, f_post]
    store_frames = {fi: _painting_frame() for fi in range(0, 60)}
    tracks = {
        fi: [{'id': 1, 'box': [600.0, 200.0, 740.0, 620.0]}]
        for fi in range(0, 60)
    }
    ctx = types.SimpleNamespace(
        Sst=1.0,
        fps=15.0,
        store=types.SimpleNamespace(size=(1280, 720), oldest=lambda: 0, get=lambda f: store_frames.get(f)),
        tracks=tracks,
        artifact_by_id={
            13: {'id': 13, 'box': [520.0, 210.0, 540.0, 250.0]},   # small wall painting
            99: {'id': 99, 'box': [500.0, 520.0, 550.0, 590.0]},   # low floor/pedestal exhibit
        },
    )
    g = {
        'tid': 1,
        'artifact_ids': [13],
        'start': 10,
        'end': 40,
        'peak': 32,
        'window': [5, 50],
        'events': [{'contact_frames': [26, 28, 30, 32, 34, 36]}],
        'missing': False,
    }
    samples = ei._select_peak_samples(ctx, g, 5, 50, n_seq=5)
    assert len(samples) == 5
    assert sum(1 for f in samples if f >= 26) >= 4

    # 2. plan_crop zooms into upper body when small exhibit (<2.5% of full crop) for both normal and missing tasks
    g['samples'] = samples
    crop_zoom, _ = ei.plan_crop(g, ctx)
    g_miss = dict(g, missing=True)
    crop_miss, _ = ei.plan_crop(g_miss, ctx)
    assert crop_zoom == crop_miss
    assert crop_zoom[3] < 704

    # Floor/pedestal exhibit below upper-body cutoff is NOT clipped
    g_floor = dict(g, artifact_ids=[99], missing=False)
    crop_floor, _ = ei.plan_crop(g_floor, ctx)
    crop_floor_miss, _ = ei.plan_crop(dict(g_floor, missing=True), ctx)
    assert crop_floor == crop_floor_miss


def test_tracker_hard_reid_hsv_veto_step2_and_step3():
    from yolox.tracker.basetrack import TrackState
    import exhibitflow_gpu.perception as ep
    from exhibitflow_gpu.perception import ByteTrackDMALTC

    def _unit(idx, dim=16):
        v = np.zeros(dim, dtype=np.float32)
        v[idx] = 1.0
        return v

    f_a = _unit(0)
    f_b = _unit(1)

    class FakeTrack:
        def __init__(self, tid, tlbr, smooth_feat, state=TrackState.Tracked, tlen=10):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.smooth_feat = smooth_feat
            self.features = [smooth_feat]
            self.state = state
            self.tracklet_len = tlen
            self.is_activated = True
            self.start_frame = 1
            self.frame_id = 10
            self.score = 0.9

    class FakeDet:
        def __init__(self, tlbr, curr_feat, score=0.9):
            self.track_id = 0
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.curr_feat = curr_feat
            self.score = score

    class FakeTracker:
        def __init__(self):
            self.with_reid = True
            self.frame_id = 10
            self.args = types.SimpleNamespace(track_thresh=0.5)
            self.tracked_stracks = []
            self.lost_stracks = []
            self.step3_dists = None

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, output_results, img_info, img_size, frame=None):
            import yolox.tracker.byte_tracker as bt_mod
            t_good = FakeTrack(1, [10, 10, 60, 160], f_a)
            d_bad_low = FakeDet([10, 10, 60, 160], f_b, score=0.25)
            d_good_low = FakeDet([10, 10, 60, 160], f_a, score=0.25)
            self.step3_dists = bt_mod.matching.iou_distance([t_good], [d_bad_low, d_good_low])
            return [t_good]

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj._crop_scale = 1.0
    obj.reid_occ_iou_thr = 0.30
    obj.reid_recover_thresh = 0.35
    obj.reid_recover_margin = 0.06
    obj.reid_hard_veto = 0.50
    obj.reid_occ_veto = 0.42
    obj.reid_step3_veto = 0.42
    obj.reid_hsv_weight = 0.25
    obj._wrap_occlusion_reid()

    # Step 2 _fuse_reid: high IoU (dist=0.05) with wrong appearance -> vetoed to 1.0; matching -> kept 0.05
    t1 = FakeTrack(1, [10, 10, 60, 160], f_a)
    d_bad = FakeDet([10, 10, 60, 160], f_b, score=0.9)
    d_good = FakeDet([10, 10, 60, 160], f_a, score=0.9)
    fused = obj.tracker._fuse_reid(np.array([[0.05, 0.05]], dtype=np.float32), [t1], [d_bad, d_good])
    assert fused[0, 0] == 1.0
    assert abs(fused[0, 1] - 0.05) < 1e-5

    # Step 3 low-score iou_distance: wrong appearance -> vetoed to 1.0; matching -> kept < 0.1
    obj.tracker.update(np.empty((0, 5)), (540, 960), (540, 960), frame=None)
    assert obj.tracker.step3_dists[0, 0] == 1.0
    assert obj.tracker.step3_dists[0, 1] < 0.1


def test_suppress_nested_partial_dets():
    from exhibitflow_gpu.perception import _suppress_nested_partial_dets

    # Full-body box + nested upper-body sub-box (same X-span, aligned top edge) -> sub-box suppressed
    dets = np.array([
        [100.0, 120.0, 180.0, 411.0, 0.73],
        [101.0, 121.0, 179.0, 286.0, 0.57],
    ], dtype=np.float32)
    kept = _suppress_nested_partial_dets(dets)
    assert len(kept) == 1 and abs(kept[0, 3] - 411.0) < 1e-4

    # Distinct overlapping people (different X-span and different head y1) -> both preserved
    dets_two = np.array([
        [100.0, 100.0, 220.0, 450.0, 0.90],
        [140.0, 180.0, 210.0, 390.0, 0.75],
    ], dtype=np.float32)
    assert len(_suppress_nested_partial_dets(dets_two)) == 2

    # High-confidence inner box inside weak outer box -> both preserved
    dets_weak_outer = np.array([
        [100.0, 120.0, 180.0, 411.0, 0.35],
        [101.0, 121.0, 179.0, 286.0, 0.85],
    ], dtype=np.float32)
    assert len(_suppress_nested_partial_dets(dets_weak_outer)) == 2


def test_lost_track_velocity_and_ltc_damping():
    from yolox.tracker.basetrack import TrackState
    from exhibitflow_gpu.perception import ByteTrackDMALTC

    class FakeTrack:
        def __init__(self, tid, tlbr, mean, state=TrackState.Lost, miss=5):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.mean = np.asarray(mean, dtype=np.float64)
            self.state = state
            self.missing_count = miss
            self.smooth_feat = None
            self.features = []
            self._ef_hsv_feat = None
            self.frame_id = 10
            self.start_frame = 1

    class FakeMotionPredictor:
        def refine(self, stracks, means, covariances):
            out = means.copy()
            out[:, :4] += 10.0
            return out, covariances

    class FakeTracker:
        def __init__(self, lt):
            self.with_reid = True
            self.frame_id = 10
            self.args = types.SimpleNamespace(track_thresh=0.5)
            self.tracked_stracks = []
            self.lost_stracks = [lt]
            self.motion_predictor = FakeMotionPredictor()

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, output_results, img_info, img_size, frame=None):
            self.frame_id += 1
            return []

    lt = FakeTrack(7, [100, 120, 160, 240], [130.0, 180.0, 0.5, 120.0, 2.0, -16.0, 0.01, -5.0],
                   state=TrackState.Lost, miss=5)
    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker(lt)
    obj._crop_scale = 1.0
    obj.lost_vx_decay = 0.80
    obj.lost_vy_decay = 0.40
    obj._wrap_occlusion_reid()

    obj.tracker.update(np.empty((0, 5)), (540, 960), (540, 960), frame=None)
    assert abs(lt.mean[4] - 1.6) < 1e-6
    assert abs(lt.mean[5] - (-6.4)) < 1e-6
    assert lt.mean[6] == 0.0 and lt.mean[7] == 0.0

    # LTC residual is zeroed for lost tracks with missing_count >= 4, and kept for Tracked
    tr_ok = FakeTrack(8, [10, 10, 50, 110], [30.0, 60.0, 0.4, 100.0, 0.0, 0.0, 0.0, 0.0],
                      state=TrackState.Tracked, miss=0)
    means = np.stack([lt.mean[:8], tr_ok.mean[:8]])
    covs = np.zeros((2, 8, 8), dtype=np.float64)
    out_m, _ = obj.tracker.motion_predictor.refine([lt, tr_ok], means, covs)
    assert np.allclose(out_m[0, :4], means[0, :4])
    assert np.allclose(out_m[1, :4], means[1, :4] + 10.0)


def test_partial_crop_height_collapse_protection():
    from yolox.tracker.basetrack import TrackState
    from exhibitflow_gpu.perception import ByteTrackDMALTC

    class FakeTrack:
        def __init__(self, tid, tlbr, mean, ref_h, state=TrackState.Tracked):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.mean = np.asarray(mean, dtype=np.float64)
            self._ef_ref_h = ref_h
            self.state = state
            self.smooth_feat = None
            self.features = []
            self._ef_hsv_feat = None
            self.motion_history = [self.mean.tolist() + [1.0, 0.0, 0.0, 0.9]]
            self.frame_id = 10
            self.start_frame = 1

    class FakeTracker:
        def __init__(self, tracks, next_state_fn):
            self.with_reid = True
            self.frame_id = 10
            self.args = types.SimpleNamespace(track_thresh=0.5)
            self.tracked_stracks = list(tracks)
            self.lost_stracks = []
            self._next_state_fn = next_state_fn

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, output_results, img_info, img_size, frame=None):
            self.frame_id += 1
            self._next_state_fn(self.frame_id)
            return self.tracked_stracks

    # 1. Bottom-truncated head crop during occlusion -> height preserved, vy=0, vh=0
    t_occ = FakeTrack(7, [100, 120, 200, 520], [150.0, 320.0, 0.25, 400.0, 1.0, 0.0, 0.0, 0.0], ref_h=400.0)
    t_other = FakeTrack(9, [110, 130, 230, 550], [170.0, 340.0, 0.28, 420.0, 0.0, 0.0, 0.0, 0.0], ref_h=420.0)

    def collapse_step(fid):
        t_occ.frame_id = fid
        t_occ.tlbr = np.array([102.0, 122.0, 182.0, 282.0], dtype=np.float32)
        t_occ.mean = np.array([142.0, 202.0, 0.50, 160.0, -1.0, -15.0, 0.02, -25.0], dtype=np.float64)
        t_occ.motion_history[-1][:8] = t_occ.mean[:8]

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker([t_occ, t_other], collapse_step)
    obj._crop_scale = 1.0
    obj.partial_crop_protect = True
    obj._wrap_occlusion_reid()
    obj.tracker.update(np.empty((0, 5)), (540, 960), (540, 960), frame=None)
    assert t_occ.mean[3] >= 380.0
    assert t_occ.mean[5] == 0.0 and t_occ.mean[7] == 0.0

    # 2. Crouching person (y1 drops, y2 stays fixed) -> NOT altered
    t_crouch = FakeTrack(8, [100, 120, 200, 520], [150.0, 320.0, 0.25, 400.0, 0.0, 0.0, 0.0, 0.0], ref_h=400.0)
    t_far = FakeTrack(10, [110, 130, 230, 550], [170.0, 340.0, 0.28, 420.0, 0.0, 0.0, 0.0, 0.0], ref_h=420.0)

    def crouch_step(fid):
        t_crouch.frame_id = fid
        t_crouch.tlbr = np.array([100.0, 300.0, 200.0, 520.0], dtype=np.float32)
        t_crouch.mean = np.array([150.0, 410.0, 0.45, 220.0, 0.0, 12.0, 0.0, -10.0], dtype=np.float64)

    obj2 = object.__new__(ByteTrackDMALTC)
    obj2.tracker = FakeTracker([t_crouch, t_far], crouch_step)
    obj2._crop_scale = 1.0
    obj2.partial_crop_protect = True
    obj2._wrap_occlusion_reid()
    obj2.tracker.update(np.empty((0, 5)), (540, 960), (540, 960), frame=None)
    assert abs(t_crouch.mean[3] - 220.0) < 1e-6


def test_occlusion_aware_veto_skips_contaminated_hsv():
    from yolox.tracker.basetrack import TrackState
    from exhibitflow_gpu.perception import ByteTrackDMALTC

    f_a = np.zeros(16, dtype=np.float32)
    f_a[0] = 1.0
    # Slight OSNet drift under occlusion: cosine dist = 0.46 (> occ_veto 0.42, < occ_crop_veto 0.55)
    f_occ = np.zeros(16, dtype=np.float32)
    f_occ[0] = 0.54
    f_occ[1] = float(np.sqrt(max(0.0, 1.0 - 0.54 * 0.54)))

    class FakeTrack:
        def __init__(self, tid, tlbr, smooth_feat, hsv):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.smooth_feat = smooth_feat
            self._ef_hsv_feat = hsv
            self.features = [smooth_feat]
            self.state = TrackState.Tracked
            self.tracklet_len = 10

    class FakeDet:
        def __init__(self, tlbr, curr_feat):
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.curr_feat = curr_feat

    class FakeTracker:
        with_reid = True
        frame_id = 10
        args = types.SimpleNamespace(track_thresh=0.5)
        tracked_stracks = []
        lost_stracks = []

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, *a, **k):
            return []

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj._crop_scale = 1.0
    obj.reid_occ_iou_thr = 0.30
    obj.reid_occ_ioa_thr = 0.45
    obj.reid_hard_veto = 0.50
    obj.reid_occ_veto = 0.42
    obj.reid_occ_crop_veto = 0.55
    obj.reid_step3_veto = 0.42
    obj.reid_hsv_weight = 0.25
    obj._wrap_occlusion_reid()

    # Build a synthetic frame where foreground box is bright blue and background box is black,
    # except background box is mostly covered by foreground box -> contaminated HSV!
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[20:180, 40:140] = (220, 40, 40)

    # Track 7 (black clothes HSV) vs occluded detection d_small (inside d_large) with IoU >= 0.45
    t7_hsv = np.zeros(16 * 6 * 4, dtype=np.float32)
    t7_hsv[0] = 1.0
    t7 = FakeTrack(7, [50, 30, 100, 120], f_a, t7_hsv)
    d_large = FakeDet([40, 20, 140, 180], f_a)
    d_small = FakeDet([50, 30, 100, 120], f_occ)

    fused = obj.tracker._fuse_reid(
        np.array([[0.90, 0.10]], dtype=np.float32),
        [t7],
        [d_large, d_small],
    )
    # Without active frame, d_small uses OSNet-only (0.46 <= occ_crop_veto 0.55) -> NOT vetoed (0.10)
    assert abs(fused[0, 1] - 0.10) < 1e-5


def test_two_way_stealing_verification_and_pending_mask_restore(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    ref_img = _painting_frame(has_painting=True)
    mk = np.zeros((180, 320), dtype=bool)
    mk[40:100, 100:160] = True
    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=200,
        cur_scene=0,
        last_frame=40,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: ref_img),
        tracks={25: []},
        artifact_by_id={0: {'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, ref_img),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, is_null=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [{'id': 0}], 'masks': {0: mk}, 'union': mk.copy(), 'dist': None}],
        _scene_mask_lock=__import__('threading').Lock(),
    )
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)
    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts([{'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}], {0: mk}, ref_idx=0, ref_frame=ref_img)

    # 1. MissingArtifactDetector emits suspect_missing, VLM has pending task -> mask stays active until VLM confirms
    inter.missing_detector.step = lambda *_a, **_k: [
        {'track_id': 1, 'artifact_id': 0, 'start_frame': 20, 'end_frame': 30, 'peak_frame': 25, 'min_norm_dist': 0.2, 'score': 0.6, 'carry': False}
    ]
    inter.missing_detector.consume_mask_updates = lambda: ([0], [])
    inter._update_missing_detect(30, [], work=ref_img)
    assert 0 in inter.active_aids
    inter._emit_ready(40, final=True)
    assert len(submitted) == 1
    assert 0 in inter.active_aids

    # VLM returns NORMAL -> mask is restored and stays active
    dec, beh = inter.on_vlm_decision(submitted[0], {'parsed': {'label': 'normal'}}, 'NORMAL', 'normal')
    assert dec == 'NORMAL' and beh == 'normal'
    assert 0 in inter.active_aids and 0 not in inter.removed_aids

    # 2. Contradictory reason ("not touching blue-outlined exhibit") downgrades ANOMALY -> NORMAL
    g_contra = {'task_id': 'exp/cam1/seg_contra', 'tid': 1, 'artifact_ids': [0], 'start': 10, 'end': 20, 'window': [10, 25], 'samples': [25]}
    inter.tasks.append(g_contra)
    rec_c = {'task_id': g_contra['task_id'], 'label': 'stealing', 'parsed': {'label': 'stealing', 'reason': 'Hand lifts paper, not touching blue-outlined exhibit.'}}
    dec_c, beh_c = inter.on_vlm_decision({'task_id': g_contra['task_id'], 'tid': 1, 'artifact_ids': [0], 'missing': False}, rec_c, 'ANOMALY', 'stealing')
    assert dec_c == 'NORMAL' and beh_c == 'normal'

    # 3. Non-missing VLM "stealing" when painting is still intact on wall -> downgraded to touching (mask stays active)
    g_intact = {'task_id': 'exp/cam1/seg_intact', 'tid': 1, 'artifact_ids': [0], 'start': 10, 'end': 20, 'window': [10, 25], 'samples': [25]}
    inter.tasks.append(g_intact)
    rec_i = {'task_id': g_intact['task_id'], 'label': 'stealing', 'parsed': {'label': 'stealing', 'reason': 'Hand reaches wall.'}}
    dec_i, beh_i = inter.on_vlm_decision({'task_id': g_intact['task_id'], 'tid': 1, 'artifact_ids': [0], 'missing': False}, rec_i, 'ANOMALY', 'stealing')
    assert dec_i == 'ANOMALY' and beh_i == 'touching'
    assert 0 in inter.active_aids


def test_repeat_suppression_cooldown_allows_return_to_steal(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=500,
        cur_scene=0,
        last_frame=0,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={},
        artifact_by_id={6: {'id': 6, 'box': [50.0, 40.0, 90.0, 100.0]}},
        art=types.SimpleNamespace(contours={6: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [], 'masks': {}}],
    )
    inter = ei.OnlineInteraction(ctx)
    g1 = {'tid': 15, 'events': [], 'artifact_ids': [6], 'start': 10, 'end': 20, 'peak': 15, 'window': [10, 20]}
    inter._submit(g1)
    assert len(submitted) == 1
    inter.on_vlm_decision(submitted[-1], {'parsed': {'confidence': 0.9}}, 'ANOMALY', 'touching')

    # Within 8.0s (80 frames at 10fps) -> suppressed
    g2 = {'tid': 15, 'events': [], 'artifact_ids': [6], 'start': 50, 'end': 60, 'peak': 55, 'window': [50, 60]}
    inter._submit(g2)
    assert len(submitted) == 1 and g2['vlm_status'] == 'suppressed_same_artifact'

    # After 8.0s cooldown (110 - 20 = 90 frames >= 80) -> allowed again!
    g3 = {'tid': 15, 'events': [], 'artifact_ids': [6], 'start': 110, 'end': 120, 'peak': 115, 'window': [110, 120]}
    inter._submit(g3)
    assert len(submitted) == 2


def test_body_part_hsv_and_tighter_multi_track_occlusion_veto():
    from yolox.tracker.basetrack import TrackState
    from exhibitflow_gpu.perception import ByteTrackDMALTC, body_part_hsv_histograms, cosine_similarity

    # 1. Same black shirt, different pants (black vs light grey) -> lower HSV cleanly separates them
    img = np.zeros((200, 120, 3), dtype=np.uint8)
    # Person A: black shirt (top), black pants (bottom)
    img[20:100, 10:50] = (20, 20, 20)
    img[100:180, 10:50] = (20, 20, 20)
    # Person B: black shirt (top), bright light-grey/blue pants (bottom)
    img[20:100, 70:110] = (20, 20, 20)
    img[100:180, 70:110] = (210, 200, 190)
    up_a, low_a = body_part_hsv_histograms(img, [10, 20, 50, 180])
    up_b, low_b = body_part_hsv_histograms(img, [70, 20, 110, 180])
    assert cosine_similarity(up_a, up_b) > 0.85
    assert cosine_similarity(low_a, low_b) < 0.30

    # 2. Non-best-spatial track cannot get relaxed occ_crop_veto on another occluded track's box
    f_a = np.zeros(16, dtype=np.float32)
    f_a[0] = 1.0
    f_occ = np.zeros(16, dtype=np.float32)
    f_occ[0] = 0.54
    f_occ[1] = float(np.sqrt(max(0.0, 1.0 - 0.54 * 0.54)))

    class FakeTrack:
        def __init__(self, tid, tlbr, smooth_feat):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.smooth_feat = smooth_feat
            self.features = [smooth_feat]
            self.state = TrackState.Tracked
            self.tracklet_len = 10

    class FakeDet:
        def __init__(self, tlbr, curr_feat):
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.curr_feat = curr_feat

    class FakeTracker:
        with_reid = True
        frame_id = 10
        args = types.SimpleNamespace(track_thresh=0.5)
        tracked_stracks = []
        lost_stracks = []

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, *a, **k):
            return []

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj._crop_scale = 1.0
    obj.reid_occ_iou_thr = 0.30
    obj.reid_occ_ioa_thr = 0.45
    obj.reid_hard_veto = 0.50
    obj.reid_occ_veto = 0.42
    obj.reid_occ_crop_veto = 0.55
    obj.reid_step3_veto = 0.42
    obj.reid_hsv_weight = 0.25
    obj._wrap_occlusion_reid()

    t_best = FakeTrack(2, [50, 30, 100, 120], f_a)
    t_other = FakeTrack(6, [60, 30, 110, 120], f_a)
    d_large = FakeDet([40, 20, 140, 180], f_a)
    d_small = FakeDet([50, 30, 100, 120], f_occ)
    fused = obj.tracker._fuse_reid(
        np.array([[0.90, 0.10], [0.90, 0.35]], dtype=np.float32),
        [t_best, t_other],
        [d_large, d_small],
    )
    assert abs(fused[0, 1] - 0.10) < 1e-5
    assert fused[1, 1] == 1.0


def test_peak_samples_avoid_occlusion_and_early_tail_followup(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    store_frames = {fi: _painting_frame() for fi in range(0, 80)}
    # Passerby ID 1 occludes exhibit 2 during f=10..20, clear during f=25..45
    tracks = {}
    for fi in range(0, 80):
        lst = [{'id': 3, 'box': [165.0, 20.0, 210.0, 160.0]}]
        if 10 <= fi <= 20:
            lst.append({'id': 1, 'box': [95.0, 35.0, 165.0, 165.0]})
        tracks[fi] = lst

    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=80,
        cur_scene=0,
        last_frame=0,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda f: store_frames.get(f)),
        tracks=tracks,
        artifact_by_id={2: {'id': 2, 'box': [100.0, 40.0, 160.0, 100.0]}},
        art=types.SimpleNamespace(contours={2: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame()),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [], 'masks': {}}],
    )
    g = {
        'tid': 3,
        'artifact_ids': [2],
        'start': 10,
        'end': 45,
        'peak': 15,
        'window': [5, 55],
        'events': [{'contact_frames': list(range(10, 46))}],
        'missing': False,
    }
    samples = ei._select_peak_samples(ctx, g, 5, 55, n_seq=5)
    assert any(f >= 25 for f in samples)

    # Early-submit tail follow-up when early returns NORMAL and contact continues >= 0.7s (7 frames at 10fps)
    inter = ei.OnlineInteraction(ctx)
    e = {'track_id': 3, 'artifact_id': 2, 'start_frame': 10, 'end_frame': 30, 'contact_frames': list(range(10, 31)), '_hands': {'right'}, 'min_norm_dist': 0.1, 'peak': 15, 'group': None}
    g_early = inter._new_group(e)
    g_early['early'] = True
    g_early['end'] = 25
    g_early['window'] = [5, 25]
    inter._submit(g_early)
    assert len(submitted) == 1
    inter.on_vlm_decision(submitted[0], {'parsed': {'label': 'normal'}}, 'NORMAL', 'normal')
    e['end_frame'] = 45
    e['contact_frames'] = list(range(10, 46))
    inter._close(e)
    assert len(inter.pending) == 1
    assert inter.pending[0]['start'] == 25 and inter.pending[0]['end'] == 45
    inter._emit_ready(60, final=True)
    assert len(submitted) == 2


def test_achromatic_hsv_and_border_scale_poison_guard():
    from exhibitflow_gpu.perception import ensure_tracker_repo, ByteTrackDMALTC, body_part_hsv_histograms, cosine_similarity
    ensure_tracker_repo()
    from yolox.tracker.basetrack import TrackState

    # 1. Achromatic-safe HSV: dark/black clothes stay stable under slight brightness jitter,
    #    while black vs white pants remain cleanly separated
    img = np.zeros((200, 180, 3), dtype=np.uint8)
    img[20:100, 10:50] = (18, 18, 18)    # black shirt A
    img[100:180, 10:50] = (20, 20, 20)   # black pants A
    img[20:100, 65:105] = (32, 32, 32)   # black shirt A' (brightness jitter)
    img[100:180, 65:105] = (30, 30, 30)  # black pants A'
    img[20:100, 120:160] = (20, 20, 20)  # black shirt B
    img[100:180, 120:160] = (225, 225, 220)  # white/light pants B

    up_a, low_a = body_part_hsv_histograms(img, [10, 20, 50, 180])
    up_a2, low_a2 = body_part_hsv_histograms(img, [65, 20, 105, 180])
    up_b, low_b = body_part_hsv_histograms(img, [120, 20, 160, 180])
    assert 1.0 - cosine_similarity(up_a, up_a2) < 0.25
    assert 1.0 - cosine_similarity(low_a, low_a2) < 0.25
    assert 1.0 - cosine_similarity(low_a, low_b) > 0.70

    # 2. wrapped_fuse_reid vetoes beige-shirt track on occluded black-shirt det AND scale-jump + different pants
    feat_same = np.zeros(16, dtype=np.float32)
    feat_same[0] = 1.0
    feat_close = np.zeros(16, dtype=np.float32)
    feat_close[0] = 0.88
    feat_close[1] = float(np.sqrt(1.0 - 0.88 * 0.88))

    class FakeTrack:
        def __init__(self, tid, tlbr, smooth_feat, up_hsv=None, low_hsv=None, ref_h=None):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.smooth_feat = smooth_feat
            self.features = [smooth_feat]
            self.state = TrackState.Tracked
            self.tracklet_len = 12
            self._ef_hsv_feat = up_hsv
            self._ef_lower_hsv_feat = low_hsv
            self._ef_ref_h = ref_h

    class FakeDet:
        def __init__(self, tlbr, curr_feat):
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.curr_feat = curr_feat

    class FakeTracker:
        with_reid = True
        frame_id = 20
        args = types.SimpleNamespace(track_thresh=0.5)
        tracked_stracks = []
        lost_stracks = []

        def _fuse_reid(self, iou_dists, tracks, detections):
            return iou_dists.copy()

        def update(self, output_results, img_info, img_size, frame=None):
            return self.tracked_stracks

    # Construct frame containing beige shirt (left), black+black (mid), black+white tall (right)
    scene = np.zeros((300, 300, 3), dtype=np.uint8)
    scene[40:130, 10:60] = (140, 175, 200)   # beige shirt
    scene[130:210, 10:60] = (100, 100, 100)  # grey shorts
    scene[40:130, 100:150] = (20, 20, 20)    # black shirt
    scene[130:210, 100:150] = (20, 20, 20)   # black pants
    scene[20:140, 220:298] = (20, 20, 20)    # tall black shirt at right border
    scene[140:280, 220:298] = (230, 230, 225)  # white pants at right border

    u_beige, l_beige = body_part_hsv_histograms(scene, [10, 40, 60, 210])
    u_blk, l_blk = body_part_hsv_histograms(scene, [100, 40, 150, 210])

    obj = object.__new__(ByteTrackDMALTC)
    obj.tracker = FakeTracker()
    obj._crop_scale = 1.0
    obj.reid_occ_iou_thr = 0.30
    obj.reid_occ_ioa_thr = 0.45
    obj.reid_hard_veto = 0.50
    obj.reid_occ_veto = 0.42
    obj.reid_occ_crop_veto = 0.55
    obj.reid_step3_veto = 0.42
    obj.reid_hsv_weight = 0.25
    obj.reid_recover_thresh = 0.35
    obj.reid_recover_margin = 0.06
    obj.lost_vx_decay = 0.80
    obj.lost_vy_decay = 0.40
    obj.partial_crop_protect = False
    obj._wrap_occlusion_reid()

    t_beige = FakeTrack(6, [10, 40, 60, 210], feat_same, u_beige, l_beige, ref_h=170.0)
    t_blk = FakeTrack(2, [220, 40, 270, 210], feat_same, u_blk, l_blk, ref_h=170.0)
    d_occ_blk = FakeDet([100, 40, 150, 210], feat_same)
    d_large = FakeDet([80, 20, 210, 280], feat_same)
    d_tall_wht = FakeDet([220, 20, 298, 280], feat_close)  # h=260 vs ref_h=170 (ratio 1.53)

    # Set active_frame via update() once, then test _fuse_reid
    # Case A: overlapping another track -> scale_poisoned freezes _ef_ref_h at 170.0
    t_overlap = FakeTrack(99, [215, 30, 275, 220], feat_same, u_blk, l_blk, ref_h=190.0)
    obj.tracker.tracked_stracks = [t_blk, t_overlap]
    t_blk.frame_id = 20
    t_blk.tlbr = np.asarray([220, 20, 298, 280], dtype=np.float32)
    t_blk.smooth_feat = feat_close.copy()
    t_blk.features = [feat_same, feat_close]
    obj.tracker.update(np.empty((0, 5), dtype=np.float32), (300, 300), (300, 300), frame=scene)
    # _ef_ref_h must NOT jump from 170.0 when overlapping another track
    assert t_blk._ef_ref_h == 170.0

    # Case B: isolated track (no overlap) walking closer -> _ef_ref_h adapts instead of self-vetoing
    t_lone = FakeTrack(3, [220, 20, 298, 280], feat_close.copy(), u_blk, l_blk, ref_h=170.0)
    t_lone.frame_id = 20
    obj.tracker.tracked_stracks = [t_lone]
    obj.tracker.update(np.empty((0, 5), dtype=np.float32), (300, 300), (300, 300), frame=scene)
    assert t_lone._ef_ref_h > 170.0

    fused = obj.tracker._fuse_reid(
        np.array([[0.20, 0.90, 0.95], [0.95, 0.90, 0.25]], dtype=np.float32),
        [t_beige, t_blk],
        [d_occ_blk, d_large, d_tall_wht],
    )
    # Beige track vetoed from occluded black-shirt detection despite det_occ_larger=True
    assert fused[0, 0] == 1.0
    # Black+black track vetoed from tall border white-pants detection when close to another det/track
    assert fused[1, 2] == 1.0

    # Isolated lone track + isolated detection (no nearby tracks/dets) -> no d_h/t_ref_h hard veto
    t_blk_far = FakeTrack(4, [220, 40, 270, 210], feat_same, u_blk, l_blk, ref_h=170.0)
    fused_lone = obj.tracker._fuse_reid(
        np.array([[0.25]], dtype=np.float32),
        [t_blk_far],
        [d_tall_wht],
    )
    assert fused_lone[0, 0] < 1.0

    # Smoothly grown track (t_h=260 matches d_h=260 even if ref_h=150) while near another track -> no self-veto
    u_tall, l_tall = body_part_hsv_histograms(scene, [220, 20, 298, 280])
    t_grown = FakeTrack(5, [220, 20, 298, 280], feat_same, u_tall, l_tall, ref_h=150.0)
    t_other = FakeTrack(7, [215, 30, 275, 220], feat_same, u_blk, l_blk, ref_h=190.0)
    fused_grown = obj.tracker._fuse_reid(
        np.array([[0.10], [0.95]], dtype=np.float32),
        [t_grown, t_other],
        [FakeDet([220, 20, 298, 280], feat_close)],
    )
    assert fused_grown[0, 0] < 1.0


def test_plan_crop_includes_outstretched_hands_and_peak_samples_spread(tmp_path: Path):
    import exhibitflow_gpu.interaction as ei

    store_frames = {fi: _painting_frame(h=360, w=640) for fi in range(0, 60)}
    # Small artifact at [50, 40, 70, 75] (area=700); visitor stands at [90, 80, 180, 320]
    # with wrists outstretched past the left edge of the artifact (x=35)
    kp = np.zeros((17, 2), dtype=np.float32)
    kc = np.zeros(17, dtype=np.float32)
    kp[9] = [35.0, 55.0]
    kc[9] = 0.9
    kp[10] = [42.0, 60.0]
    kc[10] = 0.9
    tracks = {
        fi: [{'id': 1, 'box': [90.0, 80.0, 180.0, 320.0], 'kp': kp, 'kc': kc}]
        for fi in range(10, 26)
    }
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=14.286,
        n=60,
        cur_scene=0,
        last_frame=0,
        store=types.SimpleNamespace(size=(640, 360), oldest=lambda: 0, get=lambda f: store_frames.get(f)),
        tracks=tracks,
        artifact_by_id={10: {'id': 10, 'box': [50.0, 40.0, 70.0, 75.0]}},
        art=types.SimpleNamespace(contours={10: []}),
        d={'H': 360, 'W': 640},
    )

    g_crop = {
        'tid': 1,
        'artifact_ids': [10],
        'start': 12,
        'end': 24,
        'peak': 12,
        'window': [5, 30],
        'samples': [12, 15, 18, 21, 24],
        'missing': False,
    }
    crop_box, _ = ei.plan_crop(g_crop, ctx)
    # Must not slice off outstretched left hand (x=35) or cut right at artifact edge (x=50)
    assert crop_box[0] < 35
    # Must preserve lower-body/stance context (not cut at 0.62h = 228)
    assert crop_box[3] > 260

    # Early-submitted window (we == c1, peak == c0): samples must spread evenly across [f_pre, c1]
    g_early = {
        'tid': 1,
        'artifact_ids': [10],
        'start': 10,
        'end': 34,
        'peak': 12,
        'window': [0, 34],
        'events': [{'contact_frames': list(range(12, 35))}],
        'missing': False,
    }
    samples = ei._select_peak_samples(ctx, g_early, 0, 34, n_seq=5)
    assert len(samples) == 5
    # Should not cluster 3 samples at the start [10, 12, 13]; interior gaps must be well-spaced
    assert samples[-1] >= 32
    assert sum(1 for f in samples if f >= 20) >= 3


def test_occluded_head_shoulders_recovery_and_suppress_predicted_overlap():
    import numpy as np
    from exhibitflow_gpu import perception as ep
    from yolox.tracker.basetrack import TrackState

    # 1. _suppress_overlapping_predicted hides overlapping predicted ghost boxes while keeping non-overlapping ones
    recs = [
        {'id': 1, 'box': [100.0, 50.0, 300.0, 450.0], 'predicted': False},
        {'id': 2, 'box': [120.0, 60.0, 280.0, 430.0], 'predicted': True},   # overlaps ID 1 -> hidden
        {'id': 9, 'box': [600.0, 50.0, 720.0, 400.0], 'predicted': True},   # no overlap -> kept
    ]
    filtered = ep._suppress_overlapping_predicted(recs)
    assert [r['id'] for r in filtered] == [1, 9]

    # 2. Occluded head+shoulders lost-track recovery (poisoned tlbr h=608 vs _ef_ref_h=322, shirt in lower crop)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Shirt patch: dark black in upper & lower area of ID 2 before occlusion, and in lower half (56%-86%) of nt head+shoulders box
    img[160:320, 530:665] = (15, 15, 15)
    img[180:300, 625:745] = (18, 18, 18)  # lower half of nt [625, 90, 745, 320]
    img[90:180, 625:745] = (230, 230, 230)  # bright wall/face in upper half of nt

    lt_up, lt_low = ep.body_part_hsv_histograms(img, [530, 67, 665, 389])
    lt_emb = np.zeros(128, dtype=np.float32)
    lt_emb[0] = 1.0
    # nt_emb with cosine_similarity ~ 0.55 (osnet_d ~ 0.45), within 0.48 when single spatially-gated partial occ with matching shirt
    nt_emb = np.zeros(128, dtype=np.float32)
    nt_emb[0] = 0.55
    nt_emb[1] = float(np.sqrt(1.0 - 0.55 ** 2))

    class FakeTrack:
        def __init__(self, tid, tlbr, state, start_frame, emb, ref_h=None, hsv=None, low_hsv=None):
            self.track_id = tid
            self.tlbr = np.asarray(tlbr, dtype=np.float32)
            self.tlwh = np.array([tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]], dtype=np.float32)
            self.state = state
            self.is_activated = True
            self.frame_id = 638
            self.start_frame = start_frame
            self.score = 0.85
            self.tracklet_len = 0
            self.smooth_feat = emb
            self.curr_feat = emb
            self._ef_ref_h = ref_h
            self._ef_hsv_feat = hsv
            self._ef_lower_hsv_feat = low_hsv
            self.mean = np.array([(tlbr[0] + tlbr[2]) / 2, (tlbr[1] + tlbr[3]) / 2, (tlbr[2] - tlbr[0]) / max(tlbr[3] - tlbr[1], 1.0), tlbr[3] - tlbr[1], 0, 0, 0, 0], dtype=np.float64)
            self.covariance = np.eye(8, dtype=np.float64)

        def tlwh_to_xyah(self, tlwh):
            return np.array([tlwh[0] + tlwh[2] / 2, tlwh[1] + tlwh[3] / 2, tlwh[2] / max(tlwh[3], 1.0), tlwh[3]], dtype=np.float64)

    class FakeKF:
        def initiate(self, xyah):
            return np.concatenate([xyah, np.zeros(4)]), np.eye(8)

    # Larger foreground track overlapping nt
    fg = FakeTrack(15, [600, 65, 760, 535], TrackState.Tracked, 485, np.ones(128, dtype=np.float32) / np.sqrt(128))
    nt = FakeTrack(25, [625, 90, 745, 320], TrackState.Tracked, 632, nt_emb)  # age = 6 frames (<= 10)
    lt = FakeTrack(2, [530, 67, 665, 675], TrackState.Lost, 10, lt_emb, ref_h=322.0, hsv=lt_up, low_hsv=lt_low)

    fake_tr = type('FakeTracker', (), {})()
    fake_tr.with_reid = True
    fake_tr.frame_id = 638
    fake_tr.tracked_stracks = [fg, nt]
    fake_tr.lost_stracks = [lt]
    fake_tr.kalman_filter = FakeKF()
    fake_tr.args = type('Args', (), {'track_thresh': 0.5})()
    fake_tr.update = lambda *a, **kw: [fg, nt]

    inst = ep.ByteTrackDMALTC.__new__(ep.ByteTrackDMALTC)
    inst.tracker = fake_tr
    inst._crop_scale = 1.0
    inst.partial_crop_protect = False
    inst._wrap_occlusion_reid()

    out_tracks = fake_tr.update(np.empty((0, 5), dtype=np.float32), (720, 1280), (720, 1280), frame=img)
    assert any(t.track_id == 2 for t in out_tracks)
    assert all(t.track_id != 25 for t in out_tracks)


def test_ported_vlm_perf_optimizations_preserve_reason_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from PIL import Image
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as ev
    import exhibitflow_gpu.vlm_server as evs

    # 1. Settings defaults preserve reason-first and apply safe VLM perf defaults
    env_defs = es.read_vlm_env_overrides()
    assert env_defs['hoist_static_prompt'] is False
    assert env_defs['before_max_side'] == 320
    assert env_defs['align_side'] == 32
    assert env_defs['jpeg_quality'] == 82
    assert env_defs['batch_size'] == 4096
    assert env_defs['ubatch_size'] == 2048
    assert env_defs['mtmd_batch_max_tokens'] == 4096
    assert es.VLM_CFG['assistant_prefill'] is False
    assert es.VLM_CFG['n_images'] == 5

    # 2. before_max_side=320 + align_side=32 resizes BEFORE to <=320 (divisible by 32) and seq to <=512 (divisible by 32)
    src_dir = tmp_path / 'marked'
    src_dir.mkdir(parents=True, exist_ok=True)
    b_path = src_dir / '00_before_f00000.jpg'
    s_path = src_dir / '01_f00010.jpg'
    Image.new('RGB', (640, 480), (30, 60, 90)).save(b_path, format='JPEG', quality=95)
    Image.new('RGB', (640, 480), (90, 60, 30)).save(s_path, format='JPEG', quality=95)

    task = {
        'tid': 1,
        'images': [str(b_path), str(s_path)],
        'times': [None, 0.4],
        'has_before': True,
        'missing': False,
        'prompt': es.PROMPT_TEMPLATE.format(n=2, dt=0.4, tid=1, before_note=es.BEFORE_NOTE),
        'system': es.SYSTEM_PROMPT,
    }
    adapted = ev.adapt_task(task, {
        'n_images': 5, 'max_side': 512, 'before_max_side': 320,
        'align_side': 32, 'jpeg_quality': 82, 'short_json': True, 'hoist_static_prompt': False,
    })
    with Image.open(adapted['images'][0]) as bi:
        assert max(bi.size) <= 320 and bi.size[0] % 32 == 0 and bi.size[1] % 32 == 0
    with Image.open(adapted['images'][1]) as si:
        assert max(si.size) <= 512 and si.size[0] % 32 == 0 and si.size[1] % 32 == 0
    # Reason-first template must still ask for "reason" before "label"
    assert '"reason"' in adapted['prompt'] and '"label"' in adapted['prompt']
    assert adapted['prompt'].index('"reason"') < adapted['prompt'].index('"label"')

    # 3. build_llama_server_cmd enables -b, -ub, -kvu, --mtmd-batch-max-tokens, --prefill-assistant when supported
    monkeypatch.setattr(evs, '_probe_llama_help', lambda *_a, **_k: '--kv-unified --mtmd-batch-max-tokens --prefill-assistant')
    cmd = evs.build_llama_server_cmd(
        '/usr/bin/llama-server', '/m.gguf', '/mm.gguf',
        n_parallel=2, batch_size=4096, ubatch_size=2048,
        mtmd_batch_max_tokens=4096, assistant_prefill='missing_only',
    )
    assert '-b' in cmd and cmd[cmd.index('-b') + 1] == '4096'
    assert '-ub' in cmd and cmd[cmd.index('-ub') + 1] == '2048'
    assert '-kvu' in cmd
    assert '--mtmd-batch-max-tokens' in cmd and cmd[cmd.index('--mtmd-batch-max-tokens') + 1] == '4096'
    assert '--prefill-assistant' in cmd
    assert '-c' in cmd and cmd[cmd.index('-c') + 1] == '8192'  # 4096 * n_parallel(2)

    # 4. VLMWorker.wait_until_idle wakes cleanly once submitted task finishes
    w = ev.VLMWorker.__new__(ev.VLMWorker)
    w.q = __import__('queue').Queue()
    w._idle_cond = __import__('threading').Condition()
    w._active_tasks = 0
    assert w.wait_until_idle(timeout=0.01) is True
    w.submit({'id': 1}, lambda *_a: None)
    assert w.wait_until_idle(timeout=0.01) is False
    w.cancel_pending()
    assert w.wait_until_idle(timeout=0.05) is True


def test_deactivated_artifact_hidden_in_scene_snapshot_and_render(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.runner as er

    H, W = 180, 320
    mk0 = np.zeros((H, W), dtype=bool)
    mk0[30:70, 40:90] = True
    mk1 = np.zeros((H, W), dtype=bool)
    mk1[30:70, 200:250] = True
    arts = [
        {'id': 0, 'box': [40.0, 30.0, 90.0, 70.0], 'label': 'painting'},
        {'id': 1, 'box': [200.0, 30.0, 250.0, 70.0], 'label': 'painting'},
    ]
    ctx = types.SimpleNamespace(
        d={'H': H, 'W': W},
        fps=10.0,
        cur_scene=0,
        scenes=[{
            'start': 0,
            'ref_idx': 0,
            'artifacts': arts,
            'masks': {0: mk0, 1: mk1},
            'union': mk0 | mk1,
            'dist': None,
            'active_aids': {0, 1},
            'mask_version': 0,
        }],
        scene_starts=[0],
        _scene_mask_lock=__import__('threading').Lock(),
        board=ee.AlarmBoard(),
        rt={'alarm_show_sec': 4.0, 'alarm_persist': True, 'render_live': False},
        sink_times=__import__('collections').deque(maxlen=30),
        pause_overlap=lambda *_a: 0.0,
        vlm=types.SimpleNamespace(pending=lambda: 0),
    )
    ctx.scene_index = types.MethodType(ee.VideoRun.scene_index, ctx)
    ctx.get_scene_snapshot = types.MethodType(ee.VideoRun.get_scene_snapshot, ctx)
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)

    # Deactivate artifact 0 -> mask_version increments, get_scene_snapshot excludes 0
    ctx.update_scene_masks(0, {1})
    assert ctx.scenes[0]['mask_version'] == 1
    union, snap_arts, snap_masks, _ = ctx.get_scene_snapshot(5)
    assert [a['id'] for a in snap_arts] == [1]
    assert list(snap_masks.keys()) == [1]
    assert not union[30:70, 40:90].any()
    assert union[30:70, 200:250].any()

    # render_live must NOT draw the orange/blue contour (255, 160, 40) on deactivated artifact 0
    captured = {}
    ctx.rt['frame_hook'] = lambda _ctx, _p, vis, _perf: captured.setdefault('vis', vis.copy())
    pkt = ee.Packet(idx=5, work=np.zeros((H, W, 3), dtype=np.uint8), tracks=[], states=[])
    ee.render_live(ctx, pkt, 1.0)
    vis = captured['vis']
    assert vis[30:70, 40:90].sum() == 0
    assert vis[30:70, 200:250].sum() > 0

    # _serialize_scene_masks keeps both artifacts for Mask Editor with removed/active flags
    st = er.State(tmp_path)
    runner = er.PipelineRunner(st)
    runner.ctx = ctx
    ser = runner._serialize_scene_masks(ctx)
    by_id = {a['id']: a for a in ser['artifacts']}
    assert set(by_id.keys()) == {0, 1}
    assert by_id[0]['removed'] is True and by_id[0]['active'] is False
    assert by_id[1]['removed'] is False and by_id[1]['active'] is True

    # sync_state_artifacts_from_ctx filters scene_contours & map pins to active_aids only
    runner.sync_state_artifacts_from_ctx()
    assert [a['id'] for a in st.scene_contours[0]['arts']] == [1]
    assert [a['id'] for a in st.artifacts] == [1]

    # Reactivating artifact 0 restores it everywhere
    ctx.update_scene_masks(0, {0, 1})
    runner.sync_state_artifacts_from_ctx()
    assert sorted(a['id'] for a in st.scene_contours[0]['arts']) == [0, 1]


def test_carry_detect_stops_after_artifact_removed(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    H, W = 180, 320
    mk0 = np.zeros((H, W), dtype=bool)
    mk0[30:70, 40:90] = True
    art0 = {'id': 0, 'box': [40.0, 30.0, 90.0, 70.0], 'label': 'painting'}

    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=300,
        cur_scene=0,
        last_frame=10,
        store=types.SimpleNamespace(size=(W, H), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
        tracks={10: [{'id': 1, 'box': [35.0, 25.0, 95.0, 150.0]}]},
        artifact_by_id={0: art0},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, _painting_frame(has_painting=True)),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(is_null=True, async_export=False, results={}, submit=lambda t, *_a, **_k: submitted.append(t)),
        on_vlm_result=lambda *_a, **_k: None,
        d={'H': H, 'W': W},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [art0], 'masks': {0: mk0}, 'union': mk0, 'dist': None}],
        _scene_mask_lock=__import__('threading').Lock(),
    )
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)

    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts([art0], {0: mk0}, ref_idx=0, ref_frame=_painting_frame(has_painting=True))
    md = inter.missing_detector

    # Track 1 approaches artifact 0 -> gets anchored to aid=0
    rec1 = {'id': 1, 'box': [35.0, 25.0, 95.0, 150.0]}
    md._update_carry_positions(10, [rec1], inter.dist_maps, ei._missing_detect_cfg())
    assert md.carry_tracks[1]['approached'] is True
    assert md.carry_tracks[1]['anchor_aid'] == 0

    # Deactivate artifact 0 (mark_removed + remove from dist_maps)
    inter.deactivate_artifact(0)
    md.mark_removed(0)
    assert md.carry_tracks[1]['approached'] is False
    assert md.carry_tracks[1]['anchor_aid'] is None

    # New track 2 near artifact 0's old box must NOT anchor to removed aid=0 via art_boxes fallback
    rec2 = {'id': 2, 'box': [35.0, 25.0, 95.0, 150.0]}
    md._update_carry_positions(15, [rec1, rec2], inter.dist_maps, ei._missing_detect_cfg())
    assert md.carry_tracks[2]['approached'] is False
    assert md.carry_tracks[2]['anchor_aid'] is None

    # _submit() suppresses carry=True for removed artifact even when vlm.is_null=True
    g_carry = {
        'tid': 1, 'artifact_ids': [0], 'start': 20, 'end': 29, 'peak': 25,
        'window': [10, 29], 'missing': True, 'carry': True, 'events': [],
    }
    inter._submit(g_carry)
    assert g_carry['vlm_status'] == 'suppressed_same_artifact'
    assert len(submitted) == 0

    # Non-carry suspect_missing (initial disappearance) is NOT suppressed when vlm.is_null=True
    g_miss = {
        'tid': 1, 'artifact_ids': [0], 'start': 10, 'end': 16, 'peak': 14,
        'window': [5, 16], 'missing': True, 'carry': False, 'events': [],
    }
    inter._submit(g_miss)
    assert len(submitted) == 1


def test_missing_vlm_prompt_crop_deadlock_cooldown_and_fallback(tmp_path: Path):
    from PIL import Image
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as ev

    # 1. prepare_task_for_vlm uses MISSING_SYSTEM_PROMPT for missing=True
    img_intact = _painting_frame(has_painting=True)
    img_empty = _painting_frame(has_painting=False)
    mk = np.zeros((180, 320), bool)
    mk[40:100, 100:160] = True
    submitted = []
    ctx = types.SimpleNamespace(
        dir=tmp_path / 'run',
        exp='exp',
        key='cam1',
        Sst=1.0,
        fps=10.0,
        n=400,
        cur_scene=0,
        last_frame=10,
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: img_empty),
        tracks={10: [{'id': 1, 'box': [90.0, 20.0, 220.0, 170.0]}]},
        artifact_by_id={0: {'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}},
        art=types.SimpleNamespace(contours={0: []}),
        get_ref_frame=lambda _idx: (0, img_intact),
        board=ee.AlarmBoard(),
        vlm=types.SimpleNamespace(results={}, async_export=False, is_null=False, submit=lambda t, _cb: submitted.append(t)),
        on_vlm_result=lambda *a, **k: None,
        d={'H': 180, 'W': 320},
        scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [{'id': 0}], 'masks': {0: mk}, 'union': mk.copy(), 'dist': None}],
        _scene_mask_lock=__import__('threading').Lock(),
    )
    ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)

    g_m = {
        'name': 'seg_000_id1_ex0_f8-12',
        'tid': 1,
        'artifact_ids': [0],
        'start': 8,
        'end': 12,
        'peak': 10,
        'window': [5, 12],
        'missing': True,
        'event_type': 'suspect_missing',
    }
    task_m = ei.prepare_task_for_vlm(ctx, g_m, async_export=False)
    assert task_m['system'] == es.MISSING_SYSTEM_PROMPT

    # 2. adapt_task preserves full max_side=512 for BEFORE on missing=True, but <=320 on missing=False
    src_dir = tmp_path / 'marked_miss'
    src_dir.mkdir(parents=True, exist_ok=True)
    b_path = src_dir / '00_before_f00000.jpg'
    s_path = src_dir / '01_f00010.jpg'
    Image.new('RGB', (640, 480), (30, 60, 90)).save(b_path, format='JPEG', quality=95)
    Image.new('RGB', (640, 480), (90, 60, 30)).save(s_path, format='JPEG', quality=95)
    ad_miss = ev.adapt_task(
        {
            'tid': 1,
            'images': [str(b_path), str(s_path)],
            'times': [None, 0.4],
            'has_before': True,
            'missing': True,
            'prompt': es.MISSING_PROMPT_TEMPLATE.format(n=2, dt=0.4, tid=1, before_note=es.BEFORE_NOTE),
            'system': es.MISSING_SYSTEM_PROMPT,
        },
        {'n_images': 5, 'max_side': 512, 'before_max_side': 320, 'align_side': 32, 'jpeg_quality': 82, 'short_json': True},
    )
    with Image.open(ad_miss['images'][0]) as bi:
        assert max(bi.size) > 320 and max(bi.size) <= 512
    assert '"reason"' in ad_miss['prompt'] and '"label"' in ad_miss['prompt']
    assert ad_miss['prompt'].index('"reason"') < ad_miss['prompt'].index('"label"')
    assert 'BEFORE' in ad_miss['prompt'].split('Answer JSON only')[1]

    # 3. plan_crop applies small_art_crop_frac tightening when missing=True
    ctx_crop = types.SimpleNamespace(
        Sst=1.0,
        store=types.SimpleNamespace(size=(960, 540)),
        tracks={10: [{'id': 1, 'box': [550.0, 80.0, 650.0, 480.0]}]},
        artifact_by_id={0: {'id': 0, 'box': [590.0, 90.0, 615.0, 120.0]}},
    )
    crop_miss, _ = ei.plan_crop(
        {'tid': 1, 'artifact_ids': [0], 'window': [10, 10], 'missing': True},
        ctx_crop,
    )
    crop_norm, _ = ei.plan_crop(
        {'tid': 1, 'artifact_ids': [0], 'window': [10, 10], 'missing': False},
        ctx_crop,
    )
    assert crop_miss == crop_norm
    assert (crop_miss[3] - crop_miss[1]) < 540

    # 4. _reason_negates_target does NOT downgrade missing=True + stealing
    inter = ei.OnlineInteraction(ctx)
    inter.set_artifacts([{'id': 0, 'box': [100.0, 40.0, 160.0, 100.0]}], {0: mk}, ref_idx=0, ref_frame=img_intact)
    g_neg = {'task_id': 'exp/cam1/seg_miss_steal', 'tid': 1, 'artifact_ids': [0], 'start': 10, 'end': 20, 'window': [10, 25], 'samples': [25]}
    inter.tasks.append(g_neg)
    dec_ms, beh_ms = inter.on_vlm_decision(
        {'task_id': g_neg['task_id'], 'tid': 1, 'artifact_ids': [0], 'missing': True},
        {'task_id': g_neg['task_id'], 'label': 'stealing', 'parsed': {'label': 'stealing', 'reason': 'Visitor is not touching blue-outlined spot, exhibit is missing.'}},
        'ANOMALY',
        'stealing',
    )
    assert dec_ms == 'ANOMALY' and beh_ms == 'stealing'
    # Reactivate for deadlock/cooldown/fallback test below
    inter.missing_detector.mark_restored(0, reset_cooldown=True)
    inter.reactivate_artifact(0)
    inter._track_stealing_aids.clear()

    # 5. Deadlock & cooldown: touching/uncertain clears _pending_missing_aids & removed_aids while keeping last_emit_aid
    md = inter.missing_detector
    md.last_emit_aid[0] = 30
    md.removed_aids.add(0)
    inter._pending_missing_aids[0] = {'exp/cam1/m1', 'exp/cam1/m2'}
    inter.on_vlm_decision({'task_id': 'exp/cam1/m1', 'tid': 1, 'artifact_ids': [0], 'missing': True}, {'parsed': {'label': 'touching'}}, 'ANOMALY', 'touching')
    assert 0 in inter._pending_missing_aids
    inter.on_vlm_decision({'task_id': 'exp/cam1/m2', 'tid': 2, 'artifact_ids': [0], 'missing': True}, {'parsed': {'label': 'uncertain'}}, 'CANDIDATE', 'uncertain')
    assert 0 not in inter._pending_missing_aids
    assert 0 in inter.active_aids and 0 not in md.removed_aids
    assert md.last_emit_aid[0] == 30
    assert md.reject_cycles.get(0) == 1

    # Stepping missing_detector within cooldown (cooldown_sec=4.0 -> 40 frames at 10fps) must NOT add to removed_aids
    for fi in range(35, 65, 3):
        hits = md.step(fi, [], work=img_empty, dist_maps=inter.dist_maps)
        assert hits == []
        rem, _ = md.consume_mask_updates()
        assert 0 not in rem and 0 not in md.removed_aids

    # 6. Reset on intact: unoccluded intact frame clears reject_cycles
    md.step(66, [], work=img_intact, dist_maps=inter.dist_maps)
    assert md.reject_cycles.get(0, 0) == 0

    # 7. Continuous-missing fallback: 2 consecutive VLM-rejected cycles -> auto-deactivate without promoting stealing
    inter._pending_missing_aids[0] = {'exp/cam1/m3'}
    inter.on_vlm_decision({'task_id': 'exp/cam1/m3', 'tid': 1, 'artifact_ids': [0], 'missing': True}, {'parsed': {'label': 'normal'}}, 'NORMAL', 'normal')
    assert 0 in inter.active_aids and md.reject_cycles.get(0) == 1

    inter._pending_missing_aids[0] = {'exp/cam1/m4'}
    inter.on_vlm_decision({'task_id': 'exp/cam1/m4', 'tid': 1, 'artifact_ids': [0], 'missing': True}, {'parsed': {'label': 'normal'}}, 'NORMAL', 'normal')
    assert 0 not in inter.active_aids
    assert 0 in inter.removed_aids and 0 in md.removed_aids
    assert len(inter._track_stealing_aids) == 0
    assert len(ctx.board.alarms) == 0


def test_bystander_missing_stealing_downgraded_while_real_suspect_promoted(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    img_intact = _painting_frame(has_painting=True)
    mk = np.zeros((180, 320), bool)
    mk[40:100, 100:160] = True
    submitted = []

    def _make_inter(last_frame=855):
        ctx = types.SimpleNamespace(
            dir=tmp_path / 'run',
            exp='exp',
            key='cam1',
            Sst=1.0,
            fps=14.253,
            n=2155,
            cur_scene=0,
            last_frame=last_frame,
            store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame(has_painting=False)),
            tracks={},
            artifact_by_id={7: {'id': 7, 'box': [100.0, 40.0, 160.0, 100.0]}},
            art=types.SimpleNamespace(contours={7: []}),
            get_ref_frame=lambda _idx: (0, img_intact),
            board=ee.AlarmBoard(),
            vlm=types.SimpleNamespace(results={}, async_export=False, is_null=False, submit=lambda t, _cb: submitted.append(t)),
            on_vlm_result=lambda *a, **k: None,
            d={'H': 180, 'W': 320},
            scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [{'id': 7}], 'masks': {7: mk}, 'union': mk.copy(), 'dist': None}],
            _scene_mask_lock=__import__('threading').Lock(),
        )
        ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)
        inter = ei.OnlineInteraction(ctx)
        inter.set_artifacts([{'id': 7, 'box': [100.0, 40.0, 160.0, 100.0]}], {7: mk}, ref_idx=0, ref_frame=img_intact)
        return ctx, inter

    def _make_g6_hold():
        return {
            'name': 'seg_022_id6_ex7_f695-815',
            'task_id': 'exp/cam1/seg_022_id6_ex7_f695-815',
            'tid': 6,
            'artifact_ids': [7],
            'start': 673,
            'end': 815,
            'peak': 750,
            'window': [688, 826],
            'missing': False,
            'vlm_decision': 'ANOMALY',
            'vlm_behavior': 'holding',
            'vlm_conf': 0.9,
        }

    # 1. Job 84920ce74746 / c9902c24a749 scenario: ID 6 has ANOMALY/holding + contact on #7, ID 1 has only 1-frame noise
    ctx, inter = _make_inter(last_frame=855)
    g_6_hold = _make_g6_hold()
    inter.tasks.append(g_6_hold)
    inter._track_contact_aids[(6, 7)] = 815
    # Reproduce the 1-frame event_too_short glitch in c9902c24a749: _track_contact_aids[(1, 7)] = 725
    # with 0 accepted events for (1, 7) -> must STILL downgrade ID 1!
    inter._track_contact_aids[(1, 7)] = 725

    g_6_miss = {'name': 'seg_023', 'task_id': 'exp/cam1/seg_023', 'tid': 6, 'artifact_ids': [7], 'start': 849, 'end': 855, 'missing': True}
    g_1_miss = {'name': 'seg_024', 'task_id': 'exp/cam1/seg_024', 'tid': 1, 'artifact_ids': [7], 'start': 849, 'end': 855, 'missing': True}
    inter.tasks.extend([g_6_miss, g_1_miss])
    inter._pending_missing_aids[7] = {'exp/cam1/seg_023', 'exp/cam1/seg_024'}

    dec6, beh6 = inter.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_023', 'tid': 6, 'artifact_ids': [7], 'missing': True},
        {'parsed': {'label': 'normal'}},
        'NORMAL',
        'normal',
    )
    assert (dec6, beh6) == ('NORMAL', 'normal')

    rec1 = {'task_id': 'exp/cam1/seg_024', 'label': 'stealing', 'parsed': {'label': 'stealing'}}
    dec1, beh1 = inter.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_024', 'tid': 1, 'artifact_ids': [7], 'missing': True},
        rec1,
        'ANOMALY',
        'stealing',
    )
    assert (dec1, beh1) == ('NORMAL', 'normal')
    assert rec1.get('bystander_missing_downgrade') is True
    assert 7 not in inter._track_stealing_aids[1]
    assert 7 not in inter.active_aids and 7 in inter.removed_aids
    assert 7 not in inter._pending_missing_aids
    assert 7 in inter._track_stealing_aids[6]
    assert 6 in ctx.board.flagged and ctx.board.flagged[6]['behavior'] == 'stealing'
    assert 1 not in ctx.board.flagged

    # 2. 2-person simultaneous interaction: when ID 1 ALSO has an accepted contact event on #7 within 15s, ID 1 is NOT downgraded
    _, inter2 = _make_inter(last_frame=855)
    inter2.tasks.append(dict(g_6_hold))
    inter2._track_contact_aids[(6, 7)] = 815
    inter2._track_contact_aids[(1, 7)] = 820
    inter2.events.append({'eid': 1, 'track_id': 1, 'artifact_id': 7, 'hand': 'left', 'start_frame': 805, 'end_frame': 820})
    g_1_miss2 = dict(g_1_miss)
    inter2.tasks.append(g_1_miss2)
    inter2._pending_missing_aids[7] = {'exp/cam1/seg_024'}
    dec2, beh2 = inter2.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_024', 'tid': 1, 'artifact_ids': [7], 'missing': True},
        {'parsed': {'label': 'stealing'}},
        'ANOMALY',
        'stealing',
    )
    assert (dec2, beh2) == ('ANOMALY', 'stealing')
    assert 7 in inter2._track_stealing_aids[1]

    # 3. Recall guard: when NO other track has ANOMALY on #7, ID 1 is NOT downgraded even without contact
    _, inter3 = _make_inter(last_frame=855)
    g_1_miss3 = dict(g_1_miss)
    inter3.tasks.append(g_1_miss3)
    inter3._pending_missing_aids[7] = {'exp/cam1/seg_024'}
    dec3, beh3 = inter3.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_024', 'tid': 1, 'artifact_ids': [7], 'missing': True},
        {'parsed': {'label': 'stealing'}},
        'ANOMALY',
        'stealing',
    )
    assert (dec3, beh3) == ('ANOMALY', 'stealing')
    assert 7 in inter3._track_stealing_aids[1]

    # 4. suspect_carry (carry=True) is NOT affected by suspect_missing bystander downgrade
    _, inter4 = _make_inter(last_frame=855)
    inter4.tasks.append(dict(g_6_hold))
    inter4._track_contact_aids[(6, 7)] = 815
    g_1_carry = dict(g_1_miss, task_id='exp/cam1/seg_carry', carry=True)
    inter4.tasks.append(g_1_carry)
    dec4, beh4 = inter4.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_carry', 'tid': 1, 'artifact_ids': [7], 'missing': True, 'carry': True},
        {'parsed': {'label': 'stealing'}},
        'ANOMALY',
        'stealing',
    )
    assert (dec4, beh4) == ('ANOMALY', 'stealing')

    # 5. Stale normal contact >15s ago (e.g. ID 5 touched #7 at f=355-369, >34s before f=855) -> STILL downgraded
    _, inter5 = _make_inter(last_frame=855)
    inter5.tasks.append(_make_g6_hold())
    inter5._track_contact_aids[(6, 7)] = 815
    inter5._track_contact_aids[(5, 7)] = 369
    inter5.events.append({'eid': 5, 'track_id': 5, 'artifact_id': 7, 'hand': 'right', 'start_frame': 355, 'end_frame': 369})
    g_5_miss = {'name': 'seg_026', 'task_id': 'exp/cam1/seg_026', 'tid': 5, 'artifact_ids': [7], 'start': 840, 'end': 855, 'missing': True}
    inter5.tasks.append(g_5_miss)
    inter5._pending_missing_aids[7] = {'exp/cam1/seg_026'}
    dec5, beh5 = inter5.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_026', 'tid': 5, 'artifact_ids': [7], 'missing': True},
        {'parsed': {'label': 'stealing'}},
        'ANOMALY',
        'stealing',
    )
    assert (dec5, beh5) == ('NORMAL', 'normal')
    assert 7 not in inter5._track_stealing_aids[5]
    assert 7 in inter5._track_stealing_aids[6]

    # 6. Stale prior ANOMALY (touching >15s ago at f=369) must NOT block bystander downgrade at f=855
    _, inter6 = _make_inter(last_frame=855)
    inter6.tasks.append(_make_g6_hold())
    inter6._track_contact_aids[(6, 7)] = 815
    inter6._track_contact_aids[(1, 7)] = 369
    inter6.tasks.append({
        'name': 'seg_old_touch',
        'task_id': 'exp/cam1/seg_old_touch',
        'tid': 1,
        'artifact_ids': [7],
        'start': 355,
        'end': 369,
        'vlm_decision': 'ANOMALY',
        'vlm_behavior': 'touching',
    })
    g_1_miss6 = {'name': 'seg_027', 'task_id': 'exp/cam1/seg_027', 'tid': 1, 'artifact_ids': [7], 'start': 840, 'end': 855, 'missing': True}
    inter6.tasks.append(g_1_miss6)
    inter6._pending_missing_aids[7] = {'exp/cam1/seg_027'}
    dec6, beh6 = inter6.on_vlm_decision(
        {'task_id': 'exp/cam1/seg_027', 'tid': 1, 'artifact_ids': [7], 'missing': True},
        {'parsed': {'label': 'stealing'}},
        'ANOMALY',
        'stealing',
    )
    assert (dec6, beh6) == ('NORMAL', 'normal')
    assert 7 not in inter6._track_stealing_aids[1]
    assert 7 in inter6._track_stealing_aids[6]


def test_carry_detect_blocked_when_exhibit_intact_or_approach_expired():
    import exhibitflow_gpu.interaction as ei

    H, W = 180, 320
    mk0 = np.zeros((H, W), dtype=bool)
    mk0[30:70, 40:90] = True
    art0 = {'id': 5, 'box': [40.0, 30.0, 90.0, 70.0], 'label': 'painting'}
    img_intact = _painting_frame(has_painting=True)
    img_empty = _painting_frame(has_painting=False)

    md = ei.MissingArtifactDetector(fps=10.0)
    md.reset_scene([art0], {5: mk0}, ref_idx=0, ref_frame=img_intact)
    # Build dist_map for artifact 5
    import cv2
    dm = {5: cv2.distanceTransform((1 - mk0.astype(np.uint8)), cv2.DIST_L2, 5)}

    # Frame 10: person 1 approaches exhibit 5 (near) -> anchored at f=10
    rec_near = {'id': 1, 'box': [35.0, 25.0, 95.0, 150.0]}
    md.step(10, [rec_near], work=img_intact, dist_maps=dm)
    assert md.carry_tracks[1]['approached'] is True
    assert md.carry_tracks[1]['anchor_aid'] == 5
    assert md.carry_tracks[1]['anchor_frame'] == 10

    # Frame 20..50: person 1 moves away with changed foreground appearance, but exhibit 5 is INTACT on wall
    rec_far_changed = {'id': 1, 'box': [260.0, 30.0, 310.0, 100.0]}
    work_changed_person = img_intact.copy()
    work_changed_person[30:100, 260:310] = (10, 200, 10)  # big patch change on person only
    for f in range(20, 55, 5):
        evs = md.step(f, [rec_far_changed], work=work_changed_person, dist_maps=dm)
        assert not [e for e in evs if e.get('carry')], f'Should not emit carry while exhibit intact at f={f}'

    # Frame 200 (>15s after anchor_frame=10 at 10fps): even if exhibit becomes occluded/stale, TTL expires anchor
    md.last_unoccluded.pop(5, None)
    evs_ttl = md.step(200, [rec_far_changed], work=work_changed_person, dist_maps=dm)
    assert not [e for e in evs_ttl if e.get('carry')]
    assert md.carry_tracks[1]['approached'] is False

    # Re-approach at f=210, then exhibit is occluded (unverified on wall) -> carry_detect DOES fire
    md.step(210, [rec_near], work=img_intact, dist_maps=dm)
    assert md.carry_tracks[1]['approached'] is True
    rec_occ = {'id': 99, 'box': [38.0, 28.0, 92.0, 72.0]}
    fired = []
    for f in range(215, 245, 5):
        fired.extend(md.step(f, [rec_far_changed, rec_occ], work=work_changed_person, dist_maps=dm))
    assert any(e.get('carry') and e.get('artifact_id') == 5 for e in fired)


def test_fast_mask_restore_revokes_missing_only_stealing_and_preserves_slow_or_contact(tmp_path: Path):
    import exhibitflow_gpu.engine as ee
    import exhibitflow_gpu.interaction as ei

    def _setup(removed_at=100, with_contact=False, other_alarm=False):
        H, W = 180, 320
        mk5 = np.zeros((H, W), dtype=bool)
        mk5[30:70, 40:90] = True
        art5 = {'id': 5, 'box': [40.0, 30.0, 90.0, 70.0], 'label': 'painting'}
        img_intact = _painting_frame(has_painting=True)
        run_dir = tmp_path / f'run_{removed_at}_{with_contact}_{other_alarm}'
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = types.SimpleNamespace(
            dir=run_dir,
            exp='exp',
            key='cam1',
            Sst=1.0,
            fps=10.0,
            n=400,
            cur_scene=0,
            last_frame=removed_at,
            store=types.SimpleNamespace(size=(W, H), oldest=lambda: 0, get=lambda _f: img_intact),
            tracks={},
            artifact_by_id={5: art5},
            art=types.SimpleNamespace(contours={5: []}),
            get_ref_frame=lambda _idx: (0, img_intact),
            board=ee.AlarmBoard(),
            vlm=types.SimpleNamespace(is_null=False, async_export=False, results={}, submit=lambda *_a, **_k: None),
            on_vlm_result=lambda *_a, **_k: None,
            d={'H': H, 'W': W},
            scenes=[{'start': 0, 'ref_idx': 0, 'artifacts': [art5], 'masks': {5: mk5}, 'union': mk5, 'dist': None}],
            _scene_mask_lock=__import__('threading').Lock(),
        )
        ctx.update_scene_masks = types.MethodType(ee.VideoRun.update_scene_masks, ctx)
        inter = ei.OnlineInteraction(ctx)
        ctx.inter = inter
        inter.set_artifacts([art5], {5: mk5}, ref_idx=0, ref_frame=img_intact)

        g_carry = {
            'name': 'seg_carry',
            'task_id': 'exp/cam1/seg_carry',
            'tid': 1,
            'artifact_ids': [5],
            'start': removed_at - 10,
            'end': removed_at,
            'peak': removed_at - 5,
            'window': [removed_at - 15, removed_at],
            'missing': True,
            'carry': True,
            'samples': [removed_at - 5],
            'events': [{'eid': 0, 'track_id': 1, 'artifact_id': 5, 'hand': 'suspect_carry', 'start_frame': removed_at - 10, 'end_frame': removed_at}],
        }
        inter.events.extend(g_carry['events'])
        inter.tasks.append(g_carry)
        ctx.vlm.results['exp/cam1/seg_carry'] = {
            'status': 'ok',
            'label': 'stealing',
            'parsed': {'label': 'stealing', 'is_anomaly': True, 'evidence': 'suspect carry'},
            't_done': 1.0,
        }
        inter.on_vlm_decision(
            {'task_id': 'exp/cam1/seg_carry', 'tid': 1, 'artifact_ids': [5], 'missing': True, 'carry': True},
            ctx.vlm.results['exp/cam1/seg_carry'],
            'ANOMALY',
            'stealing',
        )
        ctx.board.add(dict(tid=1, behavior='stealing', conf=0.9, segment='seg_carry', shown_from=removed_at, artifact_ids=[5]))
        ctx.board.inherit(11, 1, removed_at + 2)

        if with_contact:
            g_touch = {
                'name': 'seg_touch',
                'task_id': 'exp/cam1/seg_touch',
                'tid': 1,
                'artifact_ids': [5],
                'start': removed_at - 20,
                'end': removed_at - 12,
                'peak': removed_at - 15,
                'window': [removed_at - 25, removed_at - 10],
                'missing': False,
                'vlm_decision': 'ANOMALY',
                'vlm_behavior': 'touching',
                'samples': [removed_at - 15],
                'events': [{'eid': 1, 'track_id': 1, 'artifact_id': 5, 'hand': 'right', 'start_frame': removed_at - 20, 'end_frame': removed_at - 12}],
            }
            inter.events.extend(g_touch['events'])
            inter.tasks.append(g_touch)
            ctx.vlm.results['exp/cam1/seg_touch'] = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'is_anomaly': True}, 't_done': 0.5}
            ctx.board.add(dict(tid=1, behavior='touching', conf=0.85, segment='seg_touch', shown_from=removed_at - 12, artifact_ids=[5]))

        if other_alarm:
            ctx.board.add(dict(tid=1, behavior='touching', conf=0.8, segment='seg_other', shown_from=removed_at - 30, artifact_ids=[9]))

        return ctx, inter, g_carry

    # Case A: Fast restore (<= 5s -> 30 frames @ 10fps) revokes missing-only stealing & clears inherited red box
    ctx_a, inter_a, g_a = _setup(removed_at=100)
    inter_a.missing_detector._newly_restored.append(5)
    inter_a._update_missing_detect(130, [])
    assert g_a['revoked_normal'] is True
    assert g_a['vlm_decision'] == 'NORMAL'
    assert ctx_a.vlm.results['exp/cam1/seg_carry']['label'] == 'normal'
    assert 5 not in inter_a._track_stealing_aids[1]
    assert 1 not in ctx_a.board.flagged
    assert 11 not in ctx_a.board.flagged
    ee.finalize_video(ctx_a)
    assert g_a['decision'] == 'NORMAL'
    assert g_a['behavior'] == 'normal'

    # Case B: Slow restore (> 5s -> 80 frames @ 10fps) keeps stealing alert
    ctx_b, inter_b, g_b = _setup(removed_at=100)
    inter_b.missing_detector._newly_restored.append(5)
    inter_b._update_missing_detect(180, [])
    assert not g_b.get('revoked_normal')
    assert g_b['vlm_decision'] == 'ANOMALY'
    assert 1 in ctx_b.board.flagged

    # Case C: Fast restore with separate real hand-contact ANOMALY on exhibit 5 keeps alert
    ctx_c, inter_c, g_c = _setup(removed_at=100, with_contact=True)
    inter_c.missing_detector._newly_restored.append(5)
    inter_c._update_missing_detect(130, [])
    assert not g_c.get('revoked_normal')
    assert 1 in ctx_c.board.flagged

    # Case D: Fast restore when track also has touching on another exhibit (#9) downgrades board severity to touching
    ctx_d, inter_d, g_d = _setup(removed_at=100, other_alarm=True)
    inter_d.missing_detector._newly_restored.append(5)
    inter_d._update_missing_detect(130, [])
    assert g_d['revoked_normal'] is True
    assert ctx_d.board.flagged[1]['behavior'] == 'touching'
    assert ctx_d.board.flagged[11]['behavior'] == 'touching'


def test_render_crop_corner_box_bottom_id_and_clear_blue_outline(monkeypatch):
    import exhibitflow_gpu.interaction as ei

    label_calls = []
    orig_put_label = ei.put_label
    monkeypatch.setattr(
        ei,
        'put_label',
        lambda img, text, org, *a, **k: label_calls.append((text, tuple(map(int, org)))) or orig_put_label(img, text, org, *a, **k),
    )

    ctx = types.SimpleNamespace(
        Sst=1.0,
        fps=15.0,
        tracks={10: [{'id': 16, 'box': [150.0, 40.0, 250.0, 160.0]}]},
        artifact_by_id={5: {'id': 5, 'box': [250.0, 50.0, 300.0, 110.0]}},
        art=types.SimpleNamespace(contours={5: [np.array([[250, 50], [300, 50], [300, 110], [250, 110]])]}),
    )
    g = {'tid': 16, 'artifact_ids': [5], 'window': [5, 15], 'crop': [0, 0, 320, 180], 'scale': 1.0}
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    out = ei.render_crop(img, 10, g, ctx, marked=True, before=False)

    # 1. Corner brackets drawn at corners, while middle of top & right edges are unobstructed (no red)
    assert out[40, 154, 2] > 150  # top-left corner red
    assert out[40, 246, 2] > 150  # top-right corner red
    assert out[160, 246, 2] > 150  # bottom-right corner red
    assert int(out[40, 200, 2]) == 0  # middle of top edge unobstructed
    assert int(out[120, 250, 2]) == 0  # middle of right edge below exhibit unobstructed

    # 2. "ID 16" label placed at bottom of person box (y near 160, not top y=40)
    id_calls = [org for org in label_calls if org[0] == 'ID 16']
    assert len(id_calls) == 1
    assert id_calls[0][1][1] >= 150

    # 3. Target exhibit blue contour clearly drawn
    assert int(out[50, 275, 0]) > 200


def test_render_crop_upscaled_enhancement_and_compact_corners():
    import cv2
    import exhibitflow_gpu.interaction as ei
    import exhibitflow_gpu.runner as er
    import exhibitflow_gpu.settings as es
    import exhibitflow_gpu.vlm as evlm

    # 1. Compact corner brackets (frac=0.12) keep shoulder/arm level (20% down from top) free of red
    img_raw = np.full((180, 320, 3), 210, dtype=np.uint8)
    # Faint bright hand/sleeve patch (225 vs 210) that benefits from upscaled contrast/sharpening
    img_raw[60:80, 220:245] = 225
    ctx = types.SimpleNamespace(
        Sst=1.0,
        fps=15.0,
        tracks={10: [{'id': 2, 'box': [150.0, 40.0, 250.0, 160.0]}]},
        artifact_by_id={26: {'id': 26, 'box': [230.0, 50.0, 290.0, 100.0]}},
        art=types.SimpleNamespace(contours={26: [np.array([[230, 50], [290, 50], [290, 100], [230, 100]])]}),
    )
    g_no_up = {'tid': 2, 'artifact_ids': [26], 'window': [5, 15], 'crop': [0, 0, 320, 180], 'scale': 1.0}
    out_1x = ei.render_crop(img_raw, 10, g_no_up, ctx, marked=True, before=False)
    # Shoulder/arm level at y = 40 + 0.20 * 120 = 64 -> must have zero red corner line on right edge x=250
    assert int(out_1x[64, 250, 2]) < 220

    # 2. Upscaled crop (sc=2.0 > 1.5) increases local contrast and sharpness on faint bright-on-bright region
    g_up = {'tid': 2, 'artifact_ids': [26], 'window': [5, 15], 'crop': [0, 0, 320, 180], 'scale': 2.0}
    out_2x_clean = ei.render_crop(img_raw, 10, g_up, ctx, marked=False, before=False)
    plain_2x = cv2.resize(img_raw, (640, 360), interpolation=cv2.INTER_CUBIC)
    assert float(out_2x_clean.std()) > float(plain_2x.std())
    lap_enh = float(cv2.Laplacian(cv2.cvtColor(out_2x_clean, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_plain = float(cv2.Laplacian(cv2.cvtColor(plain_2x, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_enh > lap_plain * 2.0

    # 3. Updated prompts pass validation/hoisting, avoid "blur"/"low resolution", and align reason_hint
    assert 'blur' not in es.PROMPT_TEMPLATE.lower()
    assert 'blur' not in es.SYSTEM_PROMPT.lower()
    assert 'low resolution' not in es.PROMPT_TEMPLATE.lower()
    assert 'low resolution' not in es.SYSTEM_PROMPT.lower()
    assert 'sharp individual fingers are not required' in es.PROMPT_TEMPLATE
    assert 'flush against the wall baseboard' in es.SYSTEM_PROMPT
    assert 'feet vs wall' in evlm._short_template(missing=False)
    tmpl = er.validate_prompt(es.PROMPT_TEMPLATE)
    rendered = tmpl.format(n=6, dt=0.4, tid=2, before_note=es.BEFORE_NOTE)
    new_p, new_s = evlm._split_hoisted_prompt(rendered, es.SYSTEM_PROMPT, missing=False)
    assert 'touching' in new_s and 'Answer JSON only' in new_p







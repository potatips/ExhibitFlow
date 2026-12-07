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
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame()),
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
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame()),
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
        store=types.SimpleNamespace(size=(320, 180), oldest=lambda: 0, get=lambda _f: _painting_frame()),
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

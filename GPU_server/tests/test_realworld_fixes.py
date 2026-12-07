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

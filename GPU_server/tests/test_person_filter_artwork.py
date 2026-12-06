"""Kiểm thử bộ lọc khớp ngược track tĩnh với mask artwork (PersonTrackFilter.filter_static_artwork)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

from exhibitflow_gpu import perception, settings, tuning  # noqa: E402


def _make_scene(aid=1, label='artwork wall art', box=(637.0, 112.0, 670.0, 169.0), shape=(540, 960)):
    mk = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = [int(v) for v in box]
    mk[y1:y2, x1:x2] = True
    return {
        'artifacts': [{'id': aid, 'label': label, 'box': list(box)}],
        'masks': {aid: mk},
    }


def _rec(tid, box=(638.0, 120.0, 664.0, 168.0), score=0.84):
    return {'id': tid, 'box': list(box), 'score': score}


def test_static_track_inside_artwork_mask_is_dropped():
    flt = perception.PersonTrackFilter()
    scene = _make_scene()
    kept_total = 0
    for f in range(10):
        tracks = flt.filter_pre_pose([_rec(1)], frame_idx=f)
        tracks = flt.filter_static_artwork(tracks, scene=scene, frame_idx=f)
        kept_total += len(tracks)
    assert kept_total == 0


def test_visitor_in_front_of_large_painting_is_kept():
    """Khách đứng trước tranh khổ lớn (box_in_mask cao nhưng mask_in_box thấp) không bị lọc nhầm."""
    flt = perception.PersonTrackFilter()
    scene = _make_scene(label='painting', box=(200.0, 50.0, 700.0, 450.0))
    kept = []
    for f in range(6):
        tracks = flt.filter_pre_pose([_rec(2, box=(400.0, 150.0, 470.0, 380.0))], frame_idx=f)
        kept = flt.filter_static_artwork(tracks, scene=scene, frame_idx=f)
    assert len(kept) == 1 and kept[0]['id'] == 2


def test_moving_person_who_stops_on_artwork_is_kept():
    """Người đi từ ngoài vào rồi đứng trùng bbox tranh vẫn được giữ lại."""
    flt = perception.PersonTrackFilter()
    scene = _make_scene(label='statue', box=(500.0, 200.0, 560.0, 360.0))
    boxes = [
        (300.0, 200.0, 360.0, 360.0),
        (370.0, 200.0, 430.0, 360.0),
        (440.0, 200.0, 500.0, 360.0),
        (500.0, 200.0, 560.0, 360.0),
        (500.0, 200.0, 560.0, 360.0),
        (500.0, 200.0, 560.0, 360.0),
    ]
    kept = []
    for f, box in enumerate(boxes):
        tracks = flt.filter_pre_pose([_rec(3, box=box)], frame_idx=f)
        kept = flt.filter_static_artwork(tracks, scene=scene, frame_idx=f)
    assert len(kept) == 1 and kept[0]['id'] == 3


def test_pedestal_label_does_not_drop_static_track():
    flt = perception.PersonTrackFilter()
    scene = _make_scene(aid=0, label='pedestal', box=(496.0, 268.0, 562.0, 404.0))
    kept = []
    for f in range(6):
        tracks = flt.filter_pre_pose([_rec(4, box=(500.0, 270.0, 560.0, 400.0))], frame_idx=f)
        kept = flt.filter_static_artwork(tracks, scene=scene, frame_idx=f)
    assert len(kept) == 1 and kept[0]['id'] == 4


def test_artwork_filter_can_be_disabled():
    flt = perception.PersonTrackFilter(cfg={'artwork_filter': False})
    scene = _make_scene()
    kept = []
    for f in range(6):
        tracks = flt.filter_pre_pose([_rec(5)], frame_idx=f)
        kept = flt.filter_static_artwork(tracks, scene=scene, frame_idx=f)
    assert len(kept) == 1 and kept[0]['id'] == 5


def test_tuning_schema_contains_artwork_filter_params():
    keys = {p['key'] for p in tuning.schema()['params']}
    assert 'person_filter_artwork_filter' in keys
    assert 'person_filter_artwork_min_box_overlap' in keys
    assert 'person_filter_artwork_min_mask_coverage' in keys
    assert 'person_filter_artwork_max_disp' in keys
    assert settings.RT['person_filter']['artwork_filter'] is True


def test_det_inside_painting_dropped_before_tracking():
    """Nhân vật vẽ trong tranh nhiều người (mask_in_box thấp) bị loại ngay trước khi vào tracker."""
    flt = perception.PersonTrackFilter()
    ref = np.full((540, 960, 3), 120, dtype=np.uint8)
    ref[90:145, 425:445] = 40
    cur_shifted = np.clip(ref.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    scene = _make_scene(aid=3, label='picture frame mounted painting', box=(403.8, 77.0, 480.4, 149.5))
    det = [425.4, 93.7, 441.9, 141.9, 0.56]

    assert flt.filter_dets_in_artwork([det], scene=scene, frame=ref) == []
    scene_with_ref = dict(scene, ref_frame=ref)
    assert flt.filter_dets_in_artwork([det], scene=scene_with_ref, frame=cur_shifted) == []


def test_visitor_in_front_of_wall_painting_not_dropped_by_det_filter():
    """Khách thật đứng trước tranh treo tường (box vượt xuống dưới tranh) không bị lọc."""
    flt = perception.PersonTrackFilter()
    scene = _make_scene(aid=3, label='picture frame mounted painting', box=(403.8, 77.0, 480.4, 149.5))
    visitor_det = [400.0, 80.0, 480.0, 420.0, 0.85]
    assert flt.filter_dets_in_artwork([visitor_det], scene=scene) == [visitor_det]


def test_visitor_in_front_of_large_mural_kept_by_det_filter():
    """Khách đứng trước tranh khổ lớn không bị loại khi frame khác ref_frame hoặc khi thiếu ref_frame."""
    flt = perception.PersonTrackFilter()
    ref = np.full((540, 960, 3), 180, dtype=np.uint8)
    cur = ref.copy()
    cur[160:220, 415:455] = 220
    cur[220:360, 405:465] = 30
    scene = _make_scene(aid=1, label='painting', box=(200.0, 50.0, 700.0, 450.0))
    visitor_det = [400.0, 150.0, 470.0, 380.0, 0.85]

    assert flt.filter_dets_in_artwork([visitor_det], scene=dict(scene, ref_frame=ref), frame=cur) == [visitor_det]
    assert flt.filter_dets_in_artwork([visitor_det], scene=scene) == [visitor_det]


def test_pedestal_does_not_drop_dets_in_artwork_filter():
    flt = perception.PersonTrackFilter()
    scene = _make_scene(aid=0, label='pedestal', box=(496.0, 268.0, 562.0, 404.0))
    det = [500.0, 275.0, 555.0, 395.0, 0.8]
    assert flt.filter_dets_in_artwork([det], scene=scene) == [det]


def test_artwork_det_filter_can_be_disabled():
    scene = _make_scene(aid=3, label='picture frame mounted painting', box=(403.8, 77.0, 480.4, 149.5))
    det = [425.4, 93.7, 441.9, 141.9, 0.56]
    assert perception.PersonTrackFilter(cfg={'artwork_filter': False}).filter_dets_in_artwork([det], scene=scene) == [det]
    assert perception.PersonTrackFilter(cfg={'artwork_det_filter': False}).filter_dets_in_artwork([det], scene=scene) == [det]

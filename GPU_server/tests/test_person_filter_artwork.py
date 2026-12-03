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

"""Kiểm thử xử lý mask 3D giả nằm gọn trong tranh và điều kiện fallback trong segmenter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

from exhibitflow_gpu import segmenter  # noqa: E402


class _StubSegmenter:
    """Stub của GroundingDinoSAM chỉ override detect() và sam_box() để test _segment() trên CPU."""

    def __init__(self, main_dets, fb_dets=None):
        self.main_dets = main_dets
        self.fb_dets = fb_dets or ([], [], np.array([], dtype=np.float32))
        self.calls = []

    def detect(self, rgb, phrases, thr, text_thr):
        self.calls.append((list(phrases), thr, text_thr))
        if len(self.calls) == 1:
            return self.main_dets
        return self.fb_dets

    def sam_box(self, rgb, box):
        mk = np.zeros(rgb.shape[:2], dtype=bool)
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        mk[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
        return mk

    def segment_pedestal(self, rgb, box, mask, person_mask):
        return None

    _segment = segmenter.GroundingDinoSAM._segment


def _blank_frame(h=540, w=960):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_painting_replaces_nested_false_statue():
    """Nếu DINO bắt nhầm chi tiết trong tranh là 'statue' với score cao hơn, mask tranh lớn hơn vẫn thay thế được nó."""
    stub = _StubSegmenter(
        main_dets=(
            [
                [98.0, 117.0, 159.0, 161.0],
                [74.0, 88.0, 184.0, 174.0],
                [74.0, 88.0, 184.0, 174.0],
            ],
            ['statue', 'picture frame mounted painting', 'wall art'],
            np.array([0.44, 0.35, 0.32], dtype=np.float32),
        ),
    )
    arts, masks, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    assert len(arts) == 1
    assert arts[0]['label'] == 'picture frame mounted painting'
    assert arts[0]['box'] == [74.0, 88.0, 184.0, 174.0]
    assert int(masks[arts[0]['id']].sum()) == (184 - 74) * (174 - 88)
    # Không chạy fallback vì pass chính đã tìm thấy tranh
    assert len(stub.calls) == 1


def test_foreground_statue_extending_outside_painting_is_kept():
    """Tượng thật đứng trước tranh có box vượt ra ngoài khung tranh -> giữ cả tượng lẫn tranh."""
    stub = _StubSegmenter(
        main_dets=(
            [
                [110.0, 110.0, 150.0, 220.0],   # tượng cao vượt xuống dưới khung tranh
                [74.0, 88.0, 184.0, 174.0],
            ],
            ['statue', 'picture frame mounted painting'],
            np.array([0.45, 0.36], dtype=np.float32),
        ),
    )
    arts, _, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    labels = {a['label'] for a in arts}
    assert labels == {'statue', 'picture frame mounted painting'}


def test_giant_wall_art_box_does_not_swallow_existing_paintings():
    """Box 'wall art' khổng lồ bao trùm nhiều tranh đã giữ không được phép nuốt các tranh đó."""
    stub = _StubSegmenter(
        main_dets=(
            [
                [74.0, 88.0, 184.0, 174.0],
                [254.0, 60.0, 327.0, 167.0],
                [68.0, 50.0, 400.0, 180.0],
            ],
            ['picture frame', 'picture frame', 'wall art'],
            np.array([0.38, 0.37, 0.31], dtype=np.float32),
        ),
    )
    arts, _, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    assert len(arts) == 2
    assert [a['box'] for a in arts] == [[74.0, 88.0, 184.0, 174.0], [254.0, 60.0, 327.0, 167.0]]


def test_fallback_runs_only_when_main_pass_finds_nothing():
    """Khi pass chính trả về rỗng, lượt fallback vẫn được gọi."""
    stub = _StubSegmenter(
        main_dets=([], [], np.array([], dtype=np.float32)),
        fb_dets=(
            [[400.0, 200.0, 480.0, 320.0]],
            ['display case'],
            np.array([0.28], dtype=np.float32),
        ),
    )
    arts, _, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    assert len(stub.calls) == 2
    assert len(arts) == 1 and arts[0]['label'] == 'display case' and arts[0]['fallback'] is True


def test_background_wall_and_oversized_masks_are_rejected():
    """Nhãn nền như 'wall' và mask quá lớn (>25% khung hình) ở pass chính phải bị loại bỏ."""
    stub = _StubSegmenter(
        main_dets=(
            [
                [0.0, 0.0, 895.0, 540.0],
                [50.0, 40.0, 650.0, 480.0],
                [75.0, 89.0, 182.0, 170.0],
            ],
            ['wall', 'picture frame mounted painting', 'picture frame mounted painting'],
            np.array([0.55, 0.45, 0.35], dtype=np.float32),
        ),
    )
    arts, _, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    assert len(arts) == 1
    assert arts[0]['box'] == [75.0, 89.0, 182.0, 170.0]


def test_pick_clean_ref_frame_prefers_zero_or_minimum_people():
    """Chọn frame đầu tiên có 0 người; nếu frame nào cũng có người thì chọn frame ít người nhất."""
    class _StubDet:
        def __init__(self, counts):
            self.counts = counts

        def detect(self, frame):
            fid = int(frame[0, 0, 0])
            return [[10, 10, 50, 100, 0.9] for _ in range(self.counts[fid])]

    frames = {i: np.full((60, 80, 3), i, dtype=np.uint8) for i in (0, 5, 10)}
    assert segmenter.pick_clean_ref_frame([0, 5, 10], frames, detector=_StubDet({0: 2, 5: 0, 10: 1})) == 5
    assert segmenter.pick_clean_ref_frame([0, 5, 10], frames, detector=_StubDet({0: 3, 5: 2, 10: 1})) == 10


def test_border_sliver_rejected_while_real_paintings_kept():
    """Vật mỏng chạm sát mép ảnh ([947.8, 102.8, 960.0, 214.5]) bị loại, các tranh thật vẫn giữ nguyên."""
    stub = _StubSegmenter(
        main_dets=(
            [
                [947.8, 102.8, 960.0, 214.5],
                [851.6, 123.0, 865.4, 153.0],
                [75.5, 88.3, 182.8, 172.3],
            ],
            ['picture', 'picture frame mounted painting', 'picture frame mounted painting'],
            np.array([0.42, 0.35, 0.40], dtype=np.float32),
        ),
    )
    arts, _, _ = stub._segment(_blank_frame(), 0, [], {0: _blank_frame()}, {0: []})
    boxes = [a['box'] for a in arts]
    assert [947.8, 102.8, 960.0, 214.5] not in boxes
    assert [851.6, 123.0, 865.4, 153.0] in boxes
    assert [75.5, 88.3, 182.8, 172.3] in boxes

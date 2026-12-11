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


def test_tiled_detection_catches_small_wall_paintings_and_filters_screen():
    """Khi truyền native_frame (1920x1080), tiling phát hiện thêm tranh nhỏ và loại bỏ projector screen/chair."""
    class _TiledStub(_StubSegmenter):
        def detect(self, rgb, phrases, thr, text_thr):
            self.calls.append((rgb.shape[:2], list(phrases), thr, text_thr))
            if len(self.calls) == 1:
                # Pass chính: chỉ bắt 1 bức tranh và 1 màn chiếu giả
                return (
                    [[400.0, 180.0, 480.0, 250.0], [20.0, 200.0, 220.0, 500.0]],
                    ['painting', 'projector screen'],
                    np.array([0.45, 0.60], dtype=np.float32),
                )
            # Các ô tile: bắt thêm 1 bức tranh nhỏ ở góc phải
            if len(self.calls) == 3:
                return (
                    [[120.0, 80.0, 200.0, 150.0]],
                    ['poster'],
                    np.array([0.32], dtype=np.float32),
                )
            return [], [], np.array([], dtype=np.float32)

        _detect_tiled = segmenter.GroundingDinoSAM._detect_tiled
        sam_box_hires = segmenter.GroundingDinoSAM.sam_box_hires
        _resize_crop_mask = staticmethod(segmenter.GroundingDinoSAM._resize_crop_mask)
        _sam = lambda self, rgb, **kw: self.sam_box(rgb, kw['bboxes'][0])

    stub = _TiledStub(([], [], np.array([], dtype=np.float32)))
    work = np.zeros((540, 960, 3), dtype=np.uint8)
    native = np.zeros((1080, 1920, 3), dtype=np.uint8)
    arts, _, _ = stub._segment(work, 0, [], {0: work}, {0: []}, native_frame=native)
    assert len(stub.calls) == 5  # 1 pass chính + 4 ô (2x2)
    labels = {a['label'] for a in arts}
    assert 'projector screen' not in labels
    assert 'painting' in labels and 'poster' in labels


def test_rtsp_stream_bypasses_stale_artifact_cache(tmp_path=None):
    """Luồng RTSP (.efstream) không dùng lại cache cũ và luôn trả source='computed'."""
    import tempfile
    from unittest import mock

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        stream_file = td_p / 'cam_test.efstream'
        stream_file.write_text('{"url": "rtsp://example/stream1"}', encoding='utf-8')
        work = np.zeros((540, 960, 3), dtype=np.uint8)
        native = np.zeros((1080, 1920, 3), dtype=np.uint8)

        class _DummySeg:
            spec = {'backend': 'gdino_sam'}

            def get(self):
                return self

            def segment(self, frame, ref_idx, person_boxes, sample_frames, tracks, native_frame=None):
                mk = np.zeros((540, 960), dtype=bool)
                mk[100:150, 200:260] = True
                return [dict(id=0, box=[200.0, 100.0, 260.0, 150.0], label='painting', score=0.5, pedestal=False)], {0: mk}, []

        with mock.patch.object(segmenter, 'read_live_frames_with_native', return_value=({0: work}, {0: native})), \
             mock.patch.object(segmenter, 'cuda_check', lambda *_: None), \
             mock.patch.object(segmenter, 'artifact_cache_dir', side_effect=AssertionError('RTSP không được đọc/ghi cache')):
            res = segmenter.prepare_artifacts(
                'cam_test',
                {'path': str(stream_file), 'fps': 25.0, 'n': 100, 'W': 960, 'H': 540, 'NW': 1920, 'NH': 1080, 'S': 2.0},
                type('M', (), {'detector': None})(),
                _DummySeg(),
            )
            assert res.error is None, res.error
            assert res.timing['source'] == 'computed'
            assert len(res.artifacts) == 1


def test_videorun_replace_scene_artifacts_hot_updates_state():
    """VideoRun.replace_scene_artifacts cập nhật union, dist, artifact_by_id và inter.dist_maps."""
    import tempfile
    from types import SimpleNamespace
    from exhibitflow_gpu import engine, settings as efs
    from exhibitflow_gpu.segmenter import ArtifactResult

    with tempfile.TemporaryDirectory() as td:
        old_out = efs.OUT
        efs.OUT = Path(td)
        try:
            art = ArtifactResult('test_hot')
            mk0 = np.zeros((54, 96), dtype=bool)
            mk0[10:20, 10:20] = True
            art.artifacts = [dict(id=0, box=[10.0, 10.0, 20.0, 20.0], label='painting', score=0.9)]
            art.masks = {0: mk0}
            art.scenes = [dict(start=0, ref_idx=0, artifacts=art.artifacts, masks=art.masks)]

            d = {'fps': 25.0, 'n': 50, 'W': 96, 'H': 54, 'NW': 96, 'NH': 54, 'S': 1.0}
            ctx = engine.VideoRun('exp', 'test_hot', d, SimpleNamespace(), SimpleNamespace(), 'parallel', dict(efs.RT), art)

            mk1 = np.zeros((54, 96), dtype=bool)
            mk1[30:40, 50:65] = True
            new_arts = [dict(id=7, box=[50.0, 30.0, 65.0, 40.0], label='manual', score=1.0)]
            ctx.replace_scene_artifacts(new_arts, {7: mk1}, scene_idx=0)

            assert list(ctx.artifact_by_id.keys()) == [7]
            assert ctx.scenes[0]['union'][35, 55] and not ctx.scenes[0]['union'][15, 15]
            assert 7 in ctx.inter.dist_maps and 0 not in ctx.inter.dist_maps
        finally:
            efs.OUT = old_out

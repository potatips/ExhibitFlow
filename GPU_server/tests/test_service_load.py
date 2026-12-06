"""Kiểm thử Engine.load() ở cả chế độ non-local (GPU server) và local."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

from exhibitflow_gpu import service  # noqa: E402


def test_engine_load_non_local_initializes_detector_without_attribute_error(monkeypatch, tmp_path):
    """Đảm bảo Engine.load(local=False) không lỗi AttributeError ở _load_detector()."""
    built = []

    def _fake_build(kind, spec):
        built.append(kind)
        return SimpleNamespace(kind=kind, load_s=0.1, warmup_s=0.0, close=lambda: None)

    class _FakeSegSession:
        def __init__(self, spec, staged='auto'):
            self.load_times = dict(load_s=0.1, warmup_s=0.0)
            self.model = None

        def get(self):
            self.model = SimpleNamespace(release=lambda: None)
            return self.model

        def close(self):
            self.model = None

    monkeypatch.setattr(service, 'build', _fake_build)
    monkeypatch.setattr(service, 'SegmenterSession', _FakeSegSession)
    monkeypatch.setattr(service.Engine, '_warmup_floorplan', lambda self: None)

    eng = service.Engine()
    eng.load(
        work_dir=str(tmp_path / 'work'),
        out_dir=str(tmp_path / 'out'),
        components=service.components_for('tracking_seg'),
        local=False,
    )
    assert eng.ready is True
    assert eng.M.detector.kind == 'detector'
    assert 'detector' in built and 'tracker' in built and 'pose' in built
    eng.close()

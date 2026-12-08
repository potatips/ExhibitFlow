"""Unit tests for VLM dataset preparation, Colab benchmark notebook, and A/B agreement."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import bench_vlm_ab, prepare_vlm_bench_dataset

GPU_SERVER_DIR = Path(__file__).resolve().parents[1]
COLAB_NOTEBOOK_PATH = GPU_SERVER_DIR / 'notebooks' / 'exhibitflow_vlm_benchmark_colab.ipynb'


def _write_dummy_jpg(path: Path, color: tuple[int, int, int] = (40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 96, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _write_synthetic_mp4(path: Path, n_frames: int = 24, fps: float = 12.0, width: int = 96, height: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f'Could not open VideoWriter for {path}'
    try:
        for idx in range(n_frames):
            frame = np.full((height, width, 3), (idx * 7) % 255, dtype=np.uint8)
            cv2.putText(frame, f'f{idx}', (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            writer.write(frame)
    finally:
        writer.release()


def test_load_video_gt_csv_case_insensitive_bom_and_multispans(tmp_path: Path) -> None:
    gt_csv = tmp_path / 'gt_videos_labeled.csv'
    csv_body = (
        '\ufeffvideo,start_frame,end_frame,label\n'
        'anomaly_10,90,129,touching\n'
        'anomaly_10,130,225,stealing\n'
        'Normal_7,-1,-1,normal\n'
        'normal_1,-1,-1,normal\n'
    )
    gt_csv.write_text(csv_body, encoding='utf-8')

    gt_map = prepare_vlm_bench_dataset.load_video_gt_csv(gt_csv)
    assert 'anomaly_10' in gt_map
    assert gt_map['anomaly_10'] == [
        {'start_frame': 90, 'end_frame': 129, 'label': 'touching'},
        {'start_frame': 130, 'end_frame': 225, 'label': 'stealing'},
    ]
    assert gt_map['normal_7'] == []
    assert gt_map['normal_1'] == []


def test_discover_dataset_videos_ordering_and_subsets(tmp_path: Path) -> None:
    ds = tmp_path / 'dataset'
    for rel in (
        'anomaly/anomaly_10.mp4',
        'anomaly/anomaly_2.mp4',
        'normal/normal_1.mp4',
        'normal/normal_2.mp4',
        'normal/normal_10.mp4',
    ):
        p = ds / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'stub')

    all_vids = [k for k, _ in prepare_vlm_bench_dataset.discover_dataset_videos(ds, subset='all')]
    assert all_vids == ['anomaly_2', 'anomaly_10', 'normal_1', 'normal_2', 'normal_10']

    anom_only = [k for k, _ in prepare_vlm_bench_dataset.discover_dataset_videos(ds, subset='anomaly')]
    assert anom_only == ['anomaly_2', 'anomaly_10']

    balanced = [k for k, _ in prepare_vlm_bench_dataset.discover_dataset_videos(ds, subset='balanced')]
    assert balanced == ['anomaly_2', 'anomaly_10', 'normal_1', 'normal_2']

    capped = [k for k, _ in prepare_vlm_bench_dataset.discover_dataset_videos(ds, subset='all', max_videos=3)]
    assert capped == ['anomaly_2', 'anomaly_10', 'normal_1']


def test_assemble_pipeline_tasks_and_dry_run_bench(tmp_path: Path) -> None:
    stage_dir = tmp_path / 'stage'
    out_dir = tmp_path / 'tasks_out'

    # Video with one overlapping GT span segment (anomaly) and one non-overlapping segment (normal)
    vid_dir = stage_dir / 'anomaly_1'
    seg0_marked = vid_dir / 'vlm_inputs' / 'seg_000' / 'marked'
    _write_dummy_jpg(seg0_marked / '00_before_f00005.jpg')
    _write_dummy_jpg(seg0_marked / '01_f00095.jpg')
    _write_dummy_jpg(seg0_marked / '02_f00110.jpg')
    (vid_dir / 'vlm_inputs' / 'seg_000' / 'prompt.txt').write_text('Analyze seg_000.', encoding='utf-8')

    seg1_marked = vid_dir / 'vlm_inputs' / 'seg_001' / 'marked'
    _write_dummy_jpg(seg1_marked / '00_f00300.jpg')
    _write_dummy_jpg(seg1_marked / '01_f00315.jpg')
    (vid_dir / 'vlm_inputs' / 'seg_001' / 'prompt.txt').write_text('Analyze seg_001.', encoding='utf-8')

    result_payload = {
        'video': {'key': 'anomaly_1', 'fps': 30.0},
        'vlm_tasks': [
            {
                'task': 'seg_000',
                'track_id': 7,
                'artifact_ids': [1],
                'window_frames': [90, 120],
            },
            {
                'task': 'seg_001',
                'track_id': 8,
                'artifact_ids': [2],
                'window_frames': [300, 330],
            },
        ],
    }
    (vid_dir / 'result.json').write_text(json.dumps(result_payload), encoding='utf-8')

    gt_map = {
        'anomaly_1': [{'start_frame': 95, 'end_frame': 115, 'label': 'touching'}],
    }
    manifest = prepare_vlm_bench_dataset.assemble_pipeline_tasks(stage_dir, gt_map, out_dir)
    assert manifest['mode'] == 'pipeline'
    assert manifest['n_tasks'] == 2
    assert manifest['n_anomaly'] == 1
    assert manifest['n_normal'] == 1
    assert manifest['n_videos_processed'] == 1
    assert manifest['n_videos_with_tasks'] == 1

    gt_tasks = json.loads((out_dir / 'gt_tasks.json').read_text(encoding='utf-8'))
    assert gt_tasks == {
        'anomaly_1__seg_000': 'anomaly',
        'anomaly_1__seg_001': 'normal',
    }

    t0_meta = json.loads((out_dir / 'anomaly_1__seg_000' / 'task.json').read_text(encoding='utf-8'))
    assert t0_meta['has_before'] is True
    assert t0_meta['before_frame'] == 5
    assert t0_meta['times'] == [None, round((95 - 90) / 30.0, 3), round((110 - 90) / 30.0, 3)]
    assert t0_meta['gt_labels'] == ['touching']

    t1_meta = json.loads((out_dir / 'anomaly_1__seg_001' / 'task.json').read_text(encoding='utf-8'))
    assert t1_meta['has_before'] is False
    assert t1_meta['times'] == [0.0, round(15 / 30.0, 3)]
    assert t1_meta['gt_binary'] == 'normal'

    report_dir = tmp_path / 'ab_report'
    rc = bench_vlm_ab.main([
        '--tasks-dir', str(out_dir),
        '--gt', str(out_dir / 'gt_tasks.json'),
        '--profiles', 'baseline,cat_a',
        '--out', str(report_dir),
        '--dry-run',
    ])
    assert rc == 0
    rep = json.loads((report_dir / 'vlm_ab_benchmark.json').read_text(encoding='utf-8'))
    assert len(rep['rows']) == 2
    assert rep['baseline_agreement']['cat_a']['match_pct'] == 100.0


def test_prepare_gt_direct_tasks_and_dry_run_bench(tmp_path: Path) -> None:
    ds_dir = tmp_path / 'dataset'
    out_dir = tmp_path / 'tasks_direct'
    anom_mp4 = ds_dir / 'anomaly' / 'anomaly_1.mp4'
    norm_mp4 = ds_dir / 'normal' / 'normal_7.mp4'
    _write_synthetic_mp4(anom_mp4, n_frames=36, fps=12.0)
    _write_synthetic_mp4(norm_mp4, n_frames=72, fps=12.0)

    gt_csv = ds_dir / 'gt_videos_labeled.csv'
    gt_csv.write_text(
        'video,start_frame,end_frame,label\n'
        'anomaly_1,12,30,touching\n'
        'Normal_7,-1,-1,normal\n',
        encoding='utf-8',
    )

    rc_prep = prepare_vlm_bench_dataset.main([
        '--dataset-dir', str(ds_dir),
        '--out-dir', str(out_dir),
        '--mode', 'gt_direct',
        '--n-frames', '8',
        '--max-side', '512',
    ])
    assert rc_prep == 0

    manifest = json.loads((out_dir / 'tasks_manifest.json').read_text(encoding='utf-8'))
    assert manifest['mode'] == 'gt_direct'
    assert manifest['n_tasks'] == 2
    assert manifest['n_anomaly'] == 1
    assert manifest['n_normal'] == 1

    gt_tasks = json.loads((out_dir / 'gt_tasks.json').read_text(encoding='utf-8'))
    assert set(gt_tasks.values()) == {'touching', 'normal'}

    for tid in gt_tasks:
        tdir = out_dir / tid
        assert (tdir / 'task.json').is_file()
        assert (tdir / 'prompt.txt').is_file()
        jpgs = list((tdir / 'marked').glob('*.jpg'))
        # 1 before frame + 8 sequence frames
        assert len(jpgs) == 9

    rc_bench = bench_vlm_ab.main([
        '--tasks-dir', str(out_dir),
        '--gt', str(out_dir / 'gt_tasks.json'),
        '--profiles', 'baseline,full_opt',
        '--dry-run',
    ])
    assert rc_bench == 0


def test_compute_baseline_agreement() -> None:
    base = [
        {'task_id': 'c1', 'label': 'touching'},
        {'task_id': 'c2', 'label': 'normal'},
        {'task_id': 'c3', 'label': 'holding'},
    ]
    prof = [
        {'task_id': 'c1', 'label': 'touching'},
        {'task_id': 'c2', 'label': 'touching'},
        {'task_id': 'c3', 'label': 'holding'},
    ]
    ag = bench_vlm_ab.compute_baseline_agreement(base, prof)
    assert ag['n_compared'] == 3
    assert ag['exact_match'] == 2
    assert ag['match_pct'] == pytest.approx(66.7, abs=0.1)
    assert ag['diffs'] == [{'task_id': 'c2', 'baseline': 'normal', 'profile': 'touching'}]


def test_colab_vlm_benchmark_notebook_valid_ast_and_refs() -> None:
    assert COLAB_NOTEBOOK_PATH.is_file()
    raw = COLAB_NOTEBOOK_PATH.read_text(encoding='utf-8')
    nb = json.loads(raw)
    assert nb['nbformat'] == 4
    assert isinstance(nb['cells'], list) and len(nb['cells']) >= 7
    assert nb['metadata'].get('accelerator') == 'GPU'

    assert '1XOhFYC0jUGxzze3NtwqRoEsX4SVYO-Oe' in raw
    assert 'prepare_vlm_bench_dataset.py' in raw
    assert 'bench_vlm_ab.py' in raw

    # Must not contain hardcoded secrets
    assert not re.search(r'hf_[A-Za-z0-9]{10,}', raw)
    assert not re.search(r'GPU_TOKEN\s*=\s*["\'][^"\']+["\']', raw)

    # Every code cell must be valid pure Python (no IPython %/! magics)
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 7
    for idx, cell in enumerate(code_cells, start=1):
        src = ''.join(cell['source'])
        ast.parse(src, filename=f'colab_cell_{idx}.py')


def test_kaggle_vlm_benchmark_notebook_valid_ast_and_refs() -> None:
    kaggle_nb = GPU_SERVER_DIR / 'notebooks' / 'exhibitflow_vlm_benchmark_kaggle.ipynb'
    assert kaggle_nb.is_file()
    raw = kaggle_nb.read_text(encoding='utf-8')
    nb = json.loads(raw)
    assert nb['nbformat'] == 4
    assert isinstance(nb['cells'], list) and len(nb['cells']) >= 7
    assert nb['metadata'].get('kaggle', {}).get('isGpuEnabled') is True
    assert nb['metadata'].get('kaggle', {}).get('isInternetEnabled') is True

    assert '1XOhFYC0jUGxzze3NtwqRoEsX4SVYO-Oe' in raw
    assert 'prepare_vlm_bench_dataset.py' in raw
    assert 'bench_vlm_ab.py' in raw
    assert '/kaggle/working' in raw

    assert not re.search(r'hf_[A-Za-z0-9]{10,}', raw)
    assert not re.search(r'GPU_TOKEN\s*=\s*["\'][^"\']+["\']', raw)

    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 7
    for idx, cell in enumerate(code_cells, start=1):
        src = ''.join(cell['source'])
        ast.parse(src, filename=f'kaggle_cell_{idx}.py')


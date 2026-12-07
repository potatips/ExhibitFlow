#!/usr/bin/env python3
"""Prepare ExhibitFlow VLM A/B benchmark tasks from the Google Drive dataset.

Converts an extracted `dataset.zip` folder (`anomaly/*.mp4`, `normal/*.mp4`,
`gt_videos_labeled.csv`) into standardized per-task directories (`task.json`,
`marked/*.jpg`, `prompt.txt`), `gt_tasks.json`, and `tasks_manifest.json`
compatible with `scripts/bench_vlm_ab.py`.

Two extraction modes are supported:
- `pipeline` (default): runs `exhibitflow_gpu.pipeline.run_pipeline(..., dry_run_vlm=True)`
  to generate authentic cropped/annotated `vlm_inputs` tasks (resumable per video)
  and overlays GT spans (`gt_videos_labeled.csv`) onto each triggered window.
- `gt_direct`: fast VLM-only fallback using `cv2.VideoCapture` directly on
  GT anomaly intervals (and mid-video windows for normal videos) with zero
  detector/segmenter weights required.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


def _natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r'(\d+)', str(text).lower())
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok) for tok in parts if tok)


def load_video_gt_csv(gt_csv: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load `gt_videos_labeled.csv` with case-insensitive video keys."""
    path = Path(gt_csv)
    if not path.is_file():
        raise FileNotFoundError(f'Ground-truth CSV not found: {path}')

    grouped: dict[str, list[dict[str, Any]]] = {}
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row = {(k or '').strip(): (v or '').strip() for k, v in raw.items()}
            vid = row.get('video', '').strip().lower()
            if not vid:
                continue
            grouped.setdefault(vid, [])
            s_raw = row.get('start_frame', '')
            e_raw = row.get('end_frame', '')
            label = row.get('label', '').strip().lower()
            if not s_raw or not e_raw or label in {'normal', 'none', ''}:
                continue
            lo = int(float(s_raw))
            hi = int(float(e_raw))
            if lo < 0 or hi < 0:
                continue
            if hi < lo:
                lo, hi = hi, lo
            grouped[vid].append({'start_frame': lo, 'end_frame': hi, 'label': label})

    for spans in grouped.values():
        spans.sort(key=lambda sp: (sp['start_frame'], sp['end_frame'], sp['label']))
    return grouped


def discover_dataset_videos(
    dataset_dir: str | Path,
    subset: str = 'all',
    max_videos: int = 0,
) -> list[tuple[str, Path]]:
    """Discover dataset videos ordered deterministically (anomaly first, then normal)."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {root}')
    if subset not in {'all', 'anomaly', 'balanced'}:
        raise ValueError(f"Unsupported subset '{subset}' (expected 'all', 'anomaly', or 'balanced')")

    anomaly_paths: list[Path] = []
    normal_paths: list[Path] = []
    seen: set[Path] = set()

    for p in root.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        rel_parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
        stem_low = p.stem.lower()
        if 'anomaly' in rel_parts or ('normal' not in rel_parts and 'anomaly' in stem_low):
            anomaly_paths.append(p)
        else:
            normal_paths.append(p)

    anomaly_paths.sort(key=lambda p: _natural_key(p.stem))
    normal_paths.sort(key=lambda p: _natural_key(p.stem))

    if subset == 'anomaly':
        chosen = anomaly_paths
    elif subset == 'balanced':
        chosen = anomaly_paths + normal_paths[: len(anomaly_paths)]
    else:
        chosen = anomaly_paths + normal_paths

    if max_videos and max_videos > 0:
        chosen = chosen[: int(max_videos)]

    out: list[tuple[str, Path]] = []
    used_keys: set[str] = set()
    for p in chosen:
        key = p.stem
        k = 2
        while key in used_keys:
            key = f'{p.stem}_{k}'
            k += 1
        used_keys.add(key)
        out.append((key, p))
    return out


def _list_marked_images(folder: Path) -> list[Path]:
    return [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name.lower() != 'sheet.jpg'
    ]


def _extract_frame_index(path: Path) -> int | None:
    m = re.search(r'_f(\d+)', path.stem)
    return int(m.group(1)) if m else None


def _link_or_copy_dir(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    try:
        os.symlink(src.resolve(), dst, target_is_directory=True)
    except OSError:
        shutil.copytree(src, dst)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_dataset_outputs(
    out_dir: Path,
    gt_tasks: dict[str, str],
    manifest_tasks: list[dict[str, Any]],
    *,
    mode: str,
    n_videos_processed: int,
    n_videos_with_tasks: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_anomaly = sum(1 for t in manifest_tasks if t.get('gt_binary') == 'anomaly')
    n_normal = sum(1 for t in manifest_tasks if t.get('gt_binary') == 'normal')
    manifest = {
        'mode': mode,
        'n_tasks': len(manifest_tasks),
        'n_anomaly': n_anomaly,
        'n_normal': n_normal,
        'n_videos': n_videos_processed,
        'n_videos_processed': n_videos_processed,
        'n_videos_with_tasks': n_videos_with_tasks,
        'tasks': manifest_tasks,
    }
    (out_dir / 'gt_tasks.json').write_text(json.dumps(gt_tasks, indent=2), encoding='utf-8')
    (out_dir / 'tasks_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def assemble_pipeline_tasks(
    stage_dir: str | Path,
    gt_map: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Assemble standardized VLM A/B tasks from `<stage_dir>/*/result.json` + `vlm_inputs/`."""
    from exhibitflow_gpu import settings

    stage_root = Path(stage_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    gt_tasks: dict[str, str] = {}
    manifest_tasks: list[dict[str, Any]] = []
    videos_seen: set[str] = set()
    videos_with_tasks: set[str] = set()

    result_files = sorted(stage_root.glob('*/result.json'), key=lambda p: _natural_key(p.parent.name))
    for rfile in result_files:
        res = json.loads(rfile.read_text(encoding='utf-8'))
        video_info = res.get('video') or {}
        video_key = str(video_info.get('key') or rfile.parent.name)
        videos_seen.add(video_key)
        fps = float(video_info.get('fps') or 25.0)
        if fps <= 0:
            fps = 25.0

        gt_spans = gt_map.get(video_key.lower(), [])
        vlm_tasks = res.get('vlm_tasks') or []

        for idx_t, vt in enumerate(vlm_tasks):
            seg_name = str(vt.get('task') or vt.get('segment') or f'seg_{idx_t:03d}')
            seg_dir = rfile.parent / 'vlm_inputs' / seg_name
            marked_src = seg_dir / 'marked'
            if not marked_src.is_dir():
                alt = seg_dir / 'marked_512'
                marked_src = alt if alt.is_dir() else marked_src
            if not marked_src.is_dir():
                continue
            imgs = _list_marked_images(marked_src)
            if not imgs:
                continue

            has_before = 'before' in imgs[0].stem.lower()
            before_frame = _extract_frame_index(imgs[0]) if has_before else None
            seq_imgs = imgs[1:] if has_before else imgs
            seq_idxs = [_extract_frame_index(p) for p in seq_imgs]

            wf = vt.get('window_frames') or []
            if len(wf) == 2 and wf[0] is not None and wf[1] is not None:
                ws, we = int(wf[0]), int(wf[1])
            elif all(fi is not None for fi in seq_idxs) and seq_idxs:
                ws, we = int(seq_idxs[0]), int(seq_idxs[-1])
            else:
                ws, we = 0, max(0, len(seq_imgs) - 1)

            if all(fi is not None for fi in seq_idxs) and seq_idxs:
                seq_times = [round((int(fi) - ws) / fps, 3) for fi in seq_idxs]
            else:
                seq_times = [round(i * 0.4, 2) for i in range(len(seq_imgs))]
            times: list[float | None] = ([None] + seq_times) if has_before else seq_times

            tid = int(vt.get('track_id') if vt.get('track_id') is not None else 1)
            artifact_ids = [int(a) for a in (vt.get('artifact_ids') or [])]

            prompt_src = seg_dir / 'prompt.txt'
            if prompt_src.is_file():
                prompt = prompt_src.read_text(encoding='utf-8').strip()
            else:
                dt = float(np.mean(np.diff(seq_times))) if len(seq_times) > 1 else 0.4
                before_note = settings.BEFORE_NOTE if has_before else ''
                prompt = settings.PROMPT_TEMPLATE.format(n=len(imgs), dt=dt, tid=tid, before_note=before_note)

            overlaps = [
                sp
                for sp in gt_spans
                if max(ws, int(sp['start_frame'])) <= min(we, int(sp['end_frame']))
            ]
            gt_labels = [str(sp['label']) for sp in overlaps]
            gt_binary = 'anomaly' if overlaps else 'normal'

            task_id = f'{video_key}__{seg_name}'
            task_dir = out_root / task_id
            task_dir.mkdir(parents=True, exist_ok=True)
            _link_or_copy_dir(marked_src, task_dir / 'marked')
            if prompt_src.is_file():
                _link_or_copy_file(prompt_src, task_dir / 'prompt.txt')
            else:
                (task_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')

            task_meta = {
                'task_id': task_id,
                'video_key': video_key,
                'segment': seg_name,
                'tid': tid,
                'artifact_ids': artifact_ids,
                'window_frames': [ws, we],
                'has_before': has_before,
                'before_frame': before_frame,
                'times': times,
                'prompt': prompt,
                'system': settings.SYSTEM_PROMPT,
                'gt_binary': gt_binary,
                'gt_labels': gt_labels,
            }
            (task_dir / 'task.json').write_text(json.dumps(task_meta, indent=2), encoding='utf-8')

            gt_tasks[task_id] = gt_binary
            manifest_tasks.append(
                {
                    'task_id': task_id,
                    'video_key': video_key,
                    'segment': seg_name,
                    'n_images': len(imgs),
                    'has_before': has_before,
                    'window_frames': [ws, we],
                    'gt_binary': gt_binary,
                    'gt_labels': gt_labels,
                }
            )
            videos_with_tasks.add(video_key)

    return _write_dataset_outputs(
        out_root,
        gt_tasks,
        manifest_tasks,
        mode='pipeline',
        n_videos_processed=len(videos_seen),
        n_videos_with_tasks=len(videos_with_tasks),
    )


def prepare_pipeline_tasks(
    dataset_dir: str | Path,
    gt_map: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
    *,
    stage_dir: str | Path,
    work_dir: str | Path,
    videos: list[tuple[str, Path]],
    force: bool = False,
) -> dict[str, Any]:
    """Run ExhibitFlow pipeline with `dry_run_vlm=True` (resumable) and assemble VLM tasks."""
    from exhibitflow_gpu.pipeline import run_pipeline

    stage_root = Path(stage_dir)
    stage_root.mkdir(parents=True, exist_ok=True)
    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    missing_paths = [
        str(vpath)
        for key, vpath in videos
        if force or not (stage_root / key / 'result.json').is_file()
    ]
    if missing_paths:
        print(
            f'[prepare_vlm_bench] Running pipeline stage (dry_run_vlm=True) on '
            f'{len(missing_paths)}/{len(videos)} videos -> {stage_root}',
            flush=True,
        )
        run_pipeline(
            missing_paths,
            out_dir=stage_root,
            work_dir=work_root,
            dry_run_vlm=True,
            overrides={'RT': {'export_alert_clips': False}},
        )
    else:
        print(f'[prepare_vlm_bench] All {len(videos)} videos already staged in {stage_root}; assembling tasks.', flush=True)

    return assemble_pipeline_tasks(stage_root, gt_map, out_dir)


def _resize_max_side(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_side and max(h, w) > max_side:
        r = max_side / max(h, w)
        return cv2.resize(frame, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
    return frame


def _read_video_frames(vpath: Path, frame_indices: list[int]) -> tuple[dict[int, np.ndarray], float, int]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video: {vpath}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        targets = sorted(set(int(i) for i in frame_indices if int(i) >= 0))
        frames: dict[int, np.ndarray] = {}
        if not targets:
            return frames, fps, total_frames

        for fi in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, img = cap.read()
            if ok and img is not None:
                frames[fi] = img

        if len(frames) < len(targets):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            want = set(targets)
            idx = 0
            max_target = max(targets)
            while idx <= max_target:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                if idx in want and idx not in frames:
                    frames[idx] = img
                idx += 1
            if total_frames <= 0:
                total_frames = idx
        return frames, fps, total_frames
    finally:
        cap.release()


def _probe_video_meta(vpath: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video: {vpath}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            cnt = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                cnt += 1
            total_frames = cnt
        return fps, total_frames
    finally:
        cap.release()


def _write_gt_direct_task(
    *,
    task_dir: Path,
    task_id: str,
    video_key: str,
    segment: str,
    vpath: Path,
    ws: int,
    we: int,
    fps: float,
    total_frames: int,
    n_frames: int,
    max_side: int,
    gt_binary: str,
    gt_labels: list[str],
    force: bool,
) -> dict[str, Any] | None:
    from exhibitflow_gpu import settings

    task_json = task_dir / 'task.json'
    marked_dir = task_dir / 'marked'
    if not force and task_json.is_file() and marked_dir.is_dir() and _list_marked_images(marked_dir):
        meta = json.loads(task_json.read_text(encoding='utf-8'))
        return {
            'task_id': task_id,
            'video_key': video_key,
            'segment': segment,
            'n_images': len(_list_marked_images(marked_dir)),
            'has_before': bool(meta.get('has_before')),
            'window_frames': meta.get('window_frames', [ws, we]),
            'gt_binary': meta.get('gt_binary', gt_binary),
            'gt_labels': meta.get('gt_labels', gt_labels),
        }

    max_idx = max(0, total_frames - 1) if total_frames > 0 else max(0, we)
    ws_c = max(0, min(ws, max_idx))
    we_c = max(ws_c, min(we, max_idx))
    span_len = max(1, we_c - ws_c + 1)
    n_pick = min(max(1, int(n_frames)), span_len)
    seq_idxs = sorted(set(np.linspace(ws_c, we_c, n_pick).round().astype(int).tolist()))

    want_before = ws_c > 0
    before_idx = max(0, ws_c - int(round(2.0 * fps))) if want_before else None
    all_req = ([before_idx] if before_idx is not None else []) + seq_idxs
    frames_map, _, _ = _read_video_frames(vpath, all_req)

    used_seq = [fi for fi in seq_idxs if fi in frames_map]
    if not used_seq:
        return None

    has_before = before_idx is not None and before_idx in frames_map
    if marked_dir.exists():
        shutil.rmtree(marked_dir)
    marked_dir.mkdir(parents=True, exist_ok=True)

    times: list[float | None] = []
    n_written = 0
    if has_before and before_idx is not None:
        img_b = _resize_max_side(frames_map[before_idx], max_side)
        cv2.imwrite(str(marked_dir / f'00_before_f{before_idx:05d}.jpg'), img_b, [cv2.IMWRITE_JPEG_QUALITY, 92])
        times.append(None)
        n_written += 1

    off = 1 if has_before else 0
    seq_times: list[float] = []
    for k, fi in enumerate(used_seq):
        img_f = _resize_max_side(frames_map[fi], max_side)
        cv2.imwrite(str(marked_dir / f'{k + off:02d}_f{fi:05d}.jpg'), img_f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        t_val = round((fi - ws_c) / fps, 3)
        seq_times.append(t_val)
        times.append(t_val)
        n_written += 1

    dt = float(np.mean(np.diff(seq_times))) if len(seq_times) > 1 else 0.4
    before_note = settings.BEFORE_NOTE if has_before else ''
    prompt = settings.PROMPT_TEMPLATE.format(n=n_written, dt=dt, tid=1, before_note=before_note)
    (task_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')

    task_meta = {
        'task_id': task_id,
        'video_key': video_key,
        'segment': segment,
        'tid': 1,
        'artifact_ids': [],
        'window_frames': [ws_c, we_c],
        'has_before': has_before,
        'before_frame': before_idx if has_before else None,
        'times': times,
        'prompt': prompt,
        'system': settings.SYSTEM_PROMPT,
        'gt_binary': gt_binary,
        'gt_labels': gt_labels,
    }
    task_json.write_text(json.dumps(task_meta, indent=2), encoding='utf-8')
    return {
        'task_id': task_id,
        'video_key': video_key,
        'segment': segment,
        'n_images': n_written,
        'has_before': has_before,
        'window_frames': [ws_c, we_c],
        'gt_binary': gt_binary,
        'gt_labels': gt_labels,
    }


def prepare_gt_direct_tasks(
    dataset_dir: str | Path,
    gt_map: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
    *,
    videos: list[tuple[str, Path]],
    n_frames: int = 8,
    max_side: int = 512,
    force: bool = False,
) -> dict[str, Any]:
    """Extract VLM benchmark tasks directly from GT intervals using `cv2.VideoCapture`."""
    _ = Path(dataset_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    gt_tasks: dict[str, str] = {}
    manifest_tasks: list[dict[str, Any]] = []
    videos_with_tasks: set[str] = set()

    for video_key, vpath in videos:
        fps, total_frames = _probe_video_meta(vpath)
        if total_frames <= 0:
            continue
        spans = gt_map.get(video_key.lower(), [])
        if spans:
            for sp_idx, sp in enumerate(spans):
                gs = int(sp['start_frame'])
                ge = int(sp['end_frame'])
                lbl = str(sp['label'])
                segment = f'gt_{sp_idx:02d}_f{gs}-{ge}'
                task_id = f'{video_key}__{segment}'
                info = _write_gt_direct_task(
                    task_dir=out_root / task_id,
                    task_id=task_id,
                    video_key=video_key,
                    segment=segment,
                    vpath=vpath,
                    ws=gs,
                    we=ge,
                    fps=fps,
                    total_frames=total_frames,
                    n_frames=n_frames,
                    max_side=max_side,
                    gt_binary='anomaly',
                    gt_labels=[lbl],
                    force=force,
                )
                if info is not None:
                    gt_tasks[task_id] = lbl
                    manifest_tasks.append(info)
                    videos_with_tasks.add(video_key)
        else:
            win_len = max(int(n_frames), int(round(4.0 * fps)))
            mid = total_frames // 2
            ws = max(0, mid - win_len // 2)
            we = min(total_frames - 1, ws + win_len - 1)
            segment = f'gt_normal_f{ws}-{we}'
            task_id = f'{video_key}__{segment}'
            info = _write_gt_direct_task(
                task_dir=out_root / task_id,
                task_id=task_id,
                video_key=video_key,
                segment=segment,
                vpath=vpath,
                ws=ws,
                we=we,
                fps=fps,
                total_frames=total_frames,
                n_frames=n_frames,
                max_side=max_side,
                gt_binary='normal',
                gt_labels=[],
                force=force,
            )
            if info is not None:
                gt_tasks[task_id] = 'normal'
                manifest_tasks.append(info)
                videos_with_tasks.add(video_key)

    return _write_dataset_outputs(
        out_root,
        gt_tasks,
        manifest_tasks,
        mode='gt_direct',
        n_videos_processed=len(videos),
        n_videos_with_tasks=len(videos_with_tasks),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Prepare VLM benchmark tasks from extracted ExhibitFlow dataset')
    ap.add_argument('--dataset-dir', required=True, help='Extracted dataset root containing anomaly/, normal/, and CSV')
    ap.add_argument('--gt-csv', default='', help='Path to gt_videos_labeled.csv (default: <dataset-dir>/gt_videos_labeled.csv)')
    ap.add_argument('--out-dir', required=True, help='Output task directory for bench_vlm_ab.py')
    ap.add_argument('--stage-dir', default='', help='Pipeline stage output dir (default: <out-dir>/_pipeline_stage)')
    ap.add_argument('--work-dir', default='', help='ExhibitFlow work dir for pipeline mode (default: <out-dir>/_work)')
    ap.add_argument('--mode', choices=('pipeline', 'gt_direct'), default='pipeline', help='Task extraction mode')
    ap.add_argument('--subset', choices=('all', 'anomaly', 'balanced'), default='all', help='Video subset filter')
    ap.add_argument('--max-videos', type=int, default=0, help='Optional limit on number of videos (0 = all)')
    ap.add_argument('--n-frames', type=int, default=8, help='Sequence frames per task in gt_direct mode')
    ap.add_argument('--max-side', type=int, default=512, help='Longest image side in gt_direct mode')
    ap.add_argument('--force', action='store_true', help='Re-extract even if stage/tasks already exist')
    args = ap.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    gt_csv = Path(args.gt_csv) if args.gt_csv else (dataset_dir / 'gt_videos_labeled.csv')
    gt_map = load_video_gt_csv(gt_csv)
    videos = discover_dataset_videos(dataset_dir, subset=args.subset, max_videos=args.max_videos)
    if not videos:
        raise SystemExit(f'No videos found under {dataset_dir}')

    out_dir = Path(args.out_dir)
    if args.mode == 'pipeline':
        stage_dir = Path(args.stage_dir) if args.stage_dir else (out_dir / '_pipeline_stage')
        work_dir = Path(args.work_dir) if args.work_dir else (out_dir / '_work')
        manifest = prepare_pipeline_tasks(
            dataset_dir,
            gt_map,
            out_dir,
            stage_dir=stage_dir,
            work_dir=work_dir,
            videos=videos,
            force=args.force,
        )
    else:
        manifest = prepare_gt_direct_tasks(
            dataset_dir,
            gt_map,
            out_dir,
            videos=videos,
            n_frames=args.n_frames,
            max_side=args.max_side,
            force=args.force,
        )

    print(
        f"[prepare_vlm_bench] mode={manifest['mode']} | videos={manifest['n_videos_processed']} "
        f"(with_tasks={manifest['n_videos_with_tasks']}) | tasks={manifest['n_tasks']} "
        f"(anomaly={manifest['n_anomaly']}, normal={manifest['n_normal']}) -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

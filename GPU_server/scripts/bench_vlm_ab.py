#!/usr/bin/env python3
"""GPU A/B Benchmark for ExhibitFlow VLM Inference Optimizations.

Evaluates selectable VLM server/client profiles on a directory of exported VLM
tasks/clips with optional ground-truth JSON/CSV, reporting exact classification
metrics (TP/FP/FN/TN, Acc, Prec, Rec, F1) alongside detailed latency telemetry
(mean/p50 prep_s, generate_s, prompt_ms, predicted_ms, cache_n, wall_s, peak VRAM).

Usage:
    python scripts/bench_vlm_ab.py --tasks-dir /path/to/clips --gt /path/to/gt.json \
        --profiles baseline,cat_a,early_stop_label,assistant_prefill,hoist_prefix,full_opt
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

GPU_ROOT = Path(__file__).resolve().parents[1]
if str(GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_ROOT))

ANOMALY_LABELS_DEFAULT = ('touching', 'holding', 'stealing')
_POSITIVE_STRINGS = frozenset({'1', 'true', 'yes', 'pos', 'positive', 'anomaly', *ANOMALY_LABELS_DEFAULT})
_NEGATIVE_STRINGS = frozenset({'0', 'false', 'no', 'neg', 'negative', 'normal', 'uncertain', 'none', 'clean'})

_COMMON_8F_512 = {
    'n_images': 8,
    'max_side': 512,
    'short_json': True,
    'max_new_tokens': 64,
    'flash_attn': 'on',
    'mtmd_batch_max_tokens': 0,
    'align_side': 0,
    'jpeg_quality': 92,
    'before_max_side': None,
}

PROFILES: dict[str, dict[str, Any]] = {
    'baseline': {
        'description': 'Pre-opt baseline (ctx=16384, ubatch=512, cache_prompt=False, PIL re-encode, per-call nvidia-smi)',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': 16384,
            'batch_size': 2048,
            'ubatch_size': 512,
            'cache_prompt': False,
            'decode_mode': 'default',
            'hoist_static_prompt': False,
            'raw_jpeg_passthrough': False,
            'measure_gpu_mem': 'always',
        },
    },
    'cat_a': {
        'description': 'Strictly zero-accuracy-loss Cat A defaults (auto ctx, ub=1024, cache_prompt, stop_brace, passthrough, mem=once)',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': None,
            'batch_size': 2048,
            'ubatch_size': 1024,
            'cache_prompt': True,
            'decode_mode': 'stop_brace',
            'hoist_static_prompt': False,
            'raw_jpeg_passthrough': True,
            'measure_gpu_mem': 'once',
        },
    },
    'early_stop_label': {
        'description': 'Cat A + causal early-stop after "label" with logprobs confidence (VLM_MIN_CONF<=0)',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': None,
            'batch_size': 2048,
            'ubatch_size': 1024,
            'cache_prompt': True,
            'decode_mode': 'early_stop_label',
            'hoist_static_prompt': False,
            'raw_jpeg_passthrough': True,
            'measure_gpu_mem': 'once',
        },
    },
    'assistant_prefill': {
        'description': 'Cat A + Cat B assistant prefill ({"label": " + stop=" + max_tokens=4 + logprobs)',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': None,
            'batch_size': 2048,
            'ubatch_size': 1024,
            'cache_prompt': True,
            'decode_mode': 'assistant_prefill',
            'hoist_static_prompt': False,
            'raw_jpeg_passthrough': True,
            'measure_gpu_mem': 'once',
        },
    },
    'hoist_prefix': {
        'description': 'Cat A + Cat B static rubric hoisted into SYSTEM_PROMPT before images for KV prefix caching',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': None,
            'batch_size': 2048,
            'ubatch_size': 1024,
            'cache_prompt': True,
            'decode_mode': 'stop_brace',
            'hoist_static_prompt': True,
            'raw_jpeg_passthrough': True,
            'measure_gpu_mem': 'once',
        },
    },
    'full_opt': {
        'description': 'Cat A + assistant_prefill + hoist_static_prompt (max speed; verify 29-clip accuracy)',
        'vlm': {
            **_COMMON_8F_512,
            'ctx_size': None,
            'batch_size': 2048,
            'ubatch_size': 1024,
            'cache_prompt': True,
            'decode_mode': 'assistant_prefill',
            'hoist_static_prompt': True,
            'raw_jpeg_passthrough': True,
            'measure_gpu_mem': 'once',
        },
    },
}

_R2_COMMON = {
    'short_json': True,
    'max_new_tokens': 64,
    'flash_attn': 'on',
    'ctx_size': None,
    'batch_size': 4096,
    'ubatch_size': 2048,
    'mtmd_batch_max_tokens': 4096,
    'align_side': 32,
    'jpeg_quality': 82,
    'before_max_side': None,
    'cache_prompt': True,
    'decode_mode': 'assistant_prefill',
    'hoist_static_prompt': False,
    'raw_jpeg_passthrough': True,
    'measure_gpu_mem': 'once',
}

PROFILES.update(
    {
        'r2_mtmd_align': {
            'description': 'Round 2 Cat A: assistant_prefill + 8f×512px + 32px align + q82 + b4096/ub2048/mtmd4096',
            'vlm': {**_R2_COMMON, 'n_images': 8, 'max_side': 512},
        },
        'r2_before_320': {
            'description': 'Round 2: r2_mtmd_align + BEFORE ref frame at 320px (8 seq frames stay 512px)',
            'vlm': {**_R2_COMMON, 'n_images': 8, 'max_side': 512, 'before_max_side': 320},
        },
        'r2_8f_448': {
            'description': 'Round 2: assistant_prefill + 8f×448px (32px align, q82, mtmd4096)',
            'vlm': {**_R2_COMMON, 'n_images': 8, 'max_side': 448},
        },
        'r2_6f_512': {
            'description': 'Round 2: assistant_prefill + 6f×512px (32px align, q82, mtmd4096)',
            'vlm': {**_R2_COMMON, 'n_images': 6, 'max_side': 512},
        },
        'r2_6f_448': {
            'description': 'Round 2: assistant_prefill + 6f×448px (32px align, q82, mtmd4096)',
            'vlm': {**_R2_COMMON, 'n_images': 6, 'max_side': 448},
        },
        'r2_8f_384': {
            'description': 'Round 2: assistant_prefill + 8f×384px (32px align, q82, mtmd4096)',
            'vlm': {**_R2_COMMON, 'n_images': 8, 'max_side': 384},
        },
        'r2_4b_8f_512': {
            'description': 'Round 2: Qwen3-VL-4B-Instruct Q4_K_M + assistant_prefill + 8f×512px (32px align, q82)',
            'vlm': {
                **_R2_COMMON,
                'repo_id': 'unsloth/Qwen3-VL-4B-Instruct-GGUF',
                'quant_file': 'Q4_K_M',
                'mmproj': 'F16',
                'n_images': 8,
                'max_side': 512,
            },
        },
        'r3_7f_512_b320': {
            'description': 'Production Option 1: 7f×512px + BEFORE 320px + assistant_prefill + 32px align + q82 + mtmd4096',
            'vlm': {**_R2_COMMON, 'n_images': 7, 'max_side': 512, 'before_max_side': 320},
        },
        'r3_6f_512_b320': {
            'description': 'Option 2 (max speed): 6f×512px + BEFORE 320px + assistant_prefill + 32px align + q82 + mtmd4096',
            'vlm': {**_R2_COMMON, 'n_images': 6, 'max_side': 512, 'before_max_side': 320},
        },
    }
)


def _to_binary_gt(value: Any, anomaly_labels: tuple[str, ...] = ANOMALY_LABELS_DEFAULT) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    s = str(value).strip().lower()
    if s in anomaly_labels or s in _POSITIVE_STRINGS:
        return True
    if s in _NEGATIVE_STRINGS:
        return False
    raise ValueError(f'Unrecognized ground-truth label value: {value!r}')


def load_ground_truth(gt_path: str | Path | None) -> dict[str, bool]:
    """Load ground-truth anomaly labels from JSON or CSV into {task_id: is_anomaly}."""
    if not gt_path:
        return {}
    p = Path(gt_path)
    if not p.is_file():
        raise FileNotFoundError(f'Ground-truth file not found: {p}')

    out: dict[str, bool] = {}
    if p.suffix.lower() == '.json':
        data = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    raw = v.get('label', v.get('gt', v.get('anomaly', v.get('is_anomaly'))))
                else:
                    raw = v
                out[str(k)] = _to_binary_gt(raw)
        elif isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                tid = row.get('task_id') or row.get('clip_id') or row.get('clip') or row.get('id') or row.get('name')
                raw = row.get('label', row.get('gt', row.get('ground_truth', row.get('anomaly', row.get('is_anomaly')))))
                if tid is not None and raw is not None:
                    out[str(tid)] = _to_binary_gt(raw)
        else:
            raise ValueError(f'Unsupported JSON ground-truth structure in {p}')
        return out

    if p.suffix.lower() == '.csv':
        with open(p, newline='', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                tid = (
                    row.get('task_id')
                    or row.get('clip_id')
                    or row.get('clip')
                    or row.get('id')
                    or row.get('name')
                )
                raw = (
                    row.get('label')
                    if row.get('label') not in (None, '')
                    else row.get('gt')
                    if row.get('gt') not in (None, '')
                    else row.get('ground_truth')
                    if row.get('ground_truth') not in (None, '')
                    else row.get('anomaly')
                    if row.get('anomaly') not in (None, '')
                    else row.get('is_anomaly')
                )
                if tid and raw not in (None, ''):
                    out[str(tid).strip()] = _to_binary_gt(raw)
        return out

    raise ValueError(f'Unsupported ground-truth format: {p.suffix} (use .json or .csv)')


def _list_images(folder: Path) -> list[Path]:
    exts = {'.jpg', '.jpeg', '.png', '.webp'}
    imgs = [
        p for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in exts and p.name.lower() != 'sheet.jpg'
    ]
    return imgs


def discover_tasks(tasks_dir: str | Path, image_set: str = 'marked') -> list[dict[str, Any]]:
    """Discover exported VLM tasks under `tasks_dir`."""
    from exhibitflow_gpu import settings

    root = Path(tasks_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Tasks directory not found: {root}')

    task_dirs: list[Path] = []
    # Check if root itself is a single task dir
    if (root / image_set).is_dir() or (root / 'task.json').is_file():
        task_dirs = [root]
    else:
        for cand in sorted(root.iterdir()):
            if not cand.is_dir():
                continue
            if (cand / image_set).is_dir() or (cand / f'{image_set}_512').is_dir() or (cand / 'task.json').is_file() or _list_images(cand):
                task_dirs.append(cand)
        if not task_dirs:
            for tj in sorted(root.rglob('task.json')):
                task_dirs.append(tj.parent)

    tasks: list[dict[str, Any]] = []
    for tdir in task_dirs:
        meta: dict[str, Any] = {}
        for mf in ('task.json', 'meta.json'):
            mp = tdir / mf
            if mp.is_file():
                try:
                    meta = json.loads(mp.read_text(encoding='utf-8'))
                    break
                except Exception:
                    pass

        img_dir = next(
            (d for d in (tdir / image_set, tdir / f'{image_set}_512', tdir) if d.is_dir() and _list_images(d)),
            None,
        )
        if img_dir is None:
            continue
        imgs = [str(p) for p in _list_images(img_dir)]
        if not imgs:
            continue

        task_id = str(meta.get('task_id') or tdir.name)
        has_before = bool(meta.get('has_before')) or ('before' in Path(imgs[0]).stem.lower())
        times = meta.get('times')
        if not isinstance(times, list) or len(times) != len(imgs):
            if has_before:
                times = [None] + [round(i * 0.4, 2) for i in range(len(imgs) - 1)]
            else:
                times = [round(i * 0.4, 2) for i in range(len(imgs))]
        tid = meta.get('tid', 1)
        prompt_path = tdir / 'prompt.txt'
        if meta.get('prompt'):
            prompt = str(meta['prompt'])
        elif prompt_path.is_file():
            prompt = prompt_path.read_text(encoding='utf-8').strip()
        else:
            seq_times = [float(t) for t in times if t is not None]
            dt = (seq_times[-1] - seq_times[0]) / max(1, len(seq_times) - 1) if len(seq_times) > 1 else 0.4
            before_note = settings.BEFORE_NOTE if has_before else ''
            prompt = settings.PROMPT_TEMPLATE.format(n=len(imgs), dt=dt, tid=tid, before_note=before_note)

        tasks.append(
            {
                'task_id': task_id,
                'video_key': str(meta.get('video_key') or tdir.name),
                'segment': meta.get('segment') or {},
                'images': imgs,
                'times': times,
                'has_before': has_before,
                'before_frame': meta.get('before_frame'),
                'tid': tid,
                'prompt': prompt,
                'system': str(meta.get('system') or settings.SYSTEM_PROMPT),
            }
        )
    return tasks


def compute_classification_metrics(
    records: list[dict[str, Any]],
    gt_map: dict[str, bool],
    anomaly_labels: tuple[str, ...] = ANOMALY_LABELS_DEFAULT,
) -> dict[str, Any]:
    """Compute TP/FP/FN/TN, accuracy, precision, recall, and F1 over ground-truth clips."""
    tp = fp = fn = tn = 0
    parse_errors = 0
    errors = 0
    anom = {lbl.lower() for lbl in anomaly_labels}

    for rec in records:
        status = rec.get('status', 'ok')
        label = str(rec.get('label') or '').strip().lower()
        if status != 'ok' or label == 'error':
            errors += 1
        if label == 'parse_error' or label.startswith('invalid:'):
            parse_errors += 1

        tid = str(rec.get('task_id') or '')
        if tid not in gt_map:
            continue
        truth = bool(gt_map[tid])
        pred = label in anom
        if truth and pred:
            tp += 1
        elif not truth and pred:
            fp += 1
        elif truth and not pred:
            fn += 1
        else:
            tn += 1

    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else None
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if total and fn == 0 and tp == 0 else (0.0 if total else None))
    rec_val = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else (0.0 if total else None)

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'n_scored': total,
        'accuracy': round(acc, 3) if acc is not None else None,
        'precision': round(prec, 3) if prec is not None else None,
        'recall': round(rec_val, 3) if rec_val is not None else None,
        'f1': round(f1, 3) if f1 is not None else None,
        'parse_errors': parse_errors,
        'errors': errors,
    }


def _stat_pair(values: list[float], ndigits: int = 3) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None, None
    return round(statistics.mean(clean), ndigits), round(statistics.median(clean), ndigits)


def summarize_profile_run(
    profile: str,
    description: str,
    records: list[dict[str, Any]],
    gt_map: dict[str, bool],
) -> dict[str, Any]:
    """Aggregate classification metrics and latency/VRAM stats for one benchmark profile."""
    cls = compute_classification_metrics(records, gt_map)
    prep_mean, prep_p50 = _stat_pair([r.get('prep_s') for r in records], 3)
    gen_mean, gen_p50 = _stat_pair([r.get('generate_s') for r in records], 3)
    prompt_ms_vals = [
        r['prompt_ms'] if r.get('prompt_ms') is not None else (r['prefill_s'] * 1000.0 if r.get('prefill_s') is not None else None)
        for r in records
    ]
    prompt_mean, prompt_p50 = _stat_pair(prompt_ms_vals, 1)
    pred_mean, pred_p50 = _stat_pair([r.get('predicted_ms') for r in records], 1)
    cache_mean, cache_p50 = _stat_pair([r.get('cache_n') for r in records], 1)
    wall_mean, wall_p50 = _stat_pair([r.get('wall_s') for r in records], 3)
    vrams = [float(r['peak_mem_gb']) for r in records if r.get('peak_mem_gb') is not None]
    peak_vram = round(max(vrams), 2) if vrams else None

    return {
        'profile': profile,
        'description': description,
        'n_tasks': len(records),
        **cls,
        'prep_s_mean': prep_mean,
        'prep_s_p50': prep_p50,
        'generate_s_mean': gen_mean,
        'generate_s_p50': gen_p50,
        'prompt_ms_mean': prompt_mean,
        'prompt_ms_p50': prompt_p50,
        'predicted_ms_mean': pred_mean,
        'predicted_ms_p50': pred_p50,
        'cache_n_mean': cache_mean,
        'cache_n_p50': cache_p50,
        'wall_s_mean': wall_mean,
        'wall_s_p50': wall_p50,
        'peak_vram_gb': peak_vram,
    }


def _fmt_num(val: float | None, fmt: str = '.3f') -> str:
    return '-' if val is None else format(val, fmt)


def _fmt_pair(mean_v: float | None, p50_v: float | None, fmt: str = '.3f') -> str:
    if mean_v is None and p50_v is None:
        return '-'
    return f'{_fmt_num(mean_v, fmt)} / {_fmt_num(p50_v, fmt)}'


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render profile benchmark summaries as a Markdown table."""
    lines = [
        '| Profile | TP/FP/FN/TN | Acc | Prec | Rec | F1 | Prep mean/p50 (s) | Gen mean/p50 (s) | Prompt mean/p50 (ms) | Pred mean/p50 (ms) | Cache_n mean/p50 | Wall mean/p50 (s) | Peak VRAM (GB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        cm = f"{r['tp']}/{r['fp']}/{r['fn']}/{r['tn']}" if r.get('n_scored') else '-'
        lines.append(
            f"| `{r['profile']}` | {cm} | {_fmt_num(r.get('accuracy'))} | {_fmt_num(r.get('precision'))} | "
            f"{_fmt_num(r.get('recall'))} | {_fmt_num(r.get('f1'))} | "
            f"{_fmt_pair(r.get('prep_s_mean'), r.get('prep_s_p50'), '.3f')} | "
            f"{_fmt_pair(r.get('generate_s_mean'), r.get('generate_s_p50'), '.3f')} | "
            f"{_fmt_pair(r.get('prompt_ms_mean'), r.get('prompt_ms_p50'), '.1f')} | "
            f"{_fmt_pair(r.get('predicted_ms_mean'), r.get('predicted_ms_p50'), '.1f')} | "
            f"{_fmt_pair(r.get('cache_n_mean'), r.get('cache_n_p50'), '.1f')} | "
            f"{_fmt_pair(r.get('wall_s_mean'), r.get('wall_s_p50'), '.3f')} | "
            f"{_fmt_num(r.get('peak_vram_gb'), '.2f')} |"
        )
    return '\n'.join(lines) + '\n'


def _run_warmup(
    model: Any,
    tasks: list[dict[str, Any]],
    vlm_cfg: dict[str, Any],
    warmup_runs: int,
    adapt_fn: Any,
) -> None:
    """Warm up CUDA/ViT kernels and static prefix without caching tasks[0]'s images."""
    if warmup_runs <= 0 or not tasks:
        return
    if len(tasks) > 1:
        w_task = adapt_fn(tasks[-1], vlm_cfg)
        for _ in range(warmup_runs):
            model.infer(w_task)
        return
    # Single-task edge case: disable cache_prompt during warmup so tasks[0] isn't pre-cached
    w_task = adapt_fn(tasks[0], vlm_cfg)
    has_attr = hasattr(model, 'cache_prompt')
    prev_cache = getattr(model, 'cache_prompt', None)
    if has_attr:
        model.cache_prompt = False
    try:
        for _ in range(warmup_runs):
            model.infer(w_task)
    finally:
        if has_attr:
            model.cache_prompt = prev_cache


def compute_baseline_agreement(
    baseline_recs: list[dict[str, Any]],
    profile_recs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare predicted labels of a profile against baseline per task_id."""
    base_by_id: dict[str, str] = {}
    for rec in baseline_recs:
        tid = str(rec.get('task_id') or '')
        if tid and tid not in base_by_id:
            base_by_id[tid] = str(rec.get('label') or '').strip().lower()

    compared = 0
    exact_match = 0
    diffs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for rec in profile_recs:
        tid = str(rec.get('task_id') or '')
        if not tid or tid in seen_ids or tid not in base_by_id:
            continue
        seen_ids.add(tid)
        prof_lbl = str(rec.get('label') or '').strip().lower()
        base_lbl = base_by_id[tid]
        compared += 1
        if prof_lbl == base_lbl:
            exact_match += 1
        else:
            diffs.append({'task_id': tid, 'baseline': base_lbl, 'profile': prof_lbl})

    match_pct = round(100.0 * exact_match / compared, 1) if compared else None
    return {
        'n_compared': compared,
        'exact_match': exact_match,
        'match_pct': match_pct,
        'diffs': diffs,
    }


def _run_profile(
    profile_name: str,
    profile_spec: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    server_url: str | None = None,
    dry_run: bool = False,
    warmup_runs: int = 1,
    runs: int = 1,
) -> list[dict[str, Any]]:
    from exhibitflow_gpu import settings
    from exhibitflow_gpu.vlm import DryRunVLM, LlamaCppVLM, adapt_task, parse_response

    vlm_cfg = {**settings.MODELS['vlm'], **profile_spec['vlm']}
    if server_url:
        vlm_cfg['server_url'] = server_url

    if dry_run:
        model: Any = DryRunVLM(delay_s=0.0, label='touching')
    else:
        model = LlamaCppVLM(**vlm_cfg)
        if hasattr(model, 'warmup'):
            model.warmup()

    records: list[dict[str, Any]] = []
    try:
        if not dry_run:
            _run_warmup(model, tasks, vlm_cfg, warmup_runs, adapt_task)

        for _ in range(max(1, runs)):
            for task in tasks:
                try:
                    adapted = task if dry_run else adapt_task(task, vlm_cfg)
                except Exception as exc:  # noqa: BLE001
                    records.append(
                        {
                            'task_id': task['task_id'],
                            'status': 'error',
                            'error': f'{type(exc).__name__}: {exc}',
                            'label': 'error',
                            'wall_s': 0.0,
                        }
                    )
                    continue

                t0 = time.perf_counter()
                try:
                    text, n_in, extra = model.infer(adapted)
                    wall_s = time.perf_counter() - t0
                    parsed = parse_response(text)
                    records.append(
                        {
                            'task_id': task['task_id'],
                            'status': 'ok',
                            'raw': text,
                            'n_input_tokens': n_in,
                            'parsed': parsed,
                            'label': (parsed or {}).get('label', 'parse_error'),
                            'wall_s': round(wall_s, 3),
                            **(extra or {}),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    wall_s = time.perf_counter() - t0
                    records.append(
                        {
                            'task_id': task['task_id'],
                            'status': 'error',
                            'error': f'{type(exc).__name__}: {exc}',
                            'label': 'error',
                            'wall_s': round(wall_s, 3),
                        }
                    )
    finally:
        if hasattr(model, 'close'):
            model.close()
        if not dry_run and not server_url:
            time.sleep(0.3)
    return records


def _pick_evenly(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if k <= 0 or not items:
        return []
    n = len(items)
    if k >= n:
        return list(items)
    if k == 1:
        return [items[0]]
    return [items[(i * n) // k] for i in range(k)]


def select_stratified_tasks(
    tasks: list[dict[str, Any]],
    gt_map: dict[str, bool],
    max_tasks: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically subsample up to `max_tasks` keeping ALL anomaly positives when labeled."""
    _ = seed
    if not max_tasks or max_tasks <= 0 or len(tasks) <= max_tasks:
        return list(tasks)

    pos: list[dict[str, Any]] = []
    neg: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    for t in tasks:
        tid = str(t.get('task_id') or '')
        if tid in gt_map:
            (pos if gt_map[tid] else neg).append(t)
        else:
            other.append(t)

    if pos:
        if len(pos) >= max_tasks:
            picked = _pick_evenly(pos, max_tasks)
        else:
            rem = max_tasks - len(pos)
            pool = neg + other
            picked = pos + _pick_evenly(pool, rem)
    else:
        picked = _pick_evenly(tasks, max_tasks)

    keep = {id(t) for t in picked}
    return [t for t in tasks if id(t) in keep]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='A/B benchmark VLM optimization profiles on exported clips')
    ap.add_argument('--tasks-dir', required=True, help='Directory containing exported clip/task folders')
    ap.add_argument('--gt', default='', help='Optional ground-truth JSON or CSV file')
    ap.add_argument('--image-set', default='marked', help='Subfolder inside each clip dir (default: marked)')
    ap.add_argument(
        '--profiles',
        default='baseline,cat_a,early_stop_label,assistant_prefill,hoist_prefix,full_opt',
        help='Comma-separated profiles to run',
    )
    ap.add_argument('--server-url', default='', help='Optional existing llama-server URL (skips spawning per profile)')
    ap.add_argument('--warmup-runs', type=int, default=1, help='Warmup inferences before timing each profile')
    ap.add_argument('--runs', type=int, default=1, help='Repetitions over the clip set per profile')
    ap.add_argument('--stratified-max', type=int, default=0, help='Optional stratified cap keeping all positive clips (0 = all)')
    ap.add_argument('--seed', type=int, default=42, help='Deterministic selection seed')
    ap.add_argument('--ref-profile', default='', help='Reference profile for label agreement (default: baseline or first)')
    ap.add_argument('--out', default='', help='Optional output directory for Markdown, JSON, and CSV reports')
    ap.add_argument('--dry-run', action='store_true', help='Use DryRunVLM on CPU to validate harness & formatting')
    args = ap.parse_args(argv)

    profile_names = [p.strip() for p in args.profiles.split(',') if p.strip()]
    if not profile_names:
        raise SystemExit('At least one profile must be specified')
    for pname in profile_names:
        if pname not in PROFILES:
            raise SystemExit(f"Unknown profile '{pname}'. Valid profiles: {list(PROFILES)}")

    ref_profile = args.ref_profile.strip() if args.ref_profile.strip() else ('baseline' if 'baseline' in profile_names else profile_names[0])
    if ref_profile not in profile_names:
        raise SystemExit(f"Reference profile '{ref_profile}' must be included in --profiles ({profile_names})")

    tasks = discover_tasks(args.tasks_dir, image_set=args.image_set)
    if not tasks:
        raise SystemExit(f'No valid clip/task directories found under {args.tasks_dir}')
    gt_map = load_ground_truth(args.gt or None)
    total_discovered = len(tasks)
    if args.stratified_max and args.stratified_max > 0:
        tasks = select_stratified_tasks(tasks, gt_map, args.stratified_max, seed=args.seed)
        n_pos = sum(1 for t in tasks if gt_map.get(str(t.get('task_id') or '')) is True)
        n_neg = sum(1 for t in tasks if gt_map.get(str(t.get('task_id') or '')) is False)
        print(
            f'[bench_vlm_ab] Stratified subsample: {len(tasks)}/{total_discovered} tasks '
            f'(pos={n_pos}, neg={n_neg})',
            flush=True,
        )

    summary_rows: list[dict[str, Any]] = []
    all_details: dict[str, list[dict[str, Any]]] = {}
    for pname in profile_names:
        pspec = PROFILES[pname]
        print(f'[bench_vlm_ab] Running profile={pname} ({len(tasks)} tasks)...', flush=True)
        recs = _run_profile(
            pname,
            pspec,
            tasks,
            server_url=args.server_url or None,
            dry_run=args.dry_run,
            warmup_runs=max(0, args.warmup_runs),
            runs=max(1, args.runs),
        )
        all_details[pname] = recs
        summary_rows.append(summarize_profile_run(pname, pspec['description'], recs, gt_map))

    baseline_agreement: dict[str, dict[str, Any]] = {}
    if ref_profile in all_details:
        ref_recs = all_details[ref_profile]
        for pname in profile_names:
            baseline_agreement[pname] = compute_baseline_agreement(ref_recs, all_details[pname])

    md_table = format_markdown_table(summary_rows)
    print('\n' + md_table, flush=True)

    if baseline_agreement:
        agree_lines = [f'Reference label agreement (vs {ref_profile}):']
        for pname in profile_names:
            ag = baseline_agreement[pname]
            pct = f"{ag['match_pct']:.1f}%" if ag['match_pct'] is not None else '-'
            agree_lines.append(
                f"  - {pname}: {ag['exact_match']}/{ag['n_compared']} ({pct}), diffs={len(ag['diffs'])}"
            )
        agree_block = '\n'.join(agree_lines)
        print(agree_block + '\n', flush=True)

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        md_extra = ''
        if baseline_agreement:
            md_extra = f'\n### Reference Label Agreement (vs `{ref_profile}`)\n\n' + '\n'.join(
                f"- `{p}`: {baseline_agreement[p]['exact_match']}/{baseline_agreement[p]['n_compared']} "
                f"({baseline_agreement[p]['match_pct']}%)"
                for p in profile_names
            ) + '\n'
        (out_dir / 'vlm_ab_benchmark.md').write_text(
            f'# VLM A/B Optimization Benchmark\n\n- **Tasks:** `{len(tasks)}` (of `{total_discovered}`)\n'
            f'- **Ref Profile:** `{ref_profile}`\n- **Timestamp:** `{time.strftime("%Y-%m-%d %H:%M:%S")}`\n\n'
            + md_table
            + md_extra,
            encoding='utf-8',
        )
        (out_dir / 'vlm_ab_benchmark.json').write_text(
            json.dumps(
                {
                    'ref_profile': ref_profile,
                    'n_tasks_run': len(tasks),
                    'n_tasks_total': total_discovered,
                    'rows': summary_rows,
                    'baseline_agreement': baseline_agreement,
                    'details': all_details,
                },
                indent=2,
            ),
            encoding='utf-8',
        )
        csv_fields = list(summary_rows[0].keys())
        with open(out_dir / 'vlm_ab_benchmark.csv', 'w', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f'[bench_vlm_ab] Reports written to {out_dir}', flush=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())

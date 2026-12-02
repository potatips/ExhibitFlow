"""Chạy engine + VLM của nhiều camera SONG SONG cho một site job: mỗi camera một tiến trình con (exhibitflow_gpu/cam_worker.py).

Các tiến trình nạp model LẦN LƯỢT (khoá file) rồi mới chạy cùng lúc. Nếu SharedVLMServer đang chạy (`vlm_url`), các tiến trình
dùng chung URL đó để tiết kiệm VRAM; ngược lại mỗi tiến trình tự mở llama-server riêng.
"""
import json
import time
from pathlib import Path


def _newest(paths):
    paths = list(paths)
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def collect(croot):
    """Đọc kết quả một camera từ thư mục gốc của nó. Ném RuntimeError nếu thiếu."""
    tlp = _newest((croot / 'runs').glob('*/timeline.json'))
    rp = _newest((croot / 'results').glob('*/result.json'))
    if tlp is None or rp is None:
        raise RuntimeError('camera chạy xong nhưng không có timeline.json / result.json')
    out = json.loads(tlp.read_text(encoding='utf-8'))
    try:
        out['_run'] = json.loads((tlp.parent / 'run.json').read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        pass
    out['_result_dir'] = str(rp.parent)
    if (rp.parent / 'live.mp4').is_file():
        out['_live'] = str(rp.parent / 'live.mp4')
    votes = {}
    vp = croot / 'id_votes.json'
    if vp.is_file():
        try:
            votes = json.loads(vp.read_text(encoding='utf-8'))
        except Exception:  # noqa: BLE001
            votes = {}
    return out, {int(t): int(max(v, key=v.get)) for t, v in votes.items() if v}


def run(videos, root, settings, setup_args, log, local=False, max_parallel=None, poll_s=2.0, timeout_s=7200, on_progress=None, vlm_url=None, on_frame=None):
    """videos {cam: đường dẫn}; setup_args {cam: tham số cho site_live.setup}. Trả {cam: (timeline, id_map)}."""
    from exhibitflow_gpu import cam_worker
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cams = list(videos)
    n = max(1, int(max_parallel or len(cams)))
    out = {}
    for i in range(0, len(cams), n):
        batch, procs = cams[i:i + n], {}
        try:
            for cam in batch:
                croot = root / cam
                vlm_extra = {'server_url': vlm_url} if vlm_url else {'port': cam_worker.free_port()}
                cfg = dict(
                    root=str(croot),
                    video=str(videos[cam]),
                    demo=False,
                    local=bool(local),
                    settings=dict(settings),
                    extra=dict(models=dict(vlm=vlm_extra)),
                    flock=str(root / 'load.lock'),
                    setup=[dict(module='exhibitflow_gpu.floorplan.site_live', args=dict(setup_args[cam], root=str(croot)))],
                )
                procs[cam] = cam_worker.CamProc(cfg)
                log(f'[parallel] {cam}: đã mở tiến trình riêng (pid {procs[cam].pid})')
            t0, last = time.time(), {}
            snap_dt = 0.5 if on_frame is not None else poll_s
            sleep_dt = 0.025 if on_frame is not None else poll_s
            last_snap_t = 0.0
            snaps, views = {}, {}
            live_cam, last_seq = None, -1
            while True:
                now = time.time()
                if not views or now - last_snap_t >= snap_dt:
                    last_snap_t = now
                    snaps = {c: p.snap() for c, p in procs.items()}
                    views = {c: cam_worker.view_of(s) for c, s in snaps.items()}
                    for c, v in views.items():
                        if v['status'] == 'error':
                            raise RuntimeError(f'{c}: {v["error"]}')
                        key = (v['status'], round(v['progress'], 1))
                        if last.get(c) != key:
                            last[c] = key
                            log(f'[parallel] {c}: {v["status"]} {int(v["progress"] * 100)}%')
                    if on_progress:
                        slow = min(v['progress'] if v['status'] != 'done' else 1.0 for v in views.values())
                        on_progress((i + slow * len(batch)) / len(cams))
                    if all(v['status'] == 'done' for v in views.values()):
                        break
                if on_frame is not None and views:
                    cand = next((c for c in batch if views[c]['status'] != 'done'), None)
                    if cand is not None:
                        if cand != live_cam:
                            live_cam, last_seq = cand, -1
                        try:
                            fr = procs[live_cam].frame(last_seq)
                        except Exception:  # noqa: BLE001
                            fr = None
                        if fr and fr.get('jpg') is not None:
                            last_seq = int(fr['seq'])
                            alerts = (snaps.get(live_cam) or {}).get('alerts') or []
                            on_frame(
                                live_cam,
                                float(setup_args[live_cam].get('fps') or 25.0),
                                int(fr.get('fi') if fr.get('fi') is not None else 0),
                                last_seq,
                                fr['jpg'],
                                fr.get('ppl') or [],
                                alerts,
                            )
                if now - t0 > timeout_s:
                    raise RuntimeError('quá thời gian chờ các camera chạy song song')
                time.sleep(sleep_dt)
            for cam in batch:
                out[cam] = collect(root / cam)
        finally:
            for p in procs.values():
                try:
                    p.close()
                except Exception:  # noqa: BLE001
                    pass
    return out

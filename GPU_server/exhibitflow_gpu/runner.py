"""Cầu nối giữa GPU worker và pipeline ExhibitFlow.

- `State`: trạng thái dùng chung (frame mới nhất, track, alert, bộ đếm) cho server đọc.
- `PipelineRunner`: chạy `Engine` trong 1 thread, gắn `_frame_hook` / `_alert_hook` vào engine.
- `DemoRunner`: nguồn giả (không cần GPU / trọng số) để xem thử giao diện.
"""
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import tuning as _tuning

SEVERITY = {'stealing': 'high', 'holding': 'medium', 'touching': 'low'}

LIVE_MAX_WIDTH = int(os.environ.get('EXHIBITFLOW_LIVE_MAX_W', '960') or 960)
LIVE_JPEG_QUALITY = max(30, min(95, int(os.environ.get('EXHIBITFLOW_LIVE_QUALITY', '75') or 75)))
LIVE_MIN_ENCODE_DT = max(0.0, float(os.environ.get('EXHIBITFLOW_LIVE_MIN_DT', '0.02') or 0.02))
LIVE_RING_SIZE = max(2, int(os.environ.get('EXHIBITFLOW_LIVE_RING_SIZE', '6') or 6))


def encode_live_jpeg(bgr, max_w=LIVE_MAX_WIDTH, quality=LIVE_JPEG_QUALITY):
    """Resize nhẹ (chỉ cho live stream) và nén JPEG để truyền qua mạng mượt, giảm burst."""
    if bgr is None or getattr(bgr, 'size', 0) == 0:
        return None
    h, w = bgr.shape[:2]
    img = bgr
    if max_w > 0 and w > max_w:
        nh = max(2, int(round(h * max_w / w)))
        img = cv2.resize(bgr, (max_w, nh), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None

DEFAULT_SETTINGS = dict(
    # --- model ---
    vlm_backend='llama.cpp',
    vlm_n_images=5, vlm_max_side=512, vlm_max_new_tokens=96, vlm_short_json=True,
    vlm_min_conf=None,
    # --- pipeline ---
    pose_gate_norm_dist=1.5, queue_size=8, max_frames=0, alarm_show_sec=4.0,
    limit_cpu_threads=False,
    hand_batch=True,
    hand_process=False,
    tracker_threads=1, hand_threads=1, pose_threads=4,
    pose_gpu_preproc=True,
    pose_process=False,
    tracker_process=False,
    realtime=False, drop_frames=True, vlm_sync=False, vlm_enabled=True, render_live=True,
    weights_dir='', work_dir='work', use_cpu=False,
    pipeline_mode='full',
    scene_mode='first',
    vlm_prompt='', vlm_system_prompt='',
    # --- map 2D ---
    make_map=False,
    map_image='auto',
    homography=dict(src=[[0, 0], [1, 0], [1, 1], [0, 1]], dst=[[0, 0], [1, 0], [1, 1], [0, 1]]),
    # --- tinh chỉnh thuật toán ---
    tuning=dict(),
)


def _deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def overrides_from_settings(s):
    ov = _tuning.tuning_overrides(s.get('tuning') or {}, include_defaults=True)
    vlm = dict(n_images=int(s['vlm_n_images']), max_side=int(s['vlm_max_side']),
               max_new_tokens=int(s['vlm_max_new_tokens']), short_json=bool(s['vlm_short_json']))
    tracker = dict(backend='bytetrack_dma_ltc_proc', threads=max(1, int(s.get('tracker_threads') or 1))) if s.get('tracker_process') \
        else dict(backend='bytetrack_dma_ltc')
    from . import settings
    hand = {}
    hb = settings.MODELS['hand'].get('backend')
    if hb in ('rtmw', 'rtmw_proc'):
        hand = dict(backend='rtmw_proc', threads=max(1, int(s.get('hand_threads') or 1))) if s.get('hand_process') else dict(backend='rtmw')
        hand['batch'] = bool(s.get('hand_batch', True))
    pose = {}
    pb = settings.MODELS['pose'].get('backend')
    if pb in ('ultralytics_pose', 'ultralytics_pose_proc'):
        pose = dict(backend='ultralytics_pose_proc', threads=max(1, int(s.get('pose_threads') or 1))) if s.get('pose_process') \
            else dict(backend='ultralytics_pose')
        pose['gpu_preproc'] = bool(s.get('pose_gpu_preproc'))
    elif pb in ('rtmw_wholebody', 'rtmw_wholebody_proc'):
        pose = dict(backend='rtmw_wholebody_proc', threads=max(1, int(s.get('pose_threads') or 1))) if s.get('pose_process') \
            else dict(backend='rtmw_wholebody')
        pose['batch'] = bool(s.get('hand_batch', True))
    legacy = dict(models=dict(vlm=vlm, tracker=tracker, pose=pose, hand=hand),
                  rt=dict(pose_gate_norm_dist=float(s['pose_gate_norm_dist']) or None, queue_size=int(s['queue_size']),
                          alarm_show_sec=float(s['alarm_show_sec']), realtime=bool(s.get('realtime')),
                          limit_cpu_threads=bool(s.get('limit_cpu_threads')),
                          drop_frames=bool(s.get('drop_frames', True)),
                          vlm_sync=bool(s.get('vlm_sync', False)),
                          vlm_enabled=bool(s.get('vlm_enabled', True)),
                          render_live=bool(s.get('render_live', True))))
    t_map = s.get('tuning') if isinstance(s.get('tuning'), dict) else {}
    if s.get('pose_gate_floor_enabled') is not None and 'pose_gate_floor_enabled' not in t_map:
        legacy['rt']['pose_gate_floor_enabled'] = bool(s['pose_gate_floor_enabled'])
    if s.get('pose_gate_floor_m') is not None and 'pose_gate_floor_m' not in t_map:
        legacy['rt']['pose_gate_floor_m'] = float(s['pose_gate_floor_m'])
    _deep_merge(ov, legacy)
    if s.get('vlm_min_conf') not in (None, ''):
        ov['vlm_min_conf'] = float(s['vlm_min_conf'])
    if s.get('weights_dir'):
        ov['WEIGHT_ROOTS'] = [x.strip() for x in str(s['weights_dir']).split(',') if x.strip()]
    return ov


MODEL_KEYS = (
    'tracker_process', 'hand_process', 'pose_process', 'pose_gpu_preproc',
    'tracker_threads', 'hand_threads', 'pose_threads', 'hand_batch',
    'vlm_backend', 'vlm_n_images', 'vlm_max_side', 'vlm_max_new_tokens', 'vlm_short_json',
    'weights_dir', 'use_cpu', 'work_dir',
) + _tuning.RELOAD_KEYS


def need_components(s):
    from .service import components_for
    return components_for(s.get('pipeline_mode', 'full'))


def model_key(s):
    t = s.get('tuning') if isinstance(s.get('tuning'), dict) else {}
    return tuple(
        str(_tuning.resolve_value(t, k) if k in _tuning.PARAMS_BY_KEY else s.get(k))
        for k in MODEL_KEYS
    )


def auto_map(s):
    return bool(s.get('make_map')) and s.get('map_image', 'auto') in ('auto', 'default', '')


def _settings_prompt(name):
    from . import settings
    return getattr(settings, name)


def validate_prompt(text):
    """Thử format với số liệu mẫu để báo lỗi sớm."""
    try:
        text.format(n=8, dt=0.5, tid=1)
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f'Prompt không hợp lệ ({type(e).__name__}: {e}). Chỉ dùng biến {{n}} {{dt}} {{tid}}; dấu {{ }} khác phải viết {{{{ }}}}')
    return text


def apply_prompts(s):
    """Áp prompt từ cài đặt vào engine mỗi lần chạy; trống -> khôi phục prompt gốc."""
    from . import settings
    pt = (s.get('vlm_prompt') or '').strip() or settings.DEFAULT_PROMPT_TEMPLATE
    sp = (s.get('vlm_system_prompt') or '').strip() or settings.DEFAULT_SYSTEM_PROMPT
    settings.apply_overrides(dict(PROMPT_TEMPLATE=validate_prompt(pt), SYSTEM_PROMPT=sp))


def models_info():
    """Tên model đang cấu hình (đọc từ settings.MODELS)."""
    from . import settings
    M = settings.MODELS
    d, t, p, h, sg, v = (M.get(k) or {} for k in ('detector', 'tracker', 'pose', 'hand', 'segmenter', 'vlm'))
    vname = (f"{str(v.get('repo_id', '')).split('/')[-1].replace('-GGUF', '')} {v.get('quant_file', '')}".strip()
             if v.get('backend') == 'llama_cpp' else v.get('backend'))
    p_name = (f"RTMW WholeBody {p.get('mode', '')}".strip() if 'rtmw_wholebody' in str(p.get('backend'))
              else str(p.get('weights') or p.get('backend')))
    return [dict(role='Detector', name='YOLOX', detail=f"{d.get('ckpt')} · {d.get('test_size')} · fp16={d.get('fp16')}"),
            dict(role='Tracker', name='ByteTrack-DMA-LTC',
                 detail=f"ReID {t.get('reid_model') if t.get('with_reid') else 'off'} · LTC {t.get('ltc_ckpt')} · DMA {t.get('dma_ckpt')}"),
            dict(role='Pose', name=p_name, detail=p.get('backend')),
            dict(role='Hand', name=f"RTMW {h.get('mode', '')}".strip() if h.get('backend') in ('rtmw', 'rtmw_proc') else str(h.get('backend')),
                 detail='bundled in rtmw_wholebody' if 'rtmw_wholebody' in str(p.get('backend')) and h.get('backend') == 'none' else h.get('backend')),
            dict(role='Segmenter · DINO', name=str(sg.get('dino')), detail='Grounding-DINO · fp16=%s' % sg.get('fp16')),
            dict(role='Segmenter · SAM', name=str(sg.get('sam')), detail='SAM 2.1'),
            dict(role='VLM', name=vname, detail=f"{v.get('repo_id', '')} · mmproj {v.get('mmproj', '')} · ctx {v.get('ctx')}")]


def homography(h):
    src = np.array(h['src'], np.float32)
    dst = np.array(h['dst'], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


class State:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'snapshots').mkdir(exist_ok=True)
        (self.root / 'uploads').mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.settings_path = self.root / 'settings.json'
        self.settings = dict(DEFAULT_SETTINGS)
        if os.environ.get('EF_WEIGHTS_DIR'):
            self.settings['weights_dir'] = os.environ['EF_WEIGHTS_DIR']
        if self.settings_path.exists():
            try:
                self.settings.update(json.loads(self.settings_path.read_text(encoding='utf-8')))
            except Exception:
                pass
        if self.settings.get('map_image') in ('default', ''):
            self.settings['map_image'] = 'auto'
        if not isinstance(self.settings.get('tuning'), dict):
            self.settings['tuning'] = {}
        self.models_stage = lambda: ''
        self.models_state, self.models_msg = 'idle', ''
        self.map_version = 0
        self.stream_seq = 0
        self.reset()

    def save_settings(self, new):
        for k in ('vlm_prompt',):
            if (new.get(k) or '').strip():
                validate_prompt(new[k])
        clean_tuning = _tuning.validate_tuning(new['tuning']) if 'tuning' in new else None
        with self.lock:
            for k, v in new.items():
                if k == 'tuning':
                    self.settings['tuning'] = clean_tuning
                elif k in DEFAULT_SETTINGS:
                    self.settings[k] = v
            self.settings_path.write_text(json.dumps(self.settings, indent=2), encoding='utf-8')
        return self.settings

    def reset(self):
        with self.lock:
            self.status = 'idle'
            self.phase = ''
            self.message = ''
            self.source = None
            self.frame_jpeg = None
            self.frame_seq = 0
            self.frame_ring = deque(maxlen=LIVE_RING_SIZE)
            self.frame_encoded_idx = -1
            self.frame_people = []
            self.frame_size = (0, 0)
            self.people = []
            self.artifacts = []
            self.alerts = []
            self.detections_total = 0
            self.frame_idx = 0
            self.n_frames = 0
            self.fps = 0.0
            self.e2e_ms = 0.0
            self.started_at = None
            self.cam_name = 'CAM 1'
            self.logs = deque(maxlen=200)
            self.last_bgr = None
            self.last_tracks = []
            self.stage_ms = {}
            self._t_jpeg = 0.0
            self.map_path, self.map_H, self.map_info, self.map_projector, self.map_art_projector = None, None, None, None, None
            self.map_version += 1
            self.timeline = {}
            self.scene_contours = []
            self.run_id = None

    def log(self, msg):
        with self.lock:
            self.logs.append(f"{time.strftime('%H:%M:%S')}  {msg}")

    def set_frame(self, bgr, tracks, size, idx, n, fps, e2e, force=False, people=None):
        now = time.monotonic()
        with self.lock:
            self.frame_idx, self.n_frames, self.fps, self.e2e_ms = idx, n, fps, e2e
            self.last_bgr, self.last_tracks = bgr, tracks
        if not force and self._t_jpeg > 0.0 and (now - self._t_jpeg) < LIVE_MIN_ENCODE_DT:
            return
        jpg = encode_live_jpeg(bgr)
        if jpg is not None:
            with self.lock:
                self.frame_jpeg = jpg
                self.frame_seq += 1
                self.stream_seq += 1
                self.frame_encoded_idx = int(idx)
                self.frame_people = list(people) if people is not None else list(self.people)
                self.frame_size = size
                self._t_jpeg = now
                self.frame_ring.append((self.stream_seq, jpg, now))

    def get_ring_frames(self, after_seq=-1):
        """Trả danh sách (seq, jpg, ts) mới hơn after_seq; after_seq < 0 chỉ lấy frame mới nhất."""
        with self.lock:
            if after_seq < 0:
                if self.frame_jpeg is None:
                    return [], self.status
                return [(self.stream_seq, self.frame_jpeg, self._t_jpeg or time.monotonic())], self.status
            return [(s, jpg, ts) for s, jpg, ts in self.frame_ring if s > after_seq], self.status

    def add_alert(self, a):
        with self.lock:
            a['id'] = len(self.alerts) + 1
            self.alerts.append(a)

    def snapshot(self):
        with self.lock:
            sev = {'high': 0, 'medium': 0, 'low': 0}
            for a in self.alerts:
                sev[a['severity']] += 1
            return dict(models=dict(state=self.models_state,
                                    msg=self.models_msg or (self.models_stage() if self.models_state == 'loading' else '')),
                        map=self.map_version, run=self.run_id, status=self.status, phase=self.phase, message=self.message, source=self.source,
                        cam=self.cam_name, frame=self.frame_idx, n_frames=self.n_frames, fps=round(self.fps, 1), stage_ms=self.stage_ms,
                        e2e_ms=round(self.e2e_ms), people=self.people, artifacts=self.artifacts,
                        alerts=list(reversed(self.alerts))[:200], n_alerts=len(self.alerts), severity=sev,
                        detections=self.detections_total, logs=list(self.logs)[-40:],
                        elapsed=round(time.time() - self.started_at) if self.started_at else 0)


# ------------------------------------------------------------------ pipeline thật
class PipelineRunner:
    def __init__(self, state: State, local=False):
        self.state, self.thread, self.ctx, self.cancel = state, None, None, threading.Event()
        self.local = local
        self.engine, self.loader, self.load_lock = None, None, threading.Lock()
        self.frame_projector = None
        self._interactive_sam = None
        self._mask_op_lock = threading.Lock()
        self._last_scene_mask_ver = None
        state.models_stage = lambda: getattr(self.engine, 'stage', '') if self.engine is not None else ''

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def loading(self):
        return self.loader is not None and self.loader.is_alive()

    def preload(self):
        """Nạp model nếu chưa có / cấu hình model đã đổi."""
        if self.running() or self.loading():
            return
        eng = self.engine
        if eng is not None and eng.key == model_key(self.state.settings) and eng.covers(need_components(self.state.settings)):
            return
        self.loader = threading.Thread(target=self._load, daemon=True, name='model-loader')
        self.loader.start()

    def _load(self):
        st = self.state
        with self.load_lock:
            s = dict(st.settings)
            key = model_key(s)
            need = need_components(s)
            if self.engine is not None and self.engine.key == key and self.engine.covers(need):
                return
            with st.lock:
                st.models_state, st.models_msg = 'loading', ''
            st.log('Nạp model (lần đầu có thể tải trọng số, mất vài phút)...')
            try:
                proj_dir = str(Path(__file__).resolve().parents[1])
                if proj_dir not in sys.path:
                    sys.path.insert(0, proj_dir)
                if s.get('use_cpu'):
                    os.environ['CUDA_VISIBLE_DEVICES'] = ''
                from .service import Engine
                if self.engine is None:
                    self.engine = Engine()
                self.engine.load(overrides=overrides_from_settings(s), work_dir=str(Path(s.get('work_dir') or 'work').resolve()),
                                 out_dir=str(st.root / 'results'), dry_run_vlm=(s.get('vlm_backend') == 'dry_run'), key=key,
                                 components=need, local=self.local)
                with st.lock:
                    st.models_state = 'ready'
                st.log('Model đã sẵn sàng')
            except BaseException as e:
                tb = traceback.format_exc()
                with st.lock:
                    st.models_state, st.models_msg = 'error', f'{type(e).__name__}: {e}'
                st.log('LỖI nạp model: ' + tb[-600:])
                print(tb, flush=True)

    def start(self, video_path, mode=None, calibration=None):
        if self.running():
            raise RuntimeError('Pipeline đang chạy')
        if self.loading():
            raise RuntimeError('Model đang nạp, đợi vài phút rồi thử lại')
        self.state.reset()
        self.cancel.clear()
        self._last_scene_mask_ver = None
        self.state.source = Path(video_path).name
        self.state.status, self.state.phase, self.state.started_at = 'loading', 'Chuẩn bị', time.time()
        self.thread = threading.Thread(target=self._run, args=(str(video_path), mode, calibration), daemon=True, name='pipeline')
        self.thread.start()

    def stop(self):
        self.cancel.set()
        ctx = self.ctx
        if ctx is not None:
            ctx.stop.set()
        st = self.state
        with st.lock:
            if st.status == 'running':
                st.status, st.phase = 'finishing', 'Đang dừng...'
        st.log('Yêu cầu dừng...')

    @staticmethod
    def _project_norm_points(st, H, pts_norm):
        if not pts_norm:
            return np.zeros((0, 2), float)
        if st.map_projector is not None:
            return np.asarray(st.map_projector(pts_norm), float).reshape(-1, 2)
        proj = cv2.perspectiveTransform(np.array([[q] for q in pts_norm], np.float32), H)
        return proj.reshape(-1, 2)

    def _frame_hook(self, ctx, p, vis, perf):
        st = self.state
        self.ctx = ctx
        if self.cancel.is_set():
            ctx.stop.set()
        if st.status == 'loading':
            st.status, st.phase = 'running', 'Đang phân tích'
            st.cam_name = ctx.key
            st.log(f'Bắt đầu video {ctx.key}: {ctx.n} frame @ {ctx.fps:.1f}fps')
        H = np.array(st.map_H, np.float64) if st.map_H is not None else homography(st.settings['homography'])
        W, Hh = vis.shape[1], vis.shape[0]
        contact = {s['track_id'] for s in (p.states or []) if s['state'] == 'CONTACT_LIKE'}
        alarms = ctx.board.active(p.idx, int(ctx.rt['alarm_show_sec'] * ctx.fps), persist=ctx.rt.get('alarm_persist', True)) if (p.tracks) else {}
        if self.frame_projector is not None:
            people = self.frame_projector(p.tracks or [], (W, Hh), alarms, contact)
        else:
            people = []
            pts = []
            for r in p.tracks or []:
                x1, y1, x2, y2 = r['box']
                pts.append([((x1 + x2) / 2) / W, y2 / Hh])
            if pts:
                proj = self._project_norm_points(st, H, pts)
                for r, q in zip(p.tracks, proj):
                    if not np.isfinite(q).all():
                        continue
                    tid = r['id']
                    state = 'alert' if tid in alarms else 'contact' if tid in contact else 'idle'
                    people.append(dict(id=int(tid), x=float(q[0]), y=float(q[1]), state=state))
        st.timeline[int(p.idx)] = [
            [[int(r['id']), *(round(float(v), 4) for v in (r['box'][0] / W, r['box'][1] / Hh, r['box'][2] / W, r['box'][3] / Hh)),
              1 if r['id'] in contact else 0] for r in p.tracks or []],
            [[q['id'], round(q['x'], 4), round(q['y'], 4)] for q in people]]
        if ctx.scenes:
            lock = getattr(ctx, '_scene_mask_lock', None)
            if lock is not None:
                with lock:
                    mask_ver = tuple(int(sc.get('mask_version', 0)) for sc in ctx.scenes)
            else:
                mask_ver = tuple(int(sc.get('mask_version', 0)) for sc in ctx.scenes)
            if not st.scene_contours or mask_ver != self._last_scene_mask_ver:
                self.sync_state_artifacts_from_ctx()
                self._last_scene_mask_ver = mask_ver
        if p.idx % 20 == 0:
            acc = {}
            for stage, _, _, ms in list(ctx.rec.rows)[-300:]:
                acc.setdefault(stage, []).append(ms)
            st.stage_ms = {k: round(sum(v) / len(v)) for k, v in acc.items() if k != 'read'}
        st.people = people
        st.detections_total += len(p.tracks or [])
        st.set_frame(vis, [dict(id=r['id'], box=list(map(float, r['box']))) for r in p.tracks or []],
                     (W, Hh), p.idx, ctx.n, perf['fps'], perf['e2e_ms'],
                     force=bool(getattr(p, 'redraw', False)), people=people)

    def _serialize_scene_masks(self, ctx, scene_idx=None):
        sidx = ctx.cur_scene if scene_idx is None else int(scene_idx)
        with ctx._scene_mask_lock:
            sc = ctx.scenes[sidx]
            W, H = int(ctx.d['W']), int(ctx.d['H'])
            active = sc.get('active_aids')
            arts_out = []
            for a in sc.get('artifacts') or []:
                aid = int(a['id'])
                mk = (sc.get('masks') or {}).get(aid)
                if mk is None or not mk.any():
                    continue
                is_active = (active is None) or (aid in active)
                cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                polys = [
                    [[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in cv2.approxPolyDP(c, 1.5, True)[:, 0]]
                    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:4] if len(c) >= 3
                ]
                bx = a.get('box') or [0.0, 0.0, 0.0, 0.0]
                arts_out.append({
                    'id': aid,
                    'label': str(a.get('label') or 'exhibit'),
                    'score': round(float(a.get('score', 1.0)), 3),
                    'pedestal': bool(a.get('pedestal')),
                    'active': is_active,
                    'removed': not is_active,
                    'box_norm': [
                        round(float(bx[0]) / W, 5),
                        round(float(bx[1]) / H, 5),
                        round(float(bx[2]) / W, 5),
                        round(float(bx[3]) / H, 5),
                    ],
                    'contours_norm': polys,
                })
        return {'width': W, 'height': H, 'count': len(arts_out), 'artifacts': arts_out}

    def sync_state_artifacts_from_ctx(self):
        ctx = self.ctx
        if ctx is None:
            return
        st = self.state
        H_mat = np.array(st.map_H, np.float64) if st.map_H is not None else homography(st.settings['homography'])
        W, Hh = int(ctx.d['W']), int(ctx.d['H'])
        scene_contours, map_arts = [], []
        with ctx._scene_mask_lock:
            for sidx, sc in enumerate(ctx.scenes):
                active = sc.get('active_aids')
                ped_by_id = {
                    int(a['id']): bool(a.get('pedestal'))
                    for a in (sc.get('artifacts') or [])
                    if a.get('id') is not None
                }
                arts = []
                for aid, mk in (sc.get('masks') or {}).items():
                    if active is not None and int(aid) not in active:
                        continue
                    cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    polys = [[[round(float(x) / W, 4), round(float(y) / Hh, 4)] for x, y in cv2.approxPolyDP(c, 2.0, True)[:, 0]]
                             for c in sorted(cs, key=cv2.contourArea, reverse=True)[:3] if len(c) >= 3]
                    arts.append(dict(id=int(aid), c=polys))
                    if sidx == 0:
                        ys, xs = np.nonzero(mk)
                        if len(xs):
                            u_n, vc_n, vb_n = float(xs.mean()) / W, float(ys.mean()) / Hh, float(ys.max()) / Hh
                            is_ped = ped_by_id.get(int(aid), False)
                            art_proj = getattr(st, 'map_art_projector', None)
                            if art_proj is not None:
                                q = art_proj(u_n, vc_n, vb_n, pedestal=is_ped)
                            else:
                                q = self._project_norm_points(st, H_mat, [[u_n, vb_n]])[0]
                            if np.isfinite(q).all():
                                map_arts.append(dict(id=int(aid), x=float(q[0]), y=float(q[1]), pedestal=is_ped))
                scene_contours.append(dict(start=int(sc.get('start', 0)), arts=arts))
        with st.lock:
            st.scene_contours = scene_contours
            st.artifacts = map_arts

    def _get_interactive_sam(self):
        from . import settings as efs
        from .segmenter import InteractiveSAM
        eng = self.engine
        if eng is not None and eng.seg is not None and eng.seg.model is not None and not self.local:
            return eng.seg.model
        if self._interactive_sam is None:
            sg = (eng.models if eng and eng.models else efs.MODELS).get('segmenter') or {}
            sam_name = sg.get('sam', 'sam2.1_b.pt')
            device = sg.get('device', efs.GPU_A)
            self._interactive_sam = InteractiveSAM(sam=sam_name, device=device, offload=bool(self.local))
        return self._interactive_sam

    def get_live_masks(self):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        return self._serialize_scene_masks(ctx)

    def add_live_mask(self, mode, payload):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        work, native = ctx.get_latest_frames()
        if work is None:
            raise RuntimeError('Chưa có khung hình nào từ camera.')
        with self._mask_op_lock:
            sam = self._get_interactive_sam()
            with ctx._scene_mask_lock:
                sc = ctx.scenes[ctx.cur_scene]
                cur_arts = [dict(a) for a in (sc.get('artifacts') or [])]
                cur_masks = {int(k): v.copy() for k, v in (sc.get('masks') or {}).items()}
            next_id = max([int(a['id']) for a in cur_arts] + list(cur_masks.keys()), default=-1) + 1
            if hasattr(sam, 'segment_point'):
                if mode == 'box':
                    art, mk = sam.segment_box(work, payload['box_norm'], next_id, native_bgr=native)
                else:
                    art, mk = sam.segment_point(work, payload['x'], payload['y'], next_id, native_bgr=native)
            else:
                # GroundingDinoSAM đã nạp sẵn (chế độ không local)
                h, w = work.shape[:2]
                rgb_w = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
                nat_rgb = cv2.cvtColor(native, cv2.COLOR_BGR2RGB) if (native is not None and native.shape[:2] != (h, w)) else None
                with sam.lock:
                    if mode == 'box':
                        b = payload['box_norm']
                        bx = [min(b[0], b[2]) * w, min(b[1], b[3]) * h, max(b[0], b[2]) * w, max(b[1], b[3]) * h]
                        mk = sam.sam_box_hires(rgb_w, bx, native_rgb=nat_rgb)
                    else:
                        mk = sam.sam_point_hires(rgb_w, [float(payload['x']) * w, float(payload['y']) * h], native_rgb=nat_rgb)
                if mk is None or not mk.any():
                    raise RuntimeError('SAM không tách được vùng hiện vật.')
                ys, xs = np.nonzero(mk)
                art = dict(id=next_id, box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                           label='manual', score=1.0, pedestal=False, fallback=False)
            cur_arts.append(art)
            cur_masks[next_id] = mk
            ctx.replace_scene_artifacts(cur_arts, cur_masks, scene_idx=ctx.cur_scene)
            self.sync_state_artifacts_from_ctx()
        self.state.log(f'Đã thêm mask hiện vật #{next_id} ({mode})')
        return self._serialize_scene_masks(ctx)

    def delete_live_mask(self, aid):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        aid = int(aid)
        with self._mask_op_lock:
            with ctx._scene_mask_lock:
                sc = ctx.scenes[ctx.cur_scene]
                cur_arts = [dict(a) for a in (sc.get('artifacts') or []) if int(a['id']) != aid]
                cur_masks = {int(k): v.copy() for k, v in (sc.get('masks') or {}).items() if int(k) != aid}
            ctx.replace_scene_artifacts(cur_arts, cur_masks, scene_idx=ctx.cur_scene)
            self.sync_state_artifacts_from_ctx()
        self.state.log(f'Đã xoá mask hiện vật #{aid}')
        return self._serialize_scene_masks(ctx)

    def clear_live_masks(self):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        with self._mask_op_lock:
            ctx.replace_scene_artifacts([], {}, scene_idx=ctx.cur_scene)
            self.sync_state_artifacts_from_ctx()
        self.state.log('Đã xoá toàn bộ mask hiện vật trên khung hình hiện tại')
        return self._serialize_scene_masks(ctx)

    def resegment_live_masks(self):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        work, native = ctx.get_latest_frames()
        if work is None:
            raise RuntimeError('Chưa có khung hình nào từ camera.')
        from .common import mask_regions
        from . import settings as efs
        from .segmenter import SegmenterSession
        with self._mask_op_lock:
            det = getattr(getattr(self.engine, 'M', None), 'detector', None)
            pboxes = []
            if det is not None and efs.RT.get('artifact_person_filter', True):
                pboxes = [list(b[:4]) for b in det.detect(work) if b[4] >= efs.RT.get('artifact_person_min_score', 0.45)]
            eng = self.engine
            ephem_seg = None
            try:
                if eng is not None and eng.seg is not None and eng.seg.model is not None and not self.local:
                    seg_model = eng.seg.get()
                else:
                    spec = dict((eng.models if eng and eng.models else efs.MODELS)['segmenter'])
                    ephem_seg = SegmenterSession(spec, staged=True if self.local else 'auto')
                    seg_model = ephem_seg.get()
                arts, masks, _ = seg_model.segment(
                    mask_regions(work), 0, pboxes, {0: work}, {0: [dict(box=b) for b in pboxes]},
                    native_frame=mask_regions(native) if native is not None else None,
                )
            finally:
                if ephem_seg is not None:
                    ephem_seg.close()
            ctx.replace_scene_artifacts(arts, masks, scene_idx=ctx.cur_scene, ref_frame=work)
            self.sync_state_artifacts_from_ctx()
        self.state.log(f'Đã quét lại segmentation: {len(arts)} hiện vật')
        return self._serialize_scene_masks(ctx)

    def apply_live_masks(self, artifacts_spec):
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError('Chưa có phiên chạy nào đang hoạt động.')
        W, H = int(ctx.d['W']), int(ctx.d['H'])
        new_arts, new_masks = [], {}
        with self._mask_op_lock:
            for idx, item in enumerate(artifacts_spec or []):
                aid = int(item.get('id', idx))
                mk = np.zeros((H, W), dtype=np.uint8)
                polys = item.get('contours_norm') or []
                for poly in polys:
                    if len(poly) >= 3:
                        pts = np.array([[int(round(pt[0] * W)), int(round(pt[1] * H))] for pt in poly], dtype=np.int32)
                        cv2.fillPoly(mk, [pts], 1)
                if not mk.any() and item.get('box_norm') and len(item['box_norm']) == 4:
                    bx = item['box_norm']
                    x1, y1 = max(0, int(round(bx[0] * W))), max(0, int(round(bx[1] * H)))
                    x2, y2 = min(W, int(round(bx[2] * W))), min(H, int(round(bx[3] * H)))
                    if x2 > x1 and y2 > y1:
                        mk[y1:y2, x1:x2] = 1
                b_mk = mk.astype(bool)
                if not b_mk.any():
                    continue
                ys, xs = np.nonzero(b_mk)
                new_arts.append({
                    'id': aid,
                    'box': [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    'label': str(item.get('label') or 'preset'),
                    'score': float(item.get('score', 1.0)),
                    'pedestal': bool(item.get('pedestal', False)),
                    'fallback': False,
                })
                new_masks[aid] = b_mk
            ctx.replace_scene_artifacts(new_arts, new_masks, scene_idx=ctx.cur_scene)
            self.sync_state_artifacts_from_ctx()
        self.state.log(f'Đã nạp {len(new_arts)} mask hiện vật từ preset')
        return self._serialize_scene_masks(ctx)

    def snapshot_alert_frame(self):
        """Capture an immutable frame/tracks/idx snapshot before async clip export runs."""
        st = self.state
        with st.lock:
            bgr = st.last_bgr.copy() if st.last_bgr is not None else None
            tracks = list(st.last_tracks)
            fidx = int(st.frame_idx)
        return bgr, tracks, fidx

    def _alert_hook(self, ctx, task, rec, behavior, conf):
        st = self.state
        behavior = str(behavior or 'touching').lower()
        tid = int(task['tid'])
        art_ids = [int(a) for a in (task.get('artifact_ids') or [])]
        snap = task.get('_alert_frame_snap')
        if snap is not None:
            bgr, tracks, snap_fidx = snap
        else:
            with st.lock:
                bgr, tracks, snap_fidx = (st.last_bgr.copy() if st.last_bgr is not None else None), list(st.last_tracks), int(st.frame_idx)
        person_jpg = art_jpg = None
        if bgr is not None:
            tr = next((t for t in tracks if t['id'] == tid), None)
            if tr:
                x1, y1, x2, y2 = [int(v) for v in tr['box']]
                person_jpg = self._crop(bgr, x1, y1, x2, y2)
            for aid in art_ids[:1]:
                mk = None
                for sc in ctx.scenes:
                    mk = sc['masks'].get(aid)
                    if mk is not None:
                        break
                if mk is not None and mk.any():
                    ys, xs = np.nonzero(mk)
                    art_jpg = self._crop(bgr, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        aid_ = len(st.alerts) + 1
        files = {}
        for name, jpg in (('person', person_jpg), ('artifact', art_jpg)):
            if jpg is not None:
                fn = f'alert{aid_:04d}_{name}.jpg'
                (st.root / 'snapshots' / fn).write_bytes(jpg)
                files[name] = f'/snapshots/{fn}'
        parsed = rec.get('parsed') or {}
        seg = task.get('segment')
        clip_path = (ctx.dir / 'vlm_inputs' / seg / 'clip.mp4') if seg else None
        sheet_path = (ctx.dir / 'vlm_inputs' / seg / 'sheet.jpg') if seg else None
        g = next((g for g in ctx.inter.tasks if g.get('task_id') == task.get('task_id')), None)
        fps_val = max(float(getattr(ctx, 'fps', 25.0) or 25.0), 1.0)
        if g and g.get('window'):
            ws, we = g['window']
            start_s = round(ws / fps_val, 2)
            end_s = round(we / fps_val, 2)
        else:
            start_s = max(0.0, round(snap_fidx / fps_val - 3.0, 2))
            end_s = round(snap_fidx / fps_val, 2)
        decision = str(rec.get('decision') or 'ANOMALY').upper()
        conf_val = None if conf is None else round(float(conf), 2)
        st.add_alert(dict(time=time.strftime('%H:%M:%S'), video_time=round(snap_fidx / fps_val, 1),
                          start_s=start_s, end_s=end_s, segment=seg,
                          clip_path=str(clip_path) if (clip_path is not None and clip_path.is_file()) else None,
                          sheet_path=str(sheet_path) if (sheet_path is not None and sheet_path.is_file()) else None,
                          camera=ctx.key, track_id=tid, artifact_ids=art_ids, decision=decision,
                          behavior=behavior, confidence=conf_val, severity=SEVERITY.get(behavior, 'low'),
                          evidence=parsed.get('evidence') or '', person_img=files.get('person'),
                          artifact_img=files.get('artifact')))
        tag = f'CANDIDATE ({behavior})' if decision == 'CANDIDATE' else f'ALERT {behavior.upper()}'
        st.log(f'{tag} — người ID {tid}, hiện vật {art_ids} ({conf})')

    @staticmethod
    def _crop(img, x1, y1, x2, y2, pad=0.12):
        h, w = img.shape[:2]
        pw, ph = int((x2 - x1) * pad) + 4, int((y2 - y1) * pad) + 4
        x1, y1, x2, y2 = max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        c = img[y1:y2, x1:x2]
        s = 160 / max(c.shape[:2])
        if s < 1:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def _save_run(self, video, res, s):
        st = self.state
        v, perf, cfg = res['video'], res.get('performance') or {}, res.get('config') or {}
        rid = time.strftime('%Y%m%d_%H%M%S') + '_' + re.sub(r'[^\w.-]+', '_', Path(video).stem)[:40]
        d = st.root / 'runs' / rid
        d.mkdir(parents=True, exist_ok=True)

        def span(x):
            return [int(x['start_frame']), int(x['end_frame'])] if isinstance(x, dict) else [int(x[0]), int(x[1])]

        alerts = []
        for e in res.get('events', []):
            if e.get('decision') != 'ANOMALY':
                continue
            try:
                spans = [span(x) for x in (e.get('alarm_spans') or [])]
            except Exception:
                spans = []
            alerts.append(dict(tid=int(e['track_id']), behavior=e.get('behavior'), conf=e.get('vlm_confidence'),
                               artifact_id=e.get('artifact_id'), hand=e.get('hand'), start=int(e['start_frame']),
                               end=int(e['end_frame']), evidence=e.get('vlm_evidence'), spans=spans))
        has_map = bool(st.map_path and Path(st.map_path).is_file())
        if has_map:
            shutil.copy(st.map_path, d / 'map.png')
        try:
            size_mb = round(Path(video).stat().st_size / 1e6, 1)
        except OSError:
            size_mb = None
        with st.lock:
            frames, artifacts, scenes = dict(st.timeline), list(st.artifacts), list(st.scene_contours)
            alerts_ui = list(st.alerts)
        keep = ('pipeline_mode', 'scene_mode', 'max_frames', 'queue_size', 'pose_gate_norm_dist',
                'pose_gate_floor_enabled', 'pose_gate_floor_m', 'vlm_backend', 'vlm_n_images',
                'vlm_max_side', 'vlm_max_new_tokens', 'map_image', 'vlm_sync', 'tuning')
        info = dict(id=rid, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                    video=dict(name=v.get('name'), path=str(Path(video).resolve()), size_mb=size_mb, fps=v.get('fps'),
                               n_frames=v.get('n_frames'), width=v.get('width'), height=v.get('height'),
                               duration_s=round(v['n_frames'] / v['fps'], 2) if v.get('fps') else None),
                    mode=res.get('mode'), settings={k: s.get(k) for k in keep}, local=bool(self.local),
                    models=models_info(), prompt=dict(vlm=_settings_prompt('PROMPT_TEMPLATE'), system=_settings_prompt('SYSTEM_PROMPT')),
                    prepare=dict(res.get('prepare') or {}, map=st.map_info or dict(source='off')), load_times=cfg.get('load_times'),
                    environment=cfg.get('environment'), performance=perf, summary=res.get('summary'),
                    vlm_tasks=[{k: t.get(k) for k in (
                        'task', 'track_id', 'status', 'decision', 'label', 'confidence', 'n_images',
                        'n_input_tokens', 'n_output_tokens', 'latency_s', 'infer_s', 'prefill_s',
                        'prep_s', 'generate_s', 'prompt_ms', 'predicted_ms',
                        'cache_n', 'prompt_n', 'predicted_n', 'prompt_tok_per_s', 'output_tok_per_s',
                        'export_ms', 'queue_wait_s', 'error',
                    )} for t in res.get('vlm_tasks', [])],
                    alerts=alerts, alerts_ui=alerts_ui, has_map=has_map)
        (d / 'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        (d / 'timeline.json').write_text(json.dumps(dict(fps=v.get('fps'), n_frames=v.get('n_frames'), width=v.get('width'),
                                                         height=v.get('height'), frames=frames, alerts=alerts, artifacts=artifacts,
                                                         scenes=scenes), separators=(',', ':'), default=str), encoding='utf-8')
        with st.lock:
            st.run_id = rid
        st.log(f'Đã lưu kết quả lần chạy: {d}')

    def _make_map(self, video):
        """Tạo map 2D từ video bằng `exhibitflow_gpu.floorplan` (tiến trình riêng, CPU)."""
        st = self.state
        try:
            from .floorplan import FloorplanService
            from .common import video_fingerprint
            from .source import is_stream
            t0 = time.time()
            vp = Path(video)
            is_live = is_stream(vp)
            out = st.root / 'maps' / (f'live_{vp.stem}_{int(t0)}' if is_live else f'v{video_fingerprint(vp)}')
            if not is_live and (out / 'map.png').is_file() and (out / 'map_info.json').is_file():
                info, src = json.loads((out / 'map_info.json').read_text()), 'cache'
                st.log('Dùng lại map 2D đã tạo cho video này')
            else:
                st.log('Tạo map 2D từ video...')
                info, src = FloorplanService.generate_single_cam(video, out, log=st.log), 'computed'
            with st.lock:
                st.map_path, st.map_H = out / 'map.png', info['homography']
                st.map_info = dict(method=info['method'], source=src, seconds=round(time.time() - t0, 2))
                st.map_version += 1
            st.log(f"Map 2D sẵn sàng ({info['method']}, {src})")
        except BaseException as e:
            st.log(f'Không tạo được map 2D: {type(e).__name__}: {e}')

    def _make_calibrated_map(self, video, calibration):
        """Dựng map 2D mét trực tiếp từ file hiệu chuẩn camera (K, R, t)."""
        st = self.state
        try:
            from .floorplan import FloorplanService, make_calibrated_artifact_projector, make_calibrated_norm_projector
            t0 = time.time()
            vp = Path(video)
            out = st.root / 'maps' / f'calib_{vp.stem}_{int(t0)}'
            spec = calibration['spec']
            info = FloorplanService.generate_calibrated_single_cam(
                spec, out, room_bounds=calibration.get('room_bounds'), log=st.log
            )
            proj = make_calibrated_norm_projector(
                spec,
                info['T_world_to_norm'],
                room_bounds=calibration.get('room_bounds'),
                floor_elevation=calibration.get('floor_elevation') or spec.get('floor_elevation'),
            )
            art_proj = make_calibrated_artifact_projector(
                spec,
                info['T_world_to_norm'],
                room_bounds=calibration.get('room_bounds'),
                floor_elevation=calibration.get('floor_elevation') or spec.get('floor_elevation'),
            )
            with st.lock:
                st.map_path = out / 'map.png'
                st.map_H = info['homography']
                st.map_projector = proj
                st.map_art_projector = art_proj
                st.map_info = dict(method=info['method'], source='calibration', seconds=round(time.time() - t0, 2))
                st.map_version += 1
            st.log('Map 2D hiệu chuẩn sẵn sàng')
        except BaseException as e:
            st.log(f'Không tạo được map 2D từ hiệu chuẩn: {type(e).__name__}: {e}')

    def _run(self, video, mode=None, calibration=None):
        st = self.state
        map_thread = None
        try:
            s = dict(st.settings)
            if mode:
                s['pipeline_mode'] = mode
            eff_mode = s.get('pipeline_mode', 'full')
            apply_prompts(s)
            if calibration is not None:
                self._make_calibrated_map(video, calibration)
            elif auto_map(s):
                map_thread = threading.Thread(target=self._make_map, args=(video,), daemon=True, name='map-gen')
                map_thread.start()
            from .service import components_for
            eng = self.engine
            if eng is None or eng.key != model_key(s) or not eng.covers(components_for(eff_mode)):
                st.phase = 'Nạp model'
                with st.lock:
                    st.settings['pipeline_mode'] = eff_mode
                self._load()
                eng = self.engine
                if eng is None or not eng.ready:
                    raise RuntimeError(st.models_msg or 'Model nạp lỗi')
            from . import settings as efs
            efs.apply_overrides(overrides_from_settings(s))
            efs.RT['scene_step_sec'] = 0.2
            efs.RT['seg_ref_default'] = 'first' if s.get('scene_mode') == 'first' else 'auto'
            eng.on_stage = lambda m: setattr(st, 'phase', m)
            efs.RT['frame_hook'] = self._frame_hook
            efs.RT['alert_hook'] = self._alert_hook
            if calibration is not None:
                efs.RT['pose_gate_calibration'] = calibration
            else:
                efs.RT.pop('pose_gate_calibration', None)
            if map_thread is not None:
                st.phase = 'Tạo map 2D'
                map_thread.join()
            res = eng.run(video, max_frames=int(s.get('max_frames') or 0) or None, mode=eff_mode)
            try:
                self._save_run(video, res, s)
            except Exception:
                st.log('Không lưu được kết quả lần chạy: ' + traceback.format_exc()[-300:])
            with st.lock:
                st.status, st.phase = 'done', 'Hoàn tất'
            st.log(f"Xong: {res['summary']['n_alerts']} cảnh báo. Kết quả: {st.root / 'results'}")
        except BaseException as e:
            tb = traceback.format_exc()
            with st.lock:
                st.status, st.message = 'error', f'{type(e).__name__}: {e}'
            st.log('LỖI: ' + tb[-600:])
            print(tb, flush=True)
        finally:
            try:
                from . import settings as efs
                efs.RT.pop('frame_hook', None)
                efs.RT.pop('alert_hook', None)
                efs.RT.pop('pose_gate_calibration', None)
            except Exception:
                pass


# ------------------------------------------------------------------ demo (không cần GPU)
class DemoRunner(PipelineRunner):
    """Sinh frame giả: vài người đi quanh 3 hiện vật; thỉnh thoảng có alert. Chỉ để xem giao diện."""

    def preload(self):
        self.state.models_state = 'ready'

    def start(self, video_path):
        if self.running():
            raise RuntimeError('Pipeline đang chạy')
        self.state.reset()
        self.cancel.clear()
        self._last_scene_mask_ver = None
        self.state.source = Path(video_path).name if video_path else 'demo.mp4'
        self.state.status, self.state.phase, self.state.started_at = 'running', 'Demo (dữ liệu giả)', time.time()
        self.thread = threading.Thread(target=self._demo, daemon=True, name='demo')
        self.thread.start()

    def _demo(self):
        st = self.state
        W, H, n, fps = 960, 540, 900, 25.0
        arts = [(0.25, 0.55, 'Tượng đồng'), (0.55, 0.50, 'Bình gốm'), (0.8, 0.6, 'Tranh sơn dầu')]
        rng = np.random.default_rng(0)
        people = [dict(id=i + 1, ph=rng.uniform(0, 6.28), sp=rng.uniform(0.01, 0.025), cx=rng.uniform(.25, .75),
                       rx=rng.uniform(.15, .3)) for i in range(3)]
        st.cam_name = 'CAM 1'
        st.artifacts = [dict(id=i + 1, x=a[0], y=a[1]) for i, a in enumerate(arts)]
        st.log('Chế độ DEMO: dữ liệu giả lập, chưa chạy model thật')
        fake_ctx_fps = fps
        for idx in range(n):
            if self.cancel.is_set():
                break
            t0 = time.time()
            img = np.full((H, W, 3), (46, 40, 36), np.uint8)
            cv2.rectangle(img, (0, int(H * .62)), (W, H), (66, 58, 52), -1)
            for x, y, nm in arts:
                cv2.rectangle(img, (int(x * W) - 40, int(y * H) - 70), (int(x * W) + 40, int(y * H) + 10), (90, 130, 200), -1)
                cv2.putText(img, nm, (int(x * W) - 45, int(y * H) + 30), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1)
            ppl, tr = [], []
            for p in people:
                p['ph'] += p['sp']
                px = p['cx'] + p['rx'] * math.sin(p['ph'])
                py = 0.72 + 0.1 * math.sin(p['ph'] * 1.7 + p['id'])
                bw, bh = 60, 170
                x1, y1 = int(px * W - bw / 2), int(py * H - bh)
                near = any(abs(px - a[0]) < .08 and abs(py - a[1] - .15) < .12 for a in arts)
                col = (0, 0, 255) if near and idx % 300 > 200 else (0, 255, 255) if near else (0, 200, 0)
                cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), col, 2)
                cv2.putText(img, f"ID {p['id']}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1)
                ppl.append(dict(id=p['id'], x=px, y=py, state='alert' if col == (0, 0, 255) else 'contact' if near else 'idle'))
                tr.append(dict(id=p['id'], box=[x1, y1, x1 + bw, y1 + bh]))
            st.people = ppl
            st.detections_total += len(tr)
            st.set_frame(img, tr, (W, H), idx, n, 25.0, 40.0)
            if idx and idx % 300 == 250:
                beh = ['touching', 'holding', 'stealing'][(idx // 300) % 3]
                p = people[(idx // 300) % 3]
                x1 = int((p['cx'] + p['rx'] * math.sin(p['ph'])) * W) - 30
                crop = self._crop(img, x1, 120, x1 + 60, 400)
                fn = f'demo{len(st.alerts) + 1}.jpg'
                if crop:
                    (st.root / 'snapshots' / fn).write_bytes(crop)
                a = (idx // 300) % 3
                st.add_alert(dict(time=time.strftime('%H:%M:%S'), video_time=round(idx / fps, 1), camera='CAM 1',
                                  track_id=p['id'], artifact_ids=[a + 1], behavior=beh, confidence=0.8,
                                  severity=SEVERITY[beh], evidence='(demo) người đưa tay vào hiện vật',
                                  person_img=f'/snapshots/{fn}' if crop else None, artifact_img=None))
                st.log(f"ALERT {beh.upper()} — người ID {p['id']}, hiện vật {a + 1} (demo)")
            time.sleep(max(0, 1 / fake_ctx_fps - (time.time() - t0)))
        with st.lock:
            st.status, st.phase = 'done', 'Hoàn tất (demo)'

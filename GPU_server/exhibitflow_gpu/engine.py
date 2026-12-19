"""Engine realtime: các stage (detect -> track -> pose -> hand -> interact -> sink) chạy song song bằng thread + queue."""
import types

from . import still_gate
from .common import *  # noqa: F401,F403
from .interaction import (OnlineInteraction, WRIST_IDX, alarm_onset, decide, hand_anchor_point,  # noqa: F401
                          vlm_contact_indices)
from .perception import PersonTrackFilter, cosine_similarity, extract_track_embedding, torso_hsv_histogram


EOS = object()


class Packet:
    __slots__ = ('idx', 't_cap', 't_ready', 'work', 'native', 'dets', 'tracks', 'states', 'n_pose')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class LatencyRecorder:
    def __init__(self):
        self.rows = []    # list.append là thread-safe trong CPython

    def add(self, stage, idx, wait_ms, compute_ms):
        self.rows.append((stage, idx, wait_ms, compute_ms))

    def df(self):
        return pd.DataFrame(self.rows, columns=['stage', 'frame', 'wait_ms', 'compute_ms'])


class FrameStore:
    """Ring buffer ảnh gốc (thu nhỏ về store_long) để cắt ảnh VLM sau khi event kết thúc."""

    def __init__(self, capacity, native_wh, store_long):
        nw, nh = native_wh
        self.scale = min(1.0, store_long / max(nw, nh))
        self.size = (int(round(nw * self.scale)), int(round(nh * self.scale)))
        self.capacity, self.buf, self.lock = max(2, int(capacity)), OrderedDict(), threading.Lock()

    def put(self, idx, native):
        img = native if self.scale == 1.0 else cv2.resize(native, self.size, interpolation=cv2.INTER_AREA)
        with self.lock:
            self.buf[idx] = img
            while len(self.buf) > self.capacity:
                self.buf.popitem(last=False)

    def get(self, idx):
        with self.lock:
            return self.buf.get(idx)

    def oldest(self):
        with self.lock:
            return next(iter(self.buf), 0)


class AlarmBoard:
    """Bảng theo dõi các track đang cảnh báo / đã bị gắn cờ ANOMALY."""

    _SEVERITY = {'stealing': 4, 'holding': 3, 'touching': 2, 'normal': 1, 'uncertain': 0}

    def __init__(self, persist=None):
        self.lock, self.alarms = threading.Lock(), []
        self.flagged = {}
        self.inherited_from = {}
        self.flag_roots = {}
        self.persist = persist

    def add(self, alarm):
        with self.lock:
            self.alarms.append(alarm)
            tid = alarm['tid']
            shown_from = int(alarm.get('shown_from', 0))
            behavior = alarm.get('behavior')
            prev = self.flagged.get(tid)
            if prev is None:
                self.flagged[tid] = dict(behavior=behavior, first_frame=shown_from)
            else:
                if behavior:
                    cur_r = self._SEVERITY.get(str(prev.get('behavior') or '').lower(), -1)
                    new_r = self._SEVERITY.get(str(behavior).lower(), -1)
                    if new_r >= cur_r:
                        prev['behavior'] = behavior
                prev['first_frame'] = min(prev['first_frame'], shown_from)
            self.flag_roots.setdefault(tid, tid)

    def revoke(self, tid=None, segment=None, artifact_id=None):
        """Gỡ các báo động khớp điều kiện và dựng lại bảng cờ (bao gồm cả track kế thừa)."""
        with self.lock:
            kept = []
            removed = 0
            for a in self.alarms:
                match = True
                if tid is not None and int(a.get('tid', -1)) != int(tid):
                    match = False
                if match and segment is not None and a.get('segment') != segment:
                    match = False
                if match and artifact_id is not None:
                    aids = [int(x) for x in (a.get('artifact_ids') or ())]
                    if int(artifact_id) not in aids:
                        match = False
                if match:
                    removed += 1
                else:
                    kept.append(a)
            if removed == 0:
                return 0
            self.alarms = kept
            new_flagged = {}
            for a in self.alarms:
                a_tid = a['tid']
                shown_from = int(a.get('shown_from', 0))
                behavior = a.get('behavior')
                prev = new_flagged.get(a_tid)
                if prev is None:
                    new_flagged[a_tid] = dict(behavior=behavior, first_frame=shown_from)
                else:
                    if behavior:
                        cur_r = self._SEVERITY.get(str(prev.get('behavior') or '').lower(), -1)
                        new_r = self._SEVERITY.get(str(behavior).lower(), -1)
                        if new_r >= cur_r:
                            prev['behavior'] = behavior
                    prev['first_frame'] = min(prev['first_frame'], shown_from)
            for child_tid in list(self.inherited_from.keys()):
                root = self.flag_roots.get(child_tid)
                if root in new_flagged:
                    if child_tid not in new_flagged:
                        old_ff = self.flagged.get(child_tid, {}).get('first_frame', new_flagged[root]['first_frame'])
                        new_flagged[child_tid] = dict(behavior=new_flagged[root].get('behavior'), first_frame=old_ff)
                elif child_tid not in new_flagged:
                    self.inherited_from.pop(child_tid, None)
                    self.flag_roots.pop(child_tid, None)
            for t in list(self.flag_roots.keys()):
                if t not in new_flagged:
                    self.flag_roots.pop(t, None)
            for t in new_flagged:
                self.flag_roots.setdefault(t, t)
            self.flagged = new_flagged
            return removed

    def inherit(self, new_tid, src_tid, frame):
        """Kế thừa cờ ANOMALY từ src_tid sang new_tid tại frame (giữ nguyên self.alarms cho báo động gốc)."""
        new_tid, src_tid, frame = int(new_tid), int(src_tid), int(frame)
        with self.lock:
            src = self.flagged.get(src_tid)
            if src is None or new_tid in self.flagged:
                return False
            self.flagged[new_tid] = dict(behavior=src.get('behavior'), first_frame=frame)
            self.inherited_from[new_tid] = src_tid
            self.flag_roots[new_tid] = self.flag_roots.get(src_tid, src_tid)
            return True

    def flagged_items(self):
        """Bản sao an toàn luồng của các track đang mang cờ kèm root_tid."""
        with self.lock:
            return {
                tid: dict(info, root_tid=self.flag_roots.get(tid, tid))
                for tid, info in self.flagged.items()
            }

    def active(self, frame, hold_frames, persist=None):
        use_persist = bool(RT.get('alarm_persist', True)) if (persist is None and self.persist is None) else (
            bool(self.persist) if persist is None else bool(persist))
        with self.lock:
            if use_persist:
                out = {}
                for a in self.alarms:
                    if a.get('shown_from', 0) <= frame:
                        tid = a['tid']
                        info = self.flagged.get(tid) or {}
                        out[tid] = dict(a, behavior=info.get('behavior') or a.get('behavior'))
                for tid, info in self.flagged.items():
                    if tid not in out and info.get('first_frame', 0) <= frame:
                        out[tid] = dict(tid=tid, behavior=info.get('behavior'), shown_from=info.get('first_frame', 0))
                return out
            out = {}
            for a in self.alarms:
                if a.get('shown_from', 0) <= frame <= a.get('shown_from', 0) + hold_frames:
                    tid = a['tid']
                    info = self.flagged.get(tid) or {}
                    out[tid] = dict(a, behavior=info.get('behavior') or a.get('behavior'))
            for tid in self.inherited_from:
                if tid not in out and tid in self.flagged:
                    info = self.flagged[tid]
                    ff = info.get('first_frame', 0)
                    if ff <= frame <= ff + hold_frames:
                        out[tid] = dict(tid=tid, behavior=info.get('behavior'), shown_from=ff)
            return out


def _box_center_h(box):
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(y2 - y1, 1.0)


def _ema_norm(prev, cur, alpha=0.7):
    if cur is None:
        return prev
    arr = np.asarray(cur, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return prev
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-6:
        return prev
    arr = arr / norm
    if prev is None or prev.shape != arr.shape:
        return arr
    blended = alpha * prev + (1.0 - alpha) * arr
    bn = float(np.linalg.norm(blended))
    return (blended / bn) if bn > 1e-6 else arr


class FlagInheritor:
    """Kế thừa cờ ANOMALY qua đổi ID bằng OSNet ReID (nếu tracker lộ embedding) hoặc fallback HSV vùng thân + vị trí.

    Ràng buộc: chỉ kế thừa khi track cũ đã mất <= max_gap_sec và mỗi cờ kế thừa tối đa 1 track tại một thời điểm.
    """

    def __init__(self, fps=25.0, cfg=None):
        self.fps = max(float(fps or 25.0), 1e-3)
        self._cfg_override = cfg
        self._tracks = {}

    def reset(self):
        self._tracks.clear()

    def _cfg(self):
        base = dict(RT.get('flag_inherit') or {})
        if self._cfg_override:
            base.update(self._cfg_override)
        return base

    def _prune(self, frame_idx, keep_frames, flagged):
        stale = [
            tid for tid, st in self._tracks.items()
            if (frame_idx - st['last_frame'] > keep_frames) and (tid not in flagged)
        ]
        for tid in stale:
            self._tracks.pop(tid, None)

    def step(self, frame_idx, tracks, work, board):
        cfg = self._cfg()
        if not cfg.get('enabled', True):
            return {}
        fidx = int(frame_idx)
        tracks = tracks or []
        current_tids = set()

        for rec in tracks:
            tid = int(rec['id'])
            current_tids.add(tid)
            box = [float(v) for v in rec['box']]
            reid_raw = extract_track_embedding(rec)
            # Fallback khi tracker không lộ embedding OSNet: histogram màu HSV vùng thân trên ảnh work
            hsv_raw = torso_hsv_histogram(work, box) if work is not None else None
            st = self._tracks.get(tid)
            if st is None:
                reid_vec = _ema_norm(None, reid_raw)
                hsv_vec = _ema_norm(None, hsv_raw)
                self._tracks[tid] = dict(
                    first_frame=fidx,
                    last_frame=fidx,
                    first_box=box,
                    box=box,
                    first_reid_feat=reid_vec,
                    reid_feat=reid_vec,
                    first_hsv_feat=hsv_vec,
                    hsv_feat=hsv_vec,
                )
            else:
                st['last_frame'] = fidx
                st['box'] = box
                st['reid_feat'] = _ema_norm(st['reid_feat'], reid_raw)
                st['hsv_feat'] = _ema_norm(st['hsv_feat'], hsv_raw)
                if st['first_reid_feat'] is None and st['reid_feat'] is not None:
                    st['first_reid_feat'] = st['reid_feat']
                if st['first_hsv_feat'] is None and st['hsv_feat'] is not None:
                    st['first_hsv_feat'] = st['hsv_feat']

        flagged = board.flagged_items()
        if not flagged or not current_tids:
            return {}

        max_gap_frames = max(0, int(round(float(cfg.get('max_gap_sec', 3.0)) * self.fps)))
        max_dist = float(cfg.get('max_center_dist_norm', 2.0))
        min_cos = float(cfg.get('reid_cos', 0.7))

        # Mỗi cờ (root_tid) chỉ gắn tối đa 1 track hoạt động tại một thời điểm
        active_roots = {info['root_tid'] for tid, info in flagged.items() if tid in current_tids}
        donors_by_root = {}
        for tid, info in flagged.items():
            root = info['root_tid']
            if root in active_roots or tid not in self._tracks:
                continue
            prev = donors_by_root.get(root)
            if prev is None or self._tracks[tid]['last_frame'] > self._tracks[prev]['last_frame']:
                donors_by_root[root] = tid

        candidates = [tid for tid in current_tids if tid not in flagged and tid in self._tracks]
        if not donors_by_root or not candidates:
            self._prune(fidx, max(300, max_gap_frames * 2), flagged)
            return {}

        scored = []
        for root, src_tid in donors_by_root.items():
            src_st = self._tracks[src_tid]
            src_last = src_st['last_frame']
            gap_now = fidx - src_last
            if gap_now < 1 or gap_now > max_gap_frames:
                continue
            acx, acy, ah = _box_center_h(src_st['box'])

            for cand_tid in candidates:
                cand_st = self._tracks[cand_tid]
                # Chỉ kế thừa cho track mới xuất hiện SAU khi track cũ mất
                appear_gap = cand_st['first_frame'] - src_last
                if appear_gap < 1 or appear_gap > max_gap_frames:
                    continue
                bcx, bcy, bh = _box_center_h(cand_st['first_box'])
                dist_norm = math.hypot(bcx - acx, bcy - acy) / max(0.5 * (ah + bh), 1.0)
                if dist_norm > max_dist:
                    continue

                cand_reid = cand_st['first_reid_feat'] if cand_st['first_reid_feat'] is not None else cand_st['reid_feat']
                cand_hsv = cand_st['first_hsv_feat'] if cand_st['first_hsv_feat'] is not None else cand_st['hsv_feat']
                if src_st['reid_feat'] is not None and cand_reid is not None and src_st['reid_feat'].shape == cand_reid.shape:
                    sim = cosine_similarity(src_st['reid_feat'], cand_reid)
                    method = 'reid'
                elif src_st['hsv_feat'] is not None and cand_hsv is not None:
                    sim = cosine_similarity(src_st['hsv_feat'], cand_hsv)
                    method = 'hsv_fallback'
                else:
                    continue

                if sim >= min_cos:
                    scored.append((sim, -dist_norm, root, src_tid, cand_tid, method, dist_norm, gap_now))

        scored.sort(reverse=True)
        used_roots, used_cands, inherited = set(), set(), {}
        for sim, _, root, src_tid, cand_tid, method, dist_norm, gap_now in scored:
            if root in used_roots or cand_tid in used_cands:
                continue
            if board.inherit(cand_tid, src_tid, frame=fidx):
                used_roots.add(root)
                used_cands.add(cand_tid)
                inherited[cand_tid] = dict(
                    src_tid=src_tid, root_tid=root, method=method,
                    sim=round(sim, 4), dist_norm=round(dist_norm, 4), gap_frames=gap_now,
                )

        self._prune(fidx, max(300, max_gap_frames * 2), flagged)
        return inherited


class GpuMonitor(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True, name='gpu-monitor')
        self.interval, self.samples, self._stop_ev = interval, [], threading.Event()

    def run(self):
        exe = shutil.which('nvidia-smi')
        if not exe:
            return
        while not self._stop_ev.is_set():
            try:
                out = subprocess.run([exe, '--query-gpu=index,utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
                t = time.perf_counter()
                for line in out.strip().splitlines():
                    i, u, m = [x.strip() for x in line.split(',')]
                    self.samples.append(dict(t=t, gpu=int(i), util=float(u), mem_mb=float(m)))
            except Exception:
                pass
            self._stop_ev.wait(self.interval)

    def stop(self):
        self._stop_ev.set()


class Stage(threading.Thread):
    def __init__(self, name, fn, in_q, out_q, ctx, flush=None, after=None):
        super().__init__(daemon=True, name=f'stage-{name}')
        self.sname, self.fn, self.in_q, self.out_q, self.ctx, self.flush = name, fn, in_q, out_q, ctx, flush
        self.after = after          # gọi sau khi frame đã chuyển tiếp (không tính vào thời gian xử lý của stage)
        self.busy_s, self.n = 0.0, 0

    def _emit(self, outs):
        for o in outs:
            o.t_ready = time.perf_counter()
            self.out_q.put(o)

    def run(self):
        failed = False
        while True:
            pkt = self.in_q.get()
            if pkt is EOS:
                if not failed and self.flush is not None:
                    try:
                        self._emit(self.flush() or [])
                        if self.after is not None:
                            self.after()
                    except Exception:
                        self.ctx.errors.append((self.sname, traceback.format_exc()))
                self.out_q.put(EOS)
                return
            if failed or self.ctx.stop.is_set():
                continue     # stage đã lỗi / người dùng bấm dừng: bỏ frame còn trong queue, vẫn rút queue để stage trước không bị kẹt
            try:
                t0 = time.perf_counter()
                outs = self.fn(pkt)
                t1 = time.perf_counter()
                self.ctx.rec.add(self.sname, pkt.idx, (t0 - pkt.t_ready) * 1e3, (t1 - t0) * 1e3)
                self.busy_s += t1 - t0
                self.n += 1
                self._emit([pkt] if outs is None else outs)
                if self.after is not None:
                    self.after()
            except Exception:
                failed = True
                self.ctx.errors.append((self.sname, traceback.format_exc()))
                self.ctx.stop.set()


class VideoRun:
    """Trạng thái của 1 lần chạy (1 video × 1 cấu hình model × 1 mode)."""

    def __init__(self, exp, key, d, M, vlm, mode, rt, art):
        self.exp, self.key, self.d, self.M, self.vlm, self.mode, self.rt = exp, key, d, M, vlm, mode, rt
        self.fps, self.n, self.S = d['fps'], d['n'], d['S']
        self.dir = settings.OUT / key
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        cap = self.n + 1 if mode == 'sequential' else rt['ring_seconds'] * self.fps
        self.store = FrameStore(cap, (d['NW'], d['NH']), rt['store_long'])
        self.Sst = self.store.size[0] / d['W']
        self.rec, self.board = LatencyRecorder(), AlarmBoard(persist=rt.get('alarm_persist', True))
        self.flagged = self.board.flagged
        self.stop, self.errors = threading.Event(), []
        self.tracks, self.t_cap, self.frame_log = {}, {}, []
        self.dropped = []
        self.last_frame = -1
        self.vlm_hold = threading.Event()   # đang dừng luồng video để đợi VLM (vlm_sync): reader không đọc frame mới
        self.pauses, self.last_pkt, self.last_alarm_n = [], None, 0
        self.art = art                      # mask hiện vật đã tính ở bước chuẩn bị (prepare_artifacts)
        self.person_filter = PersonTrackFilter(cfg=rt.get('person_filter'), work_width=d['W'])
        self.flag_inheritor = FlagInheritor(fps=self.fps, cfg=rt.get('flag_inherit'))
        self.inter = OnlineInteraction(self)
        from .floorplan.pose_gate import build_floor_pose_gate
        self._floor_gate = build_floor_pose_gate(rt.get('pose_gate_calibration'), (d['W'], d['H']))
        self.pose_gate_2d_passed = 0
        self.pose_gate_floor_skipped = 0
        self.pose_gate_floor_failopen = 0
        if art.error:
            print(f'  {key}: không có hiện vật (segmentation lỗi) -> không có event chạm')
        self.artifact_by_id = {a['id']: a for a in art.artifacts}     # mọi cảnh (id duy nhất)
        self.scenes = []
        for sc in (art.scenes or [dict(start=0, ref_idx=0, artifacts=art.artifacts, masks=art.masks)]):
            union = np.zeros((d['H'], d['W']), bool)
            for mk in sc['masks'].values():
                union |= mk
            # khoảng cách (px, ảnh work) tới hiện vật gần nhất -> lọc người cần chạy pose/hand
            dist = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5) if union.any() else None
            active_aids = {int(aid) for aid in (sc.get('masks') or {}).keys()}
            dist_by_aid, floor_footprints = self._build_scene_gate_cache(sc.get('artifacts'), sc.get('masks'))
            self.scenes.append(dict(
                sc, union=union, dist=dist, active_aids=active_aids, mask_version=0,
                dist_by_aid=dist_by_aid, floor_footprints=floor_footprints,
            ))
        self.scene_starts = [sc['start'] for sc in self.scenes]
        self._ref_idxs = {int(sc.get('ref_idx', sc.get('start', 0))) for sc in self.scenes}
        self.ref_frames = {}
        self.cur_scene = 0
        sc0 = self.scenes[0]
        self.inter.set_artifacts(
            sc0['artifacts'],
            sc0['masks'],
            ref_idx=sc0.get('ref_idx', sc0.get('start', 0)),
            scene_start=sc0.get('start', 0),
            ref_frame=sc0.get('ref_frame'),
        )
        self.sink_times = deque(maxlen=30)
        self.writer = None
        self.pending_clips = {}
        self.pending_clips_lock = threading.Lock()
        self._pending_still_alarms = []
        self._pending_still_lock = threading.Lock()
        self._scene_mask_lock = threading.Lock()
        self._latest_native = None
        self._latest_work = None
        self._latest_frame_lock = threading.Lock()
        self._clip_exec = None

    def get_latest_frames(self):
        """Trả bản sao an toàn (work_bgr, native_bgr) của frame mới nhất."""
        with self._latest_frame_lock:
            w = self._latest_work.copy() if self._latest_work is not None else None
            n = self._latest_native.copy() if self._latest_native is not None else None
        return w, n

    def _build_scene_gate_cache(self, artifacts, masks):
        """Tính sẵn distance map từng hiện vật và footprint sàn (nếu có calibration) cho Pose Gate."""
        dist_by_aid = {}
        for aid, mk in (masks or {}).items():
            if mk is not None and np.asarray(mk).any():
                dist_by_aid[int(aid)] = cv2.distanceTransform((~np.asarray(mk, dtype=bool)).astype(np.uint8), cv2.DIST_L2, 5)
        floor_gate = getattr(self, '_floor_gate', None)
        floor_footprints = floor_gate.build_footprints(artifacts, masks) if floor_gate is not None else {}
        return dist_by_aid, floor_footprints

    def get_scene_snapshot(self, idx):
        """Lấy ảnh chụp tham chiếu bất biến của cảnh tại frame idx."""
        with self._scene_mask_lock:
            sc = self.scenes[self.scene_index(idx)]
            active = sc.get('active_aids')
            if active is None:
                return sc['union'], list(sc['artifacts']), dict(sc['masks']), sc['dist']
            arts = [a for a in (sc.get('artifacts') or []) if int(a['id']) in active]
            masks = {aid: mk for aid, mk in (sc.get('masks') or {}).items() if int(aid) in active}
            return sc['union'], arts, masks, sc['dist']

    def get_pose_gate_snapshot(self, idx):
        """Lấy ảnh chụp distance map + footprint sàn các hiện vật đang hoạt động tại frame idx."""
        with self._scene_mask_lock:
            sc = self.scenes[self.scene_index(idx)]
            active = sc.get('active_aids')
            d_by_aid = sc.get('dist_by_aid') or {}
            fps = sc.get('floor_footprints') or {}
            if active is not None:
                d_by_aid = {aid: dmap for aid, dmap in d_by_aid.items() if int(aid) in active}
                fps = {aid: fp for aid, fp in fps.items() if int(aid) in active}
            return sc['dist'], dict(d_by_aid), dict(fps)

    def replace_scene_artifacts(self, artifacts, masks, scene_idx=0, ref_frame=None):
        """Thay thế toàn bộ hiện vật/mask của cảnh đang chạy và cập nhật ngay state machine."""
        sidx = int(scene_idx)
        if not (0 <= sidx < len(self.scenes)):
            return
        new_arts = [dict(a) for a in (artifacts or [])]
        new_masks = {int(aid): np.asarray(mk, dtype=bool).copy() for aid, mk in (masks or {}).items()}
        union = np.zeros((self.d['H'], self.d['W']), bool)
        for mk in new_masks.values():
            union |= mk
        dist = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5) if union.any() else None
        dist_by_aid, floor_footprints = self._build_scene_gate_cache(new_arts, new_masks)
        with self._scene_mask_lock:
            sc = self.scenes[sidx]
            sc['artifacts'] = new_arts
            sc['masks'] = new_masks
            sc['union'] = union
            sc['dist'] = dist
            sc['dist_by_aid'] = dist_by_aid
            sc['floor_footprints'] = floor_footprints
            sc['active_aids'] = {int(aid) for aid in new_masks.keys()}
            sc['mask_version'] = int(sc.get('mask_version', 0)) + 1
            if ref_frame is not None:
                sc['ref_frame'] = ref_frame.copy()
                ref_idx = int(sc.get('ref_idx', sc.get('start', 0)))
                sw, sh = self.store.size
                nh, nw = ref_frame.shape[:2]
                self.ref_frames[ref_idx] = (
                    ref_frame.copy() if (nw, nh) == (sw, sh)
                    else cv2.resize(ref_frame, (sw, sh), interpolation=cv2.INTER_AREA)
                )
            all_arts, all_masks = [], {}
            for s in self.scenes:
                all_arts.extend(s.get('artifacts') or [])
                all_masks.update(s.get('masks') or {})
            self.artifact_by_id = {a['id']: a for a in all_arts}
            self.art.artifacts = all_arts
            self.art.masks = all_masks
            self.art.contours = {aid: mask_contours(mk) for aid, mk in all_masks.items()}
        if sidx == self.cur_scene:
            sc_ref = int(sc.get('ref_idx', sc.get('start', 0)))
            sc_start = int(sc.get('start', 0))
            self.inter.set_artifacts(
                new_arts,
                new_masks,
                ref_idx=sc_ref,
                scene_start=sc_start,
                ref_frame=sc.get('ref_frame'),
            )

    def update_scene_masks(self, scene_idx, active_aids):
        """Cập nhật lại union mask và distance map của cảnh khi có hiện vật bị ẩn/khôi phục."""
        if not (0 <= int(scene_idx) < len(self.scenes)):
            return
        active_set = {int(a) for a in (active_aids or ())}
        with self._scene_mask_lock:
            sc = self.scenes[int(scene_idx)]
            union = np.zeros((self.d['H'], self.d['W']), bool)
            for aid, mk in (sc.get('masks') or {}).items():
                if int(aid) in active_set:
                    union |= mk
            dist = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5) if union.any() else None
            sc['union'] = union
            sc['dist'] = dist
            sc['active_aids'] = active_set
            sc['mask_version'] = int(sc.get('mask_version', 0)) + 1

    def pause_overlap(self, a, b):
        """Tổng thời gian dừng chờ VLM nằm trong khoảng [a, b] (perf_counter) - trừ ra khi tính FPS / latency."""
        return sum(max(0.0, min(e, b) - max(s, a)) for s, e in list(self.pauses))

    def vlm_sync_wait(self):
        """Gọi sau mỗi frame của stage interact: có đoạn đang chờ VLM -> dừng luồng đến khi VLM trả lời xong."""
        vlm = self.vlm
        if vlm.pending() <= 0:
            return
        t0 = time.perf_counter()
        deadline = t0 + float(self.rt.get('vlm_sync_timeout_s') or 180.0)
        wait_idle = getattr(vlm, 'wait_until_idle', None)
        self.vlm_hold.set()
        try:
            while vlm.pending() > 0 and not self.stop.is_set():
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                if callable(wait_idle):
                    if wait_idle(timeout=min(rem, 0.2)):
                        break
                else:
                    time.sleep(min(rem, 0.01))
        finally:
            self.pauses.append((t0, time.perf_counter()))
            self.vlm_hold.clear()

    def scene_index(self, idx):
        return max(0, sum(s <= idx for s in self.scene_starts) - 1)

    def scene_at(self, idx):
        return self.scenes[self.scene_index(idx)]

    def capture_ref_frame(self, idx, native):
        """Giữ bản thu nhỏ (kích thước store) của frame tham chiếu mỗi cảnh để không bị ring buffer ghi đè."""
        if idx in self._ref_idxs and idx not in self.ref_frames:
            sw, sh = self.store.size
            nh, nw = native.shape[:2]
            self.ref_frames[idx] = (native.copy() if (nw, nh) == (sw, sh)
                                    else cv2.resize(native, (sw, sh), interpolation=cv2.INTER_AREA))

    def get_ref_frame(self, frame_idx):
        """Trả (ref_idx, img_store) của cảnh chứa frame_idx; trả (ref_idx, None) nếu chưa có ảnh."""
        sc = self.scene_at(frame_idx)
        ref_idx = int(sc.get('ref_idx', sc.get('start', 0)))
        img = self.ref_frames.get(ref_idx)
        if img is None:
            img = self.store.get(ref_idx)
        if img is None:
            img = sc.get('ref_frame')
        if img is not None:
            sw, sh = self.store.size
            if img.shape[1] != sw or img.shape[0] != sh:
                img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        return ref_idx, img

    def _export_alert_clip(self, clip_snap, decision, behavior):
        """Render the event window frames into an H.264 MP4 clip inside vlm_inputs/<segment>/clip.mp4."""
        frames = clip_snap.get('frames') or []
        if not frames:
            return None
        gdir = Path(clip_snap['gdir'])
        gdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = gdir / 'clip.mp4'
        tmp_mp4 = gdir / 'clip_raw.mp4'
        _, first_img, _ = frames[0]
        sh, sw = first_img.shape[:2]
        scale_out = min(1.0, 960.0 / max(sw, 1))
        ow = max(2, (int(round(sw * scale_out)) // 2) * 2)
        oh = max(2, (int(round(sh * scale_out)) // 2) * 2)
        sst = float(clip_snap.get('sst') or 1.0)
        kx = sst * (ow / float(max(sw, 1)))
        ky = sst * (oh / float(max(sh, 1)))
        fps = max(1.0, float(clip_snap.get('fps') or 25.0))
        tid = int(clip_snap['tid'])
        contours = clip_snap.get('contours') or {}
        arts = clip_snap.get('arts') or {}
        label_beh = str(behavior or ('uncertain' if decision == 'CANDIDATE' else 'anomaly')).upper()

        writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), fps, (ow, oh))
        if not writer.isOpened():
            return None
        try:
            for fi, img, tracks in frames:
                canvas = (cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
                          if (img.shape[1] != ow or img.shape[0] != oh) else img.copy())
                for aid in clip_snap.get('artifact_ids') or []:
                    for poly in contours.get(aid, []):
                        pts = np.asarray(poly, np.float32)
                        if pts.ndim == 2 and len(pts) >= 3:
                            pts_scaled = np.column_stack([pts[:, 0] * kx, pts[:, 1] * ky]).astype(np.int32)
                            cv2.polylines(canvas, [pts_scaled], True, (255, 110, 20), 2)
                    art = arts.get(aid)
                    if art and art.get('box'):
                        ax1, _ay1, _ax2, ay2 = art['box']
                        put_label(canvas, f'EXHIBIT {aid}', (int(ax1 * kx), int(ay2 * ky) + 18), (200, 70, 0), 0.5)
                for rec in tracks:
                    rtid = int(rec['id'])
                    x1, y1, x2, y2 = rec['box']
                    bx1, by1, bx2, by2 = int(x1 * kx), int(y1 * ky), int(x2 * kx), int(y2 * ky)
                    is_target = (rtid == tid)
                    col = (0, 0, 255) if is_target else (0, 200, 0)
                    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 3 if is_target else 2)
                    txt = f'ID {rtid} | {label_beh}' if is_target else f'ID {rtid}'
                    put_label(canvas, txt, (bx1, max(16, by1 - 4)), (0, 0, 0), 0.5, fg=col)
                put_label(canvas, f't={fi / fps:.2f}s', (8, 22), (0, 0, 0), 0.55, fg=(255, 255, 255))
                writer.write(canvas)
        finally:
            writer.release()

        try:
            return encode_browser_mp4(tmp_mp4, out_mp4)
        except Exception:
            if tmp_mp4.is_file():
                tmp_mp4.replace(out_mp4)
                return out_mp4
            return None

    def _submit_clip_job(self, fn):
        from concurrent.futures import ThreadPoolExecutor

        lock = getattr(self, 'pending_clips_lock', None)
        if lock is not None:
            with lock:
                if getattr(self, '_clip_exec', None) is None:
                    self._clip_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clip-export')
                exec_pool = self._clip_exec
        else:
            if getattr(self, '_clip_exec', None) is None:
                self._clip_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix='clip-export')
            exec_pool = self._clip_exec
        exec_pool.submit(fn)

    def _emit_candidate_alert(self, task, rec, behavior, conf, clip_snap=None):
        """Export clip.mp4 and notify alert_hook for CANDIDATE (Needs review) without adding a live red board alarm."""
        hook = (self.rt or {}).get('alert_hook')
        if clip_snap is None and hook is None:
            return

        hook_snap = None
        if hook is not None:
            snap_fn = getattr(getattr(hook, '__self__', None), 'snapshot_alert_frame', None)
            if callable(snap_fn):
                try:
                    hook_snap = snap_fn()
                except Exception:
                    hook_snap = None
        task_copy = dict(task)
        if hook_snap is not None:
            task_copy['_alert_frame_snap'] = hook_snap
        rec_copy = dict(rec or {})
        rec_copy['decision'] = 'CANDIDATE'
        beh = behavior or 'uncertain'

        def _work():
            if clip_snap is not None:
                try:
                    self._export_alert_clip(clip_snap, 'CANDIDATE', beh)
                except Exception:
                    pass
            if hook is not None:
                try:
                    hook(self, task_copy, rec_copy, beh, conf)
                except Exception:
                    pass

        self._submit_clip_job(_work)

    def export_null_vlm_clip(self, task):
        """Export alert clip asynchronously when VLM is disabled (tracking / tracking_seg modes)."""
        with self.pending_clips_lock:
            clip_snap = self.pending_clips.pop(task['task_id'], None)
        self._emit_candidate_alert(
            task,
            {'parsed': {}, 'decision': 'CANDIDATE', 't_done': time.perf_counter()},
            'uncertain',
            None,
            clip_snap=clip_snap,
        )

    def drain_clips(self):
        with self.pending_clips_lock:
            exec_pool, self._clip_exec = self._clip_exec, None
        if exec_pool is not None:
            exec_pool.shutdown(wait=True)

    def _activate_vlm_alarm(self, task, rec, behavior, conf, g, shown_from=None, clip_snap=None):
        sf = max(self.last_frame, 0) if shown_from is None else max(int(shown_from), 0)
        self.board.add(dict(tid=task['tid'], behavior=behavior, conf=conf, segment=task['segment'],
                            shown_from=sf, t_alarm=rec['t_done'],
                            artifact_ids=g['artifact_ids'] if g else []))
        hook = self.rt.get('alert_hook')
        if clip_snap is None:
            if hook is not None:
                try:
                    hook(self, task, rec, behavior, conf)
                except Exception:
                    pass
            return

        hook_snap = None
        if hook is not None:
            snap_fn = getattr(getattr(hook, '__self__', None), 'snapshot_alert_frame', None)
            if callable(snap_fn):
                try:
                    hook_snap = snap_fn()
                except Exception:
                    hook_snap = None
        task_copy = dict(task)
        if hook_snap is not None:
            task_copy['_alert_frame_snap'] = hook_snap
        rec_copy = dict(rec)

        def _work():
            try:
                self._export_alert_clip(clip_snap, 'ANOMALY', behavior)
            except Exception:
                pass
            if hook is not None:
                try:
                    hook(self, task_copy, rec_copy, behavior, conf)
                except Exception:
                    pass

        self._submit_clip_job(_work)

    def _flush_pending_still_alarms(self, cur_frame, force_expire=False):
        """Kiểm tra lại các cảnh báo touching tạm giữ bởi still_gate khi event tiếp tục kéo dài trên luồng live."""
        lock = getattr(self, '_pending_still_lock', None)
        pending = getattr(self, '_pending_still_alarms', None)
        if not pending:
            return
        if lock is None:
            items = list(pending)
            pending.clear()
        else:
            with lock:
                if not pending:
                    return
                items = list(pending)
                pending.clear()
        keep, to_activate, expired = [], [], []
        for item in items:
            g = item['g']
            event_end = int(item.get('a1', item['a0']))
            if g and g.get('events'):
                event_end = max(event_end, max(int(e['end_frame']) for e in g['events']))
            check_end = min(int(cur_frame), event_end)
            res = still_gate.still_from_tracks(self.tracks, self.fps, int(item['task']['tid']), item['a0'], check_end)
            tail_pad = int(round((still_gate.WINDOW_S * 0.5 + still_gate.MIN_STILL_S + 0.3) * max(float(self.fps or 25.0), 1e-3)))
            wait_until = max(int(item['expire_frame']), event_end + tail_pad)
            if res is not None and res != -1:
                item['rec']['decision'] = 'ANOMALY'
                to_activate.append(item)
            elif not force_expire and int(cur_frame) < wait_until:
                keep.append(item)
            else:
                expired.append(item)
        if keep:
            if lock is None:
                pending.extend(keep)
            else:
                with lock:
                    pending.extend(keep)
        for item in to_activate:
            self._activate_vlm_alarm(item['task'], item['rec'], item['behavior'], item['conf'], item['g'],
                                     shown_from=cur_frame, clip_snap=item.get('clip_snap'))
        for item in expired:
            item['rec']['decision'] = 'CANDIDATE'
            self._emit_candidate_alert(item['task'], item['rec'], 'uncertain', item['conf'],
                                       clip_snap=item.get('clip_snap'))

    # ---- callback từ VLMWorker (thread VLM) ----
    def on_vlm_result(self, task, rec):
        if not self.rt.get('vlm_enabled', True):
            with self.pending_clips_lock:
                clip_snap = self.pending_clips.pop(task['task_id'], None)
            rec['decision'] = 'CANDIDATE'
            self._emit_candidate_alert(task, rec, 'uncertain', None, clip_snap=clip_snap)
            return
        decision, behavior, conf = decide(rec)
        if hasattr(self.inter, 'on_vlm_decision'):
            decision, behavior = self.inter.on_vlm_decision(task, rec, decision, behavior)
        g = next((g for g in self.inter.tasks if g.get('task_id') == task['task_id']), None)
        deferred_pending = False
        if decision == 'ANOMALY' and (behavior or 'touching') == 'touching' and still_gate.enabled():
            a0 = a1 = None
            if g and g.get('events'):
                evs = g['events']
                e0 = min(int(e['start_frame']) for e in evs)
                e1 = max(int(e['end_frame']) for e in evs)
                parsed = rec.get('parsed') or {}
                vidx = vlm_contact_indices(parsed, len(g.get('samples', [])))
                onsets = [alarm_onset(e, g, vidx)[0] for e in evs]
                a0 = max(e0, min(onsets)) if onsets else e0
                a1 = max(a0, e1)
            elif g and g.get('window'):
                a0, a1 = int(g['window'][0]), int(g['window'][1])
            if a0 is not None and a1 is not None:
                fps_v = max(float(self.fps or 25.0), 1e-3)
                still_res = still_gate.still_from_tracks(self.tracks, self.fps, int(task['tid']), a0, a1)
                if still_res is None or still_res == -1:
                    decision, behavior = 'CANDIDATE', 'uncertain'
                    tail_pad = int(round((still_gate.WINDOW_S * 0.5 + still_gate.MIN_STILL_S + 0.3) * fps_v))
                    last_f = int(getattr(self, 'last_frame', a1))
                    if still_res == -1 or last_f < a1 + tail_pad:
                        deferred_pending = True
        rec['decision'] = decision
        with self.pending_clips_lock:
            clip_snap = self.pending_clips.pop(task['task_id'], None)
        if deferred_pending:
            lock = getattr(self, '_pending_still_lock', None)
            if lock is not None:
                fps_v = max(float(self.fps or 25.0), 1e-3)
                tail_pad = int(round((still_gate.WINDOW_S * 0.5 + still_gate.MIN_STILL_S + 0.3) * fps_v))
                item = dict(
                    task=task, rec=rec, behavior='touching', conf=conf, g=g, clip_snap=clip_snap,
                    a0=a0, a1=a1, expire_frame=a1 + tail_pad,
                )
                with lock:
                    self._pending_still_alarms.append(item)
            else:
                self._emit_candidate_alert(task, rec, 'uncertain', conf, clip_snap=clip_snap)
            return
        if decision == 'ANOMALY':
            self._activate_vlm_alarm(task, rec, behavior, conf, g, clip_snap=clip_snap)
        elif decision == 'CANDIDATE':
            self._emit_candidate_alert(task, rec, behavior or 'uncertain', conf, clip_snap=clip_snap)


def _stage_fns(ctx):
    M = ctx.M

    S = ctx.S                                   # px ảnh gốc / px ảnh làm việc

    def detect(p):
        # như make: detector chạy trên ảnh gốc (resize thẳng về test_size), box đổi về ảnh làm việc
        p.dets = [[b[0] / S, b[1] / S, b[2] / S, b[3] / S, b[4]] for b in M.detector.detect(p.native)]

    def track(p):
        scene = ctx.scene_at(p.idx)
        dets = ctx.person_filter.filter_dets_in_artwork(p.dets, scene=scene, frame=p.work)
        tracks = M.tracker.update(dets, p.work, native=p.native, S=S)
        tracks = ctx.person_filter.filter_pre_pose(tracks, frame_idx=p.idx)
        p.tracks = ctx.person_filter.filter_static_artwork(tracks, scene=scene, frame_idx=p.idx)

    gate = ctx.rt.get('pose_gate_norm_dist')
    hand_gate = ctx.rt.get('hand_gate_norm_dist', 0.85)
    floor_enabled = bool(ctx.rt.get('pose_gate_floor_enabled', True))
    raw_floor_m = ctx.rt.get('pose_gate_floor_m')
    floor_m = float(raw_floor_m) if raw_floor_m not in (None, '') else 0.0
    floor_gate = getattr(ctx, '_floor_gate', None) if (floor_enabled and floor_m > 0.0) else None

    def near_artifact_thr(rec, dist, thr):
        if dist is None:
            return False                      # không có hiện vật -> không thể có event chạm
        x1, y1, x2, y2 = rec['box']
        H, W = dist.shape
        xa, ya, xb, yb = max(0, int(x1)), max(0, int(y1)), min(W, int(math.ceil(x2))), min(H, int(math.ceil(y2)))
        if xb <= xa or yb <= ya:
            return False
        return float(dist[ya:yb, xa:xb].min()) <= thr * max(y2 - y1, 1.0)

    def need_hand(rec, dist):
        if rec.get('kp') is None:
            return False
        if hand_gate is None:
            return True
        if dist is None:
            return False
        kp, kc = rec.get('kp'), rec.get('kc')
        bh = max(rec['box'][3] - rec['box'][1], 1.0)
        H, W = dist.shape
        conf_thr = CFG['pose_conf_thr']
        confident_wrists = [
            kp[w_idx]
            for w_idx in WRIST_IDX.values()
            if kc is not None and w_idx < len(kc) and kc[w_idx] >= conf_thr
        ]
        if confident_wrists:
            max_d = (hand_gate + 0.20) * bh
            for wx, wy in confident_wrists:
                ix = max(0, min(W - 1, int(round(wx))))
                iy = max(0, min(H - 1, int(round(wy))))
                if float(dist[iy, ix]) <= max_d:
                    return True
            return False
        return near_artifact_thr(rec, dist, hand_gate)

    def passes_pose_gate(rec, dist, dist_by_aid, floor_footprints):
        if not near_artifact_thr(rec, dist, gate):
            return False
        ctx.pose_gate_2d_passed += 1
        if floor_gate is None or not dist_by_aid:
            return True
        foot = floor_gate.project_foot(rec['box'])
        if foot is None:
            ctx.pose_gate_floor_failopen += 1
            return True
        px, py = foot
        for aid, d_map in dist_by_aid.items():
            if not near_artifact_thr(rec, d_map, gate):
                continue
            dm = floor_gate.point_to_footprint_dist_m(px, py, floor_footprints.get(aid))
            if dm is None or dm <= floor_m:
                return True
        ctx.pose_gate_floor_skipped += 1
        return False

    def pose(p):
        if hasattr(ctx, 'get_pose_gate_snapshot'):
            dist, dist_by_aid, floor_footprints = ctx.get_pose_gate_snapshot(p.idx)
        else:
            _, _, _, dist = ctx.get_scene_snapshot(p.idx)
            dist_by_aid, floor_footprints = {}, {}
        recs = p.tracks if gate is None else [r for r in p.tracks if passes_pose_gate(r, dist, dist_by_aid, floor_footprints)]
        p.n_pose = len(recs)
        if recs:
            M.pose(p.native, recs, ctx.S)
        p.tracks = ctx.person_filter.filter_post_pose(p.tracks, posed_ids=[r['id'] for r in recs], frame_idx=p.idx)

    def hand(p):
        if getattr(M.hand, 'enabled', True):
            _, _, _, dist = ctx.get_scene_snapshot(p.idx)
            h_recs = p.tracks if hand_gate is None else [r for r in p.tracks if need_hand(r, dist)]
            if h_recs:
                M.hand(p.native, h_recs, ctx.S)
        p.native = None    # giải phóng ảnh gốc (ring buffer đã giữ bản thu nhỏ)

    def interact(p):
        k = ctx.scene_index(p.idx)
        if k != ctx.cur_scene:                # sang cảnh mới -> state machine dùng mask hiện vật của cảnh đó
            ctx.cur_scene = k
            sc = ctx.scenes[k]
            ctx.inter.set_artifacts(
                sc['artifacts'],
                sc['masks'],
                ref_idx=sc.get('ref_idx', sc.get('start', 0)),
                scene_start=sc.get('start', 0),
                ref_frame=sc.get('ref_frame'),
            )
        ctx.tracks[p.idx] = p.tracks
        ctx.last_frame = max(ctx.last_frame, p.idx)
        ctx.flag_inheritor.step(p.idx, p.tracks, p.work, ctx.board)
        p.states = ctx.inter.step(p.idx, p.tracks, work=p.work)

    def interact_flush():
        if ctx.last_frame >= 0:
            ctx.inter.flush(ctx.last_frame)
        return []

    def sink(p):
        t = time.perf_counter()
        ctx.sink_times.append(t)
        e2e_ms = (t - p.t_cap - ctx.pause_overlap(p.t_cap, t)) * 1e3
        ctx.frame_log.append(dict(frame=p.idx, t_cap=p.t_cap, t_out=t, e2e_ms=e2e_ms,
                                  n_people=len(p.tracks or []), n_pose=p.n_pose, n_contact=sum(s['state'] == 'CONTACT_LIKE' for s in p.states or [])))
        ctx._flush_pending_still_alarms(p.idx)
        if ctx.rt['render_live'] or ctx.rt.get('frame_hook'):
            render_live(ctx, p, e2e_ms)
            ctx.last_pkt = types.SimpleNamespace(idx=p.idx, tracks=p.tracks, states=p.states, work=p.work, t_cap=p.t_cap)
            ctx.last_e2e = e2e_ms
        p.work = None
        return []     # stage cuối: không chuyển tiếp

    return [('detect', detect, None), ('track', track, None), ('pose', pose, None), ('hand', hand, None),
            ('interact', interact, interact_flush), ('sink', sink, None)]


def reader_loop(ctx, out_q):
    d, rt = ctx.d, ctx.rt
    from .source import is_stream, open_capture
    stream = is_stream(d['path'])
    realtime = rt['realtime'] and ctx.mode == 'parallel' and not stream      # camera: nguồn tự chạy theo nhịp thật, không giả lập
    cap = open_capture(d['path'])
    t0 = time.perf_counter()
    ctx.t_start = t0
    try:
        for idx in range(ctx.n):
            if ctx.stop.is_set():
                break
            if ctx.vlm_hold.is_set():              # đang đợi VLM: giữ nguyên, rồi dời mốc thời gian để không bị coi là trễ (không bỏ frame)
                tw = time.perf_counter()
                while ctx.vlm_hold.is_set() and not ctx.stop.is_set():
                    time.sleep(0.01)
                t0 += time.perf_counter() - tw
            if realtime:
                delay = t0 + idx / ctx.fps - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            t_r0 = time.perf_counter()
            ok, native = cap.read()
            if not ok:
                break
            work = cv2.resize(native, (d['W'], d['H']))
            with ctx._latest_frame_lock:
                ctx._latest_native = native
                ctx._latest_work = work
            ctx.store.put(idx, native)
            ctx.capture_ref_frame(idx, native)
            t_r1 = time.perf_counter()
            ctx.t_cap[idx] = t_r0
            ctx.rec.add('read', idx, 0.0, (t_r1 - t_r0) * 1e3)
            pkt = Packet(idx=idx, t_cap=t_r0, t_ready=t_r1, work=work, native=native)
            if realtime and rt['drop_frames']:
                try:
                    out_q.put_nowait(pkt)
                except queue.Full:
                    ctx.dropped.append(idx)
            else:
                out_q.put(pkt)
    finally:
        cap.release()
        ctx.n_read = len(ctx.t_cap)
        if stream:                                 # camera dừng sớm: số khung thật (kết quả / timeline không được ghi hàng giờ)
            ctx.n = ctx.n_read
        out_q.put(EOS)


# ---------------- Video live (sink) ----------------
IDLE_PERSON, CONTACT_COLOR, ALARM_COLOR, IDLE_ARTIFACT = (0, 200, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0)


def _draw_people(img, tracks, alarms_map, contact_set):
    """Vẽ bbox người, nhãn trạng thái và điểm cổ tay lên khung hình."""
    for rec in tracks:
        tid = rec['id']
        col = ALARM_COLOR if tid in alarms_map else CONTACT_COLOR if tid in contact_set else IDLE_PERSON
        x1, y1, x2, y2 = map(int, rec['box'])
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if tid in alarms_map else 2)
        beh = alarms_map[tid].get('behavior') if tid in alarms_map else None
        txt = f'ID {tid}' + (f' | {str(beh).upper()}' if beh else '')
        put_label(img, txt, (x1, y1 - 4), (0, 0, 0), 0.5, fg=col)
        if rec.get('kp') is not None:
            for hand in WRIST_IDX:
                pt, _ = hand_anchor_point(rec, hand)
                if pt is not None:
                    cv2.circle(img, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)


def render_live(ctx, p, e2e_ms=0.0):
    vis = p.work.copy()
    union, arts_snap, masks_snap, _ = ctx.get_scene_snapshot(p.idx)
    if union.any():
        vis[union] = (vis[union] * 0.7 + np.array(IDLE_ARTIFACT) * 0.3).astype(np.uint8)
        for a in arts_snap:
            mk = masks_snap.get(a['id'])
            if mk is None or not mk.any():
                continue
            for c in mask_contours(mk):
                cv2.polylines(vis, [c.astype(np.int32)], True, (255, 160, 40), 1)
    alarms = ctx.board.active(p.idx, int(ctx.rt['alarm_show_sec'] * ctx.fps), persist=ctx.rt.get('alarm_persist', True))
    ctx.last_alarm_n = len(ctx.board.alarms)
    contact = {s['track_id'] for s in (p.states or []) if s['state'] == 'CONTACT_LIKE'}
    defer_alarms = bool(ctx.rt.get('render_live_defer_alarms', False))
    is_redraw = bool(getattr(p, 'redraw', False))
    tracks = p.tracks or []
    vis_clean = vis.copy() if (defer_alarms and ctx.rt['render_live'] and not is_redraw) else None
    _draw_people(vis, tracks, alarms, contact)
    st = ctx.sink_times
    span = st[-1] - st[0] - ctx.pause_overlap(st[0], st[-1]) if len(st) > 1 else 0.0
    live_fps = (len(st) - 1) / span if span > 0 else 0.0
    hook = ctx.rt.get('frame_hook')           # dashboard: nhận frame đã vẽ (không có dòng chữ thông số) + tracks
    if hook is not None:
        try:
            hook(ctx, p, vis, dict(fps=live_fps, e2e_ms=e2e_ms))
        except Exception:
            pass
    if not ctx.rt['render_live']:
        return
    if defer_alarms and is_redraw:
        return
    if defer_alarms and vis_clean is not None:
        _draw_people(vis_clean, tracks, {}, contact)
        vis = vis_clean
    else:
        vis = vis.copy()                       # dòng thông số chỉ ghi vào video lưu ra file, không vẽ lên frame của dashboard
    lines = [f"frame {p.idx}  t={p.idx / ctx.fps:.2f}s  [{ctx.mode}{' realtime' if ctx.rt['realtime'] else ''}]",
             f'pipeline {live_fps:.1f} FPS | e2e {e2e_ms:.0f} ms | dropped {len(ctx.dropped)}',
             f'VLM queue {ctx.vlm.pending()} | alarms {len(ctx.board.alarms)} | flagged {len(ctx.board.flagged)}']
    for k, text in enumerate(lines):
        put_label(vis, text, (8, 22 + 22 * k), (0, 0, 0), 0.55, fg=(0, 255, 255))
    if ctx.writer is None:
        ctx.live_size = (vis.shape[1] // 2 * 2, vis.shape[0] // 2 * 2)
        ctx.writer = FFmpegPipeWriter(ctx.dir / 'live.mp4', ctx.fps, ctx.live_size)
    frame = vis[:ctx.live_size[1], :ctx.live_size[0]]
    prev = getattr(ctx, 'live_prev', None)
    if prev is not None:                       # frame bị bỏ (realtime): lặp lại frame trước để video giữ đúng thời gian thật
        for _ in range(p.idx - prev[0] - 1):
            ctx.writer.write(prev[1])
    ctx.writer.write(frame)
    ctx.live_prev = (p.idx, frame)


def run_video(exp, key, d, M, vlm, art, mode='parallel', rt=None):
    """art: kết quả prepare_artifacts() của video này (segmentation đã chạy xong trước pipeline)."""
    rt = rt or RT
    ctx = VideoRun(exp, key, d, M, vlm, mode, rt, art)
    M.tracker.reset(ctx.fps)
    from . import prof
    prof.reset()
    for m in (M.tracker, M.pose, M.hand):                # đặt lại bộ đếm thời gian (cả ở tiến trình con)
        if hasattr(m, 'reset_prof'):
            m.reset_prof()
    for i in range(settings.N_GPU):
        reset_peak_mem(i)
    seq = mode == 'sequential'
    thr0 = (torch.get_num_threads(), cv2.getNumThreads())
    if rt.get('limit_cpu_threads'):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
    fns = _stage_fns(ctx)
    qs = [queue.Queue(maxsize=0 if seq else rt['queue_size']) for _ in range(len(fns))] + [queue.Queue()]
    sync = bool(rt.get('vlm_sync')) and mode == 'parallel'     # tuần tự: VLM chạy sau cùng nên không có gì để đợi
    stages = [Stage(name, fn, qs[k], qs[k + 1], ctx, flush, after=ctx.vlm_sync_wait if sync and name == 'interact' else None)
              for k, (name, fn, flush) in enumerate(fns)]
    reader = threading.Thread(target=reader_loop, args=(ctx, qs[0]), daemon=True, name='reader')
    mon = GpuMonitor(RUN['gpu_monitor_interval']) if RUN['gpu_monitor'] else None
    if mon:
        mon.start()
    t0 = time.perf_counter()
    if seq:
        vlm.gate.clear()      # baseline tuần tự: VLM chỉ chạy sau khi perception xong cả video
        reader.start()
        reader.join()
        for st in stages:
            st.start()
            st.join()
        vlm.gate.set()
    else:
        vlm.gate.set()
        for st in stages:
            st.start()
        reader.start()
        reader.join()
        for st in stages:
            st.join()
    ctx.t_pipeline_done = time.perf_counter()
    if sync and ctx.last_pkt is not None:
        # đoạn cuối gửi VLM sát cuối video: đợi VLM trả lời xong rồi vẽ lại frame cuối với khung đỏ, để dashboard thấy cảnh báo ngay
        # (không đợi tới lúc xem lại)
        vlm.drain()
    if sync and ctx.last_pkt is not None:
        # luôn vẽ lại + mã hoá frame cuối (force): frame thật có thể bị giới hạn jpeg/s bỏ qua nên dashboard còn giữ ảnh cũ
        try:
            ctx.last_pkt.redraw = True
            render_live(ctx, ctx.last_pkt, getattr(ctx, 'last_e2e', 0.0))
        except Exception:
            import traceback
            print('!!! vẽ lại frame cuối lỗi:\n' + traceback.format_exc(), flush=True)
    torch.set_num_threads(thr0[0])
    cv2.setNumThreads(thr0[1])
    if ctx.stop.is_set() and not ctx.errors:
        vlm.cancel_pending()              # dừng theo yêu cầu: không đợi VLM xử lý hết các đoạn còn xếp hàng
    ctx._vlm_drained = False
    if RUN['wait_vlm_per_video']:
        vlm.drain()
        ctx._vlm_drained = True
    ctx.t_all_done = time.perf_counter()
    if mon:
        mon.stop()
        ctx.gpu_samples = [s for s in mon.samples if s['t'] >= t0]
    else:
        ctx.gpu_samples = []
    ctx.wall_s = ctx.t_pipeline_done - t0
    ctx.wall_with_vlm_s = ctx.t_all_done - t0
    ctx.stage_busy = {st.sname: st.busy_s for st in stages}
    ctx.gpu_peak_gb = {f'cuda:{i}': peak_mem_gb(i) for i in range(settings.N_GPU)}
    ctx._flush_pending_still_alarms(ctx.last_frame, force_expire=True)
    ctx.drain_clips()
    if ctx.writer is not None:
        if hasattr(ctx.writer, 'close'):
            ctx.live_video = ctx.writer.close()
        else:
            ctx.writer.release()
            ctx.live_video = encode_browser_mp4(ctx.live_tmp, ctx.dir / 'live.mp4')
    if getattr(ctx.art, 'review', None) is not None:
        cv2.imwrite(str(ctx.dir / 'artifact_review.jpg'), ctx.art.review)
    if ctx.errors:
        for name, tb in ctx.errors:
            print(f'!!! stage {name} lỗi:\n{tb[-2000:]}')
        raise RuntimeError(f'{key}: pipeline lỗi ở stage {[n for n, _ in ctx.errors]}')
    finalize_video(ctx)
    if getattr(ctx, '_floor_gate', None) is not None and getattr(ctx, 'pose_gate_2d_passed', 0) > 0:
        floor_m = float(ctx.rt.get('pose_gate_floor_m') or 0.0)
        print(
            f'  {key}: Map Pose Gate (<= {floor_m:.1f}m) skipped '
            f'{ctx.pose_gate_floor_skipped}/{ctx.pose_gate_2d_passed} RTMW calls '
            f'(fail-open {ctx.pose_gate_floor_failopen})',
            flush=True,
        )
    return ctx


def finalize_video(ctx):
    """Sau khi VLM trả lời: gán quyết định cho từng event, tính đoạn báo động (như Phase 7)."""
    if hasattr(ctx, 'pending_clips'):
        lock = getattr(ctx, 'pending_clips_lock', None)
        if lock is not None:
            with lock:
                ctx.pending_clips.clear()
        else:
            ctx.pending_clips.clear()
    for e in ctx.inter.events:
        e.update(decision='CANDIDATE', behavior=None, vlm_conf=None, vlm_evidence=None, task=None, alarm_spans=[],
                 alarm_onset_source=None, t_alarm=None)
    for g in ctx.inter.tasks:
        r = ctx.vlm.results.get(g.get('task_id'))
        decision, behavior, conf = decide(r)
        if g.get('promoted_behavior'):
            decision = 'ANOMALY'
            behavior = g['promoted_behavior']
        if g.get('revoked_normal'):
            decision = 'NORMAL'
            behavior = 'normal'
        parsed = (r or {}).get('parsed') or {}
        g.update(decision=decision, behavior=behavior, vlm_conf=conf, vlm_evidence=parsed.get('evidence'),
                 vlm_status=(r or {}).get('status', g.get('vlm_status', 'not_run')), t_alarm=(r or {}).get('t_done'))
        vidx = vlm_contact_indices(parsed, len(g.get('samples', [])))
        for e in g['events']:
            if 'eid' not in e:
                continue
            e.update(decision=decision, behavior=behavior, vlm_conf=conf, vlm_evidence=g['vlm_evidence'], task=g['name'],
                     t_alarm=g['t_alarm'])
            if decision == 'ANOMALY':
                lo, src = alarm_onset(e, g, vidx)
                hi = max(e['end_frame'], g['samples'][vidx[-1] - 1]) if vidx else e['end_frame']
                e['alarm_spans'] = [(lo, hi)] if lo <= hi else []
                e['alarm_onset_source'] = src
    rows = [{k: e.get(k) for k in ('eid', 'track_id', 'artifact_id', 'hand', 'start_frame', 'end_frame', 'decision',
                                   'behavior', 'vlm_conf', 'alarm_spans', 'alarm_onset_source', 'task', 'vlm_evidence')}
            for e in ctx.inter.events]
    pd.DataFrame(rows).to_csv(ctx.dir / 'events.csv', index=False, encoding='utf-8')
    ctx._finalized = True

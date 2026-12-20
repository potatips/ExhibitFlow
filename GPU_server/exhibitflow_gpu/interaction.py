"""Pairing người - hiện vật, state machine chạm, gom event, cắt ảnh cho VLM, quyết định từ VLM."""
from types import SimpleNamespace

from .common import *  # noqa: F401,F403
from .perception import PoseSmoother


WRIST_IDX = {'left': 9, 'right': 10}
HIP_IDX = {'left': 11, 'right': 12}
SHOULDER_IDX = {'left': 5, 'right': 6}
TORSO_IDX = (5, 6, 11, 12)
HEAD_IDX = (0, 1, 2, 3, 4)

_BASE_EVENT_MIN_FRAMES = 12
_BASE_MIN_PERSON_H_PX = 80
_BASE_HOLD_SECONDS = 0.25
_BASE_CONTACT_THR = 0.35


def effective_event_min_frames():
    """Số frame tối thiểu của một event (8 khi relaxed_gate=True nếu chưa ghi đè event_min_frames)."""
    base = CFG['event_min_frames']
    if CFG.get('relaxed_gate', False) and base == _BASE_EVENT_MIN_FRAMES:
        return int(CFG.get('relaxed_event_min_frames', 8))
    return int(base)


def effective_min_person_h_px(work_width=None):
    """Chiều cao người tối thiểu (quy đổi theo work_width so với chuẩn 960px)."""
    base = CFG['state_min_person_h_px']
    if CFG.get('relaxed_gate', False) and base == _BASE_MIN_PERSON_H_PX:
        base = CFG.get('relaxed_min_person_h_px', 60)
    w = work_width if work_width is not None else CFG.get('width', 960)
    return float(base) * (float(w) / 960.0)


def effective_hold_seconds():
    """Thời gian giữ liên tục để vào CONTACT_LIKE (0.15s khi relaxed_gate=True nếu chưa ghi đè)."""
    base = CFG['state_hold_seconds']
    if CFG.get('relaxed_gate', False) and base == _BASE_HOLD_SECONDS:
        return float(CFG.get('relaxed_hold_seconds', 0.15))
    return float(base)


def effective_contact_thr(is_pedestal=False):
    """Ngưỡng khoảng cách chạm chuẩn hoá (nới lên 0.45 cho mask bệ pedestal khi relaxed_gate=True)."""
    base = float(CFG['state_contact_thr'])
    if is_pedestal and CFG.get('relaxed_gate', False) and base in (_BASE_CONTACT_THR, 0.25):
        return float(CFG.get('relaxed_pedestal_contact_thr', 0.45))
    return base


def _periodic_vlm_cfg():
    """Đọc cấu hình RT['periodic_vlm'] (hỗ trợ dict hoặc bool)."""
    cfg = dict(
        enabled=False,
        min_near_sec=1.0,
        cooldown_sec=3.0,
        max_near_gap_frames=5,
        flush_on_end=True,
        flush_min_sec=1.0,
        flush_max_per_track=2,
    )
    raw = RT.get('periodic_vlm')
    if isinstance(raw, dict):
        cfg.update(raw)
    elif isinstance(raw, bool):
        cfg['enabled'] = raw
    return cfg


def _missing_detect_cfg():
    """Đọc cấu hình RT['missing_detect'] (hỗ trợ dict hoặc bool)."""
    cfg = dict(
        enabled=True,
        check_sec=0.5,
        sustain_sec=0.7,
        max_side=160,
        change_thr=0.35,
        edge_weight=0.5,
        edge_diff_scale=64.0,
        color_diff_scale=48.0,
        max_person_occlude=0.25,
        person_range_norm=1.5,
        global_luma_diff=25.0,
        global_hist_thr=0.35,
        cooldown_sec=4.0,
        carry_detect=True,
        carry_change_thr=0.42,
        carry_sustain_sec=0.8,
        restore_thr=0.22,
        restore_sustain_sec=1.0,
        max_suspect_tids=3,
    )
    raw = RT.get('missing_detect')
    if isinstance(raw, dict):
        cfg.update(raw)
    elif isinstance(raw, bool):
        cfg['enabled'] = raw
    return cfg


def hand_at_own_head(rec, anchor):
    box_h = max(rec['box'][3] - rec['box'][1], 1e-3)
    return any(math.dist(anchor, rec['kp'][k]) <= CFG['self_touch_head_frac'] * box_h
               for k in HEAD_IDX if rec['kc'][k] >= CFG['pose_conf_thr'])


def arm_at_rest(rec, hand, anchor):
    hp = HIP_IDX[hand]
    torso = [rec['kp'][k][0] for k in TORSO_IDX if rec['kc'][k] >= CFG['pose_conf_thr']]
    if rec['kc'][hp] < CFG['pose_conf_thr'] or len(torso) < 2:
        return False
    box_h = max(rec['box'][3] - rec['box'][1], 1e-3)
    (wx, wy), hy = anchor, rec['kp'][hp][1]
    margin = CFG['rest_arm_max_dx'] * box_h
    return min(torso) - margin <= wx <= max(torso) + margin and (wy - hy) / box_h > CFG['rest_arm_min_dy']


def rtmw_hand_center(rec, hand):
    hq = (rec.get('hand_quality') or {}).get(hand)
    if not hq or not rec.get('hand_kp'):
        return None, None
    pts = np.asarray(rec['hand_kp'][hand], np.float32)
    conf = np.asarray(rec['hand_kc'][hand], np.float32)
    vis = conf >= CFG['hand_conf_thr']
    if hq['status'] == 'ok' and vis.any():
        return pts[vis].mean(axis=0), 'hand'
    if (hq['status'] != 'too_small' or not CFG['hand_small_use_center'] or vis.sum() < 5
            or conf[vis].mean() < CFG['hand_small_min_conf']):
        return None, None
    c = pts[vis].mean(axis=0)
    sh = SHOULDER_IDX[hand]
    if rec.get('kp') is not None and rec['kc'][sh] >= CFG['pose_conf_thr']:
        box_h = max(rec['box'][3] - rec['box'][1], 1e-3)
        if np.linalg.norm(c - np.asarray(rec['kp'][sh], np.float32)) > CFG['hand_small_max_reach'] * box_h:
            return None, None
    return c, 'hand_small'


def hand_anchor_point(rec, hand):
    c, source = rtmw_hand_center(rec, hand)
    if c is not None:
        return c, source
    idx = WRIST_IDX[hand]
    if rec['kc'][idx] >= CFG['pose_conf_thr']:
        return np.array(rec['kp'][idx]), 'wrist'
    if CFG.get('pose_smooth', True) and (rec.get('wrist_interp') or {}).get(hand):
        return np.array(rec['kp'][idx]), 'wrist_interp'
    return None, None


def person_foot(rec):
    x1, y1, x2, y2 = rec['box']
    bh = max(y2 - y1, 1e-3)
    kp, kc = rec.get('kp'), rec.get('kc')
    if not CFG.get('foot_from_pose') or kp is None:
        return y2, bh
    thr = CFG['pose_conf_thr']
    ys = lambda idx: [kp[k][1] for k in idx if kc[k] >= thr]
    ank, knee, hip, sh = ys((15, 16)), ys((13, 14)), ys((11, 12)), ys((5, 6))
    est = None
    if ank:
        est = max(ank)
    elif knee and hip:
        est = max(knee) + 1.15 * (max(knee) - float(np.mean(hip)))
    elif hip and sh:
        est = float(np.mean(hip)) + 1.7 * (float(np.mean(hip)) - float(np.mean(sh)))
    if est is None or est - y2 < CFG['foot_extend_min_frac'] * bh:
        return y2, bh
    est = min(est, y2 + CFG['foot_extend_max_frac'] * bh)
    return est, est - y1


def contact_gate(rec, hand, anchor, aid, pedestal_foot, work_width=None):
    box_h = max(rec['box'][3] - rec['box'][1], 1e-3)
    if box_h < effective_min_person_h_px(work_width):
        return 'too_small'
    if aid in pedestal_foot:
        foot_y, full_h = person_foot(rec)
        if abs(foot_y - pedestal_foot[aid]) / full_h > CFG['state_ground_max_gap']:
            return 'depth_mismatch'
    if hand_at_own_head(rec, anchor):
        return 'self_touch'
    if CFG['state_reject_rest_arm'] and arm_at_rest(rec, hand, anchor):
        return 'arm_at_rest'
    return None


def norm_distance(xy, dist_map, box_h):
    x, y = int(round(xy[0])), int(round(xy[1]))
    h, w = dist_map.shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    return float(dist_map[y, x]) / max(box_h, 1e-3)


class PairState:
    def __init__(self):
        self.state = 'FAR'
        self.history = deque()
        self.lost_counter = 0
        self.min_dist_since_low = None

    def update(self, norm_dist, frame_idx, fps, contact_allowed=True, is_pedestal=False):
        if norm_dist is None:
            self.lost_counter += 1
            if self.lost_counter > CFG['state_lost_grace_frames']:
                self.state = 'OCCLUDED'
            return self.state, False, False
        self.lost_counter = 0
        hyst = float(CFG.get('state_hysteresis_mult', 1.3)) if CFG.get('state_hysteresis', True) else 1.0
        near_thr = CFG['state_near_thr'] * (hyst if self.state not in ('FAR', 'OCCLUDED') else 1.0)
        contact_enter_thr = effective_contact_thr(is_pedestal=is_pedestal)
        contact_stay_thr = contact_enter_thr * hyst
        in_contact_zone = self.state in ('NEAR', 'CONTACT_LIKE')
        low_enter = norm_dist <= contact_enter_thr and contact_allowed
        low = norm_dist <= (contact_stay_thr if in_contact_zone else contact_enter_thr) and contact_allowed
        self.history.append((frame_idx, norm_dist, low))
        while self.history and frame_idx - self.history[0][0] > CFG['state_history_seconds'] * fps:
            self.history.popleft()
        need = math.ceil(effective_hold_seconds() * fps)
        recent_low = sum(1 for _, _, l in self.history if l)
        dists = [x for _, x, _ in self.history]
        approach = len(dists) >= 3 and (dists[0] - dists[-1]) > 0.02 and dists[-1] < dists[-2]
        withdraw = bool(len(dists) >= 2 and self.min_dist_since_low is not None
                        and norm_dist > self.min_dist_since_low + 0.02 and dists[-1] > dists[-2])
        if norm_dist > near_thr:
            self.state, self.min_dist_since_low = 'FAR', None
        elif (self.state == 'CONTACT_LIKE' and low and recent_low >= need) or (low_enter and recent_low >= need):
            self.state = 'CONTACT_LIKE'
            self.min_dist_since_low = norm_dist if self.min_dist_since_low is None else min(self.min_dist_since_low, norm_dist)
        elif low:
            self.state = 'NEAR'
            self.min_dist_since_low = norm_dist if self.min_dist_since_low is None else min(self.min_dist_since_low, norm_dist)
        elif withdraw:
            self.state = 'WITHDRAWING'
        elif approach or self.state in ('FAR', 'APPROACHING'):
            self.state = 'APPROACHING'
        else:
            self.state = 'WITHDRAWING'
        return self.state, approach, withdraw


# ---------------- Ảnh cho VLM (cắt từ ring buffer) ----------------
def _person_boxes_with_hands(recs):
    """Mở rộng bbox người để bao gồm cổ tay/bàn tay vươn ra ngoài (tránh cắt cụt tay khi crop)."""
    out = []
    thr = float(CFG.get('pose_conf_thr', 0.30))
    for r in recs:
        b = r.get('box')
        if b is None or len(b) < 4:
            continue
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bh = max(y2 - y1, 1.0)
        pad_h = 0.12 * bh
        kp, kc = r.get('kp'), r.get('kc')
        if kp is not None and kc is not None:
            for idx in WRIST_IDX.values():
                if idx < len(kc) and idx < len(kp) and float(kc[idx]) >= thr:
                    wx, wy = float(kp[idx][0]), float(kp[idx][1])
                    x1 = min(x1, wx - pad_h)
                    y1 = min(y1, wy - pad_h)
                    x2 = max(x2, wx + pad_h)
                    y2 = max(y2, wy + pad_h)
        hkp, hkc = r.get('hand_kp'), r.get('hand_kc')
        if isinstance(hkp, dict) and isinstance(hkc, dict):
            h_thr = float(CFG.get('hand_conf_thr', 0.30))
            for hand_name in WRIST_IDX:
                pts = hkp.get(hand_name)
                confs = hkc.get(hand_name)
                if pts is not None and confs is not None:
                    for pt, cf in zip(pts, confs):
                        if float(cf) >= h_thr:
                            px, py = float(pt[0]), float(pt[1])
                            x1 = min(x1, px - 0.5 * pad_h)
                            y1 = min(y1, py - 0.5 * pad_h)
                            x2 = max(x2, px + 0.5 * pad_h)
                            y2 = max(y2, py + 0.5 * pad_h)
        out.append([x1, y1, x2, y2])
    return out


def plan_crop(g, ctx):
    Ss = ctx.Sst   # px ring buffer / px ảnh làm việc
    ws, we = g['window']
    art_boxes = [ctx.artifact_by_id[a]['box'] for a in g['artifact_ids'] if a in ctx.artifact_by_id]
    samples = g.get('samples') or ()
    person_recs = [r for fi in samples for r in ctx.tracks.get(fi, []) if r['id'] == g['tid']]
    if not person_recs:
        person_recs = [r for fi in range(ws, we + 1) for r in ctx.tracks.get(fi, []) if r['id'] == g['tid']]
    person_boxes = _person_boxes_with_hands(person_recs)
    boxes = art_boxes + person_boxes
    if not boxes:
        sw, sh = ctx.store.size
        b = [0, 0, sw, sh]
        return b, EXPORT['crop_out_long'] / max(sw, sh, 1)

    def _pad_and_clamp(box_list, pad_scale=1.0):
        bx = [
            min(x[0] for x in box_list) * Ss,
            min(x[1] for x in box_list) * Ss,
            max(x[2] for x in box_list) * Ss,
            max(x[3] for x in box_list) * Ss,
        ]
        pad = float(EXPORT['crop_pad']) * pad_scale
        px, py = (bx[2] - bx[0]) * pad / 2, (bx[3] - bx[1]) * pad / 2
        bx = [bx[0] - px, bx[1] - py, bx[2] + px, bx[3] + py]
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if bw < 0.6 * bh:
            e = (0.6 * bh - bw) / 2
            bx = [bx[0] - e, bx[1], bx[2] + e, bx[3]]
        elif bh < 0.6 * bw:
            e = (0.6 * bw - bh) / 2
            bx = [bx[0], bx[1] - e, bx[2], bx[3] + e]
        sw, sh = ctx.store.size
        return [int(max(0, bx[0])), int(max(0, bx[1])), int(min(sw, bx[2])), int(min(sh, bx[3]))]

    b = _pad_and_clamp(boxes, pad_scale=1.0)
    if len(art_boxes) == 1 and person_boxes:
        ab = art_boxes[0]
        art_area = max(0.0, (ab[2] - ab[0]) * Ss) * max(0.0, (ab[3] - ab[1]) * Ss)
        crop_area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if art_area / crop_area < float(EXPORT.get('small_art_crop_frac', 0.025)):
            upper_frac = float(EXPORT.get('small_art_upper_body_frac', 0.85))
            upper_boxes = [[pb[0], pb[1], pb[2], pb[1] + upper_frac * (pb[3] - pb[1])] for pb in person_boxes]
            max_ph = max(pb[3] - pb[1] for pb in person_boxes)
            m_x = max(1.5 * (ab[2] - ab[0]), 0.18 * max_ph)
            art_margin_box = [ab[0] - m_x, ab[1], ab[2] + m_x, ab[3]]
            if ab[3] <= max(ub[3] for ub in upper_boxes) + 0.05 * max_ph:
                b2 = _pad_and_clamp(art_boxes + [art_margin_box] + upper_boxes, pad_scale=1.0)
                area2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                if area2 < crop_area:
                    b = b2
    return b, EXPORT['crop_out_long'] / max(b[2] - b[0], b[3] - b[1], 1)


def _draw_corner_box(img, pt1, pt2, color, thickness, frac=0.12):
    """Vẽ 4 góc khung L mảnh để giữ thông thoáng vùng mép trên và 2 cạnh nơi tay có thể vươn ra."""
    ih, iw = img.shape[:2]
    x1 = max(0, min(iw - 1, int(pt1[0])))
    y1 = max(0, min(ih - 1, int(pt1[1])))
    x2 = max(0, min(iw - 1, int(pt2[0])))
    y2 = max(0, min(ih - 1, int(pt2[1])))
    if x2 <= x1 or y2 <= y1:
        return
    lx = min(max(8, int(round((x2 - x1) * frac))), max(1, (x2 - x1) // 2))
    ly = min(max(8, int(round((y2 - y1) * frac))), max(1, (y2 - y1) // 2))
    for p_a, p_b in (
        ((x1, y1), (x1 + lx, y1)), ((x1, y1), (x1, y1 + ly)),
        ((x2, y1), (x2 - lx, y1)), ((x2, y1), (x2, y1 + ly)),
        ((x1, y2), (x1 + lx, y2)), ((x1, y2), (x1, y2 - ly)),
        ((x2, y2), (x2 - lx, y2)), ((x2, y2), (x2, y2 - ly)),
    ):
        cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)


def _enhance_upscaled_crop(img):
    """Tăng tương phản cục bộ (CLAHE kênh L) + làm nét rõ (unsharp mask) cho ảnh crop nhỏ bị phóng to."""
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    l_blend = cv2.addWeighted(l_eq, 0.75, l_ch, 0.25, 0)
    out = cv2.cvtColor(cv2.merge((l_blend, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 2.0)
    return cv2.addWeighted(out, 1.85, blur, -0.85, 0)


def render_crop(img_store, fi, g, ctx, marked=True, before=False):
    x1, y1, x2, y2 = g['crop']
    sc = g['scale']
    img = cv2.resize(img_store[y1:y2, x1:x2], (max(1, int((x2 - x1) * sc)), max(1, int((y2 - y1) * sc))),
                     interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
    if sc > 1.5:
        img = _enhance_upscaled_crop(img)
    if not marked:
        return img
    T = lambda pts: (np.asarray(pts, np.float32) * ctx.Sst - np.array([x1, y1], np.float32)) * sc
    th = max(2, EXPORT['crop_out_long'] // 350)
    art_th = max(2, EXPORT['crop_out_long'] // 280)
    fs = max(0.7, EXPORT['crop_out_long'] / 900)
    for aid in g['artifact_ids']:
        if aid not in ctx.artifact_by_id:
            continue
        for c in ctx.art.contours.get(aid, []):
            cv2.polylines(img, [T(c).astype(np.int32)], True, (255, 110, 0), art_th, cv2.LINE_AA)
    if before:
        put_label(img, 'BEFORE', (6, int(28 * fs) + 6), (40, 40, 40), fs)
        return img
    r = next((r for r in ctx.tracks.get(fi, []) if r['id'] == g['tid']), None)
    if r is not None:
        b = T([r['box'][:2], r['box'][2:]]).astype(int)
        _draw_corner_box(img, b[0], b[1], (0, 0, 255), th)
        ih, iw = img.shape[:2]
        id_x = max(2, min(int(b[0][0]), max(2, iw - 2)))
        id_y = min(max(ih - 4, 0), max(int(b[1][1]), 0))
        put_label(img, f"ID {g['tid']}", (id_x, id_y), (0, 0, 200), fs, 2)
    else:
        put_label(img, f"ID {g['tid']} (lost)", (8, img.shape[0] - 8), (0, 0, 200), fs)
    put_label(img, f"t={(fi - g['window'][0]) / ctx.fps:+.2f}s", (6, int(28 * fs) + 6), (40, 40, 40), fs)
    return img


def _scene_ref_frame(ctx, frame_idx):
    if hasattr(ctx, 'get_ref_frame'):
        return ctx.get_ref_frame(frame_idx)
    if hasattr(ctx, 'scene_at'):
        sc = ctx.scene_at(frame_idx)
        ref_idx = int(sc.get('ref_idx', sc.get('start', 0)))
        img = getattr(ctx, 'ref_frames', {}).get(ref_idx)
        if img is None and hasattr(ctx, 'store'):
            img = ctx.store.get(ref_idx)
        if img is None:
            img = sc.get('ref_frame')
        if img is not None and hasattr(ctx, 'store'):
            sw, sh = ctx.store.size
            if img.shape[1] != sw or img.shape[0] != sh:
                img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        return ref_idx, img
    return None, None


def _select_vlm_seq_indices(n_used, n_images):
    """Khớp công thức linspace của vlm.adapt_task để chỉ render JPEG các frame VLM thực sự dùng trên critical path."""
    if n_images and n_used > int(n_images):
        return set(sorted(set(np.linspace(0, n_used - 1, int(n_images)).round().astype(int).tolist())))
    return set(range(n_used))


def _render_and_save_snapshot(g, snap, io_exec=None, n_images=None):
    """Render JPEG crops, contact sheet, and prompt on disk from an immutable RAM snapshot."""
    t0 = time.perf_counter()
    gdir, snap_ctx, used = snap['gdir'], snap['ctx'], snap['used']
    ws, fps = snap['ws'], snap['fps']
    ref_idx, ref_img = snap['ref_idx'], snap['ref_img']
    frame_imgs, image_set = snap['frame_imgs'], snap['image_set']
    prompt = snap['prompt']
    (gdir / 'marked').mkdir(parents=True, exist_ok=True)
    (gdir / 'clean').mkdir(exist_ok=True)

    sample_img = ref_img if ref_img is not None else (next(iter(frame_imgs.values()), None) if frame_imgs else None)
    need_mask = False
    if sample_img is not None:
        sh, sw = sample_img.shape[:2]
        need_mask = crop_intersects_mask_regions(g.get('crop'), sw, sh)

    n_sel = snap.get('vlm_n_images') if n_images is None else n_images
    sel_idx = _select_vlm_seq_indices(len(used), n_sel) if io_exec is not None else set(range(len(used)))

    tiles = [None] * ((1 if ref_img is not None else 0) + len(used))
    images, times = [], []
    secondary_writes = []
    deferred_seq = []
    want_marked = (image_set == 'marked')

    if ref_img is not None:
        if need_mask:
            ref_cache = snap.get('ref_cache')
            if isinstance(ref_cache, dict) and ref_idx in ref_cache:
                r_img = ref_cache[ref_idx]
            else:
                r_img = mask_regions(ref_img)
                if isinstance(ref_cache, dict):
                    ref_cache[ref_idx] = r_img
        else:
            r_img = ref_img
        pb_m = gdir / 'marked' / f'00_before_f{ref_idx:05d}.jpg'
        pb_c = gdir / 'clean' / f'00_before_f{ref_idx:05d}.jpg'
        b_primary = render_crop(r_img, ref_idx, g, snap_ctx, marked=want_marked, before=True)
        cv2.imwrite(str(pb_m if want_marked else pb_c), b_primary, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if want_marked:
            tiles[0] = b_primary
        secondary_writes.append(('ref', pb_c if want_marked else pb_m, r_img, ref_idx, not want_marked, 0))
        images.append(str(pb_m if want_marked else pb_c))
        times.append(None)

    off = 1 if ref_img is not None else 0
    for k, fi in enumerate(used):
        p_m, p_c = gdir / 'marked' / f'{k + off:02d}_f{fi:05d}.jpg', gdir / 'clean' / f'{k + off:02d}_f{fi:05d}.jpg'
        images.append(str(p_m if want_marked else p_c))
        times.append(round((fi - ws) / fps, 3))
        if k in sel_idx:
            raw_img = frame_imgs[fi]
            f_img = mask_regions(raw_img) if need_mask else raw_img
            prim = render_crop(f_img, fi, g, snap_ctx, marked=want_marked)
            cv2.imwrite(str(p_m if want_marked else p_c), prim, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if want_marked:
                tiles[k + off] = prim
            secondary_writes.append(('seq', p_c if want_marked else p_m, f_img, fi, not want_marked, k + off))
        else:
            deferred_seq.append((k, fi, p_m, p_c))

    def _flush_secondary():
        for kind, path, img_arr, fi_ref, is_marked, tile_idx in secondary_writes:
            rendered = render_crop(img_arr, fi_ref, g, snap_ctx, marked=is_marked, before=(kind == 'ref'))
            cv2.imwrite(str(path), rendered, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if is_marked:
                tiles[tile_idx] = rendered
        for k, fi, p_m, p_c in deferred_seq:
            raw_img = frame_imgs[fi]
            f_img = mask_regions(raw_img) if need_mask else raw_img
            marked = render_crop(f_img, fi, g, snap_ctx, True)
            clean = render_crop(f_img, fi, g, snap_ctx, False)
            cv2.imwrite(str(p_m), marked, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(p_c), clean, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tiles[k + off] = marked
        sheet = contact_sheet([t for t in tiles if t is not None])
        if sheet is not None:
            cv2.imwrite(str(gdir / 'sheet.jpg'), sheet)
        (gdir / 'prompt.txt').write_text(prompt, encoding='utf-8')

    io_future = None
    if io_exec is not None:
        io_future = io_exec.submit(_flush_secondary)
    else:
        _flush_secondary()
    g['export_ms'] = round((time.perf_counter() - t0) * 1e3, 2)
    out = dict(images=images, times=times)
    if io_future is not None:
        out['io_future'] = io_future
    return out


def _box_point_dist(px, py, box):
    ax1, ay1, ax2, ay2 = box
    dx = max(0.0, float(ax1) - float(px), float(px) - float(ax2))
    dy = max(0.0, float(ay1) - float(py), float(py) - float(ay2))
    return math.hypot(dx, dy)


def _min_dist_to_artifacts(rec, art_boxes):
    """Khoảng cách chuẩn hoá nhỏ nhất từ cổ tay/bbox người tới danh sách hiện vật."""
    x1, y1, x2, y2 = rec['box']
    bh = max(float(y2 - y1), 1.0)
    if not art_boxes:
        return 0.0
    kp, kc = rec.get('kp'), rec.get('kc')
    best = None
    if kp is not None and kc is not None:
        thr = float(CFG['pose_conf_thr'])
        for idx in WRIST_IDX.values():
            if idx < len(kc) and kc[idx] >= thr:
                wx, wy = kp[idx]
                d = min(_box_point_dist(wx, wy, b) for b in art_boxes) / bh
                if best is None or d < best:
                    best = d
    if best is not None:
        return best
    for ab in art_boxes:
        ax1, ay1, ax2, ay2 = ab
        dx = max(0.0, float(ax1) - float(x2), float(x1) - float(ax2))
        dy = max(0.0, float(ay1) - float(y2), float(y1) - float(ay2))
        d = math.hypot(dx, dy) / bh
        if best is None or d < best:
            best = d
    return best if best is not None else 0.0


def _select_missing_samples(ctx, g, ws, we, n_seq=3):
    """Chọn 1 frame tiếp xúc/tiếp cận + các frame AFTER khi hiện vật đã biến mất -> ưu tiên thấy rõ trạng thái mất ở cuối."""
    avail = [fi for fi in range(ws, we + 1) if ctx.store.get(fi) is not None]
    if not avail:
        return []
    n_seq = max(2, int(n_seq))
    if len(avail) <= n_seq:
        return avail
    tid = g['tid']
    ev_start = int(g.get('start', avail[0]))
    peak = int(g.get('peak') if g.get('peak') is not None else avail[len(avail) // 2])
    art_boxes = [ctx.artifact_by_id[a]['box'] for a in g.get('artifact_ids', []) if a in ctx.artifact_by_id]
    tracked = []
    for fi in avail:
        rec = next((r for r in ctx.tracks.get(fi, []) if r['id'] == tid), None)
        if rec is not None:
            tracked.append((_min_dist_to_artifacts(rec, art_boxes), abs(fi - ev_start), fi))
    after_fi = avail[-1]
    pre_tracked = [t for t in tracked if t[2] <= ev_start]
    if pre_tracked:
        closest_fi = min(pre_tracked)[2]
    elif tracked:
        closest_fi = min(tracked)[2]
    else:
        closest_fi = min(avail, key=lambda f: abs(f - ev_start))
    picked = {closest_fi, after_fi}
    if len(picked) < n_seq:
        after_pool = [f for f in avail if f >= ev_start and f not in picked]
        target_mid = peak if ev_start <= peak < after_fi else (ev_start + after_fi) // 2
        if after_pool:
            unocc_far = [
                f for f in after_pool
                if abs(f - closest_fi) >= 3 and abs(f - after_fi) >= 3
                and not _exhibit_occluded_by_other(ctx, f, tid, art_boxes)
            ]
            far_pool = unocc_far or [f for f in after_pool if abs(f - closest_fi) >= 3 and abs(f - after_fi) >= 3]
            pool = far_pool or after_pool
            best_after = min(pool, key=lambda f: (abs(f - target_mid), -f))
            picked.add(best_after)
    while len(picked) < n_seq:
        rem = [f for f in avail if f not in picked]
        if not rem:
            break
        picked.add(rem[-1])
    return sorted(picked)[:n_seq]


_NEGATE_TARGET_RE = re.compile(
    r'\b(?:not|no|without)\s+(?:touching|contact(?:ing)?|lifting|removing|holding)\s+(?:the\s+)?blue[- ]outlined\b'
    r'|\bnot\s+(?:the\s+)?blue[- ]outlined\b',
    re.I,
)


def _reason_negates_target(rec):
    parsed = rec.get('parsed') or {}
    txt = str(parsed.get('evidence') or parsed.get('reason') or rec.get('evidence') or rec.get('raw') or '')
    return bool(txt and _NEGATE_TARGET_RE.search(txt))


def _exhibit_occluded_by_other(ctx, fi, tid, art_boxes):
    """True nếu có người khác (id != tid) che >= 35% diện tích một hiện vật mục tiêu tại frame fi."""
    if not art_boxes or tid is None:
        return False
    recs = (getattr(ctx, 'tracks', None) or {}).get(fi) or ()
    for r in recs:
        if int(r.get('id', -1)) == int(tid):
            continue
        pb = r.get('box')
        if pb is None or len(pb) < 4:
            continue
        px1, py1, px2, py2 = float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3])
        for ab in art_boxes:
            ax1, ay1, ax2, ay2 = float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])
            area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
            inter = max(0.0, min(px2, ax2) - max(px1, ax1)) * max(0.0, min(py2, ay2) - max(py1, ay1))
            if inter / area_a >= 0.35:
                return True
    return False


def _select_peak_samples(ctx, g, ws, we, n_seq=5):
    """Chọn N frame dàn đều trên khoảng tiếp xúc [f_pre, f_post], ưu tiên frame không bị người khác che hiện vật."""
    avail = [fi for fi in range(ws, we + 1) if ctx.store.get(fi) is not None]
    if not avail or len(avail) <= max(1, int(n_seq)):
        return avail
    n_seq = max(3, int(n_seq))
    fps = max(float(getattr(ctx, 'fps', 25.0) or 25.0), 1e-3)
    ev_start = int(g.get('start', ws))
    ev_end = int(g.get('end', we))
    peak = int(g.get('peak') if g.get('peak') is not None else (ev_start + ev_end) // 2)
    c_frames = [
        int(f)
        for ev in (g.get('events') or ())
        for f in (ev.get('contact_frames') or ())
    ]
    c0, c1 = (min(c_frames), max(c_frames)) if c_frames else (ev_start, ev_end)
    if c_frames:
        f_pre = max(ws, c0 - int(round(0.15 * fps)))
        f_post = min(we, c1 + int(round(0.20 * fps)))
    else:
        f_pre = max(ws, ev_start - int(round(0.35 * fps)))
        f_post = min(we, ev_end + int(round(0.60 * fps)))
    if f_post < f_pre:
        f_pre, f_post = ws, we

    targets = [int(round(v)) for v in np.linspace(f_pre, f_post, n_seq).tolist()]
    if c0 < peak < c1 and (c1 - c0) >= 4 and len(targets) >= 3:
        best_i = min(range(1, len(targets) - 1), key=lambda i: abs(targets[i] - peak))
        targets[best_i] = peak

    art_by_id = getattr(ctx, 'artifact_by_id', None) or {}
    art_boxes = [art_by_id[a]['box'] for a in (g.get('artifact_ids') or ()) if a in art_by_id and art_by_id[a].get('box') is not None]
    tid = g.get('tid')
    picked = set()

    def _pick_nearest(target, pool, prefer_unocc=True):
        unused = [f for f in pool if f not in picked]
        if not unused:
            return None
        if prefer_unocc and art_boxes and tid is not None:
            near_unocc = [f for f in unused if abs(f - target) <= 3 and not _exhibit_occluded_by_other(ctx, f, tid, art_boxes)]
            if near_unocc:
                best = min(near_unocc, key=lambda f: (abs(f - target), f))
                picked.add(best)
                return best
        best = min(unused, key=lambda f: (abs(f - target), f))
        picked.add(best)
        return best

    for t in targets:
        if len(picked) >= n_seq:
            break
        _pick_nearest(t, avail, prefer_unocc=True)

    focus_pool = [f for f in avail if f_pre <= f <= f_post] or avail
    while len(picked) < n_seq:
        sp = sorted(picked)
        if len(sp) >= 2:
            gap_idx = max(range(len(sp) - 1), key=lambda k: sp[k + 1] - sp[k])
            gap_target = (sp[gap_idx] + sp[gap_idx + 1]) // 2
        else:
            gap_target = peak
        if _pick_nearest(gap_target, focus_pool, prefer_unocc=True) is None:
            if _pick_nearest(gap_target, avail, prefer_unocc=False) is None:
                break
    return sorted(picked)[:n_seq]


def prepare_task_for_vlm(ctx, g, async_export=False):
    """Lấy tham chiếu frame trong RAM (~<1ms); nếu async_export=True thì đẩy bước vẽ/nén/ghi JPEG sang VLMWorker."""
    t0 = time.perf_counter()
    ws, we = g['window']
    ws = max(ws, ctx.store.oldest())
    g['window'] = [ws, we]
    if g.get('missing'):
        samples = _select_missing_samples(ctx, g, ws, we, n_seq=int(EXPORT.get('missing_n_images', 3)))
    else:
        samples = _select_peak_samples(ctx, g, ws, we, n_seq=int(EXPORT.get('n_sample_frames', 5)))
    g['samples'] = samples
    g['crop'], g['scale'] = plan_crop(g, ctx)
    gdir = ctx.dir / 'vlm_inputs' / g['name']
    ref_idx, ref_img = (_scene_ref_frame(ctx, g['start']) if EXPORT.get('before_ref', True) else (None, None))
    frame_imgs = {}
    used = []
    for fi in samples:
        img = ctx.store.get(fi)
        if img is not None:
            frame_imgs[fi] = img
            used.append(fi)
    has_before = ref_img is not None
    all_idxs = ([ref_idx] if has_before else []) + used
    tracks_snap = {fi: list(ctx.tracks.get(fi) or []) for fi in all_idxs}
    arts_snap = {aid: dict(ctx.artifact_by_id[aid]) for aid in g['artifact_ids'] if aid in ctx.artifact_by_id}
    art_obj = getattr(ctx, 'art', None)
    contours_snap = {aid: list(art_obj.contours.get(aid, [])) for aid in g['artifact_ids']} if art_obj is not None else {}
    snap_ctx = SimpleNamespace(
        Sst=ctx.Sst,
        fps=ctx.fps,
        tracks=tracks_snap,
        artifact_by_id=arts_snap,
        art=SimpleNamespace(contours=contours_snap),
    )
    g['samples'] = used
    g['has_before'] = has_before
    g['before_frame'] = ref_idx if has_before else None
    g['dir'] = gdir
    g['task_id'] = f"{ctx.exp}/{ctx.key}/{g['name']}"
    dt = float(np.mean(np.diff(used))) / ctx.fps if len(used) > 1 else 0.0
    before_note = getattr(settings, 'BEFORE_NOTE', '') if has_before else ''
    n_total = len(used) + (1 if has_before else 0)
    is_missing = bool(g.get('missing'))
    tmpl = getattr(settings, 'MISSING_PROMPT_TEMPLATE', settings.PROMPT_TEMPLATE) if is_missing else settings.PROMPT_TEMPLATE
    prompt = tmpl.format(n=n_total, dt=dt, tid=g['tid'], before_note=before_note)
    vlm_spec = getattr(getattr(ctx, 'vlm', None), 'spec', None)
    vlm_n_images = vlm_spec.get('n_images') if isinstance(vlm_spec, dict) else (settings.MODELS.get('vlm') or {}).get('n_images')
    snap = dict(
        gdir=gdir,
        ctx=snap_ctx,
        used=used,
        ws=ws,
        fps=ctx.fps,
        ref_idx=ref_idx,
        ref_img=ref_img,
        ref_cache=ctx.__dict__.setdefault('_masked_ref_cache', {}),
        frame_imgs=frame_imgs,
        image_set=settings.VLM_IMAGE_SET,
        prompt=prompt,
        vlm_n_images=vlm_n_images,
    )
    task = dict(
        task_id=g['task_id'],
        video_key=ctx.key,
        segment=g['name'],
        tid=g['tid'],
        artifact_ids=list(g['artifact_ids']),
        missing=is_missing,
        images=[],
        times=[],
        has_before=has_before,
        before_frame=ref_idx if has_before else None,
        prompt=prompt,
        system=getattr(settings, 'MISSING_SYSTEM_PROMPT', settings.SYSTEM_PROMPT) if is_missing else settings.SYSTEM_PROMPT,
        t_emit=time.perf_counter(),
    )
    if async_export:
        g['snap_ms'] = round((time.perf_counter() - t0) * 1e3, 2)
        task['_export'] = lambda g=g, snap=snap, io_exec=None, n_images=None: _render_and_save_snapshot(g, snap, io_exec=io_exec, n_images=n_images)
    else:
        exported = _render_and_save_snapshot(g, snap)
        task.update(exported)

    export_clips = bool(getattr(ctx, 'rt', {}).get('export_alert_clips', True))
    if export_clips and hasattr(ctx, 'pending_clips') and hasattr(ctx, 'store'):
        clip_frames = []
        for fi in range(ws, we + 1):
            img = ctx.store.get(fi)
            if img is not None:
                clip_frames.append((fi, img, list(ctx.tracks.get(fi) or [])))
        if clip_frames:
            clip_snap = dict(
                gdir=gdir,
                tid=int(g['tid']),
                artifact_ids=list(g['artifact_ids']),
                arts=arts_snap,
                contours=contours_snap,
                frames=clip_frames,
                fps=float(ctx.fps or 25.0),
                sst=float(ctx.Sst or 1.0),
            )
            lock = getattr(ctx, 'pending_clips_lock', None)
            if lock is not None:
                with lock:
                    while len(ctx.pending_clips) >= 12:
                        ctx.pending_clips.pop(next(iter(ctx.pending_clips)), None)
                    ctx.pending_clips[g['task_id']] = clip_snap
            else:
                ctx.pending_clips[g['task_id']] = clip_snap
    return task


def export_task(ctx, g):
    """Cắt ảnh cho 1 đoạn VLM từ ring buffer (ảnh gốc thu nhỏ), lưu ra đĩa, trả task cho VLMWorker."""
    return prepare_task_for_vlm(ctx, g, async_export=False)


# ---------------- Quyết định từ VLM (như Phase 7) ----------------
def decide(r):
    if r is None:
        return 'CANDIDATE', None, None
    parsed = r.get('parsed') or {}
    label, conf = r.get('label'), parsed.get('confidence')
    if label in settings.ANOMALY_LABELS and (conf is None or conf >= settings.VLM_MIN_CONF):
        return 'ANOMALY', label, conf
    if label == 'normal':
        return 'NORMAL', label, conf
    return 'CANDIDATE', label, conf


def vlm_contact_indices(parsed, n):
    idx = []
    cf = parsed.get('contact_frames')
    if isinstance(cf, list):
        for k in cf:
            try:
                k = int(k)
            except (TypeError, ValueError):
                continue
            if 1 <= k <= n:
                idx.append(k)
    if not idx and parsed.get('evidence'):
        m = re.search(r'frames?\s+(\d+)', str(parsed['evidence']), re.I)
        if m and 1 <= int(m.group(1)) <= n:
            idx.append(int(m.group(1)))
    return sorted(set(idx))


def alarm_onset(e, g, vidx):
    first_contact = e['contact_frames'][0]
    if settings.ALARM_ONSET == 'event':
        return e['start_frame'], 'event'
    if settings.ALARM_ONSET == 'contact' or not vidx:
        return first_contact, 'contact_2d'
    k = vidx[0]
    confirmed = g['samples'][k - 1]
    prev = g['samples'][k - 2] if k >= 2 else -1
    between = [f for f in e['contact_frames'] if prev < f <= confirmed]
    return (between[0], 'vlm+contact_2d') if between else (confirmed, 'vlm')


def _resize_small(img, max_side=160):
    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w, 1))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    if sw == w and sh == h:
        return img.copy(), 1.0, 1.0
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    return small, sw / float(w), sh / float(h)


def _frame_features_small(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy) / 4.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
    tot = float(hist.sum())
    if tot > 0:
        hist /= tot
    return dict(bgr=small.astype(np.float32), gray=gray, grad=grad, hist=hist)


def _patch_change_score(cur_bgr, cur_grad, ref_bgr, ref_grad, cfg, mask=None, edge_mask=None):
    if mask is not None and not np.any(mask):
        return 0.0
    if edge_mask is None or not np.any(edge_mask):
        edge_mask = mask
    if mask is None:
        ed = float(np.abs(cur_grad - ref_grad).mean())
        cd = float(np.abs(cur_bgr - ref_bgr).mean())
    else:
        ed = float(np.abs(cur_grad[edge_mask] - ref_grad[edge_mask]).mean())
        cd = float(np.abs(cur_bgr[mask] - ref_bgr[mask]).mean())
    edge_diff = min(1.0, ed / max(float(cfg.get('edge_diff_scale', 64.0)), 1e-3))
    color_diff = min(1.0, cd / max(float(cfg.get('color_diff_scale', 48.0)), 1e-3))
    w_edge = float(cfg.get('edge_weight', 0.5))
    return w_edge * edge_diff + (1.0 - w_edge) * color_diff


def _carry_patch(feats, box, sx, sy, luma_shift=0.0, size=(24, 24)):
    sh, sw = feats['gray'].shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx1 = max(0, int(math.floor((x1 - 0.10 * bw) * sx)))
    cy1 = max(0, int(math.floor((y1 + 0.15 * bh) * sy)))
    cx2 = min(sw, int(math.ceil((x2 + 0.10 * bw) * sx)))
    cy2 = min(sh, int(math.ceil((y1 + 0.85 * bh) * sy)))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    bgr = cv2.resize(feats['bgr'][cy1:cy2, cx1:cx2] - float(luma_shift), size, interpolation=cv2.INTER_AREA)
    grad = cv2.resize(feats['grad'][cy1:cy2, cx1:cx2], size, interpolation=cv2.INTER_AREA)
    return bgr, grad


class MissingArtifactDetector:
    """Phát hiện hiện vật biến mất khỏi vùng mask hoặc người mang vật đi ra (CPU nhẹ ở ~160px)."""

    def __init__(self, fps=25.0):
        self.fps = max(float(fps or 25.0), 1e-3)
        self.reset_scene([], {}, ref_idx=0, scene_start=0, ref_frame=None)

    def reset_scene(self, artifacts, masks, ref_idx=0, scene_start=0, ref_frame=None):
        self.artifacts = list(artifacts or [])
        self.art_boxes = {int(a['id']): a['box'] for a in self.artifacts if a.get('box') is not None}
        self.masks = {int(aid): mk.astype(bool) for aid, mk in (masks or {}).items()}
        self.ref_idx = int(ref_idx or 0)
        self.scene_start = int(scene_start or 0)
        self.small_shape = None
        self.small_masks = {}
        self.union_small = None
        self.ref_feats = None
        self.prev_feats = None
        self.art_refs = {}
        self.streaks = {}
        self.near_hist = defaultdict(deque)
        self.last_emit_aid = {}
        self.last_emit_tid = {}
        self.last_check_frame = None
        self.carry_tracks = {}
        self.removed_aids = set()
        self.restore_streaks = {}
        self.last_scores = {}
        self.last_unoccluded = {}
        self._newly_removed = []
        self._newly_restored = []
        self.reject_cycles = {}
        if ref_frame is not None:
            self._init_from_ref_frame(ref_frame)

    def consume_mask_updates(self):
        rem, res = list(self._newly_removed), list(self._newly_restored)
        self._newly_removed.clear()
        self._newly_restored.clear()
        return rem, res

    @staticmethod
    def _clear_carry_anchor(st):
        st['approached'] = False
        st['anchor_aid'] = None
        st['anchor_xy'] = None
        st['anchor_frame'] = None
        st['min_nd'] = None
        st['streak_start'] = None
        st['checks'] = 0

    def _clear_carry_anchor_for_aid(self, aid):
        aid = int(aid)
        for st in self.carry_tracks.values():
            if st.get('anchor_aid') is not None and int(st['anchor_aid']) == aid:
                self._clear_carry_anchor(st)

    def mark_removed(self, aid):
        aid = int(aid)
        self.removed_aids.add(aid)
        self.streaks.pop(aid, None)
        self.restore_streaks.pop(aid, None)
        self.reject_cycles.pop(aid, None)
        self._clear_carry_anchor_for_aid(aid)

    def mark_restored(self, aid, reset_cooldown=False):
        aid = int(aid)
        self.removed_aids.discard(aid)
        self.streaks.pop(aid, None)
        self.restore_streaks.pop(aid, None)
        self.reject_cycles.pop(aid, None)
        if reset_cooldown:
            self.last_emit_aid.pop(aid, None)

    def record_vlm_reject(self, aid):
        aid = int(aid)
        self.removed_aids.discard(aid)
        self.streaks.pop(aid, None)
        self.restore_streaks.pop(aid, None)
        cnt = int(self.reject_cycles.get(aid, 0)) + 1
        self.reject_cycles[aid] = cnt
        return cnt

    def check_artifact_intact(self, aid, frame_img, recs=None, cfg=None):
        """Kiểm tra nhanh hiện vật còn nguyên trên tường hay đã đổi/bị che tại frame_img."""
        aid = int(aid)
        if aid not in self.art_refs or aid not in self.small_masks or frame_img is None:
            return 'occluded', None
        cfg = _missing_detect_cfg() if cfg is None else cfg
        small, sx, sy = _resize_small(frame_img, max_side=int(cfg.get('max_side', 160)))
        sh, sw = small.shape[:2]
        if self.small_shape != (sh, sw, sx, sy):
            self._init_small_masks(sh, sw, sx, sy)
        feats = _frame_features_small(small)
        person_mask = self._person_mask_small(recs or (), sh, sw, sx, sy)
        mk_s, mk_edge = self.small_masks[aid]
        max_occ = float(cfg.get('max_person_occlude', 0.25))
        occ = float((mk_s & person_mask).sum()) / max(int(mk_s.sum()), 1)
        if occ > max_occ:
            return 'occluded', None
        bg = (~self.union_small) & (~person_mask)
        if int(bg.sum()) < max(16, int(0.1 * sh * sw)):
            bg = ~person_mask
        if int(bg.sum()) < 8:
            bg = np.ones((sh, sw), bool)
        luma_shift_ref = float(feats['gray'][bg].mean() - self.ref_feats['gray'][bg].mean()) if self.ref_feats is not None else 0.0
        cur_bgr_comp = feats['bgr'] - luma_shift_ref
        m = mk_s & (~person_mask)
        me = mk_edge & (~person_mask)
        if not m.any():
            m = mk_s
        if not me.any():
            me = mk_edge
        art_ref = self.art_refs[aid]
        score = _patch_change_score(cur_bgr_comp, feats['grad'], art_ref['bgr'], art_ref['grad'], cfg, mask=m, edge_mask=me)
        change_thr = float(cfg.get('change_thr', 0.35))
        return ('intact', float(score)) if score < change_thr * 0.75 else ('changed', float(score))

    def _init_small_masks(self, sh, sw, sx, sy):
        self.small_shape = (sh, sw, sx, sy)
        self.small_masks = {}
        union = np.zeros((sh, sw), bool)
        kernel = np.ones((3, 3), np.uint8)
        for aid, mk in self.masks.items():
            if mk.shape[:2] == (sh, sw):
                mk_s = mk.copy()
            else:
                mk_s = cv2.resize(mk.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) >= 0.3
                if not mk_s.any() and mk.any():
                    bx = self.art_boxes.get(aid)
                    if bx is not None:
                        x1 = max(0, min(sw - 1, int(bx[0] * sx)))
                        y1 = max(0, min(sh - 1, int(bx[1] * sy)))
                        x2 = max(x1 + 1, min(sw, int(math.ceil(bx[2] * sx))))
                        y2 = max(y1 + 1, min(sh, int(math.ceil(bx[3] * sy))))
                        mk_s[y1:y2, x1:x2] = True
            mk_edge = cv2.dilate(mk_s.astype(np.uint8), kernel, iterations=1).astype(bool)
            self.small_masks[aid] = (mk_s, mk_edge)
            union |= mk_s
        self.union_small = union

    def _init_from_ref_frame(self, ref_frame):
        cfg = _missing_detect_cfg()
        small, sx, sy = _resize_small(ref_frame, max_side=int(cfg.get('max_side', 160)))
        sh, sw = small.shape[:2]
        self._init_small_masks(sh, sw, sx, sy)
        feats = _frame_features_small(small)
        self.ref_feats = feats
        self.prev_feats = feats
        for aid in self.small_masks:
            self.art_refs[aid] = dict(bgr=feats['bgr'].copy(), grad=feats['grad'].copy())

    @staticmethod
    def _person_mask_small(recs, sh, sw, sx, sy):
        pm = np.zeros((sh, sw), bool)
        thr = float(CFG.get('pose_conf_thr', 0.30))
        dil_kernel = np.ones((3, 3), np.uint8)
        limb_pairs = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 6), (11, 12))
        for rec in recs or ():
            kp, kc = rec.get('kp'), rec.get('kc')
            x1, y1, x2, y2 = rec['box']
            pts = {}
            if kp is not None and kc is not None:
                n_kpt = min(len(kp), len(kc), 17)
                for k in range(n_kpt):
                    if float(kc[k]) >= thr:
                        px = max(0, min(sw - 1, int(round(float(kp[k][0]) * sx))))
                        py = max(0, min(sh - 1, int(round(float(kp[k][1]) * sy))))
                        pts[k] = (px, py)
            if len(pts) >= 4:
                pm_u8 = np.zeros((sh, sw), np.uint8)
                bh_s = max(float(y2 - y1) * sy, 1.0)
                head_pts = [pts[k] for k in (0, 1, 2, 3, 4) if k in pts]
                if head_pts:
                    hx = int(round(sum(p[0] for p in head_pts) / len(head_pts)))
                    hy = int(round(sum(p[1] for p in head_pts) / len(head_pts)))
                elif 5 in pts or 6 in pts:
                    sh_pts = [pts[k] for k in (5, 6) if k in pts]
                    hx = int(round(sum(p[0] for p in sh_pts) / len(sh_pts)))
                    hy = max(0, int(round(sum(p[1] for p in sh_pts) / len(sh_pts) - 0.12 * bh_s)))
                else:
                    hx, hy = None, None
                if hx is not None:
                    hr = max(3, int(round(0.15 * bh_s)))
                    cv2.circle(pm_u8, (hx, hy), hr, 1, -1)
                    hy_top = max(0, int(round(y1 * sy + 0.08 * bh_s)))
                    if hy_top < hy:
                        cv2.circle(pm_u8, (hx, hy_top), hr, 1, -1)
                torso_pts = [pts[k] for k in (5, 6, 12, 11) if k in pts]
                if len(torso_pts) >= 3:
                    cv2.fillConvexPoly(pm_u8, np.asarray(torso_pts, dtype=np.int32), 1)
                thick = max(2, int(round(0.06 * bh_s)))
                for a, b in limb_pairs:
                    if a in pts and b in pts:
                        cv2.line(pm_u8, pts[a], pts[b], 1, thick)
                pm_u8 = cv2.dilate(pm_u8, dil_kernel, iterations=1)
                pm |= (pm_u8 > 0)
            else:
                xa = max(0, int(math.floor(x1 * sx)))
                ya = max(0, int(math.floor(y1 * sy)))
                xb = min(sw, int(math.ceil(x2 * sx)))
                yb = min(sh, int(math.ceil(y2 * sy)))
                if xb > xa and yb > ya:
                    pm[ya:yb, xa:xb] = True
        return pm

    @staticmethod
    def _person_artifact_norm_dist(rec, aid, art_box, dist_maps):
        x1, y1, x2, y2 = rec['box']
        bh = max(float(y2 - y1), 1.0)
        dm = dist_maps.get(aid) if dist_maps else None
        if dm is not None:
            H, W = dm.shape
            xa, ya = max(0, int(x1)), max(0, int(y1))
            xb, yb = min(W, int(math.ceil(x2))), min(H, int(math.ceil(y2)))
            if xb > xa and yb > ya:
                return float(dm[ya:yb, xa:xb].min()) / bh
        if art_box is not None:
            ax1, ay1, ax2, ay2 = art_box
            dx = max(0.0, float(ax1) - float(x2), float(x1) - float(ax2))
            dy = max(0.0, float(ay1) - float(y2), float(y1) - float(ay2))
            return math.hypot(dx, dy) / bh
        return None

    def _update_near_history(self, frame_idx, recs, dist_maps, cfg, fps):
        max_range = float(cfg.get('person_range_norm', 1.5))
        keep_frames = max(1, int(round(max(5.0, float(cfg.get('sustain_sec', 0.7)) + 3.5) * fps)))
        for aid in self.masks:
            if aid in self.removed_aids:
                continue
            art_box = self.art_boxes.get(aid)
            dq = self.near_hist[aid]
            for rec in recs or ():
                nd = self._person_artifact_norm_dist(rec, aid, art_box, dist_maps)
                if nd is not None and nd <= max_range:
                    dq.append((frame_idx, nd, int(rec['id'])))
            while dq and frame_idx - dq[0][0] > keep_frames:
                dq.popleft()

    def _find_near_persons(self, aid, streak_start, frame_idx, recs, dist_maps, cfg, fps, max_tids=None):
        max_range = float(cfg.get('person_range_norm', 1.5))
        max_tids = max(1, int(max_tids if max_tids is not None else cfg.get('max_suspect_tids', 3)))
        art_box = self.art_boxes.get(aid)
        best_by_tid = {}
        for rec in recs or ():
            nd = self._person_artifact_norm_dist(rec, aid, art_box, dist_maps)
            if nd is not None and nd <= max_range:
                tid = int(rec['id'])
                if tid not in best_by_tid or nd < best_by_tid[tid]:
                    best_by_tid[tid] = nd
        lookback = streak_start - int(round(3.5 * fps))
        for f_idx, nd, tid in self.near_hist.get(aid, ()):
            if lookback <= f_idx <= frame_idx and nd <= max_range:
                tid = int(tid)
                if tid not in best_by_tid or nd < best_by_tid[tid]:
                    best_by_tid[tid] = nd
        ranked = sorted((nd, tid) for tid, nd in best_by_tid.items())
        return [(tid, nd) for nd, tid in ranked[:max_tids]]

    def _find_near_person(self, aid, streak_start, frame_idx, recs, dist_maps, cfg, fps):
        hits = self._find_near_persons(aid, streak_start, frame_idx, recs, dist_maps, cfg, fps, max_tids=1)
        return hits[0] if hits else (None, None)

    def _update_carry_positions(self, frame_idx, recs, dist_maps, cfg):
        if not cfg.get('carry_detect', True):
            return
        max_range = float(cfg.get('person_range_norm', 1.5))
        for rec in recs or ():
            tid = int(rec['id'])
            x1, y1, x2, y2 = rec['box']
            cx, cy, bh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(float(y2 - y1), 1.0)
            st = self.carry_tracks.get(tid)
            if st is None:
                st = self.carry_tracks[tid] = dict(
                    entry_frame=frame_idx,
                    entry_patch=None,
                    approached=False,
                    anchor_xy=None,
                    anchor_aid=None,
                    anchor_frame=None,
                    min_nd=None,
                    dwell_xy=(cx, cy),
                    dwell_frames=1,
                    streak_start=None,
                    last_frame=frame_idx,
                    checks=0,
                    peak_frame=frame_idx,
                    peak_score=0.0,
                )
            else:
                st['last_frame'] = frame_idx
                move_norm = math.hypot(cx - st['dwell_xy'][0], cy - st['dwell_xy'][1]) / bh
                if move_norm <= 0.25:
                    st['dwell_frames'] += 1
                else:
                    st['dwell_xy'] = (cx, cy)
                    st['dwell_frames'] = 1

            if st.get('anchor_aid') is not None and int(st['anchor_aid']) in self.removed_aids:
                self._clear_carry_anchor(st)

            best = None
            for aid in self.masks:
                if aid in self.removed_aids:
                    continue
                if dist_maps is not None and aid not in dist_maps:
                    continue
                nd = self._person_artifact_norm_dist(rec, aid, self.art_boxes.get(aid), dist_maps)
                if nd is not None and nd <= max_range:
                    if best is None or nd < best[0]:
                        best = (nd, aid)
            if best is not None:
                nd, aid = best
                if not st['approached'] or st['min_nd'] is None or nd <= st['min_nd']:
                    st['approached'] = True
                    st['anchor_xy'] = (cx, cy)
                    st['anchor_aid'] = aid
                    st['anchor_frame'] = int(frame_idx)
                    st['min_nd'] = nd
                elif st.get('anchor_aid') == aid:
                    st['anchor_frame'] = int(frame_idx)
            elif not self.masks and not st['approached'] and st['dwell_frames'] >= max(3, int(round(0.5 * self.fps))):
                st['approached'] = True
                st['anchor_xy'] = st['dwell_xy']
                st['anchor_frame'] = int(frame_idx)

    def step(self, frame_idx, recs, work=None, dist_maps=None):
        cfg = _missing_detect_cfg()
        if not cfg.get('enabled', True) or work is None:
            return []
        fps = self.fps
        recs = recs or []
        self._update_near_history(frame_idx, recs, dist_maps or {}, cfg, fps)
        self._update_carry_positions(frame_idx, recs, dist_maps or {}, cfg)

        if frame_idx < self.ref_idx:
            return []

        check_step = max(1, int(round(float(cfg.get('check_sec', 1.0)) * fps)))
        sustain_frames = max(1, int(round(float(cfg.get('sustain_sec', 1.5)) * fps)))
        carry_sustain_frames = max(1, int(round(float(cfg.get('carry_sustain_sec', 1.5)) * fps)))
        active_step = max(1, min(check_step, max(1, min(sustain_frames, carry_sustain_frames) // 2)))
        has_active = bool(self.streaks) or any(st.get('streak_start') is not None for st in self.carry_tracks.values())
        step_needed = active_step if has_active else check_step

        need_ref = (self.ref_feats is None) or (len(self.art_refs) < len(self.masks))
        need_carry_entry = bool(cfg.get('carry_detect', True)) and any(
            self.carry_tracks[int(r['id'])].get('entry_patch') is None for r in recs
        )
        is_check = (self.last_check_frame is None) or (frame_idx - self.last_check_frame >= step_needed)
        if not (is_check or need_ref or need_carry_entry):
            return []

        small, sx, sy = _resize_small(work, max_side=int(cfg.get('max_side', 160)))
        sh, sw = small.shape[:2]
        if self.small_shape != (sh, sw, sx, sy):
            self._init_small_masks(sh, sw, sx, sy)
        feats = _frame_features_small(small)
        person_mask = self._person_mask_small(recs, sh, sw, sx, sy)

        if self.ref_feats is None:
            self.ref_feats = feats
            self.prev_feats = feats

        bg = (~self.union_small) & (~person_mask)
        if int(bg.sum()) < max(16, int(0.1 * sh * sw)):
            bg = ~person_mask
        if int(bg.sum()) < 8:
            bg = np.ones((sh, sw), bool)

        luma_shift_ref = float(feats['gray'][bg].mean() - self.ref_feats['gray'][bg].mean())
        luma_diff_ref = abs(luma_shift_ref)
        hist_diff_ref = 0.5 * float(np.abs(feats['hist'] - self.ref_feats['hist']).sum())
        luma_diff_prev = abs(float(feats['gray'][bg].mean() - self.prev_feats['gray'][bg].mean())) if self.prev_feats else 0.0
        hist_diff_prev = 0.5 * float(np.abs(feats['hist'] - self.prev_feats['hist']).sum()) if self.prev_feats else 0.0
        self.prev_feats = feats

        global_changed = (
            luma_diff_ref >= float(cfg.get('global_luma_diff', 25.0))
            or hist_diff_ref >= float(cfg.get('global_hist_thr', 0.35))
            or luma_diff_prev >= float(cfg.get('global_luma_diff', 25.0))
            or hist_diff_prev >= float(cfg.get('global_hist_thr', 0.35))
        )
        if global_changed:
            self.streaks.clear()
            for st in self.carry_tracks.values():
                st['streak_start'] = None
                st['checks'] = 0
            if is_check:
                self.last_check_frame = frame_idx
            return []

        max_occ = float(cfg.get('max_person_occlude', 0.25))
        for aid, (mk_s, _) in self.small_masks.items():
            if aid not in self.art_refs:
                occ = float((mk_s & person_mask).sum()) / max(int(mk_s.sum()), 1)
                if occ <= max_occ:
                    self.art_refs[aid] = dict(
                        bgr=feats['bgr'] - luma_shift_ref,
                        grad=feats['grad'].copy(),
                    )

        if cfg.get('carry_detect', True):
            for rec in recs:
                tid = int(rec['id'])
                st = self.carry_tracks.get(tid)
                if st is not None and st['entry_patch'] is None:
                    st['entry_patch'] = _carry_patch(feats, rec['box'], sx, sy, luma_shift=luma_shift_ref)

        if not is_check:
            return []
        self.last_check_frame = frame_idx

        events = []
        cooldown_frames = max(1, int(round(float(cfg.get('cooldown_sec', 4.0)) * fps)))
        cur_bgr_comp = feats['bgr'] - luma_shift_ref
        change_thr = float(cfg.get('change_thr', 0.35))
        restore_thr = float(cfg.get('restore_thr', 0.22))
        restore_sustain_frames = max(1, int(round(float(cfg.get('restore_sustain_sec', 1.0)) * fps)))

        for aid, art_ref in self.art_refs.items():
            mk_s, mk_edge = self.small_masks[aid]
            occ = float((mk_s & person_mask).sum()) / max(int(mk_s.sum()), 1)
            if occ > max_occ:
                st = self.streaks.get(aid)
                if st is not None and frame_idx - st['last_frame'] > max(sustain_frames * 2, int(round(5.0 * fps))):
                    self.streaks.pop(aid, None)
                continue

            m = mk_s & (~person_mask)
            me = mk_edge & (~person_mask)
            if not m.any():
                m = mk_s
            if not me.any():
                me = mk_edge
            score = _patch_change_score(cur_bgr_comp, feats['grad'], art_ref['bgr'], art_ref['grad'], cfg, mask=m, edge_mask=me)
            self.last_scores[aid] = float(score)
            self.last_unoccluded[aid] = (int(frame_idx), float(score))
            if aid in self.removed_aids:
                if score <= restore_thr:
                    rst = self.restore_streaks.get(aid)
                    if rst is None:
                        rst = self.restore_streaks[aid] = dict(start_frame=frame_idx, last_frame=frame_idx, checks=1)
                    else:
                        rst['last_frame'] = frame_idx
                        rst['checks'] += 1
                    if (frame_idx - rst['start_frame']) >= restore_sustain_frames and (rst['checks'] >= 2 or restore_sustain_frames <= 1):
                        self.removed_aids.discard(aid)
                        self.restore_streaks.pop(aid, None)
                        self.reject_cycles.pop(aid, None)
                        self._newly_restored.append(aid)
                else:
                    self.restore_streaks.pop(aid, None)
                continue

            if score > change_thr:
                last_aid = self.last_emit_aid.get(aid)
                if last_aid is not None and (frame_idx - last_aid) < cooldown_frames:
                    self.streaks.pop(aid, None)
                    continue
                st = self.streaks.get(aid)
                if st is None:
                    st = self.streaks[aid] = dict(
                        start_frame=frame_idx,
                        last_frame=frame_idx,
                        checks=1,
                        peak_frame=frame_idx,
                        peak_score=score,
                    )
                else:
                    st['last_frame'] = frame_idx
                    st['checks'] += 1
                    if score > st['peak_score']:
                        st['peak_score'] = score
                        st['peak_frame'] = frame_idx

                if (frame_idx - st['start_frame']) >= sustain_frames and (st['checks'] >= 2 or sustain_frames <= 1):
                    self.removed_aids.add(aid)
                    self._newly_removed.append(aid)
                    self._clear_carry_anchor_for_aid(aid)
                    streak_start = int(st['start_frame'])
                    peak_frame = int(st['peak_frame'])
                    peak_score = round(float(st['peak_score']), 4)
                    self.streaks.pop(aid, None)
                    last_aid = self.last_emit_aid.get(aid)
                    if last_aid is None or (frame_idx - last_aid) >= cooldown_frames:
                        suspects = self._find_near_persons(aid, streak_start, frame_idx, recs, dist_maps, cfg, fps)
                        for tid, min_nd in suspects:
                            events.append(dict(
                                track_id=int(tid),
                                artifact_id=int(aid),
                                start_frame=streak_start,
                                end_frame=int(frame_idx),
                                peak_frame=peak_frame,
                                min_norm_dist=min_nd,
                                score=peak_score,
                                carry=False,
                            ))
                            self.last_emit_tid[tid] = frame_idx
                        if suspects:
                            self.last_emit_aid[aid] = frame_idx
            else:
                self.streaks.pop(aid, None)
                self.reject_cycles.pop(aid, None)

        if cfg.get('carry_detect', True):
            carry_thr = float(cfg.get('carry_change_thr', 0.42))
            approach_ttl_frames = max(1, int(round(float(cfg.get('carry_approach_ttl_sec', 15.0)) * fps)))
            intact_recent_frames = max(1, int(round(float(cfg.get('carry_intact_recent_sec', 3.0)) * fps)))
            intact_thr = change_thr * float(cfg.get('carry_intact_ratio', 0.75))
            for rec in recs:
                tid = int(rec['id'])
                st = self.carry_tracks.get(tid)
                if st is None or st['entry_patch'] is None or not st['approached'] or st['anchor_xy'] is None:
                    continue
                aid_cand = st.get('anchor_aid')
                if aid_cand is not None and int(aid_cand) in self.removed_aids:
                    self._clear_carry_anchor(st)
                    continue
                anchor_frame = st.get('anchor_frame')
                if anchor_frame is not None and (frame_idx - int(anchor_frame)) > approach_ttl_frames:
                    self._clear_carry_anchor(st)
                    continue
                if aid_cand is not None:
                    unocc = self.last_unoccluded.get(int(aid_cand))
                    if unocc is not None:
                        u_frame, u_score = unocc
                        if (frame_idx - int(u_frame)) <= intact_recent_frames and float(u_score) <= intact_thr:
                            st['streak_start'] = None
                            st['checks'] = 0
                            continue
                last_tid = self.last_emit_tid.get(tid)
                if last_tid is not None and (frame_idx - last_tid) < cooldown_frames:
                    st['streak_start'] = None
                    st['checks'] = 0
                    continue
                x1, y1, x2, y2 = rec['box']
                cx, cy, bh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(float(y2 - y1), 1.0)
                dist_away = math.hypot(cx - st['anchor_xy'][0], cy - st['anchor_xy'][1]) / bh
                if dist_away < 0.4:
                    st['streak_start'] = None
                    st['checks'] = 0
                    continue
                cur_patch = _carry_patch(feats, rec['box'], sx, sy, luma_shift=luma_shift_ref)
                if cur_patch is None:
                    continue
                c_bgr, c_grad = cur_patch
                e_bgr, e_grad = st['entry_patch']
                c_score = _patch_change_score(c_bgr, c_grad, e_bgr, e_grad, cfg)
                if c_score > carry_thr:
                    if st['streak_start'] is None:
                        st['streak_start'] = frame_idx
                        st['checks'] = 1
                        st['peak_frame'] = frame_idx
                        st['peak_score'] = c_score
                    else:
                        st['checks'] += 1
                        if c_score > st['peak_score']:
                            st['peak_score'] = c_score
                            st['peak_frame'] = frame_idx
                    if (frame_idx - st['streak_start']) >= carry_sustain_frames and (st['checks'] >= 2 or carry_sustain_frames <= 1):
                        aid = st['anchor_aid'] if st['anchor_aid'] is not None else -1
                        events.append(dict(
                            track_id=int(tid),
                            artifact_id=int(aid),
                            start_frame=int(st['streak_start']),
                            end_frame=int(frame_idx),
                            peak_frame=int(st['peak_frame']),
                            min_norm_dist=st['min_nd'],
                            score=round(float(st['peak_score']), 4),
                            carry=True,
                        ))
                        self.last_emit_tid[tid] = frame_idx
                        st['streak_start'] = None
                        st['checks'] = 0
                else:
                    st['streak_start'] = None
                    st['checks'] = 0

        return events


class OnlineInteraction:
    """Pairing + state machine + gom event + lập đoạn VLM, gọi step() mỗi frame."""

    def __init__(self, ctx):
        self.ctx, self.fps = ctx, ctx.fps
        self.pair_states, self.open_ev, self.hist = {}, {}, OrderedDict()
        self.events, self.pending, self.tasks = [], [], []
        self.merge_gap = max(1, math.ceil(CFG['event_merge_gap_seconds'] * self.fps))
        self.hist_max = int(RT['ring_seconds'] * self.fps) + 10
        self.dist_maps, self.pedestal_foot, self.pedestal_ids = {}, {}, set()
        self.work_width = (getattr(ctx, 'd', None) or {}).get('W', CFG.get('width', 960))
        self.gate_rejects = Counter()                  # (track_id, reason) -> count
        self.scene_gate_rejects = defaultdict(Counter) # scene_id -> Counter(reason -> count)
        self._rejects_scene_track = Counter()          # (scene_id, track_id, reason) -> count
        self.ambiguous_resolved = 0
        self.track_stats = {}                          # track_id -> stats dict
        self.pose_smoother = PoseSmoother()
        self._near_streaks = {}
        self._frame_near_cands = {}
        self._flush_counts = Counter()
        self.missing_detector = MissingArtifactDetector(fps=self.fps)
        self._state_lock = threading.Lock()
        self._all_masks = {}
        self._all_dist_maps = {}
        self.active_aids = set()
        self.removed_aids = set()
        self._pending_missing_aids = {}
        self._track_suppressed_aid = {}
        self._track_stealing_aids = defaultdict(set)
        self._track_contact_aids = {}
        self._removed_at_frame = {}

    def _scene_id(self, frame_idx=None):
        if frame_idx is not None and hasattr(self.ctx, 'scene_index'):
            return int(self.ctx.scene_index(frame_idx))
        return int(getattr(self.ctx, 'cur_scene', 0))

    def _reject(self, frame_idx, tid, reason):
        tid = int(tid)
        sc = self._scene_id(frame_idx)
        self.gate_rejects[(tid, reason)] += 1
        self.scene_gate_rejects[sc][reason] += 1
        self._rejects_scene_track[(sc, tid, reason)] += 1

    def set_artifacts(self, artifacts, masks, ref_idx=0, scene_start=0, ref_frame=None):
        with self._state_lock:
            self._all_masks = {int(aid): np.asarray(mk, dtype=bool).copy() for aid, mk in masks.items()}
            self._all_dist_maps = {aid: cv2.distanceTransform((1 - mk).astype(np.uint8), cv2.DIST_L2, 5)
                                   for aid, mk in self._all_masks.items()}
            self.dist_maps = dict(self._all_dist_maps)
            self.active_aids = set(self._all_masks.keys())
            self.removed_aids = set()
            self._removed_at_frame = {}
        self.pedestal_ids = {a['id'] for a in artifacts if a.get('pedestal')}
        self.pedestal_foot = {a['id']: a['box'][3] for a in artifacts if a.get('pedestal') and a.get('box') is not None}
        self.missing_detector.reset_scene(artifacts, masks, ref_idx=ref_idx, scene_start=scene_start, ref_frame=ref_frame)

    def deactivate_artifact(self, aid, force_flush_others=False, exclude_tid=None):
        aid = int(aid)
        if force_flush_others:
            cur_frame = max(0, int(getattr(self.ctx, 'last_frame', 0) or 0))
            fps = max(float(self.fps or 25.0), 1e-3)
            lookback = max(1, int(round(10.0 * fps)))
            excl = int(exclude_tid) if exclude_tid is not None else None
            with self._state_lock:
                open_pairs = [p for p in self.open_ev if p[1] == aid and (excl is None or p[0] != excl)]
                to_force_close = [self.open_ev.pop(p) for p in open_pairs]
                known_tids = {
                    int(t['tid']) for t in self.tasks
                    if aid in (t.get('artifact_ids') or ()) and (cur_frame - int(t.get('end', 0))) <= lookback
                } | {
                    int(g['tid']) for g in self.pending
                    if aid in (g.get('artifact_ids') or ())
                }
                all_dm = dict(self._all_dist_maps)
            for e in to_force_close:
                self._close(e, force=True)
            forced_tids = {int(e['track_id']) for e in to_force_close}
            near_hits = self.missing_detector._find_near_persons(
                aid, max(0, cur_frame - 15), cur_frame, [], all_dm, _missing_detect_cfg(), fps,
            )
            max_win_frames = max(1, int(EXPORT['max_window_sec'] * fps))
            pre_frames = int(EXPORT['pre_sec'] * fps)
            art_by_id = getattr(self.ctx, 'artifact_by_id', None) or {}
            for other_tid, min_nd in near_hits:
                other_tid = int(other_tid)
                if (excl is not None and other_tid == excl) or other_tid in known_tids or other_tid in forced_tids:
                    continue
                s_f = max(0, cur_frame - 15)
                e = dict(
                    eid=len(self.events),
                    track_id=other_tid,
                    artifact_id=aid,
                    hand='suspect_missing',
                    event_type='suspect_missing',
                    missing=True,
                    carry=False,
                    start_frame=s_f,
                    end_frame=cur_frame,
                    contact_frames=[cur_frame],
                    min_norm_dist=round(float(min_nd), 4) if min_nd is not None else None,
                    peak=cur_frame,
                    missing_score=None,
                    group=None,
                )
                self.events.append(e)
                g = self._new_group(e)
                g['artifact_ids'] = [aid] if (aid >= 0 and (not art_by_id or aid in art_by_id)) else []
                g['missing'] = True
                g['event_type'] = 'suspect_missing'
                ws = max(0, s_f - pre_frames, cur_frame - max_win_frames + 1)
                g['window'] = [ws, cur_frame]
                self.pending.append(g)
            to_submit = [g for g in self.pending if aid in (g.get('artifact_ids') or ()) and (excl is None or int(g['tid']) != excl)]
            for g in to_submit:
                self.pending.remove(g)
                g['window'][1] = min(g['window'][1], cur_frame) if cur_frame > 0 else g['window'][1]
                self._submit(g)

        with self._state_lock:
            if aid not in self.active_aids and aid in self.removed_aids:
                return False
            self.active_aids.discard(aid)
            self.removed_aids.add(aid)
            self._removed_at_frame[aid] = max(0, int(getattr(self.ctx, 'last_frame', 0) or 0))
            self.dist_maps.pop(aid, None)
            active_copy = set(self.active_aids)
            rem_open = [self.open_ev.pop(p) for p in [p for p in self.open_ev if p[1] == aid]]
            for pair in [p for p in self.pair_states if p[1] == aid]:
                self.pair_states.pop(pair, None)
        for e in rem_open:
            self._close(e)
        if hasattr(self.ctx, 'update_scene_masks'):
            self.ctx.update_scene_masks(getattr(self.ctx, 'cur_scene', 0), active_copy)
        return True

    def reactivate_artifact(self, aid):
        aid = int(aid)
        with self._state_lock:
            if aid not in self._all_dist_maps or aid in self.active_aids:
                return False
            self.active_aids.add(aid)
            self.removed_aids.discard(aid)
            self._removed_at_frame.pop(aid, None)
            self.dist_maps[aid] = self._all_dist_maps[aid]
            active_copy = set(self.active_aids)
        if hasattr(self.ctx, 'update_scene_masks'):
            self.ctx.update_scene_masks(getattr(self.ctx, 'cur_scene', 0), active_copy)
        return True

    def _revoke_restored_stealing(self, aid, frame_idx):
        """Hạ cảnh báo stealing từ suspect_missing/suspect_carry về NORMAL nếu mask khôi phục nguyên vẹn trong <= 5s."""
        aid = int(aid)
        fps = max(float(self.fps or 25.0), 1e-3)
        max_restore_frames = int(round(float(_missing_detect_cfg().get('fast_restore_revoke_sec', 5.0)) * fps))
        vlm_results = getattr(getattr(self.ctx, 'vlm', None), 'results', None)
        board = getattr(self.ctx, 'board', None)
        to_revoke = []
        with self._state_lock:
            removed_f = self._removed_at_frame.pop(aid, None)
            if removed_f is None or (int(frame_idx) - int(removed_f)) > max_restore_frames:
                return 0
            contact_anomaly_tids = {
                int(t['tid'])
                for t in self.tasks
                if not t.get('missing')
                and t.get('vlm_decision') == 'ANOMALY'
                and aid in [int(a) for a in (t.get('artifact_ids') or ()) if int(a) >= 0]
            }
            for g in self.tasks:
                aids = [int(a) for a in (g.get('artifact_ids') or ()) if int(a) >= 0]
                if aid not in aids or not g.get('missing'):
                    continue
                if not (g.get('vlm_decision') == 'ANOMALY' and g.get('vlm_behavior') == 'stealing'):
                    continue
                tid = int(g['tid'])
                if tid in contact_anomaly_tids:
                    continue
                g['revoked_normal'] = True
                g['vlm_decision'] = 'NORMAL'
                g['vlm_behavior'] = 'normal'
                g.pop('promoted_behavior', None)
                if isinstance(vlm_results, dict) and g.get('task_id') in vlm_results:
                    r = vlm_results[g['task_id']]
                    r['label'] = 'normal'
                    r['decision'] = 'NORMAL'
                    r['revoked_by_mask_restore'] = True
                    if isinstance(r.get('parsed'), dict):
                        r['parsed']['label'] = 'normal'
                        r['parsed']['is_anomaly'] = False
                        ev = str(r['parsed'].get('evidence') or '').strip()
                        note = '[Revoked: exhibit mask restored intact]'
                        if note not in ev:
                            r['parsed']['evidence'] = f'{ev} {note}'.strip()
                self._track_stealing_aids[tid].discard(aid)
                if self._track_suppressed_aid.get(tid, (None,))[0] == aid:
                    self._track_suppressed_aid.pop(tid, None)
                to_revoke.append((tid, g.get('name'), aid))
        if board is not None and hasattr(board, 'revoke'):
            for tid, seg_name, a_id in to_revoke:
                board.revoke(tid=tid, segment=seg_name, artifact_id=a_id)
        return len(to_revoke)

    def _promote_existing_to_stealing(self, aid, frame_idx):
        aid = int(aid)
        lookback = max(1, int(round(15.0 * max(float(self.fps or 25.0), 1e-3))))
        vlm_results = getattr(getattr(self.ctx, 'vlm', None), 'results', None)
        board = getattr(self.ctx, 'board', None)
        to_board = []
        with self._state_lock:
            for g in self.tasks:
                aids = [int(a) for a in (g.get('artifact_ids') or []) if int(a) >= 0]
                tid = int(g['tid'])
                last_contact = self._track_contact_aids.get((tid, aid), -10**9)
                if aid not in aids or (
                    (frame_idx - int(g.get('end', 0))) > lookback
                    and (frame_idx - last_contact) > lookback
                ):
                    continue
                if g.get('vlm_decision') == 'ANOMALY' and g.get('vlm_behavior') in ('touching', 'holding'):
                    g['promoted_behavior'] = 'stealing'
                    g['vlm_behavior'] = 'stealing'
                    self._track_stealing_aids[tid].add(aid)
                    if isinstance(vlm_results, dict) and g.get('task_id') in vlm_results:
                        r = vlm_results[g['task_id']]
                        r['label'] = 'stealing'
                        r['promoted_to_stealing'] = True
                        if isinstance(r.get('parsed'), dict):
                            r['parsed']['label'] = 'stealing'
                    to_board.append((tid, g.get('vlm_conf'), g.get('name'), aids))
        if board is not None:
            shown_from = max(int(getattr(self.ctx, 'last_frame', frame_idx)), 0)
            for tid, conf, seg_name, aids in to_board:
                board.add(dict(tid=tid, behavior='stealing', conf=conf, segment=seg_name,
                               shown_from=shown_from, t_alarm=time.perf_counter(), artifact_ids=aids))

    def on_vlm_decision(self, task, rec, decision, behavior):
        tid = int(task['tid'])
        aids = [int(a) for a in (task.get('artifact_ids') or []) if int(a) >= 0]
        deact_aid = None
        promote_aid = None
        reject_aid = None
        confirmed_missing_aid = None
        is_missing = bool(task.get('missing'))
        with self._state_lock:
            g = next((t for t in self.tasks if t.get('task_id') == task.get('task_id')), None)
            is_carry = bool(
                task.get('carry')
                or (g is not None and (g.get('carry') or (g.get('_main') or {}).get('carry')))
            )
            if not (is_missing and behavior == 'stealing') and decision == 'ANOMALY' and _reason_negates_target(rec):
                decision = 'NORMAL'
                behavior = 'normal'
                rec['label'] = 'normal'
                rec['negated_reason_downgrade'] = True
                if isinstance(rec.get('parsed'), dict):
                    rec['parsed']['label'] = 'normal'
            if is_missing and decision == 'ANOMALY' and behavior == 'touching' and len(aids) == 1:
                aid = aids[0]
                other_stealing = any(
                    ot != tid and aid in sa
                    for ot, sa in self._track_stealing_aids.items()
                )
                has_self_contact = (tid, aid) in self._track_contact_aids
                has_other_contact = any(
                    t_id == tid and a_id != aid
                    for t_id, a_id in self._track_contact_aids
                )
                if other_stealing and not has_self_contact and has_other_contact:
                    decision = 'NORMAL'
                    behavior = 'normal'
                    rec['label'] = 'normal'
                    if isinstance(rec.get('parsed'), dict):
                        rec['parsed']['label'] = 'normal'
            if is_missing and not is_carry and decision == 'ANOMALY' and behavior == 'stealing' and len(aids) == 1:
                aid = aids[0]
                cur_f = max(
                    0,
                    int(getattr(self.ctx, 'last_frame', 0) or 0),
                    int((g or {}).get('end', 0) or 0),
                )
                lookback = max(1, int(round(15.0 * max(float(self.fps or 25.0), 1e-3))))
                min_ev_frames = effective_event_min_frames()
                open_e = self.open_ev.get((tid, aid))
                has_open_valid = (
                    open_e is not None
                    and (int(open_e.get('end_frame', 0)) - int(open_e.get('start_frame', 0)) + 1) >= min_ev_frames
                    and (cur_f - int(open_e.get('end_frame', 0))) <= lookback
                )
                has_self_contact = (
                    has_open_valid
                    or any(
                        int(e.get('track_id', -1)) == tid
                        and int(e.get('artifact_id', -1)) == aid
                        and not e.get('missing')
                        and not e.get('carry')
                        and e.get('hand') not in ('suspect_missing', 'suspect_carry')
                        and (cur_f - int(e.get('end_frame', 0))) <= lookback
                        for e in self.events
                    )
                    or any(
                        t is not g
                        and int(t.get('tid', -1)) == tid
                        and aid in (t.get('artifact_ids') or ())
                        and not t.get('missing')
                        and not t.get('carry')
                        and (cur_f - int(t.get('end', 0))) <= lookback
                        for t in self.tasks
                    )
                )
                has_self_prior_anomaly = any(
                    t is not g
                    and int(t.get('tid', -1)) == tid
                    and aid in (t.get('artifact_ids') or ())
                    and t.get('vlm_decision') == 'ANOMALY'
                    and (
                        t.get('vlm_behavior') == 'stealing'
                        or (cur_f - int(t.get('end', 0))) <= lookback
                        or (cur_f - self._track_contact_aids.get((tid, aid), -10**9)) <= lookback
                    )
                    for t in self.tasks
                )
                if not has_self_contact and not has_self_prior_anomaly:
                    other_has_anomaly = any(
                        ot != tid and aid in sa
                        for ot, sa in self._track_stealing_aids.items()
                    ) or any(
                        t is not g
                        and int(t.get('tid', -1)) != tid
                        and aid in (t.get('artifact_ids') or ())
                        and t.get('vlm_decision') == 'ANOMALY'
                        and t.get('vlm_behavior') in ('touching', 'holding', 'stealing')
                        and (
                            (cur_f - int(t.get('end', 0))) <= lookback
                            or (cur_f - self._track_contact_aids.get((int(t.get('tid', -1)), aid), -10**9)) <= lookback
                        )
                        for t in self.tasks
                    )
                    if other_has_anomaly:
                        confirmed_missing_aid = aid
                        decision = 'NORMAL'
                        behavior = 'normal'
                        rec['label'] = 'normal'
                        rec['bystander_missing_downgrade'] = True
                        if isinstance(rec.get('parsed'), dict):
                            rec['parsed']['label'] = 'normal'
            if not is_missing and decision == 'ANOMALY' and behavior == 'stealing' and len(aids) == 1:
                aid = aids[0]
                md = self.missing_detector
                wall_changed = (
                    aid in self.removed_aids
                    or aid in md.removed_aids
                    or aid in md.streaks
                )
                if not wall_changed and aid in md.art_refs:
                    check_fi = None
                    if g is not None:
                        samples = g.get('samples') or ()
                        if samples:
                            check_fi = int(samples[-1])
                        elif g.get('window'):
                            check_fi = int(g['window'][1])
                    if check_fi is None:
                        check_fi = int(getattr(self.ctx, 'last_frame', 0) or 0)
                    store = getattr(self.ctx, 'store', None)
                    check_img = store.get(check_fi) if store is not None else None
                    check_recs = (getattr(self.ctx, 'tracks', None) or {}).get(check_fi) or []
                    status, _ = md.check_artifact_intact(aid, check_img, check_recs)
                    if status == 'occluded' and aid in md.last_unoccluded:
                        last_f, last_s = md.last_unoccluded[aid]
                        fps_v = max(float(self.fps or 25.0), 1e-3)
                        if abs(check_fi - last_f) <= int(round(1.5 * fps_v)):
                            thr = float(_missing_detect_cfg().get('change_thr', 0.35))
                            status = 'intact' if last_s < thr * 0.75 else 'changed'
                    if status == 'intact':
                        behavior = 'touching'
                        rec['label'] = 'touching'
                        rec['stealing_downgraded'] = 'artifact_intact'
                        if isinstance(rec.get('parsed'), dict):
                            rec['parsed']['label'] = 'touching'
                    elif status == 'occluded':
                        behavior = 'holding'
                        rec['label'] = 'holding'
                        rec['stealing_downgraded'] = 'artifact_occluded'
                        if isinstance(rec.get('parsed'), dict):
                            rec['parsed']['label'] = 'holding'
            if decision == 'ANOMALY' and behavior in ('touching', 'holding') and any(a in self.removed_aids for a in aids):
                behavior = 'stealing'
                rec['label'] = 'stealing'
                rec['promoted_to_stealing'] = True
                if isinstance(rec.get('parsed'), dict):
                    rec['parsed']['label'] = 'stealing'
                if g is not None:
                    g['promoted_behavior'] = 'stealing'
            if g is not None:
                g['vlm_decision'] = decision
                g['vlm_behavior'] = behavior
                g['vlm_conf'] = (rec.get('parsed') or {}).get('confidence')
            if is_missing and len(aids) == 1:
                aid = aids[0]
                pend = self._pending_missing_aids.get(aid)
                if pend is not None:
                    pend.discard(task.get('task_id'))
                    if (decision == 'ANOMALY' and behavior == 'stealing') or confirmed_missing_aid == aid:
                        self._pending_missing_aids.pop(aid, None)
                        promote_aid = aid
                    elif not pend:
                        self._pending_missing_aids.pop(aid, None)
                        reject_aid = aid
            if decision == 'ANOMALY' and behavior == 'stealing':
                for a in aids:
                    self._track_stealing_aids[tid].add(a)
                if len(aids) == 1 and aids[0] in self.active_aids:
                    deact_aid = aids[0]
            elif confirmed_missing_aid is not None and confirmed_missing_aid in self.active_aids:
                deact_aid = confirmed_missing_aid
                promote_aid = confirmed_missing_aid
            if decision == 'ANOMALY' and len(aids) == 1:
                ref_f = int((g or {}).get('end', getattr(self.ctx, 'last_frame', 0) or 0))
                self._track_suppressed_aid[tid] = (aids[0], ref_f)
        if deact_aid is not None:
            self.missing_detector.mark_removed(deact_aid)
            self.deactivate_artifact(deact_aid, force_flush_others=True, exclude_tid=tid)
            if promote_aid is not None:
                self._promote_existing_to_stealing(
                    promote_aid, frame_idx=max(0, int(getattr(self.ctx, 'last_frame', 0) or 0))
                )
        elif reject_aid is not None:
            rej_cnt = self.missing_detector.record_vlm_reject(reject_aid)
            fallback_cycles = int(_missing_detect_cfg().get('vlm_reject_fallback_cycles', 2))
            if fallback_cycles > 0 and rej_cnt >= fallback_cycles:
                self.missing_detector.mark_removed(reject_aid)
                self.deactivate_artifact(reject_aid, force_flush_others=False)
            else:
                self.reactivate_artifact(reject_aid)
        return decision, behavior

    def frame_states(self, i, recs):
        self.pose_smoother.update(recs, frame_idx=i, fps=self.fps)
        out = []
        near_cands = defaultdict(list)
        sc = self._scene_id(i)
        for rec in recs:
            tid = int(rec['id'])
            ts = self.track_stats.setdefault(
                tid, dict(scene_id=sc, frames_seen=0, near_frames=0, contact_frames=0, min_norm_dist=None)
            )
            ts['frames_seen'] += 1
            if not self.dist_maps:
                self._reject(i, tid, 'no_artifacts')
                continue
            if rec.get('kp') is None:
                self._reject(i, tid, 'no_pose')
                continue
            box_h = rec['box'][3] - rec['box'][1]
            cx_person = 0.5 * (rec['box'][0] + rec['box'][2])
            bw_person = max(rec['box'][2] - rec['box'][0], 1e-3)
            hand_entries = []
            for hand in WRIST_IDX:
                anchor, src = hand_anchor_point(rec, hand)
                if anchor is None:
                    self._reject(i, tid, 'no_hand_anchor')
                    continue
                all_dists = []
                for aid, dm in self.dist_maps.items():
                    nd = norm_distance(anchor, dm, box_h)
                    if nd is not None:
                        all_dists.append((nd, aid))
                if all_dists:
                    min_nd = min(nd for nd, _ in all_dists)
                    if ts['min_norm_dist'] is None or min_nd < ts['min_norm_dist']:
                        ts['min_norm_dist'] = round(float(min_nd), 4)
                cands = sorted((nd, aid) for nd, aid in all_dists if nd <= CFG['pairing_max_norm_dist'])
                if not cands:
                    self._reject(i, tid, 'no_artifact_in_range')
                    continue
                d0, aid0 = cands[0]
                ambiguous_thr = float(CFG.get('ambiguous_diff_thr', 0.15))
                ambiguous = len(cands) > 1 and (cands[1][0] - d0) < ambiguous_thr
                ps = self.pair_states.setdefault((rec['id'], aid0, hand), PairState())
                is_ped = aid0 in self.pedestal_ids
                contact_thr = effective_contact_thr(is_pedestal=is_ped)
                gate = contact_gate(rec, hand, anchor, aid0, self.pedestal_foot, work_width=self.work_width)
                state, _, _ = ps.update(d0, i, self.fps, contact_allowed=gate is None, is_pedestal=is_ped)
                if gate and d0 <= contact_thr:
                    state = gate.upper()
                    self._reject(i, tid, gate)
                elif ambiguous and state in ('NEAR', 'CONTACT_LIKE'):
                    if str(CFG.get('ambiguous_policy', 'nearest')).lower() == 'reject':
                        state = 'AMBIGUOUS'
                        self._reject(i, tid, 'ambiguous')
                    else:
                        self.ambiguous_resolved += 1
                w_idx = WRIST_IDX[hand]
                w_conf = float(rec['kc'][w_idx]) if rec.get('kc') is not None and w_idx < len(rec['kc']) else 0.0
                hand_entries.append(dict(
                    track_id=rec['id'], artifact_id=aid0, hand=hand, norm_dist=d0, state=state,
                    anchor_source=src, anchor_xy=(float(anchor[0]), float(anchor[1])),
                    gate=gate, w_conf=w_conf,
                ))
            if len(hand_entries) == 2:
                h0, h1 = hand_entries[0], hand_entries[1]
                if (h0['state'] == 'CONTACT_LIKE' and h1['state'] == 'CONTACT_LIKE'
                        and h0['artifact_id'] != h1['artifact_id']):
                    for pri, sec in ((h0, h1), (h1, h0)):
                        sec_in_center = abs(sec['anchor_xy'][0] - cx_person) <= 0.25 * bw_person
                        if (pri['norm_dist'] + 0.08 < sec['norm_dist']) or (
                            pri['w_conf'] > sec['w_conf'] + 0.15 and sec_in_center
                        ):
                            sec['state'] = 'NEAR'
                            break
            saw_near = False
            saw_contact = False
            for he in hand_entries:
                if he['norm_dist'] <= CFG['state_near_thr']:
                    saw_near = True
                if he['state'] == 'CONTACT_LIKE':
                    saw_contact = True
                if (he['state'] in ('NEAR', 'CONTACT_LIKE')
                        and he['gate'] not in ('too_small', 'depth_mismatch')):
                    near_cands[tid].append((he['norm_dist'], he['artifact_id'], he['hand'], he['state']))
                out.append({k: he[k] for k in ('track_id', 'artifact_id', 'hand', 'norm_dist', 'state', 'anchor_source', 'anchor_xy')})
            if saw_near:
                ts['near_frames'] += 1
            if saw_contact:
                ts['contact_frames'] += 1
        self._frame_near_cands = near_cands
        return out

    def step(self, i, recs, work=None):
        fs = self.frame_states(i, recs)
        self.hist[i] = fs
        while len(self.hist) > self.hist_max:
            self.hist.popitem(last=False)
        self._update_events(i, fs)
        self._update_periodic_vlm(i)
        self._update_missing_detect(i, recs, work=work)
        self._emit_ready(i)
        return fs

    def _has_contact_event_for_track(self, tid, start_frame, end_frame):
        if any(p[0] == tid for p in self.open_ev):
            return True
        for e in self.events:
            if e.get('periodic') or e.get('missing') or e.get('track_id') != tid:
                continue
            if e['end_frame'] >= start_frame - self.merge_gap and e['start_frame'] <= end_frame:
                return True
        return False

    def _update_missing_detect(self, i, recs, work=None):
        """Đường dự phòng stealing: hiện vật biến mất khỏi mask hoặc người mang vật đi -> tạo event suspect_missing gửi VLM."""
        hits = self.missing_detector.step(i, recs, work=work, dist_maps=self.dist_maps)
        newly_removed, newly_restored = self.missing_detector.consume_mask_updates()
        for aid in newly_restored:
            self._pending_missing_aids.pop(int(aid), None)
            self._revoke_restored_stealing(aid, i)
            self.reactivate_artifact(aid)
        fps = max(float(self.fps or 25.0), 1e-3)
        lookback = max(1, int(round(15.0 * fps)))
        hits_by_aid = defaultdict(list)
        for h in hits or ():
            if not h.get('carry') and int(h['artifact_id']) >= 0:
                hits_by_aid[int(h['artifact_id'])].append(h)
        filtered_hits = []
        for h in hits or ():
            tid = int(h['track_id'])
            aid = int(h['artifact_id'])
            if not h.get('carry') and aid >= 0:
                aid_hits = hits_by_aid[aid]
                has_real_suspect = any(
                    aid in sa for sa in self._track_stealing_aids.values()
                ) or any(
                    (i - self._track_contact_aids.get((int(ah['track_id']), aid), -10**9)) <= lookback
                    or (ah.get('min_norm_dist') is not None and float(ah['min_norm_dist']) <= 0.35)
                    for ah in aid_hits
                )
                self_recent_aid = (i - self._track_contact_aids.get((tid, aid), -10**9)) <= lookback
                self_far = (h.get('min_norm_dist') is None or float(h['min_norm_dist']) > 0.35)
                self_other_aid = any(
                    t_id == tid and a_id != aid and (i - lf) <= lookback
                    for (t_id, a_id), lf in self._track_contact_aids.items()
                )
                if has_real_suspect and not self_recent_aid and self_far and self_other_aid:
                    continue
            filtered_hits.append(h)

        vlm_is_null = bool(getattr(getattr(self.ctx, 'vlm', None), 'is_null', False))
        emitted_aids = {
            int(h['artifact_id']) for h in filtered_hits
            if not h.get('carry') and int(h['artifact_id']) >= 0
        }
        for aid in newly_removed:
            aid_int = int(aid)
            if vlm_is_null or aid_int not in emitted_aids:
                self.deactivate_artifact(aid_int)
                self._promote_existing_to_stealing(aid_int, frame_idx=i)
            else:
                self._pending_missing_aids.setdefault(aid_int, set())
        if not filtered_hits:
            return
        max_win_frames = max(1, int(EXPORT['max_window_sec'] * fps))
        pre_frames = int(EXPORT['pre_sec'] * fps)
        art_by_id = getattr(self.ctx, 'artifact_by_id', None) or {}
        for h in filtered_hits:
            tid = int(h['track_id'])
            aid = int(h['artifact_id'])
            e = dict(
                eid=len(self.events),
                track_id=tid,
                artifact_id=aid,
                hand='suspect_carry' if h.get('carry') else 'suspect_missing',
                event_type='suspect_missing',
                missing=True,
                carry=bool(h.get('carry')),
                start_frame=int(h['start_frame']),
                end_frame=int(h['end_frame']),
                contact_frames=[int(h['peak_frame'])],
                min_norm_dist=round(float(h['min_norm_dist']), 4) if h.get('min_norm_dist') is not None else None,
                peak=int(h['peak_frame']),
                missing_score=h.get('score'),
                group=None,
            )
            self.events.append(e)
            g = self._new_group(e)
            if aid >= 0 and (not art_by_id or aid in art_by_id):
                g['artifact_ids'] = [aid]
            else:
                g['artifact_ids'] = []
            g['missing'] = True
            g['carry'] = bool(h.get('carry'))
            g['event_type'] = 'suspect_missing'
            ws = max(0, e['start_frame'] - pre_frames, i - max_win_frames + 1)
            g['window'] = [ws, i]
            self.pending.append(g)

    def _flush_near_streak(self, tid, st, pcfg):
        """Gửi 1 đoạn VLM cuối cho chuỗi NEAR khi track mất > max_gap hoặc hết video."""
        if not pcfg.get('enabled', False) or not pcfg.get('flush_on_end', True):
            return False
        if not st.get('active', False) or st.get('start_frame') is None:
            return False
        fps = max(float(self.fps or 25.0), 1e-3)
        flush_min_frames = max(1, math.ceil(float(pcfg.get('flush_min_sec', 1.0)) * fps))
        if st.get('near_count', 0) < flush_min_frames:
            return False
        max_flushes = max(0, int(pcfg.get('flush_max_per_track', 2)))
        if self._flush_counts[tid] >= max_flushes:
            return False
        if self._has_contact_event_for_track(tid, st['start_frame'], st['last_frame']):
            return False
        max_tasks = CFG.get('max_tasks_per_video')
        if max_tasks is not None and int(max_tasks) > 0 and len(self.tasks) + len(self.pending) >= int(max_tasks):
            return False

        e = dict(
            eid=len(self.events),
            track_id=tid,
            artifact_id=st['aid'],
            hand='+'.join(sorted(st['hands'])),
            start_frame=st['start_frame'],
            end_frame=st['last_frame'],
            contact_frames=[st['peak']],
            min_norm_dist=round(float(st['min_norm_dist']), 4),
            peak=st['peak'],
            periodic=True,
            flush=True,
            group=None,
        )
        self.events.append(e)
        g = self._new_group(e)
        g['artifact_ids'] = [st['aid']]
        g['periodic'] = True
        g['flush'] = True
        self._set_window(g)
        self.pending.append(g)

        self._flush_counts[tid] += 1
        st['active'] = False
        st['last_emit'] = st['last_frame']
        st['start_frame'] = None
        st['near_count'] = 0
        st['min_norm_dist'] = 9.9
        st['aids'] = set()
        st['hands'] = set()
        return True

    def _update_periodic_vlm(self, i):
        """Đường dự phòng: người ở trong vùng NEAR liên tục >= min_near_sec mà chưa có event -> gửi VLM."""
        pcfg = _periodic_vlm_cfg()
        if not pcfg.get('enabled', False):
            return
        fps = max(float(self.fps or 25.0), 1e-3)
        min_frames = max(1, math.ceil(float(pcfg.get('min_near_sec', 1.0)) * fps))
        cooldown_frames = max(1, math.ceil(float(pcfg.get('cooldown_sec', 3.0)) * fps))
        max_gap = max(0, int(pcfg.get('max_near_gap_frames', 5)))

        for tid, st in list(self._near_streaks.items()):
            if tid not in self._frame_near_cands and i - st['last_frame'] > max_gap:
                if st.get('active', False):
                    self._flush_near_streak(tid, st, pcfg)
                st['active'] = False

        for tid, cands in self._frame_near_cands.items():
            d0, aid0, hand, _ = min(cands, key=lambda x: x[0])
            st = self._near_streaks.get(tid)
            if st is None or not st.get('active', False) or i - st['last_frame'] > max_gap + 1:
                last_emit = st.get('last_emit') if st else None
                st = self._near_streaks[tid] = dict(
                    active=True,
                    start_frame=i,
                    last_frame=i,
                    near_count=1,
                    min_norm_dist=d0,
                    peak=i,
                    aid=aid0,
                    aids={aid0},
                    hands={hand},
                    last_emit=last_emit,
                )
            else:
                if st['start_frame'] is None:
                    st['start_frame'] = i
                st['last_frame'] = i
                st['near_count'] += 1
                st['aids'].add(aid0)
                st['hands'].add(hand)
                if d0 < st['min_norm_dist']:
                    st['min_norm_dist'] = d0
                    st['peak'] = i
                    st['aid'] = aid0

            if self._has_contact_event_for_track(tid, st['start_frame'], i):
                st['active'] = False
                continue

            if st['near_count'] < min_frames:
                continue
            if st['last_emit'] is not None and (i - st['last_emit']) < cooldown_frames:
                continue

            e = dict(
                eid=len(self.events),
                track_id=tid,
                artifact_id=st['aid'],
                hand='+'.join(sorted(st['hands'])),
                start_frame=st['start_frame'],
                end_frame=i,
                contact_frames=[st['peak']],
                min_norm_dist=round(float(st['min_norm_dist']), 4),
                peak=st['peak'],
                periodic=True,
                group=None,
            )
            self.events.append(e)
            g = self._new_group(e)
            g['artifact_ids'] = [st['aid']]
            g['periodic'] = True
            max_win_frames = max(1, int(EXPORT['max_window_sec'] * fps))
            ws = max(0, st['start_frame'] - int(EXPORT['pre_sec'] * fps), i - max_win_frames + 1)
            g['window'] = [ws, i]
            self.pending.append(g)

            st['last_emit'] = i
            st['start_frame'] = None
            st['near_count'] = 0
            st['min_norm_dist'] = 9.9
            st['peak'] = i
            st['aids'] = set()
            st['hands'] = set()

    def _update_events(self, i, fs):
        per_pair = defaultdict(list)
        for s in fs:
            if s['state'] == 'CONTACT_LIKE':
                per_pair[(s['track_id'], s['artifact_id'])].append(s)
        for pair, ss in per_pair.items():
            self._track_contact_aids[(int(pair[0]), int(pair[1]))] = max(
                self._track_contact_aids.get((int(pair[0]), int(pair[1])), -1), int(i)
            )
            e = self.open_ev.get(pair)
            if e is None:
                start = i    # CONTACT_LIKE bật sau state_hold_seconds -> lùi về chuỗi NEAR liền trước
                while (start - 1) in self.hist and any((s['track_id'], s['artifact_id']) == pair and s['state'] == 'NEAR'
                                                       for s in self.hist[start - 1]):
                    start -= 1
                e = self.open_ev[pair] = dict(track_id=pair[0], artifact_id=pair[1], start_frame=start, end_frame=i,
                                              contact_frames=[], _hands=set(), min_norm_dist=9.9, peak=i, group=None)
            e['end_frame'] = i
            e['contact_frames'].append(i)
            e['_hands'].update(s['hand'] for s in ss)
            dmin = min(s['norm_dist'] for s in ss)
            if dmin < e['min_norm_dist']:
                e['min_norm_dist'], e['peak'] = round(dmin, 4), i
            early = RT.get('vlm_early_sec')
            if early and e['group'] is None and (i - e['contact_frames'][0]) >= early * self.fps:
                g = self._new_group(e)
                g['window'] = [max(0, e['start_frame'] - int(EXPORT['pre_sec'] * self.fps)), i]
                g['early'] = True
                self._submit(g)
        for pair in list(self.open_ev):
            if i - self.open_ev[pair]['end_frame'] > self.merge_gap:
                self._close(self.open_ev.pop(pair))

    def _close(self, e, force=False):
        e['hand'] = '+'.join(sorted(e.pop('_hands')))
        self._track_contact_aids[(int(e['track_id']), int(e['artifact_id']))] = max(
            self._track_contact_aids.get((int(e['track_id']), int(e['artifact_id'])), -1),
            int(e['end_frame']),
        )
        if not force and e['group'] is None and e['end_frame'] - e['start_frame'] + 1 < effective_event_min_frames():
            self._reject(e['start_frame'], e['track_id'], 'event_too_short')
            return
        e['eid'] = len(self.events)
        self.events.append(e)
        if e['group'] is not None:
            g0 = e['group']
            if g0.get('early') and g0.get('vlm_decision') != 'ANOMALY':
                fps_v = max(float(self.fps or 25.0), 1e-3)
                tail_start = int(g0['end'])
                tail_frames = int(e['end_frame']) - tail_start
                min_tail = max(6, int(round(0.7 * fps_v)))
                if tail_frames >= min_tail:
                    tail_c = [f for f in e['contact_frames'] if f >= tail_start] or [int(e['end_frame'])]
                    tail_peak = int(e['peak']) if int(e['peak']) >= tail_start else tail_c[len(tail_c) // 2]
                    g_tail = dict(
                        tid=e['track_id'],
                        events=[e],
                        artifact_ids=[e['artifact_id']],
                        start=tail_start,
                        end=int(e['end_frame']),
                        peak=tail_peak,
                        _main=e,
                        early=False,
                        _early_parent=g0,
                    )
                    self._set_window(g_tail)
                    g_tail['window'][0] = max(0, tail_start - int(round(0.5 * fps_v)))
                    self.pending.append(g_tail)
            return
        for g in self.pending:   # chỉ gộp event cùng người và cùng 1 hiện vật
            if (g['tid'] == e['track_id'] and g['artifact_ids'] == [e['artifact_id']]
                    and (min(g['end'], e['end_frame']) - max(g['start'], e['start_frame']) >
                         0.3 * min(g['end'] - g['start'] + 1, e['end_frame'] - e['start_frame'] + 1))):
                g['events'].append(e)
                e['group'] = g
                g['start'], g['end'] = min(g['start'], e['start_frame']), max(g['end'], e['end_frame'])
                if len(e['contact_frames']) > len(g['_main']['contact_frames']):
                    g['peak'], g['_main'] = e['peak'], e
                self._set_window(g)
                return
        g = self._new_group(e)
        self._set_window(g)
        self.pending.append(g)

    def _new_group(self, e):
        g = dict(tid=e['track_id'], events=[e], artifact_ids=[e['artifact_id']], start=e['start_frame'],
                 end=e['end_frame'], peak=e['peak'], _main=e, early=False)
        e['group'] = g
        return g

    def _set_window(self, g):
        fps, n = self.fps, self.ctx.n
        ws, we = max(0, g['start'] - int(EXPORT['pre_sec'] * fps)), min(n - 1, g['end'] + int(EXPORT['post_sec'] * fps))
        if we - ws + 1 > EXPORT['max_window_sec'] * fps:
            half = int(EXPORT['max_window_sec'] * fps / 2)
            ws, we = max(0, g['peak'] - half), min(n - 1, g['peak'] + half)
        g['window'] = [ws, we]

    def _emit_ready(self, i, final=False):
        for g in [g for g in self.pending if final or i >= g['window'][1]]:
            self.pending.remove(g)
            if final:
                g['window'][1] = min(g['window'][1], i)
            self._submit(g)

    def _submit(self, g):
        parent = g.get('_early_parent')
        if parent is not None and parent.get('vlm_decision') == 'ANOMALY':
            g['vlm_status'] = 'skipped_early_already_anomaly'
            return
        tid = int(g['tid'])
        aids = [int(a) for a in (g.get('artifact_ids') or []) if int(a) >= 0]
        is_missing = bool(g.get('missing'))
        is_carry = bool(g.get('carry') or (g.get('_main') or {}).get('carry'))
        fps_v = max(float(self.fps or 25.0), 1e-3)
        suppress_cooldown = max(1, int(round(8.0 * fps_v)))
        with self._state_lock:
            sup_raw = self._track_suppressed_aid.get(tid)
            if isinstance(sup_raw, (tuple, list)):
                sup, sup_frame = int(sup_raw[0]), int(sup_raw[1])
            elif sup_raw is not None:
                sup, sup_frame = int(sup_raw), None
            else:
                sup, sup_frame = None, None
            steal_aids = self._track_stealing_aids.get(tid, set())
            if is_carry:
                suppress = bool(aids) and all(a in self.removed_aids for a in aids)
            elif is_missing:
                suppress = bool(aids) and all((a in steal_aids and a in self.removed_aids) for a in aids)
            else:
                same_sup = (sup is not None) and bool(aids) and (set(aids) == {sup})
                if same_sup:
                    in_cooldown = (sup_frame is None) or (int(g['start']) - sup_frame < suppress_cooldown)
                    perm_stolen = (sup in steal_aids) and (sup in self.removed_aids)
                    suppress = in_cooldown or perm_stolen
                else:
                    suppress = False
                if not suppress and sup is not None and aids and any(a != sup for a in aids):
                    self._track_suppressed_aid.pop(tid, None)
        if suppress:
            g['vlm_status'] = 'suppressed_same_artifact'
            self._reject(g['start'], tid, 'already_flagged_same_artifact')
            return
        k = len(self.tasks)
        ex_tag = '-'.join(map(str, g['artifact_ids'])) or 'none'
        g['name'] = f"seg_{k:03d}_id{g['tid']}_ex{ex_tag}_f{g['start']}-{g['end']}"
        self.tasks.append(g)
        max_tasks = CFG.get('max_tasks_per_video')
        if max_tasks is not None and int(max_tasks) > 0 and k >= int(max_tasks):
            g['vlm_status'] = 'skipped_max_tasks'
            self._reject(g['start'], g['tid'], 'skipped_max_tasks')
            return
        vlm_disabled = not (getattr(self.ctx, 'rt', None) or {}).get('vlm_enabled', True)
        vlm_is_null = bool(getattr(getattr(self.ctx, 'vlm', None), 'is_null', False))
        if vlm_disabled:
            g['vlm_status'] = 'skipped_vlm_disabled'
            self._reject(g['start'], tid, 'vlm_disabled')
        async_exp = False if (vlm_disabled or vlm_is_null) else bool(getattr(self.ctx.vlm, 'async_export', False))
        task = prepare_task_for_vlm(self.ctx, g, async_export=async_exp)
        if is_missing and len(aids) == 1 and aids[0] in self._pending_missing_aids:
            self._pending_missing_aids[aids[0]].add(task['task_id'])
        g['t_emit'] = task['t_emit']
        g['emit_frame'] = self.ctx.last_frame
        if vlm_disabled or vlm_is_null:
            if hasattr(self.ctx, 'export_null_vlm_clip'):
                self.ctx.export_null_vlm_clip(task)
        else:
            self.ctx.vlm.submit(task, self.ctx.on_vlm_result)

    def flush(self, last_idx):
        if last_idx is None or last_idx < 0:
            return
        for pair in list(self.open_ev):
            self._close(self.open_ev.pop(pair))
        pcfg = _periodic_vlm_cfg()
        if pcfg.get('enabled', False) and pcfg.get('flush_on_end', True):
            for tid, st in sorted(self._near_streaks.items()):
                if st.get('active', False):
                    self._flush_near_streak(tid, st, pcfg)
        self._emit_ready(last_idx, final=True)

    def diagnostics(self):
        by_track = defaultdict(dict)
        for (tid, reason), cnt in sorted(self.gate_rejects.items()):
            by_track[str(tid)][reason] = int(cnt)
        by_scene = {
            str(sc): dict(sorted((r, int(c)) for r, c in reasons.items()))
            for sc, reasons in sorted(self.scene_gate_rejects.items())
        }
        totals = Counter()
        for reasons in self.scene_gate_rejects.values():
            totals.update(reasons)
        tracks = {}
        for tid, st in sorted(self.track_stats.items()):
            tkey = str(tid)
            tracks[tkey] = dict(
                track_id=int(tid),
                frames_seen=int(st['frames_seen']),
                near_frames=int(st['near_frames']),
                contact_frames=int(st['contact_frames']),
                min_norm_dist=st['min_norm_dist'],
                gate_rejects=dict(by_track.get(tkey, {})),
            )
        return dict(
            gate_rejects={tkey: dict(reasons) for tkey, reasons in by_track.items()},
            gate_rejects_by_scene=by_scene,
            gate_rejects_total=dict(sorted((r, int(c)) for r, c in totals.items())),
            tracks=tracks,
            ambiguous_resolved=int(self.ambiguous_resolved),
        )

    def diagnostic_rows(self):
        rows = []
        seen_tids = set()
        for (sc, tid, reason), cnt in sorted(self._rejects_scene_track.items()):
            seen_tids.add(tid)
            st = self.track_stats.get(tid, {})
            rows.append(dict(
                scene_id=int(sc),
                track_id=int(tid),
                reason=reason,
                count=int(cnt),
                frames_seen=int(st.get('frames_seen', 0)),
                near_frames=int(st.get('near_frames', 0)),
                contact_frames=int(st.get('contact_frames', 0)),
                min_norm_dist=st.get('min_norm_dist'),
            ))
        for tid, st in sorted(self.track_stats.items()):
            if tid not in seen_tids:
                rows.append(dict(
                    scene_id=int(st.get('scene_id', 0)),
                    track_id=int(tid),
                    reason='',
                    count=0,
                    frames_seen=int(st.get('frames_seen', 0)),
                    near_frames=int(st.get('near_frames', 0)),
                    contact_frames=int(st.get('contact_frames', 0)),
                    min_norm_dist=st.get('min_norm_dist'),
                ))
        return rows

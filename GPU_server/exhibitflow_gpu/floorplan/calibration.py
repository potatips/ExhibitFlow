"""Hiệu chuẩn tự nhập cho từng camera + chiếu hành vi bất thường lên sàn (mét).

- `normalize_calibration` / `split_calibration`: đọc hiệu chuẩn người dùng nhập, kiểm tra hợp lý.
- `fit_to_video`: co K theo độ phân giải video thật.
- `floor_mapper` / `homography_mapper`: điểm ảnh -> toạ độ sàn (mét) hoặc map.
- `stitch_ids` / `engine_summary` / `engine_events` / `build_incidents`: gom sự kiện từ từng camera -> sự cố hợp nhất trên sàn.
"""
import math

try:
    import numpy as np
except ImportError:
    np = None

SEVERITY = {'stealing': 3, 'holding': 2, 'touching': 1}
MAX_RANGE_M = 120.0


class CalibrationError(ValueError):
    pass


def _pick(d, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _matrix(v, shape, what):
    try:
        a = np.asarray(v, float).reshape(shape)
    except Exception:
        raise CalibrationError(f'{what}: cần ma trận {shape[0]}x{shape[1]} (9 số), nhận được dạng khác')
    if not np.all(np.isfinite(a)):
        raise CalibrationError(f'{what}: có giá trị không hợp lệ')
    return a


def normalize_calibration(raw, label='camera'):
    """raw = dict hiệu chuẩn của MỘT camera -> dict chuẩn hoá OpenCV (world->camera, Z-up, mét)."""
    import cv2
    if not isinstance(raw, dict):
        raise CalibrationError(f'{label}: hiệu chuẩn phải là một đối tượng JSON')
    Kraw = _pick(raw, 'K', 'camera_matrix', 'intrinsics', 'intrinsic')
    if isinstance(Kraw, dict) and 'fx' in Kraw:
        Kraw = [[Kraw['fx'], 0, Kraw.get('cx', 0)], [0, Kraw.get('fy', Kraw['fx']), Kraw.get('cy', 0)], [0, 0, 1]]
    if Kraw is None and 'fx' in raw:
        Kraw = [[raw['fx'], 0, raw.get('cx', 0)], [0, raw.get('fy', raw['fx']), raw.get('cy', 0)], [0, 0, 1]]
    if Kraw is None:
        raise CalibrationError(f'{label}: thiếu ma trận nội tham số K')
    K = _matrix(Kraw, (3, 3), f'{label}.K')
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise CalibrationError(f'{label}: tiêu cự trong K phải dương')
    Rraw = _pick(raw, 'R', 'R_world_to_camera', 'rotation')
    if Rraw is None and _pick(raw, 'rvec') is not None:
        R = cv2.Rodrigues(_matrix(raw['rvec'], (3, 1), f'{label}.rvec'))[0]
    elif Rraw is None:
        raise CalibrationError(f'{label}: thiếu ma trận xoay R (hoặc rvec)')
    else:
        R = _matrix(Rraw, (3, 3), f'{label}.R')
    traw = _pick(raw, 't', 't_world_to_camera', 'tvec', 'translation')
    if traw is None:
        raise CalibrationError(f'{label}: thiếu vector tịnh tiến t')
    t = _matrix(traw, (3,), f'{label}.t')
    unit = str(raw.get('units') or 'm').lower()
    t = t / {'m': 1.0, 'meter': 1.0, 'meters': 1.0, 'cm': 100.0, 'mm': 1000.0}.get(unit, 1.0)
    if abs(np.linalg.det(R) - 1) > 0.05 or np.abs(R @ R.T - np.eye(3)).max() > 0.05:
        raise CalibrationError(f'{label}: R không phải ma trận xoay hợp lệ (cần trực chuẩn, định thức 1)')
    up = str(_pick(raw, 'up_axis', 'world_up') or 'z').lower().lstrip('+')
    if up == 'y':
        R = R @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    elif up != 'z':
        raise CalibrationError(f'{label}: up_axis chỉ nhận "z" hoặc "y", nhận được "{up}"')
    center = -R.T @ t
    if center[2] < 0.2:
        raise CalibrationError(f'{label}: camera nằm ở độ cao Z={center[2]:.2f} m (sát hoặc dưới sàn). Thường do R, t là camera→world '
                               f'thay vì world→camera, hoặc trục Z của hệ toạ độ không hướng lên.')
    if (R.T @ np.array([0.0, 0.0, 1.0]))[2] > 0.3:
        raise CalibrationError(f'{label}: camera hướng lên trên, không nhìn thấy sàn. Kiểm tra lại R, t (quy ước OpenCV, world→camera).')
    if center[2] > 40:
        raise CalibrationError(f'{label}: camera ở độ cao {center[2]:.1f} m, không hợp lý. Kiểm tra đơn vị (cm/mm) hoặc quy ước R, t.')
    w0 = float(_pick(raw, 'image_width', 'width') or 2 * K[0, 2])
    h0 = float(_pick(raw, 'image_height', 'height') or 2 * K[1, 2])
    ray = R.T @ np.linalg.solve(K, np.array([w0 / 2, h0 - 1, 1.0]))
    if ray[2] >= -1e-3:
        raise CalibrationError(f'{label}: tia nhìn ở rìa dưới ảnh không chạm sàn. R, t có thể sai quy ước (cần world→camera, OpenCV).')
    if (center[2] / -ray[2]) * np.hypot(ray[0], ray[1]) > 150:
        raise CalibrationError(f'{label}: rìa dưới ảnh chiếu xuống sàn cách camera quá xa (>150 m). Kiểm tra đơn vị hoặc R, t.')
    dist = _pick(raw, 'dist', 'distortion', 'dist_coeffs')
    dist = [] if dist is None else [float(v) for v in np.asarray(dist, float).reshape(-1)]
    w = _pick(raw, 'image_width', 'width')
    h = _pick(raw, 'image_height', 'height')
    size = _pick(raw, 'image_size')
    if (w is None or h is None) and size and len(size) == 2:
        w, h = size
    out = dict(K=K.tolist(), dist=dist, R_world_to_camera=R.tolist(), t_world_to_camera=t.tolist(),
               width=int(w) if w else None, height=int(h) if h else None, label=raw.get('label') or label)
    fe = floor_elevation_from(raw)
    if fe is not None:
        out['floor_elevation'] = fe
    return out


def _file_is_y_up(filedict):
    cs = filedict.get('coordinate_system') if isinstance(filedict, dict) else None
    txt = (cs.get('axes') if isinstance(cs, dict) else cs if isinstance(cs, str) else '') or ''
    flat = str(txt).lower().replace(' ', '').replace('_', '-')
    return 'y-up' in flat or 'y=up' in flat


def _inherit_axes(cam, filedict):
    if not isinstance(cam, dict) or 'up_axis' in cam or 'world_up' in cam:
        return cam
    return dict(cam, up_axis='y') if _file_is_y_up(filedict) else cam


def room_bounds_from(raw):
    """Giới hạn sàn phòng [x0, y0, x1, y1] (mét, X đông, Y bắc) nếu file hiệu chuẩn có ghi, không thì None."""
    if not isinstance(raw, dict):
        return None
    try:
        rb = raw.get('room_bounds')
        if isinstance(rb, dict):
            rb = [rb['x_min'], rb['y_min'], rb['x_max'], rb['y_max']]
        if rb is None:
            lm = raw.get('room_landmarks_m') or {}
            if 'floor_bounds_X' in lm and 'floor_bounds_Z' in lm:
                (x0, x1), (z0, z1) = lm['floor_bounds_X'], lm['floor_bounds_Z']
                rb = [x0, -z1, x1, -z0] if _file_is_y_up(raw) else [x0, z0, x1, z1]
        if rb is None:
            return None
        x0, y0, x1, y1 = (float(v) for v in rb)
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)] if x1 != x0 and y1 != y0 else None
    except (KeyError, TypeError, ValueError):
        return None


def floor_elevation_from(raw):
    """Đọc cấu hình độ cao mặt sàn Z(X,Y) tuỳ chọn ('piecewise_x' hoặc 'plane'), trả None nếu là sàn phẳng Z=0."""
    if not isinstance(raw, dict):
        return None
    fe = raw.get('floor_elevation')
    if not isinstance(fe, dict):
        return None
    kind = str(fe.get('type') or '').strip().lower()
    if kind == 'piecewise_x':
        pts_raw = fe.get('points')
        if not isinstance(pts_raw, (list, tuple)) or len(pts_raw) < 2:
            return None
        parsed = []
        for item in pts_raw:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                return None
            try:
                xv, zv = float(item[0]), float(item[1])
            except (TypeError, ValueError):
                return None
            if not (math.isfinite(xv) and math.isfinite(zv)):
                return None
            parsed.append((xv, zv))
        parsed.sort(key=lambda p: p[0])
        dedup = []
        for xv, zv in parsed:
            if dedup and abs(xv - dedup[-1][0]) < 1e-6:
                dedup[-1] = [xv, zv]
            else:
                dedup.append([xv, zv])
        if len(dedup) < 2:
            return None
        return {'type': 'piecewise_x', 'points': dedup}
    if kind == 'plane':
        try:
            a = float(fe.get('a', 0.0))
            b = float(fe.get('b', 0.0))
            c = float(fe.get('c', 0.0))
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
            return None
        return {'type': 'plane', 'a': a, 'b': b, 'c': c}
    return None


def clamp_to_room(x, y, room_bounds, inset=0.20):
    """Kẹp toạ độ (x, y) vào bên trong room_bounds cách mép tường một khoảng inset (m)."""
    fx, fy = float(x), float(y)
    if not room_bounds or len(room_bounds) < 4:
        return fx, fy
    rx0, ry0, rx1, ry1 = [float(v) for v in room_bounds[:4]]
    if rx1 < rx0:
        rx0, rx1 = rx1, rx0
    if ry1 < ry0:
        ry0, ry1 = ry1, ry0
    ix = min(float(inset), 0.25 * max(rx1 - rx0, 0.0))
    iy = min(float(inset), 0.25 * max(ry1 - ry0, 0.0))
    return min(max(fx, rx0 + ix), rx1 - ix), min(max(fy, ry0 + iy), ry1 - iy)


def split_calibration(raw):
    """File hiệu chuẩn -> danh sách (id hoặc None, dict camera)."""
    if isinstance(raw, dict) and isinstance(raw.get('cameras'), dict):
        return [(str(k), _inherit_axes(v, raw)) for k, v in raw['cameras'].items()]
    if isinstance(raw, dict) and isinstance(raw.get('cameras'), list):
        return [(str(c.get('id') or c.get('name') or i), _inherit_axes(c, raw)) for i, c in enumerate(raw['cameras'])]
    if isinstance(raw, list):
        return [(str(c.get('id') or c.get('name') or i) if isinstance(c, dict) else str(i), c) for i, c in enumerate(raw)]
    if isinstance(raw, dict) and raw and all(isinstance(v, dict) for v in raw.values()) and not any(k in raw for k in ('K', 'R', 't', 'rvec')):
        return [(str(k), v) for k, v in raw.items()]
    return [(None, raw)]


def fit_to_video(spec, w, h):
    """Co K theo kích thước video thật (cùng tỉ lệ khung)."""
    sw, sh = spec.get('width'), spec.get('height')
    out = dict(spec)
    if not sw or not sh:
        out['width'], out['height'] = int(w), int(h)
        return out
    if (sw, sh) == (w, h):
        return out
    if abs((w / h) - (sw / sh)) / (sw / sh) > 0.02:
        raise RuntimeError(f'Video {w}x{h} khác tỉ lệ khung của hiệu chuẩn {sw}x{sh}: không thể quy đổi. Xuất video đúng tỉ lệ hoặc sửa hiệu chuẩn.')
    S = np.diag([w / sw, h / sh, 1.0])
    out['K'] = (S @ np.asarray(spec['K'], float)).tolist()
    out['width'], out['height'] = int(w), int(h)
    return out


def project_rays_to_floor(pts, K, R, t, dist=None, floor_elevation=None):
    """Chiếu (N,2) điểm ảnh xuống sàn (Z=0 hoặc mặt sàn floor_elevation) bằng giao tia 3D."""
    import cv2
    K = np.asarray(K, float)
    R = np.asarray(R, float)
    t = np.asarray(t, float).reshape(3)
    d = np.asarray(dist if dist is not None else [], float)
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if not len(p):
        return np.zeros((0, 2), float)
    if d.size and d.any():
        p = cv2.undistortPoints(p, K, d, P=K)
    p = p.reshape(-1, 2)
    fe = floor_elevation if isinstance(floor_elevation, dict) else None
    center = -R.T @ t
    if fe is None:
        Hinv = np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], t]))
        h = np.c_[p, np.ones(len(p))] @ Hinv.T
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = h[:, :2] / h[:, 2:3]
        bad = ~np.isfinite(xy).all(1) | (np.hypot(xy[:, 0] - center[0], xy[:, 1] - center[1]) > MAX_RANGE_M)
        xy[bad] = np.nan
        return xy

    Ki = np.linalg.inv(K)
    rays = (np.c_[p, np.ones(len(p))] @ Ki.T) @ R
    out = np.full((len(p), 2), np.nan, float)
    kind = fe.get('type')
    if kind == 'plane':
        a, b, c = float(fe['a']), float(fe['b']), float(fe['c'])
        rhs = a * center[0] + b * center[1] + c - center[2]
        for i, ray in enumerate(rays):
            denom = ray[2] - a * ray[0] - b * ray[1]
            if abs(denom) < 1e-9:
                continue
            s = rhs / denom
            if s <= 0.05:
                continue
            px, py = center[0] + s * ray[0], center[1] + s * ray[1]
            if math.hypot(px - center[0], py - center[1]) <= MAX_RANGE_M:
                out[i] = (px, py)
        return out

    if kind == 'piecewise_x':
        knots = fe['points']
        segs = [(-1e9, knots[0][0], knots[0][1], 0.0, knots[0][0])]
        for idx in range(len(knots) - 1):
            xa, za = knots[idx]
            xb, zb = knots[idx + 1]
            segs.append((xa, xb, za, (zb - za) / (xb - xa), xa))
        segs.append((knots[-1][0], 1e9, knots[-1][1], 0.0, knots[-1][0]))
        for i, ray in enumerate(rays):
            best_s, best_xy = None, None
            for xa, xb, z_ref, slope, x_ref in segs:
                denom = ray[2] - slope * ray[0]
                if abs(denom) < 1e-9:
                    continue
                s = (z_ref - center[2] + slope * (center[0] - x_ref)) / denom
                if s <= 0.05:
                    continue
                px = center[0] + s * ray[0]
                if not (xa - 1e-6 <= px <= xb + 1e-6):
                    continue
                py = center[1] + s * ray[1]
                if math.hypot(px - center[0], py - center[1]) > MAX_RANGE_M:
                    continue
                if best_s is None or s < best_s:
                    best_s, best_xy = s, (px, py)
            if best_xy is not None:
                out[i] = best_xy
        return out

    return project_rays_to_floor(p, K, R, t, dist=None, floor_elevation=None)


def offset_floor_elevation(floor_elevation, dz):
    """Dịch mặt sàn floor_elevation lên theo trục Z một khoảng dz (m) để chiếu khớp gối/hông/vai."""
    dz = float(dz)
    if not isinstance(floor_elevation, dict):
        return {'type': 'plane', 'a': 0.0, 'b': 0.0, 'c': dz}
    kind = floor_elevation.get('type')
    if kind == 'plane':
        return {
            'type': 'plane',
            'a': float(floor_elevation.get('a', 0.0)),
            'b': float(floor_elevation.get('b', 0.0)),
            'c': float(floor_elevation.get('c', 0.0)) + dz,
        }
    if kind == 'piecewise_x':
        return {
            'type': 'piecewise_x',
            'points': [[float(x), float(z) + dz] for x, z in floor_elevation.get('points', [])],
        }
    return {'type': 'plane', 'a': 0.0, 'b': 0.0, 'c': dz}


def floor_mapper(spec, floor_elevation=None):
    """Hàm (N,2) điểm ảnh của video GỐC -> (N,2) toạ độ sàn (X, Y mét)."""
    K = np.asarray(spec['K'], float)
    R = np.asarray(spec['R_world_to_camera'], float)
    t = np.asarray(spec['t_world_to_camera'], float)
    dist = np.asarray(spec.get('dist') or [], float)
    fe = floor_elevation if floor_elevation is not None else floor_elevation_from(spec)

    def to_floor(pts):
        return project_rays_to_floor(pts, K, R, t, dist=dist, floor_elevation=fe)
    return to_floor


def homography_mapper(H, K, dist=None):
    """Dùng ma trận chiếu ảnh -> map (H_image_to_map) cùng hệ toạ độ với ảnh mặt bằng."""
    import cv2
    H = np.asarray(H, float)
    K = np.asarray(K, float)
    d = np.asarray(dist or [], float)

    def to_map(pts):
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        if d.size and d.any():
            p = cv2.undistortPoints(p, K, d, P=K)
        p = p.reshape(-1, 2)
        h = np.c_[p, np.ones(len(p))] @ H.T
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = h[:, :2] / h[:, 2:3]
        xy[~np.isfinite(xy).all(1)] = np.nan
        return xy
    return to_map


def appearance_embedding(img, box):
    """Đặc trưng ngoại hình nhẹ của một người: histogram màu HSV của thân trên và thân dưới (căn Hellinger, chuẩn hoá L2). Không cần trọng số/GPU."""
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 16:
        return None
    parts = []
    for a, b in ((0.15, 0.5), (0.5, 0.95)):
        c = img[y1 + int(bh * a):y1 + int(bh * b), x1 + int(bw * 0.2):x2 - int(bw * 0.2)]
        if c.size == 0:
            return None
        hist = cv2.calcHist([cv2.cvtColor(c, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        parts.append(np.sqrt(hist / max(hist.sum(), 1.0)))
    v = np.concatenate(parts)
    return v / max(float(np.linalg.norm(v)), 1e-9)


class GlobalIdLabeler:
    """Ánh xạ ID cục bộ theo từng camera sang ID chung của map ghép dựa trên vị trí sàn và đặc trưng ngoại hình chia sẻ."""

    def __init__(self, frames, to_floor, fps, video_wh, gate_m=1.5, max_dt=1.0, gallery=None, app_weight=0.8, app_max=0.6, room_bounds=None, lock_votes=5, switch_confirm=10, sticky_bonus=0.25):
        self.frames = [f for f in frames if f.get('people')]
        self.times = np.array([f['t'] for f in self.frames], float)
        self.to_floor, self.fps, self.vw, self.vh = to_floor, float(fps or 25.0), float(video_wh[0]), float(video_wh[1])
        self.gate, self.max_dt, self.last = gate_m, max_dt, {}
        self.gallery = gallery if gallery is not None else {}
        self.app_weight, self.app_max = app_weight, app_max
        self.room_bounds = room_bounds
        self.lock_votes = max(1, int(lock_votes))
        self.switch_confirm = max(1, int(switch_confirm))
        self.sticky_bonus = float(sticky_bonus)
        self.votes = {}
        self.locked = {}
        self._switch_streak = {}
        self._known_gids = {
            int(p['id']) for f in self.frames for p in (f.get('people') or []) if p.get('id') is not None
        }
        self._alias = {}

    def labels(self, idx, recs, work_wh, image=None):
        """Trả {id cục bộ: ID chung} cho một khung hình."""
        if not len(self.times) or not recs:
            return {}
        t = idx / self.fps
        j = int(np.argmin(np.abs(self.times - t)))
        people = self.frames[j]['people'] if abs(self.times[j] - t) <= self.max_dt else []
        sx, sy = self.vw / float(work_wh[0]), self.vh / float(work_wh[1])
        feet = [(((r['box'][0] + r['box'][2]) / 2) * sx, r['box'][3] * sy) for r in recs]
        xy = np.asarray(self.to_floor(feet), float).reshape(-1, 2)
        if self.room_bounds is not None:
            for i, r in enumerate(recs):
                if not np.isfinite(xy[i]).all():
                    continue
                bw = max(float(r['box'][2] - r['box'][0]), 1.0)
                bh = max(float(r['box'][3] - r['box'][1]), 1.0)
                rx0, ry0, rx1, ry1 = self.room_bounds[:4]
                outside = xy[i, 0] < rx0 or xy[i, 0] > rx1 or xy[i, 1] < ry0 or xy[i, 1] > ry1
                if (bh / bw < 1.65) or outside:
                    xy[i] = clamp_to_room(xy[i, 0], xy[i, 1], self.room_bounds, inset=0.20)
        embs = [appearance_embedding(image, r['box']) if image is not None else None for r in recs]
        pairs = []
        cand_cost = {}
        for i, r in enumerate(recs):
            if not np.isfinite(xy[i]).all():
                continue
            tid = int(r['id'])
            pref = self.locked.get(tid, self.last.get(tid))
            for q in people:
                gid = int(q['id'])
                d = math.hypot(xy[i][0] - q['x'], xy[i][1] - q['y'])
                if d > self.gate:
                    continue
                g = self.gallery.get(gid)
                da = float(1.0 - embs[i] @ g) if embs[i] is not None and g is not None else None
                if da is not None and da > self.app_max:
                    continue
                raw_cost = d / self.gate + (self.app_weight * da if da is not None else 0.0)
                cand_cost[(tid, gid)] = raw_cost
                cost = max(0.0, raw_cost - (self.sticky_bonus if pref == gid else 0.0))
                pairs.append((cost, i, gid))
        pairs.sort()

        inst = {}
        used_inst = set()
        for _, i, gid in pairs:
            tid = int(recs[i]['id'])
            if tid not in inst and gid not in used_inst:
                inst[tid] = gid
                used_inst.add(gid)

        out, used = {}, set()
        for r in recs:
            tid = int(r['id'])
            if tid not in self.locked:
                continue
            lgid = self.locked[tid]
            igid = inst.get(tid)
            if igid is not None and igid != lgid:
                cur_c = cand_cost.get((tid, lgid))
                new_c = cand_cost.get((tid, igid))
                strong = (cur_c is None) or (new_c is not None and new_c + 0.15 < cur_c)
                if strong:
                    prev_cand, streak = self._switch_streak.get(tid, (None, 0))
                    streak = streak + 1 if prev_cand == igid else 1
                    if streak >= self.switch_confirm:
                        self.locked.pop(tid, None)
                        self._switch_streak.pop(tid, None)
                    else:
                        self._switch_streak[tid] = (igid, streak)
                else:
                    self._switch_streak.pop(tid, None)
            else:
                self._switch_streak.pop(tid, None)
            if tid in self.locked and lgid not in used:
                out[tid] = lgid
                used.add(lgid)

        for _, i, gid in pairs:
            tid = int(recs[i]['id'])
            if tid not in out and gid not in used:
                out[tid] = gid
                used.add(gid)
        for r in recs:
            tid = int(r['id'])
            if tid not in out and self.last.get(tid) is not None and self.last[tid] not in used:
                out[tid] = self.last[tid]
                used.add(self.last[tid])

        for tid, gid in out.items():
            if inst.get(tid) == gid:
                v = self.votes.setdefault(int(tid), {})
                v[int(gid)] = v.get(int(gid), 0) + 1
            if int(tid) not in self.locked and int(tid) in self.votes:
                v = self.votes[int(tid)]
                tot = sum(v.values())
                best_g = max(v, key=v.get)
                best_c = v[best_g]
                if best_c >= self.lock_votes and best_c >= 0.6 * tot:
                    owner = next((k for k, val in self.locked.items() if val == best_g and k != int(tid)), None)
                    if owner is None or sum(self.votes.get(owner, {}).values()) < best_c:
                        if owner is not None:
                            self.locked.pop(owner, None)
                        self.locked[int(tid)] = int(best_g)

        for i, r in enumerate(recs):
            gid = out.get(int(r['id']))
            if gid is not None and embs[i] is not None:
                g = self.gallery.get(gid)
                m = embs[i] if g is None else 0.9 * g + 0.1 * embs[i]
                self.gallery[gid] = m / max(float(np.linalg.norm(m)), 1e-9)
        self.last.update(out)
        self._known_gids.update(int(g) for g in out.values())
        return out

    def display_map(self, recs, mapped=None):
        """Trả map hiển thị {tid cục bộ: ID hiển thị} đảm bảo không bao giờ trùng số trên cùng 1 khung hình."""
        gm = {int(k): int(v) for k, v in (mapped or {}).items()}
        disp = {}
        used = set()
        for r in recs or ():
            tid = int(r['id'])
            if tid in gm and tid not in disp:
                gid = gm[tid]
                disp[tid] = gid
                used.add(gid)
                self._alias.pop(tid, None)
        rec_tids = {int(r['id']) for r in (recs or ())}
        for r in recs or ():
            tid = int(r['id'])
            if tid in disp:
                continue
            if tid not in used:
                disp[tid] = tid
                used.add(tid)
            else:
                cand = self._alias.get(tid)
                if cand is None or cand in used:
                    pool = used | self._known_gids | rec_tids
                    cand = (max(pool) + 1) if pool else 1
                    self._alias[tid] = cand
                disp[tid] = cand
                used.add(cand)
        return disp


def make_site_frame_projector(to_floor, video_wh, id_map_fn=None):
    """Tạo callback chiếu bbox của frame đang render lên toạ độ sàn 2D kèm Global ID."""
    vw, vh = float(video_wh[0] or 1.0), float(video_wh[1] or 1.0)

    def _project(tracks, wh, alarms, contact):
        if not tracks or np is None:
            return []
        sx, sy = vw / max(float(wh[0]), 1.0), vh / max(float(wh[1]), 1.0)
        feet = [(((r['box'][0] + r['box'][2]) / 2.0) * sx, r['box'][3] * sy) for r in tracks]
        xy = np.asarray(to_floor(feet), float).reshape(-1, 2)
        gm = (id_map_fn() if callable(id_map_fn) else id_map_fn) or {}
        out = []
        for r, pxy in zip(tracks, xy):
            if not np.isfinite(pxy).all():
                continue
            tid = int(r['id'])
            gid = int(gm.get(tid, tid))
            st_name = 'alert' if tid in alarms else 'contact' if tid in contact else 'idle'
            out.append({'id': gid, 'x': round(float(pxy[0]), 4), 'y': round(float(pxy[1]), 4), 'state': st_name})
        return out

    return _project


def stitch_ids(frames, max_gap_s=3.0, gate_m=0.8, speed_mps=0.8, static_max_gap_s=25.0, static_gate_m=0.65):
    """Nối các ID bị đứt thành một (bao gồm người đứng/ngồi yên bị đứt lâu) và đánh số lại gọn 1..N theo thời điểm xuất hiện."""
    tracks = {}
    for fr in frames:
        for p in fr['people']:
            tracks.setdefault(p['id'], []).append((fr['t'], p['x'], p['y']))
    info = {}
    for i, q in tracks.items():
        q.sort()
        k = min(2, len(q))
        info[i] = dict(t0=q[0][0], t1=q[-1][0], a=np.median([[x, y] for _, x, y in q[:k]], axis=0), b=np.median([[x, y] for _, x, y in q[-k:]], axis=0))
    cands = []
    for A, ia in info.items():
        for B, ib in info.items():
            gap = ib['t0'] - ia['t1']
            if A == B or gap <= 0:
                continue
            d = float(np.hypot(*(ia['b'] - ib['a'])))
            allowed = gate_m + speed_mps * gap
            if gap <= max_gap_s and d <= allowed:
                cands.append((d / allowed, gap, A, B))
            elif gap <= static_max_gap_s and d <= static_gate_m:
                cands.append((0.5 * (d / max(static_gate_m, 1e-6)) + 0.01 * gap, gap, A, B))
    cands.sort()
    succ, pred = {}, {}
    for _, _, A, B in cands:
        if A not in succ and B not in pred:
            succ[A], pred[B] = B, A
    root = {}
    for i in info:
        r = i
        while r in pred:
            r = pred[r]
        root[i] = r
    new = {r: k + 1 for k, r in enumerate(sorted(set(root.values()), key=lambda r: info[r]['t0']))}
    out = []
    for fr in frames:
        seen, people = set(), []
        for p in fr['people']:
            nid = new[root[p['id']]]
            if nid in seen:
                continue
            seen.add(nid)
            people.append(dict(p, id=nid))
        out.append(dict(fr, people=people))
    return out


def _smooth(a, k=5):
    """Lọc trung vị trượt (giảm rung điểm chân), giữ nguyên độ dài."""
    if len(a) < k:
        return a
    pad = k // 2
    p = np.pad(a, ((pad, pad), (0, 0)), mode='edge')
    return np.stack([np.median(p[i:i + k], axis=0) for i in range(len(a))])


def smooth_tracks(frames, room_bounds=None, wall_inset=0.20, max_speed_mps=2.2, spike_m=0.45, sigma_s=0.35, gap_s=1.5, deadband_m=0.12):
    """Làm mượt quỹ đạo không trễ pha: triệt spike, giới hạn vận tốc, làm mượt Gaussian hai chiều và giữ yên người đứng/ngồi."""
    if not frames:
        return frames
    tracks = {}
    for fi, fr in enumerate(frames):
        t = float(fr.get('t', 0.0))
        for p in fr.get('people') or []:
            tracks.setdefault(int(p['id']), []).append([fi, t, float(p['x']), float(p['y'])])

    updates = {}
    for pid, pts in tracks.items():
        pts.sort(key=lambda item: item[1])
        if len(pts) < 3:
            for fi, _t, x, y in pts:
                cx, cy = clamp_to_room(x, y, room_bounds, inset=wall_inset)
                updates[(fi, pid)] = (round(cx, 3), round(cy, 3))
            continue

        # Tách thành các đoạn liên tục theo gap_s
        segs = []
        cur = [pts[0]]
        for item in pts[1:]:
            if item[1] - cur[-1][1] > gap_s:
                segs.append(cur)
                cur = [item]
            else:
                cur.append(item)
        segs.append(cur)

        for seg in segs:
            n = len(seg)
            if n < 3:
                for fi, _t, x, y in seg:
                    cx, cy = clamp_to_room(x, y, room_bounds, inset=wall_inset)
                    updates[(fi, pid)] = (round(cx, 3), round(cy, 3))
                continue

            ts = np.array([q[1] for q in seg], float)
            xy = np.array([[q[2], q[3]] for q in seg], float)

            # 1) Hampel rolling median (window 5)
            clean = xy.copy()
            for i in range(n):
                lo, hi = max(0, i - 2), min(n, i + 3)
                med = np.median(xy[lo:hi], axis=0)
                if float(np.hypot(*(xy[i] - med))) > spike_m:
                    clean[i] = med

            # 2) Bidirectional velocity clamp (zero phase)
            fwd = clean.copy()
            for i in range(1, n):
                dt = max(float(ts[i] - ts[i - 1]), 0.05)
                max_d = max_speed_mps * dt + 0.15
                dv = fwd[i] - fwd[i - 1]
                d = float(np.hypot(*dv))
                if d > max_d:
                    fwd[i] = fwd[i - 1] + dv * (max_d / d)

            bwd = clean.copy()
            for i in range(n - 2, -1, -1):
                dt = max(float(ts[i + 1] - ts[i]), 0.05)
                max_d = max_speed_mps * dt + 0.15
                dv = bwd[i] - bwd[i + 1]
                d = float(np.hypot(*dv))
                if d > max_d:
                    bwd[i] = bwd[i + 1] + dv * (max_d / d)

            vel_clamped = 0.5 * (fwd + bwd)

            # 3) Time-aware Gaussian smoothing (zero phase)
            sm = np.empty_like(vel_clamped)
            win = 2.5 * max(float(sigma_s), 1e-3)
            for i in range(n):
                dt_arr = np.abs(ts - ts[i])
                mask = dt_arr <= win
                w = np.exp(-0.5 * (dt_arr[mask] / max(float(sigma_s), 1e-3)) ** 2)
                w_sum = float(w.sum())
                sm[i] = (w[:, None] * vel_clamped[mask]).sum(axis=0) / max(w_sum, 1e-9)

            # 4) Stationary deadband (reduce subtle wobble for seated/standing visitors)
            locked = sm.copy()
            for i in range(n):
                lo, hi = max(0, i - 4), min(n, i + 5)
                w_pts = sm[lo:hi]
                w_med = np.median(w_pts, axis=0)
                spread = float(np.max(np.hypot(w_pts[:, 0] - w_med[0], w_pts[:, 1] - w_med[1])))
                d_med = float(np.hypot(*(sm[i] - w_med)))
                if spread <= 0.25 and d_med < deadband_m:
                    locked[i] = 0.3 * sm[i] + 0.7 * w_med

            for i, (fi, _t, _x, _y) in enumerate(seg):
                cx, cy = clamp_to_room(locked[i, 0], locked[i, 1], room_bounds, inset=wall_inset)
                updates[(fi, pid)] = (round(cx, 3), round(cy, 3))

    out = []
    for fi, fr in enumerate(frames):
        people = []
        for p in fr.get('people') or []:
            pid = int(p['id'])
            np_xy = updates.get((fi, pid))
            if np_xy is not None:
                people.append(dict(p, x=np_xy[0], y=np_xy[1]))
            else:
                people.append(dict(p))
        out.append(dict(fr, people=people))
    return out


def engine_summary(timeline, run=None):
    """Tóm tắt kết quả engine ở một camera."""
    fps = float(timeline.get('fps') or 25.0)
    ids, contact = set(), 0
    for v in timeline.get('frames', {}).values():
        boxes = v[0]
        ids.update(int(b[0]) for b in boxes)
        contact += any(b[5] for b in boxes if len(b) > 5)
    out = dict(tracks=len(ids), contact_s=round(contact / fps, 1), alerts=len(timeline.get('alerts') or []), events=None, normal=None, uncertain=None)
    if run:
        s = run.get('summary') or {}
        out['events'] = s.get('n_events')
        d = [t.get('decision') for t in run.get('vlm_tasks') or []]
        out['normal'], out['uncertain'] = d.count('NORMAL'), d.count('CANDIDATE')
    return out


def engine_events(timeline, to_floor, cam='C1'):
    """timeline.json -> sự kiện bất thường của MỘT camera trên sàn."""
    W, H, fps = float(timeline['width']), float(timeline['height']), float(timeline.get('fps') or 25.0)
    alerts = timeline.get('alerts') or []
    want = {int(a['tid']) for a in alerts}
    series = {tid: [] for tid in want}
    for f in sorted(timeline.get('frames', {}), key=int):
        for b in timeline['frames'][f][0]:
            tid = int(b[0])
            if tid in series:
                series[tid].append((int(f), (b[1] + b[3]) / 2 * W, b[4] * H))
    out = []
    for a in alerts:
        s = series.get(int(a['tid']))
        if not s:
            continue
        fr = np.array([q[0] for q in s], float)
        xy = to_floor([(q[1], q[2]) for q in s])
        ok = np.isfinite(xy).all(1)
        if ok.sum() < 2:
            continue
        fr, xy = fr[ok], _smooth(xy[ok])
        t = fr / fps
        t0, t1 = a['start'] / fps, a['end'] / fps
        sel = (t >= t0) & (t <= t1)
        pos = np.median(xy[sel], axis=0) if sel.any() else xy[int(np.argmin(np.abs(t - (t0 + t1) / 2)))]
        step = max(1, len(t) // 220)
        out.append(dict(cam=cam, track=int(a['tid']), behavior=str(a.get('behavior') or 'stealing'), conf=a.get('conf'),
                        artifact=a.get('artifact_id'), evidence=a.get('evidence') or '', t0=round(t0, 2), t1=round(t1, 2),
                        x=round(float(pos[0]), 3), y=round(float(pos[1]), 3),
                        path=[[round(float(t[j]), 2), round(float(xy[j, 0]), 3), round(float(xy[j, 1]), 3)] for j in range(0, len(t), step)]))
    return out


def build_incidents(cam_events, frames, gate_m=2.0, time_gate=2.5, match_m=2.0):
    """Gộp sự kiện của các camera cùng thấy một sự kiện trên sàn và gắn với person_id trên map ghép."""
    evs = sorted(cam_events, key=lambda e: e['t0'])
    groups = []
    for e in evs:
        for g in groups:
            if e['t0'] <= g['t1'] + time_gate and e['t1'] >= g['t0'] - time_gate and \
                    math.hypot(e['x'] - g['x'], e['y'] - g['y']) <= gate_m:
                g['items'].append(e)
                g['t0'], g['t1'] = min(g['t0'], e['t0']), max(g['t1'], e['t1'])
                g['x'] = float(np.mean([q['x'] for q in g['items']]))
                g['y'] = float(np.mean([q['y'] for q in g['items']]))
                break
        else:
            groups.append(dict(items=[e], t0=e['t0'], t1=e['t1'], x=e['x'], y=e['y']))
    out = []
    for n, g in enumerate(groups, 1):
        items = g['items']
        best = max(items, key=lambda q: (q['conf'] or 0, SEVERITY.get(q['behavior'], 0), q.get('artifact') is not None))
        beh = max((q['behavior'] for q in items), key=lambda b: SEVERITY.get(b, 0))
        pid, path, bd = None, best['path'], match_m
        for fr in frames:
            if fr['t'] < g['t0'] - 1 or fr['t'] > g['t1'] + 1:
                continue
            for p in fr['people']:
                d = math.hypot(p['x'] - g['x'], p['y'] - g['y'])
                if d < bd:
                    bd, pid = d, p['id']
        if pid is not None:
            fused = [[fr['t'], p['x'], p['y']] for fr in frames for p in fr['people'] if p['id'] == pid]
            if len(fused) >= 2:
                path = fused
        out.append(dict(id=f'inc{n}', behavior=beh, conf=best['conf'], t0=round(g['t0'], 2), t1=round(g['t1'], 2),
                        x=round(g['x'], 3), y=round(g['y'], 3), person_id=pid, cams=sorted({q['cam'] for q in items}),
                        evidence=best['evidence'], artifact=best['artifact'], path=path,
                        per_cam=[dict(cam=q['cam'], track=q['track'], t0=q['t0'], t1=q['t1']) for q in items]))
    return out


def visible_polygon(K, R, t, w, hgt, max_dist=25.0, n=40):
    """Vùng mặt đất camera nhìn thấy (toạ độ thế giới X, Y mét): lấy mẫu viền khung ảnh chiếu xuống sàn Z=0."""
    C = -R.T @ t
    Ki = np.linalg.inv(K)
    edge = (
        [(w * i / n, 0.0) for i in range(n)]
        + [(float(w), hgt * i / n) for i in range(n)]
        + [(w * (1.0 - i / n), float(hgt)) for i in range(n)]
        + [(0.0, hgt * (1.0 - i / n)) for i in range(n)]
    )
    pts = []
    for u, v in edge:
        r = R.T @ (Ki @ np.array([u, v, 1.0]))
        hor = r[:2] / max(float(np.hypot(*r[:2])), 1e-9)
        p = C[:2] + hor * max_dist
        if r[2] < -1e-3:
            q = C[:2] + (-C[2] / r[2]) * r[:2]
            if float(np.hypot(*(q - C[:2]))) <= max_dist:
                p = q
        pts.append(p)
    return np.array(pts, float)


def clip_rect(poly, b):
    """Cắt đa giác theo hình chữ nhật b=[x0, y0, x1, y1] (Sutherland-Hodgman)."""
    x0, y0, x1, y1 = b
    for inside, inter in [
        (lambda p: p[0] >= x0, lambda p, q: (x0, p[1] + (q[1] - p[1]) * (x0 - p[0]) / ((q[0] - p[0]) or 1e-9))),
        (lambda p: p[0] <= x1, lambda p, q: (x1, p[1] + (q[1] - p[1]) * (x1 - p[0]) / ((q[0] - p[0]) or 1e-9))),
        (lambda p: p[1] >= y0, lambda p, q: (p[0] + (q[0] - p[0]) * (y0 - p[1]) / ((q[1] - p[1]) or 1e-9), y0)),
        (lambda p: p[1] <= y1, lambda p, q: (p[0] + (q[0] - p[0]) * (y1 - p[1]) / ((q[1] - p[1]) or 1e-9), y1)),
    ]:
        out = []
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            if inside(p):
                out.append(tuple(p))
                if not inside(q):
                    out.append(inter(p, q))
            elif inside(q):
                out.append(inter(p, q))
        poly = out
        if not poly:
            break
    return np.array(poly, float) if poly else np.zeros((0, 2), float)


def _cam_index_token(text):
    import re
    m = re.search(r'(?:^|[^a-z0-9])c(?:am)?[ _-]?(\d+)', str(text or ''), re.I)
    return int(m.group(1)) if m else None


def select_single_cam_calibration(raw, label='CAM 1', cam_key='', filename=''):
    """Chọn và chuẩn hoá hiệu chuẩn cho 1 camera từ JSON đơn hoặc JSON nhiều camera."""
    from pathlib import Path
    items = split_calibration(raw)
    if not items:
        raise CalibrationError(f'{label}: file hiệu chuẩn trống')

    picked = None
    if len(items) == 1:
        picked = items[0][1]
    else:
        stem = Path(filename).stem.lower() if filename else ''
        exact_targets = {t.lower() for t in (label, stem) if t}
        for cid, cfg in items:
            if cid and cid.lower() in exact_targets:
                picked = cfg
                break
        if picked is None:
            want_num = _cam_index_token(label)
            if want_num is None and stem:
                want_num = _cam_index_token(stem)
            if want_num is not None:
                for cid, cfg in items:
                    if _cam_index_token(cid) == want_num:
                        picked = cfg
                        break
        if picked is None and cam_key and str(cam_key).lower().startswith('c') and str(cam_key)[1:].isdigit():
            idx = int(str(cam_key)[1:])
            if 0 <= idx < len(items):
                picked = items[idx][1]
        if picked is None:
            picked = items[0][1]

    spec = normalize_calibration(picked, label)
    fe = floor_elevation_from(picked) or floor_elevation_from(raw)
    if fe is not None:
        spec['floor_elevation'] = fe
    room_bounds = room_bounds_from(raw) or room_bounds_from(picked)
    return spec, room_bounds


def _rect_walls(x0, y0, x1, y1, kind='observed_wall', prefix='room'):
    """Tạo 4 tường hình chữ nhật [x0, y0, x1, y1] theo schema của render_clean_floorplan."""
    dx, dy = float(x1 - x0), float(y1 - y0)
    specs = [
        (f'{prefix}_wall_0', [x0, y0], [x1, y0], dx, [0.0, -1.0]),
        (f'{prefix}_wall_1', [x1, y0], [x1, y1], dy, [1.0, 0.0]),
        (f'{prefix}_wall_2', [x1, y1], [x0, y1], dx, [0.0, 1.0]),
        (f'{prefix}_wall_3', [x0, y1], [x0, y0], dy, [-1.0, 0.0]),
    ]
    return [
        dict(
            id=wid,
            start=[float(s[0]), float(s[1])],
            end=[float(e[0]), float(e[1])],
            length_m=float(length),
            outward_normal=norm,
            thickness_m=0.16,
            openings=[],
            kind=kind,
        )
        for wid, s, e, length, norm in specs
    ]


def build_calibrated_map(spec, out_dir, room_bounds=None, canvas_max=900, log=print):
    """Dựng ảnh mặt bằng 2D mét (map.png) + map_info.json từ hiệu chuẩn (K, R, t) của 1 camera."""
    import json
    from pathlib import Path
    import cv2
    from ._repo_patch import render_clean_floorplan

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    K = np.asarray(spec['K'], float)
    R = np.asarray(spec['R_world_to_camera'], float)
    t = np.asarray(spec['t_world_to_camera'], float)
    sw = float(spec.get('width') or max(2.0 * K[0, 2], 640.0))
    sh = float(spec.get('height') or max(2.0 * K[1, 2], 360.0))
    C = -R.T @ t

    H_img_to_world = np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], t]))
    H_img_to_world /= H_img_to_world[2, 2]

    poly = visible_polygon(K, R, t, sw, sh)
    if room_bounds is not None:
        rx0, ry0, rx1, ry1 = [float(v) for v in room_bounds[:4]]
        wall_kind = 'observed_wall'
        m = max(0.6, 0.08 * max(rx1 - rx0, ry1 - ry0))
        x0 = min(rx0, float(C[0])) - m
        y0 = min(ry0, float(C[1])) - m
        x1 = max(rx1, float(C[0])) + m
        y1 = max(ry1, float(C[1])) + m
    else:
        pts_all = np.vstack([poly, np.array([[C[0], C[1]]], float)]) if len(poly) else np.array([[C[0], C[1]]], float)
        rx0, ry0 = [float(v) for v in pts_all.min(0)]
        rx1, ry1 = [float(v) for v in pts_all.max(0)]
        wall_kind = 'open_scene_limit'
        m = max(1.0, 0.08 * max(rx1 - rx0, ry1 - ry0, 4.0))
        x0, y0, x1, y1 = rx0 - m, ry0 - m, rx1 + m, ry1 + m

    span_x = max(x1 - x0, 1.0)
    span_y = max(y1 - y0, 1.0)
    ppm = float(canvas_max) / max(span_x, span_y)
    cw = max(360, int(round(span_x * ppm)))
    ch = max(360, int(round(span_y * ppm)))
    scale_x = cw / span_x
    scale_y = ch / span_y
    ppm_eff = min(scale_x, scale_y)
    ox = (cw - span_x * ppm_eff) / 2.0
    oy = (ch - span_y * ppm_eff) / 2.0

    # World (X right, Y up) -> Canvas pixels (x right, y down)
    T_world_to_canvas = np.array([
        [ppm_eff, 0.0, ox - x0 * ppm_eff],
        [0.0, -ppm_eff, oy + y1 * ppm_eff],
        [0.0, 0.0, 1.0],
    ], float)
    T_world_to_norm = np.diag([1.0 / cw, 1.0 / ch, 1.0]) @ T_world_to_canvas

    room_poly = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]]
    cfg = dict(
        canvas_size=[cw, ch],
        T_map_to_canvas=T_world_to_canvas.tolist(),
        rooms=[
            dict(
                id='room',
                polygon=room_poly,
                walls=_rect_walls(rx0, ry0, rx1, ry1, kind=wall_kind, prefix='room'),
                doors=[],
            )
        ],
    )
    img = render_clean_floorplan(cfg)
    cv2.imwrite(str(out / 'map.png'), img)

    H_norm = T_world_to_norm @ H_img_to_world @ np.diag([sw, sh, 1.0])
    if abs(H_norm[2, 2]) > 1e-12:
        H_norm = H_norm / H_norm[2, 2]

    info = dict(
        method='calibrated',
        clean=True,
        frame_size=[int(round(sw)), int(round(sh))],
        canvas=[cw, ch],
        bounds=[x0, y0, x1, y1],
        room_bounds=room_bounds,
        pixels_per_meter=round(float(ppm_eff), 3),
        camera_center=[round(float(v), 4) for v in C],
        homography=H_norm.tolist(),
        T_world_to_norm=T_world_to_norm.tolist(),
    )
    (out / 'map_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    if log:
        log(f"[calib] Đã dựng map 2D hiệu chuẩn ({cw}x{ch}, {ppm_eff:.1f} px/m)")
    return info


def make_calibrated_norm_projector(spec, T_world_to_norm, room_bounds=None, wall_inset=0.20, floor_elevation=None):
    """Tạo hàm (N,2) toạ độ ảnh chuẩn hoá [0..1] -> (N,2) toạ độ map chuẩn hoá [0..1] (hỗ trợ dist)."""
    K = np.asarray(spec['K'], float)
    sw = float(spec.get('width') or max(2.0 * K[0, 2], 640.0))
    sh = float(spec.get('height') or max(2.0 * K[1, 2], 360.0))
    to_floor = floor_mapper(spec, floor_elevation=floor_elevation)
    T = np.asarray(T_world_to_norm, float)

    def project(pts_norm):
        arr = np.asarray(pts_norm, float).reshape(-1, 2)
        if not len(arr):
            return np.zeros((0, 2), float)
        px = np.column_stack([arr[:, 0] * sw, arr[:, 1] * sh])
        xy = to_floor(px)
        out = np.full((len(arr), 2), np.nan, float)
        ok = np.isfinite(xy).all(1)
        if ok.any():
            xy_ok = xy[ok].copy()
            if room_bounds is not None:
                for i in range(len(xy_ok)):
                    xy_ok[i] = clamp_to_room(xy_ok[i, 0], xy_ok[i, 1], room_bounds, inset=wall_inset)
            hom = np.c_[xy_ok, np.ones(int(ok.sum()))] @ T.T
            with np.errstate(divide='ignore', invalid='ignore'):
                uv = hom[:, :2] / hom[:, 2:3]
            out[ok] = uv
        return out

    return project


def make_calibrated_artifact_projector(spec, T_world_to_norm, room_bounds=None, wall_inset=0.20, floor_elevation=None):
    """Chiếu hiện vật (u_norm, v_center_norm, v_bottom_norm, pedestal) lên toạ độ map chuẩn hoá [0..1].
    - Tranh treo tường (pedestal=False) có room_bounds: dùng giao tia 3D với tường phòng (art_match.room_point).
    - Hiện vật đặt sàn/bệ (pedestal=True) hoặc fallback: chiếu cạnh đáy xuống sàn qua make_calibrated_norm_projector.
    """
    from .art_match import room_point

    K = np.asarray(spec['K'], float)
    sw = float(spec.get('width') or max(2.0 * K[0, 2], 640.0))
    sh = float(spec.get('height') or max(2.0 * K[1, 2], 360.0))
    T = np.asarray(T_world_to_norm, float)
    floor_proj = make_calibrated_norm_projector(
        spec, T_world_to_norm, room_bounds=room_bounds, wall_inset=wall_inset, floor_elevation=floor_elevation
    )

    def project_artifact(u_norm, v_center_norm, v_bottom_norm, pedestal=False):
        if not pedestal and room_bounds is not None and len(room_bounds) >= 4:
            p = room_point(spec, float(u_norm) * sw, float(v_center_norm) * sh, room_bounds[:4])
            if p is not None and np.isfinite(p[:2]).all():
                hom = T @ np.array([float(p[0]), float(p[1]), 1.0], float)
                if abs(hom[2]) > 1e-12:
                    uv = hom[:2] / hom[2]
                    if np.isfinite(uv).all():
                        return np.asarray(uv, float)
        return np.asarray(floor_proj([[float(u_norm), float(v_bottom_norm)]])[0], float)

    return project_artifact


def backfill_site_frames_from_engine(frames, timelines, id_maps, mappers, room_bounds=None, wall_inset=0.20, margin=1.0, max_dt=0.35, dedup_m=1.0, max_jump_m=1.5):
    """Lấp khoảng trống trên map 2D bằng track từ Engine (timeline.json) khi yolo11n-pose bỏ sót người ngồi/bị che."""
    if not frames or not timelines or not id_maps:
        return frames
    known = {}
    for fr in frames:
        t = float(fr.get('t', 0.0))
        for p in fr.get('people') or []:
            known.setdefault(int(p['id']), []).append((t, float(p['x']), float(p['y'])))
    for pts in known.values():
        pts.sort(key=lambda item: item[0])

    # Thu thập track theo thời gian từ từng camera Engine: {gid: [(t_cam, cam, cx_px, cy_px, foot_u, foot_v), ...]}
    eng_obs = {}
    for cam, tl in timelines.items():
        imap = id_maps.get(cam) or {}
        if not imap:
            continue
        fps = max(float(tl.get('fps') or 25.0), 1.0)
        W = float(tl.get('width') or 1.0)
        H = float(tl.get('height') or 1.0)
        for fi_key, val in (tl.get('frames') or {}).items():
            try:
                fi = int(fi_key)
            except (TypeError, ValueError):
                continue
            boxes = (val or [[]])[0] if isinstance(val, (list, tuple)) and val else []
            t_cam = fi / fps
            for b in boxes:
                if not isinstance(b, (list, tuple)) or len(b) < 5:
                    continue
                tid = int(b[0])
                gid = imap.get(tid)
                if gid is None:
                    continue
                x1, y1, x2, y2 = float(b[1]) * W, float(b[2]) * H, float(b[3]) * W, float(b[4]) * H
                eng_obs.setdefault(int(gid), []).append((t_cam, cam, 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (x1 + x2), y2))

    if not eng_obs:
        return frames

    # Với mỗi gid, tìm các mẫu Engine trùng thời điểm với Stage 1 để biết vị trí tâm bbox lúc còn thấy pose
    ref_centers = {}
    for gid, obs in eng_obs.items():
        obs.sort(key=lambda item: item[0])
        kpts = known.get(gid) or []
        if not kpts:
            continue
        refs = []
        for kt, kx, ky in kpts:
            best = min(obs, key=lambda o: abs(o[0] - kt))
            if abs(best[0] - kt) <= max_dt:
                refs.append((kt, best[1], best[2], best[3], kx, ky))
        if refs:
            ref_centers[gid] = refs

    rb = room_bounds if (room_bounds and len(room_bounds) >= 4) else None

    def _in_bounds(x, y):
        if rb is None:
            return True
        return (rb[0] - margin) <= x <= (rb[2] + margin) and (rb[1] - margin) <= y <= (rb[3] + margin)

    out = []
    for fr in frames:
        t = float(fr.get('t', 0.0))
        people = [dict(p) for p in (fr.get('people') or [])]
        present = {int(p['id']) for p in people}
        for gid, obs in eng_obs.items():
            if gid in present:
                continue
            kpts = known.get(gid) or []
            if not kpts:
                continue
            near = [o for o in obs if abs(o[0] - t) <= max_dt]
            if not near:
                continue
            best_o = min(near, key=lambda o: abs(o[0] - t))
            active_cams = sorted({o[1] for o in near})

            in_span = (kpts[0][0] <= t <= kpts[-1][0])
            refs = [r for r in (ref_centers.get(gid) or []) if r[1] == best_o[1]]
            nearest_ref = min(refs, key=lambda r: abs(r[0] - t)) if refs else None
            is_stationary_ext = (
                nearest_ref is not None
                and abs(t - nearest_ref[0]) <= 10.0
                and math.hypot(best_o[2] - nearest_ref[2], best_o[3] - nearest_ref[3]) < 20.0
            )
            if not in_span and not is_stationary_ext:
                continue

            pos = None
            prev_k = [k for k in kpts if k[0] <= t]
            next_k = [k for k in kpts if k[0] >= t]
            if prev_k and next_k:
                pk, nk = prev_k[-1], next_k[0]
                if math.hypot(nk[1] - pk[1], nk[2] - pk[2]) <= 0.8:
                    span = nk[0] - pk[0]
                    alpha = (t - pk[0]) / span if span > 1e-6 else 0.0
                    pos = (pk[1] + alpha * (nk[1] - pk[1]), pk[2] + alpha * (nk[2] - pk[2]))
            if pos is None and is_stationary_ext:
                pos = (nearest_ref[4], nearest_ref[5])
            if pos is None:
                mp = mappers.get(best_o[1])
                if mp is not None:
                    xy = np.asarray(mp([(best_o[4], best_o[5])]), float).reshape(-1, 2)[0]
                    if np.isfinite(xy).all() and _in_bounds(float(xy[0]), float(xy[1])):
                        pos = (float(xy[0]), float(xy[1]))
            if pos is None:
                continue

            cx, cy = clamp_to_room(pos[0], pos[1], rb, inset=wall_inset)
            # Chặn nhảy cóc > max_jump_m so với điểm biết gần nhất trong vòng 1.0s
            near_known = min(kpts, key=lambda k: abs(k[0] - t))
            if abs(near_known[0] - t) <= 1.0 and math.hypot(cx - near_known[1], cy - near_known[2]) > max_jump_m:
                continue
            # Chặn trùng chấm (bóng ma) nếu đã có người khác trong bán kính dedup_m
            if any(math.hypot(cx - float(p['x']), cy - float(p['y'])) < dedup_m for p in people):
                continue
            people.append(dict(id=int(gid), x=round(float(cx), 3), y=round(float(cy), 3), cams=active_cams))
            present.add(gid)
        out.append(dict(fr, people=people))
    return smooth_tracks(out, room_bounds=rb, wall_inset=wall_inset)


def rebuild_single_cam_frames_from_engine(frames, cam, tl, mapper, room_bounds=None, wall_inset=0.20, margin=1.0):
    """Dựng lại quỹ đạo sàn 2D cho site 1 camera trực tiếp từ track ByteTrack-DMA-LTC để giữ nguyên ID ổn định."""
    if not tl or mapper is None or np is None:
        return frames
    tl_frames = tl.get('frames') or {}
    if not tl_frames:
        return frames
    fps = max(float(tl.get('fps') or 25.0), 1.0)
    W = float(tl.get('width') or 1.0)
    H = float(tl.get('height') or 1.0)

    fi_pairs = []
    for k in tl_frames:
        try:
            fi_pairs.append((int(k), k))
        except (TypeError, ValueError):
            continue
    if not fi_pairs:
        return frames
    fi_pairs.sort()
    fi_vals = np.array([p[0] for p in fi_pairs], int)

    if frames:
        ts_list = [float(fr.get('t', 0.0)) for fr in frames]
    else:
        max_fi = fi_pairs[-1][0]
        n_steps = max(1, int(math.ceil((max_fi / fps) * 4.0)) + 1)
        ts_list = [round(k * 0.25, 4) for k in range(n_steps)]

    rb = room_bounds if (room_bounds and len(room_bounds) >= 4) else None
    max_df = max(2, int(round(0.35 * fps)))
    out = []
    for t in ts_list:
        target_fi = int(round(t * fps))
        pos_idx = int(np.searchsorted(fi_vals, target_fi))
        best_pair = None
        best_df = max_df + 1
        for cand_i in (pos_idx - 1, pos_idx):
            if 0 <= cand_i < len(fi_pairs):
                df = abs(fi_pairs[cand_i][0] - target_fi)
                if df < best_df:
                    best_df = df
                    best_pair = fi_pairs[cand_i]
        people = []
        if best_pair is not None and best_df <= max_df:
            boxes = (tl_frames[best_pair[1]] or [[]])[0]
            seen_tids = set()
            for b in boxes:
                if not isinstance(b, (list, tuple)) or len(b) < 5:
                    continue
                tid = int(b[0])
                if tid in seen_tids:
                    continue
                x1, y1, x2, y2 = float(b[1]) * W, float(b[2]) * H, float(b[3]) * W, float(b[4]) * H
                xy = np.asarray(mapper([(0.5 * (x1 + x2), y2)]), float).reshape(-1, 2)[0]
                if not np.isfinite(xy).all():
                    continue
                px, py = float(xy[0]), float(xy[1])
                if rb is not None:
                    bw = max(x2 - x1, 1.0)
                    bh = max(y2 - y1, 1.0)
                    in_margin = (rb[0] - margin) <= px <= (rb[2] + margin) and (rb[1] - margin) <= py <= (rb[3] + margin)
                    if not in_margin and (bh / bw >= 1.65):
                        continue
                    px, py = clamp_to_room(px, py, rb, inset=wall_inset)
                people.append(dict(id=tid, x=round(px, 3), y=round(py, 3), cams=[cam]))
                seen_tids.add(tid)
        out.append(dict(t=round(float(t), 4), people=people))
    return smooth_tracks(out, room_bounds=rb, wall_inset=wall_inset)

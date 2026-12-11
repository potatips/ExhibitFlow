"""Chạy pipeline của repo multicam-2d-floorplan-tracker trên camera đã hiệu chuẩn (K, R, t) và gom kết quả.

Chạy từ thư mục repo:  python site_driver.py --data-dir D --output-dir O --frames N [--weights W] [--device cpu] [--map repo|fallback]
Kết quả: O/site_result.json (map, camera, người theo thời gian) + các file của repo (projections.json, global_2d_map.png...).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path.cwd()
sys.path.insert(0, str(REPO))

_HERE = Path(__file__).resolve().parent
_GPU_SERVER = _HERE.parent.parent
if str(_GPU_SERVER) not in sys.path:
    sys.path.append(str(_GPU_SERVER))

try:
    from exhibitflow_gpu.floorplan import calibration as site_events
except ImportError:
    sys.path.append(str(_HERE))
    import calibration as site_events  # noqa: E402

from src.dataset_loader import RoomDataset  # noqa: E402
from src.geometry import save_json  # noqa: E402


def ground_homography(cam):
    K = np.asarray(cam['K'], float)
    R = np.asarray(cam['R_world_to_camera'], float)
    t = np.asarray(cam['t_world_to_camera'], float)
    h = np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], t]))
    return h / h[2, 2], K, R, t


def ground_point(h, u, v):
    p = h @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def visible_polygon(K, R, t, w, hgt, max_dist=25.0, n=40):
    """Vùng mặt đất camera nhìn thấy: lấy mẫu dày cả viền khung ảnh (n điểm mỗi cạnh)."""
    C = -R.T @ t
    Ki = np.linalg.inv(K)
    edge = [(w * i / n, 0) for i in range(n)] + [(w, hgt * i / n) for i in range(n)] + \
           [(w * (1 - i / n), hgt) for i in range(n)] + [(0, hgt * (1 - i / n)) for i in range(n)]
    pts = []
    for u, v in edge:
        r = R.T @ (Ki @ np.array([u, v, 1.0]))
        hor = r[:2] / max(np.hypot(*r[:2]), 1e-9)
        p = C[:2] + hor * max_dist
        if r[2] < -1e-3:
            q = C[:2] + (-C[2] / r[2]) * r[:2]
            if np.hypot(*(q - C[:2])) <= max_dist:
                p = q
        pts.append(p)
    return np.array(pts)


def clip_rect(poly, b):
    """Cắt đa giác theo hình chữ nhật b=[x0,y0,x1,y1] (Sutherland-Hodgman)."""
    x0, y0, x1, y1 = b
    for inside, inter in [
        (lambda p: p[0] >= x0, lambda p, q: (x0, p[1] + (q[1] - p[1]) * (x0 - p[0]) / (q[0] - p[0]))),
        (lambda p: p[0] <= x1, lambda p, q: (x1, p[1] + (q[1] - p[1]) * (x1 - p[0]) / (q[0] - p[0]))),
        (lambda p: p[1] >= y0, lambda p, q: (p[0] + (q[0] - p[0]) * (y0 - p[1]) / (q[1] - p[1]), y0)),
        (lambda p: p[1] <= y1, lambda p, q: (p[0] + (q[0] - p[0]) * (y1 - p[1]) / (q[1] - p[1]), y1))]:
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
    return np.array(poly) if poly else np.zeros((0, 2))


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
        dict(id=wid, start=[float(s[0]), float(s[1])], end=[float(e[0]), float(e[1])],
             length_m=float(length), outward_normal=norm, thickness_m=0.16, openings=[], kind=kind)
        for wid, s, e, length, norm in specs
    ]


def build_inputs(dataset, output):
    """transforms.json, map_config.json, dataset_profile.json dựng trực tiếp từ hiệu chuẩn (K, R, t) + room_bounds."""
    cams, polys = {}, []
    rb = dataset.manifest.get('room_bounds')
    for c in dataset.cameras:
        h, K, R, t = ground_homography(c)
        center = -R.T @ t
        poly = visible_polygon(K, R, t, c['width'], c['height'])
        if rb:
            poly = clip_rect(poly, rb)
            if len(poly) < 3:
                raise RuntimeError(f"Camera {c['id']} không nhìn thấy phần sàn nào trong giới hạn phòng {rb}: kiểm tra hiệu chuẩn.")
        polys.append(poly)
        axis = R.T @ np.array([0.0, 0.0, 1.0])
        cams[c['id']] = dict(
            room_id=c['room_id'], H_image_to_map=h.tolist(), H_map_to_image=np.linalg.inv(h).tolist(), K=K.tolist(),
            K_estimated=K.tolist(), R_world_to_camera=R.tolist(), t_world_to_camera=t.tolist(),
            camera_center_world=center.tolist(), camera_xy_estimate=center[:2].tolist(),
            optical_axis_world=axis.tolist(), extrinsics_available=True,
            calibration_image_size=[c['width'], c['height']], calibration_source='site calibration (K, R, t)',
            camera_position_status='calibrated', visibility_polygon=poly.tolist())
    allp = np.vstack(polys + [np.array([v['camera_center_world'][:2] for v in cams.values()])])
    room_id = dataset.manifest['room_id']
    if rb:
        rx0, ry0, rx1, ry1 = [float(v) for v in rb]
        room_poly = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]]
        walls = _rect_walls(rx0, ry0, rx1, ry1, kind='observed_wall', prefix=room_id)
        m = max(0.6, 0.08 * max(rx1 - rx0, ry1 - ry0))
        cam_xs = [v['camera_center_world'][0] for v in cams.values()]
        cam_ys = [v['camera_center_world'][1] for v in cams.values()]
        x0 = min(rx0, *cam_xs) - m
        y0 = min(ry0, *cam_ys) - m
        x1 = max(rx1, *cam_xs) + m
        y1 = max(ry1, *cam_ys) + m
    else:
        rx0, ry0 = [float(v) for v in allp.min(0)]
        rx1, ry1 = [float(v) for v in allp.max(0)]
        room_poly = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]]
        walls = _rect_walls(rx0, ry0, rx1, ry1, kind='open_scene_limit', prefix=room_id)
        m = max(1.0, 0.08 * max(rx1 - rx0, ry1 - ry0, 4.0))
        x0, y0, x1, y1 = rx0 - m, ry0 - m, rx1 + m, ry1 + m
    ppm = round(900.0 / max(x1 - x0, y1 - y0, 1.0), 4)
    cw = max(360, int(round((x1 - x0) * ppm)))
    ch = max(360, int(round((y1 - y0) * ppm)))
    T = np.array([[ppm, 0.0, -x0 * ppm], [0.0, -ppm, y1 * ppm], [0.0, 0.0, 1.0]])
    transforms = dict(schema_version=2, dataset='site', units='meters', convention='world X,Y metres, Z up; img->ground via K[r1 r2 t]',
                      gauge=dict(method='site calibration (no recentring)'), cameras=cams)
    fe = site_events.floor_elevation_from(dataset.manifest)
    if fe is not None:
        transforms['floor_elevation'] = fe
    room = dict(id=room_id, polygon=room_poly, corners=room_poly, walls=walls, doors=[],
                geometry_source='site calibration room_bounds' if rb else 'calibrated visibility bounds',
                area_m2=float((rx1 - rx0) * (ry1 - ry0)))
    config = dict(schema_version=2, units='meters', rooms=[room], minimum_display_clearance_m=-1.0,
                  canvas_size=[cw, ch], T_map_to_canvas=T.tolist(), pixels_per_meter=ppm,
                  metric_status='calibrated', source='site calibration')
    save_json(output / 'transforms.json', transforms)
    save_json(output / 'map_config.json', config)
    save_json(output / 'dataset_profile.json', dataset.profile())
    return transforms, config


def _project_occluded_detection(det, K, R, t, fe_base, img_h, kp=None, dz_knee=0.48, dz_hip=0.90):
    """Ưu tiên cổ chân khi thấy rõ; khi chân bị che/cắt mép thì chiếu tia 3D qua gối/hông/vai."""
    bbox = det.get('bbox') or [0.0, 0.0, 0.0, 0.0]
    ank_conf = float(det.get('ankle_confidence') or 0.0)
    ank_cens = bool(det.get('ankle_censored'))
    method = str(det.get('method') or '')
    if method == 'ankles' and ank_conf >= 0.50 and not ank_cens and bbox[3] < img_h - 8:
        xy = site_events.project_rays_to_floor([det['uv']], K, R, t, dist=None, floor_elevation=fe_base)[0]
        if np.isfinite(xy).all():
            return xy, 'ankles_clear'

    kp_arr = np.asarray(kp if kp is not None else (det.get('keypoints') or []), float)
    if kp_arr.shape == (17, 3):
        bw = max(float(bbox[2] - bbox[0]), 1.0)
        bh = max(float(bbox[3] - bbox[1]), 1.0)
        is_seated = (bh / bw < 1.65) and (bbox[3] < img_h - 15)
        if is_seated:
            if method in ('ankles', 'hips_x2') and det.get('uv'):
                xy = site_events.project_rays_to_floor([det['uv']], K, R, t, dist=None, floor_elevation=fe_base)[0]
                if np.isfinite(xy).all():
                    return xy, 'seated_pose'
            vis_h = [i for i in (11, 12) if kp_arr[i, 2] >= 0.45 and kp_arr[i, 1] < img_h - 6]
            if vis_h:
                uv = kp_arr[vis_h, :2].mean(0)
                fe_h = site_events.offset_floor_elevation(fe_base, 0.55)
                xy = site_events.project_rays_to_floor([uv], K, R, t, dist=None, floor_elevation=fe_h)[0]
                if np.isfinite(xy).all():
                    return xy, 'seated_hips3d'
        else:
            for name, ids, dz in (('knees3d', (13, 14), dz_knee), ('hips3d', (11, 12), dz_hip)):
                vis = [i for i in ids if kp_arr[i, 2] >= 0.45 and kp_arr[i, 1] < img_h - 6]
                if vis:
                    uv = kp_arr[vis, :2].mean(0)
                    fe_j = site_events.offset_floor_elevation(fe_base, dz)
                    xy = site_events.project_rays_to_floor([uv], K, R, t, dist=None, floor_elevation=fe_j)[0]
                    if np.isfinite(xy).all():
                        return xy, name
            vis_s = [i for i in (5, 6) if kp_arr[i, 2] >= 0.45]
            if vis_s and bbox[3] >= img_h - 15:
                uv = kp_arr[vis_s, :2].mean(0)
                fe_s = site_events.offset_floor_elevation(fe_base, 1.38)
                xy = site_events.project_rays_to_floor([uv], K, R, t, dist=None, floor_elevation=fe_s)[0]
                C = -R.T @ t
                if np.isfinite(xy).all() and np.hypot(xy[0] - C[0], xy[1] - C[1]) < 5.0:
                    return xy, 'shl3d_near'

    xy = site_events.project_rays_to_floor([det['uv']], K, R, t, dist=None, floor_elevation=fe_base)[0]
    return xy, 'fallback'


def _reproject_detections(records, transforms, room_polygon, min_clearance=-1.0, keypoints_by_id=None):
    """Chiếu lại toạ độ người bằng giao tia 3D (hỗ trợ floor_elevation + fallback gối/hông khi chân bị che)."""
    import cv2

    fe = site_events.floor_elevation_from(transforms)
    if fe is None and not keypoints_by_id:
        return records
    cam_models = {
        cid: (
            np.asarray(c['K'], float),
            np.asarray(c['R_world_to_camera'], float),
            np.asarray(c['t_world_to_camera'], float),
            float((c.get('calibration_image_size') or [960, 540])[1]),
        )
        for cid, c in (transforms.get('cameras') or {}).items()
    }
    poly = np.asarray(room_polygon, np.float32)
    kp_map = keypoints_by_id or {}
    for rec in records:
        for d in rec.get('detections') or []:
            model = cam_models.get(d.get('camera'))
            if model is None or not d.get('uv'):
                continue
            K, R, t, img_h = model
            kp = kp_map.get(d.get('detection_id')) or d.get('keypoints')
            if kp is not None:
                d['_kp'] = kp
                xy, src = _project_occluded_detection(d, K, R, t, fe, img_h, kp=kp)
                d['_proj_src'] = src
            else:
                xy = site_events.project_rays_to_floor([d['uv']], K, R, t, dist=None, floor_elevation=fe)[0]
                d['_proj_src'] = 'uv_3d'
            if not np.isfinite(xy).all():
                continue
            d['xy'] = [float(xy[0]), float(xy[1])]
            clearance = float(cv2.pointPolygonTest(poly, (float(xy[0]), float(xy[1])), True))
            d['inside'] = clearance > 0
            d['boundary_clearance_m'] = clearance
            d['display_accepted'] = clearance >= float(min_clearance)
    return records


def _apply_floor_elevation(records, transforms, room_polygon, min_clearance=-1.0, keypoints_by_id=None):
    """Alias tương thích ngược cho _reproject_detections."""
    return _reproject_detections(records, transforms, room_polygon, min_clearance=min_clearance, keypoints_by_id=keypoints_by_id)


def _floor_z_at(fe, x, y=0.0):
    if not isinstance(fe, dict):
        return 0.0
    kind = fe.get('type')
    if kind == 'plane':
        return float(fe.get('a', 0.0)) * x + float(fe.get('b', 0.0)) * y + float(fe.get('c', 0.0))
    if kind == 'piecewise_x':
        pts = fe.get('points') or []
        if not pts:
            return 0.0
        if x <= pts[0][0]:
            return float(pts[0][1])
        for i in range(len(pts) - 1):
            x0, z0 = pts[i]
            x1, z1 = pts[i + 1]
            if x0 <= x <= x1:
                return float(z0 + (z1 - z0) * (x - x0) / max(x1 - x0, 1e-9))
        return float(pts[-1][1])
    return 0.0


def _calibrate_track_joint_heights(records, transforms, room_bounds=None, wall_inset=0.20):
    """Tự hiệu chỉnh chiều cao khớp gối/hông theo từng track khi vừa có frame thấy rõ chân vừa có frame bị che chân."""
    fe = site_events.floor_elevation_from(transforms)
    cam_models = {
        cid: (
            np.asarray(c['K'], float),
            np.asarray(c['R_world_to_camera'], float),
            np.asarray(c['t_world_to_camera'], float),
            -np.asarray(c['R_world_to_camera'], float).T @ np.asarray(c['t_world_to_camera'], float),
            np.linalg.inv(np.asarray(c['K'], float)),
        )
        for cid, c in (transforms.get('cameras') or {}).items()
    }
    # Gom mẫu rõ chân theo (camera, gần vị trí) hoặc theo detection_id trong các frame
    # Vì collect_people chạy trên records theo thứ tự thời gian, dùng stitching đơn giản theo vị trí hoặc chạy trên từng detection nếu đã gán _track_key
    # Ở đây gom tất cả các cặp (ankles_clear -> dz_knee, dz_hip) theo từng track ID tạm từ collect_people
    clear_samples = []
    occl_dets = []
    for rec in records:
        for d in rec.get('detections') or []:
            kp = d.get('_kp')
            if kp is None or d.get('_proj_src') is None:
                continue
            if d['_proj_src'] == 'ankles_clear' and d.get('xy'):
                clear_samples.append(d)
            elif d['_proj_src'] in ('knees3d', 'hips3d') and d.get('xy'):
                occl_dets.append(d)
    if len(clear_samples) < 3 or not occl_dets:
        return

    # Nhóm mẫu rõ chân theo track không gian (bán kính 1.2m) để ước lượng dz_knee / dz_hip cho từng người
    for d_occ in occl_dets:
        cid = d_occ.get('camera')
        model = cam_models.get(cid)
        if model is None:
            continue
        K, R, t, C, Ki = model
        ox, oy = d_occ['xy']
        nearby = [s for s in clear_samples if s.get('camera') == cid and np.hypot(s['xy'][0] - ox, s['xy'][1] - oy) <= 1.8]
        if len(nearby) < 3:
            continue
        src = d_occ['_proj_src']
        ids = (13, 14) if src == 'knees3d' else (11, 12)
        lo_dz, hi_dz = (0.35, 0.65) if src == 'knees3d' else (0.70, 1.15)
        dz_list = []
        for s in nearby:
            kp_arr = np.asarray(s['_kp'], float)
            if kp_arr.shape != (17, 3):
                continue
            vis = [i for i in ids if kp_arr[i, 2] >= 0.45]
            if not vis:
                continue
            uv = kp_arr[vis, :2].mean(0)
            ray = R.T @ (Ki @ np.array([uv[0], uv[1], 1.0]))
            horiz_norm2 = float(ray[0] ** 2 + ray[1] ** 2)
            if horiz_norm2 < 1e-9:
                continue
            ax, ay = s['xy']
            lam = ((ax - C[0]) * ray[0] + (ay - C[1]) * ray[1]) / horiz_norm2
            if lam <= 0.05:
                continue
            z_joint = C[2] + lam * ray[2]
            dz = z_joint - _floor_z_at(fe, ax, ay)
            if lo_dz <= dz <= hi_dz:
                dz_list.append(dz)
        if len(dz_list) < 3:
            continue
        dz_cal = float(np.median(dz_list))
        kp_occ = np.asarray(d_occ['_kp'], float)
        vis_occ = [i for i in ids if kp_occ[i, 2] >= 0.45]
        if not vis_occ:
            continue
        uv_occ = kp_occ[vis_occ, :2].mean(0)
        xy_new = site_events.project_rays_to_floor(
            [uv_occ], K, R, t, dist=None, floor_elevation=site_events.offset_floor_elevation(fe, dz_cal)
        )[0]
        if np.isfinite(xy_new).all():
            d_occ['xy'] = [float(xy_new[0]), float(xy_new[1])]


def collect_people(records, cam_polys=None, gate_m=1.6, keep_frames=8, room_bounds=None, wall_margin=1.0, wall_inset=0.20):
    """Người theo từng mẫu thời gian: hợp nhất (>=2 camera) + đơn lẻ (1 camera), kẹp gọn trong tường."""
    import cv2
    from scipy.optimize import linear_sum_assignment
    polys = {c: np.asarray(p, np.float32) for c, p in (cam_polys or {}).items()}

    def covered_by(x, y):
        return sum(cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for p in polys.values())

    min_cover = 0 if len(polys) <= 1 else 1
    rb = room_bounds

    def in_room(x, y):
        return rb is None or (rb[0] - wall_margin <= x <= rb[2] + wall_margin and rb[1] - wall_margin <= y <= rb[3] + wall_margin)
    ids, nxt = {}, [1]
    singles = {}

    def new_id():
        v = nxt[0]
        nxt[0] += 1
        return v

    frames = []
    for k, r in enumerate(records):
        people, used = [], set()
        for p in r.get('fused_people', []):
            if p.get('xy') is None:
                continue
            used.update(p.get('member_detection_ids', []))
            used.update(p.get('candidate_detection_ids', []))
            if not in_room(p['xy'][0], p['xy'][1]):
                continue
            pid = ids.setdefault(('f', p.get('id')), new_id())
            cx, cy = site_events.clamp_to_room(p['xy'][0], p['xy'][1], rb, inset=wall_inset)
            people.append(dict(id=pid, x=round(cx, 3), y=round(cy, 3), cams=list(p.get('member_cameras', []))))
        dets = [d for d in r.get('detections', []) if d.get('display_accepted') and d.get('detection_id') not in used
                and in_room(d['xy'][0], d['xy'][1]) and min_cover <= covered_by(d['xy'][0], d['xy'][1]) <= 1]
        keys = [key for key, (_, last) in singles.items() if k - last <= keep_frames]
        if dets and keys:
            cost = np.array([[np.hypot(d['xy'][0] - singles[key][0][0], d['xy'][1] - singles[key][0][1]) for key in keys] for d in dets])
            rows, cols = linear_sum_assignment(cost)
            match = {int(i): keys[j] for i, j in zip(rows, cols) if cost[i, j] <= gate_m}
        else:
            match = {}
        for i, d in enumerate(dets):
            key = match.get(i)
            if key is None:
                key = ('s', len(singles))
            singles[key] = ((float(d['xy'][0]), float(d['xy'][1])), k)
            pid = ids.setdefault(key, new_id())
            cx, cy = site_events.clamp_to_room(d['xy'][0], d['xy'][1], rb, inset=wall_inset)
            people.append(dict(id=pid, x=round(cx, 3), y=round(cy, 3), cams=[d['camera']]))
        frames.append(dict(t=round(r['time_seconds'], 3), people=people))
    seen = {}
    for fr in frames:
        for pr in fr['people']:
            seen[pr['id']] = seen.get(pr['id'], 0) + 1
    if len(frames) >= 4:
        for fr in frames:
            fr['people'] = [pr for pr in fr['people'] if seen[pr['id']] >= 3]
    return frames


def ensure_person_models(weights):
    if Path(weights).is_file() and (REPO / 'models' / 'resnet18-f37072fd.pth').is_file():
        return
    print('Tải model người của repo...', flush=True)
    subprocess.run([sys.executable, str(REPO / 'scripts' / 'download_person_models.py')], check=True, cwd=str(REPO))


def main():
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--frames', type=int, required=True)
    ap.add_argument('--weights', type=Path, default=REPO / 'models' / 'yolo11n-pose.pt')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--map', choices=['calibrated', 'fallback', 'repo'], default='calibrated')
    a = ap.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    dataset = RoomDataset(a.data_dir)
    ensure_person_models(a.weights)
    fps = dataset.cameras[0]['fps']

    from src.observations import collect
    from src.projection_pipeline import process
    try:
        from exhibitflow_gpu.floorplan._repo_patch import render_clean_floorplan
    except ImportError:
        from _repo_patch import render_clean_floorplan

    transforms, config = build_inputs(dataset, out)
    map_img = render_clean_floorplan(config)
    for name in ('global_2d_map.png', 'global_map.png'):
        if not cv2.imwrite(str(out / name), map_img):
            raise RuntimeError(f'Không ghi được {name}')

    collect(dataset, out, a.weights, dataset.manifest.get('pose_scales', [1280]), a.device, frame_count=a.frames)
    records = process(out)
    refined_path = out / 'transforms_refined.json'
    active_transforms = json.loads(refined_path.read_text(encoding='utf-8')) if refined_path.is_file() else transforms
    fe = site_events.floor_elevation_from(transforms)
    if fe is not None:
        active_transforms['floor_elevation'] = fe
    kp_by_id = {}
    po_path = out / 'pose_observations.json'
    if po_path.is_file():
        for po_rec in json.loads(po_path.read_text(encoding='utf-8')):
            for d in po_rec.get('detections') or []:
                if d.get('detection_id') and d.get('keypoints') is not None:
                    kp_by_id[d['detection_id']] = d['keypoints']
    _reproject_detections(
        records,
        active_transforms,
        config['rooms'][0]['polygon'],
        min_clearance=config['minimum_display_clearance_m'],
        keypoints_by_id=kp_by_id,
    )
    _calibrate_track_joint_heights(records, active_transforms, room_bounds=dataset.manifest.get('room_bounds'))
    if len(active_transforms.get('cameras') or {}) > 1:
        from src.fusion import fuse_and_track
        fuse_and_track(records, active_transforms, config['rooms'][0])
    for rec in records:
        for d in rec.get('detections') or []:
            d.pop('_kp', None)
            d.pop('_proj_src', None)
    save_json(out / 'projections.json', records)

    cams = []
    for c in dataset.cameras:
        base_cam = transforms['cameras'][c['id']]
        ref_cam = active_transforms['cameras'][c['id']]
        cams.append(dict(
            id=c['id'],
            center=base_cam['camera_center_world'][:2],
            fov=base_cam['visibility_polygon'],
            H=ref_cam['H_image_to_map'],
            K_map=base_cam['K'],
        ))
    T = config['T_map_to_canvas']
    cw, ch = config['canvas_size']
    bounds = [(0 - T[0][2]) / T[0][0], (ch - T[1][2]) / T[1][1], (cw - T[0][2]) / T[0][0], (0 - T[1][2]) / T[1][1]]
    rb = dataset.manifest.get('room_bounds')
    frames = site_events.stitch_ids(collect_people(
        records,
        {cid: c['visibility_polygon'] for cid, c in transforms['cameras'].items()},
        room_bounds=rb,
    ))
    frames = site_events.smooth_tracks(frames, room_bounds=rb)
    result = dict(
        room_id=config['rooms'][0]['id'],
        bounds=bounds,
        cameras=cams,
        fps=fps,
        frames=frames,
        map_source='calibrated',
        map=dict(file='global_2d_map.png', T=T, canvas=[cw, ch], metric='calibrated'),
    )
    if fe is not None:
        result['floor_elevation'] = fe
    save_json(out / 'site_result.json', result)
    print('SITE_RESULT_OK', len(frames), 'mau', result['map_source'], flush=True)


if __name__ == '__main__':
    main()

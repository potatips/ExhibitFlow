"""Chạy TRONG tiến trình con của một camera (xem exhibitflow_gpu/cam_worker.py, khoá cfg['setup']).

Tiến trình con áp bản vá cho đúng một camera:
  * ghi live.mp4 (video đã vẽ khung) và bỏ 3 dòng HUD;
  * đổi nhãn "ID n" trong live.mp4 sang ID CHUNG của map ghép (cùng một người = cùng một số ở mọi camera);
  * ghi phiếu bầu "ID cục bộ -> ID chung" ra <root>/id_votes.json khi chạy xong;
  * áp ngưỡng detector (det_conf) nếu có.
"""
import json
import re
from pathlib import Path


def _apply_det_conf(runner, conf):
    if conf is None:
        return
    det = getattr(getattr(getattr(runner, 'engine', None), 'M', None), 'detector', None)
    if det is None:
        return
    if hasattr(det, 'conf'):
        det.conf = float(conf)
    elif isinstance(getattr(det, 'kw', None), dict):
        det.kw['conf'] = float(conf)


def setup(args, cam):
    import exhibitflow_gpu.engine as eng_mod
    import exhibitflow_gpu.service as svc
    from exhibitflow_gpu.floorplan import calibration as site_events

    fe = args.get('floor_elevation')
    if fe is not None:
        mapper = site_events.floor_mapper(args['spec'], floor_elevation=fe)
    elif args.get('H'):
        mapper = site_events.homography_mapper(args['H'], args['spec']['K'], args['spec'].get('dist'))
    else:
        mapper = site_events.floor_mapper(args['spec'])
    lab = site_events.GlobalIdLabeler(
        args.get('frames') or [], mapper, args['fps'], tuple(args['wh']), gallery={}, room_bounds=args.get('room_bounds')
    )
    ids = dict(map={}, display_map={}, votes={})
    root = Path(args['root'])

    orig_run_video = svc.run_video

    def run_video(*a, **k):
        svc.RT['render_live'] = True
        prev_defer = svc.RT.get('render_live_defer_alarms')
        svc.RT['render_live_defer_alarms'] = bool(args.get('defer_alarms', True))
        runner = getattr(cam, 'runner', None)
        _apply_det_conf(runner, args.get('det_conf'))
        if runner is not None:
            runner.frame_projector = site_events.make_site_frame_projector(
                mapper, args['wh'], lambda: {int(k): int(v) for k, v in (ids.get('display_map') or ids.get('map') or {}).items()}
            )
        prev_cal = svc.RT.get('pose_gate_calibration')
        if args.get('spec') and args.get('room_bounds'):
            svc.RT['pose_gate_calibration'] = dict(
                spec=args['spec'],
                room_bounds=args.get('room_bounds'),
                floor_elevation=args.get('floor_elevation'),
            )
        try:
            return orig_run_video(*a, **k)
        finally:
            if prev_defer is None:
                svc.RT.pop('render_live_defer_alarms', None)
            else:
                svc.RT['render_live_defer_alarms'] = prev_defer
            if prev_cal is None:
                svc.RT.pop('pose_gate_calibration', None)
            else:
                svc.RT['pose_gate_calibration'] = prev_cal
            if runner is not None:
                runner.frame_projector = None
            try:
                root.mkdir(parents=True, exist_ok=True)
                (root / 'id_votes.json').write_text(json.dumps(ids['votes']), encoding='utf-8')
            except Exception:  # noqa: BLE001
                pass

    svc.run_video = run_video

    orig_render = eng_mod.render_live

    def render_live(ctx, p, *a, **k):
        ids['map'] = {}
        ids['display_map'] = {}
        try:
            h, w = p.work.shape[:2]
            recs_now = [dict(id=r['id'], box=r['box']) for r in (p.tracks or [])]
            ids['map'] = lab.labels(p.idx, recs_now, (w, h), image=p.work)
            ids['display_map'] = lab.display_map(recs_now, ids['map'])
            for tid, gid in ids['map'].items():
                v = ids['votes'].setdefault(str(int(tid)), {})
                v[str(gid)] = v.get(str(gid), 0) + 1
        except Exception:  # noqa: BLE001
            ids['map'] = {}
            ids['display_map'] = {}
        return orig_render(ctx, p, *a, **k)

    eng_mod.render_live = render_live

    orig_put = eng_mod.put_label

    def put_label(img, text, *a, **k):
        if isinstance(text, str) and text.startswith(('frame ', 'pipeline ', 'VLM queue')):
            return None
        gm = ids.get('display_map') or ids.get('map')
        if gm and isinstance(text, str):
            m = re.match(r'ID (\d+)(.*)$', text)
            if m and int(m.group(1)) in gm:
                text = f'ID {gm[int(m.group(1))]}' + m.group(2)
        return orig_put(img, text, *a, **k)

    eng_mod.put_label = put_label


def paint_promoted(live, tl, add, id_map=None, pad_frames=0, persist=True):
    """Vẽ lại khung ĐỎ + nhãn "ID n | TOUCHING" lên live.mp4 cho người bị cảnh báo."""
    import cv2
    from exhibitflow_gpu.common import encode_browser_mp4, put_label

    live = Path(live)
    if not add or not live.is_file():
        return False
    sev = {'STEALING': 3, 'HOLDING': 2, 'TOUCHING': 1}
    id_lookup = {int(k): int(v) for k, v in (id_map or {}).items()}
    person_key = lambda t: ('g', id_lookup[int(t)]) if int(t) in id_lookup else ('t', int(t))
    spans = []
    for a in add:
        beh = str(a.get('behavior') or 'touching').upper()
        raw_spans = a.get('spans')
        if not raw_spans:
            if a.get('start') is None or a.get('end') is None:
                continue
            raw_spans = [[a['start'], a['end']]]
        pkey = person_key(a['tid'])
        for s, e in raw_spans:
            s_i, e_i = int(s) - pad_frames, int(e) + pad_frames
            if e_i >= s_i:
                spans.append((pkey, s_i, e_i, beh))
    if not spans:
        return False
    frames = tl.get('frames') or {}
    tmp = live.with_name(live.stem + '.fused_tmp.mp4')
    cap = cv2.VideoCapture(str(live))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or float(tl.get('fps') or 25.0)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        if not out.isOpened():
            return False
        red, n = (0, 0, 255), 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frec = frames.get(str(n))
            if frec is None:
                frec = frames.get(n)
            for b in (frec or [[]])[0]:
                tid = int(b[0])
                pkey = person_key(tid)
                if persist:
                    hits = [s for s in spans if s[0] == pkey and s[1] <= n]
                else:
                    hits = [s for s in spans if s[0] == pkey and s[1] <= n <= s[2]]
                if not hits:
                    continue
                hit = max(hits, key=lambda s: sev.get(s[3], 0))
                x1, y1, x2, y2 = int(b[1] * W), int(b[2] * H), int(b[3] * W), int(b[4] * H)
                cv2.rectangle(img, (x1, y1), (x2, y2), red, 3)
                gid = id_lookup.get(tid, tid)
                put_label(img, f'ID {gid} | {hit[3]}', (x1, y1 - 4), (0, 0, 0), 0.5, fg=red)
            out.write(img)
            n += 1
        out.release()
    finally:
        cap.release()
    if n == 0:
        tmp.unlink(missing_ok=True)
        return False
    encode_browser_mp4(tmp, live)
    return True

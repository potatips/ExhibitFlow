"""Đối chiếu chéo camera sau khi mỗi camera đã chạy xong engine + VLM (song song hay tuần tự đều được).

Chính sách (EXHIBITFLOW_XCAM_POLICY): `person` (MẶC ĐỊNH: một camera báo bất thường thì người đó bị đánh dấu bất thường ở mọi camera,
không camera nào gỡ được) | `strict` | `normal` | `off`.
Mọi hàm ở đây là hàm thuần trên dữ liệu (dict), không đụng engine, nên kiểm thử được không cần GPU.
"""
import copy
import os

PAD_S = 1.0
GROUP_GAP_S = 2.0
MIN_CONF = float(os.environ.get('EXHIBITFLOW_XCAM_MIN_CONF', '0.5'))
SEEN_FRAC = 0.5
MIN_PIECE_S = 0.5
ANOMALY, NORMAL, CANDIDATE = 'ANOMALY', 'NORMAL', 'CANDIDATE'


def policy():
    p = (os.environ.get('EXHIBITFLOW_XCAM_POLICY') or 'person').strip().lower()
    return p if p in ('person', 'strict', 'normal', 'off') else 'person'


def _presence(tl, id_map):
    out = {}
    for f, v in (tl.get('frames') or {}).items():
        for b in v[0]:
            g = id_map.get(int(b[0]))
            if g is not None:
                out.setdefault(g, []).append(int(f))
    return {g: sorted(set(fs)) for g, fs in out.items()}


def _seen_frac(frames, f0, f1):
    n = f1 - f0 + 1
    if n <= 0:
        return 0.0
    return sum(1 for f in frames if f0 <= f <= f1) / n


def _events(cam, res, id_map):
    out = []
    for e in res.get('events') or []:
        tid = e.get('track_id')
        out.append(dict(cam=cam, id=e.get('event_id'), tid=tid, gid=id_map.get(int(tid)) if tid is not None else None,
                        t0=float(e.get('start_time_s') or 0), t1=float(e.get('end_time_s') or 0),
                        decision=e.get('decision'), art=e.get('artifact_id'), conf=e.get('vlm_confidence')))
    return out


def _strong(e):
    return e['decision'] == ANOMALY and (e['conf'] is None or e['conf'] >= MIN_CONF)


def _verdict(o, e, evs, pres, fps):
    if e['gid'] is None:
        return 'UNKNOWN_PERSON'
    near = [x for x in evs[o] if x['gid'] == e['gid'] and x['t0'] <= e['t1'] + PAD_S and x['t1'] >= e['t0'] - PAD_S]
    if any(_strong(x) for x in near):
        return ANOMALY
    if any(x['decision'] == NORMAL for x in near):
        return NORMAL
    if near:
        return CANDIDATE
    if _seen_frac(pres[o].get(e['gid'], []), int(e['t0'] * fps[o]), int(e['t1'] * fps[o])) >= SEEN_FRAC:
        return 'NO_CONTACT'
    return 'NOT_SEEN'


def fuse(cams, pol=None):
    """cams = {cam: dict(tl=timeline.json, res=result.json, id_map={ID cục bộ: ID chung})}."""
    pol = pol or policy()
    fused = {c: dict(res=copy.deepcopy(v['res']), drop=[], add=[]) for c, v in cams.items()}
    info = dict(policy=pol, cameras=sorted(cams), events=[], anomaly_persons=[], propagated=[])
    if pol == 'off' or len(cams) < 2:
        return fused, info
    pres = {c: _presence(v['tl'], v['id_map']) for c, v in cams.items()}
    evs = {c: _events(c, v['res'], v['id_map']) for c, v in cams.items()}
    fps = {c: float(v['tl'].get('fps') or 25.0) for c, v in cams.items()}
    if pol == 'person':
        return _propagate(cams, fused, info, evs, fps)
    todo = []
    for c, lst in evs.items():
        for e in lst:
            if e['decision'] != ANOMALY:
                continue
            verd = {o: _verdict(o, e, evs, pres, fps) for o in cams if o != c}
            agree = 1 + sum(1 for v in verd.values() if v == ANOMALY)
            against = sum(1 for v in verd.values() if v == NORMAL or (pol == 'strict' and v == 'NO_CONTACT'))
            status = ('confirmed' if agree > 1 else 'single_view') if against == 0 else ('confirmed_majority' if agree > against else 'conflict')
            todo.append(dict(e=e, cam=c, verd=verd, agree=agree, against=against, status=status))
    for t in todo:
        if t['status'] != 'single_view':
            continue
        for u in todo:
            e, f = t['e'], u['e']
            if u['status'] == 'conflict' and u['cam'] == t['cam'] and f['gid'] == e['gid'] and f['art'] == e['art'] and e['gid'] is not None \
                    and e['t0'] <= f['t1'] + GROUP_GAP_S and e['t1'] >= f['t0'] - GROUP_GAP_S:
                t['status'], t['verd'] = 'conflict', dict(u['verd'].items())
                break
    for t in todo:
        e, c, verd, agree, against, status = t['e'], t['cam'], t['verd'], t['agree'], t['against'], t['status']
        others = ', '.join(f'{o}: {v}' for o, v in sorted(verd.items()))
        note = {'confirmed': f'Confirmed by {agree}/{len(cams)} cameras', 'confirmed_majority': f'Majority camera agreement ({agree}/{len(cams)})',
                'single_view': 'Confirmed by single camera', 'conflict': f'Not confirmed by other cameras ({others}): needs review'}[status]
        info['events'].append(dict(cam=c, event_id=e['id'], person=e['gid'], artifact=e['art'], t0=e['t0'], t1=e['t1'], status=status,
                                   agree=agree, against=against, verdicts=verd))
        res = fused[c]['res']
        for ev in res.get('events') or []:
            if ev.get('event_id') != e['id']:
                continue
            ev['xcam'] = dict(status=status, agree=agree, against=against, verdicts=verd, person=e['gid'])
            if status == 'conflict':
                ev['decision'], ev['behavior'] = CANDIDATE, 'uncertain'
            ev['vlm_evidence'] = f"[{note}] {ev.get('vlm_evidence') or ''}".strip()
        if status == 'conflict':
            res['alerts'] = [a for a in (res.get('alerts') or []) if a.get('event_id') != e['id']]
            fused[c]['drop'].append((e['tid'], e['art'], int(e['t0'] * fps[c]) - 1, int(e['t1'] * fps[c]) + 1))
    for c, v in fused.items():
        res = v['res']
        s = res.get('summary')
        if isinstance(s, dict):
            by = {}
            for a in res.get('alerts') or []:
                ev = next((x for x in res.get('events') or [] if x.get('event_id') == a.get('event_id')), {})
                b = ev.get('behavior') or a.get('behavior') or 'touching'
                by[b] = by.get(b, 0) + 1
            s['n_alerts'], s['alerts_by_behavior'], s['has_anomaly'] = len(res.get('alerts') or []), by, bool(res.get('alerts'))
    return fused, info


_SEVERITY = {'stealing': 3, 'holding': 2, 'touching': 1}


def _frame(t, fps):
    return int(round(float(t) * float(fps)))


def _next_event_id(res, tag):
    ids = [q.get('event_id') for q in (res.get('events') or [])]
    if all(isinstance(i, int) for i in ids):
        return (max(ids) + 1) if ids else 0
    return f'xcam-{tag}-{len(ids)}'


def _local_tid_for_gid(tl, id_map, gid, f0, f1):
    frames = tl.get('frames') or {}
    counts = {}
    for fk, v in frames.items():
        fi = int(fk)
        if fi < f0 or fi > f1:
            continue
        for b in (v or [[]])[0]:
            tid = int(b[0])
            mapped = id_map.get(tid) if tid in id_map else id_map.get(str(tid))
            if mapped == gid:
                counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        return None, 0
    best = max(counts, key=counts.get)
    return best, counts[best]


def _span_set(item, t0, t1, fps):
    f0, f1 = _frame(t0, fps), _frame(t1, fps)
    item['start_time_s'], item['end_time_s'] = t0, t1
    item['start_frame'], item['end_frame'] = f0, f1
    return f0, f1


def _trim_source_event(res, out, e, u0, u1, fps):
    ev = next((q for q in res.get('events') or [] if q.get('event_id') == e['id']), None)
    if ev is None:
        return
    original = copy.deepcopy(ev)
    at = next(k for k, q in enumerate(res['events']) if q is ev)
    pieces = [ev]
    note = '[Trimmed to cross-camera overlap]'
    if u0 - e['t0'] > MIN_PIECE_S:
        head = copy.deepcopy(original)
        head['event_id'] = _next_event_id(res, f"{e['id']}-h")
        _span_set(head, e['t0'], u0, fps)
        head['decision'], head['behavior'], head['alarm_spans'] = CANDIDATE, 'uncertain', []
        head['vlm_evidence'] = f"{note} {head.get('vlm_evidence') or ''}".strip()
        pieces.insert(0, head)
    if e['t1'] - u1 > MIN_PIECE_S:
        tail = copy.deepcopy(original)
        tail['event_id'] = _next_event_id(res, f"{e['id']}-t")
        _span_set(tail, u1, e['t1'], fps)
        tail['decision'], tail['behavior'], tail['alarm_spans'] = CANDIDATE, 'uncertain', []
        tail['vlm_evidence'] = f"{note} {tail.get('vlm_evidence') or ''}".strip()
        pieces.append(tail)
    f0, f1 = _span_set(ev, u0, u1, fps)
    ev['alarm_spans'] = [dict(start_frame=f0, end_frame=f1, start_time_s=u0, end_time_s=u1)]
    res['events'][at:at + 1] = pieces
    beh = ev.get('behavior') or 'touching'
    for al in res.get('alerts') or []:
        if al.get('event_id') == ev.get('event_id'):
            al.update(alarm_start_frame=f0, alarm_end_frame=f1, alarm_start_time_s=u0, alarm_end_time_s=u1)
    out['drop'].append((e['tid'], e['art'], _frame(e['t0'], fps) - 1, _frame(e['t1'], fps) + 1))
    out['add'].append(dict(tid=e['tid'], behavior=beh, conf=e['conf'], artifact_id=ev.get('artifact_id'),
                           hand=ev.get('hand'), start=f0, end=f1, evidence=ev.get('vlm_evidence'),
                           spans=[[f0, f1]]))


def _raise_window_exact(cams, out, info, o, res, x, src_cam, src_e, u0, u1, fps):
    ev = next((q for q in res.get('events') or [] if q.get('event_id') == x['id']), None)
    if ev is None:
        return False
    a, b = max(x['t0'], u0), min(x['t1'], u1)
    if b <= a:
        return False
    src_res = cams[src_cam]['res']
    source = next((q for q in src_res.get('events') or [] if q.get('event_id') == src_e['id']), {})
    src_alert = next((q for q in src_res.get('alerts') or [] if q.get('event_id') == src_e['id']), {})
    beh, was = source.get('behavior') or 'touching', ev.get('decision')
    original = copy.deepcopy(ev)
    at = next(k for k, q in enumerate(res['events']) if q is ev)
    pieces = [ev]
    if a - x['t0'] > MIN_PIECE_S:
        head = copy.deepcopy(original)
        _span_set(head, x['t0'], a, fps)
        ev['event_id'] = _next_event_id(res, f"{x['id']}-x")
        pieces.insert(0, head)
    if x['t1'] - b > MIN_PIECE_S:
        tail = copy.deepcopy(original)
        _span_set(tail, b, x['t1'], fps)
        tail['event_id'] = _next_event_id(res, f"{x['id']}-y")
        pieces.append(tail)
    f0, f1 = _span_set(ev, a, b, fps)
    ev['alarm_spans'] = [dict(start_frame=f0, end_frame=f1, start_time_s=a, end_time_s=b)]
    res['events'][at:at + 1] = pieces
    ev['decision'], ev['behavior'], ev['vlm_confidence'] = ANOMALY, beh, src_e['conf']
    ev['xcam'] = dict(status='propagated', source_cam=src_cam, source_event=src_e['id'], person=src_e['gid'], previous=was)
    ev['vlm_evidence'] = f"[Flagged as anomalous ({beh}) by camera {src_cam}; previously in this camera: {was}] {ev.get('vlm_evidence') or ''}".strip()
    alert = dict(src_alert, event_id=ev['event_id'], track_id=x['tid'], artifact_id=ev.get('artifact_id'), behavior=beh,
                 confidence=src_e['conf'], evidence=ev['vlm_evidence'], task=ev.get('task'),
                 alarm_start_frame=f0, alarm_end_frame=f1, alarm_start_time_s=a, alarm_end_time_s=b, onset_source='xcam')
    res['alerts'] = [q for q in (res.get('alerts') or []) if q.get('event_id') != ev['event_id']] + [alert]
    out['add'].append(dict(tid=x['tid'], behavior=beh, conf=src_e['conf'], artifact_id=ev.get('artifact_id'),
                           hand=ev.get('hand'), start=f0, end=f1, evidence=ev['vlm_evidence'], spans=[[f0, f1]]))
    info['propagated'].append(dict(person=src_e['gid'], source_cam=src_cam, source_event=src_e['id'],
                                   cam=o, event_id=ev['event_id'], was=was, t0=a, t1=b))
    return True


def _add_synthesized_event(cams, out, info, o, res, tid, src_cam, src_e, u0, u1, fps):
    src_res = cams[src_cam]['res']
    source = next((q for q in src_res.get('events') or [] if q.get('event_id') == src_e['id']), {})
    src_alert = next((q for q in src_res.get('alerts') or [] if q.get('event_id') == src_e['id']), {})
    beh = source.get('behavior') or 'touching'
    f0, f1 = _frame(u0, fps), _frame(u1, fps)
    eid = _next_event_id(res, f'{src_cam}-{src_e["id"]}')
    evid = f"[Flagged as anomalous ({beh}) by camera {src_cam}; previously in this camera: NO_CONTACT]"
    ev = dict(
        event_id=eid, track_id=tid, artifact_id=None, hand=None,
        start_frame=f0, end_frame=f1, start_time_s=u0, end_time_s=u1,
        decision=ANOMALY, behavior=beh, vlm_confidence=src_e['conf'], vlm_evidence=evid,
        task=None, alarm_spans=[dict(start_frame=f0, end_frame=f1, start_time_s=u0, end_time_s=u1)],
        alarm_onset_source='xcam',
        xcam=dict(status='propagated', source_cam=src_cam, source_event=src_e['id'], person=src_e['gid'], previous='NO_CONTACT'),
    )
    res.setdefault('events', []).append(ev)
    alert = dict(src_alert, event_id=eid, track_id=tid, artifact_id=None, behavior=beh,
                 confidence=src_e['conf'], evidence=evid, task=None,
                 alarm_start_frame=f0, alarm_end_frame=f1, alarm_start_time_s=u0, alarm_end_time_s=u1, onset_source='xcam')
    res.setdefault('alerts', []).append(alert)
    out['add'].append(dict(tid=tid, behavior=beh, conf=src_e['conf'], artifact_id=None, hand=None,
                           start=f0, end=f1, evidence=evid, spans=[[f0, f1]]))
    info['propagated'].append(dict(person=src_e['gid'], source_cam=src_cam, source_event=src_e['id'],
                                   cam=o, event_id=eid, was='NO_CONTACT', t0=u0, t1=u1))


def _cluster_strong(strong):
    clusters = []
    for c, e in sorted(strong, key=lambda item: (item[1]['gid'], item[1]['t0'])):
        placed = False
        for cl in clusters:
            if cl[0][1]['gid'] != e['gid']:
                continue
            if any(e['t0'] <= ce['t1'] + PAD_S and e['t1'] >= ce['t0'] - PAD_S for _, ce in cl):
                cl.append((c, e))
                placed = True
                break
        if not placed:
            clusters.append([(c, e)])
    return clusters


def _propagate(cams, fused, info, evs, fps):
    strong = [(c, e) for c, lst in evs.items() for e in lst if _strong(e) and e['gid'] is not None]
    persons = {e['gid'] for _, e in strong}
    raised_keys = set()
    for cluster in _cluster_strong(strong):
        gid = cluster[0][1]['gid']
        g_t0 = min(e['t0'] for _, e in cluster)
        g_t1 = max(e['t1'] for _, e in cluster)
        strong_cams = {c for c, _ in cluster}

        def _rep_key(item):
            c, e = item
            ev = next((q for q in cams[c]['res'].get('events') or [] if q.get('event_id') == e['id']), {})
            return (_SEVERITY.get(ev.get('behavior') or 'touching', 0), e['conf'] if e['conf'] is not None else 1.0, -e['t0'])

        src_cam, src_e = max(cluster, key=_rep_key)
        matched = {}
        cam_spans = {}
        for c in strong_cams:
            cevs = [e for cc, e in cluster if cc == c]
            matched[c] = cevs
            cam_spans[c] = (min(e['t0'] for e in cevs), max(e['t1'] for e in cevs))
        for o in cams:
            if o in strong_cams:
                continue
            hits = [x for x in evs[o] if x['decision'] != ANOMALY and x['gid'] == gid and min(x['t1'], g_t1) > max(x['t0'], g_t0)]
            if hits:
                matched[o] = hits
                cam_spans[o] = (min(x['t0'] for x in hits), max(x['t1'] for x in hits))
        if len(cam_spans) >= 2:
            inter_0 = max(s[0] for s in cam_spans.values())
            inter_1 = min(s[1] for s in cam_spans.values())
            u0, u1 = (inter_0, inter_1) if inter_1 > inter_0 else (g_t0, g_t1)
        else:
            u0, u1 = g_t0, g_t1
        for o in cams:
            res = fused[o]['res']
            if o in strong_cams:
                for e in matched[o]:
                    if abs(u0 - e['t0']) > 1e-6 or abs(u1 - e['t1']) > 1e-6:
                        _trim_source_event(res, fused[o], e, u0, u1, fps[o])
            elif o in matched:
                any_raised = False
                for x in matched[o]:
                    key = (o, x['id'])
                    if key in raised_keys:
                        continue
                    if _raise_window_exact(cams, fused[o], info, o, res, x, src_cam, src_e, u0, u1, fps[o]):
                        raised_keys.add(key)
                        any_raised = True
                if not any_raised:
                    f0, f1 = _frame(u0, fps[o]), _frame(u1, fps[o])
                    tid, cnt = _local_tid_for_gid(cams[o]['tl'], cams[o]['id_map'], gid, f0, f1)
                    if tid is not None and cnt > 0:
                        _add_synthesized_event(cams, fused[o], info, o, res, tid, src_cam, src_e, u0, u1, fps[o])
            else:
                f0, f1 = _frame(u0, fps[o]), _frame(u1, fps[o])
                tid, cnt = _local_tid_for_gid(cams[o]['tl'], cams[o]['id_map'], gid, f0, f1)
                if tid is not None and cnt > 0:
                    _add_synthesized_event(cams, fused[o], info, o, res, tid, src_cam, src_e, u0, u1, fps[o])
    info['anomaly_persons'] = sorted(persons)
    for c, v in fused.items():
        res = v['res']
        s = res.get('summary')
        if isinstance(s, dict):
            by = {}
            for a in res.get('alerts') or []:
                by[a.get('behavior') or 'touching'] = by.get(a.get('behavior') or 'touching', 0) + 1
            s['n_alerts'], s['alerts_by_behavior'], s['has_anomaly'] = len(res.get('alerts') or []), by, bool(res.get('alerts'))
        res['anomaly_persons'] = sorted(persons)
    return fused, info


def add_promoted_alerts(tl, add):
    return dict(tl, alerts=list(tl.get('alerts') or []) + list(add or [])) if add else tl


def drop_demoted_alerts(tl, drop):
    if not drop:
        return tl
    keep = []
    for a in tl.get('alerts') or []:
        bad = any(int(a['tid']) == int(t) and (art is None or a.get('artifact_id') in (None, art)) and a['start'] <= f1 and a['end'] >= f0
                  for t, art, f0, f1 in drop)
        if not bad:
            keep.append(a)
    return dict(tl, alerts=keep)

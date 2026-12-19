"""Đối chiếu chéo camera (exhibitflow_gpu.floorplan.site_fusion): thuần dữ liệu, không cần GPU."""
import os

from exhibitflow_gpu.floorplan import site_fusion as sf

FPS = 10.0


def cam(events, tids, n=100):
    frames = {str(f): [[[t, .1, .1, .2, .2, 0] for t in tids], []] for f in range(n)}
    res = dict(events=[dict(event_id=i, track_id=t, artifact_id=1, start_time_s=a, end_time_s=b, decision=d, behavior='touching' if d == 'ANOMALY' else 'normal',
                            vlm_confidence=c, vlm_evidence=None) for i, t, a, b, d, c in events],
               alerts=[dict(event_id=i, track_id=t) for i, t, a, b, d, c in events if d == 'ANOMALY'],
               summary=dict(n_alerts=0, alerts_by_behavior={}, has_anomaly=False))
    return dict(tl=dict(fps=FPS, frames=frames, alerts=[dict(tid=t, artifact_id=1, start=int(a * FPS), end=int(b * FPS)) for i, t, a, b, d, c in events if d == 'ANOMALY']), res=res)


def decisions(f, c):
    return [e['decision'] for e in f[c]['res']['events']]


def test_conflict_demotes_to_candidate():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1, 3, 'NORMAL', 0.0)], [5]), id_map={5: 7})
    f, info = sf.fuse(dict(A=a, B=b), 'strict')
    assert decisions(f, 'A') == ['CANDIDATE'] and f['A']['res']['alerts'] == [] and f['A']['res']['summary']['has_anomaly'] is False
    assert decisions(f, 'B') == ['NORMAL'] and f['A']['drop'] and info['events'][0]['status'] == 'conflict'
    assert 'needs review' in f['A']['res']['events'][0]['vlm_evidence']
    assert a['res']['events'][0]['decision'] == 'ANOMALY'
    assert sf.drop_demoted_alerts(a['tl'], f['A']['drop'])['alerts'] == []


def test_both_anomaly_confirmed():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1.5, 3.5, 'ANOMALY', .99)], [5]), id_map={5: 7})
    f, info = sf.fuse(dict(A=a, B=b), 'strict')
    assert decisions(f, 'A') == ['ANOMALY'] and decisions(f, 'B') == ['ANOMALY'] and {e['status'] for e in info['events']} == {'confirmed'}


def test_weak_anomaly_is_not_support():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1, 3, 'ANOMALY', 0.0)], [5]), id_map={5: 7})
    _, info = sf.fuse(dict(A=a, B=b), 'strict')
    assert next(e for e in info['events'] if e['cam'] == 'A')['status'] == 'single_view'


def test_other_camera_does_not_see_person_keeps_anomaly():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([], [9], n=100), id_map={9: 8})
    f, info = sf.fuse(dict(A=a, B=b), 'strict')
    assert decisions(f, 'A') == ['ANOMALY'] and info['events'][0]['status'] == 'single_view'


def test_no_contact_counts_only_in_strict():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([], [5]), id_map={5: 7})
    assert decisions(sf.fuse(dict(A=a, B=b), 'strict')[0], 'A') == ['CANDIDATE']
    assert decisions(sf.fuse(dict(A=a, B=b), 'normal')[0], 'A') == ['ANOMALY']
    assert decisions(sf.fuse(dict(A=a, B=b), 'off')[0], 'A') == ['ANOMALY']


def test_adjacent_segments_share_the_conflict():
    a = dict(cam([(0, 2, 0.5, 1.5, 'ANOMALY', .99), (1, 2, 2.0, 4.0, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 2.0, 4.0, 'NORMAL', 0.0)], [5], n=100), id_map={5: 7})
    b['tl']['frames'] = {k: v for k, v in b['tl']['frames'].items() if int(k) >= 15}
    f, _ = sf.fuse(dict(A=a, B=b), 'strict')
    assert decisions(f, 'A') == ['CANDIDATE', 'CANDIDATE']


def test_person_policy_propagates_anomaly_to_other_camera():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1.2, 3.2, 'NORMAL', 0.0), (1, 6, 1.2, 3.2, 'NORMAL', 0.0)], [5, 6]), id_map={5: 7, 6: 8})
    f, info = sf.fuse(dict(A=a, B=b), 'person')
    assert decisions(f, 'B') == ['ANOMALY', 'NORMAL']
    assert f['B']['res']['events'][0]['xcam']['status'] == 'propagated' and f['B']['res']['summary']['has_anomaly']
    assert [al['track_id'] for al in f['B']['res']['alerts']] == [5] and f['B']['add'][0]['tid'] == 5
    assert info['anomaly_persons'] == [7] and decisions(f, 'A') == ['ANOMALY']
    assert b['res']['events'][0]['decision'] == 'NORMAL'
    assert sf.add_promoted_alerts(b['tl'], f['B']['add'])['alerts'][0]['behavior'] == 'touching'


def test_person_policy_ignores_weak_anomaly_and_no_overlap():
    a = dict(cam([(0, 2, 1, 3, 'ANOMALY', 0.0)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1, 3, 'NORMAL', 0.0)], [5]), id_map={5: 7})
    assert decisions(sf.fuse(dict(A=a, B=b), 'person')[0], 'B') == ['NORMAL']
    a2 = dict(cam([(0, 2, 1, 3, 'ANOMALY', .99)], [2]), id_map={2: 7})
    b2 = dict(cam([(0, 5, 8, 9, 'NORMAL', 0.0)], [5]), id_map={5: 7})
    f2, _ = sf.fuse(dict(A=a2, B=b2), 'person')
    assert decisions(f2, 'B') == ['NORMAL', 'ANOMALY']
    assert f2['B']['res']['events'][1]['xcam']['previous'] == 'NO_CONTACT'
    assert (f2['B']['res']['events'][1]['start_time_s'], f2['B']['res']['events'][1]['end_time_s']) == (1, 3)
    b3 = dict(cam([(0, 5, 8, 9, 'NORMAL', 0.0)], [5]), id_map={5: 7})
    b3['tl']['frames'] = {k: v for k, v in b3['tl']['frames'].items() if int(k) >= 75}
    assert decisions(sf.fuse(dict(A=a2, B=b3), 'person')[0], 'B') == ['NORMAL']


def test_default_policy_is_person():
    old = os.environ.pop('EXHIBITFLOW_XCAM_POLICY', None)
    try:
        assert sf.policy() == 'person'
    finally:
        if old is not None:
            os.environ['EXHIBITFLOW_XCAM_POLICY'] = old


def test_person_policy_only_raises_the_time_of_the_touch():
    a = dict(cam([(0, 2, 0.0, 7.5, 'CANDIDATE', .4)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 7.0, 10.0, 'ANOMALY', .9)], [5]), id_map={5: 7})
    f, info = sf.fuse(dict(A=a, B=b), 'person')
    got = [(e['decision'], e['start_time_s'], e['end_time_s']) for e in f['A']['res']['events']]
    assert got == [('CANDIDATE', 0.0, 7.0), ('ANOMALY', 7.0, 7.5)], got
    assert len({e['event_id'] for e in f['A']['res']['events']}) == 2
    assert [al['alarm_start_time_s'] for al in f['A']['res']['alerts']] == [7.0]
    assert f['A']['add'][0]['spans'] == [[70, 75]] and info['propagated'][0]['t0'] == 7.0
    assert a['res']['events'][0]['end_time_s'] == 7.5


def test_person_policy_keeps_both_sides_of_a_short_touch():
    a = dict(cam([(0, 2, 0.0, 9.0, 'NORMAL', 0.0)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 4.0, 5.0, 'ANOMALY', .9)], [5]), id_map={5: 7})
    f, _ = sf.fuse(dict(A=a, B=b), 'person')
    got = [(e['decision'], e['start_time_s'], e['end_time_s']) for e in f['A']['res']['events']]
    assert got == [('NORMAL', 0.0, 4.0), ('ANOMALY', 4.0, 5.0), ('NORMAL', 5.0, 9.0)], got
    assert len({e['event_id'] for e in f['A']['res']['events']}) == 3


def test_person_policy_trims_the_end_when_the_touch_is_first():
    a = dict(cam([(0, 2, 2.0, 9.0, 'CANDIDATE', .4)], [2]), id_map={2: 7})
    b = dict(cam([(0, 5, 1.0, 4.0, 'ANOMALY', .9)], [5]), id_map={5: 7})
    f, _ = sf.fuse(dict(A=a, B=b), 'person')
    got = [(e['decision'], e['start_time_s'], e['end_time_s']) for e in f['A']['res']['events']]
    assert got == [('ANOMALY', 2.0, 4.0), ('CANDIDATE', 4.0, 9.0)], got
    assert len({e['event_id'] for e in f['A']['res']['events']}) == 2


def test_person_policy_intersects_both_cameras_and_trims_source():
    fps30 = 30.0
    frames = {str(f): [[[3, .1, .1, .2, .2, 0]], []] for f in range(300)}
    c2_res = dict(
        events=[
            dict(event_id=1, track_id=3, artifact_id=26, start_time_s=2.767, end_time_s=4.633,
                 start_frame=83, end_frame=139, decision='CANDIDATE', behavior='uncertain',
                 vlm_confidence=None, vlm_evidence='walking', alarm_spans=[]),
            dict(event_id=2, track_id=3, artifact_id=26, start_time_s=4.633, end_time_s=9.967,
                 start_frame=139, end_frame=299, decision='ANOMALY', behavior='touching',
                 vlm_confidence=None, vlm_evidence='pressing',
                 alarm_spans=[dict(start_frame=139, end_frame=299, start_time_s=4.633, end_time_s=9.967)]),
        ],
        alerts=[dict(event_id=2, track_id=3, artifact_id=26, behavior='touching',
                     alarm_start_frame=139, alarm_end_frame=299, alarm_start_time_s=4.633, alarm_end_time_s=9.967)],
        summary=dict(n_alerts=1, alerts_by_behavior={'touching': 1}, has_anomaly=True),
    )
    c1_res = dict(
        events=[
            dict(event_id=2, track_id=3, artifact_id=26, start_time_s=5.467, end_time_s=9.567,
                 start_frame=164, end_frame=287, decision='NORMAL', behavior='normal',
                 vlm_confidence=None, vlm_evidence='no contact', alarm_spans=[]),
        ],
        alerts=[],
        summary=dict(n_alerts=0, alerts_by_behavior={}, has_anomaly=False),
    )
    c2 = dict(tl=dict(fps=fps30, frames=frames, alerts=[dict(tid=3, artifact_id=26, start=139, end=299)]),
              res=c2_res, id_map={3: 2})
    c1 = dict(tl=dict(fps=fps30, frames=frames, alerts=[]), res=c1_res, id_map={3: 2})
    f, info = sf.fuse(dict(C1=c1, C2=c2), 'person')
    for cname in ('C1', 'C2'):
        al = f[cname]['res']['alerts']
        assert len(al) == 1 and (al[0]['alarm_start_frame'], al[0]['alarm_end_frame']) == (164, 287), (cname, al)
        anom = [e for e in f[cname]['res']['events'] if e['decision'] == 'ANOMALY']
        assert len(anom) == 1 and (anom[0]['start_frame'], anom[0]['end_frame']) == (164, 287), (cname, anom)
        assert anom[0]['alarm_spans'] == [dict(start_frame=164, end_frame=287, start_time_s=5.467, end_time_s=9.567)]
        tl_new = sf.add_promoted_alerts(sf.drop_demoted_alerts(dict(C1=c1, C2=c2)[cname]['tl'], f[cname]['drop']), f[cname]['add'])
        assert len(tl_new['alerts']) == 1 and (tl_new['alerts'][0]['start'], tl_new['alerts'][0]['end']) == (164, 287)
    cand = [e for e in f['C2']['res']['events'] if e['decision'] == 'CANDIDATE']
    assert any((e['start_time_s'], e['end_time_s']) == (2.767, 4.633) for e in cand)
    assert info['propagated'][0]['t0'] == 5.467 and info['propagated'][0]['t1'] == 9.567


def test_person_policy_no_contact_fallback_paints_both_cameras():
    c2 = dict(cam([(0, 3, 4.0, 7.0, 'ANOMALY', .9)], [3]), id_map={3: 2})
    c1 = dict(cam([], [5]), id_map={5: 2})
    f, info = sf.fuse(dict(C1=c1, C2=c2), 'person')
    assert decisions(f, 'C1') == ['ANOMALY'] and decisions(f, 'C2') == ['ANOMALY']
    assert f['C1']['res']['events'][0]['xcam']['previous'] == 'NO_CONTACT'
    assert (f['C1']['res']['events'][0]['start_time_s'], f['C1']['res']['events'][0]['end_time_s']) == (4.0, 7.0)
    assert info['propagated'][0]['was'] == 'NO_CONTACT'


def test_person_policy_out_of_fov_keeps_source_only():
    c2 = dict(cam([(0, 3, 4.0, 7.0, 'ANOMALY', .9)], [3]), id_map={3: 2})
    c1 = dict(cam([], [9]), id_map={9: 8})
    f, info = sf.fuse(dict(C1=c1, C2=c2), 'person')
    assert decisions(f, 'C2') == ['ANOMALY'] and decisions(f, 'C1') == []
    assert f['C1']['res']['alerts'] == [] and info['propagated'] == []


def test_paint_promoted_paints_exact_frames_and_cleans_source():
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    from exhibitflow_gpu.floorplan import site_live

    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / 'live.mp4'
        W, H = 160, 120
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (W, H))
        for _ in range(20):
            wr.write(np.full((H, W, 3), 80, dtype=np.uint8))
        wr.release()
        tl = dict(
            fps=10.0,
            frames={str(i): [[[3, 0.25, 0.25, 0.5, 0.75, 0]], []] for i in range(20)},
        )
        ok = site_live.paint_promoted(vid, tl, [dict(tid=3, behavior='touching', spans=[[5, 10]])], id_map={3: 2}, persist=False)
        assert ok is True
        cap = cv2.VideoCapture(str(vid))
        red_counts = []
        while True:
            ret, img = cap.read()
            if not ret:
                break
            red_counts.append(int(((img[:, :, 2] > 180) & (img[:, :, 1] < 60) & (img[:, :, 0] < 60)).sum()))
        cap.release()
        assert len(red_counts) == 20
        assert all(c > 200 for c in red_counts[5:11]), red_counts
        assert all(c == 0 for c in red_counts[:5] + red_counts[11:]), red_counts


def test_paint_promoted_persists_red_box_and_highest_severity_across_id_switch():
    import tempfile
    from pathlib import Path
    import cv2
    import numpy as np
    import exhibitflow_gpu.common as common_mod
    from exhibitflow_gpu.floorplan import site_live

    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / 'live.mp4'
        W, H = 160, 120
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (W, H))
        for _ in range(20):
            wr.write(np.full((H, W, 3), 80, dtype=np.uint8))
        wr.release()
        # Local track switches from tid=3 (frames 0..11) to tid=9 (frames 12..19), both mapped to gid=2
        frames = {
            str(i): ([[[3, 0.25, 0.25, 0.5, 0.75, 0]], []] if i < 12 else [[[9, 0.25, 0.25, 0.5, 0.75, 0]], []])
            for i in range(20)
        }
        tl = dict(fps=10.0, frames=frames)
        labels = []
        orig_put_label = common_mod.put_label
        common_mod.put_label = lambda img, text, *a, **k: (labels.append(text), orig_put_label(img, text, *a, **k))[1]
        try:
            ok = site_live.paint_promoted(
                vid,
                tl,
                [
                    dict(tid=3, behavior='stealing', spans=[[5, 8]]),
                    dict(tid=3, behavior='touching', spans=[[9, 14]]),
                ],
                id_map={3: 2, 9: 2},
            )
        finally:
            common_mod.put_label = orig_put_label

        assert ok is True
        cap = cv2.VideoCapture(str(vid))
        red_counts = []
        while True:
            ret, img = cap.read()
            if not ret:
                break
            red_counts.append(int(((img[:, :, 2] > 180) & (img[:, :, 1] < 60) & (img[:, :, 0] < 60)).sum()))
        cap.release()
        assert len(red_counts) == 20
        assert all(c == 0 for c in red_counts[:5]), red_counts
        assert all(c > 200 for c in red_counts[5:]), red_counts
        assert len(labels) == 15
        assert all(lbl == 'ID 2 | STEALING' for lbl in labels), labels


def test_render_live_defer_alarms_skips_red_and_redraw_in_writer():
    from types import SimpleNamespace
    import numpy as np
    import exhibitflow_gpu.engine as eng

    written, hooked = [], []

    class DummyWriter:
        def write(self, frame):
            written.append(frame.copy())

    ctx = SimpleNamespace(
        get_scene_snapshot=lambda idx: (np.zeros((120, 160), dtype=bool), [], {}, None),
        board=SimpleNamespace(
            active=lambda idx, hold, persist=True: {2: {'behavior': 'touching'}},
            alarms=[{'tid': 2}],
            flagged={2: {'behavior': 'touching'}},
        ),
        fps=10.0,
        last_alarm_n=0,
        rt={
            'alarm_show_sec': 3.0,
            'alarm_persist': True,
            'render_live_defer_alarms': True,
            'render_live': True,
            'realtime': False,
            'frame_hook': lambda c, pkt, vis, meta: hooked.append(vis.copy()),
        },
        sink_times=[0.0, 0.1],
        pause_overlap=lambda a, b: 0.0,
        mode='parallel',
        dropped=[],
        vlm=SimpleNamespace(pending=lambda: 0),
        writer=DummyWriter(),
        live_size=(160, 120),
        live_prev=None,
    )
    pkt1 = SimpleNamespace(idx=0, work=np.full((120, 160, 3), 80, dtype=np.uint8),
                           tracks=[{'id': 2, 'box': [30, 20, 70, 100]}], states=[], redraw=False)
    pkt2 = SimpleNamespace(idx=0, work=np.full((120, 160, 3), 80, dtype=np.uint8),
                           tracks=[{'id': 2, 'box': [30, 20, 70, 100]}], states=[], redraw=True)
    eng.render_live(ctx, pkt1, 10.0)
    eng.render_live(ctx, pkt2, 10.0)
    assert len(hooked) == 2 and len(written) == 1
    red_hook = int(((hooked[0][:, :, 2] > 180) & (hooked[0][:, :, 1] < 60) & (hooked[0][:, :, 0] < 60)).sum())
    red_written = int(((written[0][:, :, 2] > 180) & (written[0][:, :, 1] < 60) & (written[0][:, :, 0] < 60)).sum())
    assert red_hook > 200 and red_written == 0, (red_hook, red_written)

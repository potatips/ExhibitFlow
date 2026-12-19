"""Quy tắc "chạm chỉ tính từ lúc đứng lại" (exhibitflow_gpu.still_gate): thuần dữ liệu, không cần GPU."""
from exhibitflow_gpu import still_gate as sg

FPS = 10.0


def data(xs, events, behavior='touching'):
    frames = {str(f): [[[3, (x - 20) / 1000, .1, (x + 20) / 1000, .2, 0]], []] for f, x in enumerate(xs)}
    tl = dict(fps=FPS, width=1000, height=1000, frames=frames,
              alerts=[dict(tid=3, artifact_id=1, start=a, end=b, behavior=behavior) for a, b in events])
    res = dict(events=[dict(event_id=i, track_id=3, artifact_id=1, start_frame=a, end_frame=b, start_time_s=a / FPS, end_time_s=b / FPS,
                            decision='ANOMALY', behavior=behavior, vlm_confidence=.9, vlm_evidence=None) for i, (a, b) in enumerate(events)],
               alerts=[dict(event_id=i, track_id=3, behavior=behavior, alarm_start_frame=a, alarm_end_frame=b, alarm_start_time_s=a / FPS,
                            alarm_end_time_s=b / FPS) for i, (a, b) in enumerate(events)],
               summary=dict(n_alerts=len(events), alerts_by_behavior={}, has_anomaly=True))
    return res, tl


WALK_THEN_STAND = [100 + 3 * min(f, 40) for f in range(80)]


def test_walking_past_is_only_a_candidate():
    res, tl = data(WALK_THEN_STAND, [(2, 27)])
    new, ntl = sg.apply(res, tl)
    assert [e['decision'] for e in new['events']] == ['CANDIDATE'] and new['alerts'] == [] and ntl['alerts'] == []
    assert new['summary']['has_anomaly'] is False
    assert res['events'][0]['decision'] == 'ANOMALY' and len(tl['alerts']) == 1


def test_alarm_starts_when_the_person_stops():
    res, tl = data(WALK_THEN_STAND, [(10, 70)])
    new, ntl = sg.apply(res, tl)
    assert [e['decision'] for e in new['events']] == ['CANDIDATE', 'ANOMALY']
    head, touch = new['events']
    assert head['end_frame'] == touch['start_frame'] and 36 <= touch['start_frame'] <= 48, touch['start_frame']
    assert head['event_id'] != touch['event_id'] and new['alerts'][0]['event_id'] == touch['event_id']
    assert new['alerts'][0]['alarm_start_frame'] == touch['start_frame'] == ntl['alerts'][0]['start']


def test_standing_still_and_other_behaviours_are_unchanged():
    res, tl = data([500] * 60, [(0, 50)])
    assert sg.apply(res, tl)[0]['events'] == res['events']
    res, tl = data(WALK_THEN_STAND, [(2, 27)], behavior='stealing')
    assert sg.apply(res, tl)[0]['events'] == res['events']


def test_missing_track_data_keeps_the_engine_decision():
    res, tl = data(WALK_THEN_STAND, [(2, 27)])
    assert sg.apply(res, dict(tl, frames={}))[0]['events'] == res['events']


def test_syncs_vlm_tasks_and_track_summary_on_full_downgrade():
    res, tl = data(WALK_THEN_STAND, [(2, 27)])
    res['events'][0]['task'] = 'seg_000_id3_ex1_f2-27'
    res['vlm_tasks'] = [{'task': 'seg_000_id3_ex1_f2-27', 'track_id': 3, 'decision': 'ANOMALY', 'label': 'touching', 'evidence': 'orig'}]
    res['track_summary'] = {'3': {'behavior': 'touching', 'n_tasks': 1}}
    new, _ = sg.apply(res, tl)
    assert new['vlm_tasks'][0]['decision'] == 'CANDIDATE'
    assert new['vlm_tasks'][0]['label'] == 'uncertain'
    assert sg.NOTE in new['vlm_tasks'][0]['evidence']
    assert new['track_summary']['3']['behavior'] == 'uncertain'

    # Split event (CANDIDATE head + ANOMALY tail) keeps vlm_tasks as touching
    res2, tl2 = data(WALK_THEN_STAND, [(10, 70)])
    res2['events'][0]['task'] = 'seg_000_id3_ex1_f10-70'
    res2['vlm_tasks'] = [{'task': 'seg_000_id3_ex1_f10-70', 'track_id': 3, 'decision': 'ANOMALY', 'label': 'touching', 'evidence': 'orig'}]
    res2['track_summary'] = {'3': {'behavior': 'touching', 'n_tasks': 1}}
    new2, _ = sg.apply(res2, tl2)
    assert new2['vlm_tasks'][0]['decision'] == 'ANOMALY'
    assert new2['vlm_tasks'][0]['label'] == 'touching'
    assert new2['track_summary']['3']['behavior'] == 'touching'


def test_short_span_walking_downgrades_and_short_span_standing_still_keeps_anomaly():
    # Short 5-frame span while walking (WALK_THEN_STAND) must NOT be skipped (-1); must downgrade to CANDIDATE
    res_walk, tl_walk = data(WALK_THEN_STAND, [(10, 14)])
    new_walk, ntl_walk = sg.apply(res_walk, tl_walk)
    assert [e['decision'] for e in new_walk['events']] == ['CANDIDATE']
    assert new_walk['alerts'] == [] and ntl_walk['alerts'] == []

    # Short 5-frame span while genuinely standing still inside a longer still window must stay ANOMALY
    res_still, tl_still = data([500] * 60, [(20, 24)])
    new_still, ntl_still = sg.apply(res_still, tl_still)
    assert [e['decision'] for e in new_still['events']] == ['ANOMALY']
    assert len(new_still['alerts']) == 1 and len(ntl_still['alerts']) == 1

    # still_from_tracks on pixel-space ctx.tracks must match still_from behavior
    tracks_walk = {f: [{'id': 3, 'box': [x - 20.0, 100.0, x + 20.0, 200.0]}] for f, x in enumerate(WALK_THEN_STAND)}
    assert sg.still_from_tracks(tracks_walk, FPS, 3, 10, 14) is None
    tracks_still = {f: [{'id': 3, 'box': [480.0, 100.0, 520.0, 200.0]}] for f in range(60)}
    assert sg.still_from_tracks(tracks_still, FPS, 3, 20, 24) == 20


def test_online_still_gate_prevents_live_board_alarm_when_walking():
    import threading
    from types import SimpleNamespace
    from exhibitflow_gpu.engine import VideoRun

    class DummyBoard:
        def __init__(self):
            self.alarms = []

        def add(self, item):
            self.alarms.append(item)

    def make_vr(xs):
        vr = VideoRun.__new__(VideoRun)
        vr.fps = FPS
        vr.last_frame = len(xs) - 1
        vr.tracks = {f: [{'id': 3, 'box': [x - 20.0, 100.0, x + 20.0, 200.0]}] for f, x in enumerate(xs)}
        vr.pending_clips = {}
        vr.pending_clips_lock = threading.Lock()
        vr.board = DummyBoard()
        vr.rt = {}
        vr.inter = SimpleNamespace(
            tasks=[{
                'task_id': 't1',
                'tid': 3,
                'artifact_ids': [1],
                'window': [5, 25],
                'samples': [10, 12, 14],
                'events': [{'start_frame': 10, 'end_frame': 16, 'contact_frames': [10, 12, 14]}],
            }]
        )
        return vr

    task = {'task_id': 't1', 'tid': 3, 'segment': 'seg_000'}
    rec_walk = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.9, 'contact_frames': [1, 2, 3]}, 't_done': 1.0}
    vr_walk = make_vr(WALK_THEN_STAND)
    VideoRun.on_vlm_result(vr_walk, task, rec_walk)
    assert rec_walk['decision'] == 'CANDIDATE'
    assert vr_walk.board.alarms == []

    rec_still = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.9, 'contact_frames': [1, 2, 3]}, 't_done': 1.0}
    vr_still = make_vr([500] * 60)
    VideoRun.on_vlm_result(vr_still, task, rec_still)
    assert rec_still['decision'] == 'ANOMALY'
    assert len(vr_still.board.alarms) == 1


def test_online_still_gate_activates_pending_alarm_when_visitor_keeps_standing():
    import threading
    from types import SimpleNamespace
    from exhibitflow_gpu.engine import VideoRun

    class DummyBoard:
        def __init__(self):
            self.alarms = []

        def add(self, item):
            self.alarms.append(item)

    # Walking until f=20, then standing still f=20..59
    xs = [100 + 8 * min(f, 20) for f in range(60)]
    vr = VideoRun.__new__(VideoRun)
    vr.fps = FPS
    vr.last_frame = 24
    vr.tracks = {f: [{'id': 3, 'box': [x - 20.0, 100.0, x + 20.0, 200.0]}] for f, x in enumerate(xs[:25])}
    vr.pending_clips = {}
    vr.pending_clips_lock = threading.Lock()
    vr._pending_still_alarms = []
    vr._pending_still_lock = threading.Lock()
    vr.board = DummyBoard()
    vr.rt = {}
    ev = {'start_frame': 5, 'end_frame': 22, 'contact_frames': [10, 15, 22]}
    vr.inter = SimpleNamespace(
        tasks=[{
            'task_id': 't1',
            'tid': 3,
            'artifact_ids': [1],
            'window': [0, 22],
            'samples': [10, 15, 22],
            'events': [ev],
        }]
    )

    task = {'task_id': 't1', 'tid': 3, 'segment': 'seg_000'}
    rec = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.9, 'contact_frames': [1, 2]}, 't_done': 1.0}
    VideoRun.on_vlm_result(vr, task, rec)
    assert rec['decision'] == 'CANDIDATE'
    assert vr.board.alarms == []
    assert len(vr._pending_still_alarms) == 1

    # Advance frames while visitor stands still and event extends
    for f in range(25, 38):
        vr.last_frame = f
        vr.tracks[f] = [{'id': 3, 'box': [xs[f] - 20.0, 100.0, xs[f] + 20.0, 200.0]}]
        ev['end_frame'] = f
        VideoRun._flush_pending_still_alarms(vr, f)

    assert rec['decision'] == 'ANOMALY'
    assert len(vr.board.alarms) == 1
    assert vr.board.alarms[0]['behavior'] == 'touching'
    assert vr._pending_still_alarms == []


def test_expired_pending_still_alarm_emits_candidate_clip_and_hook():
    import threading
    from types import SimpleNamespace
    from exhibitflow_gpu.engine import VideoRun

    hook_calls = []
    exported = []

    vr = VideoRun.__new__(VideoRun)
    vr.fps = FPS
    vr.last_frame = 24
    vr.tracks = {f: [{'id': 3, 'box': [x - 20.0, 100.0, x + 20.0, 200.0]}] for f, x in enumerate(WALK_THEN_STAND[:25])}
    vr.pending_clips = {'t1': {'gdir': '/tmp/unused', 'frames': []}}
    vr.pending_clips_lock = threading.Lock()
    vr._clip_exec = None
    vr._pending_still_alarms = []
    vr._pending_still_lock = threading.Lock()
    vr.board = SimpleNamespace(add=lambda _item: None)
    vr.rt = {'alert_hook': lambda _vr, task, rec, beh, conf: hook_calls.append((task['task_id'], rec['decision'], beh, conf))}
    vr._export_alert_clip = lambda snap, dec, beh: exported.append((dec, beh))
    vr.inter = SimpleNamespace(
        tasks=[{
            'task_id': 't1',
            'tid': 3,
            'artifact_ids': [1],
            'window': [5, 24],
            'samples': [10, 15, 20],
            'events': [{'start_frame': 5, 'end_frame': 24, 'contact_frames': [10, 15, 20]}],
        }]
    )

    task = {'task_id': 't1', 'tid': 3, 'segment': 'seg_000'}
    rec = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.9, 'contact_frames': [1, 2]}, 't_done': 1.0}
    VideoRun.on_vlm_result(vr, task, rec)
    assert len(vr._pending_still_alarms) == 1
    VideoRun._flush_pending_still_alarms(vr, 24, force_expire=True)
    VideoRun.drain_clips(vr)
    assert vr._pending_still_alarms == []
    assert exported == [('CANDIDATE', 'uncertain')]
    assert hook_calls == [('t1', 'CANDIDATE', 'uncertain', 0.9)]


def test_select_peak_samples_preserves_f_post_when_peak_interior():
    import numpy as np
    from types import SimpleNamespace
    import exhibitflow_gpu.interaction as ei

    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    store = SimpleNamespace(oldest=lambda: 0, get=lambda f: frame if 67 <= f <= 120 else None)
    ctx = SimpleNamespace(Sst=1.0, fps=24.0, store=store, tracks={}, artifact_by_id={})
    g = {
        'tid': 6,
        'artifact_ids': [19],
        'start': 91,
        'end': 120,
        'peak': 107,
        'window': [67, 120],
        'events': [{'contact_frames': list(range(91, 121))}],
    }
    samples = ei._select_peak_samples(ctx, g, 67, 120, n_seq=5)
    assert len(samples) == 5
    assert 107 in samples
    assert samples[-1] == 120


def test_vlm_disabled_still_exports_null_vlm_clip_and_prompt_validates():
    import numpy as np
    from types import SimpleNamespace
    import exhibitflow_gpu.interaction as ei
    from exhibitflow_gpu import runner as er, settings as es, vlm as evlm

    exported_tasks = []
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    ctx = SimpleNamespace(
        exp='exp',
        key='cam1',
        dir=SimpleNamespace(__truediv__=lambda self, other: self),
        fps=24.0,
        Sst=1.0,
        last_frame=30,
        rt={'vlm_enabled': False, 'export_alert_clips': True},
        store=SimpleNamespace(oldest=lambda: 0, get=lambda f: frame if 0 <= f <= 30 else None),
        tracks={f: [{'id': 1, 'box': [50.0, 20.0, 120.0, 160.0]}] for f in range(31)},
        artifact_by_id={1: {'id': 1, 'box': [125.0, 40.0, 160.0, 140.0]}},
        art=SimpleNamespace(contours={1: []}),
        vlm=SimpleNamespace(is_null=False, async_export=False, spec={}, submit=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError('should not submit to VLM'))),
        export_null_vlm_clip=lambda task: exported_tasks.append(task),
        on_vlm_result=lambda *_a, **_kw: None,
        pending_clips={},
    )
    inter = ei.OnlineInteraction(ctx)
    g = {
        'tid': 1,
        'artifact_ids': [1],
        'start': 10,
        'end': 25,
        'peak': 18,
        'window': [5, 30],
        'events': [{'eid': 0, 'start_frame': 10, 'end_frame': 25, 'contact_frames': [15, 18, 20]}],
        'missing': False,
    }
    # Stub prepare_task_for_vlm so no disk write is needed
    orig_prep = ei.prepare_task_for_vlm
    try:
        ei.prepare_task_for_vlm = lambda _ctx, grp, async_export=False: {
            'task_id': f"exp/cam1/{grp['name']}",
            'segment': grp['name'],
            'tid': grp['tid'],
            'artifact_ids': list(grp['artifact_ids']),
            't_emit': 1.0,
        }
        inter._submit(g)
    finally:
        ei.prepare_task_for_vlm = orig_prep

    assert g['vlm_status'] == 'skipped_vlm_disabled'
    assert len(exported_tasks) == 1

    # Prompt template validation and hoisted split
    tmpl = er.validate_prompt(es.PROMPT_TEMPLATE)
    rendered = tmpl.format(n=6, dt=0.23, tid=6, before_note='Image 1 is BEFORE.\n')
    new_prompt, new_sys = evlm._split_hoisted_prompt(rendered, es.SYSTEM_PROMPT, missing=False)
    assert 'Important rules:' in new_sys
    assert 'Answer JSON only' in new_prompt


def test_site_max_seconds_unlimited_and_missing_samples_and_prompts():
    import numpy as np
    from types import SimpleNamespace
    import exhibitflow_gpu.interaction as ei
    from exhibitflow_gpu import runner as er, settings as es, vlm as evlm
    from worker import runtime as wr

    # 1. SITE_MAX_SECONDS defaults to None (unlimited) unless EXHIBITFLOW_SITE_MAX_SECONDS > 0
    assert wr.SITE_MAX_SECONDS is None

    # 2. _select_missing_samples picks 1 pre/contact frame + 2 AFTER-missing frames
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    store = SimpleNamespace(oldest=lambda: 0, get=lambda f: frame if 251 <= f <= 298 else None)
    tracks = {
        f: [{'id': 1, 'box': [200.0 + max(0, f - 280) * 2, 50.0, 260.0 + max(0, f - 280) * 2, 170.0]}]
        for f in range(251, 299)
    }
    ctx = SimpleNamespace(
        Sst=1.0,
        fps=29.97,
        store=store,
        tracks=tracks,
        artifact_by_id={14: {'id': 14, 'box': [230.0, 60.0, 250.0, 100.0]}},
    )
    g_miss = {
        'tid': 1,
        'artifact_ids': [14],
        'start': 280,
        'end': 298,
        'peak': 292,
        'window': [251, 298],
        'missing': True,
    }
    msamples = ei._select_missing_samples(ctx, g_miss, 251, 298, n_seq=3)
    assert len(msamples) == 3
    assert 298 in msamples
    assert sum(1 for f in msamples if f >= 280) >= 2

    # 3. Prompt checks: no "low resolution" in touching prompt; missing prompt formats cleanly
    assert 'low resolution' not in es.PROMPT_TEMPLATE.lower()
    assert 'low resolution' not in es.SYSTEM_PROMPT.lower()
    mtmpl = er.validate_prompt(es.MISSING_PROMPT_TEMPLATE)
    mrendered = mtmpl.format(n=4, dt=0.33, tid=1, before_note=es.BEFORE_NOTE)
    m_prompt, m_sys = evlm._split_hoisted_prompt(mrendered, es.MISSING_SYSTEM_PROMPT, missing=True)
    assert 'FINAL frame' in m_sys
    assert 'Answer JSON only' in m_prompt


def test_online_still_gate_ignores_stopping_after_event_ends():
    import threading
    from types import SimpleNamespace
    from exhibitflow_gpu.engine import VideoRun

    hook_calls = []
    # Visitor walks during f=0..18 (event f=5..16), then stops still at f=19..55 AFTER event ended
    xs = [100 + 8 * min(f, 19) for f in range(56)]
    vr = VideoRun.__new__(VideoRun)
    vr.fps = FPS
    vr.last_frame = 20
    vr.tracks = {f: [{'id': 8, 'box': [x - 20.0, 100.0, x + 20.0, 200.0]}] for f, x in enumerate(xs[:21])}
    vr.pending_clips = {}
    vr.pending_clips_lock = threading.Lock()
    vr._clip_exec = None
    vr._pending_still_alarms = []
    vr._pending_still_lock = threading.Lock()
    vr.board = SimpleNamespace(alarms=[], add=lambda item: vr.board.alarms.append(item))
    vr.rt = {'alert_hook': lambda _vr, task, rec, beh, conf: hook_calls.append((task['task_id'], rec['decision'], beh))}
    vr.inter = SimpleNamespace(
        tasks=[{
            'task_id': 't_walk_post_stop',
            'tid': 8,
            'artifact_ids': [5],
            'window': [0, 16],
            'samples': [8, 12, 16],
            'events': [{'start_frame': 5, 'end_frame': 16, 'contact_frames': [8, 12, 16]}],
        }]
    )

    task = {'task_id': 't_walk_post_stop', 'tid': 8, 'segment': 'seg_005'}
    rec = {'status': 'ok', 'label': 'touching', 'parsed': {'label': 'touching', 'confidence': 0.9, 'contact_frames': [1, 2]}, 't_done': 1.0}
    VideoRun.on_vlm_result(vr, task, rec)
    assert rec['decision'] == 'CANDIDATE'
    assert vr.board.alarms == []

    # Advance frames with visitor standing still AFTER event end (f=21..55); event end stays at 16
    for f in range(21, 56):
        vr.last_frame = f
        vr.tracks[f] = [{'id': 8, 'box': [xs[f] - 20.0, 100.0, xs[f] + 20.0, 200.0]}]
        VideoRun._flush_pending_still_alarms(vr, f)

    VideoRun.drain_clips(vr)
    assert rec['decision'] == 'CANDIDATE'
    assert vr.board.alarms == []
    assert vr._pending_still_alarms == []
    assert hook_calls == [('t_walk_post_stop', 'CANDIDATE', 'uncertain')]

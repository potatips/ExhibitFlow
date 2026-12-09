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

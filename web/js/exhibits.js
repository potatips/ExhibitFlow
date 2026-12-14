"use strict";
/* Thống kê dừng chân theo hiện vật, để quản lý bảo tàng sắp xếp trưng bày. Chỉ là thống kê: không liên quan cảnh báo hành vi.
 * Một khách "dừng" khi đi chậm hơn STILL (m/s) trong phạm vi REACH (m) trước hiện vật; tính cho hiện vật GẦN NHẤT.
 * Ước tính: hệ thống không biết hướng nhìn. Module thuần: window.EFExhibits (trình duyệt) và module.exports (Node.js). */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root && typeof root === "object") root.EFExhibits = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const REACH = 1.5, STILL = 0.35, MIN_STOP = 1.0;

  /* frames = [{t, people:[{id,x,y}]}] (mét), exhibits = [{id, label, pedestal, x, y}] */
  function stats(frames, exhibits, opts) {
    const o = { reach: REACH, still: STILL, minStop: MIN_STOP, ...(opts || {}) };
    const tracks = new Map();
    for (const f of frames || []) for (const p of f.people || []) {
      if (!tracks.has(p.id)) tracks.set(p.id, []);
      tracks.get(p.id).push([f.t, p.x, p.y]);
    }
    const stay = new Map((exhibits || []).map((e) => [e.id, new Map()]));     // hiện vật -> (khách -> giây)
    for (const [pid, q] of tracks) {
      for (let k = 1; k < q.length; k++) {
        const dt = q[k][0] - q[k - 1][0];
        if (!(dt > 0) || dt > 1) continue;
        const a = q[Math.max(0, k - 2)], b = q[Math.min(q.length - 1, k + 2)];
        if (Math.hypot(b[1] - a[1], b[2] - a[2]) / Math.max(1e-6, b[0] - a[0]) >= o.still) continue;
        let best = null, dist = o.reach;
        for (const e of exhibits || []) {
          const d = Math.hypot(q[k][1] - e.x, q[k][2] - e.y);
          if (d <= dist) { dist = d; best = e.id; }
        }
        if (best !== null) stay.get(best).set(pid, (stay.get(best).get(pid) || 0) + dt);
      }
    }
    const visitors = tracks.size;
    const rows = (exhibits || []).map((e) => {
      const who = [...stay.get(e.id)].filter(([, s]) => s >= o.minStop);
      const total = who.reduce((m, [, s]) => m + s, 0);
      return {
        id: e.id, label: e.label || "", pedestal: !!e.pedestal,
        visitors: who.map(([p]) => p).sort((a, b) => a - b),
        share: visitors ? who.length / visitors : 0,
        totalSec: total, avgSec: who.length ? total / who.length : 0,
      };
    }).sort((a, b) => b.totalSec - a.totalSec || a.id - b.id);
    return { visitors, rows };
  }

  function kind(row) {
    if (row.pedestal || /pedestal|display|case|plinth/i.test(row.label)) return "Pedestal";
    return /paint|picture|frame/i.test(row.label) ? "Wall painting" : row.label || "Exhibit";
  }

  function level(row, rows) {
    if (!row.totalSec) return "No stops yet";
    return rows.length && row.totalSec >= rows[0].totalSec ? "Most attention" : "Visited";
  }

  function mergeIntervals(intervals) {
    if (!intervals || !intervals.length) return [];
    const sorted = intervals
      .filter((iv) => Number.isFinite(iv[0]) && Number.isFinite(iv[1]) && iv[1] > iv[0])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (!sorted.length) return [];
    const merged = [[sorted[0][0], sorted[0][1]]];
    for (let i = 1; i < sorted.length; i++) {
      const prev = merged[merged.length - 1];
      if (sorted[i][0] <= prev[1]) {
        if (sorted[i][1] > prev[1]) prev[1] = sorted[i][1];
      } else {
        merged.push([sorted[i][0], sorted[i][1]]);
      }
    }
    return merged;
  }

  /* Fallback: aggregate dwell and concurrent frames from camera interaction events */
  function fromEvents(events, exhibits, opts) {
    const o = { minStop: MIN_STOP, totalVisitors: 0, frameStep: 0.5, ...(opts || {}) };
    const list = Array.isArray(exhibits) ? exhibits : [];
    const exById = new Map(list.map((e) => [e.id, e]));
    const stayIntervals = new Map(list.map((e) => [e.id, new Map()]));
    const allTracks = new Set();
    let minStart = Infinity;
    let maxEnd = -Infinity;

    for (const ev of events || []) {
      if (!ev) continue;
      const tid = ev.track != null ? ev.track : ev.track_id;
      const aid = ev.art != null ? ev.art : ev.artifact_id;
      const s = Number(ev.start != null ? ev.start : ev.start_time_s);
      const en = Number(ev.end != null ? ev.end : ev.end_time_s);
      if (tid == null || !Number.isFinite(s) || !Number.isFinite(en) || en <= s) continue;
      allTracks.add(tid);
      if (!stayIntervals.has(aid)) continue;
      if (s < minStart) minStart = s;
      if (en > maxEnd) maxEnd = en;
      const byTrack = stayIntervals.get(aid);
      if (!byTrack.has(tid)) byTrack.set(tid, []);
      byTrack.get(tid).push([s, en]);
    }

    const visitors = Math.max(Number(o.totalVisitors) || 0, allTracks.size);
    const mergedEntries = [];

    const rows = list
      .map((e) => {
        const byTrack = stayIntervals.get(e.id);
        const who = [];
        for (const [tid, rawIvs] of byTrack) {
          const merged = mergeIntervals(rawIvs);
          const sec = merged.reduce((acc, iv) => acc + (iv[1] - iv[0]), 0);
          if (sec >= o.minStop) {
            who.push([tid, sec]);
          }
          for (const iv of merged) {
            mergedEntries.push({ aid: e.id, tid, x: e.x, y: e.y, start: iv[0], end: iv[1] });
          }
        }
        const total = who.reduce((m, [, s]) => m + s, 0);
        return {
          id: e.id,
          label: e.label || "",
          pedestal: !!e.pedestal,
          visitors: who.map(([p]) => p).sort((a, b) => a - b),
          share: visitors ? who.length / visitors : 0,
          totalSec: total,
          avgSec: who.length ? total / who.length : 0,
        };
      })
      .sort((a, b) => b.totalSec - a.totalSec || a.id - b.id);

    const frames = [];
    if (mergedEntries.length && Number.isFinite(minStart) && Number.isFinite(maxEnd) && maxEnd > minStart) {
      const span = maxEnd - minStart;
      const step = Math.max(o.frameStep > 0 ? o.frameStep : 0.5, span / 1200);
      for (let t = minStart; t <= maxEnd + 1e-6; t += step) {
        const ts = +t.toFixed(3);
        const people = [];
        for (let i = 0; i < mergedEntries.length; i++) {
          const m = mergedEntries[i];
          if (ts >= m.start && ts <= m.end && exById.has(m.aid)) {
            people.push({ id: m.tid, x: m.x, y: m.y, exhibitId: m.aid });
          }
        }
        if (people.length) frames.push({ t: ts, people });
      }
    }

    return { visitors, rows, frames };
  }

  return { REACH, STILL, MIN_STOP, stats, fromEvents, kind, level };
});

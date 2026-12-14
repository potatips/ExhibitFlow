"use strict";
/* ============================================================================
 * ExhibitFlow Exhibit Layout Recommender
 * Universal module: window.EFLayoutRec (browser) and module.exports (Node.js)
 *
 * Detects uneven visitor concentration across exhibits (overcrowded hotspots
 * and clustered hot exhibits vs. under-visited / zero-stop exhibits) and
 * proposes actionable rearrangement recommendations:
 *  1. swap     — Interleave Hot <-> Cold exhibits to distribute crowds
 *  2. relocate — Move an overcrowded exhibit into an underutilized dead zone
 *  3. spread   — Add viewing clearance & directional signage around hotspots
 * ============================================================================ */
(function (root, factory) {
  let exLib = null;
  if (typeof module === "object" && module.exports) {
    try {
      exLib = require("./exhibits.js");
    } catch (_) {
      exLib = null;
    }
  } else if (root && root.EFExhibits) {
    exLib = root.EFExhibits;
  }
  const api = factory(exLib);
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root && typeof root === "object") {
    root.EFLayoutRec = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function (EFExhibits) {
  const DEFAULT_CLUSTER_DIST_M = 3.5;
  const DEFAULT_CLUSTER_DIST_NORM = 0.28;
  const MIN_CROWD_CONCURRENT = 2;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function exhibitDisplayType(ex) {
    const label = (ex && (ex.label || ex.name)) || "";
    if ((ex && ex.pedestal) || /pedestal|display|case|plinth/i.test(label)) return "pedestal";
    if (/paint|picture|frame/i.test(label)) return "wall";
    return "other";
  }

  function exhibitKind(ex) {
    const label = (ex && (ex.label || ex.name)) || "";
    if (EFExhibits && typeof EFExhibits.kind === "function") {
      return EFExhibits.kind({ label, pedestal: !!(ex && ex.pedestal) });
    }
    if ((ex && ex.pedestal) || /pedestal|display|case|plinth/i.test(label)) return "Pedestal";
    return /paint|picture|frame/i.test(label) ? "Wall painting" : label || "Exhibit";
  }

  function computeConcurrency(frames, exhibits, reach) {
    const list = Array.isArray(exhibits) ? exhibits : [];
    const frs = Array.isArray(frames) ? frames : [];
    const peak = new Map(list.map((e) => [e.id, 0]));
    const crowdSec = new Map(list.map((e) => [e.id, 0]));
    if (!list.length || !frs.length) return { peak, crowdSec };

    const dts = [];
    for (let i = 1; i < frs.length; i++) {
      const dt = frs[i].t - frs[i - 1].t;
      if (dt > 0 && dt <= 1) dts.push(dt);
    }
    dts.sort((a, b) => a - b);
    const fallbackDt = dts.length ? dts[Math.floor(dts.length / 2)] : 0.2;

    for (let i = 0; i < frs.length; i++) {
      const f = frs[i];
      const people = f && Array.isArray(f.people) ? f.people : [];
      if (!people.length) continue;

      let dt = i > 0 ? f.t - frs[i - 1].t : fallbackDt;
      if (!(dt > 0) || dt > 1) dt = fallbackDt;

      const seen = new Set();
      const counts = new Map();
      for (let pIdx = 0; pIdx < people.length; pIdx++) {
        const p = people[pIdx];
        if (!p || p.id == null || seen.has(p.id)) continue;
        seen.add(p.id);
        let bestId = null;
        if (p.exhibitId != null && peak.has(p.exhibitId)) {
          bestId = p.exhibitId;
        } else {
          let bestDist = reach;
          for (let eIdx = 0; eIdx < list.length; eIdx++) {
            const ex = list[eIdx];
            const d = Math.hypot(p.x - ex.x, p.y - ex.y);
            if (d <= bestDist) {
              bestDist = d;
              bestId = ex.id;
            }
          }
        }
        if (bestId !== null) {
          counts.set(bestId, (counts.get(bestId) || 0) + 1);
        }
      }

      for (const [eid, cnt] of counts) {
        if (cnt > (peak.get(eid) || 0)) peak.set(eid, cnt);
        if (cnt >= MIN_CROWD_CONCURRENT) {
          crowdSec.set(eid, (crowdSec.get(eid) || 0) + dt);
        }
      }
    }

    return { peak, crowdSec };
  }

  function giniCoefficient(values) {
    const arr = Array.isArray(values) ? values.map((v) => Math.max(0, Number(v) || 0)) : [];
    const n = arr.length;
    if (n <= 1) return 0;
    const sum = arr.reduce((a, b) => a + b, 0);
    if (sum <= 0) return 0;
    let absDiffSum = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        absDiffSum += Math.abs(arr[i] - arr[j]);
      }
    }
    const rawGini = absDiffSum / (2 * n * sum);
    const normGini = rawGini / ((n - 1) / n);
    return clamp(normGini, 0, 1);
  }

  function resolveRoomDiag(bounds, exhibits, isMetric) {
    if (Array.isArray(bounds) && bounds.length === 4) {
      const diag = Math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]);
      if (diag > 1e-6) return diag;
    }
    if (Array.isArray(exhibits) && exhibits.length >= 2) {
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (let i = 0; i < exhibits.length; i++) {
        const e = exhibits[i];
        if (e.x < minX) minX = e.x;
        if (e.x > maxX) maxX = e.x;
        if (e.y < minY) minY = e.y;
        if (e.y > maxY) maxY = e.y;
      }
      const diag = Math.hypot(maxX - minX, maxY - minY);
      if (diag > 1e-6) return diag;
    }
    return isMetric ? 10 : Math.SQRT2;
  }

  function formatDist(dist, roomDiag, isMetric) {
    if (isMetric) return `${dist.toFixed(1)} m`;
    const pct = Math.round((dist / Math.max(roomDiag, 1e-6)) * 100);
    return `${pct}% map span`;
  }

  function formatCoord(x, y, isMetric) {
    if (isMetric) return `(${x.toFixed(1)}, ${y.toFixed(1)}) m`;
    return `(${Math.round(x * 100)}%, ${Math.round(y * 100)}%)`;
  }

  function minDistToSet(target, list) {
    let best = Infinity;
    for (let i = 0; i < list.length; i++) {
      const d = Math.hypot(target.x - list[i].x, target.y - list[i].y);
      if (d < best) best = d;
    }
    return best;
  }

  function recommend(input, opts) {
    const src = input || {};
    const o = opts || {};
    const isMetric = src.isMetric !== false;
    const reach = o.reach > 0 ? o.reach : isMetric ? 1.5 : 0.12;
    const still = o.still > 0 ? o.still : isMetric ? 0.35 : 0.03;
    const minStop = o.minStop > 0 ? o.minStop : 1.0;
    const clusterDist =
      o.clusterDist > 0 ? o.clusterDist : isMetric ? DEFAULT_CLUSTER_DIST_M : DEFAULT_CLUSTER_DIST_NORM;
    const maxRecommendations = o.maxRecommendations > 0 ? o.maxRecommendations : 4;

    const rawExhibits = Array.isArray(src.exhibits) ? src.exhibits : [];
    const frames = Array.isArray(src.frames) ? src.frames : [];
    const exhibits = rawExhibits.filter((e) => e && e.id != null && Number.isFinite(e.x) && Number.isFinite(e.y));

    const stats =
      src.stats ||
      (EFExhibits && typeof EFExhibits.stats === "function"
        ? EFExhibits.stats(frames, exhibits, { reach, still, minStop })
        : { visitors: 0, rows: [] });

    const rowById = new Map((stats.rows || []).map((r) => [r.id, r]));
    const { peak, crowdSec } = computeConcurrency(frames, exhibits, reach);
    const totalDwellSec = (stats.rows || []).reduce((acc, r) => acc + (r.totalSec || 0), 0);

    const enriched = exhibits.map((ex) => {
      const r = rowById.get(ex.id) || {};
      const totalSec = r.totalSec || 0;
      const visitors = Array.isArray(r.visitors) ? r.visitors : [];
      const label = ex.label || ex.name || r.label || `Exhibit ${ex.id}`;
      return {
        id: ex.id,
        label,
        name: `#${ex.id} ${exhibitKind({ label, pedestal: !!ex.pedestal })}`,
        kind: exhibitKind({ label, pedestal: !!ex.pedestal }),
        displayType: exhibitDisplayType({ label, pedestal: !!ex.pedestal }),
        pedestal: !!ex.pedestal,
        x: ex.x,
        y: ex.y,
        visitors,
        visitorsCount: visitors.length,
        share: r.share || 0,
        totalSec,
        avgSec: r.avgSec || 0,
        dwellShare: totalDwellSec > 0 ? totalSec / totalDwellSec : 0,
        peakConcurrent: peak.get(ex.id) || 0,
        crowdSec: crowdSec.get(ex.id) || 0,
        tier: "balanced",
        inHotCluster: false,
        nearestHotDist: null,
      };
    });

    const maxPeakConcurrent = enriched.reduce((m, e) => Math.max(m, e.peakConcurrent), 0);
    const zeroStopCount = enriched.filter((e) => e.totalSec <= 0).length;

    if (enriched.length < 2) {
      return {
        status: "insufficient_exhibits",
        balanceScore: 100,
        gini: 0,
        totalExhibits: enriched.length,
        totalVisitors: stats.visitors || 0,
        hotCount: 0,
        balancedCount: enriched.length,
        coldCount: 0,
        zeroStopCount,
        peakConcurrent: maxPeakConcurrent,
        hotClusterCount: 0,
        exhibits: enriched,
        recommendations: [],
      };
    }

    if (totalDwellSec <= 0) {
      return {
        status: "no_stops",
        balanceScore: 100,
        gini: 0,
        totalExhibits: enriched.length,
        totalVisitors: stats.visitors || 0,
        hotCount: 0,
        balancedCount: 0,
        coldCount: enriched.length,
        zeroStopCount,
        peakConcurrent: maxPeakConcurrent,
        hotClusterCount: 0,
        exhibits: enriched,
        recommendations: [],
      };
    }

    const n = enriched.length;
    const equalShare = 1 / n;
    const hot = [];
    const cold = [];
    const balanced = [];

    for (let i = 0; i < n; i++) {
      const ex = enriched[i];
      const isHot =
        ex.totalSec > 0 &&
        (ex.dwellShare >= Math.max(equalShare * 1.6, 0.35) ||
          (ex.peakConcurrent >= MIN_CROWD_CONCURRENT && ex.dwellShare >= equalShare * 1.25) ||
          ex.peakConcurrent >= 3);
      if (isHot) {
        ex.tier = "hot";
        hot.push(ex);
      } else if (ex.totalSec === 0 || ex.dwellShare <= equalShare * 0.45) {
        ex.tier = "cold";
        cold.push(ex);
      } else {
        ex.tier = "balanced";
        balanced.push(ex);
      }
    }

    const hotClusters = [];
    for (let i = 0; i < hot.length; i++) {
      for (let j = i + 1; j < hot.length; j++) {
        const d = Math.hypot(hot[i].x - hot[j].x, hot[i].y - hot[j].y);
        if (d <= clusterDist) {
          hotClusters.push([hot[i], hot[j], d]);
          hot[i].inHotCluster = true;
          hot[j].inHotCluster = true;
          if (hot[i].nearestHotDist == null || d < hot[i].nearestHotDist) hot[i].nearestHotDist = d;
          if (hot[j].nearestHotDist == null || d < hot[j].nearestHotDist) hot[j].nearestHotDist = d;
        }
      }
    }

    const normGini = giniCoefficient(enriched.map((e) => e.totalSec));
    const balanceScore = Math.round(clamp((1 - normGini) * 100, 0, 100));
    const isImbalanced =
      hot.length > 0 &&
      (cold.length > 0 || hotClusters.length > 0 || maxPeakConcurrent >= MIN_CROWD_CONCURRENT || normGini >= 0.4);

    if (!isImbalanced) {
      return {
        status: "balanced",
        balanceScore,
        gini: normGini,
        totalExhibits: n,
        totalVisitors: stats.visitors || 0,
        hotCount: hot.length,
        balancedCount: balanced.length,
        coldCount: cold.length,
        zeroStopCount,
        peakConcurrent: maxPeakConcurrent,
        hotClusterCount: hotClusters.length,
        exhibits: enriched,
        recommendations: [],
      };
    }

    const roomDiag = resolveRoomDiag(src.bounds, enriched, isMetric);
    const recommendations = [];
    const usedIds = new Set();

    const sortedHot = [...hot].sort(
      (a, b) =>
        (b.inHotCluster ? 100 : 0) +
        b.peakConcurrent * 15 +
        b.dwellShare * 100 -
        ((a.inHotCluster ? 100 : 0) + a.peakConcurrent * 15 + a.dwellShare * 100)
    );

    // Strategy 1: Swap / Interleave Hot <-> Cold
    for (let hi = 0; hi < sortedHot.length && recommendations.length < maxRecommendations; hi++) {
      const h = sortedHot[hi];
      if (usedIds.has(h.id)) continue;

      const otherHots = hot.filter((x) => x.id !== h.id);
      const curMinHotDist = otherHots.length ? minDistToSet(h, otherHots) : Infinity;

      let bestCold = null;
      let bestScore = -Infinity;

      for (let ci = 0; ci < cold.length; ci++) {
        const c = cold[ci];
        if (usedIds.has(c.id)) continue;
        const distHC = Math.hypot(h.x - c.x, h.y - c.y);
        const newMinHotDist = otherHots.length ? minDistToSet(c, otherHots) : Infinity;

        if (h.inHotCluster && newMinHotDist <= curMinHotDist + 1e-6) continue;

        let score = 0;
        if (h.inHotCluster && newMinHotDist > curMinHotDist) score += 40;
        score += c.totalSec === 0 ? 25 : 10;
        score += 20 * clamp(distHC / Math.max(roomDiag, 1e-6), 0, 1);
        if (h.displayType === c.displayType) score += 12;
        if (otherHots.length && newMinHotDist <= clusterDist) score -= 15;

        if (score > bestScore) {
          bestScore = score;
          bestCold = c;
        }
      }

      if (!bestCold) continue;

      usedIds.add(h.id);
      usedIds.add(bestCold.id);
      const distHC = Math.hypot(h.x - bestCold.x, h.y - bestCold.y);
      const crossType = h.displayType !== bestCold.displayType;
      const priority =
        h.inHotCluster || h.peakConcurrent >= 3 || h.dwellShare >= 0.55 ? "high" : "medium";

      const clusterPartner = h.inHotCluster
        ? hotClusters.find((cl) => cl[0].id === h.id || cl[1].id === h.id)
        : null;
      const partnerEx = clusterPartner
        ? clusterPartner[0].id === h.id
          ? clusterPartner[1]
          : clusterPartner[0]
        : null;

      const reasonParts = [
        `#${h.id} captures ${Math.round(h.dwellShare * 100)}% of total dwell (${h.totalSec.toFixed(1)} s, peak ${h.peakConcurrent} concurrent)`,
        bestCold.totalSec === 0
          ? `#${bestCold.id} currently has 0 stops`
          : `#${bestCold.id} receives only ${Math.round(bestCold.dwellShare * 100)}% of dwell (${bestCold.totalSec.toFixed(1)} s)`,
      ];
      if (partnerEx) {
        reasonParts.push(
          `#${h.id} sits within ${formatDist(Math.hypot(h.x - partnerEx.x, h.y - partnerEx.y), roomDiag, isMetric)} of hot exhibit #${partnerEx.id}`
        );
      }

      recommendations.push({
        type: "swap",
        priority,
        title: `Swap #${h.id} (${h.kind}) ↔ #${bestCold.id} (${bestCold.kind})`,
        fromId: h.id,
        toId: bestCold.id,
        score: Math.round(bestScore),
        reason: `${reasonParts.join("; ")}.`,
        expectedImpact: `Separates hot spots by ${formatDist(distHC, roomDiag, isMetric)} and draws foot traffic toward #${bestCold.id}'s zone.`,
        crossTypeWarning: crossType
          ? `Different display types (${h.kind} ↔ ${bestCold.kind}) — verify mounting/pedestal requirements before moving.`
          : null,
      });
    }

    // Strategy 2: Relocate remaining overcrowded exhibit to an underutilized dead zone
    const rawDeadZones = Array.isArray(src.deadZones) ? src.deadZones : [];
    const validDeadZones = rawDeadZones
      .map((dz, idx) => ({ ...dz, _idx: idx }))
      .filter((dz) => {
        if (!dz || !Number.isFinite(dz.cx) || !Number.isFinite(dz.cy)) return false;
        const sizeOk =
          (Number.isFinite(dz.areaPctOfObserved) && dz.areaPctOfObserved >= 0.08) ||
          (Number.isFinite(dz.areaSqM) && dz.areaSqM >= 2.0);
        if (!sizeOk) return false;
        return hot.every((h) => Math.hypot(dz.cx - h.x, dz.cy - h.y) > clusterDist);
      })
      .sort((a, b) => (b.areaPctOfObserved || 0) - (a.areaPctOfObserved || 0));

    const usedDz = new Set();
    for (let hi = 0; hi < sortedHot.length && recommendations.length < maxRecommendations; hi++) {
      const h = sortedHot[hi];
      if (usedIds.has(h.id)) continue;
      if (h.peakConcurrent < MIN_CROWD_CONCURRENT && !h.inHotCluster) continue;

      const dz = validDeadZones.find((z) => !usedDz.has(z._idx));
      if (!dz) continue;

      usedIds.add(h.id);
      usedDz.add(dz._idx);

      const coordTxt = formatCoord(dz.cx, dz.cy, isMetric);
      const areaTxt =
        dz.areaPctOfObserved != null
          ? `${Math.round(dz.areaPctOfObserved * 100)}% of observed floor`
          : dz.areaSqM != null
            ? `${dz.areaSqM.toFixed(1)} m²`
            : "open zone";

      recommendations.push({
        type: "relocate",
        priority: h.peakConcurrent >= 3 || h.inHotCluster ? "high" : "medium",
        title: `Relocate #${h.id} (${h.kind}) toward open zone ${coordTxt}`,
        fromId: h.id,
        toId: null,
        targetCoord: { x: dz.cx, y: dz.cy },
        score: 70 + h.peakConcurrent * 10,
        reason: `#${h.id} peaked at ${h.peakConcurrent} concurrent visitors (${Math.round(h.dwellShare * 100)}% dwell share) while an underutilized dead zone (${areaTxt}) sits nearby with no congestion.`,
        expectedImpact: `Relieves crowding around #${h.id} and activates unused gallery floor space.`,
        crossTypeWarning:
          h.displayType === "wall"
            ? "Wall-mounted exhibit — verify wall or partition support near the target zone."
            : null,
      });
    }

    // Strategy 3: Viewing clearance & directional signage fallback
    const remainingHot = sortedHot.filter((h) => !usedIds.has(h.id) && h.peakConcurrent >= MIN_CROWD_CONCURRENT);
    const remainingZeroCold = cold.filter((c) => !usedIds.has(c.id) && c.totalSec === 0);
    const topHot = sortedHot[0];

    if (
      recommendations.length < maxRecommendations &&
      (remainingHot.length > 0 || (remainingZeroCold.length > 0 && topHot && topHot.dwellShare >= 0.5))
    ) {
      const focus = remainingHot[0] || topHot;
      const targetColdList = remainingZeroCold.length
        ? remainingZeroCold
        : cold.filter((c) => !usedIds.has(c.id));
      const coldRefs = targetColdList.slice(0, 3).map((c) => `#${c.id}`).join(", ");
      const title = coldRefs
        ? `Add viewing buffer at #${focus.id} & signage toward ${coldRefs}`
        : `Increase viewing clearance around #${focus.id} (${focus.kind})`;

      recommendations.push({
        type: "spread",
        priority: focus.peakConcurrent >= 3 ? "high" : "low",
        title,
        fromId: focus.id,
        toId: targetColdList.length ? targetColdList[0].id : null,
        score: 45,
        reason: coldRefs
          ? `#${focus.id} concentrates ${Math.round(focus.dwellShare * 100)}% of dwell (peak ${focus.peakConcurrent} concurrent) while ${coldRefs} received no stops.`
          : `#${focus.id} reached ${focus.peakConcurrent} concurrent visitors without an eligible cold swap target.`,
        expectedImpact: coldRefs
          ? `Reduces queueing at #${focus.id} and guides visitors along sightlines toward ${coldRefs}.`
          : `Improves circulation and prevents bottlenecks around #${focus.id}.`,
        crossTypeWarning: null,
      });
    }

    const priRank = { high: 3, medium: 2, low: 1 };
    recommendations.sort((a, b) => (priRank[b.priority] || 0) - (priRank[a.priority] || 0) || b.score - a.score);

    return {
      status: "imbalanced",
      balanceScore,
      gini: normGini,
      totalExhibits: n,
      totalVisitors: stats.visitors || 0,
      hotCount: hot.length,
      balancedCount: balanced.length,
      coldCount: cold.length,
      zeroStopCount,
      peakConcurrent: maxPeakConcurrent,
      hotClusterCount: hotClusters.length,
      exhibits: enriched,
      recommendations: recommendations.slice(0, maxRecommendations),
    };
  }

  return {
    DEFAULT_CLUSTER_DIST_M,
    DEFAULT_CLUSTER_DIST_NORM,
    MIN_CROWD_CONCURRENT,
    exhibitDisplayType,
    exhibitKind,
    computeConcurrency,
    giniCoefficient,
    recommend,
  };
});

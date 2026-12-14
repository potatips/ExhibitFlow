"use strict";
const test = require("node:test");
const assert = require("node:assert");
const R = require("../js/layout_recommender.js");

function makeFrames(durationSec, stepSec, positionsFn) {
  const frames = [];
  for (let t = 0; t <= durationSec + 1e-6; t += stepSec) {
    frames.push({ t: +t.toFixed(3), people: positionsFn(t) });
  }
  return frames;
}

test("clustered hot exhibits + cold exhibit generates swap separating hot exhibits", () => {
  const exhibits = [
    { id: 1, label: "vase", pedestal: true, x: 2, y: 2 },
    { id: 2, label: "sculpture", pedestal: true, x: 4, y: 2 }, // within 3.5m of #1
    { id: 3, label: "bronze bowl", pedestal: true, x: 12, y: 8 },
    { id: 4, label: "ceramic jar", pedestal: true, x: 14, y: 2 },
  ];
  // 3 visitors crowd at #1, 2 visitors crowd at #2, 0 at #3 and #4
  const frames = makeFrames(10, 0.25, () => [
    { id: 1, x: 2.1, y: 2.1 },
    { id: 2, x: 1.9, y: 2.2 },
    { id: 3, x: 2.0, y: 1.8 },
    { id: 4, x: 4.1, y: 2.1 },
    { id: 5, x: 3.9, y: 1.9 },
  ]);

  const res = R.recommend({ frames, exhibits, bounds: [0, 0, 16, 10], isMetric: true });
  assert.strictEqual(res.status, "imbalanced");
  assert.ok(res.hotClusterCount >= 1);
  assert.ok(res.peakConcurrent >= 3);
  const swaps = res.recommendations.filter((r) => r.type === "swap");
  assert.ok(swaps.length >= 1, "Expected at least one swap recommendation");
  assert.ok([1, 2].includes(swaps[0].fromId));
  assert.ok([3, 4].includes(swaps[0].toId));
  assert.strictEqual(swaps[0].crossTypeWarning, null);
});

test("cross-type swap is allowed with warning, and same-type swap is preferred when comparable", () => {
  const exhibitsCrossOnly = [
    { id: 1, label: "vase", pedestal: true, x: 1, y: 1 },
    { id: 2, label: "oil painting", pedestal: false, x: 10, y: 8 },
  ];
  const framesCross = makeFrames(8, 0.25, () => [
    { id: 1, x: 1.1, y: 1.1 },
    { id: 2, x: 0.9, y: 1.0 },
  ]);
  const resCross = R.recommend({ frames: framesCross, exhibits: exhibitsCrossOnly, bounds: [0, 0, 12, 10], isMetric: true });
  assert.strictEqual(resCross.status, "imbalanced");
  const swapCross = resCross.recommendations.find((r) => r.type === "swap");
  assert.ok(swapCross, "Expected cross-type swap");
  assert.ok(swapCross.crossTypeWarning && swapCross.crossTypeWarning.includes("Different display types"));

  // Now add a comparable pedestal cold exhibit at the same distance
  const exhibitsWithSameType = [
    { id: 1, label: "vase", pedestal: true, x: 1, y: 1 },
    { id: 2, label: "oil painting", pedestal: false, x: 10, y: 8 },
    { id: 3, label: "plinth", pedestal: true, x: 10, y: 8 },
  ];
  const resSame = R.recommend({ frames: framesCross, exhibits: exhibitsWithSameType, bounds: [0, 0, 12, 10], isMetric: true });
  const swapSame = resSame.recommendations.find((r) => r.type === "swap");
  assert.ok(swapSame);
  assert.strictEqual(swapSame.toId, 3);
  assert.strictEqual(swapSame.crossTypeWarning, null);
});

test("high concurrency with dead zone and no cold exhibits generates relocate recommendation", () => {
  const exhibits = [
    { id: 1, label: "vase", pedestal: true, x: 2, y: 2 },
    { id: 2, label: "sculpture", pedestal: true, x: 10, y: 2 },
  ];
  // Both exhibits get enough dwell so #2 is not cold, while #1 has peak concurrency 3
  const frames = makeFrames(10, 0.25, (t) => {
    const people = [
      { id: 1, x: 2.1, y: 2.1 },
      { id: 2, x: 1.9, y: 2.1 },
      { id: 3, x: 2.0, y: 1.8 },
    ];
    if (t <= 6) {
      people.push({ id: 4, x: 10.1, y: 2.1 }, { id: 5, x: 9.9, y: 2.0 });
    }
    return people;
  });

  const deadZones = [{ cx: 14, cy: 8, areaPctOfObserved: 0.22, areaSqM: 12.0 }];
  const res = R.recommend({ frames, exhibits, deadZones, bounds: [0, 0, 16, 10], isMetric: true });
  assert.strictEqual(res.status, "imbalanced");
  const reloc = res.recommendations.find((r) => r.type === "relocate");
  assert.ok(reloc, "Expected relocate recommendation when dead zone is available");
  assert.strictEqual(reloc.fromId, 1);
  assert.deepStrictEqual(reloc.targetCoord, { x: 14, y: 8 });
});

test("single dominant exhibit with neglected exhibits produces swap and/or spread recommendations", () => {
  const exhibits = [
    { id: 1, label: "painting", pedestal: false, x: 0.2, y: 0.2 },
    { id: 2, label: "painting", pedestal: false, x: 0.8, y: 0.2 },
    { id: 3, label: "painting", pedestal: false, x: 0.2, y: 0.8 },
    { id: 4, label: "painting", pedestal: false, x: 0.8, y: 0.8 },
  ];
  const frames = makeFrames(12, 0.5, () => [
    { id: 1, x: 0.21, y: 0.21 },
    { id: 2, x: 0.19, y: 0.22 },
    { id: 3, x: 0.2, y: 0.18 },
  ]);

  const res = R.recommend({ frames, exhibits, bounds: [0, 0, 1, 1], isMetric: false });
  assert.strictEqual(res.status, "imbalanced");
  assert.ok(res.recommendations.length >= 1);
  assert.ok(res.recommendations.some((r) => r.type === "swap" || r.type === "spread"));
});

test("evenly distributed dwell and low concurrency returns balanced with no recommendations", () => {
  const exhibits = [
    { id: 1, label: "vase", pedestal: true, x: 2, y: 2 },
    { id: 2, label: "painting", pedestal: false, x: 8, y: 2 },
    { id: 3, label: "sculpture", pedestal: true, x: 2, y: 8 },
    { id: 4, label: "painting", pedestal: false, x: 8, y: 8 },
  ];
  const frames = makeFrames(12, 0.25, () => [
    { id: 1, x: 2.1, y: 2.1 },
    { id: 2, x: 8.1, y: 2.1 },
    { id: 3, x: 2.1, y: 8.1 },
    { id: 4, x: 8.1, y: 8.1 },
  ]);

  const res = R.recommend({ frames, exhibits, bounds: [0, 0, 10, 10], isMetric: true });
  assert.strictEqual(res.status, "balanced");
  assert.strictEqual(res.balanceScore, 100);
  assert.deepStrictEqual(res.recommendations, []);
});

test("handles edge cases: < 2 exhibits and zero stops", () => {
  const oneEx = R.recommend({
    frames: makeFrames(5, 0.5, () => [{ id: 1, x: 1, y: 1 }]),
    exhibits: [{ id: 1, label: "vase", pedestal: true, x: 1, y: 1 }],
    isMetric: true,
  });
  assert.strictEqual(oneEx.status, "insufficient_exhibits");
  assert.deepStrictEqual(oneEx.recommendations, []);

  const noStops = R.recommend({
    frames: makeFrames(5, 0.5, () => [{ id: 1, x: 20, y: 20 }]),
    exhibits: [
      { id: 1, label: "vase", pedestal: true, x: 1, y: 1 },
      { id: 2, label: "painting", pedestal: false, x: 5, y: 1 },
    ],
    isMetric: true,
  });
  assert.strictEqual(noStops.status, "no_stops");
  assert.deepStrictEqual(noStops.recommendations, []);
});

test("supports camera-event fallback frames with exhibitId concurrency matching", () => {
  const exhibits = [
    { id: 1, label: "picture frame mounted painting", pedestal: false, x: 0.78, y: 0.28 },
    { id: 2, label: "picture frame mounted painting", pedestal: false, x: 0.80, y: 0.29 },
    { id: 3, label: "picture frame mounted painting", pedestal: false, x: 0.15, y: 0.28 },
  ];
  const frames = makeFrames(10, 0.5, () => [
    { id: 1, x: 0.78, y: 0.28, exhibitId: 1 },
    { id: 2, x: 0.78, y: 0.28, exhibitId: 1 },
    { id: 3, x: 0.78, y: 0.28, exhibitId: 1 },
  ]);
  const stats = {
    visitors: 4,
    rows: [
      { id: 1, label: "picture frame mounted painting", pedestal: false, visitors: [1, 2, 3], share: 0.75, totalSec: 30, avgSec: 10 },
      { id: 2, label: "picture frame mounted painting", pedestal: false, visitors: [], share: 0, totalSec: 0, avgSec: 0 },
      { id: 3, label: "picture frame mounted painting", pedestal: false, visitors: [], share: 0, totalSec: 0, avgSec: 0 },
    ],
  };
  const res = R.recommend({ frames, exhibits, stats, bounds: [0, 0, 1, 1], isMetric: false }, { reach: 0.05, clusterDist: 0.22 });
  assert.strictEqual(res.status, "imbalanced");
  assert.strictEqual(res.peakConcurrent, 3);
  assert.ok(res.recommendations.some((r) => r.type === "swap" && r.fromId === 1));
});

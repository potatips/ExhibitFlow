"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

test("v-dash places Behavior Alerts left of Dwell by Exhibit and Analysis History at bottom", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const css = fs.readFileSync(path.join(__dirname, "..", "css", "style.css"), "utf8");

  const dashMatch = html.match(/<section[^>]*id=["']v-dash["'][^>]*>([\s\S]*?)<\/section>\s*<!--\s*============\s*SETTINGS/);
  assert.ok(dashMatch, "Expected <section id='v-dash'>");
  const dash = dashMatch[1];

  const gridMatch = dash.match(/<div class=["']grid2["'][^>]*>([\s\S]*?)<div class=["']card ledger["'][^>]*id=["']jobsCard["']/);
  assert.ok(gridMatch, "Expected .grid2 above #jobsCard");

  const gridBody = gridMatch[1];
  const idxAlerts = gridBody.indexOf('id="alertsCard"');
  const idxExStats = gridBody.indexOf('id="exStats"');
  assert.ok(idxAlerts !== -1 && idxExStats !== -1, "Expected #alertsCard and #exStats inside .grid2");
  assert.ok(idxAlerts < idxExStats, "Expected #alertsCard (left) before #exStats (right)");

  const idxGrid = dash.indexOf('class="grid2"');
  const idxJobs = dash.indexOf('id="jobsCard"');
  assert.ok(idxJobs > idxGrid, "Expected #jobsCard (Analysis History) at the bottom after .grid2");

  assert.doesNotMatch(gridBody, /id=["']alertScopeSel["']|Toàn lịch sử|All History/i);
  assert.match(css, /\.grid2\s*\{[^}]*display:\s*grid[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/s);
});

test("single-video map draws clean base without artifact squares or captions on flow and heat", () => {
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");
  const realMapMatch = js.match(/function drawRealMap\(c,t\)\{([\s\S]*?)const mapOnHold=/);
  assert.ok(realMapMatch, "Expected drawRealMap in web/js/app.js");
  assert.doesNotMatch(realMapMatch[1], /Hiện vật |fillRect|iw\s*\*\s*\.06/);

  const panelMatch = js.match(/function drawMapPanel\(t,c=\$\('#map'\)\)\{([\s\S]*?)if\(S\.mapTab!=='events'\)/);
  assert.ok(panelMatch, "Expected drawMapPanel in web/js/app.js");
  assert.match(panelMatch[1], /if\(S\.mapTab==='heat'\)\{drawRealHeat\(c,t\);return true\}/);
  assert.match(panelMatch[1], /if\(S\.mapTab==='bottleneck'\|\|S\.mapTab==='flow'\|\|S\.mapTab==='deadzone'\)\{drawRealOverlay\(c,S\.mapTab,t\);return true\}/);
});

test("video panel spans full width in .obs-deck and 2D Floorplan Map sits in 3-column Spatial Analytics", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const css = fs.readFileSync(path.join(__dirname, "..", "css", "style.css"), "utf8");

  const deckMatch = html.match(/<div class=["']obs-deck grid["'][^>]*>([\s\S]*?)<!--\s*Spatial Analytics\s*-->/);
  assert.ok(deckMatch, "Expected .obs-deck block before Spatial Analytics");
  assert.match(deckMatch[1], /class=["'][^"']*\bobs-video\b[^"']*["']/);
  assert.doesNotMatch(deckMatch[1], /id=["']map["']|2D Floorplan Map/);

  const mapPanelsMatch = html.match(/<section class=["']mappanels["'][^>]*id=["']mapPanels["'][^>]*>([\s\S]*?)<\/section>/);
  assert.ok(mapPanelsMatch, "Expected <section class='mappanels' id='mapPanels'>");
  const panels = mapPanelsMatch[1];

  const idxLive = panels.indexOf('id="panel-mapLive"');
  const idxFlow = panels.indexOf('id="panel-mapFlow"');
  const idxHeat = panels.indexOf('id="panel-mapHeat"');
  assert.ok(idxLive !== -1 && idxFlow !== -1 && idxHeat !== -1, "Expected all 3 spatial panels inside #mapPanels");
  assert.ok(idxLive < idxFlow && idxFlow < idxHeat, "Expected order: 2D Floorplan Map, Movement Flow, Heatmap");
  assert.match(panels, /<canvas id=["']map["']><\/canvas>/);
  assert.match(panels, /id=["']mapCount["']/);
  assert.match(panels, /id=["']mapNote["']/);
  assert.match(panels, /id=["']mapInfo["']/);

  assert.match(css, /\.obs-deck\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/s);
  assert.match(css, /\.stage-wrap\s*\{[^}]*max-height:\s*min\(70vh,\s*760px\)/s);
  assert.match(css, /\.mappanels\s*\{[^}]*grid-template-columns:\s*repeat\(3,\s*minmax\(0,\s*1fr\)\)/s);
});

test("exLayoutCard sits full-width below .grid2 and above #jobsCard without Export CSV", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const dashMatch = html.match(/<section[^>]*id=["']v-dash["'][^>]*>([\s\S]*?)<\/section>\s*<!--\s*============\s*SETTINGS/);
  assert.ok(dashMatch, "Expected <section id='v-dash'>");
  const dash = dashMatch[1];

  const idxGrid = dash.indexOf('class="grid2"');
  const idxLayoutCard = dash.indexOf('id="exLayoutCard"');
  const idxJobs = dash.indexOf('id="jobsCard"');
  assert.ok(idxLayoutCard !== -1, "Expected #exLayoutCard in #v-dash");
  assert.ok(idxLayoutCard > idxGrid && idxLayoutCard < idxJobs, "Expected #exLayoutCard below .grid2 and above #jobsCard");

  const cardMatch = dash.match(/<div class=["'][^"']*exlayout[^"']*["'][^>]*id=["']exLayoutCard["'][^>]*>([\s\S]*?)<div class=["']card ledger["'][^>]*id=["']jobsCard["']/);
  assert.ok(cardMatch, "Expected #exLayoutCard block before #jobsCard");
  assert.match(dash, /<div[^>]*id=["']exLayoutCard["'][^>]*\bhidden\b/);
  assert.doesNotMatch(cardMatch[1], /Export CSV/i);
  assert.match(html, /<script src=["']js\/layout_recommender\.js["']><\/script>/);
});

test("replaySingleJob resets map/site state and loads result metadata before pollMap", () => {
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");
  const m = js.match(/async function replaySingleJob\(job\)\{([\s\S]*?)async function replaySiteJob\(job\)\{/);
  assert.ok(m, "Expected replaySingleJob in web/js/app.js");
  const body = m[1];
  const idxReset = body.indexOf("resetMap()");
  const idxLoad = body.indexOf("loadData(");
  const idxPoll = body.indexOf("pollMap(");
  assert.ok(idxReset !== -1 && idxLoad !== -1 && idxPoll !== -1, "Expected resetMap, loadData, pollMap in replaySingleJob");
  assert.ok(idxReset < idxLoad && idxLoad < idxPoll, "Expected resetMap() -> loadData() -> pollMap() order");
});

test("analyticsSec restores curatorial analytics panels with light-theme CSS", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const css = fs.readFileSync(path.join(__dirname, "..", "css", "style.css"), "utf8");

  const dashMatch = html.match(/<section[^>]*id=["']v-dash["'][^>]*>([\s\S]*?)<\/section>\s*<!--\s*============\s*SETTINGS/);
  assert.ok(dashMatch, "Expected <section id='v-dash'>");
  const dash = dashMatch[1];

  const idxMapPanels = dash.indexOf('id="mapPanels"');
  const idxAnalytics = dash.indexOf('id="analyticsSec"');
  const idxAlerts = dash.indexOf('id="alertsCard"');
  assert.ok(idxAnalytics !== -1, "Expected #analyticsSec inside #v-dash");
  assert.ok(idxAnalytics > idxMapPanels && idxAnalytics < idxAlerts, "Expected #analyticsSec after #mapPanels and before #alertsCard");

  const secMatch = dash.match(/<section[^>]*id=["']analyticsSec["'][^>]*>([\s\S]*?)<\/section>/);
  assert.ok(secMatch, "Expected complete <section id='analyticsSec'>...</section>");
  const sec = secMatch[1];

  for (const id of [
    "anMeta",
    "anExportBtn",
    "anMatrix",
    "anAttrList",
    "anArchetypes",
    "anFatigueBadge",
    "anFatigueChart",
    "anTransitions",
    "anSpaceKpis",
    "anBottleneckList",
  ]) {
    assert.ok(sec.includes(`id="${id}"`), `Expected id="${id}" inside #analyticsSec`);
  }

  assert.match(css, /\.an-sec\s*\{/);
  assert.match(css, /\.an-grid\s*\{[^}]*display:\s*grid[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\)/s);
  const canvasWrapMatch = css.match(/\.an-canvas-wrap\s*\{([^}]*)\}/);
  assert.ok(canvasWrapMatch, "Expected .an-canvas-wrap rule in style.css");
  assert.doesNotMatch(canvasWrapMatch[1], /#0D1217/i);
  assert.match(canvasWrapMatch[1], /var\(--panel-subtle\)/);
});


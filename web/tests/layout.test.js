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

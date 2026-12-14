"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

test("settings view includes Realtime Settings card with GPU and VLM toggles", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const secMatch = html.match(/<section[^>]*id=["']v-set["'][^>]*>([\s\S]*?)<\/section>/);
  assert.ok(secMatch, "Expected <section id='v-set'> in web/index.html");
  const sec = secMatch[1];

  assert.match(sec, /id=["']rtSettingsCard["']/);
  assert.match(sec, /id=["']rtModeTag["']/);
  assert.match(sec, /id=["']rtGpuBtn["'][^>]*aria-pressed=["']true["']/);
  assert.match(sec, /id=["']rtVlmBtn["'][^>]*aria-pressed=["']false["']/);
  assert.doesNotMatch(sec, /class=["'][^"']*\bnote\b[^"']*["']/);
});

test("index.html includes #clipModal popup dialog outside #v-dash and #v-set", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html, /<div[^>]*id=["']clipModal["'][^>]*hidden/);
  assert.match(html, /id=["']clipModalVideo["']/);
  assert.match(html, /id=["']clipModalClose["']/);
  assert.match(html, /id=["']clipModalMsg["']/);
  assert.match(html, /id=["']clipModalReason["']/);

  const idxSetEnd = html.lastIndexOf("</section>");
  const idxModal = html.indexOf('id="clipModal"');
  assert.ok(idxModal > idxSetEnd, "Expected #clipModal after #v-set");
});

test("app.js wires realtime GPU preview, CLI-dependent VLM mode, and popup alert clip replay", () => {
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");
  assert.match(js, /function effectiveRealtimeMode\(\)/);
  assert.match(js, /API\._gpuCliMode==='tracking'\?'tracking':'tracking_seg'/);
  assert.match(js, /async wsUrl\(/);
  assert.match(js, /async function connectLiveWebSocket\(/);
  assert.match(js, /async function runRealtimePreview\(/);
  assert.match(js, /\/api\/realtime\/preview\/jobs/);
  assert.match(js, /\/api\/realtime\/preview\/ws\?source=/);
  assert.match(js, /\/api\/realtime\/preview\/stream\?source=/);
  assert.match(js, /async function openAlertClipModal\(/);
  assert.match(js, /function closeAlertClipModal\(/);
  assert.match(js, /\/api\/jobs\/\$\{[^}]+\}\/alerts\/\$\{[^}]+\}\/clip/);
  assert.match(js, /API\.finish\(id\)/);
  assert.match(js, /S\.rtGpu/);
  assert.match(js, /S\.rtVlm/);
});

test("index.html and app.js support live SAM mask editing and safe stop/force-cancel", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");

  assert.match(html, /id=["']forceCancelBtn["']/);
  assert.match(html, /id=["']maskBar["']/);
  assert.match(html, /id=["']maskEditBtn["']/);
  assert.match(html, /id=["']maskSavePresetBtn["']/);
  assert.match(html, /id=["']maskLoadPresetBtn["']/);

  assert.match(js, /\/api\/jobs\/\$\{S\.jobId\}\/masks\/add/);
  assert.match(js, /\/api\/jobs\/\$\{S\.jobId\}\/masks\/preset\/save/);
  assert.match(js, /if\(finishing\)\{\s*S\.cancel=false/);
});

test("Realtime tab includes camera calibration file input matching Video tab UX", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");

  assert.match(html, /id=["']calBox["']/);
  assert.match(html, /id=["']calTitle["']/);
  assert.match(html, /id=["']calHint["']/);
  assert.match(html, /id=["']calRows["']/);

  assert.match(js, /S\.cal=\{per:\{\},all:null,rt:\{\}\}/);
  assert.match(js, /data-cal="rt"/);
  assert.match(js, /data-calbtn="rt"/);
  assert.match(js, /data-calclr="rt"/);
  assert.match(js, /if\(calFile\)fd\.append\('calibration',calFile\)/);
  assert.match(js, /camera_name:cam\?camChoice\(\)\.name:undefined/);
});

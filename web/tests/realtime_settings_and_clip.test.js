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

test("app.js opens alert clip modal for batch backend jobs and handles card clicks without triggering on review", () => {
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");
  const runLiveMatch = js.match(/async function runLive\([\s\S]*?\n\}\n/);
  assert.ok(runLiveMatch, "Expected runLive in app.js");
  assert.match(runLiveMatch[0], /fromResult\(res,\s*e=>imgs\[e\.event_id\],\s*e=>clips\[e\.event_id\]\|\|null\)/);

  const alertsClickMatch = js.match(/\$\('#alerts'\)\.onclick=async e=>\{[\s\S]*?\n\};/);
  assert.ok(alertsClickMatch, "Expected $('#alerts').onclick handler in app.js");
  const handler = alertsClickMatch[0];
  const idxRv = handler.indexOf("e.target.closest('[data-rv]')");
  const idxSk = handler.indexOf("e.target.closest('[data-seek]')");
  assert.ok(idxRv > -1 && idxSk > idxRv, "Expected [data-rv] to be handled before [data-seek]/card click");
  assert.match(handler, /!e\.target\.closest\('button,a'\)\?e\.target\.closest\('\.al'\):null/);
  assert.match(handler, /hasBackendClip/);
  assert.match(handler, /openAlertClipModal\(ev\)/);
  assert.doesNotMatch(handler, /!isSite/);
  assert.match(js, /\/api\/site-jobs\/\$\{[^}]+\}\/cams\/\$\{[^}]+\}\/alerts\/\$\{[^}]+\}\/clip/);
});

test("index.html and app.js support live SAM mask editing in Settings with reference frame and safe stop/force-cancel", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");

  assert.match(html, /id=["']forceCancelBtn["']/);

  const dashStart = html.indexOf('id="v-dash"');
  const setStart = html.indexOf('id="v-set"');
  assert.ok(dashStart > -1 && setStart > dashStart);
  const dashHtml = html.slice(dashStart, setStart);
  const setHtml = html.slice(setStart);

  assert.doesNotMatch(dashHtml, /id=["']maskBar["']/);
  assert.match(setHtml, /id=["']maskEditorCard["']/);
  assert.match(setHtml, /id=["']maskBar["']/);
  assert.match(setHtml, /id=["']maskRefCanvas["']/);
  assert.match(setHtml, /id=["']maskFreezeBtn["']/);
  assert.match(setHtml, /id=["']maskModeAdd["']/);
  assert.match(setHtml, /id=["']maskModeDel["']/);
  assert.match(setHtml, /id=["']maskSavePresetBtn["']/);
  assert.match(setHtml, /id=["']maskLoadPresetBtn["']/);
  assert.match(setHtml, /id=["']maskChipList["']/);

  assert.match(js, /\/api\/jobs\/\$\{S\.jobId\}\/masks\/add/);
  assert.match(js, /\/api\/jobs\/\$\{S\.jobId\}\/masks\/preset\/save/);
  assert.match(js, /function drawMaskEditorFrame\(/);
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

test("app.js updates analytics, exhibit dwell, and layout recommendations live during streaming", () => {
  const js = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");

  assert.match(js, /function ensureRealAnalytics\(\)[\s\S]*?if\(MAP\.hist&&MAP\.hist\.length\)[\s\S]*?realHeatAt\(Infinity\)/);
  assert.match(js, /function exData\(\)[\s\S]*?MAP\.hist&&MAP\.hist\.length&&MAP\.arts&&MAP\.arts\.length[\s\S]*?source:'live'/);
  assert.match(js, /now-MAP\.liveAnAt>=2000[\s\S]*?renderAnalytics\(\)[\s\S]*?renderExStats\(\)/);
});

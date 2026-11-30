"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

test("settings view has vlmSync toggle off by default and no section notes", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const m = html.match(/<section[^>]*id=["']v-set["'][^>]*>([\s\S]*?)<\/section>/);
  assert.ok(m, "Expected <section id='v-set'> in web/index.html");
  const sec = m[1];

  assert.match(sec, /id=["']vlmSyncBtn["']/);
  assert.match(sec, /id=["']vlmSyncBtn["'][^>]*aria-pressed=["']false["']/);
  assert.match(sec, /id=["']liveModeBtn["']/);
  assert.match(sec, /id=["']liveModeBtn["'][^>]*aria-pressed=["']false["']/);
  assert.doesNotMatch(sec, /class=["'][^"']*\bnote\b[^"']*["']/);

  const headMatch = sec.match(/<div class=["'][^"']*sec-head-top[^"']*["'][^>]*>([\s\S]*?)<\/div>/);
  assert.ok(headMatch, "Expected .sec-head-top block inside #v-set");
  assert.doesNotMatch(headMatch[1], /<p\b/);
});

test("live mode keeps render_live: true and uses rendered job video on completion", () => {
  const appJs = fs.readFileSync(path.join(__dirname, "..", "js", "app.js"), "utf8");
  assert.doesNotMatch(appJs, /render_live\s*:\s*!liveOnly/);
  assert.match(appJs, /render_live\s*:\s*true/);
  assert.match(appJs, /liveVideo\s*:\s*true/);
  assert.match(appJs, /setTimeout\(\(\)=>\{if\(!gotFrame&&isAlive\(\)\)fallback\(\)\},1500\)/);
  assert.doesNotMatch(appJs, /\$\('#rthud'\)\.hidden=false/);
  assert.doesNotMatch(appJs, /VLM confidence|VLM judged|VLM concluded|VLM insufficient|waiting for VLM verdict/);
  assert.doesNotMatch(appJs, /\$\{i\+1\}\/\$\{n\}|\$\{j\.stage\+1\}\/\$\{j\.stages\.length\}/);
  assert.match(appJs, /siteMapLoop\(id,/);
  assert.match(appJs, /SITEDATA&&SITEDATA\.liveT!=null/);
  assert.match(appJs, /LIVE&&!LIVE\.hasFrame/);
  assert.match(appJs, /feedLiveDots/);
  assert.match(appJs, /liveSceneFromDots/);
});

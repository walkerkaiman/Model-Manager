/* Model Manager dashboard — vanilla JS, classic script (no modules).
   Top-level `var`/`function` so the vitest harness can re-eval per test and
   reach `state` + the render functions as globals. Ends with boot(); so the
   harness can swap it for `window.__boot = boot();`. */
"use strict";

// ── state ───────────────────────────────────────────────────────────────────
var state = {
  config: null,
  status: null,
  gpus: [],
  cpu: null,
  history: [],
  profiles: [],
  downloads: {},
  categories: [],
  selectedProfile: null,
  selectedProfileObj: null,
  selectedTask: null,
  renderStatus: null,
  gpuEdited: false,  // the user typed in the GPU field; don't refill it
  pollTimer: null,
  pollIntervalMs: 5000,
  theme: "dark",
  toastTimer: null,
};

window.__state = state;
window.__renderRenders = renderRenders;
var $ = function (sel) { return document.querySelector(sel); };
var $$ = function (sel) { return Array.from(document.querySelectorAll(sel)); };

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtGb(n, digits) {
  digits = digits == null ? 1 : digits;
  if (n == null || isNaN(n)) return "–";
  return n.toFixed(digits) + " GB";
}

// Effective params for the selected profile = base params with the selected
// task's raw flags merged on top (mirrors the backend merge). Returns null
// when no profile is selected. state.selectedProfileObj.params/tasks are KEPT
// LIVE: keystrokes in the launch-settings editors write parsed maps back here,
// so cmd preview + launch payload always reflect what sits in the boxes.
function effectiveParams() {
  var p = state.selectedProfileObj;
  if (!p) return null;
  var merged = Object.assign({}, p.params || {});
  var task = state.selectedTask;
  if (task && p.tasks && p.tasks[task]) {
    Object.assign(merged, p.tasks[task]);
  }
  return merged;
}

// ── launch settings — editable default flags (click in → edit a line → click away to save).
// One textarea holds either the profile's BASE params or one task map. Lines are `flag value`
// pairs; blanking the value removes that flag on blur-persist. Comments (#) and empty lines
// pass through unparsed — only recognized `-x`/`--long` flags round-trip to disk, so junk
// can't be saved (the backend applies this same rule as a second gate).

var SETTINGS_BOXES = { base: "#editor-base", task: "#editor-task" };   // scope → selector
state.settingsSnapshotText = {};  // per box id, raw text when populated — diff base for blur-save
state.settingsSnapshotMaps = {};
state.settingsBoxContexts = {};
state.settingsDirtyBoxes = {};    // box ids where the user typed since populate (re-fill guard)

function settingsLineRe() { return /^(-{1,2}[\w.+-]+)(\s*(?:=|\s+)?(.*))?$/; }

// One line → out[flag] = stringValue. A flag with NO value after it becomes "" —
// that is the DELETE signal (the backend's updated:{k:""} contract). Blank / # lines: ignored.
function parseSettingsLine(line, out, junkSink) {
  var t = String(line == null ? "" : line).trim();
  if (!t || /^#/.test(t)) return;   // comments live in the YAML file on disk only — not re-emitted from boxes
  var m = t.match(settingsLineRe());
  if (!m) { junkSink.push((t.split(/\s+/)[0] || "(unparsable line)").slice(0, 48)); return; }
  out[m[1]] = (m[3] != null ? String(m[3]).trim() : "");   // valueless flag → "" (= remove on save)
}

function settingsToMap(text, onJunk /* optional fn(joinedBadTokens) */) {
  var out = {}, junkSink = [];
  String(text == null ? "" : text).split("\n").forEach(function (rawLine) { parseSettingsLine(rawLine, out, junkSink); });
  if (junkSink.length && typeof onJunk === "function") onJunk(junkSink.join(", "));
  return out;
}

// Map → box lines. Valueless can't come from a disk-loaded map (YAML nulls are dropped at load),
// so bare booleans render as the flag alone — typing them that way means DELETE, which is documented in the hint.
function settingsFromMap(map) {
  var keys = Object.keys(Object.assign({}, map || {})).filter(function (k) {   // flag-shape only; mirrors backend rule
    return String(k).indexOf("-") === 0 && String(k).length >= 2;
  }).sort();
  return keys.map(function (k) {
    var v = map[k];
    return (v == null || String(v).trim() === "") ? k : k + " " + String(v);   // boolean true → "--flag true" via String(true)
  }).join("\n");
}

function settingsContext(boxId) {
  return { profile: state.selectedProfile, task: boxId === "task" ? state.selectedTask : null };
}

function sameSettingsContext(a, b) {
  return !!a && !!b && a.profile === b.profile && a.task === b.task;
}

function typedSettingsMap(text, original) {
  var raw = settingsToMap(text);
  var typed = {};
  Object.keys(raw).forEach(function (key) {
    var value = raw[key];
    if (value === "") return;
    var previous = original && original[key];
    if (typeof previous === "boolean" && /^(true|false)$/i.test(value)) {
      typed[key] = value.toLowerCase() === "true";
    } else if (previous !== undefined && String(previous) === value) {
      typed[key] = previous;
    } else {
      typed[key] = value;
    }
  });
  return { raw: raw, typed: typed };
}

function populateSettingsBox(boxId, map) {
  var el = $(SETTINGS_BOXES[boxId]);
  if (!el) return;
  var source = map || {};
  var text = settingsFromMap(source);
  el.value = text;
  state.settingsSnapshotText[boxId] = text;
  state.settingsSnapshotMaps[boxId] = Object.assign({}, source);
  state.settingsBoxContexts[boxId] = settingsContext(boxId);
  state.settingsDirtyBoxes[boxId] = false;
}

function updateProfileSummary() {
  var p = state.selectedProfileObj;
  var summary = $("#profile-summary");
  if (!p || !summary) return;
  var count = Object.keys(p.params || {}).length;
  summary.textContent = "Profile: " + p.name + " · " + count + " param" + (count === 1 ? "" : "s") + (p.dflash2 ? " · DFlash2" : "");
}

function refreshSettingsEditors() {
  var p = state.selectedProfileObj;
  var baseWrap = $("#settings-editor-wrap");
  var taskWrap = $("#task-override-wrap");
  if (!p || !state.selectedProfile) {
    if (baseWrap) baseWrap.hidden = true;
    if (taskWrap) taskWrap.hidden = true;
    return;
  }
  if (baseWrap) baseWrap.hidden = false;
  var note = $("#editor-note");
  if (note) {
    note.textContent = (p.engine === "strata")
      ? "Strata engine args (strata-<model>.json) — edit, then click away to save. --gpu 0,1 sets both cards."
      : "One flag per line — edit, then click away to save.";
  }
  if (!state.settingsDirtyBoxes.base) populateSettingsBox("base", p.params || {});

  var hasTasks = !!(p.tasks && Object.keys(p.tasks).length);
  var hasTask = hasTasks && !!state.selectedTask && !!p.tasks[state.selectedTask];
  if (taskWrap) taskWrap.hidden = !hasTask;
  if (hasTask) {
    var label = $("#task-override-label");
    if (label) label.textContent = "Task overrides · " + state.selectedTask;
    if (!state.settingsDirtyBoxes.task) populateSettingsBox("task", p.tasks[state.selectedTask] || {});
  }
}

function syncLiveMapFromBox(boxId, mapText) {
  var p = state.selectedProfileObj;
  var context = state.settingsBoxContexts[boxId];
  if (!p || !sameSettingsContext(context, settingsContext(boxId))) return;
  var snapshot = state.settingsSnapshotMaps[boxId] || {};
  var parsed = typedSettingsMap(mapText, snapshot).typed;
  if (context.task) p.tasks[context.task] = parsed;
  else p.params = parsed;
  state.settingsDirtyBoxes[boxId] = mapText !== state.settingsSnapshotText[boxId];
  updateProfileSummary();
}

async function persistSettingsBox(boxId) {
  var el = $(SETTINGS_BOXES[boxId]);
  var context = state.settingsBoxContexts[boxId];
  if (!el || !context || !state.settingsDirtyBoxes[boxId]) return;
  var text = el.value;
  var original = state.settingsSnapshotMaps[boxId] || {};
  var parsed = typedSettingsMap(text, original);
  var updated = {};
  var removed = [];

  Object.keys(original).forEach(function (key) {
    if (!Object.prototype.hasOwnProperty.call(parsed.raw, key) || parsed.raw[key] === "") removed.push(key);
  });
  Object.keys(parsed.raw).forEach(function (key) {
    if (parsed.raw[key] === "") return;
    var value = parsed.typed[key];
    if (!Object.prototype.hasOwnProperty.call(original, key) || JSON.stringify(original[key]) !== JSON.stringify(value)) {
      updated[key] = value;
    }
  });

  if (!Object.keys(updated).length && !removed.length) {
    state.settingsSnapshotText[boxId] = text;
    state.settingsSnapshotMaps[boxId] = parsed.typed;
    state.settingsDirtyBoxes[boxId] = false;
    return;
  }

  var body = { updated: updated, removed: removed };
  if (context.task) body.task = context.task;
  var path = "/api/profiles/" + encodeURIComponent(context.profile) + "/params";
  try {
    var result = await apiPost(path, body);
    var saved = result.params || parsed.typed;
    if (state.selectedProfile === context.profile && state.selectedProfileObj) {
      if (context.task) state.selectedProfileObj.tasks[context.task] = saved;
      else state.selectedProfileObj.params = saved;
      updateProfileSummary();
      updateCmdPreview();
    }
    if (sameSettingsContext(state.settingsBoxContexts[boxId], context) && el.value === text) {
      state.settingsSnapshotText[boxId] = text;
      state.settingsSnapshotMaps[boxId] = Object.assign({}, saved);
      state.settingsDirtyBoxes[boxId] = false;
    }
  } catch (e) {
    showToast("Could not save launch settings: " + e.message, "error");
  }
}

function persistDirtySettings() {
  ["base", "task"].forEach(function (boxId) {
    if (state.settingsDirtyBoxes[boxId]) persistSettingsBox(boxId);
  });
}

function wireSettingsEditors() {
  Object.keys(SETTINGS_BOXES).forEach(function (boxId) {
    var el = $(SETTINGS_BOXES[boxId]);
    if (!el) return;
    el.addEventListener("input", function () {
      syncLiveMapFromBox(boxId, el.value);
      updateCmdPreview();
    });
    el.addEventListener("focusout", function () {
      window.setTimeout(function () {
        var active = document.activeElement;
        if (active === $(SETTINGS_BOXES.base) || active === $(SETTINGS_BOXES.task)) return;
        persistDirtySettings();
      }, 0);
    });
  });
}

// ── fetch helpers ────────────────────────────────────────────────────────────
async function api(path, opts) {
  var res = await fetch(path, opts);
  if (!res.ok) {
    var msg = path + " → " + res.status;
    // Surface FastAPI's detail (task errors, 409 port-busy refusals) so the
    // toast says WHY instead of a bare status code.
    try { var b = await res.json(); if (b && b.detail) msg += ": " + b.detail; } catch (e) {}
    throw new Error(msg);
  }
  return res.json();
}

async function apiPost(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

// ── toast ────────────────────────────────────────────────────────────────────
function showToast(msg, kind) {
  var el = $("#status-toast");
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  el.className = "toast" + (kind ? " " + kind : "");
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(function () { el.hidden = true; }, 3500);
}

// ── data loading ─────────────────────────────────────────────────────────────
async function loadInitial() {
  var res = await Promise.all([
    api("/api/config").catch(function () { return null; }),
    api("/api/status").catch(function () { return null; }),
    api("/api/gpus").catch(function () { return { gpus: [] }; }),
    api("/api/profiles").catch(function () { return { profiles: [] }; }),
    api("/api/categories").catch(function () { return { categories: [], total: 0 }; }),
    api("/api/downloads").catch(function () { return {}; }),
    api("/api/cpu").catch(function () { return null; }),
    api("/api/render-status").catch(function () { return null; }),
  ]);
  state.config = res[0];
  state.status = res[1];
  state.gpus = (res[2] && res[2].gpus) || [];
  state.cpu = res[6] || null;
  state.profiles = ((res[3] && res[3].profiles) || []).filter(function (p) { return !p.error; });
  state.categories = (res[4] && res[4].categories) || [];
  state.downloads = res[5] || {};
  state.renderStatus = res[7] || null;
  syncDownloadsToProfiles();
}

async function refreshAll() {
  try {
    var res = await Promise.all([
      api("/api/gpus").catch(function () { return null; }),
      api("/api/status").catch(function () { return null; }),
      api("/api/downloads").catch(function () { return null; }),
      api("/api/cpu").catch(function () { return null; }),
      api("/api/render-status").catch(function () { return null; }),
    ]);
    if (res[0]) state.gpus = res[0].gpus || [];
    if (res[3]) state.cpu = res[3];
    if (res[1]) state.status = res[1];
    if (res[2]) state.downloads = res[2] || {};
    if (res[4]) state.renderStatus = res[4];
    syncDownloadsToProfiles();
    renderStatus();
    renderGpus();
    renderCpu();
    renderRenders();
    renderProfileTable();
    renderSubtitle();
    scheduleFit();  // free memory moves
  } catch (e) { /* transient — keep last good state */ }
}

// One refresh at a time, and none for a tab nobody is looking at.
async function poll() {
  if (document.hidden || state.polling) return;
  state.polling = true;
  try { await refreshAll(); } finally { state.polling = false; }
}

// ── renderers ────────────────────────────────────────────────────────────────
function renderSubtitle() {
  var el = $("#subtitle");
  if (!el || !state.config) return;
  var cards = state.gpus.length ? state.gpus.length : "no";
  el.textContent = "llama serve · " + cards + " × RTX · port " + state.config.port;
}

function estimateFromName(model) {
  if (!model) return null;
  var bits = {
    Q2_K: 5, Q3_K_S: 4.5, Q3_K_M: 4.9, Q3_K_L: 5.1,
    Q4_0: 4, Q4_1: 5, Q4_K_S: 4.5, Q4_K_M: 5,
    Q5_0: 5.5, Q5_1: 6.5, Q5_K_S: 5.75, Q5_K_M: 6.25,
    Q6_K: 6.5625, Q8_0: 8.5,
  };
  var m = model.match(/:(Q\d_K_[A-Z0-9]+|Q\d_\d+)$/);
  var bpe = m ? bits[m[1]] : null;
  var sizeM = model.match(/(\d+)[BM]?/);
  if (!bpe || !sizeM) return null;
  var paramsB = parseInt(sizeM[1], 10) * 1e9;
  return (paramsB * bpe) / 8 / 1e9;
}

// ── download cell ─────────────────────────────────────────────────────────────
function fmtBytes(n) {
  if (!n || isNaN(n)) return "—";
  if (n < 1024) return n + " B";
  if (n < 1048576) return (n / 1024).toFixed(0) + " KB";
  if (n < 1073741824) return (n / 1048576).toFixed(1) + " MB";
  return (n / 1073741824).toFixed(1) + " GB";
}

// Merge freshly polled /api/downloads states into the profile rows so the
// download cell shows live progress on every refresh cycle.
function syncDownloadsToProfiles() {
  if (!state.profiles || !state.downloads) return;
  state.profiles.forEach(function (p) {
    // Strata owns its model files (Strata-data via setup.sh) — the HF download
    // registry never applies; a stale error entry for an informational ref must
    // not show Retry or poison p.cached. Readiness comes from engine install.
    if (p.engine === "strata") { p.download = null; return; }
    var ref = p.model || "";
    var dl = state.downloads[ref];
    if (dl) {
      p.download = dl;
      p.cached = dl.status === "cached" || p.cached;
    } else if (!p.cached) {
      p.download = { status: "not_downloaded" };
    }
  });
}

function renderDownloadCell(p) {
  var dl = p.download || {};
  var status = dl.status || "";
  var model = p.model || "";

  // Strata owns its weights (setup.sh → Strata-data): the HF download cell is
  // not applicable — badge it Cached regardless of what cached/download fields
  // say, so an old backend's repo-id error can never render Error/Retry here.
  if (p.engine === "strata") {
    return '<td class="col-dl"><span class="dl-badge dl-cached">Cached</span></td>';
  }

  // Already on disk → green badge, no action needed.
  if (p.cached && status !== "downloading" && status !== "pending") {
    return '<td class="col-dl"><span class="dl-badge dl-cached">Cached</span></td>';
  }

  // In progress — progress bar with live percentage + cancel.
  if (status === "downloading" || status === "pending") {
    var pct = typeof dl.progress === "number" ? dl.progress : 0;
    var downloaded = fmtBytes(dl.downloaded_bytes);
    var total = fmtBytes(dl.total_bytes);
    var label = dl.filename ? dl.filename.split("/").pop() : "Downloading…";
    return '<td class="col-dl">' +
      '<div class="dl-progress" title="' + esc(label) + '">' +
        '<div class="meter dl-meter"><div class="meter-fill dl-fill" style="width:' + pct.toFixed(1) + '%"></div></div>' +
        '<span class="dl-pct">' + pct.toFixed(1) + '%</span>' +
      "</div>" +
      '<div class="dl-sub">' + downloaded + (dl.total_bytes ? " / " + total : "") + "</div>" +
      '<button class="btn-mini btn-cancel" type="button" data-dl-model="' + esc(model) + '">Cancel</button>' +
      "</td>";
  }

  // Failed or canceled — error badge + retry.
  if (status === "error" || status === "canceled") {
    var err = dl.error ? esc(dl.error) : "Download failed";
    return '<td class="col-dl">' +
      '<span class="dl-badge dl-error" title="' + err + '">Error</span>' +
      '<button class="btn-mini btn-retry" type="button" data-dl-model="' + esc(model) + '">Retry</button>' +
      "</td>";
  }

  // Not cached, no active download → offer the download button.
  return '<td class="col-dl">' +
    '<button class="btn-mini btn-download" type="button" data-dl-model="' + esc(model) + '">Download</button>' +
    "</td>";
}

function renderProfileTable() {
  var body = $("#profile-rows");
  var empty = $("#profiles-empty");
  if (!body) return;
  var searchEl = $("#profile-search");
  var filter = (searchEl && searchEl.value || "").trim().toLowerCase();
  var rows = state.profiles.filter(function (p) {
    return !filter ||
      p.name.toLowerCase().indexOf(filter) !== -1 ||
      (p.model || "").toLowerCase().indexOf(filter) !== -1;
  });
  if (empty) empty.hidden = !(!rows.length && state.profiles.length);

  body.innerHTML = rows.map(function (p) {
    var dual = Array.isArray(p.cuda_devices) && p.cuda_devices.length > 1;
    var gpuTag = p.cuda_devices && p.cuda_devices.length
      ? '<span class="tag ' + (dual ? "tag-dual" : "tag-single") + '">GPU ' + p.cuda_devices.join(", ") + "</span>"
      : '<span class="tag tag-off">auto</span>';
    var dflash = p.dflash2
      ? '<span class="tag tag-on">on</span>'
      : '<span class="tag tag-off">off</span>';
    var active = p.name === state.selectedProfile ? " active" : "";
    var modelName = (p.model || "").split("/").pop();
    // Prefer the server estimate: real GGUF file size + ctx-sized KV cache,
    // divided across this profile's GPUs. Fall back to name-parsing only when
    // an older backend doesn't send the field yet.
    var est = (typeof p.vram_est_gb_per_gpu === "number") ? p.vram_est_gb_per_gpu : estimateFromName(p.model);
    // KV cache on the GPU at this profile's context size; 0 = --no-kv-offload keeps it in RAM.
    var kv = p.kv_cache_gb;
    var kvCell = (typeof kv === "number")
      ? (kv > 0 ? esc(fmtGb(kv)) : '<span class="tag tag-off">RAM</span>')
      : "–";
    // Strata owns its model files + GPU layout — llama VRAM/KV math is N/A; badge instead.
    var vramCell = p.engine === "strata"
      ? '<span class="engine-badge">Strata</span>'
      : (est ? est.toFixed(1) + " GB" : "–");
    return '<tr data-profile="' + esc(p.name) + '" class="' + active + '">' +
      '<td class="td-profile">' + esc(p.name) + "</td>" +
      '<td class="td-model" title="' + esc(p.model || "") + '">' + esc(modelName) + "</td>" +
      '<td class="td-vram">' + vramCell + "</td>" +
      '<td class="td-kv">' + kvCell + "</td>" +
      "<td>" + gpuTag + "</td>" +
      "<td>" + dflash + "</td>" +
      renderDownloadCell(p) +
      "</tr>";
  }).join("");
}

// One delegated handler, wired once at boot: #profile-rows outlives every render.
function onProfileTableClick(e) {
  var target = e.target;
  var model = target.getAttribute("data-dl-model");
  if (target.classList.contains("btn-cancel")) return cancelDownload(model);
  if (target.classList.contains("btn-download") || target.classList.contains("btn-retry")) return startDownload(model);
  // Row click → Select (but not when clicking around the download cell).
  var tr = target.closest("tr");
  if (tr && !target.closest(".col-dl")) selectProfile(tr.getAttribute("data-profile"));
}

function renderStatus() {
  var badge = $("#status-badge");
  var detail = $("#status-detail");
  if (!badge || !detail) return;
  var s = state.status;
  renderSecondModel();
  renderFailures();
  // Persistent loaded-model row: always in sync with the live /api/status
  // snapshot, so it stays correct across page refreshes and reconnects.
  var lm = $("#loaded-model");
  var lmName = $("#loaded-model-name");
  if (lm && lmName) {
    var runningModel = (s && s.running) ? shortModel(s.model || "", s.profile || "") : "";
    lm.hidden = !runningModel;
    if (runningModel) {
      lmName.textContent = runningModel;
      lm.title = s.model || runningModel;
      lm.classList.toggle("starting", !s.healthy);
    } else {
      lmName.textContent = "";
      lm.title = "";
    }
  }
  if (!s) {
    badge.textContent = "unknown";
    badge.className = "status-badge error";
    detail.textContent = "Status unavailable";
    return;
  }
  if (!s.running) {
    badge.textContent = "stopped";
    badge.className = "status-badge stopped";
    detail.textContent = "Not running";
  } else if (s.healthy) {
    badge.textContent = "running";
    badge.className = "status-badge running";
    var modelPart = s.model ? " · " + shortModel(s.model, s.profile || "") : "";
    var taskPart = s.task ? " · task " + s.task : "";
    detail.textContent = "PID " + s.pid + " · :" + s.port + " · healthy" + modelPart + taskPart;
  } else {
    badge.textContent = "starting";
    badge.className = "status-badge running";
    var modelPart2 = s.model ? " · " + shortModel(s.model, s.profile || "") : "";
    var taskPart2 = s.task ? " · task " + s.task : "";
    detail.textContent = "PID " + s.pid + " · :" + s.port + " · waiting for /health" + modelPart2 + taskPart2;
  }
}

// The status of one of the two models; an older backend only reports the main one.
function slotStatus(slot) {
  var slots = (state.status && state.status.slots) || [];
  for (var i = 0; i < slots.length; i++) if (slots[i].slot === slot) return slots[i];
  return slot === "main" ? state.status : null;
}

// Models that died on their own, and what was brought back. Rebuilt only when
// the news changes, so an opened log stays open across refreshes.
function renderFailures() {
  var box = $("#failure-notes");
  if (!box) return;
  var news = ["main", "second"].map(function (slot) {
    return { slot: slot, failure: (slotStatus(slot) || {}).failure };
  }).filter(function (n) { return n.failure; });
  var key = JSON.stringify(news);
  if (key === state.failureKey) return;
  state.failureKey = key;
  box.innerHTML = news.map(function (n) {
    var f = n.failure;
    var after = f.recovered
      ? (f.recovered === f.profile ? "It was started again." : f.recovered + " is running again.")
      : f.recover_error ? "Bringing the last model back failed too: " + f.recover_error : "";
    return '<div class="failure-note">' +
      "<strong>" + esc(f.profile + (f.phase === "running" ? " crashed" : " failed to load")) + "</strong>" +
      "<p>" + esc(f.reason) + (after ? "<br>" + esc(after) : "") + "</p>" +
      '<button class="btn-mini" type="button" data-failure-log="' + esc(f.log || "") + '">Show log</button> ' +
      '<button class="btn-mini" type="button" data-failure-dismiss="' + n.slot + '">Dismiss</button>' +
      '<pre class="cmd-preview" hidden></pre></div>';
  }).join("");
}

async function onFailureClick(e) {
  var log = e.target.getAttribute("data-failure-log");
  var slot = e.target.getAttribute("data-failure-dismiss");
  try {
    if (log) {
      var pre = e.target.parentNode.querySelector("pre");
      if (pre.hidden) {
        var res = await api("/api/logs/history/" + encodeURIComponent(log) + "?lines=60");
        pre.textContent = (res.lines || []).join("\n") || "(empty log)";
      }
      pre.hidden = !pre.hidden;
      e.target.textContent = pre.hidden ? "Show log" : "Hide log";
    } else if (slot) {
      await apiPost("/api/failure/dismiss?slot=" + slot);
      refreshAll().catch(function () {});
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderSecondModel() {
  var row = $("#second-slot");
  if (!row) return;
  var s = slotStatus("second");
  var on = !!(s && s.running);
  row.hidden = !on;
  $("#stop-btn").textContent = on ? "Stop main" : "Stop";
  if (!on) return;
  row.classList.toggle("starting", !s.healthy);
  $("#second-name").textContent = shortModel(s.model || "", s.profile || "");
  $("#second-detail").textContent = [
    s.healthy ? "healthy" : "starting",
    s.gpus && s.gpus.length ? "GPU " + s.gpus.join(", ") : "",
    s.task ? "task " + s.task : "",
    s.url || ":" + s.port,
  ].filter(Boolean).join(" · ");
}

// Short display name for the running model: prefer a real profile short-name,
// else derive one from an HF-style id (repo/weight.gguf → weight without ext;
// "org/Swift-Qwen3.8-27B-GGUF:Q8_0" → "Swift-Qwen3.8-27B Q8_0"). A non-descriptive
// profile like the adoption snapshot's literal "external" is skipped so the row
// never displays that word as if it were a model name; with NO id at all there's
// nothing to show (the caller hides the row).
function shortModel(modelId, profile) {
  var NON_DESCRIPTOR = {"": true, external: true};
  if (!modelId && !profile) return "";
  if (profile && !NON_DESCRIPTOR[String(profile)]) return String(profile);
  if (!modelId) return "";
  var seg = String(modelId).split("/").pop().replace(/\.gguf$/i, "");
  // "…-Name-GGUF:Q8_0" → split on the quant tag; drop the repo-name artifact "-GGUF".
  if (seg.indexOf(":") !== -1) {
    var base = seg.slice(0, seg.lastIndexOf(":")).replace(/[-_]GGUF$/i, "").trim();
    return base + " " + seg.slice(seg.lastIndexOf(":") + 1); // e.g. "Swift-Qwen3.8-27B Q8_0"
  }
  var dot = seg.lastIndexOf(".");
  return (dot > -1 ? seg.slice(0, dot) : seg).replace(/[-_]GGUF$/i, "");
}

function renderGpus() {
  var grid = $("#gpu-grid");
  var none = $("#gpu-none");
  if (!grid) return;
  if (!state.gpus.length) {
    grid.innerHTML = "";
    if (none) none.hidden = false;
    return;
  }
  if (none) none.hidden = true;
  grid.innerHTML = state.gpus.map(function (g) {
    var used = Math.max(0, g.total_gb - g.free_gb);
    // Stacked VRAM breakdown of what physically holds the card's memory:
    //   weights  (purple) — llama-server minus its KV cache slice
    //   kv       (teal)   — estimated KV portion on this card
    //   other    (blue)   — desktop/browser/other processes, from nvidia-smi
    var hasBreakdown = (typeof g.weights_gb === "number");
    var weightsGb = hasBreakdown ? Math.max(0, g.weights_gb) : Math.max(0, used - ((typeof g.kv_cache_gb === "number") ? g.kv_cache_gb : 0));
    var kv = (typeof g.kv_cache_gb === "number") ? Math.max(0, g.kv_cache_gb) : 0;
    if (!hasBreakdown) {
      // Older API / no process table: attribute the whole used span minus KV
      // to weights so the bar still sums correctly.
      weightsGb = Math.min(weightsGb, Math.max(0, used - kv));
    }
    var otherGb = hasBreakdown ? Math.max(0, used - g.weights_gb - kv) : 0;
    var pctW = g.total_gb ? (weightsGb / g.total_gb) * 100 : 0;
    var pctKV = g.total_gb ? (kv / g.total_gb) * 100 : 0;
    var pctO = g.total_gb ? (otherGb / g.total_gb) * 100 : 0;
    // Guard against rounding drift pushing the stack past 100%.
    if (pctW + pctKV + pctO > 100) {
      var f = 100 / (pctW + pctKV + pctO);
      pctW *= f; pctKV *= f; pctO *= f;
    }
    // Temp meter runs on a FIXED 0 → shutdown-temp scale. The ceiling is the
    // card's programmed thermal-shutdown point (nvidia-smi "GPU Shutdown
    // Temp", static per model — 98 C on the RTX 3090s; the backend reads it
    // once from the VBIOS and sends it as shutdown_c). Linear from 0, so the
    // bar never rescales between polls and cards compare apples-to-apples.
    var tempPct = (g.shutdown_c && g.temp_c != null)
      ? Math.max(0, Math.min(100, (g.temp_c / g.shutdown_c) * 100))
      : 0;
    var short = g.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
    // Which model this card is serving: the running snapshot's model, shown on
    // every card that actually holds llama-server weights after a refresh.
    var runModel = (state.status && state.status.running) ? shortModel(state.status.model || "", state.status.profile || "") : "";
    if (g.models) runModel = g.models.map(function (m) {
      return m.name.indexOf("/") === -1 ? m.name : shortModel(m.name, "");  // profile name, else a model ref
    }).join(" + ");
    var modelLabel = runModel && hasBreakdown && g.weights_gb > 0.05
      ? '<div class="gpu-model">' + esc(runModel) + "</div>"
      : "";
    var kvLabel = kv > 0
      ? '<div class="gpu-vram-sub">+ ' + kv.toFixed(1) + " GB KV cache</div>"
      : "";
    return '<div class="gpu-card' + ((runModel && hasBreakdown && g.weights_gb > 0.05) ? " serving" : "") + '" data-gpu="' + g.index + '">' +
      '<div class="gpu-head"><span class="gpu-name">' + esc(short) + '</span>' +
      '<span class="gpu-idx">GPU ' + g.index + "</span></div>" +
      modelLabel + 
      "<div>" +
      '<span class="gpu-vram-big">' + used.toFixed(1) + '<span style="font-size:13px;font-weight:500;color:var(--text-muted)"> GB used</span></span>' +
      '<div class="gpu-vram-sub">of ' + g.total_gb.toFixed(0) + " GB · " + g.free_gb.toFixed(1) + " GB free</div>" +
      kvLabel +
      (hasBreakdown && (weightsGb > 0.05 || otherGb > 0.05)
        ? '<div class="gpu-vram-sub" style="font-size:11px">' +
            weightsGb.toFixed(1) + " GB weights + buffers" +
            (otherGb > 0.05 ? ' · ' + otherGb.toFixed(1) + " GB other" : "") +
          "</div>"
        : "") +
      '<div class="meter meter-vram" style="margin-top:8px">' +
        '<div class="meter-fill vram" style="left:0;width:' + pctW.toFixed(2) + '%"></div>' +
        (pctKV > 0.05 ? '<div class="meter-fill vram-kv" style="left:' + pctW.toFixed(2) + '%;width:' + pctKV.toFixed(2) + '%"></div>' : "") +
        (pctO > 0.1 ? '<div class="meter-fill vram-other" style="left:' + (pctW + pctKV).toFixed(2) + '%;width:' + pctO.toFixed(2) + '%"></div>' : "") +
      "</div>" +
      "</div>" +
      '<div class="gpu-stat-row">' +
      '<div class="gpu-stat"><div class="gpu-stat-label"><span>Utilization</span><span class="gpu-stat-value">' + g.util_pct + '%</span></div>' +
      '<div class="meter"><div class="meter-fill util" style="width:' + g.util_pct + '%"></div></div></div>' +
      '<div class="gpu-stat"><div class="gpu-stat-label"><span>Temp</span><span class="gpu-stat-value">' + g.temp_c + '°C' +
        (g.shutdown_c ? '<span style="font-weight:500;color:var(--text-muted)"> / ' + g.shutdown_c + '°C</span>' : "") +
      '</span></div>' +
      '<div class="meter"><div class="meter-fill temp" style="width:' + tempPct.toFixed(2) + '%"></div></div></div>' +
      "</div></div>";
  }).join("");
}

// CPU + RAM row in the Resources card. Pulled from /api/cpu every poll cycle;
// a single aggregate utilization % (1s delta over /proc/stat), 1-min load avg,
// and RAM used/total with its own meter. Falls back to "–" if the backend
// didn't send data yet (first paint before the first fetch resolves).
function renderCpu() {
  var row = document.getElementById("cpu-row");
  if (!row || !state.cpu) return;
  var c = state.cpu;
  var cpuPct = (typeof c.cpu_pct === "number") ? c.cpu_pct : 0;
  var mem = c.mem || {};
  var load1 = c.load_avg && typeof c.load_avg[0] === "number" ? c.load_avg[0] : 0;

  document.getElementById("cpu-pct").textContent = cpuPct.toFixed(0) + "%";
  document.getElementById("cpu-fill").style.width = Math.min(100, cpuPct).toFixed(1) + "%";
  document.getElementById("cpu-load").textContent = load1.toFixed(2);
  document.getElementById("cpu-cores").textContent = (c.cores || 1) + " cores";

  var memEl = document.getElementById("cpu-mem");
  var memFill = document.getElementById("cpu-mem-fill");
  var memSub = document.getElementById("cpu-mem-sub");
  if (memEl && memFill && memSub) {
    if (typeof mem.total_gb === "number") {
      memEl.textContent = mem.pct.toFixed(0) + "%";
      memFill.style.width = Math.min(100, mem.pct).toFixed(1) + "%";
      memSub.textContent = fmtGb(mem.used_gb) + " of " + fmtGb(mem.total_gb);
    } else {
      memEl.textContent = "–";
      memFill.style.width = "0%";
      memSub.textContent = "";
    }
  }
}


function renderRenders() {
  var doc = state.renderStatus || {};
  var banner = $("#spacewalk-banner");
  var badge = $("#render-badge");
  var updated = $("#render-updated");
  var empty = $("#renders-empty");
  var grid = $("#render-grid");
  if (!grid) return;

  var sw = doc.spacewalk || {};
  if (banner) {
    banner.hidden = !sw.active;
    if (sw.active) {
      banner.innerHTML = "Spacewalk active: <code>" + esc(sw.payload || "GPU payload") + "</code> — log " +
        "<code>" + esc(sw.log_path || "~/.local/state/gpu-spacewalk/latest.log") + "</code>";
    }
  }
  if (updated) updated.textContent = doc.updated_at ? String(doc.updated_at).replace(/[T ].*/, "") ? timeShort(doc.updated_at) : "" : "";

  var comfy = doc.comfy || {};
  var krea2 = doc.krea2 || {};
  var mesh = doc.mesh || {};
  var clip = doc.clip || {};
  var comfyActive = !!(comfy.server_up && (Number(comfy.queue_running || 0) > 0 || Number(comfy.queue_remaining || 0) > 0));
  var krea2Active = !!(krea2.server_up && Number(krea2.queue_len || 0) > 0);
  var meshActive = !!mesh.active_session_id || (!!mesh.stage && !/^(idle|done|complete|completed)$/i.test(String(mesh.stage)));
  var clipActive = !!clip.active_request_id || /running|rendering|queued|pending|generating/i.test(String(clip.state || ""));
  var anyActive = comfyActive || krea2Active || meshActive || clipActive;

  if (badge) {
    badge.className = "status-badge " + (anyActive ? "running" : "stopped");
    badge.textContent = anyActive ? "rendering" : "idle";
  }
  if (empty) empty.hidden = anyActive;

  var tiles = [
    renderTile("ComfyUI", comfy, comfy.base_url || "http://127.0.0.1:8188",
      comfy.server_up ? (comfyActive ? "rendering" : "idle") : "down",
      comfy.last_artifact,
      [
        comfy.queue_running != null ? "run " + comfy.queue_running : "",
        comfy.queue_remaining != null ? "queue " + comfy.queue_remaining : "",
        comfy.gpu_mem_used_gb != null ? fmtGb(comfy.gpu_mem_used_gb) : "",
        comfy.gpu_util_pct != null ? comfy.gpu_util_pct + "%" : "",
      ],
      comfy.events),
    renderTile("Krea2 Studio", krea2, krea2.base_url || "http://127.0.0.1:8768",
      krea2.server_up ? (krea2Active ? "rendering" : "idle") : "down",
      krea2.last_artifact,
      [
        krea2.queue_len != null ? "queue " + krea2.queue_len : "",
        krea2.free_gi != null ? "free " + krea2.free_gi + " Gi" : "",
        krea2.registry_size != null ? "LoRAs " + krea2.registry_size : "",
        krea2.vram_ok === false ? "VRAM gate closed" : "",
      ],
      krea2.events),
    renderTile("Mesh Studio", mesh, mesh.base_url || "/sculpt/",
      mesh.stage || (mesh.active_session_id ? "active" : "idle"),
      mesh.last_artifact,
      [
        mesh.active_session_id ? "session " + mesh.active_session_id : "",
        mesh.stage ? "stage " + mesh.stage : "",
        mesh.free_gpu_gate != null ? "GPU gate " + mesh.free_gpu_gate : "",
      ],
      mesh.events),
    renderTile("Clip Maker", clip, clip.base_url || "http://127.0.0.1:8193",
      clip.state || (clip.active_request_id ? "active" : "idle"),
      clip.last_artifact,
      [
        clip.active_request_id ? "request " + clip.active_request_id : "",
        clip.video_progress_pct != null ? "video " + Math.round(Number(clip.video_progress_pct)) + "%" : "",
      ],
      clip.events),
  ].filter(Boolean);

  grid.innerHTML = tiles.join("");
}

function timeShort(iso) {
  try {
    var d = new Date(iso);
    if (isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch (e) {
    return "";
  }
}

function renderTile(name, section, href, stateText, artifact, meta, events) {
  if (!section || !Object.keys(section).length) return "";
  var active = /rendering|active|queued|pending|generating|mesh|rigging|bake/i.test(String(stateText || ""));
  var metas = (meta || []).filter(function (x) { return x !== null && x !== undefined && String(x).length; });
  var evs = (events || []).slice(-3).map(function (ev) {
    var msg = ev && ev.message ? ev.message : String(ev);
    var at = ev && ev.at ? timeShort(ev.at) + " " : "";
    return "<li>" + esc(at + msg) + "</li>";
  }).join("");
  return '<article class="render-tile' + (active ? " active" : "") + '">' +
    '<div class="render-tile-head"><h3>' + esc(name) + '</h3>' +
      '<a class="render-link" href="' + esc(href || "#") + '" target="_blank" rel="noopener noreferrer">open ↗</a></div>' +
    '<div class="render-state">' + esc(stateText || "idle") + "</div>" +
    (artifact ? '<div class="render-artifact">' + esc(artifact) + "</div>" : "") +
    (metas.length ? '<div class="render-meta">' + metas.map(function (m) { return "<span>" + esc(m) + "</span>"; }).join("") + "</div>" : "") +
    (evs ? '<ul class="render-events">' + evs + "</ul>" : "") +
    "</article>";
}

// ── selection + launch card ──────────────────────────────────────────────────
function fillTaskDropdown() {
  var sel = $("#launch-task");
  if (!sel) return;
  var p = state.selectedProfileObj;
  var names = (p && p.tasks) ? Object.keys(p.tasks) : [];
  sel.innerHTML = '<option value="">Select task…</option>' +
    names.map(function (n) {
      return '<option value="' + esc(n) + '">' + esc(n.charAt(0).toUpperCase() + n.slice(1)) +
        (n === p.default_task ? " (default)" : "") + "</option>";
    }).join("");
  sel.hidden = !names.length;
  sel.disabled = false;
  var selected = names.indexOf(state.selectedTask) >= 0 ? state.selectedTask : null;
  state.selectedTask = selected;
  sel.value = selected || "";
  updateLaunchGate();
}

// True when a profile declares task lanes and one must be picked before launch.
// NOTE: an EMPTY tasks map ({}) is still truthy — profiles without tasks (e.g.
// engine:strata, whose params are owned by strata-<model>.json) always serialize
// "tasks": {} from the API, so gate on the key COUNT, never on object presence.
function needsTaskSelection(p) {
  return !!(p && p.tasks && Object.keys(p.tasks).length);
}

function updateLaunchGate() {
  var btn = $("#launch-btn");
  if (!btn) return;
  // Mandatory: a profile with tasks must have a task picked before launch.
  // (No-target launches stay clickable and toast, matching the original UX.)
  btn.disabled = needsTaskSelection(state.selectedProfileObj) && !state.selectedTask;
}

function fillLaunchCard() {
  var p = state.selectedProfileObj;
  var model = $("#launch-model");
  var cuda = $("#launch-cuda");
  var summary = $("#profile-summary");
  fillTaskDropdown();
  refreshSettingsEditors();
  var save = $("#save-defaults");
  if (save) save.hidden = !p || !state.selectedProfile || p.engine === "strata";
  if (!p) return;
  if (model) model.value = p.model || "";
  // Strata's port is fixed in its own config, so it can only be the main model.
  var slot = $("#launch-slot");
  if (slot) {
    slot.options[1].disabled = p.engine === "strata";
    if (p.engine === "strata") slot.value = "main";
  }
  if (cuda && !state.gpuEdited) cuda.value = (p.cuda_devices || []).join(",");
  if (summary) {
    var nParams = Object.keys(p.params || {}).length;
    summary.hidden = false;
    summary.textContent = "Profile: " + p.name + " · " + nParams + " param" + (nParams === 1 ? "" : "s") + (p.dflash2 ? " · DFlash2" : "");
  }
}

function selectProfile(name) {
  var p = null;
  for (var i = 0; i < state.profiles.length; i++) {
    if (state.profiles[i].name === name) { p = state.profiles[i]; break; }
  }
  persistDirtySettings();
  state.settingsSnapshotText = {};
  state.settingsSnapshotMaps = {};
  state.settingsBoxContexts = {};
  state.settingsDirtyBoxes = {};
  state.selectedProfile = name;
  state.selectedProfileObj = p || { name: name, model: "", cuda_devices: [], params: {}, dflash2: false, tasks: {} };
  state.selectedTask = (p && p.default_task) || null;
  state.gpuEdited = false;
  fillLaunchCard();
  renderProfileTable();
  updateCmdPreview();
  // background: fetch the full profile to enrich params (best-effort)
  api("/api/profiles/" + encodeURIComponent(name)).then(function (full) {
    if (state.selectedProfile === name) {
      state.selectedProfileObj = full;
      fillLaunchCard();
      updateCmdPreview();
    }
  }).catch(function () {});
}

function updateCmdPreview() {
  var el = $("#cmd-preview");
  if (!el) return;
  scheduleFit();
  var cfg = state.config || {};
  var p = state.selectedProfileObj;
  var modelEl = $("#launch-model");
  var model = (modelEl && modelEl.value) || "";
  if (!p && !model) { el.textContent = ""; return; }
  // Strata rows: the command IS the setup-written run script; the editor's
  // params mirror strata-<model>.json (shown after the script for reference).
  if (p && p.engine === "strata") {
    var sTxt = (p.strata_script || (p.strata && p.strata.script) || "run-<model>.sh");
    var sParams = effectiveParams();
    Object.keys(sParams || {}).forEach(function (k) {
      var v = sParams[k];
      if (typeof v === "boolean") { if (v) sTxt += "  " + k; }
      else sTxt += "  " + k + " " + v;
    });
    el.textContent = sTxt;
    return;
  }
  var useDflash = !!(p && p.dflash2);
  var bin = useDflash && cfg.dflash2_bin ? cfg.dflash2_bin : cfg.llama_bin;
  var sub = useDflash ? "" : " serve";
  var cudaEl = $("#launch-cuda");
  var cuda = (cudaEl && cudaEl.value) || "";
  var mm = model || (p && p.model) || "";
  var txt = "CUDA_VISIBLE_DEVICES=" + (cuda || "auto") + " " + bin + sub + " -hf " + mm;
  if (cuda) txt += "  # GPU " + cuda;
  // Show the effective params: base + selected task merged on top.
  var params = effectiveParams();
  var keys = params ? Object.keys(params) : [];
  for (var i = 0; i < keys.length; i++) {
    var k = keys[i];
    var value = params[k];
    if (typeof value === "boolean") {
      if (value) txt += "  " + k;
    } else {
      txt += "  " + k + " " + value;
    }
  }
  el.textContent = txt;
}

// ── actions ──────────────────────────────────────────────────────────────────
// Would the current choice fit in GPU memory right now? null when unknown.
async function fetchFit() {
  if (!state.selectedProfile || (needsTaskSelection(state.selectedProfileObj) && !state.selectedTask)) return null;
  var query = new URLSearchParams({
    profile: state.selectedProfile,
    task: state.selectedTask || "",
    slot: ($("#launch-slot") || {}).value || "main",
    cuda_devices: (($("#launch-cuda") || {}).value || "").trim(),
  });
  return api("/api/fit?" + query).catch(function () { return null; });
}

function scheduleFit() {
  clearTimeout(state.fitTimer);
  state.fitTimer = setTimeout(async function () {
    var turn = state.fitTurn = (state.fitTurn || 0) + 1;
    var fit = await fetchFit();
    var note = $("#fit-note");
    if (!note || turn !== state.fitTurn) return;  // a newer choice is being checked
    note.hidden = !(fit && fit.fits !== null);
    if (note.hidden) return;
    note.classList.toggle("bad", !fit.fits);
    note.textContent = fit.fits
      ? "Fits: needs about " + fit.need_gb + " GB (" + (fit.measured ? "measured last time" : "estimate") + "), " +
        (fit.gpus.length ? "GPU " + fit.gpus.join(", ") + " has " : "") + fit.free_gb + " GB free."
      : fit.message;
  }, 250);
}

async function saveDefaults() {
  var name = state.selectedProfile;
  if (!name) return;
  try {
    var res = await apiPost("/api/profiles/" + encodeURIComponent(name) + "/defaults", {
      task: state.selectedTask || "",
      cuda_devices: (($("#launch-cuda") || {}).value || "").trim(),
    });
    state.profiles.concat(state.selectedProfileObj).forEach(function (p) {
      if (p && p.name === name) { p.default_task = res.default_task; p.cuda_devices = res.cuda_devices; }
    });
    state.gpuEdited = false;
    fillTaskDropdown();
    renderProfileTable();
    showToast("Saved as " + name + "'s default", "success");
  } catch (e) {
    showToast("Not saved: " + e.message, "error");
  }
}

async function launch() {
  var modelEl = $("#launch-model");
  var model = (modelEl && modelEl.value) || "";
  if (!state.selectedProfile && !model) {
    showToast("Select a profile or enter a model first", "error");
    return;
  }
  // Task mode: mandatory when the selected profile declares tasks.
  var p = state.selectedProfileObj;
  if (state.selectedProfile && needsTaskSelection(p) && !state.selectedTask) {
    showToast("Pick a task mode first", "error");
    return;
  }
  var btn = $("#launch-btn");
  if (btn) btn.disabled = true;
  try {
    var body = {
      profile: state.selectedProfile || null,
      model: state.selectedProfile ? undefined : model,
      // base + task merged: the backend applies these on top of the task lane
      extra_params: (state.selectedProfile && effectiveParams()) || {},
      dflash2: !!(p && p.dflash2),
      task: state.selectedProfile ? (state.selectedTask || undefined) : undefined,
      slot: ($("#launch-slot") || {}).value || "main",
      // GPU choice for this launch; blank = auto-assign (as the preview shows).
      cuda_devices: (($("#launch-cuda") || {}).value || "").trim(),
    };
    // A serve is already holding the port: go through the atomic switch
    // endpoint, which stops the running model FOR REAL (process reaped, port
    // freed) before launching this one — never two models on one slot.
    var current = slotStatus(body.slot);
    var running = current && current.running;
    var path = running ? "/api/switch" : "/api/launch";
    var cur = (current && current.profile) || "the running model";
    var fit = await fetchFit();
    var ask = [];
    // A blocked launch is refused by the server, with its reason; no need to ask first.
    if (fit && fit.fits === false && !fit.blocked) {
      ask.push(fit.message + " Part of it would run on the CPU and be slow, or it may not start.");
    }
    if (running) ask.push("Stop " + cur + " and launch this profile instead?");
    else if (ask.length) ask.push("Launch anyway?");
    if (ask.length && typeof window.confirm === "function" && !window.confirm(ask.join("\n\n"))) {
      return;  // finally-block re-enables the button
    }
    var res = await apiPost(path, body);
    if (res.status === "already_running") {
      showToast("Already running (PID " + (res.pid || "?") + ")", "error");
    } else if (running) {
      showToast("Switched — stopping " + cur + ", launching PID " + (res.pid || "?"), "success");
    } else {
      showToast("Launched — PID " + (res.pid || "?"), "success");
    }
    refreshAll().catch(function () {});
  } catch (e) {
    showToast("Launch failed: " + e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
    updateLaunchGate();
  }
}

async function stop(slot) {
  slot = slot === "second" ? "second" : "main";  // also called with a click event
  var name = (slotStatus(slot) || {}).profile || "the model";
  if (typeof window.confirm === "function" && !window.confirm("Stop " + name + "?")) return;
  var btn = $(slot === "second" ? "#second-stop" : "#stop-btn");
  if (btn) btn.disabled = true;
  try {
    var res = await apiPost("/api/stop" + (slot === "main" ? "" : "?slot=" + slot));
    showToast(res.status === "stopped" ? "Stopped" : "Not running", res.status === "stopped" ? "success" : "");
    refreshAll().catch(function () {});
  } catch (e) {
    showToast("Stop failed: " + e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

// ── downloads ──────────────────────────────────────────────────────────────────
async function startDownload(model) {
  if (!model) { showToast("No model to download", "error"); return; }
  try {
    await apiPost("/api/download", { model: model });
    state.downloads = state.downloads || {};
    state.downloads[model] = { status: "pending", progress: 0, downloaded_bytes: 0, total_bytes: 0 };
    renderProfileTable();
  } catch (e) {
    showToast("Download failed to start: " + e.message, "error");
  }
}

async function cancelDownload(model) {
  if (!model) return;
  try {
    await apiPost("/api/download/cancel", { model: model });
    if (state.downloads[model]) {
      state.downloads[model].status = "canceled";
      state.downloads[model].progress = 0;
      state.downloads[model].error = "Canceled by user";
    }
    renderProfileTable();
  } catch (e) {
    // 404 means nothing to cancel — fine
    if (e.message.indexOf("404") === -1) {
      showToast("Cancel failed: " + e.message, "error");
    }
  }
}

// ── theme ────────────────────────────────────────────────────────────────────
function applyTheme(theme) {
  state.theme = theme;
  var root = document.documentElement;
  if (theme === "light") root.setAttribute("data-theme", "light");
  else root.removeAttribute("data-theme");
  try { localStorage.setItem("mm-theme", theme); } catch (e) {}
}

function initTheme() {
  var saved = "dark";
  try { saved = localStorage.getItem("mm-theme") || "dark"; } catch (e) {}
  applyTheme(saved);
}

// ── boot ─────────────────────────────────────────────────────────────────────
async function boot() {
  initTheme();
  var app = $("#app-root");
  if (!app) return;

  wireSettingsEditors();
  var launchBtn = $("#launch-btn");
  if (launchBtn) launchBtn.addEventListener("click", launch);
  var stopBtn = $("#stop-btn");
  if (stopBtn) stopBtn.addEventListener("click", stop);
  var secondStop = $("#second-stop");
  if (secondStop) secondStop.addEventListener("click", function () { stop("second"); });
  var search = $("#profile-search");
  if (search) search.addEventListener("input", renderProfileTable);
  var failures = $("#failure-notes");
  if (failures) failures.addEventListener("click", onFailureClick);
  var save = $("#save-defaults");
  if (save) save.addEventListener("click", saveDefaults);
  var slotSel = $("#launch-slot");
  if (slotSel) slotSel.addEventListener("change", scheduleFit);
  var gpuField = $("#launch-cuda");
  if (gpuField) gpuField.addEventListener("input", function () { state.gpuEdited = true; });
  var rows = $("#profile-rows");
  if (rows) rows.addEventListener("click", onProfileTableClick);
  [$("#launch-model"), $("#launch-cuda")].forEach(function (el) {
    if (el) el.addEventListener("input", updateCmdPreview);
  });
  var taskSel = $("#launch-task");
  if (taskSel) taskSel.addEventListener("change", function () {
    var nextTask = taskSel.value || null;
    if (state.selectedTask !== nextTask && state.settingsDirtyBoxes.task) {
      persistSettingsBox("task");
      state.settingsDirtyBoxes.task = false;
    }
    state.selectedTask = nextTask;
    refreshSettingsEditors();
    updateCmdPreview();
    updateLaunchGate();
  });
  updateLaunchGate();

  try {
    await loadInitial();
  } catch (e) {
    showToast("Failed to load: " + e.message, "error");
  }

  renderProfileTable();
  renderStatus();
  renderGpus();
  renderCpu();
  renderRenders();
  renderSubtitle();
  updateCmdPreview();

  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(poll, state.pollIntervalMs);
  document.addEventListener("visibilitychange", poll);  // catch up when the tab is shown again
}

boot();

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
  history: [],
  profiles: [],
  categories: [],
  selectedProfile: null,
  selectedProfileObj: null,
  pollTimer: null,
  pollIntervalMs: 5000,
  theme: "dark",
  toastTimer: null,
};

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

// ── fetch helpers ────────────────────────────────────────────────────────────
async function api(path, opts) {
  var res = await fetch(path, opts);
  if (!res.ok) throw new Error(path + " → " + res.status);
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
    api("/api/gpus").catch(function () { return { gpus: [], history: [] }; }),
    api("/api/profiles").catch(function () { return { profiles: [] }; }),
    api("/api/categories").catch(function () { return { categories: [], total: 0 }; }),
  ]);
  state.config = res[0];
  state.status = res[1];
  state.gpus = (res[2] && res[2].gpus) || [];
  state.history = (res[2] && res[2].history) || [];
  state.profiles = ((res[3] && res[3].profiles) || []).filter(function (p) { return !p.error; });
  state.categories = (res[4] && res[4].categories) || [];
}

async function refreshAll() {
  try {
    var res = await Promise.all([
      api("/api/gpus").catch(function () { return null; }),
      api("/api/status").catch(function () { return null; }),
    ]);
    if (res[0]) {
      state.gpus = res[0].gpus || [];
      state.history = res[0].history || [];
    }
    if (res[1]) state.status = res[1];
    renderStatus();
    renderGpus();
    renderKpis();
    renderHistory();
    renderSubtitle();
  } catch (e) { /* transient — keep last good state */ }
}

// ── renderers ────────────────────────────────────────────────────────────────
function renderSubtitle() {
  var el = $("#subtitle");
  if (!el || !state.config) return;
  var cards = state.gpus.length ? state.gpus.length : "no";
  el.textContent = "llama serve · " + cards + " × RTX · port " + state.config.port;
}

function renderProfiles() {
  var list = $("#profile-list");
  if (!list) return;
  list.innerHTML = state.profiles
    .map(function (p) {
      var active = p.name === state.selectedProfile ? " active" : "";
      return '<div class="profile-item' + active + '" role="listitem" data-profile="' + esc(p.name) + '" tabindex="0">' +
        '<span class="p-dot"></span>' +
        '<span class="p-meta">' +
        '<span class="p-name">' + esc(p.name) + "</span>" +
        '<span class="p-desc">' + esc(p.description || "") + "</span>" +
        "</span></div>";
    })
    .join("");
  $$("#profile-list .profile-item").forEach(function (el) {
    var name = el.getAttribute("data-profile");
    el.addEventListener("click", function () { selectProfile(name); });
    el.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectProfile(name); }
    });
  });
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
    var est = estimateFromName(p.model);
    return '<tr data-profile="' + esc(p.name) + '" class="' + active + '">' +
      '<td class="td-profile">' + esc(p.name) + "</td>" +
      '<td class="td-model" title="' + esc(p.model || "") + '">' + esc(modelName) + "</td>" +
      '<td class="td-vram">' + (est ? est.toFixed(1) + " GB" : "–") + "</td>" +
      "<td>" + gpuTag + "</td>" +
      "<td>" + dflash + "</td>" +
      '<td class="col-action"><button class="btn-mini" type="button">Select</button></td>' +
      "</tr>";
  }).join("");

  $$("#profile-rows tr").forEach(function (tr) {
    tr.addEventListener("click", function () { selectProfile(tr.getAttribute("data-profile")); });
  });
}

function renderStatus() {
  var badge = $("#status-badge");
  var detail = $("#status-detail");
  if (!badge || !detail) return;
  var s = state.status;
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
    detail.textContent = "PID " + s.pid + " · :" + s.port + " · healthy";
  } else {
    badge.textContent = "starting";
    badge.className = "status-badge running";
    detail.textContent = "PID " + s.pid + " · :" + s.port + " · waiting for /health";
  }
  var dot = $("#notif-dot");
  if (dot) dot.hidden = !s.running;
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
    var pctUsed = g.total_gb ? (used / g.total_gb) * 100 : 0;
    var short = g.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
    return '<div class="gpu-card" data-gpu="' + g.index + '">' +
      '<div class="gpu-head"><span class="gpu-name">' + esc(short) + '</span>' +
      '<span class="gpu-idx">GPU ' + g.index + "</span></div>" +
      "<div>" +
      '<span class="gpu-vram-big">' + used.toFixed(1) + '<span style="font-size:13px;font-weight:500;color:var(--text-muted)"> GB used</span></span>' +
      '<div class="gpu-vram-sub">of ' + g.total_gb.toFixed(0) + " GB · " + g.free_gb.toFixed(1) + " GB free</div>" +
      '<div class="meter" style="margin-top:8px"><div class="meter-fill vram" style="width:' + pctUsed.toFixed(1) + '%"></div></div>' +
      "</div>" +
      '<div class="gpu-stat-row">' +
      '<div class="gpu-stat"><div class="gpu-stat-label"><span>Utilization</span><span class="gpu-stat-value">' + g.util_pct + '%</span></div>' +
      '<div class="meter"><div class="meter-fill" style="width:' + g.util_pct + '%"></div></div></div>' +
      '<div class="gpu-stat"><div class="gpu-stat-label"><span>Temp</span><span class="gpu-stat-value">' + g.temp_c + '°C</span></div>' +
      '<div class="meter"><div class="meter-fill temp" style="width:' + Math.min(100, g.temp_c - 30) + '%"></div></div></div>' +
      "</div></div>";
  }).join("");
}

// ── KPIs ─────────────────────────────────────────────────────────────────────
function sparkline(values, color) {
  if (!values || values.length < 2) return "";
  var w = 120, h = 30, pad = 2;
  var min = Math.min.apply(null, values), max = Math.max.apply(null, values);
  var span = max - min || 1;
  var pts = values.map(function (v, i) {
    var x = pad + (i / (values.length - 1)) * (w - pad * 2);
    var y = h - pad - ((v - min) / span) * (h - pad * 2);
    return x.toFixed(1) + "," + y.toFixed(1);
  });
  return '<svg viewBox="0 0 ' + w + " " + h + '" preserveAspectRatio="none" aria-hidden="true">' +
    '<polyline points="' + pts.join(" ") + '" fill="none" stroke="' + color + '" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>' +
    "</svg>";
}

function renderKpis() {
  var gpus = state.gpus;
  var total = gpus.reduce(function (a, g) { return a + g.total_gb; }, 0);
  var free = gpus.reduce(function (a, g) { return a + g.free_gb; }, 0);
  var used = total - free;
  var hist = state.history;

  var kProfiles = $("#kpi-profiles");
  if (kProfiles) kProfiles.textContent = String(state.profiles.length);
  var kVram = $("#kpi-vram");
  if (kVram) kVram.textContent = total ? total.toFixed(0) + " GB" : "–";
  var kUsed = $("#kpi-used");
  if (kUsed) kUsed.textContent = total ? used.toFixed(1) + " GB" : "–";
  var kServer = $("#kpi-server");
  if (kServer) {
    var s = state.status;
    if (!s) { kServer.textContent = "–"; kServer.style.color = ""; }
    else if (!s.running) { kServer.textContent = "Off"; kServer.style.color = "var(--text-muted)"; }
    else if (s.healthy) { kServer.textContent = "Up"; kServer.style.color = "var(--status-success)"; }
    else { kServer.textContent = "…"; kServer.style.color = "var(--status-warning)"; }
  }

  var tServer = $("#kpi-server-trend");
  if (tServer) {
    var s2 = state.status;
    tServer.innerHTML = !s2 ? ""
      : !s2.running ? '<span class="kpi-trend flat">idle</span>'
        : s2.healthy ? '<span class="kpi-trend up">ok</span>'
          : '<span class="kpi-trend down">degraded</span>';
  }

  var freeSeries = hist.map(function (h) { return h.free_gb[0] || 0; });
  var sProfiles = $("#spark-profiles");
  if (sProfiles) sProfiles.innerHTML = sparkline(state.profiles.map(function (_, i) { return i + 1; }), "var(--accent-purple)");
  var sVram = $("#spark-vram");
  if (sVram) sVram.innerHTML = sparkline(freeSeries, "var(--accent-purple)");
  var sUsed = $("#spark-used");
  if (sUsed) sUsed.innerHTML = sparkline(freeSeries.map(function (v) { return -v; }), "var(--accent-orange)");
  var sServer = $("#spark-server");
  if (sServer) sServer.innerHTML = sparkline(freeSeries, "var(--accent-4)");
}

// ── VRAM history chart ───────────────────────────────────────────────────────
function renderHistory() {
  var wrap = $("#vram-chart");
  var empty = $("#vram-empty");
  var legend = $("#vram-legend");
  if (!wrap) return;

  var hist = state.history;
  var colors = ["var(--accent-1)", "var(--accent-2)", "var(--accent-3)", "var(--accent-4)"];
  if (legend) {
    legend.innerHTML = state.gpus.slice(0, 4).map(function (g, i) {
      return '<span class="legend-item"><i class="dot" style="background:' + colors[i % 4] + '"></i>GPU ' + g.index + "</span>";
    }).join("");
  }
  if (!hist.length) {
    wrap.innerHTML = "";
    if (empty) empty.hidden = false;
    return;
  }
  if (empty) empty.hidden = true;

  var w = 640, h = 220, padL = 34, padR = 10, padT = 10, padB = 22;
  var allVals = hist.reduce(function (a, e) { return a.concat(e.free_gb); }, [])
    .concat(state.gpus.map(function (g) { return g.total_gb; }));
  var yMax = Math.max.apply(null, allVals.concat([1])) * 1.05;
  var x = function (i) { return padL + (hist.length === 1 ? 0 : (i / (hist.length - 1)) * (w - padL - padR)); };
  var y = function (v) { return h - padB - (v / yMax) * (h - padT - padB); };

  var grid = "";
  var gridSteps = 4;
  for (var i = 0; i <= gridSteps; i++) {
    var v = (yMax / gridSteps) * i;
    var yy = y(v);
    grid += '<line x1="' + padL + '" y1="' + yy.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + yy.toFixed(1) + '" stroke="var(--border-soft)" stroke-width="1"/>' +
      '<text x="' + (padL - 6) + '" y="' + (yy + 3).toFixed(1) + '" text-anchor="end" font-size="10" fill="var(--text-faint)">' + v.toFixed(0) + "</text>";
  }
  var now = hist[hist.length - 1].ts * 1000;
  var xlabels = "";
  var tickIdx = hist.length <= 3 ? [0, hist.length - 1] : [0, Math.floor(hist.length / 2), hist.length - 1];
  // dedupe indices (short histories) and skip ticks whose minute label repeats
  var seenIdx = {}, seenLabel = {};
  tickIdx = tickIdx.filter(function (idx) {
    if (seenIdx[idx]) return false;
    seenIdx[idx] = true;
    var mins = Math.round((now - hist[idx].ts * 1000) / 60000);
    var label = mins <= 0 ? "now" : "-" + mins + "m";
    if (seenLabel[label]) return false;
    seenLabel[label] = true;
    return true;
  });
  tickIdx.forEach(function (idx) {
    var mins = Math.round((now - hist[idx].ts * 1000) / 60000);
    var label = mins <= 0 ? "now" : "-" + mins + "m";
    xlabels += '<text x="' + x(idx).toFixed(1) + '" y="' + (h - 6) + '" text-anchor="middle" font-size="10" fill="var(--text-faint)">' + label + "</text>";
  });

  var nGpu = Math.min(state.gpus.length, 4) || 2;
  var lines = "";
  for (var g = 0; g < nGpu; g++) {
    var pts = hist.map(function (e, i) { return x(i).toFixed(1) + "," + y(e.free_gb[g] != null ? e.free_gb[g] : 0).toFixed(1); }).join(" ");
    lines += '<path class="line" d="M ' + pts + '" fill="none" stroke="' + colors[g % 4] + '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>';
  }

  wrap.innerHTML = '<svg viewBox="0 0 ' + w + " " + h + '" preserveAspectRatio="none" role="img" aria-label="Free VRAM over time">' +
    grid + xlabels + lines + "</svg>";
}

// ── selection + launch card ──────────────────────────────────────────────────
function fillLaunchCard() {
  var p = state.selectedProfileObj;
  var model = $("#launch-model");
  var cuda = $("#launch-cuda");
  var summary = $("#profile-summary");
  if (!p) return;
  if (model) model.value = p.model || "";
  if (cuda) cuda.value = (p.cuda_devices || []).join(",");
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
  state.selectedProfile = name;
  state.selectedProfileObj = p || { name: name, model: "", cuda_devices: [], params: {}, dflash2: false };
  fillLaunchCard();
  renderProfiles();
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
  var cfg = state.config || {};
  var p = state.selectedProfileObj;
  var modelEl = $("#launch-model");
  var model = (modelEl && modelEl.value) || "";
  if (!p && !model) { el.textContent = ""; return; }
  var useDflash = !!(p && p.dflash2);
  var bin = useDflash && cfg.dflash2_bin ? cfg.dflash2_bin : cfg.llama_bin;
  var sub = useDflash ? "" : " serve";
  var cudaEl = $("#launch-cuda");
  var cuda = (cudaEl && cudaEl.value) || "";
  var mm = model || (p && p.model) || "";
  var txt = "CUDA_VISIBLE_DEVICES=" + (cuda || "auto") + " " + bin + sub + " -hf " + mm;
  if (cuda) txt += "  # GPU " + cuda;
  var params = p ? Object.keys(p.params || {}) : [];
  for (var i = 0; i < params.length; i++) {
    var k = params[i];
    txt += "  " + k + " " + (p.params || {})[k];
  }
  el.textContent = txt;
}

// ── actions ──────────────────────────────────────────────────────────────────
async function launch() {
  var modelEl = $("#launch-model");
  var model = (modelEl && modelEl.value) || "";
  if (!state.selectedProfile && !model) {
    showToast("Select a profile or enter a model first", "error");
    return;
  }
  var btn = $("#launch-btn");
  if (btn) btn.disabled = true;
  try {
    var p = state.selectedProfileObj;
    var body = {
      profile: state.selectedProfile || null,
      model: state.selectedProfile ? undefined : model,
      extra_params: state.selectedProfile ? Object.assign({}, (p && p.params) || {}) : {},
      dflash2: !!(p && p.dflash2),
    };
    var res = await apiPost("/api/launch", body);
    showToast("Launched — PID " + (res.pid || "?"), "success");
    refreshAll().catch(function () {});
  } catch (e) {
    showToast("Launch failed: " + e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function stop() {
  var btn = $("#stop-btn");
  if (btn) btn.disabled = true;
  var force = false;
  try {
    if (typeof window.confirm === "function") force = !!window.confirm("Stop the server? (OK = force)");
    var res = await apiPost("/api/stop" + (force ? "?force=true" : ""));
    showToast(res.status === "stopped" ? "Stopped" : "Not running", res.status === "stopped" ? "success" : "");
    refreshAll().catch(function () {});
  } catch (e) {
    showToast("Stop failed: " + e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

// ── theme + sidebar ──────────────────────────────────────────────────────────
function applyTheme(theme) {
  state.theme = theme;
  var root = document.documentElement;
  if (theme === "light") root.setAttribute("data-theme", "light");
  else root.removeAttribute("data-theme");
  var light = $("#theme-light");
  var dark = $("#theme-dark");
  if (light) light.classList.toggle("active", theme === "light");
  if (dark) dark.classList.toggle("active", theme === "dark");
  try { localStorage.setItem("mm-theme", theme); } catch (e) {}
}

function initTheme() {
  var saved = "dark";
  try { saved = localStorage.getItem("mm-theme") || "dark"; } catch (e) {}
  applyTheme(saved);
}

function toggleSidebarCollapsed() {
  var app = $("#app-root");
  app.classList.toggle("sidebar-collapsed");
  try { localStorage.setItem("mm-collapsed", app.classList.contains("sidebar-collapsed") ? "1" : "0"); } catch (e) {}
}

function toggleSidebarMobile() {
  var app = $("#app-root");
  app.classList.toggle("sidebar-open");
}

// ── boot ─────────────────────────────────────────────────────────────────────
async function boot() {
  initTheme();
  var app = $("#app-root");
  if (!app) return;
  try { if (localStorage.getItem("mm-collapsed") === "1") app.classList.add("sidebar-collapsed"); } catch (e) {}
  var collapseBtn = $("#sidebar-collapse");
  if (collapseBtn) collapseBtn.addEventListener("click", toggleSidebarCollapsed);
  var mobileToggle = $("#sidebar-toggle");
  if (mobileToggle) mobileToggle.addEventListener("click", toggleSidebarMobile);
  var backdrop = $("#sidebar-backdrop");
  if (backdrop) backdrop.addEventListener("click", function () { app.classList.remove("sidebar-open"); });

  var tLight = $("#theme-light");
  var tDark = $("#theme-dark");
  if (tLight) tLight.addEventListener("click", function () { applyTheme("light"); });
  if (tDark) tDark.addEventListener("click", function () { applyTheme("dark"); });

  var launchBtn = $("#launch-btn");
  if (launchBtn) launchBtn.addEventListener("click", launch);
  var stopBtn = $("#stop-btn");
  if (stopBtn) stopBtn.addEventListener("click", stop);
  var search = $("#profile-search");
  if (search) search.addEventListener("input", renderProfileTable);
  [$("#launch-model"), $("#launch-cuda")].forEach(function (el) {
    if (el) el.addEventListener("input", updateCmdPreview);
  });
  $$(".nav-item").forEach(function (el) {
    el.addEventListener("click", function (e) {
      e.preventDefault();
      $$(".nav-item").forEach(function (n) { n.classList.remove("active"); });
      el.classList.add("active");
    });
  });

  try {
    await loadInitial();
  } catch (e) {
    showToast("Failed to load: " + e.message, "error");
  }

  renderProfiles();
  renderProfileTable();
  renderStatus();
  renderGpus();
  renderKpis();
  renderHistory();
  renderSubtitle();
  updateCmdPreview();

  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(refreshAll, state.pollIntervalMs);
}

boot();

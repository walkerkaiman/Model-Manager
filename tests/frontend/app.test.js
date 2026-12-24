// Frontend tests for the Model Manager dashboard (static/app.js + static/index.html).
// Harness: load the real HTML body, stub fetch/matchMedia, eval app.js, drive via window.__app.

import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";

const ROOT = process.cwd(); // vitest runs from repo root

// -- fixture data -------------------------------------------------------------

const FIXTURE_GUSPS = {
  gpus: [
    { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 4.7, util_pct: 22, temp_c: 76 },
    { index: 1, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 1.9, util_pct: 43, temp_c: 62 },
  ],
};

const FIXTURE_STATUS = { running: false, pid: null, port: 8080, healthy: false };

const FIXTURE_PROFILES = {
  // Mirrors the real shipped set after the 2026-09 retirement of
  // qwen3.8-27b-dflash2 and qwen3.8-27b-turbo: swift + flash-next remain, plus a broken entry.
  profiles: [
    {
      name: "qwen3.8-flash-next",
      model: "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS",
      cuda_devices: ["0"],
      description: "daily driver",
      params: { "-c": "16384", "--n-gpu-layers": "99" },
      dflash2: false,
    },
    {
      name: "qwen3.8-27b-swift",
      model: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0",
      cuda_devices: ["0"],
      description: "spec draft",
      params: { "-c": "16384" },
      dflash2: true,
    },
    { name: "broken", error: "boom" },
  ],
};

const FIXTURE_CONFIG = {
  llama_bin: "/usr/local/bin/llama",
  dflash2_bin: "/home/kaiman/Llama.cpp/llama.cpp/build/bin/llama-server",
  host: "127.0.0.1",
  port: 8080,
};

const FIXTURE_CATEGORIES = { categories: ["Context", "General"], total: 255 };

// -- harness ------------------------------------------------------------------

function loadHtml() {
  const html = readFileSync(`${ROOT}/static/index.html`, "utf8");
  const body = html.match(/<body>([\s\S]*)<\/body>/)[1];
  document.body.innerHTML = body.replace(/<script[\s\S]*?<\/script>/g, "");
}

function stubFetch(routes) {
  window.fetch = vi.fn(async (url, opts) => {
    const path = String(url).split("?")[0];
    const method = (opts && opts.method) || "GET";
    const key = `${method} ${path}`;
    const hit = routes[key] !== undefined ? routes[key] : routes[path];
    if (!hit) throw new Error(`fetch stub: no route for ${key}`);
    return {
      ok: true,
      status: 200,
      json: async () => {
        const body = typeof hit === "function" ? await hit() : hit;
        return body && typeof body === "object" ? structuredClone(body) : body;
      },
      text: async () => JSON.stringify(hit),
    };
  });
}

function stubMatchMedia() {
  window.matchMedia = () => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
  });
}

function loadApp() {
  const src = readFileSync(`${ROOT}/static/app.js`, "utf8");
  const booted = src.replace(/\n?boot\(\);\s*$/, "\nwindow.__boot = boot();");
  window.eval(
    booted +
      `;window.__app = {
        getState: () => state,
        refreshAll, poll, renderStatus, renderGpus,
        renderProfileTable, renderDownloadCell,
        selectProfile,
        launch, stop,
        startDownload, cancelDownload,
      };`
  );
  return window.__app;
}

let app = null;

afterEach(async () => {
  if (app) {
    try {
      window.clearInterval(app.getState().pollTimer);
      window.clearTimeout(app.getState().fitTimer);
    } catch {}
  }
  document.body.innerHTML = "";
  app = null;
  window.fetch = undefined;
});

async function bootWith(routes) {
  loadHtml();
  stubMatchMedia();
  stubFetch(routes);
  app = loadApp();
  await window.__boot;
  return app;
}

// -- boot & rendering ---------------------------------------------------------

describe("boot", () => {
  it("loads config, status, gpus, profiles and renders everything", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });

    // profile table: valid profiles only (error ones filtered out) — survivor set after 2026-09 retirement
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain("qwen3.8-flash-next");
    expect(rows[0].querySelector(".td-model").getAttribute("title")).toBe("unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS");

    // GPU cards: name, used GB, util, temp
    const gpuCards = [...document.querySelectorAll("#gpu-grid .gpu-card")];
    expect(gpuCards).toHaveLength(2);
    expect(gpuCards[0].textContent).toContain("RTX 3090");
    expect(gpuCards[0].textContent).toContain("19.3"); // 24 - 4.7 used GB
    expect(gpuCards[0].textContent).toContain("22%");
    expect(gpuCards[0].textContent).toContain("76");
  });

  it("renders server status badge (stopped)", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const badge = document.querySelector("#status-badge");
    expect(badge.textContent.trim().toLowerCase()).toBe("stopped");
  });

  it("renders server status badge (running + healthy) with pid", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true },
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const badge = document.querySelector("#status-badge");
    expect(badge.textContent.trim().toLowerCase()).toBe("running");
    expect(document.querySelector("#status-detail").textContent).toContain("4242");
  });
});

// -- Hugging Face link button (Profiles card head) ---------------------------

describe("Hugging Face button", () => {
  async function boot() {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
  }

  it("renders a button in the Profiles card head linking to huggingface.co/models", async () => {
    await boot();
    const btn = document.querySelector("#hf-link");
    expect(btn).toBeTruthy();
    // must live inside the Profiles (table-section) card head, not elsewhere
    expect(document.querySelector(".table-section .card-head #hf-link")).toBe(btn);
  });

  it("points at https://huggingface.co/models and opens in a new tab", async () => {
    await boot();
    const btn = document.querySelector("#hf-link");
    expect(btn.getAttribute("href")).toBe("https://huggingface.co/models");
    expect(btn.target).toBe("_blank");
    // rel must harden the opened page (noopener) — no reverse tab-nabbing
    expect((btn.rel || []).includes("noopener")).toBe(true);
  });

  it("shows Hugging Face text and a launch affordance", async () => {
    await boot();
    const btn = document.querySelector("#hf-link");
    expect(btn.textContent).toContain("Hugging Face");
  });
});

// -- profile selection --------------------------------------------------------

describe("profile selection", () => {
  async function boot(routes) {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/profiles/qwen3.8-flash-next": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("selecting a profile marks it active and fills the launch card", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-flash-next");
    expect(document.querySelector("#profile-rows tr.active")).toBeTruthy();
    expect(document.querySelector("#launch-model").value).toBe("unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS");
    expect(document.querySelector("#launch-cuda").value).toBe("0");
  });

  it("shows profile param count in the launch card", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-flash-next");
    expect(document.querySelector("#profile-summary").textContent).toContain("2"); // 2 params
  });

  it("shows and populates the base launch-settings editor for a selected profile", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-flash-next");
    await settle();
    expect(document.querySelector("#settings-editor-wrap").hidden).toBe(false);
    expect(document.querySelector("#editor-base").value).toBe("--n-gpu-layers 99\n-c 16384");
    expect(document.querySelector("#task-override-wrap").hidden).toBe(true);
  });

  it("updates the command preview from launch-settings edits without saving on input", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-flash-next");
    await settle();
    const editor = document.querySelector("#editor-base");
    editor.value = "--n-gpu-layers 99\n-c 32768";
    editor.dispatchEvent(new Event("input", { bubbles: true }));
    expect(document.querySelector("#cmd-preview").textContent).toContain("-c 32768");
    expect(window.fetch.mock.calls.find(([, opts]) => opts && opts.method === "POST")).toBeUndefined();
  });

  it("persists only changed base flags after focus leaves the editor", async () => {
    const a = await boot({
      "POST /api/profiles/qwen3.8-flash-next/params": {
        status: "updated", name: "qwen3.8-flash-next", params: { "-c": "32768", "--n-gpu-layers": "99" },
      },
    });
    a.selectProfile("qwen3.8-flash-next");
    await settle();
    const editor = document.querySelector("#editor-base");
    editor.focus();
    editor.value = "--n-gpu-layers 99\n-c 32768";
    editor.dispatchEvent(new Event("input", { bubbles: true }));
    expect(a.getState().settingsDirtyBoxes.base).toBe(true);
    expect(FIXTURE_PROFILES.profiles[0].params["-c"]).toBe("16384");
    expect(window.fetch.mock.calls.find(([, opts]) => opts && opts.method === "POST")).toBeUndefined();
    editor.dispatchEvent(new Event("focusout", { bubbles: true }));
    document.querySelector("#launch-model").focus();
    await new Promise((resolve) => setTimeout(resolve, 10));
    const call = window.fetch.mock.calls.find(([, opts]) => opts && opts.method === "POST");
    expect(call).toBeTruthy();
    expect(JSON.parse(call[1].body)).toEqual({ updated: { "-c": "32768" }, removed: [] });
  });
});

describe("launch-settings boolean flags", () => {
  it("previews a YAML boolean flag without an extra value token", async () => {
    const profiles = structuredClone(FIXTURE_PROFILES);
    const profile = profiles.profiles[0];
    profile.params["--no-reasoning-preserve"] = true;
    const a = await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": profiles,
      "/api/profiles/qwen3.8-flash-next": profile,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    a.selectProfile("qwen3.8-flash-next");
    await settle();
    expect(document.querySelector("#editor-base").value).toContain("--no-reasoning-preserve true");
    expect(document.querySelector("#cmd-preview").textContent).toContain("--no-reasoning-preserve");
    expect(document.querySelector("#cmd-preview").textContent).not.toContain("--no-reasoning-preserve true");
  });
});

describe("settings editor styles", () => {
  it("uses the dashboard's inset, bordered, monospace textarea treatment", () => {
    const css = readFileSync(`${ROOT}/static/styles.css`, "utf8").split("@media")[0];
    const rule = css.match(/\.settings-editor textarea\s*\{([^}]*)\}/);
    expect(rule).toBeTruthy();
    expect(rule[1]).toContain("background: var(--bg-inset)");
    expect(rule[1]).toContain("border: 1px solid var(--border-soft)");
    expect(rule[1]).toContain("font-family: var(--mono)");
    const hiddenRule = css.match(/\.settings-editor\[hidden\]\s*\{([^}]*)\}/);
    expect(hiddenRule).toBeTruthy();
    expect(hiddenRule[1]).toContain("display: none");
  });
});

// -- launch / stop ------------------------------------------------------------

describe("launch and stop", () => {
  async function boot(routes) {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/profiles/qwen3.8-flash-next": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("launch posts the selected profile + params and reports launched", async () => {
    const a = await boot({
      "POST /api/launch": async () => ({ status: "launched", pid: 777 }),
    });
    a.selectProfile("qwen3.8-flash-next");
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("qwen3.8-flash-next");
    expect(body.extra_params).toEqual({ "-c": "16384", "--n-gpu-layers": "99" });
    expect(document.querySelector("#status-toast").textContent).toContain("Launched");
  });

  it.each([["1", false, "/api/launch"], ["", false, "/api/launch"], ["1", true, "/api/switch"]])(
    "posts the GPU field %j (running=%s) to %s", async (gpu, running, path) => {
      const a = await boot({
        "/api/status": { ...FIXTURE_STATUS, running, profile: running ? "other" : null },
        [`POST ${path}`]: async () => ({ status: "launched", pid: 777 }),
      });
      window.confirm = () => true;
      a.selectProfile("qwen3.8-flash-next"); // saved pin: GPU 0
      await new Promise((resolve) => setTimeout(resolve, 10));
      document.querySelector("#launch-cuda").value = gpu;
      await a.launch();
      const call = window.fetch.mock.calls.find(([u]) => String(u).includes(path));
      expect(JSON.parse(call[1].body).cuda_devices).toBe(gpu);
    });

  it("launch with no profile or model is blocked", async () => {
    const a = await boot({});
    await a.launch();
    expect(window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"))).toBeUndefined();
    expect(document.querySelector("#status-toast").textContent).toContain("Select a profile");
  });

  it.each([[true, 1], [false, 0]])("Stop asks first: confirm=%s sends %i request(s)", async (answer, sent) => {
    const a = await boot({ "POST /api/stop": () => ({ status: "stopped" }) });
    window.confirm = () => answer;
    await a.stop();
    expect(window.fetch.mock.calls.filter(([u]) => String(u).includes("/api/stop")).length).toBe(sent);
  });

  it("a row click selects once however long the tab has been open", async () => {
    const a = await boot({});
    for (let i = 0; i < 50; i++) await a.refreshAll();
    window.fetch.mockClear();
    document.querySelector('[data-profile="qwen3.8-flash-next"] td').click();
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(window.fetch.mock.calls.filter(([u]) => String(u).includes("/api/profiles/")).length).toBe(1);
  });

  it("a late profile reply does not reset a GPU the user already typed", async () => {
    const a = await boot({});
    a.selectProfile("qwen3.8-flash-next"); // details still loading
    const gpu = document.querySelector("#launch-cuda");
    gpu.value = "1";
    gpu.dispatchEvent(new Event("input", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(gpu.value).toBe("1");
    a.selectProfile("qwen3.8-flash-next"); // picking a row again starts from the saved GPU
    expect(gpu.value).toBe("0");
  });

  it("does not poll while the tab is hidden or a refresh is still running", async () => {
    const a = await boot({});
    let hidden = true;
    Object.defineProperty(document, "hidden", { configurable: true, get: () => hidden });
    window.fetch.mockClear();
    await a.poll();
    expect(window.fetch).not.toHaveBeenCalled();
    hidden = false;
    await Promise.all([a.poll(), a.poll()]);
    expect(window.fetch.mock.calls.filter(([u]) => String(u) === "/api/status").length).toBe(1);
    delete document.hidden;
  });
});

// -- two models ---------------------------------------------------------------

describe("second model", () => {
  const MAIN = { slot: "main", running: true, healthy: true, pid: 1, port: 8080, profile: "qwen3.8-flash-next", gpus: ["0"] };
  const SECOND = { slot: "second", running: true, healthy: true, pid: 2, port: 8090, profile: "muse30b", gpus: ["1"],
                   url: "http://127.0.0.1:8090/v1" };
  const boot = (second, routes) => bootWith({
    "/api/config": FIXTURE_CONFIG,
    "/api/status": { ...MAIN, slots: [MAIN, second] },
    "/api/gpus": { gpus: FIXTURE_GUSPS.gpus.map((g, i) => ({
      ...g, weights_gb: 16, kv_cache_gb: 1, models: [{ slot: "x", name: i ? "org/Muse-30B-GGUF:Q8_0" : "qwen3.8-flash", vram_gb: 17 }] })) },
    "/api/profiles": FIXTURE_PROFILES,
    "/api/profiles/qwen3.8-flash-next": FIXTURE_PROFILES.profiles[0],
    "/api/categories": FIXTURE_CATEGORIES,
    ...routes,
  });
  const post = (path) => window.fetch.mock.calls.find(([u, o]) => o && o.method === "POST" && String(u).startsWith(path));

  it("shows the second model with its address, and each card's own model", async () => {
    await boot(SECOND);
    const row = document.querySelector("#second-slot");
    expect(row.hidden).toBe(false);
    expect(row.textContent).toContain("muse30b");
    expect(row.textContent).toContain("http://127.0.0.1:8090/v1");
    const cards = [...document.querySelectorAll(".gpu-model")].map((e) => e.textContent);
    expect(cards).toEqual(["qwen3.8-flash", "Muse-30B Q8_0"]);
  });

  it("hides the row when nothing runs there, and launches beside the main model without asking", async () => {
    const a = await boot({ slot: "second", running: false, port: 8090 },
      { "POST /api/launch": () => ({ status: "launched", pid: 9 }) });
    expect(document.querySelector("#second-slot").hidden).toBe(true);
    window.confirm = () => { throw new Error("nothing is being replaced"); };
    a.selectProfile("qwen3.8-flash-next");
    document.querySelector("#launch-slot").value = "second";
    await a.launch();
    expect(JSON.parse(post("/api/launch")[1].body).slot).toBe("second");
  });

  it("stops only the second model", async () => {
    await boot(SECOND, { "POST /api/stop": () => ({ status: "stopped" }) });
    window.confirm = (q) => { expect(q).toContain("muse30b"); return true; };
    document.querySelector("#second-stop").click();
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(String(post("/api/stop")[0])).toBe("/api/stop?slot=second");
  });
});

// -- failures, fit check, saved defaults --------------------------------------

describe("failures, fit and defaults", () => {
  const TASKY = { ...FIXTURE_PROFILES.profiles[0], name: "tasky", tasks: { high: { "--temp": "1" }, low: { "--temp": "0.3" } },
                  default_task: "low", cuda_devices: ["1"] };
  const FAILURE = { profile: "glimmer-q8", phase: "loading", reason: "This engine doesn't know the option <b>--x</b>.",
                    recovered: "tasky", log: "launch-1-glimmer-q8.log" };
  const FIT = { fits: true, blocked: false, need_gb: 19.6, measured: true, gpus: ["1"], free_gb: 23.5, message: "" };
  const boot = (over = {}, status = { running: false }) => bootWith({
    "/api/config": FIXTURE_CONFIG,
    "/api/status": status,
    "/api/gpus": FIXTURE_GUSPS,
    "/api/profiles": { profiles: [TASKY] },
    "/api/profiles/tasky": TASKY,
    "/api/categories": FIXTURE_CATEGORIES,
    "/api/fit": FIT,
    ...over,
  });
  const tick = (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms));
  const posts = (path) => window.fetch.mock.calls.filter(([u, o]) => o && o.method === "POST" && String(u).startsWith(path));

  it("says why a model died and what was brought back, with its log one click away", async () => {
    await boot({ "/api/logs/history/launch-1-glimmer-q8.log": { lines: ["line one", "error: bad"] } },
      { running: true, healthy: true, profile: "tasky", failure: FAILURE });
    const note = document.querySelector("#failure-notes");
    expect(note.textContent).toContain("glimmer-q8 failed to load");
    expect(note.textContent).toContain("<b>--x</b>"); // shown as text, not markup
    expect(note.querySelector("b")).toBeNull();
    expect(note.textContent).toContain("tasky is running again");
    note.querySelector("[data-failure-log]").click();
    await tick();
    expect(note.querySelector("pre").textContent).toContain("error: bad");
  });

  it("an open log survives a refresh; dismiss clears the message on the server", async () => {
    const a = await boot({ "/api/logs/history/launch-1-glimmer-q8.log": { lines: ["error: bad"] },
      "POST /api/failure/dismiss": () => ({ status: "dismissed" }) }, { running: false, failure: FAILURE });
    const note = document.querySelector("#failure-notes");
    note.querySelector("[data-failure-log]").click();
    await tick();
    await a.refreshAll();
    expect(note.querySelector("pre").textContent).toContain("error: bad");
    note.querySelector("[data-failure-dismiss]").click();
    await tick();
    expect(posts("/api/failure/dismiss?slot=main").length).toBe(1);
  });

  it("no failure, no box", async () => {
    await boot();
    expect(document.querySelector("#failure-notes").textContent).toBe("");
  });

  it("preselects the saved task and shows whether it fits", async () => {
    const a = await boot();
    a.selectProfile("tasky");
    await tick(400);
    expect(document.querySelector("#launch-task").value).toBe("low");
    expect(document.querySelector("#launch-btn").disabled).toBe(false);
    const note = document.querySelector("#fit-note").textContent;
    expect(note).toContain("19.6 GB");
    expect(note).toContain("23.5 GB free");
  });

  it("warns before a launch that doesn't fit, and Cancel sends nothing", async () => {
    const a = await boot({ "/api/fit": { ...FIT, fits: false, message: "GPU 1 has 3.0 GB free; tasky needs about 19.6 GB." },
      "POST /api/launch": () => ({ status: "launched", pid: 1 }) });
    a.selectProfile("tasky");
    await tick();
    const asked = [];
    window.confirm = (q) => { asked.push(q); return false; };
    await a.launch();
    expect(asked.length).toBe(1);
    expect(asked[0]).toContain("GPU 1 has 3.0 GB free");
    expect(posts("/api/launch").length).toBe(0);
    window.confirm = () => true;
    await a.launch();
    expect(posts("/api/launch").length).toBe(1);
  });

  it("saves the chosen task and GPU as defaults", async () => {
    const a = await boot({ "POST /api/profiles/tasky/defaults": () => ({ status: "saved", default_task: "high", cuda_devices: ["0"] }) });
    a.selectProfile("tasky");
    await tick();
    const task = document.querySelector("#launch-task");
    task.value = "high";
    task.dispatchEvent(new Event("change", { bubbles: true }));
    document.querySelector("#launch-cuda").value = "0";
    document.querySelector("#save-defaults").click();
    await tick();
    expect(JSON.parse(posts("/api/profiles/tasky/defaults")[0][1].body)).toEqual({ task: "high", cuda_devices: "0" });
    expect(a.getState().selectedProfileObj.default_task).toBe("high");
  });
});

// -- task modes (coding / philosophy) -----------------------------------------

const TASK_PROFILES = {
  // Surviving profiles after the 2026-09 retirement: swift (tasks) + flash-next (no tasks).
  profiles: [
    {
      name: "qwen3.8-27b-swift",
      model: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0",
      cuda_devices: ["0"],
      description: "swift tune, task lanes",
      params: { "-c": "16384" },
      dflash2: true,
      tasks: {
        coding: { "--temp": "1.0", "--reasoning-effort": "low" },
        philosophy: { "--temp": "1.0", "--reasoning-effort": "high" },
      },
    },
    {
      name: "qwen3.8-flash-next",
      model: "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS",
      cuda_devices: ["0"],
      description: "daily driver, no task lanes",
      params: { "-c": "16384" },
      dflash2: false,
    },
  ],
};

// Let the background /api/profiles/<name> fetch (fired by selectProfile) settle
// so it doesn't reset the task selection mid-test.
async function settle() {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
}

function pickTask(name) {
  const sel = document.querySelector("#launch-task");
  sel.value = name;
  sel.dispatchEvent(new Event("change"));
}

describe("task modes", () => {
  async function boot(routes) {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": TASK_PROFILES,
      "/api/profiles/qwen3.8-27b-swift": TASK_PROFILES.profiles[0],
      "/api/profiles/qwen3.8-flash-next": TASK_PROFILES.profiles[1],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("hides the task dropdown for no-tasks profiles, shows it for task profiles", async () => {
    const a = await boot({});
    const sel = document.querySelector("#launch-task");

    a.selectProfile("qwen3.8-flash-next");
    await settle();
    expect(sel.hidden).toBe(true);
    expect(sel.options.length).toBe(1); // placeholder only
    expect(document.querySelector("#launch-btn").disabled).toBe(false);

    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    expect(sel.hidden).toBe(false);
    const labels = [...sel.options].map((o) => o.textContent);
    expect(labels).toContain("Coding");
    expect(labels).toContain("Philosophy");
    // mandatory: launch blocked until a task is picked
    expect(document.querySelector("#launch-btn").disabled).toBe(true);
  });

  it("shows the selected task's launch-settings editor", async () => {
    const a = await boot({});
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    expect(document.querySelector("#task-override-wrap").hidden).toBe(true);
    pickTask("coding");
    expect(document.querySelector("#task-override-wrap").hidden).toBe(false);
    expect(document.querySelector("#task-override-label").textContent).toContain("coding");
    expect(document.querySelector("#editor-task").value).toBe("--reasoning-effort low\n--temp 1.0");
  });

  it("persists task flag changes to that task lane only", async () => {
    const a = await boot({
      "POST /api/profiles/qwen3.8-27b-swift/params": {
        status: "updated", name: "qwen3.8-27b-swift", task: "coding",
        params: { "--temp": "0.8", "--reasoning-effort": "low" },
      },
    });
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    pickTask("coding");
    const editor = document.querySelector("#editor-task");
    editor.focus();
    editor.value = "--reasoning-effort low\n--temp 0.8";
    editor.dispatchEvent(new Event("input", { bubbles: true }));
    expect(document.querySelector("#cmd-preview").textContent).toContain("--temp 0.8");
    editor.dispatchEvent(new Event("focusout", { bubbles: true }));
    document.querySelector("#launch-model").focus();
    await new Promise((resolve) => setTimeout(resolve, 10));
    const call = window.fetch.mock.calls.find(([, opts]) => opts && opts.method === "POST");
    expect(call).toBeTruthy();
    expect(JSON.parse(call[1].body)).toEqual({ updated: { "--temp": "0.8" }, removed: [], task: "coding" });
  });

  it("launch without a picked task is blocked (dropdown + guard)", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 1 }) });
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    await a.launch(); // guard catches even though the button would be disabled
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    expect(call).toBeUndefined();
    expect(document.querySelector("#status-toast").textContent).toContain("Pick a task mode first");
  });

  it("launch posts the selected task in the body", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 777 }) });
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    pickTask("coding");
    expect(document.querySelector("#launch-btn").disabled).toBe(false);
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("qwen3.8-27b-swift");
    expect(body.task).toBe("coding");
  });

  it("launch params let the picked task win over the base settings", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 777 }) });
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    const p = window.__state.selectedProfileObj;
    p.params = { "-c": "16384", "--temp": "1.0", "--reasoning": "on" };
    p.tasks.coding = { "--temp": "0", "--reasoning": "off" };
    pickTask("coding");
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    // the backend applies extra_params last, so these must already be merged
    expect(JSON.parse(call[1].body).extra_params).toEqual({ "-c": "16384", "--temp": "0", "--reasoning": "off" });
  });

  it("launch for a no-tasks profile posts no task key", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 777 }) });
    a.selectProfile("qwen3.8-flash-next");
    await settle();
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.task).toBeUndefined();
  });

  it("cmd preview merges the selected task's flags on top of base params", async () => {
    const a = await boot({});
    a.selectProfile("qwen3.8-27b-swift");
    await settle();
    const preview = document.querySelector("#cmd-preview");
    expect(preview.textContent).toContain("-c 16384");
    expect(preview.textContent).not.toContain("--reasoning-effort");

    pickTask("coding");
    expect(preview.textContent).toContain("--reasoning-effort low");
    expect(preview.textContent).toContain("--temp 1.0");

    pickTask("philosophy");
    expect(preview.textContent).toContain("--reasoning-effort high");
  });

  it("running status shows the active task in the detail line", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true, task: "coding" },
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": TASK_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    expect(document.querySelector("#status-detail").textContent).toContain("task coding");
  });
});

// -- loaded-model row naming (external vs profile) ----------------------------

describe("loaded-model name when externally launched", () => {
  const EXTERNAL_STATUS = { running: true, pid: 4242, port: 8080, healthy: true,
    model: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0", profile: "external" };

  async function boot(status) {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": status,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
  }

  it("shows the model's readable name, not the literal word 'external'", async () => {
    await boot(EXTERNAL_STATUS);
    const row = document.querySelector("#loaded-model");
    expect(row.hidden).toBe(false);
    const text = document.querySelector("#loaded-model-name").textContent;
    expect(text.toLowerCase()).not.toBe("external");
    // derived from the HF id: repo basename + quant, readable and specific
    expect(text).toContain("Swift-Qwen3.8-27B");
  });

  it("keeps a real profile name when one is known (no regression)", async () => {
    await boot({ ...EXTERNAL_STATUS, model: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0", profile: "qwen3.8-27b-swift" });
    expect(document.querySelector("#loaded-model-name").textContent).toBe("qwen3.8-27b-swift");
  });

  it("derives the same readable name in the detail line and GPU card label", async () => {
    await boot(EXTERNAL_STATUS);
    const detail = document.querySelector("#status-detail").textContent;
    expect(detail).toContain("Swift-Qwen3.8-27B");
    expect([ ...document.querySelectorAll(".gpu-model") ].every((el) => !/external/i.test(el.textContent))).toBe(true);
  });

  it("shows nothing new when running with NO model id and external profile (no crash)", async () => {
    await boot({ running: true, pid: 4242, port: 8080, healthy: true, model: null, profile: "external" });
    const row = document.querySelector("#loaded-model");
    expect(row.hidden).toBe(true); // no data → hidden, rather than a bare 'external' pill
    expect(() => window.__app.renderStatus()).not.toThrow();
  });

  it("exact format for the external HF id: basename plus space-separated quant", async () => {
    await boot(EXTERNAL_STATUS);
    expect(document.querySelector("#loaded-model-name").textContent).toBe("Swift-Qwen3.8-27B Q8_0");
    // full id stays in the hover title so nothing is lost
    expect(document.querySelector("#loaded-model").title).toContain(":Q8_0");
  });
});

// -- Render dashboard -------------------------------------------------------

it("renders dashboard shows empty state when no job is active", () => {
  document.body.innerHTML =
    '<div class="spacewalk-banner" id="spacewalk-banner" hidden></div>' +
    '<span id="render-badge"></span><div id="renders-empty">Nothing Currently Rendering</div><div id="render-grid"></div>';
  window.__state.renderStatus = {
    comfy: { server_up: true, queue_remaining: 0, queue_running: 0 },
    krea2: { server_up: true, queue_len: 0 },
  };
  window.__renderRenders();
  expect(document.getElementById("renders-empty").hidden).toBe(false);
  expect(document.getElementById("render-badge").textContent).toBe("idle");
});

it("renders dashboard shows active ComfyUI queue and hides empty note", () => {
  document.body.innerHTML =
    '<div class="spacewalk-banner" id="spacewalk-banner" hidden></div>' +
    '<span id="render-badge"></span><div id="renders-empty" hidden>Nothing Currently Rendering</div><div id="render-grid"></div>';
  window.__state.renderStatus = {
    comfy: { server_up: true, queue_remaining: 1, queue_running: 0, base_url: "http://127.0.0.1:8188" },
  };
  window.__renderRenders();
  expect(document.getElementById("renders-empty").hidden).toBe(true);
  expect(document.getElementById("render-badge").textContent).toBe("rendering");
  expect(document.getElementById("render-grid").innerHTML).toContain("ComfyUI");
});

it("spacewalk banner becomes global and persistent while active", () => {
  document.body.innerHTML =
    '<div class="spacewalk-banner" id="spacewalk-banner" hidden></div>' +
    '<span id="render-badge"></span><div id="renders-empty" hidden>Nothing Currently Rendering</div><div id="render-grid"></div>';
  window.__state.renderStatus = {
    spacewalk: { active: true, payload: "bash /tmp/render.sh", log_path: "/tmp/latest.log" },
  };
  window.__renderRenders();
  const banner = document.getElementById("spacewalk-banner");
  expect(banner.hidden).toBe(false);
  expect(banner.textContent).toContain("bash /tmp/render.sh");
});

it("active Krea2, Mesh, and Clip jobs each render a linked tile and clear the empty note", () => {
  document.body.innerHTML =
    '<div class="spacewalk-banner" id="spacewalk-banner" hidden></div>' +
    '<span id="render-badge"></span><div id="renders-empty" hidden>Nothing Currently Rendering</div><div id="render-grid"></div>';
  window.__state.renderStatus = {
    krea2: { server_up: true, queue_len: 1, active_job_id: "job1", last_artifact: "/renders/job1_0.png" },
    mesh: { active_session_id: "session1", stage: "rigging", last_artifact: "/models/session1.glb" },
    clip: { active_request_id: "request1", state: "video_running", video_progress_pct: 42 },
  };
  window.__renderRenders();
  const grid = document.getElementById("render-grid").innerHTML;
  expect(document.getElementById("renders-empty").hidden).toBe(true);
  expect(grid).toContain("Krea2 Studio");
  expect(grid).toContain("Mesh Studio");
  expect(grid).toContain("Clip Maker");
  expect(grid).toContain("/renders/job1_0.png");
  expect(grid).toContain("video 42%");
});

// -- GPU cards: KV cache slice ----------------------------------------------

describe("GPU KV cache slice", () => {
  it("renders the KV cache as a teal slice and a +GB label when a model runs", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true,
        kv: { model: "bartowski/Qwen3.8-27B-GGUF:Q5_K_L", ctx_size: 131072,
              kv_total_gb: 32.06, kv_on_gpu_gb: 11.9, kv_ram_gb: 20.16,
              per_gpu_gb: { "0": 6.32, "1": 5.58 }, pinned_gpus: ["0", "1"] } },
      "/api/gpus": { gpus: [
        { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 4.7, util_pct: 22, temp_c: 76, kv_cache_gb: 6.32 },
        { index: 1, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 1.9, util_pct: 43, temp_c: 62, kv_cache_gb: 5.58 },
      ] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const kvFill = document.querySelector("#gpu-grid .meter-fill.vram-kv");
    expect(kvFill).toBeTruthy();
    expect(kvFill.getAttribute("style")).toContain("width:");
    expect(document.querySelector("#gpu-grid .gpu-card").textContent).toContain("KV cache");
  });

  it("shows no KV slice when nothing is running", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": { gpus: [
        { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 4.7, util_pct: 22, temp_c: 76, kv_cache_gb: 0 },
        { index: 1, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 1.9, util_pct: 43, temp_c: 62, kv_cache_gb: 0 },
      ] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    // No running model → no KV slice element is rendered at all (and the bar
    // must not overflow), so we assert the teal segment is absent.
    expect(document.querySelector("#gpu-grid .meter-fill.vram-kv")).toBeNull();
    expect(document.querySelector("#gpu-grid .gpu-card").textContent).not.toContain("KV cache");
  });

  it("stacks weights + KV + other segments exactly to the used span", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true },
      "/api/gpus": { gpus: [
        // used = 24 - 3.75 = 20.25 GB; server says weights 16.0 + kv 3.2 + rest other (≈1.05)
        { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 3.75, util_pct: 10, temp_c: 40,
          kv_cache_gb: 3.2, weights_gb: 16.0, overhead_gb: 1.05 },
      ] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const card = document.querySelector("#gpu-grid .gpu-card");
    // weights starts at 0 and spans its share of the 24 GB total…
    expect(parseFloat(card.querySelector(".meter-vram .vram").style.left)).toBe(0);
    const wW = parseFloat(card.querySelector(".meter-vram .vram").style.width);
    const kvEl = card.querySelector(".meter-vram .vram-kv");
    const oEl = card.querySelector(".meter-vram .vram-other");
    expect(kvEl).toBeTruthy();
    expect(parseFloat(kvEl.style.left)).toBeCloseTo(wW, 1); // starts where weights ends
    expect(oEl).toBeTruthy();
    // …and the three segments tile without a gap and never exceed the bar.
    const oEnd = parseFloat(oEl.style.left) + parseFloat(oEl.style.width);
    const usedPct = (20.25 / 24) * 100;
    expect(oEnd).toBeLessThanOrEqual(usedPct + 0.6); // small tolerance for rounding
    expect(card.textContent).toContain("GB weights");
    expect(card.textContent).toContain("GB other");
  });
});

// -- GPU temp meter: fixed 0 → programmed shutdown-temp scale ---------------

describe("GPU temp meter scale", () => {
  it("scales linearly from 0 to the shutdown temp and clamps at the top", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": { gpus: [
        { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 4.7, util_pct: 22, temp_c: 49, shutdown_c: 98 },
        { index: 1, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 1.9, util_pct: 43, temp_c: 110, shutdown_c: 98 },
      ] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const cards = [ ...document.querySelectorAll("#gpu-grid .gpu-card") ];
    // 49 C on a 98 C shutdown ceiling = exactly half the bar…
    expect(parseFloat(cards[0].querySelector(".meter-fill.temp").style.width)).toBeCloseTo(50, 1);
    // …and past-shutdown readings clamp to full, never overflow the meter.
    expect(parseFloat(cards[1].querySelector(".meter-fill.temp").style.width)).toBe(100);
    // The ceiling is shown next to the reading so the gauge is explicit.
    expect(cards[0].textContent).toContain("/ 98°C");
  });

  it("renders an empty bar when no shutdown scale is known", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": { gpus: [
        { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24, free_gb: 4.7, util_pct: 22, temp_c: 76 },
      ] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const card = document.querySelector("#gpu-grid .gpu-card");
    // No static scale → no bar (the old ad-hoc temp-minus-30 scale is gone).
    expect(parseFloat(card.querySelector(".meter-fill.temp").style.width)).toBe(0);
  });
});

// -- server card status -----------------------------------------------------

describe("server card status (no feed)", () => {
  it("has no status-feed element in the server card", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true,
        kv: { model: "bartowski/Qwen3.8-27B-GGUF:Q5_K_L", ctx_size: 131072,
              kv_total_gb: 32.06, kv_on_gpu_gb: 11.9, kv_ram_gb: 20.16,
              per_gpu_gb: { "0": 6.32, "1": 5.58 }, pinned_gpus: ["0", "1"] } },
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    expect(document.querySelector("#status-feed")).toBeNull();
    expect(document.querySelector(".status-feed-item")).toBeNull();
  });

  it("renders the running detail line from status (no feed growth)", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true,
        model: "ukisai/Swift-Qwen3.8-27B-GGUF:Swift-Qwen3.8-27B-Q8_0.gguf",
        profile: "qwen3.8-27b-swift", task: "coding" },
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const detail = document.querySelector("#status-detail");
    expect(detail.textContent).toContain("healthy");
    expect(detail.textContent).toContain("4242");
    expect(document.querySelector("#status-badge").textContent).toBe("running");
    // Re-render repeatedly to confirm the list of backend responses does NOT grow.
    const app = window.__app;
    app.renderStatus(); app.renderStatus();
    expect(document.querySelectorAll(".status-feed-item")).toHaveLength(0);
    expect(document.querySelector("#status-feed")).toBeNull();
  });

  it("shows a persistent loaded-model row from status (survives page refresh)", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": { running: true, pid: 4242, port: 8080, healthy: true,
        model: "ukisai/Swift-Qwen3.8-27B-GGUF:Swift-Qwen3.8-27B-Q8_0.gguf",
        profile: "qwen3.8-27b-swift", task: "coding" },
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const row = document.querySelector("#loaded-model");
    const name = document.querySelector("#loaded-model-name");
    expect(row.hidden).toBe(false);
    // Prefer the profile short-name over the raw HF id.
    expect(name.textContent).toBe("qwen3.8-27b-swift");
    // Full id is kept as the hover title so the quantization stays discoverable.
    expect(row.title).toContain("Q8_0.gguf");
  });

  it("hides the loaded-model row when the server is stopped", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const row = document.querySelector("#loaded-model");
    expect(row.hidden).toBe(true);
    expect(document.querySelector("#loaded-model-name").textContent).toBe("");
  });

  it("renders the stopped detail line without a feed", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const detail = document.querySelector("#status-detail");
    expect(detail.textContent).toContain("Not running");
    expect(document.querySelector("#status-feed")).toBeNull();
  });
});

// -- profile table KV column -------------------------------------------------

describe("profile table KV column", () => {
  it("shows a RAM tag for kv-offload (default) and GB for --no-kv-offload", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": {
        profiles: [
          { name: "ram-kv", model: "bartowski/Qwen3.8-27B-GGUF:Q5_K_L", cuda_devices: ["0"],
            params: { "--ctx-size": "131072" }, dflash2: false, kv_cache_gb: 0 },
          { name: "gpu-kv", model: "bartowski/Qwen3.8-27B-GGUF:Q5_K_L", cuda_devices: ["0"],
            params: { "--ctx-size": "131072", "--no-kv-offload": true }, dflash2: false, kv_cache_gb: 32.06 },
        ],
      },
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    expect(rows).toHaveLength(2);
    // header has the new column
    expect([...document.querySelectorAll(".profile-table th")].map(t => t.textContent)).toContain("KV Cache");
    // default kv-offload → RAM tag
    expect(rows[0].querySelector(".td-kv").textContent).toContain("RAM");
    // --no-kv-offload → GB figure
    expect(rows[1].querySelector(".td-kv").textContent).toContain("32.1 GB");
  });
});

// -- GPU cards: no-GPU degraded state ------------------------------------------

describe("degraded state", () => {
  it("renders a no-GPU notice when nvidia-smi is unavailable", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": { gpus: [] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    expect(document.querySelector("#gpu-none").style.display).not.toBe("none");
    expect(document.querySelectorAll("#gpu-grid .gpu-card")).toHaveLength(0);
  });
});

// -- model download UI ----------------------------------------------------

const FIXTURE_DOWNLOADS = {
  "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0": {
    model_ref: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0",
    repo_id: "ukisai/Swift-Qwen3.8-27B-GGUF",
    filename: "swift-qwen3.8-27b-q8_0.gguf",
    status: "downloading",
    progress: 52.3,
    downloaded_bytes: 1326,
    total_bytes: 2535,
    started_at: 123456.789,
    completed_at: null,
    error: null,
  },
};

const FIXTURE_PROFILES_WITH_DL = {
  profiles: [
    {
      name: "qwen3.8-flash-next",
      model: "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS",
      cuda_devices: ["0"],
      description: "daily driver",
      params: { "-c": "16384", "--n-gpu-layers": "99" },
      dflash2: false,
      cached: true,
    },
    {
      name: "qwen3.8-27b-swift",
      model: "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0",
      cuda_devices: ["0"],
      description: "spec draft",
      params: { "-c": "16384" },
      dflash2: true,
      cached: false,
    },
  ],
};

describe("download column", () => {
  async function boot(routes) {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES_WITH_DL,
      "/api/categories": FIXTURE_CATEGORIES,
      "/api/downloads": FIXTURE_DOWNLOADS,
      ...routes,
    });
  }

  it("shows a Cached badge for a model that is already cached", async () => {
    await boot({});
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    const cachedCell = rows[0].querySelector(".col-dl");
    expect(cachedCell.textContent).toContain("Cached");
  });

  it("shows a Download button for a model that is not cached", async () => {
    await boot({ "/api/downloads": {} });
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    const dlCell = rows[1].querySelector(".col-dl");
    const btn = dlCell.querySelector(".btn-download");
    expect(btn).toBeTruthy();
    expect(btn.disabled).toBe(false);
  });

  it("shows a progress bar with percentage when actively downloading", async () => {
    const a = await boot({});
    a.refreshAll();
    await window.__boot; // let async refresh complete
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    const dlCell = rows[1].querySelector(".col-dl");
    const bar = dlCell.querySelector(".dl-progress");
    expect(bar).toBeTruthy();
    const fill = dlCell.querySelector(".dl-fill");
    expect(fill.style.width).toBe("52.3%");
    const pct = dlCell.querySelector(".dl-pct");
    expect(pct.textContent).toContain("52.3");
    const sub = dlCell.querySelector(".dl-sub");
    expect(sub.textContent).toContain("1 KB"); // 1326 bytes → 1 KB
  });

  it("startDownload posts to /api/download", async () => {
    const a = await boot({
      "POST /api/download": () => ({ status: "ok" }),
    });
    await a.startDownload("ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0");
    const call = window.fetch.mock.calls.find(
      ([u]) => String(u).includes("/api/download") && u !== "/api/downloads",
    );
    expect(call).toBeTruthy();
    const body = JSON.parse(call[1].body);
    expect(body.model).toBe("ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0");
  });

  it("cancelDownload posts to /api/download/cancel", async () => {
    const a = await boot({
      "POST /api/download/cancel": () => ({ status: "canceled" }),
    });
    await a.cancelDownload("ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0");
    const call = window.fetch.mock.calls.find(([u]) =>
      String(u).includes("/api/download/cancel"),
    );
    expect(call).toBeTruthy();
    const body = JSON.parse(call[1].body);
    expect(body.model).toBe("ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0");
  });

  it("strata row ignores the HF download registry entirely (no Retry on stale error)", async () => {
    // engine:strata owns its files via setup.sh — a bogus repo-id ERROR from the
    // downloads map must not render Error/Retry nor poison p.cached.
    const STRATA_PROFILES = { profiles: [
      { name: "strata-x", model: "Qwen/Qwen (IQ3_XXS via Strata setup)", engine: "strata",
        cuda_devices: null, params: {}, dflash2: false, tasks: {}, cached: true },
    ]};
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": STRATA_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
      "/api/downloads": { "Qwen/Qwen (IQ3_XXS via Strata setup)": { status: "error", error: "Repo id must use alphanumeric chars" } },
    });
    const cell = document.querySelector("#profile-rows tr .col-dl");
    // Strata rows badge "Cached" in the Download column (same green badge as
    // llama cached rows) — engine ownership is shown by the VRAM-cell badge.
    expect(cell.textContent).toContain("Cached");
    expect(cell.querySelector(".dl-badge").classList.contains("dl-cached")).toBe(true);
    expect(cell.querySelector(".btn-retry")).toBe(null);
    expect(cell.querySelector(".dl-error")).toBe(null);
  });
});

// -- strata launch gate --------------------------------------------------------

describe("strata profile launch (no tasks)", () => {
  // Regression: an empty tasks:{} map is truthy — gating on object presence left
  // Launch permanently disabled with a hidden dropdown that could never satisfy it.
  async function bootStrata(routes = {}) {
    const profiles = { profiles: [
      { name: "strata-x", model: "Qwen/Qwen3.8 (IQ3_XXS via Strata)", engine: "strata",
        cuda_devices: null, params: {}, dflash2: false, tasks: {}, cached: true },
    ]};
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": profiles,
      "/api/categories": FIXTURE_CATEGORIES,
      "GET /api/profiles/strata-x": profiles.profiles[0],
      ...routes,
    });
  }

  it("Launch stays enabled for a task-less (engine:strata) profile", async () => {
    const a = await bootStrata();
    a.selectProfile("strata-x");
    await settle();
    expect(document.querySelector("#launch-task").hidden).toBe(true); // no dropdown either way
    expect(document.querySelector("#launch-btn").disabled).toBe(false);
  });

  it("Launch posts the strata profile without a task", async () => {
    const a = await bootStrata({ "POST /api/launch": async () => ({ status: "launched", pid: 99 }) });
    a.selectProfile("strata-x");
    await settle();
    await a.launch(); // must NOT toast 'Pick a task mode first'
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    expect(call).toBeTruthy();
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("strata-x");
    expect(body.task ?? null).toBe(null);
  });

  // (Non-empty task maps stay mandatory — asserted in the 'hides the task dropdown…' test.)
});

// -- strata settings editor ----------------------------------------------------

describe("strata launch-settings editor", () => {
  const STRATA_PROFILE = {
    name: "qwen-strata",
    model: "info (strata-owned)",
    engine: "strata",
    cuda_devices: [],
    description: "strata row",
    params: { "--pack": "/p", "--max-context": "131072", "--kv": "int8", "--mmap-experts": true, "--gpu": "0,1", "--layer-split": "auto" },
    strata_script: "/opt/Strata/run-x.sh",
    dflash2: false,
    tasks: {},
  };

  async function boot() {
    const profiles = structuredClone(FIXTURE_PROFILES);
    profiles.profiles.push(structuredClone(STRATA_PROFILE));
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": profiles,
      "/api/profiles/qwen-strata": STRATA_PROFILE,
      "/api/categories": FIXTURE_CATEGORIES,
    });
  }

  it("fills the base editor with the strata engine args", async () => {
    const a = await boot();
    a.selectProfile("qwen-strata");
    await settle();
    expect(document.querySelector("#settings-editor-wrap").hidden).toBe(false);
    const value = document.querySelector("#editor-base").value;
    expect(value).toContain("--max-context 131072");
    expect(value).toContain("--mmap-experts true");   // bool round-trips as `flag true`
    expect(value).toContain("--gpu 0,1");
    expect(document.querySelector("#editor-note").textContent).toContain("strata-<model>.json");
  });

  it("previews the run script (not a llama serve line) for a strata profile", async () => {
    const a = await boot();
    a.selectProfile("qwen-strata");
    await settle();
    const cmd = document.querySelector("#cmd-preview").textContent;
    expect(cmd).toContain("/opt/Strata/run-x.sh");
    expect(cmd).not.toContain("llama");
    expect(cmd).toContain("--max-context 131072");
  });

  it("persists strata edits through the same /params endpoint", async () => {
    const a = await boot();
    a.selectProfile("qwen-strata");
    await settle();
    const editor = document.querySelector("#editor-base");
    editor.focus();
    editor.value = document.querySelector("#editor-base").value.replace("--gpu 0,1", "--gpu 0");
    editor.dispatchEvent(new Event("input", { bubbles: true }));
    editor.dispatchEvent(new Event("focusout", { bubbles: true }));
    document.querySelector("#launch-model").focus();
    await new Promise((resolve) => setTimeout(resolve, 10));
    const call = window.fetch.mock.calls.find(([, opts]) => opts && opts.method === "POST");
    expect(call).toBeTruthy();
    expect(call[0]).toBe("/api/profiles/qwen-strata/params");
    expect(JSON.parse(call[1].body)).toEqual({ updated: { "--gpu": "0" }, removed: [] });
  });
});

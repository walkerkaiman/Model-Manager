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
  history: [
    { ts: 1000, free_gb: [5.0, 2.0] },
    { ts: 1005, free_gb: [4.7, 1.9] },
  ],
};

const FIXTURE_STATUS = { running: false, pid: null, port: 8080, healthy: false };

const FIXTURE_PROFILES = {
  profiles: [
    {
      name: "qwen3.8-27b-ud-q6",
      model: "unsloth/Qwen3.8-27B-GGUF:Q6_K_XL",
      cuda_devices: ["0"],
      description: "daily driver",
      params: { "--ctx-size": "16384", "--n-gpu-layers": "99" },
      dflash2: false,
    },
    {
      name: "qwen3.8-27b-dflash2",
      model: "unsloth/Qwen3.8-27B-GGUF:Q6_K_XL",
      cuda_devices: ["0"],
      description: "spec draft",
      params: { "--ctx-size": "16384" },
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
      json: async () => (typeof hit === "function" ? await hit() : hit),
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
        refreshAll, renderStatus, renderGpus, renderProfiles,
        renderKpis, renderHistory, selectProfile,
        launch, stop,
      };`
  );
  return window.__app;
}

let app = null;

afterEach(async () => {
  if (app) {
    try {
      window.clearInterval(app.getState().pollTimer);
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

    // sidebar profile list: valid profiles only, with descriptions
    const items = [...document.querySelectorAll("#profile-list .profile-item")];
    expect(items).toHaveLength(2);
    expect(items[0].textContent).toContain("qwen3.8-27b-ud-q6");
    expect(items[0].textContent).toContain("daily driver");

    // KPIs: profile count + total VRAM across GPUs
    const kpiVals = [...document.querySelectorAll(".kpi-value")].map((e) => e.textContent.trim());
    expect(kpiVals).toContain("2");
    expect(kpiVals).toContain("48 GB");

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

  it("renders VRAM history as an SVG chart", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    const paths = document.querySelectorAll("#vram-chart svg path.line");
    expect(paths.length).toBeGreaterThanOrEqual(2); // one path per GPU
  });
});

// -- profile selection --------------------------------------------------------

describe("profile selection", () => {
  async function boot() {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/profiles/qwen3.8-27b-ud-q6": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
    });
  }

  it("selecting a profile marks it active and fills the launch card", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-27b-ud-q6");
    expect(document.querySelector(".profile-item.active")).toBeTruthy();
    expect(document.querySelector("#launch-model").value).toBe("unsloth/Qwen3.8-27B-GGUF:Q6_K_XL");
    expect(document.querySelector("#launch-cuda").value).toBe("0");
  });

  it("shows profile param count in the launch card", async () => {
    const a = await boot();
    a.selectProfile("qwen3.8-27b-ud-q6");
    expect(document.querySelector("#profile-summary").textContent).toContain("2"); // 2 params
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
      "/api/profiles/qwen3.8-27b-ud-q6": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("launch posts the selected profile + params and reports launched", async () => {
    const a = await boot({
      "POST /api/launch": async () => ({ status: "launched", pid: 777 }),
    });
    a.selectProfile("qwen3.8-27b-ud-q6");
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("qwen3.8-27b-ud-q6");
    expect(body.extra_params).toEqual({ "--ctx-size": "16384", "--n-gpu-layers": "99" });
    expect(document.querySelector("#status-toast").textContent).toContain("Launched");
  });

  it("launch with no profile or model is blocked", async () => {
    const a = await boot({});
    await a.launch();
    expect(window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"))).toBeUndefined();
    expect(document.querySelector("#status-toast").textContent).toContain("Select a profile");
  });

  it("stop posts to /api/stop", async () => {
    const a = await boot({ "POST /api/stop": () => ({ status: "stopped" }) });
    window.confirm = () => false; // no force
    await a.stop();
    expect(window.fetch.mock.calls.find(([u]) => String(u).includes("/api/stop"))).toBeTruthy();
  });
});

// -- GPU cards: no-GPU degraded state ------------------------------------------

describe("degraded state", () => {
  it("renders a no-GPU notice when nvidia-smi is unavailable", async () => {
    await bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": { gpus: [], history: [] },
      "/api/profiles": FIXTURE_PROFILES,
      "/api/categories": FIXTURE_CATEGORIES,
    });
    expect(document.querySelector("#gpu-none").style.display).not.toBe("none");
    expect(document.querySelectorAll("#gpu-grid .gpu-card")).toHaveLength(0);
  });
});

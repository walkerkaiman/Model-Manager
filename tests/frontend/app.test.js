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
  profiles: [
    {
      name: "dagger-27b-q6",
      model: "peculiar-ragdoll/Dagger-Qwen3.6-27B-GGUF:Q6_K_L",
      cuda_devices: ["0"],
      description: "daily driver",
      params: { "--ctx-size": "16384", "--n-gpu-layers": "99" },
      dflash2: false,
    },
    {
      name: "qwen3.8-27b-dflash2",
      model: "peculiar-ragdoll/Dagger-Qwen3.6-27B-GGUF:Q6_K_L",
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
        refreshAll, renderStatus, renderGpus,
        selectProfile,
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

    // profile table: valid profiles only (error ones filtered out)
    const rows = [...document.querySelectorAll("#profile-rows tr")];
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain("dagger-27b-q6");
    expect(rows[0].textContent).toContain("Dagger-Qwen3.6-27B-GGUF:Q6_K_L");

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

// -- profile selection --------------------------------------------------------

describe("profile selection", () => {
  async function boot() {
    return bootWith({
      "/api/config": FIXTURE_CONFIG,
      "/api/status": FIXTURE_STATUS,
      "/api/gpus": FIXTURE_GUSPS,
      "/api/profiles": FIXTURE_PROFILES,
      "/api/profiles/dagger-27b-q6": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
    });
  }

  it("selecting a profile marks it active and fills the launch card", async () => {
    const a = await boot();
    a.selectProfile("dagger-27b-q6");
    expect(document.querySelector("#profile-rows tr.active")).toBeTruthy();
    expect(document.querySelector("#launch-model").value).toBe("peculiar-ragdoll/Dagger-Qwen3.6-27B-GGUF:Q6_K_L");
    expect(document.querySelector("#launch-cuda").value).toBe("0");
  });

  it("shows profile param count in the launch card", async () => {
    const a = await boot();
    a.selectProfile("dagger-27b-q6");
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
      "/api/profiles/dagger-27b-q6": FIXTURE_PROFILES.profiles[0],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("launch posts the selected profile + params and reports launched", async () => {
    const a = await boot({
      "POST /api/launch": async () => ({ status: "launched", pid: 777 }),
    });
    a.selectProfile("dagger-27b-q6");
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("dagger-27b-q6");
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

// -- task modes (coding / philosophy) -----------------------------------------

const TASK_PROFILES = {
  profiles: [
    {
      name: "qwen3.8-27b-dflash2",
      model: "bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
      cuda_devices: ["0", "1"],
      description: "qwen 3.8",
      params: { "--ctx-size": "16384" },
      dflash2: true,
      tasks: {
        coding: { "--temp": "1.0", "--reasoning-effort": "low" },
        philosophy: { "--temp": "1.0", "--reasoning-effort": "high" },
      },
    },
    {
      name: "dagger-27b-q6",
      model: "peculiar-ragdoll/Dagger-Qwen3.6-27B-GGUF:Q6_K_L",
      cuda_devices: ["0"],
      description: "daily driver",
      params: { "--ctx-size": "16384" },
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
      "/api/profiles/qwen3.8-27b-dflash2": TASK_PROFILES.profiles[0],
      "/api/profiles/dagger-27b-q6": TASK_PROFILES.profiles[1],
      "/api/categories": FIXTURE_CATEGORIES,
      ...routes,
    });
  }

  it("hides the task dropdown for no-tasks profiles, shows it for task profiles", async () => {
    const a = await boot({});
    const sel = document.querySelector("#launch-task");

    a.selectProfile("dagger-27b-q6");
    await settle();
    expect(sel.hidden).toBe(true);
    expect(sel.options.length).toBe(1); // placeholder only
    expect(document.querySelector("#launch-btn").disabled).toBe(false);

    a.selectProfile("qwen3.8-27b-dflash2");
    await settle();
    expect(sel.hidden).toBe(false);
    const labels = [...sel.options].map((o) => o.textContent);
    expect(labels).toContain("Coding");
    expect(labels).toContain("Philosophy");
    // mandatory: launch blocked until a task is picked
    expect(document.querySelector("#launch-btn").disabled).toBe(true);
  });

  it("launch without a picked task is blocked (dropdown + guard)", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 1 }) });
    a.selectProfile("qwen3.8-27b-dflash2");
    await settle();
    await a.launch(); // guard catches even though the button would be disabled
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    expect(call).toBeUndefined();
    expect(document.querySelector("#status-toast").textContent).toContain("Pick a task mode first");
  });

  it("launch posts the selected task in the body", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 777 }) });
    a.selectProfile("qwen3.8-27b-dflash2");
    await settle();
    pickTask("coding");
    expect(document.querySelector("#launch-btn").disabled).toBe(false);
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.profile).toBe("qwen3.8-27b-dflash2");
    expect(body.task).toBe("coding");
  });

  it("launch for a no-tasks profile posts no task key", async () => {
    const a = await boot({ "POST /api/launch": async () => ({ status: "launched", pid: 777 }) });
    a.selectProfile("dagger-27b-q6");
    await settle();
    await a.launch();
    const call = window.fetch.mock.calls.find(([u]) => String(u).includes("/api/launch"));
    const body = JSON.parse(call[1].body);
    expect(body.task).toBeUndefined();
  });

  it("cmd preview merges the selected task's flags on top of base params", async () => {
    const a = await boot({});
    a.selectProfile("qwen3.8-27b-dflash2");
    await settle();
    const preview = document.querySelector("#cmd-preview");
    expect(preview.textContent).toContain("--ctx-size 16384");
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

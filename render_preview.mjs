
import { JSDOM } from "jsdom";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
const ROOT = "/home/kaiman/Documents/Software-Repos/Model Manager/static";
const html0 = readFileSync(ROOT + "/index.html", "utf8");
const css  = readFileSync(ROOT + "/styles.css", "utf8");

const FIXTURES = {
  status: { running: true, model_loaded: false },
  gpus: [
    { index: 1, name: "NVIDIA GeForce RTX 3090", total_gb: 24.7, free_gb: 23.85, util_pct: 5, temp_c: 47 },
    { index: 0, name: "NVIDIA GeForce RTX 3090", total_gb: 24.1, free_gb: 3.6,  util_pct: 88, temp_c: 75 },
  ],
};

const dom = new JSDOM(html0.replace(/<script src="app\.js"><\/script>\s*/, ""), { runScripts: "outside-only" });
const w = dom.window;
w.fetch = async (url) => ({ ok: true, status: 200, json: async () => url.includes("/gpus") ? { gpus: FIXTURES.gpus } : { running: true }, text: async()=>"{}", arrayBuffer: async()=>new ArrayBuffer(8), blob: async()=>({}) });
const appSrc = readFileSync(ROOT + "/app.js", "utf8").replace(/\nboot\(\);\s*$/, ""); // no boot -> we drive refreshAll ourselves for a clean one-shot render
w.eval(appSrc);
try { await w.refreshAll(); } catch (e) { console.error("refresh failed:", e.message); process.exit(2); }

const full = `<!doctype html><html><head><meta charset="utf-8"><style>\n` + css + `\n</style></head>` + dom.serialize().slice(dom.serialize().indexOf("<body>")) ;
mkdirSync("/tmp/mm-preview", { recursive: true });
writeFileSync("/tmp/mm-preview/desktop.html", full);
console.log("written");

# Model Manager

Profile-based launcher for `llama.cpp serve` on a dual-RTX-3090 box.
Three faces over one core: a Typer CLI, a FastAPI web UI, and per-model
launch scripts. Every model launches the same way each time, from a
single source of truth (its profile).

## Layout

```
model_manager.py          core: profiles, VRAM estimate, GPU+KV strategy, launch/stop
model_manager_cli.py      Typer CLI (mm / model_manager)
model_manager_server.py   FastAPI web UI (serves the dashboard + JSON API)
static/
  index.html              dashboard markup (dark analytics layout)
  styles.css              design tokens + responsive layout (dark + light themes)
  app.js                  vanilla JS: polling, KPIs, GPU cards, VRAM chart, launch card
llama_params.py           typed registry over llama_serve_params.json (255 params)
llama_serve_params.json   generated param metadata (see parse_llama_help.py)
parse_llama_help.py       regenerates llama_serve_params.json from `llama serve --help`
main.py                   CLI entry point
config/
  model_manager.yaml      global settings (binaries, host, port, HF cache dir)
  dflash2_addons.yaml     which base models have a DFlash2 draft + injected spec flags
  profiles/<name>.yaml    one per model — model ref, CUDA devices, params, dflash2
scripts/
  <name>.sh               one canonical launch script per cached model
```

## GPU + KV strategy

`auto_assign_gpu()` picks the placement from live `nvidia-smi` free VRAM
and a ctx-aware VRAM estimate (`estimate_model_vram()`): the model fits one
card → single GPU; otherwise it splits across the two most-headroom cards
(`--tensor-split 1,1`). When a profile explicitly sets `cuda_devices`, that
choice is respected — `auto_assign_gpu()` only runs when `cuda_devices` is
absent.

The dashboard's GPU field (`cuda_devices` on `/api/launch` + `/api/switch`,
`--cuda` on `serve`) overrides the profile for that launch only: `1`, `0,1`, or
blank to auto-assign. It never rewrites the profile YAML. Unknown cards are
refused. Strata rows take their GPUs from the Strata config instead.

### VRAM estimate

`estimate_model_vram(model_id, ctx_size)` computes the expected VRAM as:

  GGUF file size on disk + KV cache (scales with `ctx_size`) + 2 GB compute overhead

The KV cache term is derived from the model's parameter count, context
length, and bytes-per-element — so a 27B model at 65K context correctly
estimates ~36 GB (weights + ~16 GB KV), triggering dual-GPU assignment.
Previously a flat 4 GB overhead was used regardless of context, which
underestimated large-context models and caused OOM on single GPU.

### KV cache offload

All models launch with `--kv-offload` (GPU-first): llama.cpp keeps the KV
cache on GPU when there is room and spills to host RAM only when VRAM is
exhausted. This prevents OOM on dual-GPU when the model + KV cache exceeds
available VRAM.

An explicit `--kv-offload` or `--no-kv-offload` in a profile always wins —
use `--no-kv-offload` to force KV onto the GPUs with no fallback (will OOM
if it does not fit).

## Two llama.cpp builds

Most models run under the system binary as `llama serve`. **Anything using
a DFlash2 spec-draft addon runs under the standalone build binary**
(`config: dflash2_bin`, `…/Llama.cpp/llama.cpp/build/bin/llama-server`),
invoked directly with no `serve` subcommand, with `--spec-type draft-dflash`
and `--spec-draft-hf` injected from `dflash2_addons.yaml`. Routing is
automatic: a profile with `dflash2: true` and a registered draft uses the
build binary; everything else uses the system llama.

The DFlash2 registry (`config/dflash2_addons.yaml`) maps base-model
substrings to their draft companions. Every profile whose model matches a
registry entry must set `dflash2: true` — the audit
(`tests/test_vram_estimate.py` + manual check) confirms all three
Qwen3.8-27B profiles (dflash2, ud-q6, orca-q4) have it enabled.

## Quick start

```
uv sync                      # create .venv with deps
source .venv/bin/activate

# Web UI  (http://localhost:8081)
uv run python model_manager_server.py

# CLI
mm list                      # list profiles
mm status                    # running state + health
mm serve dagger-27b-q6   # launch a profile
mm stop                      # stop it

# Per-model scripts (deterministic, one per cached model)
./scripts/qwen3.8-27b-dflash2.sh
```

## Web dashboard

The FastAPI server serves a dark analytics dashboard (`static/`) plus the JSON
API. Layout: profile sidebar → KPI row (profiles / total VRAM / VRAM in use /
server) → live free-VRAM chart (one line per GPU) → server card (status,
launch inputs, command preview) → per-GPU cards (VRAM/util/temp meters) →
filterable profile table.

Endpoints used by the dashboard:

- `GET /api/gpus` — live `nvidia-smi` stats **plus** server-side free-VRAM
  history (appended on every poll, capped), which feeds the chart
- `GET /api/status`, `GET /api/profiles`, `GET /api/categories`
- `POST /api/launch`, `POST /api/stop`

The page polls `/api/gpus` + `/api/status` every 5 s. Dark/light theme toggle
is persisted in `localStorage`; on narrow screens the sidebar becomes a
hamburger-driven overlay.

### Hosted tools

`tools_integration.py` mounts optional tools into this server; `GET /api/tools`
lists them with `available` + `reason`. Unavailable tools vanish from the topbar.

- **Sculpt Studio** at `/sculpt/` — image → native Blender clay sculpt (repo
  `blender-image-sculpt`). Its *Ask AI* sculptor calls the model this manager
  serves (`http://127.0.0.1:<port>`), so load a vision-capable profile.
  Repo lookup: `$SCULPT_STUDIO_REPO` → `sculpt_repo:` in
  `config/model_manager.yaml` → sibling-folder discovery. Blender passes run as
  children of this server, so restarting `model-manager.service` interrupts a
  running pass (it is marked crashed on restart).

## Tests

```
uv pip install --python .venv/bin/python httpx pytest   # once
.venv/bin/python -m pytest tests/ -q                    # 23 tests:
                                                         #   test_server_api   (11)
                                                         #   test_server_port   (3)
                                                         #   test_vram_estimate (6)
                                                         #   test_kv_offload    (3)
npm test                                                # frontend: vitest + jsdom (static/app.js)
```

`test_vram_estimate.py` — ctx-aware VRAM estimate + GPU auto-assignment:
scales with context, 27B@65K exceeds single-GPU, 7B@65K fits single-GPU,
explicit `cuda_devices` respected.

`test_kv_offload.py` — KV offload strategy: dual-GPU allows spill
(GPU-first), single-GPU allows spill, explicit `--no-kv-offload` wins.

## Regenerating the param registry

After a llama.cpp update:

```
uv run python parse_llama_help.py          # rewrites llama_serve_params.json
```

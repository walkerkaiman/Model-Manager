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

`auto_assign_gpu()` picks the placement from live `nvidia-smi` free VRAM:
the model fits one card → single GPU; otherwise it splits across the two
most-headroom cards (`--tensor-split 1,1`).

The KV cache policy follows the placement (injected as a bare flag, since
this llama build rejects the `--kv-offload false` value form):

- **single GPU** → `--kv-offload` — KV may spill into host RAM
- **dual GPU**  → `--no-kv-offload` — KV pinned to the GPUs (no RAM spill)

An explicit `--kv-offload` / `--no-kv-offload` in a profile always wins.

## Two llama.cpp builds

Most models run under the system binary as `llama serve`. **Anything using
the Qwen3.8 DFlash2 spec-draft addon runs under the standalone build binary**
(`config: dflash2_bin`, `…/Llama.cpp/llama.cpp/build/bin/llama-server`),
invoked directly with no `serve` subcommand, with `--spec-type draft-dflash`
and `--spec-draft-hf` injected from `dflash2_addons.yaml`. Routing is
automatic: a profile with `dflash2: true` and a registered draft uses the
build binary; everything else uses the system llama.

## Quick start

```
uv sync                      # create .venv with deps
source .venv/bin/activate

# Web UI  (http://localhost:8081)
uv run python model_manager_server.py

# CLI
mm list                      # list profiles
mm status                    # running state + health
mm serve qwen3.8-27b-ud-q6   # launch a profile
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

## Tests

```
uv pip install --python .venv/bin/python httpx pytest   # once
.venv/bin/python -m pytest tests/ -q                    # backend: /api/gpus, static serving
npm test                                                # frontend: vitest + jsdom (static/app.js)
```

## Regenerating the param registry

After a llama.cpp update:

```
uv run python parse_llama_help.py          # rewrites llama_serve_params.json
```

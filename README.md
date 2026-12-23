# Model Manager

Profile-based launcher for `llama.cpp serve` on a dual-RTX-3090 box.
Three faces over one core: a Typer CLI, a FastAPI web UI, and per-model
launch scripts. Every model launches the same way each time, from a
single source of truth (its profile).

## Layout

```
model_manager.py          core: profiles, VRAM estimate, GPU+KV strategy, launch/stop
launch_failures.py        why a model died, in one sentence
model_files.py            which GGUFs a model ref means, and the memory they need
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

## Two models at once

There are two slots. **main** answers on `port` (8080), **second** on
`second_port` (8090); both are set in `config/model_manager.yaml`. Each has its
own PID, state and log files, so they start, stop and switch independently.

- Dashboard: pick *Second model* under Launch. CLI: `--slot second`.
  API: `"slot": "second"` on `/api/launch` + `/api/switch`, `?slot=second` on
  `/api/stop` + `/api/logs`. Leaving it out always means main.
- `GET /api/status` describes main at the top level and both under `slots`.
- A launch is refused when the other model leaves too little room on the chosen
  card (llama.cpp would quietly run on the CPU instead).
- Strata only runs as main, and needs its cards to itself.

## GPU + memory

A profile's `cuda_devices` pins its cards. Without one, `auto_assign_gpu()`
takes the card with the most free memory, or both if one is too small.

The dashboard's GPU field (`cuda_devices` on `/api/launch` + `/api/switch`,
`--cuda` on `serve`) overrides the profile for that launch only: `1`, `0,1`, or
blank to auto-assign. It never rewrites the profile YAML. Unknown cards are
refused. Strata rows take their GPUs from the Strata config instead.

Estimates come from the model files (`model_files.py`): GPU weights (minus
anything `-ot ...=CPU` keeps in RAM), vision and draft files, the KV cache worked
out from the model's layer layout at the profile's context size and cache type,
plus 2 GB of buffers. Before a model is downloaded its name is all there is to
go on, so that guess is rough. For a running model the dashboard shows measured
memory.

The KV cache goes on the GPU; `--no-kv-offload` in a profile keeps it in RAM.

## When a model fails

The dashboard watches both models every 3 s, with or without a tab open
(`ModelManager.check`). When one dies on its own it keeps the reason, taken from
the log and exit code (`launch_failures.py`), and shows it with the log until you
dismiss it, launch or stop. The CLI's `status` and the WhatsApp plugin say it too.

- A switch whose new model never gets ready goes back to the one that worked.
- A running model that crashes is started again once. If it dies again within
  10 minutes it stays down.
- Stopping it yourself (Stop, Ctrl+C, SIGTERM) or rebooting is not a crash.
- `auto_recover: false` in `config/model_manager.yaml` turns this off.

`GET /api/fit` says whether a launch fits right now. Once a setup has run fully on
the GPU its measured memory replaces the estimate; changing anything but sampling
goes back to the estimate. The dashboard warns before a launch that doesn't fit.

## Saved defaults

*Save task + GPU as default* writes `default_task` and `cuda_devices` to the
profile. A launch that names no task (API, CLI, WhatsApp) then uses that one.

## Process safety

- Models run in their own systemd scope, so restarting the dashboard leaves them
  running, and an out-of-memory kill takes the model without the dashboard.
- A process is only signalled when its PID *and* start time match the launch.
- A switch checks the profile, task, engine and GPU room before it stops anything.
- The server listens on 127.0.0.1 only. `MODEL_MANAGER_HOST=0.0.0.0` opens it to
  the network. There is no login, and anyone who can reach it can run programs.
- Requests sent by other websites are refused. If you reach the dashboard by a
  name other than localhost, an IP or this machine's hostname, list it in
  `MODEL_MANAGER_ALLOWED_HOSTS`.
- Each launch keeps its own log in `logs/`, named after its profile (newest 30).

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
mm serve muse30b --slot second   # a second model beside it

# Per-model scripts (deterministic, one per cached model)
./scripts/qwen3.8-27b-dflash2.sh
```

## Web dashboard

The FastAPI server serves the dashboard (`static/`) plus its JSON API: profile
table, server card (both models, launch inputs, command preview) and per-GPU
cards. It refreshes every 5 s while its tab is visible; one `nvidia-smi` reading
is shared by every endpoint and tab.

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
.venv/bin/python -m pytest tests/ -q
npm test                                                # frontend: vitest + jsdom (static/app.js)
```

## Regenerating the param registry

After a llama.cpp update:

```
uv run python parse_llama_help.py          # rewrites llama_serve_params.json
```

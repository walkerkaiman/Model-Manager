"""CLI frontend for the llama.cpp Model Manager.

Provides commands for managing model profiles, launching/stopping
llama serve instances, and generating shell scripts.

Usage:
    uv run model_manager serve <profile>      # Launch a profile
    uv run model_manager stop                  # Stop running instance
    uv run model_manager status                # Check status
    uv run model_manager list                  # List profiles
    uv run model_manager show <profile>        # Show profile details
    uv run model_manager create <name>         # Create new profile
    uv run model_manager generate <profile>    # Generate .sh script from profile
    uv run model_manager download <model|profile>  # Pre-download a model's GGUF
    uv run model_manager params                # List llama serve parameters
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

from model_manager import BusyError, ModelManager, ModelProfile, PROJECT_ROOT
from llama_params import param_registry

app = typer.Typer(
    name="model_manager",
    help="Model Manager for llama.cpp serve — manage profiles, launch, and stop instances.",
    no_args_is_help=True,
)

# Sub-app for param listing
param_app = typer.Typer(name="params", help="List and search llama serve parameters.")


# -- Helper ------------------------------------------------------------------

def get_mm() -> ModelManager:
    return ModelManager()


SLOT_OPTION = typer.Option("main", "--slot", help="Which model: 'main' or 'second' (two can run at once)")


def get_slot(slot: str) -> ModelManager:
    try:
        return get_mm().in_slot(slot)
    except ValueError as e:
        raise typer.BadParameter(str(e))


def format_profile_table(profiles: List[str]) -> None:
    """Print a nice table of profiles."""
    mm = get_mm()
    if not profiles:
        print("No profiles found.")
        return

    # Collect profile info
    rows = []
    for name in profiles:
        try:
            profile = mm.load_profile(name)
            model_short = profile.model.split(":")[0] if ":" in profile.model else profile.model
            if "/" in model_short:
                model_short = model_short.split("/")[-1] if "/" in model_short.rsplit("/", 1)[0].split("/")[-1] else model_short
            cuda = ",".join(profile.cuda_devices or ["?"])
            rows.append((name, model_short, cuda, profile.description))
        except Exception as e:
            rows.append((name, "ERROR", "", str(e)))

    # Print table
    print(f"{'Profile':<30} {'Model':<35} {'CUDA':<8} {'Description'}")
    print("-" * 100)
    for name, model, cuda, desc in rows:
        print(f"{name:<30} {model:<35} {cuda:<8} {desc}")


# -- Commands ----------------------------------------------------------------

@app.command()
def list():
    """List all available profiles."""
    mm = get_mm()
    profiles = mm.list_profiles()
    format_profile_table(profiles)
    print(f"\nTotal: {len(profiles)} profiles")


@app.command()
def show(profile: str = typer.Argument(..., help="Profile name to show")):
    """Show details of a profile."""
    mm = get_mm()
    try:
        p = mm.load_profile(profile)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        raise typer.Exit(1)

    print(f"Profile: {p.name}")
    if p.description:
        print(f"Description: {p.description}")
    print(f"Model: {p.model}")
    if p.cuda_devices:
        print(f"CUDA devices: {','.join(p.cuda_devices)}")
    if p.host:
        print(f"Host: {p.host}")
    if p.port:
        print(f"Port: {p.port}")
    if p.params:
        print("Parameters:")
        for flag, value in sorted(p.params.items()):
            param = param_registry.lookup(flag)
            known = param.category if param else "unknown"
            print(f"  {flag:<30} = {value}  [{known}]")


@app.command()
def serve(
    profile: str = typer.Argument(None, help="Profile name to launch"),
    model: str = typer.Option(None, "--model", "-m", help="HuggingFace repo or local model path"),
    temp: float = typer.Option(None, "--temp", help="Temperature"),
    top_p: float = typer.Option(None, "--top-p", help="Top-p sampling"),
    top_k: int = typer.Option(None, "--top-k", help="Top-k sampling"),
    repeat_penalty: float = typer.Option(None, "--repeat-penalty", help="Repeat penalty"),
    ctx_size: int = typer.Option(None, "--ctx-size", "-c", help="Context size"),
    gpu_layers: str = typer.Option(None, "--n-gpu-layers", help="GPU layers (e.g. 'all' or 999)"),
    tensor_split: str = typer.Option(None, "--tensor-split", help="Tensor split e.g. '1,1'"),
    cuda: str = typer.Option(None, "--cuda", "-g", help="CUDA devices e.g. '0' or '0,1'"),
    port: int = typer.Option(None, "--port", help="Port override"),
    host: str = typer.Option(None, "--host", help="Host override"),
    dflash2: bool = typer.Option(False, "--dflash2/--no-dflash2", help="Enable DFlash2 spec-draft addon (if one is registered for this model)"),
    extra: Optional[List[str]] = typer.Option(None, "--extra", "-e", help="Extra params in form 'flag=value'"),
    task: Optional[str] = typer.Option(None, "--task", "-t", help="Task mode from the profile's tasks: section (required when the profile declares tasks)."),
    slot: str = SLOT_OPTION,
):
    """Launch a llama serve instance from a profile or inline model."""
    mm = get_slot(slot)

    if mm.is_running():
        pid = mm._read_pid()
        print(f"Already running (PID: {pid}). Use 'stop' first.")
        raise typer.Exit(1)

    # Build inline params
    extra_params: dict = {}
    if temp is not None:
        extra_params["--temp"] = temp
    if top_p is not None:
        extra_params["--top-p"] = top_p
    if top_k is not None:
        extra_params["--top-k"] = top_k
    if repeat_penalty is not None:
        extra_params["--repeat-penalty"] = repeat_penalty
    if ctx_size is not None:
        extra_params["--ctx-size"] = ctx_size
    if gpu_layers is not None:
        extra_params["--n-gpu-layers"] = gpu_layers
    if tensor_split is not None:
        extra_params["--tensor-split"] = tensor_split
    if port is not None:
        extra_params["--port"] = port
    if host is not None:
        extra_params["--host"] = host
    if extra:
        for e in extra:
            if "=" not in e:
                print(f"Error: --extra must be in format 'flag=value', got: {e}")
                raise typer.Exit(1)
            k, v = e.split("=", 1)
            # Validate the flag exists in the registry
            if not param_registry.lookup(k):
                print(f"Warning: '{k}' is not a recognized llama serve flag, passing through anyway.")
            extra_params[k] = v

    if cuda:
        cuda_list = [c.strip() for c in cuda.split(",")]
    else:
        cuda_list = None

    if profile and model:
        print("Error: provide either profile or model, not both.")
        raise typer.Exit(1)

    if not profile and not model:
        print("Error: must specify either --profile or --model.")
        raise typer.Exit(1)

    # When launching a profile that declares tasks but no --task was given,
    # default to the first task so the documented one-shot command
    # (`mm serve <profile>`) works exactly as it did before the task system.
    if profile and not model and not task:
        try:
            _p = mm.load_profile(profile)
            if _p.tasks:
                task = _p.default_task or sorted(_p.tasks)[0]
                print(f"  No --task given; using '{task}'.")
        except Exception:
            pass

    if profile and not model:
        # Load existing profile, apply overrides
        p = mm.load_profile(profile)
        if cuda_list:
            p.cuda_devices = cuda_list
        p.params.update(extra_params)
    else:
        # Create inline profile
        p = ModelProfile(
            name="inline",
            model=model,
            cuda_devices=cuda_list,
            params=extra_params,
        )

    # Build command (dry run first)
    cmd, env = p.to_command(mm.llama_bin, mm.host, mm.port, mm.dflash2_bin)
    print(f"Command: {' '.join(cmd[:3])} ... ({len(cmd)} args total)")
    print(f"  Host: {mm.host}")
    print(f"  Port: {mm.port}")
    if cuda_list:
        print(f"  CUDA: {','.join(cuda_list)}")

    # Launch
    try:
        mm.launch(
            profile_name=profile if profile and not model else None,
            model=model,
            extra_params=extra_params,
            dflash2=dflash2 or bool(getattr(p, "dflash2", False)),
            task=task,
            cuda_devices=cuda_list,
        )
    except (ValueError, FileNotFoundError, BusyError) as e:
        typer.secho(f"Refusing to launch: {e}", fg="red", err=True)
        raise typer.Exit(1)


@app.command()
def switch(
    profile: Optional[str] = typer.Argument(None, help="Profile name to switch to"),
    task: Optional[str] = typer.Option(None, "--task", help="Task lane on the profile"),
    slot: str = SLOT_OPTION,
):
    """Stop the running serve (fully: process reaped, port freed), then launch the target.

    One atomic operation — validates the target BEFORE touching the running
    server, so a bad profile/task never leaves the port down, and can never
    end up with two models loading on the same slot.
    """
    mm = get_slot(slot)
    try:
        stopped, proc = mm.switch(profile_name=profile, task=task)
    except (ValueError, BusyError, FileNotFoundError) as e:
        typer.secho(f"Switch failed: {e}", fg="red", err=True)
        raise typer.Exit(1)
    if proc is None:
        print("Foreground switch: this process became the server.")
    else:
        print(f"Switched ({'stopped previous serve' if stopped else 'nothing was running'}) — PID {proc.pid}")


@app.command()
def stop(
    force: bool = typer.Option(False, "--force", "-f", help="Force kill (SIGKILL)"),
    slot: str = SLOT_OPTION,
):
    """Stop the running llama serve instance."""
    mm = get_slot(slot)
    mm.stop(force=force)


@app.command()
def status():
    """Check status of the running models."""
    for m in get_mm().slots():
        s = m.status()
        if s["running"]:
            healthy = "✓ healthy" if s["healthy"] else "✗ not responding"
            print(f"{s['slot']}: {s['profile']} on GPU {','.join(s['gpus']) or '?'} "
                  f"PID={s['pid']}, port={s['port']} — {healthy}")
            print(f"  Log: {m.log_file}")
        else:
            print(f"{s['slot']}: not running")
        if s["failure"]:
            f = s["failure"]
            print(f"  {f['profile']} {'crashed' if f['phase'] == 'running' else 'failed to load'}: {f['reason']}")


@app.command()
def create(
    name: str = typer.Argument(..., help="Profile name"),
    model: str = typer.Option(..., "--model", "-m", help="HuggingFace repo or local model path"),
    description: str = typer.Option("", "--description", "-d", help="Description"),
    cuda: str = typer.Option(None, "--cuda", "-g", help="CUDA devices e.g. '0' or '0,1'"),
    temp: float = typer.Option(1.0, "--temp", help="Temperature (default: 1.0)"),
    top_p: float = typer.Option(0.95, "--top-p", help="Top-p (default: 0.95)"),
    top_k: int = typer.Option(20, "--top-k", help="Top-k (default: 20)"),
    repeat_penalty: float = typer.Option(1.1, "--repeat-penalty", help="Repeat penalty (default: 1.1)"),
    flash_attn: bool = typer.Option(True, "--flash-attn/--no-flash-attn", help="Use flash attention"),
    gpu_layers: str = typer.Option(None, "--n-gpu-layers", help="GPU layers"),
    tensor_split: str = typer.Option(None, "--tensor-split", help="Tensor split"),
    ctx_size: int = typer.Option(None, "--ctx-size", "-c", help="Context size"),
):
    """Create a new model profile."""
    mm = get_mm()

    if model.startswith("hf:") or "/" in model:
        model_clean = model.replace("hf:", "")
    else:
        model_clean = model

    cuda_list = [c.strip() for c in cuda.split(",")] if cuda else None

    params: dict = {
        "--temp": temp,
        "--top-p": top_p,
        "--top-k": top_k,
        "--repeat-penalty": repeat_penalty,
    }
    if flash_attn:
        params["--flash-attn"] = "on"
    if gpu_layers:
        params["--n-gpu-layers"] = gpu_layers
    if tensor_split:
        params["--tensor-split"] = tensor_split
    if ctx_size:
        params["--ctx-size"] = ctx_size

    p = ModelProfile(
        name=name,
        model=model_clean,
        cuda_devices=cuda_list,
        description=description,
        params=params,
    )
    mm.save_profile(p)
    mm.generate_shell_script(name)
    print(f"\nCreated profile: {name}")
    print(f"  Model: {model_clean}")
    if cuda_list:
        print(f"  CUDA: {','.join(cuda_list)}")
    print(f"\nTo launch: model_manager serve {name}")
    print(f"Generated: run_{name}.sh")


@app.command()
def generate(
    profile: str = typer.Argument(..., help="Profile name to generate script from"),
    output: str = typer.Option(None, "--output", "-o", help="Output path (default: run_<profile>.sh)"),
):
    """Generate a bash script from a profile."""
    mm = get_mm()
    out = Path(output) if output else None
    mm.generate_shell_script(profile, out)


@app.command()
def download(
    model: str = typer.Argument(None, help="HuggingFace repo ref (org/repo[:file]) or a profile name to resolve."),
):
    """Download a model's GGUF file(s) to the HF cache for instant launch.

    When given a profile name, resolves its model ref.  Progress is shown as
    a percentage with byte counts.
    """
    mm = get_mm()
    if model is None:
        print("Usage: model_manager download <model-or-profile>")
        raise typer.Exit(1)

    # Resolve profile name → model ref if it's not a direct HF ref
    profiles = mm.list_profiles()
    if model in profiles:
        profile = mm.load_profile(model)
        model_ref = profile.model
        print(f"  Profile '{model}' → {model_ref}")
    else:
        model_ref = model

    # Check if already cached
    if mm.is_model_cached(model_ref):
        print("  Already cached — no download needed.")
        return

    print(f"  Downloading: {model_ref}")
    print(f"  Cache: {mm.cache_dir}")

    total_fmt = "—"
    last_pct = -1

    def progress_cb(downloaded: int, total: int, filename: str, file_num: int, total_files: int):
        nonlocal last_pct, total_fmt
        if total > 0 and total_fmt == "—":
            total_fmt = f"{total / 1_073_741_824:.1f} GB"
        if total > 0:
            pct = round(downloaded / total * 100, 1)
            if pct != last_pct:
                last_pct = pct
                bar_len = 30
                filled = int(bar_len * pct / 100) if total > 0 else 0
                bar = "█" * filled + "░" * (bar_len - filled)
                dl_gb = downloaded / 1_073_741_824
                print(f"\r  [{bar}] {pct:5.1f}%  {dl_gb:.1f}/{total_fmt}", end="", flush=True)

    try:
        paths = mm.download_model(model_ref, on_progress=progress_cb)
        print(f"\n  Downloaded: {len(paths)} file(s)")
        for p in paths:
            print(f"    {p}")
        print("  Done — model is cached and ready to launch.")
    except Exception as e:
        print(f"\n  Error: {e}")
        raise typer.Exit(1)


@app.command()
def profiles_dir():
    """Print the profiles directory path."""
    print(str(PROJECT_ROOT / "config" / "profiles"))


# -- Param listing (sub-app) -------------------------------------------------

@param_app.command("list")
def list_params(
    category: str = typer.Option(None, "--category", "-c", help="Filter by category"),
    search: str = typer.Option(None, "--search", "-s", help="Search by keyword"),
):
    """List all llama serve parameters."""
    if category:
        params = param_registry.in_category(category)
        print(f"Category: {category} ({len(params)} parameters)")
        print("-" * 80)
        for p in params:
            flags = ", ".join(p.long_flags + p.short_flags)
            val = f"<{p.arg_type}>" if p.arg_type else ""
            default = f" (default: {p.default})" if p.default else ""
            env = f" [env: {p.env_var}]" if p.env_var else ""
            print(f"  {flags:<45} {val:<20} {default}{env}")
    elif search:
        results = [p for p in param_registry.all if search.lower() in p.primary_name.lower() or search.lower() in " ".join(p.long_flags).lower()]
        print(f"Search '{search}': {len(results)} matches")
        for p in results:
            flags = ", ".join(p.long_flags + p.short_flags)
            print(f"  {p.primary_name:<25} {flags}")
    else:
        # List by category
        for cat in param_registry.categories:
            params = param_registry.in_category(cat)
            print(f"\n{cat} ({len(params)} params):")
            for p in params:
                flags = ", ".join(p.long_flags[:1] + p.short_flags[:1])
                val = f" <{p.arg_type}>" if p.arg_type else ""
                print(f"  {flags:<30}{val}")


@param_app.command("info")
def param_info(
    name: str = typer.Argument(..., help="Parameter name or flag (e.g. 'ctx-size' or '--ctx-size' or '-c')"),
):
    """Get detailed info about a specific parameter. Use '=' or positional.

    For flag-like names: use params info ctx-size  (without the --)
    or: params info --name=ctx-size
    """
    p = param_registry.lookup(name)
    if p is None:
        print(f"Unknown parameter: {name}")
        raise typer.Exit(1)
    print(f"Primary name: {p.primary_name}")
    print(f"Short flags:  {p.short_flags}")
    print(f"Long flags:   {p.long_flags}")
    print(f"Arg type:     {p.arg_type or 'None (boolean)'}")
    print(f"Takes value:  {p.takes_value}")
    print(f"Is boolean:   {p.is_boolean}")
    print(f"Description:  {p.description}")
    print(f"Default:      {p.default or 'None'}")
    print(f"Env var:      {p.env_var or 'None'}")
    print(f"Category:     {p.category}")


app.add_typer(param_app, name="params")


if __name__ == "__main__":
    app()

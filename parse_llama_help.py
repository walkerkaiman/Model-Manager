#!/usr/bin/env python3
"""
Parse `llama serve --help` output into structured parameter definitions.
Produces a JSON file that the Model Manager backend can consume.

Usage:
    python parse_llama_help.py [--llama-bin /path/to/llama] [--output params.json]
"""
import re
import sys
import json
import subprocess
import argparse
from pathlib import Path
from typing import Optional


def run_llama_serve_help(llama_bin: str = "llama") -> str:
    """Run `llama serve --help` and return the raw text."""
    result = subprocess.run(
        [llama_bin, "serve", "--help"],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode != 0:
        print(f"Error running '{llama_bin} serve --help': {result.stderr}", file=sys.stderr)
        sys.exit(1)
    return result.stdout


def preprocess_help(raw: str) -> str:
    """
    Join continuation lines. Each parameter definition starts on a line that
    begins with a flag (dashes). Description text that wraps onto the next line
    is indented to align with ~40 columns, so non-flag lines are continuations.
    """
    lines = raw.split('\n')
    result = []

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith('-----'):
            result.append(line)
            continue
        if not stripped:
            result.append(line)
            continue

        # A new parameter line starts with a flag token: "-x," "--name" or "--"
        is_flag_start = bool(re.match(r'^\s*-{1,2}\S', line))
        if is_flag_start:
            result.append(line)
        else:
            if result:
                # Join continuation line to previous line with a 2-space separator
                # so that parse_parameter_line can distinguish flags from description.
                result[-1] = result[-1].rstrip() + '  ' + stripped
            else:
                result.append(line)

    return '\n'.join(result)


def _classify_flag(flag: str) -> str:
    """Classify a flag string as 'long_neg', 'long', 'short_neg', or 'short'."""
    if flag.startswith('--no-'):
        return 'long_neg'
    elif flag.startswith('--'):
        return 'long'
    elif flag.startswith('-n') and len(flag) > 2:
        return 'short_neg'
    elif flag.startswith('-'):
        return 'short'
    return 'unknown'


def _is_enum_arg_type(arg_type: str) -> bool:
    """Check if arg_type is an enum-like type that implies boolean (true/false choice)."""
    if arg_type.startswith('[') and arg_type.endswith(']'):
        return '|' in arg_type  # e.g. [on|off|auto]
    if arg_type.startswith('{') and arg_type.endswith('}'):
        return True  # e.g. {none,linear,yarn}
    return False


def parse_flags_and_arg(flags_str: str) -> tuple[list, list, Optional[str], bool]:
    """
    Parse the flags portion of a parameter line.

    The format is: comma-separated flag aliases, with the arg type appended
    after the last flag. E.g. "-c,    --ctx-size N" means flags -c and --ctx-size
    both take an argument of type "N".

    Handles:
      "-c,    --ctx-size N"
      "--help, --usage"
      "-h,    --help, --usage"
      "-fa,   --flash-attn [on|off|auto]"
      "--perf, --no-perf"
      "--cache-type-k TYPE"
      "--cpu-strict <0|1>"
      "--rope-scaling {none,linear,yarn}"
      "--samplers SAMPLERS"
      "--override-kv KEY=TYPE:VALUE,..."
      "--tensor-split N0,N1,N2,..."
      "-mu,   --model-url MODEL_URL"
      "-mm,   --mmproj FILE"
      "--repack, -nr, --no-repack"
      "-ngl,  --gpu-layers, --n-gpu-layers N"
      "-n,    --predict, --n-predict N"
      "-dr,   --docker-repo [<repo>/]<model>[:quant]"
      "--lora-scaled FNAME:SCALE,..."

    Returns: (short_flags, long_flags, arg_type, is_boolean)
    """
    short_flags = []
    long_flags = []
    arg_type = None
    is_boolean = True

    flags_str = flags_str.strip()
    if not flags_str:
        return short_flags, long_flags, arg_type, is_boolean

    # Strategy: flags are at the start of the string, comma-separated.
    # After the last flag, the arg type (if any) follows as a single
    # whitespace-delimited token. The arg type may contain commas, braces,
    # brackets, etc. — it's everything after the last flag token.
    #
    # We find all dash-prefixed tokens in the string, but only consider
    # those that appear before the first non-flag, non-comma, non-space token.
    # Everything from that point onward (including in the "last flag" part)
    # is the flags section + arg type.
    #
    # Algorithm:
    # 1. Match flag tokens at the start, separated by commas
    # 2. After all flags, skip whitespace, then the arg type is the rest
    #
    # A flag token at the start: -?\w+ or --[\w-]+
    # They're separated by commas and optional whitespace

    # Find all flag tokens at the start of the string
    # Pattern: (flag)(, \s* flag)*
    flag_token = r'(-n?\w+|--[\w-]+)'
    # Match sequence: flag (, spaces flag)*
    seq_pattern = re.compile(
        r'^' + flag_token +  # first flag
        r'(?:\s*,\s*' + flag_token + r')*'  # more comma-separated flags
        r'\s*'  # optional trailing spaces after last flag
        r'(.+)?$'  # everything else (arg type) — but only if not a flag
    )
    
    # Actually, the issue is that the arg type might start with a dash-like token
    # (like draft-simple in spec-type). So we can't use (.+) greedily.
    # Let's use a different approach: match flags greedily, then the rest is arg type.
    
    # Match: flags (comma-separated dash tokens) then optionally arg type
    # The flags section: flag (, flag)*
    # After flags: the arg type is everything else (may contain commas, etc.)
    
    # Find the last flag position
    flag_matches = list(re.finditer(flag_token, flags_str))
    # Only keep flags that are part of the comma-separated prefix
    valid_flags = []
    pos = 0
    for m in flag_matches:
        # Check if this match starts after comma+spaces from previous
        if m.start() == pos or (m.start() > pos and flags_str[pos:m.start()].strip() == ''):
            valid_flags.append(m)
            pos = m.end()
            # Skip comma if present
            while pos < len(flags_str) and flags_str[pos] in ' \t':
                pos += 1
            if pos < len(flags_str) and flags_str[pos] == ',':
                pos += 1
                while pos < len(flags_str) and flags_str[pos] in ' \t':
                    pos += 1
        else:
            break
    
    if not valid_flags:
        return short_flags, long_flags, arg_type, is_boolean

    for m in valid_flags:
        flag = m.group()
        kind = _classify_flag(flag)
        if kind == 'long_neg':
            long_flags.append(flag)
        elif kind == 'long':
            long_flags.append(flag)
        elif kind == 'short_neg':
            short_flags.append(flag)
        elif kind == 'short':
            short_flags.append(flag)

    # Arg type is everything after the last valid flag + any trailing whitespace
    last_end = valid_flags[-1].end()
    # Skip any comma and whitespace after the last flag
    remainder = flags_str[last_end:].lstrip(' \t')
    # Also strip leading comma
    remainder = remainder.lstrip(',').lstrip(' \t')
    
    if remainder:
        arg_type = remainder.strip()
        if not arg_type:
            arg_type = None

    # Detect enum-like arg types. These take a *value* (e.g. 'on'/'off'/'auto'),
    # they are NOT bare boolean toggles — so mark takes_value=True and
    # is_boolean=False. (Previously enum args were misclassified as bare
    # booleans, which made to_command emit `--flash-attn` with no value and
    # the binary then swallowed the next flag as its argument.)
    if arg_type:
        if _is_enum_arg_type(arg_type):
            is_boolean = False
            # keep arg_type so to_command knows to emit `flag value`
        else:
            is_boolean = False

    return short_flags, long_flags, arg_type, is_boolean


def parse_parameter_line(line: str) -> Optional[dict]:
    """
    Parse a single parameter line into a structured dict.
    """
    line = line.rstrip()
    if not line.strip():
        return None

    stripped = line.strip()

    if stripped.startswith('-----'):
        return None

    # Split flags from description. Strategy:
    # Find the first 2+ space gap that separates a flags section from the
    # description. The flags section starts at position 0 with a dash-prefixed
    # token, and the description starts after the gap. We must skip gaps
    # between comma-separated flag tokens (which can have 2+ spaces for alignment).
    # After the correct split, the text before the gap contains flags (and
    # possibly an arg type), and the text after starts with the description.
    gaps = [(m.start(), m.end()) for m in re.finditer(r'  +', stripped)]

    flags_part = ''
    desc_part = ''

    for start, end in gaps:
        before = stripped[:start].strip()
        after = stripped[end:].strip()
        if not after:
            continue
        # Check if 'before' contains flag tokens (starts with - or --)
        has_flags = bool(re.match(r'^(--|-)[\w]', before))
        if not has_flags:
            continue
        # Check if 'after' starts with a flag-like token (should skip that gap)
        starts_with_flag = bool(re.match(r'^(-n?\w+|--\w)', after))
        if not starts_with_flag and after:
            flags_part = before
            desc_part = after
            break

    # Fallback: if no 2+ space gap worked, use flag token detection
    if not flags_part:
        flag_pattern = r'(?:-n?\w+|--[\w-]+)'
        flag_matches = list(re.finditer(flag_pattern, stripped))
        if flag_matches and flag_matches[0].start() == 0:
            last_end = flag_matches[-1].end()
            after_flags = stripped[last_end:].lstrip()
            # Try: arg_type + 2+ space gap + description
            gap_match = re.match(r'^(\S+)\s{2,}(.+)$', after_flags)
            if gap_match:
                flags_part = (stripped[:last_end] + ' ' + gap_match.group(1)).strip()
                desc_part = gap_match.group(2)
            else:
                # Try: 2+ space gap + description (no arg type)
                desc_match = re.match(r'^\s{2,}(.+)$', after_flags)
                if desc_match:
                    flags_part = stripped[:last_end].strip()
                    desc_part = desc_match.group(1)
                else:
                    # No description — everything after last flag is arg type
                    flags_part = stripped[:last_end].strip()
                    desc_part = ''
        else:
            # No flags found — treat entire line as description
            flags_part = ''
            desc_part = stripped

    desc = desc_part.strip()

    short_flags, long_flags, arg_type, is_boolean = parse_flags_and_arg(flags_part)

    # Extract default value from description
    default_match = re.search(r'\(default:\s*([^)]+)\)', desc)
    default_value = default_match.group(1).strip() if default_match else None

    # Extract env var
    env_match = re.search(r'\(env:\s*(\w+)\)', desc)
    env_var = env_match.group(1) if env_match else None

    # Determine primary name
    if long_flags:
        # Prefer the first non-negated long flag, if any
        non_neg = [f for f in long_flags if not f.startswith('--no-')]
        if non_neg:
            primary_name = non_neg[0].lstrip('-')
        else:
            # Only negated flags — keep the full name
            primary_name = long_flags[0].lstrip('-')
    elif short_flags:
        primary_name = short_flags[0].lstrip('-')
    else:
        primary_name = ''

    takes_value = arg_type is not None and not is_boolean

    return {
        'primary_name': primary_name,
        'short_flags': short_flags,
        'long_flags': long_flags,
        'arg_type': arg_type,
        'is_boolean': is_boolean,
        'takes_value': takes_value,
        'description': desc,
        'default': default_value,
        'env_var': env_var,
    }


def categorize_parameter(param: dict) -> str:
    """Categorize a parameter based on its name and description."""
    name = param['primary_name'] or ''
    desc = param['description'].lower()

    # Check exact name matches first
    categories = {
        'model_loading': [
            'model', 'model-url', 'hf-repo', 'hf-file', 'hf-token', 'docker-repo',
            'override-kv', 'override-tensor', 'check-tensors', 'no-host',
            'lora', 'lora-scaled', 'lora-init-without-apply',
            'control-vector', 'control-vector-layer-range',
            'mmproj', 'mmproj-url', 'mmproj-auto', 'mmproj-offload',
            'image-min-tokens', 'image-max-tokens', 'mtmd-batch-max-tokens',
            'model-vocoder', 'tts-use-guide-tokens',
        ],
        'context': [
            'ctx-size', 'keep', 'swa-full', 'repack', 'yarn', 'rope',
            'ctx-checkpoints', 'checkpoint-min-step', 'cache-ram',
            'cache-type-k', 'cache-type-v', 'defrag-thold',
        ],
        'sampling': [
            'temp', 'temperature', 'top-k', 'top-p', 'min-p', 'top-nsigma',
            'top-n-sigma', 'xtc', 'typical', 'typical-p',
            'repeat-last-n', 'repeat-penalty',
            'presence-penalty', 'frequency-penalty',
            'dry-multiplier', 'dry-base', 'dry-allowed-length',
            'dry-penalty-last-n', 'dry-sequence-breaker',
            'adaptive-target', 'adaptive-decay',
            'dynatemp-range', 'dynatemp-exp',
            'mirostat', 'mirostat-lr', 'mirostat-ent',
            'seed', 'logit-bias',
            'samplers', 'sampler-seq', 'sampling-seq',
            'ignore-eos', 'escape', 'backend-sampling',
            'logit-bias', 'grammar', 'grammar-file',
            'json-schema', 'json-schema-file',
        ],
        'speculative': [
            'spec-type', 'spec-draft', 'spec-ngram',
            'draft', 'draft-min', 'draft-n', 'draft-max',
            'lookup-cache-static', 'lookup-cache-dynamic',
            'spec-ngram-size-n', 'spec-ngram-size-m', 'spec-ngram-min-hits',
        ],
        'server': [
            'host', 'port', 'reuse-port', 'timeout', 'sse-ping-interval',
            'threads-http', 'cache-prompt', 'cache-reuse', 'api-key',
            'api-key-file', 'api-prefix',
            'ssl-key-file', 'ssl-cert-file',
            'media-path', 'path', 'metrics', 'props', 'slots', 'slot-save-path',
        ],
        'ui': [
            'ui', 'webui', 'ui-config', 'ui-mcp-proxy', 'webui-mcp-proxy',
            'agent', 'tools', 'jinja', 'chat-template', 'chat-template-kwargs',
            'skip-chat-parsing', 'prefill-assistant',
            'slot-prompt-similarity',
            'embd-normalize', 'pooling', 'embedding', 'embeddings',
            'rerank', 'reranking',
        ],
        'gpu_accel': [
            'gpu-layers', 'n-gpu-layers', 'tensor-split', 'split-mode',
            'main-gpu', 'fit', 'fit-target', 'fit-ctx',
            'device', 'numa', 'cpu-moe', 'n-cpu-moe',
            'op-offload',
        ],
        'cpu_threads': [
            'threads', 'threads-batch', 'cpu-mask', 'cpu-range', 'cpu-strict',
            'prio', 'poll', 'cpu-mask-batch', 'cpu-range-batch', 'cpu-strict-batch',
            'prio-batch', 'poll-batch',
        ],
        'logging': [
            'log-disable', 'log-file', 'log-colors', 'verbose', 'verbosity',
            'log-prefix', 'log-timestamps', 'log-prompts-dir',
        ],
        'reasoning': [
            'reasoning', 'reasoning-format', 'reasoning-budget',
            'reasoning-budget-message', 'reasoning-preserve',
        ],
        'router': [
            'models-dir', 'models-preset', 'models-max', 'models-autoload',
        ],
        'defaults_presets': [
            'embd-gemma-default', 'fim-qwen', 'gpt-oss', 'vision-gemma',
            'spec-default',
        ],
        'network': [
            'offline', 'cache-list', 'completion-bash',
        ],
    }

    for cat, keywords in categories.items():
        if any(kw in name for kw in keywords):
            return cat
        if any(kw in desc for kw in keywords):
            return cat

    return 'misc'


def main():
    parser = argparse.ArgumentParser(description='Parse llama serve --help into structured parameters')
    parser.add_argument('--llama-bin', default='/home/linuxbrew/.linuxbrew/bin/llama',
                        help='Path to the llama binary (default: %(default)s)')
    parser.add_argument('--output', default=None,
                        help='Output JSON file path (default: llama_serve_params.json next to this script)')
    parser.add_argument('--stdout', action='store_true',
                        help='Print JSON to stdout instead of file')
    args = parser.parse_args()

    if args.output is None:
        args.output = str(Path(__file__).resolve().parent / "llama_serve_params.json")

    raw_help = run_llama_serve_help(args.llama_bin)
    processed = preprocess_help(raw_help)

    params = []
    for line in processed.split('\n'):
        p = parse_parameter_line(line)
        if p:
            p['category'] = categorize_parameter(p)
            params.append(p)

    output = {
        'llama_bin': args.llama_bin,
        'total_params': len(params),
        'categories': sorted(set(p['category'] for p in params)),
        'parameters': params,
    }

    # Print category summary
    print("Parameter categories:")
    for cat in sorted(set(p['category'] for p in params)):
        count = sum(1 for p in params if p['category'] == cat)
        print(f"  {cat}: {count} params")

    if args.stdout:
        print(json.dumps(output, indent=2))
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nWritten to {out_path}")

    print(f"Total parameters: {len(params)}")


if __name__ == '__main__':
    main()

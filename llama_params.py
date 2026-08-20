"""Structured parameter registry for llama.cpp serve.

Auto-generated from llama_serve_params.json by parse_llama_help.py.
Provides a typed dataclass hierarchy for all 255 llama serve parameters
with O(1) lookup by short flag, long flag, and primary name.

Usage:
    from llama_params import param_registry

    # Look up by short flag
    param = param_registry.by_short("-c")  # returns ParamDef or None

    # Look up by long flag
    param = param_registry.by_long("--ctx-size")

    # Look up by primary name
    param = param_registry.by_name("ctx-size")

    # Iterate all params in a category
    for p in param_registry.in_category("sampling"):
        ...

    # Check if a flag is valid
    param_registry.has_long("--temp")  # True

    # Convert a dict of {flag: value} to CLI arg list
    param_registry.to_args({"--temp": 1.0, "--top-p": 0.95, "--flash-attn": "on"})
    # => ["--temp", "1.0", "--top-p", "0.95", "--flash-attn", "on"]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ParamDef:
    """Definition of a single llama.cpp serve parameter."""
    primary_name: str
    short_flags: tuple[str, ...]
    long_flags: tuple[str, ...]
    arg_type: Optional[str]
    is_boolean: bool
    takes_value: bool
    description: str
    default: Optional[str]
    env_var: Optional[str]
    category: str

    @property
    def primary_long_flag(self) -> str:
        """The canonical long flag for this parameter."""
        return self.long_flags[0] if self.long_flags else (
            f"-{self.short_flags[0]}" if self.short_flags else self.primary_name
        )


class ParamRegistry:
    """Registry of all llama.cpp serve parameters with indexed lookup."""

    def __init__(self, params: list[ParamDef]):
        self._params = params
        self._by_long: dict[str, ParamDef] = {}
        self._by_short: dict[str, ParamDef] = {}
        self._by_name: dict[str, ParamDef] = {}
        self._by_category: dict[str, list[ParamDef]] = {}

        for p in params:
            # Index by long flags (including negative variants like --no-mmap)
            for lf in p.long_flags:
                self._by_long[lf] = p
            # Index by short flags
            for sf in p.short_flags:
                self._by_short[sf] = p
            # Index by primary name
            self._by_name[p.primary_name] = p
            # Group by category
            self._by_category.setdefault(p.category, []).append(p)

    # -- Lookup methods -------------------------------------------------------

    def by_long(self, flag: str) -> Optional[ParamDef]:
        """Look up by long flag (e.g. '--ctx-size' or '--no-mmap')."""
        return self._by_long.get(flag)

    def by_short(self, flag: str) -> Optional[ParamDef]:
        """Look up by short flag (e.g. '-c' or '-ts')."""
        return self._by_short.get(flag)

    def by_name(self, name: str) -> Optional[ParamDef]:
        """Look up by primary name (e.g. 'ctx-size')."""
        return self._by_name.get(name)

    def lookup(self, flag: str) -> Optional[ParamDef]:
        """Look up by any flag or name."""
        return self._by_long.get(flag) or self._by_short.get(flag) or self._by_name.get(flag)

    def has_long(self, flag: str) -> bool:
        """Check if a long flag exists."""
        return flag in self._by_long

    def has_short(self, flag: str) -> bool:
        """Check if a short flag exists."""
        return flag in self._by_short

    def has_flag(self, flag: str) -> bool:
        """Check if any flag (long or short) or name exists."""
        return self.lookup(flag) is not None

    def in_category(self, category: str) -> list[ParamDef]:
        """Get all parameters in a category."""
        return list(self._by_category.get(category, []))

    @property
    def categories(self) -> list[str]:
        """All category names."""
        return list(self._by_category.keys())

    @property
    def all(self) -> list[ParamDef]:
        """All parameter definitions."""
        return list(self._params)

    @property
    def total(self) -> int:
        """Total number of parameters."""
        return len(self._params)

    # -- Argument building ----------------------------------------------------

    def to_args(self, params: dict[str, object]) -> list[str]:
        """Convert a dict of {flag: value} to a CLI argument list.

        For boolean flags (is_boolean=True), pass True/False or "on"/"off".
        For value flags, pass the value directly.

        Args:
            params: Dict mapping flag names (long or short) to values.

        Returns:
            List of CLI argument strings, e.g. ["--temp", "1.0", "--flash-attn", "on"]

        Raises:
            ValueError: If an unknown flag is provided.
        """
        args: list[str] = []
        for flag, value in params.items():
            param = self.lookup(flag)
            if param is None:
                raise ValueError(f"Unknown parameter: {flag}")

            if param.is_boolean:
                # Normalize boolean values to "true"/"false"
                if isinstance(value, bool):
                    val = "true" if value else "false"
                elif isinstance(value, str):
                    val = value  # pass as-is (e.g., "on", "off", "auto")
                else:
                    val = str(value)
                args.extend([flag, val])
            elif param.takes_value:
                if value is None:
                    continue  # skip None values
                args.extend([flag, str(value)])
            else:
                # Shouldn't happen — is_boolean should be True if not takes_value
                if value:
                    args.append(flag)

        return args


# -- Module-level singleton ---------------------------------------------------

def _load_registry() -> ParamRegistry:
    """Load the parameter registry from the bundled JSON file."""
    json_path = Path(__file__).parent / "llama_serve_params.json"
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    params: list[ParamDef] = []
    for entry in data["parameters"]:
        params.append(ParamDef(
            primary_name=entry["primary_name"],
            short_flags=tuple(entry["short_flags"]),
            long_flags=tuple(entry["long_flags"]),
            arg_type=entry["arg_type"],
            is_boolean=entry["is_boolean"],
            takes_value=entry["takes_value"],
            description=entry["description"],
            default=entry["default"],
            env_var=entry["env_var"],
            category=entry["category"],
        ))

    return ParamRegistry(params)


param_registry = _load_registry()

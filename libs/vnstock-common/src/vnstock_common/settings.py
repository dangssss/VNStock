"""Runtime settings: configs/env/base.yaml <- configs/env/<VNSTOCK_ENV>.yaml <- env vars.

Env var override uses a double underscore as the path separator, prefixed with ``VNSTOCK__``:
``VNSTOCK__KAFKA__BOOTSTRAP=127.0.0.1:9094`` overrides ``kafka.bootstrap``.
Secrets never live in YAML — read them from the environment (``.env``) at the call site.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "VNSTOCK__"


def repo_root() -> Path:
    """Directory holding ``configs/`` and ``contracts/`` (overridable for containers)."""
    if root := os.getenv("VNSTOCK_HOME"):
        return Path(root)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "contracts").is_dir() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _coerce(raw: str) -> Any:
    """Parse env values as YAML scalars so ``"3"`` -> 3 and ``"true"`` -> True."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    environ = os.environ if environ is None else environ
    out: dict[str, Any] = {}
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = [p.lower() for p in key[len(ENV_PREFIX) :].split("__") if p]
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
        if path:
            node[path[-1]] = _coerce(raw)
    return out


def load_settings(env: str | None = None, root: Path | None = None, environ: dict[str, str] | None = None) -> dict:
    root = root or repo_root()
    env = env or (environ or os.environ).get("VNSTOCK_ENV", "dev")
    env_dir = root / "configs" / "env"
    settings: dict[str, Any] = {}
    for name in ("base", env):
        path = env_dir / f"{name}.yaml"
        if path.exists():
            settings = deep_merge(settings, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        elif name != "base":
            raise FileNotFoundError(f"Unknown VNSTOCK_ENV '{env}': {path} not found")
    settings = deep_merge(settings, env_overrides(environ))
    settings["env"] = env
    return settings

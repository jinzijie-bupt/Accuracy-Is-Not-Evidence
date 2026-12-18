"""Command-line helpers shared by ``scripts/``: YAML configs as argument defaults, and run provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform


def load_config(path: str) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a mapping")
    return cfg


def parse_with_config(ap: argparse.ArgumentParser, argv=None, section: str = "train"):
    """Parse ``argv``; values under ``section`` of ``--config <yaml>`` become defaults (the command line wins).
    The top-level ``base`` of the config is the default ``--model``. Unknown config keys are an error."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)
    if "--config" not in {a.option_strings[0] for a in ap._actions if a.option_strings}:
        ap.add_argument("--config", default=None, help="YAML file of configs/ (its values are defaults)")
    if known.config:
        cfg = load_config(known.config)
        values = {str(k).replace("-", "_"): v for k, v in (cfg.get(section) or {}).items()}
        dests = {a.dest for a in ap._actions}
        unknown = sorted(set(values) - dests)
        if unknown:
            ap.error(f"{known.config}: unknown {section} keys {unknown}")
        if cfg.get("base") and "model" in dests and "model" not in values:
            values["model"] = cfg["base"]
        ap.set_defaults(**values)
    return ap.parse_args(argv)


def require(ap: argparse.ArgumentParser, args, *names):
    missing = [n for n in names if getattr(args, n.replace("-", "_"), None) in (None, "")]
    if missing:
        ap.error("missing " + ", ".join("--" + n.replace("_", "-") for n in missing))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    try:
        from importlib.metadata import version
    except Exception:  # pragma: no cover
        version = None
    for pkg in ("torch", "transformers", "peft", "qwen-vl-utils", "accelerate", "decord", "torchvision"):
        try:
            out[pkg] = version(pkg) if version else None
        except Exception:
            out[pkg] = None
    return out


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, default=str)

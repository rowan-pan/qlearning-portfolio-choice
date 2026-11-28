"""Load and validate config.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _null_paths(node, prefix: str = "") -> list[str]:
    if node is None:
        return [prefix]
    if isinstance(node, dict):
        out = []
        for k, v in node.items():
            out += _null_paths(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(node, list):
        out = []
        for i, v in enumerate(node):
            out += _null_paths(v, f"{prefix}[{i}]")
        return out
    return []


REQUIRED_SECTIONS = ("data", "calibration", "investor", "actions", "agent",
                     "convergence", "evaluation", "seeds", "experiments", "output")


def validate_config(cfg: dict, require_complete: bool = True) -> None:
    """Raise ValueError on missing sections, open (null) decisions, or seed overlap."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"config missing sections: {missing}")

    eval_seed = cfg["seeds"].get("eval_master")
    if eval_seed is not None and eval_seed in cfg["seeds"]["train"]:
        raise ValueError("seeds.eval_master must not be one of seeds.train")

    if cfg["agent"].get("variance_ddof") != 1:
        raise ValueError("agent.variance_ddof must be 1 (unbiased reward)")

    if require_complete:
        nulls = _null_paths(cfg)
        if nulls:
            raise ValueError("open team decisions (null in config.yaml): " + ", ".join(nulls))

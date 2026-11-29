import copy
from pathlib import Path

import pytest

from qlport.config import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_config_loads_and_structure_valid():
    cfg = load_config(ROOT / "config.yaml")
    validate_config(cfg, require_complete=False)
    assert cfg["data"]["tickers"] == ["SPY", "EFA", "EEM", "IEF", "LQD", "TIP", "GLD", "VNQ", "DBC"]
    assert cfg["agent"]["discount"] == 0.0


def test_committed_config_is_complete():
    validate_config(load_config(ROOT / "config.yaml"), require_complete=True)


def test_open_decisions_block_full_run():
    cfg = copy.deepcopy(load_config(ROOT / "config.yaml"))
    cfg["agent"]["K"] = None
    with pytest.raises(ValueError, match="open team decisions"):
        validate_config(cfg, require_complete=True)


def test_eval_seed_must_differ_from_train():
    cfg = copy.deepcopy(load_config(ROOT / "config.yaml"))
    cfg["seeds"]["eval_master"] = 3
    with pytest.raises(ValueError, match="eval_master"):
        validate_config(cfg, require_complete=False)


def test_ddof_must_be_one():
    cfg = copy.deepcopy(load_config(ROOT / "config.yaml"))
    cfg["agent"]["variance_ddof"] = 0
    with pytest.raises(ValueError, match="ddof"):
        validate_config(cfg, require_complete=False)

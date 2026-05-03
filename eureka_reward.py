from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Callable


RewardFn = Callable[[dict], tuple[float, dict[str, float]]]


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load reward module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reward_function(path: str | Path = "reward_functions/current_reward.py") -> RewardFn:
    """Load a Eureka-style reward function from a Python file."""
    reward_path = Path(path)
    module = _load_module(reward_path)
    reward_fn = getattr(module, "compute_reward", None)
    if not callable(reward_fn):
        raise AttributeError(f"{reward_path} must define callable compute_reward(ctx)")
    return reward_fn


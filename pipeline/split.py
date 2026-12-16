"""CV Split Gatekeeper (`pipeline/split.py`) — qwen4-architect."""
from __future__ import annotations
import numpy as np
ACTIVE_SPLIT_OPS: tuple[str, ...] = ('kfold_5_stratified',)
def assign_validation_folds(y: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0.0, 1e-9, size=len(y))
    order = np.argsort(y + noise, kind="mergesort")
    folds = np.empty(len(y), dtype=np.int32)
    folds[order] = np.arange(len(y), dtype=np.int32) % max(2, int(n_folds))
    return folds

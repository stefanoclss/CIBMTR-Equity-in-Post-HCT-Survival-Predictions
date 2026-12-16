"""Training-Fold Augmentation (`pipeline/augmentation.py`) — qwen4-architect."""
from __future__ import annotations
import numpy as np
import pandas as pd
ACTIVE_AUGMENTATION_OPS: tuple[str, ...] = ('identity_augmentation',)
def run_augmentation_stage(
    df_tr: pd.DataFrame, y_tr: np.ndarray, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    if "gaussian_feature_jitter" not in ACTIVE_AUGMENTATION_OPS or len(df_tr) < 16:
        return df_tr, y_tr
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df_tr), size=max(4, len(df_tr) // 4), replace=False)
    ex = df_tr.iloc[idx].copy()
    for c in ex.columns: ex[c] = ex[c] + rng.normal(0.0, 0.02, size=len(idx))
    return pd.concat([df_tr, ex], ignore_index=True), np.concatenate([y_tr, y_tr[idx]])

"""Prediction Calibration (`pipeline/postprocess.py`) — qwen4-architect."""
from __future__ import annotations
import numpy as np
ACTIVE_POSTPROCESS_OPS: tuple[str, ...] = ('s1_lgbm', 's1_catboost', 's1_xgb', 's1_ridge_logit', 's1_mlp', 's1_weight:ipcw_km')
def run_postprocess_stage(preds: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    ops, out = ACTIVE_POSTPROCESS_OPS, preds.astype(np.float64, copy=True)
    if "isotonic_pav_calibration" in ops and len(out) >= 16 and len(y_tr) == len(out):
        o, vals, wts = np.argsort(out, kind="mergesort"), [], []
        for yi in y_tr[o]:
            vals.append(float(yi))
            wts.append(1)
            while len(vals) >= 2 and vals[-2] > vals[-1]:
                ws = wts[-2] + wts[-1]
                vals[-2], wts[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / float(ws), ws
                vals.pop()
                wts.pop()
        q = np.linspace(0.0, 1.0, 17)
        yk = np.maximum.accumulate(np.quantile(np.repeat(np.asarray(vals), wts), q))
        out = 0.65 * out + 0.35 * np.interp(out, np.quantile(out[o], q), yk)
    if "rank_calibration_blend" in ops and len(out) >= 4:
        rk = np.argsort(np.argsort(out, kind="mergesort"), kind="mergesort")
        p = np.clip((rk + 0.5) / float(len(out)), 1e-4, 1.0 - 1e-4)
        mu, sd = float(np.mean(out)), max(float(np.std(out)), 1e-5)
        out = mu + sd * (0.60 * ((out - mu) / sd) + 0.40 * (0.6266 * np.log(p / (1.0 - p))))
    if "tail_shrinkage" in ops and len(y_tr) > 0: out = 0.94 * out + 0.06 * float(np.mean(y_tr))
    if "clip_training_bounds" in ops and len(y_tr) > 0:
        out = np.clip(out, float(np.min(y_tr)), float(np.max(y_tr)))
    return out

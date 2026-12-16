"""Target Formulation (`pipeline/objective.py`) — qwen4-architect."""
from __future__ import annotations
import numpy as np
ACTIVE_OBJECTIVE_OPS: tuple[str, ...] = ('standard_task_loss',)
def _surv_curve(times: np.ndarray, events: np.ndarray, *, hazard: bool) -> np.ndarray:
    acc, mp = (0.0 if hazard else 1.0), {}
    for tv in np.unique(times[events > 0.5]):
        ar, dc = float(np.sum(times >= tv)), float(np.sum((times == tv) & (events > 0.5)))
        if ar > 0.0: acc = (acc + dc / ar) if hazard else (acc * (1.0 - dc / ar))
        mp[float(tv)] = acc
    st, sv = np.asarray(list(mp), dtype=np.float64), np.asarray(list(mp.values()), dtype=np.float64)
    out = np.empty(len(times), dtype=np.float64)
    for i, (ti, ei) in enumerate(zip(times, events)):
        ix = int(np.searchsorted(st, ti, side="right")) - 1
        v = float(sv[ix]) if ix >= 0 and len(sv) > 0 else (0.0 if hazard else 1.0)
        out[i] = (-v if ei > 0.5 else -v - 0.20) if hazard else (v if ei > 0.5 else v - 0.10)
    return out
def configure_objective_stage(
    y_tr: np.ndarray, event_tr: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    ops, ev = ACTIVE_OBJECTIVE_OPS, event_tr
    w, yt = np.ones(len(y_tr), dtype=np.float64), y_tr.astype(np.float64, copy=True)
    if ev is not None and "nelson_aalen_hazard_target" in ops:
        yt = _surv_curve(y_tr, ev, hazard=True)
    elif ev is not None and ("kaplan_meier_target" in ops or "cox_aft_target" in ops):
        yt = _surv_curve(y_tr, ev, hazard=False)
    elif "log1p_skewed_target" in ops:
        nl, sl = -np.log1p(np.maximum(y_tr, 0.0)), np.sign(y_tr) * np.log1p(np.abs(y_tr))
        yt = np.where(ev > 0.5, nl, nl - 0.38) if ev is not None else sl
    elif "quantile_rank_target" in ops and len(y_tr) >= 4:
        ori = -y_tr if ev is not None else y_tr
        rk = (np.argsort(np.argsort(ori, kind="mergesort")) + 0.5) / float(len(y_tr))
        p = np.clip(rk, 1e-4, 1.0 - 1e-4)
        rg = 0.6266 * np.log(p / (1.0 - p))
        yt = np.where(ev > 0.5, rg, rg - 0.65) if ev is not None else rg
    if "huber_robust_objective" in ops and len(yt) > 4:
        dev = np.abs(yt - float(np.median(yt)))
        w = 1.0 / np.maximum(1.0, dev / (2.0 * max(float(np.percentile(dev, 75)), 1e-4)))
    elif "balanced_class_weights" in ops and len(yt) > 4:
        pr = float(np.clip(np.mean(yt > 0.5), 0.02, 0.98))
        w = np.where(yt > 0.5, 0.5 / pr, 0.5 / (1.0 - pr))
    return yt, w

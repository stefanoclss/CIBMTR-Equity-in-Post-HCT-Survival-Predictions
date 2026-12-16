"""Stage 4 · Multi-Family Production Ensemble (`pipeline/models.py`)."""
from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
optuna.logging.set_verbosity(optuna.logging.WARNING)
ACTIVE_MODEL_OPS: tuple[str, ...] = ('two_stage_counterfactual_gbdt', 'lgbm_optuna_tuned', 'catboost_tuned', 'xgb_optuna_tuned')
IS_BINARY_TASK: bool = "regression" == "binary_classification"
def _to_mat(df: pd.DataFrame, dt: Any = np.float64) -> np.ndarray:
    return df.apply(lambda s: s.cat.codes if hasattr(s, "cat") else s).to_numpy(dtype=dt)
def _lgb_base(seed: int, **extra: Any) -> dict[str, Any]:
    return {
        "objective": "binary" if IS_BINARY_TASK else "regression", "verbosity": -1,
        "metric": "binary_logloss" if IS_BINARY_TASK else "rmse", "feature_pre_filter": False,
        "n_jobs": 4, "seed": seed, "subsample_freq": 1, **extra,
    }
def _fit_ridge(xm: np.ndarray, y: np.ndarray, sw: np.ndarray, alpha: float = 1.0) -> dict[str, Any]:
    d = np.column_stack([xm, np.ones(len(xm), dtype=np.float64)])
    reg = alpha * np.eye(d.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-4
    xw = d * sw[:, None]
    w = np.linalg.lstsq(d.T @ xw + reg, xw.T @ y, rcond=None)[0]
    return {"backend": "ridge", "weights": w, "is_binary": IS_BINARY_TASK}
def _tune_lgbm(
    xf: pd.DataFrame, yf: np.ndarray, swf: np.ndarray, xv: pd.DataFrame,
    yv: np.ndarray, cats: list[str], seed: int,
) -> dict[str, Any]:
    dc, cf = {"feature_pre_filter": False, "verbosity": -1}, cats or "auto"
    dt = lgb.Dataset(xf, label=yf, weight=swf, categorical_feature=cf, params=dc,
                     free_raw_data=False)
    dv = lgb.Dataset(xv, label=yv, reference=dt, categorical_feature=cf, params=dc,
                     free_raw_data=False)
    def _obj(t: optuna.Trial) -> float:
        p = _lgb_base(
            seed, learning_rate=t.suggest_float("learning_rate", 0.02, 0.08, log=True),
            num_leaves=t.suggest_int("num_leaves", 15, 95),
            min_child_samples=t.suggest_int("min_child_samples", 5, max(10, min(80, len(xf) // 4))),
            subsample=t.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.50, 0.95),
            reg_alpha=t.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=t.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        )
        cb = [lgb.early_stopping(25, verbose=False)]
        n_rd = 400 if len(xf) >= 500 else 80
        b = lgb.train(p, dt, num_boost_round=n_rd, valid_sets=[dv], callbacks=cb)
        return float(np.sqrt(np.mean(np.square(yv - np.asarray(b.predict(xv), dtype=np.float64)))))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(_obj, n_trials=8 if len(xf) >= 500 else 3, timeout=15.0, show_progress_bar=False)
    return dict(st.best_params)
def _solve_quantile_cdf_blend(
    vp: dict[str, np.ndarray], yv: np.ndarray
) -> tuple[dict[str, float], dict[str, list[float]]]:
    if len(vp) <= 1: return {next(iter(vp), "lgbm"): 1.0}, {}
    qg, qk, keys, cdfs = np.linspace(0.0, 1.0, 21), {}, list(vp), []
    for k in keys:
        v = np.nan_to_num(vp[k])
        kn = np.quantile(v, qg)
        qk[k] = [float(x) for x in kn]
        cdfs.append(np.interp(v, kn, qg))
    yr = (np.argsort(np.argsort(yv, kind="mergesort")) + 0.5) / max(float(len(yv)), 1.0)
    m = np.column_stack(cdfs)
    raw = np.linalg.lstsq(m.T @ m + 1.5 * np.eye(len(keys)), m.T @ yr, rcond=None)[0]
    w = np.maximum(raw, 0.04)
    w = w / max(float(np.sum(w)), 1e-9)
    return {k: round(float(v), 6) for k, v in zip(keys, w)}, qk
def _fit_optional_two_stage(
    xf: pd.DataFrame, yf: np.ndarray, xv: pd.DataFrame, cf: Any, rounds: int, seed: int
) -> tuple[str, str, np.ndarray | None]:
    if "two_stage_counterfactual_gbdt" not in ACTIVE_MODEL_OPS or IS_BINARY_TASK:
        return "", "", None
    iy = (yf > float(np.median(yf))).astype(np.float64)
    if not (0.05 < float(np.mean(iy)) < 0.95): return "", "", None
    bt, mr = {"learning_rate": 0.04, "num_leaves": 31, "verbosity": -1}, min(rounds, 220)
    d1 = lgb.Dataset(xf, label=iy, categorical_feature=cf, params={"verbosity": -1})
    d2 = lgb.Dataset(xf, label=yf, categorical_feature=cf, params={"verbosity": -1})
    bi = lgb.train({**bt, "objective": "binary", "seed": seed + 7}, d1, num_boost_round=mr)
    p2 = {**bt, "objective": "regression_l1", "seed": seed + 13}
    br = lgb.train(p2, d2, num_boost_round=mr)
    vp = 0.45 * np.asarray(bi.predict(xv)) + 0.55 * np.asarray(br.predict(xv))
    return bi.model_to_string(), br.model_to_string(), vp
def fit_model_stage(
    df_tr: pd.DataFrame, y_tr: np.ndarray, sample_weight: np.ndarray | None = None,
    *, cat_cols: list[str] | None = None, seed: int = 42,
) -> dict[str, Any]:
    ops = ACTIVE_MODEL_OPS
    sw = sample_weight if sample_weight is not None else np.ones(len(y_tr), dtype=np.float64)
    if all(o.startswith("ridge_alpha_") for o in ops) or len(df_tr) < 20:
        a = 0.1 if "ridge_alpha_0.1" in ops else (15.0 if "ridge_alpha_15.0" in ops else 1.0)
        return _fit_ridge(df_tr.to_numpy(dtype=np.float64), y_tr, sw, alpha=a)
    wk, cats = df_tr.copy(), [c for c in (cat_cols or []) if c in df_tr.columns]
    for c in cats: wk[c] = wk[c].astype(np.int32).astype("category")
    perm, nv = np.random.default_rng(seed).permutation(len(wk)), max(8, int(0.15 * len(wk)))
    va, tr = perm[:nv], perm[nv:]
    xf, yf, swf, xv, yv = wk.iloc[tr], y_tr[tr], sw[tr], wk.iloc[va], y_tr[va]
    tuned = _tune_lgbm(xf, yf, swf, xv, yv, cats, seed) if any("optuna" in o for o in ops) else {}
    bp = _lgb_base(
        seed, learning_rate=0.035, num_leaves=31, min_child_samples=max(4, min(25, len(xf) // 6)),
        subsample=0.80, colsample_bytree=0.65, reg_lambda=1.0,
    ) | tuned
    dc, cf = {"feature_pre_filter": False, "verbosity": -1}, cats or "auto"
    rds = 600 if len(xf) >= 500 else 120
    dt = lgb.Dataset(xf, label=yf, weight=swf, categorical_feature=cf, params=dc)
    dv = lgb.Dataset(xv, label=yv, reference=dt, categorical_feature=cf, params=dc)
    cb = [lgb.early_stopping(35, verbose=False)]
    bst = lgb.train(bp, dt, num_boost_round=rds, valid_sets=[dv], callbacks=cb)
    gains = [round(float(v), 4) for v in bst.feature_importance("gain")]
    imp = dict(sorted(zip(wk.columns.astype(str), gains), key=lambda kv: kv[1], reverse=True)[:15])
    vp: dict[str, np.ndarray] = {"lgbm": np.asarray(bst.predict(xv), dtype=np.float64)}
    xj, cj, rw = "", "", []
    if any("xgb" in o for o in ops):
        import xgboost as xgb
        xp = {
            "objective": "binary:logistic" if IS_BINARY_TASK else "reg:squarederror",
            "tree_method": "hist", "max_depth": 6, "learning_rate": 0.04,
            "subsample": 0.8, "colsample_bytree": 0.7, "seed": seed, "verbosity": 0,
        }
        dm_t = xgb.DMatrix(_to_mat(xf, np.float32), label=yf, weight=swf)
        dm_v = xgb.DMatrix(_to_mat(xv, np.float32), label=yv)
        xb = xgb.train(xp, dm_t, num_boost_round=min(rds, 320), evals=[(dm_v, "val")],
                       early_stopping_rounds=25, verbose_eval=False)
        xj = xb.save_raw(raw_format="json").decode("utf-8")
        vp["xgb"] = np.asarray(xb.predict(dm_v), dtype=np.float64)
    if any("catboost" in o for o in ops):
        import catboost as cb_m
        kw = {"iterations": min(rds, 320), "depth": 6, "learning_rate": 0.045,
               "random_seed": seed, "verbose": False}
        cm = cb_m.CatBoostClassifier(**kw) if IS_BINARY_TASK else cb_m.CatBoostRegressor(**kw)
        xfm, xvm = _to_mat(xf), _to_mat(xv)
        cm.fit(xfm, yf, sample_weight=swf, eval_set=(xvm, yv),
               early_stopping_rounds=25, verbose=False)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "f.json"
            cm.save_model(str(cp), format="json")
            cj = cp.read_text(encoding="utf-8")
        co = cm.predict_proba(xvm)[:, 1] if IS_BINARY_TASK else cm.predict(xvm)
        vp["catboost"] = np.asarray(co, dtype=np.float64)
    ts_c, ts_r, ts_vp = _fit_optional_two_stage(xf, yf, xv, cf, rds, seed)
    if ts_vp is not None: vp["two_stage"] = ts_vp
    if "hybrid_ridge_boost_blend" in ops:
        rw = [float(v) for v in _fit_ridge(_to_mat(xf), yf, swf, alpha=5.0)["weights"]]
        xvm = _to_mat(xv)
        vp["ridge"] = np.column_stack([xvm, np.ones(len(xvm))]) @ np.asarray(rw)
    bw, qk = _solve_quantile_cdf_blend(vp, yv)
    return {
        "backend": "multi_ensemble" if len(vp) > 1 else "lightgbm", "ops": list(ops),
        "cat_cols": cats, "feature_names": [str(c) for c in wk.columns],
        "lgbm_model_str": bst.model_to_string(), "xgb_model_json": xj, "catboost_model_json": cj,
        "two_stage_cls_str": ts_c, "two_stage_reg_str": ts_r, "ridge_weights": rw,
        "blend_weights": bw, "quantile_knots": qk, "optuna_best_params": tuned,
        "feature_importances": imp, "is_binary": IS_BINARY_TASK,
    }
def predict_model_stage(df_eval: pd.DataFrame, model_state: dict[str, Any]) -> np.ndarray:
    ms, f64 = model_state, np.float64
    if ms.get("backend") in ("lightgbm", "multi_ensemble") and ms.get("lgbm_model_str"):
        wk, fn = df_eval.copy(), ms.get("feature_names", list(df_eval.columns))
        for c in fn:
            if c not in wk.columns: wk[c] = 0.0
        wk = wk[fn]
        for c in ms.get("cat_cols", []):
            if c in wk.columns: wk[c] = wk[c].astype(np.int32).astype("category")
        lb = lgb.Booster(model_str=str(ms["lgbm_model_str"]))
        pm: dict[str, np.ndarray] = {"lgbm": np.asarray(lb.predict(wk), dtype=f64)}
        nm = _to_mat(wk)
        if ms.get("xgb_model_json"):
            import xgboost as xgb
            xb = xgb.Booster()
            xb.load_model(bytearray(str(ms["xgb_model_json"]).encode("utf-8")))
            pm["xgb"] = np.asarray(xb.predict(xgb.DMatrix(nm.astype(np.float32))), dtype=f64)
        if ms.get("catboost_model_json"):
            import catboost as cb_m
            ib = bool(ms.get("is_binary"))
            cm = cb_m.CatBoostClassifier() if ib else cb_m.CatBoostRegressor()
            with tempfile.TemporaryDirectory() as td:
                cp = Path(td) / "f.json"
                cp.write_text(str(ms["catboost_model_json"]), encoding="utf-8")
                cm.load_model(str(cp), format="json")
            co = cm.predict_proba(nm)[:, 1] if ib else cm.predict(nm)
            pm["catboost"] = np.asarray(co, dtype=f64)
        if ms.get("two_stage_cls_str") and ms.get("two_stage_reg_str"):
            b1 = lgb.Booster(model_str=str(ms["two_stage_cls_str"]))
            b2 = lgb.Booster(model_str=str(ms["two_stage_reg_str"]))
            pm["two_stage"] = 0.45 * np.asarray(b1.predict(wk)) + 0.55 * np.asarray(b2.predict(wk))
        if ms.get("ridge_weights"):
            rw = np.asarray(ms["ridge_weights"], dtype=f64)
            des = np.column_stack([nm, np.ones(len(nm), dtype=f64)])
            if len(rw) == des.shape[1]: pm["ridge"] = des @ rw
        bw, kn = ms.get("blend_weights") or {"lgbm": 1.0}, ms.get("quantile_knots") or {}
        if len(pm) == 1 or not kn: preds = pm["lgbm"]
        else:
            qg, acc, tot = np.linspace(0.0, 1.0, 21), np.zeros(len(wk), dtype=f64), 0.0
            for k, v in pm.items():
                if (w := float(bw.get(k, 0.0))) > 0.0:
                    kv = kn.get(k)
                    mp = (
                        np.interp(np.nan_to_num(v), np.asarray(kv, dtype=f64), qg)
                        if kv and len(kv) == 21 else v
                    )
                    acc += w * mp
                    tot += w
            preds = acc / max(tot, 1e-9)
        return np.clip(preds, 0.0, 1.0) if ms.get("is_binary") else preds
    xe = df_eval.to_numpy(dtype=f64)
    des = np.column_stack([xe, np.ones(len(xe), dtype=f64)])
    raw = np.asarray(des @ np.asarray(ms["weights"], dtype=f64), dtype=f64)
    return np.clip(raw, 0.0, 1.0) if ms.get("is_binary") else raw

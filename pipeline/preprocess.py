"""Stage 1 · Fold-Safe Preprocessing (`pipeline/preprocess.py`)."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
ACTIVE_PREPROCESS_OPS: tuple[str, ...] = ('median_impute', 'oof_target_encoding', 'rare_category_grouping', 'missing_indicators', 'robust_zscore')
SCHEMA_CATEGORICAL_SAMPLE: list[str] = ['dri_score', 'psych_disturb', 'cyto_score', 'diabetes', 'tbi_status', 'arrhythmia', 'graft_type', 'vent_hist', 'renal_issue', 'pulm_severe', 'prim_disease_hct', 'cmv_status']
SCHEMA_NUMERIC_SAMPLE: list[str] = ['hla_match_c_high', 'hla_high_res_8', 'hla_low_res_6', 'hla_high_res_6', 'hla_high_res_10', 'hla_match_dqb1_high', 'hla_nmdp_6', 'hla_match_c_low', 'hla_match_drb1_low', 'hla_match_dqb1_low', 'year_hct', 'hla_match_a_high']
def fit_preprocess_stage(df_tr: pd.DataFrame, y_tr: np.ndarray | None = None) -> dict[str, Any]:
    ops, n_tr = ACTIVE_PREPROCESS_OPS, max(len(df_tr), 1)
    use_med = "median_impute" in ops
    cats, nums, na_cols = [], [], []
    cmaps, cfmaps, fills, iqr_b, rstats, oofte = {}, {}, {}, {}, {}, {}
    prior = float(np.mean(y_tr)) if y_tr is not None and len(y_tr) > 0 else 0.0
    for col in df_tr.columns:
        cn, ser = str(col), df_tr[col]
        if pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser):
            nums.append(cn)
            v = pd.to_numeric(ser, errors="coerce")
            if bool(v.isna().any()): na_cols.append(cn)
            cl = v.dropna().to_numpy(dtype=np.float64)
            st = float((np.median if use_med else np.mean)(cl)) if len(cl) else 0.0
            fills[cn] = st if np.isfinite(st) else 0.0
            if len(cl) >= 4:
                q25, q50, q75 = np.percentile(cl, [25.0, 50.0, 75.0])
                iqr = max(float(q75 - q25), 1e-5)
                iqr_b[cn] = [float(q25 - 2.5 * iqr), float(q75 + 2.5 * iqr)]
                rstats[cn] = [float(q50), float(iqr)]
        else:
            cats.append(cn)
            ss = ser.astype("object").where(ser.notna(), "__MISSING__").astype(str)
            vc = ss.value_counts(dropna=False).to_dict()
            cmaps[cn] = {val: i + 1 for i, val in enumerate(sorted(set(ss.tolist())))}
            cfmaps[cn] = {
                str(k): (float(np.log1p(100.0 * c / n_tr)) if c / n_tr >= 0.02 else 0.0)
                for k, c in vc.items()
            }
            if "oof_target_encoding" in ops and y_tr is not None and len(y_tr) == len(df_tr):
                g = pd.DataFrame({"k": ss.to_numpy(), "y": y_tr}).groupby("k", sort=False)["y"]
                ag = g.agg(["count", "mean"])
                sm = (ag["count"] * ag["mean"] + 16.0 * prior) / (ag["count"] + 16.0)
                oofte[cn] = {str(k): float(val) for k, val in sm.to_dict().items()}
    return {
        "ops": list(ops), "cat_cols": cats, "num_cols": nums, "cat_maps": cmaps,
        "cat_freq_maps": cfmaps, "fill_values": fills, "iqr_bounds": iqr_b,
        "robust_stats": rstats, "na_cols": na_cols[:24], "oof_te_maps": oofte,
        "oof_te_prior": prior,
    }
def preprocessing(df: pd.DataFrame, state: dict[str, Any]) -> pd.DataFrame:
    out, ops = pd.DataFrame(index=df.index), set(state.get("ops", ACTIVE_PREPROCESS_OPS))
    pr = float(state.get("oof_te_prior", 0.0))
    for col in state["cat_cols"]:
        sr = df[col] if col in df.columns else pd.Series("__MISSING__", index=df.index)
        ss = sr.astype("object").where(sr.notna(), "__MISSING__").astype(str)
        out[col] = ss.map(state["cat_maps"].get(col, {})).fillna(0).astype(np.float64)
        if "oof_target_encoding" in ops and col in state.get("oof_te_maps", {}):
            out[f"{col}_target_enc"] = ss.map(state["oof_te_maps"][col]).fillna(pr).astype(float)
        if "rare_category_grouping" in ops and col in state.get("cat_freq_maps", {}):
            out[f"{col}_freq"] = ss.map(state["cat_freq_maps"][col]).fillna(0.0).astype(float)
    if "missing_indicators" in ops:
        for col in state.get("na_cols", []):
            na = df[col].isna() if col in df.columns else 1.0
            out[f"{col}_isna"] = pd.Series(na, index=df.index).astype(np.float64)
        if pn := [c for c in state["num_cols"] if c in df.columns]:
            out["row_missing_count"] = df[pn].isna().sum(axis=1).astype(np.float64)
    for col in state["num_cols"]:
        sr = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        fv = float(state["fill_values"].get(col, 0.0))
        fl = pd.to_numeric(sr, errors="coerce").fillna(fv).astype(np.float64)
        if "winsorize_iqr" in ops and col in state.get("iqr_bounds", {}):
            lo, hi = state["iqr_bounds"][col]
            fl = fl.clip(float(lo), float(hi))
        if "robust_zscore" in ops and col in state.get("robust_stats", {}):
            med, iqr = state["robust_stats"][col]
            out[f"{col}_robz"] = ((fl - float(med)) / max(float(iqr), 1e-5)).clip(-10.0, 10.0)
        out[col] = fl
    return out
def transform_preprocess_stage(df: pd.DataFrame, state: dict[str, Any]) -> pd.DataFrame:
    return preprocessing(df, state)

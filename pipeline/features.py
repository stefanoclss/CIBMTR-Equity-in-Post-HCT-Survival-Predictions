"""Stage 2 · Feature Engineering (`pipeline/features.py`)."""
from __future__ import annotations
import numpy as np
import pandas as pd
ACTIVE_FEATURE_OPS: tuple[str, ...] = ('plr_periodic_embeddings', 'pairwise_diff_crosses', 'cat_groupby_stats', 'log1p_skewed', 'top_pair_ratios')
PRIORITY_SIGNAL_COLUMNS: list[str] = ['year_hct', 'age_at_hct', 'prod_type', 'in_vivo_tcd', 'karnofsky_score', 'comorbidity_score']
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not ACTIVE_FEATURE_OPS: return out
    fb = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fb) < 2:
        for c in out.columns:
            if c not in fb and not str(c).endswith(("_isna", "_target_enc")): fb.append(str(c))
            if len(fb) >= 4: break
    if 'year_hct' in out.columns:
        _v = out['year_hct']
        out['year_hct_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    if 'age_at_hct' in out.columns:
        _v = out['age_at_hct']
        out['age_at_hct_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    if 'prod_type' in out.columns:
        _v = out['prod_type']
        out['prod_type_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    for _c in fb[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))
    if 'year_hct' in out.columns and 'age_at_hct' in out.columns:
        _d = out['age_at_hct'].where(out['age_at_hct'].abs() >= 0.15, 0.15)
        out['year_hct_div_age_at_hct'] = (out['year_hct'] / _d).clip(-10.0, 10.0)
    if len(fb) >= 2 and f'{fb[0]}_div_{fb[1]}' not in out.columns:
        _d = out[fb[1]].where(out[fb[1]].abs() >= 0.15, 0.15)
        out[f'{fb[0]}_div_{fb[1]}'] = (out[fb[0]] / _d).clip(-10.0, 10.0)
    if len(fb) >= 2:
        out[f'{fb[0]}_minus_{fb[1]}'] = out[fb[0]] - out[fb[1]]
        out[f'{fb[0]}_absdiff_{fb[1]}'] = (out[fb[0]] - out[fb[1]]).abs()
    for _c in fb[:3]:
        _sc = out[_c].clip(-10.0, 10.0) * (2.0 * np.pi * 0.20)
        out[f'{_c}_sin'], out[f'{_c}_cos'] = np.sin(_sc), np.cos(_sc)
    if fb:
        out['row_numeric_mean'] = out[fb].mean(axis=1)
        out['row_numeric_std'] = out[fb].std(axis=1).fillna(0.0)
    if len(fb) >= 2:
        _rk = out[fb[0]].rank(method='first')
        _q = pd.qcut(_rk, q=4, labels=False, duplicates='drop')
        _g = out.groupby(_q)[fb[1]].transform('mean')
        out['cohort_ctx_mean'], out['cohort_ctx_resid'] = _g, out[fb[1]] - _g
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    return feature_engineering(df)

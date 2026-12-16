"""Stage 2 · Feature Engineering (`pipeline/features.py`)."""
from __future__ import annotations
import numpy as np
import pandas as pd
ACTIVE_FEATURE_OPS: tuple[str, ...] = ('plr_periodic_embeddings', 'pairwise_diff_crosses', 'cat_groupby_stats', 'log1p_skewed', 'top_pair_ratios', 'synth:row_null_group:hla_high_res_10+hla_high_res_6+hla_high_res_8+hla_low_res_10+hla_low_res_6+hla_low_res_8', 'synth:null_co:hla_high_res_10:hla_match_c_high', 'synth:groupby_count:conditioning_intensity:gvhd_proph', 'synth:cat_cross:conditioning_intensity:dri_score', 'synth:cat_cross:dri_score:gvhd_proph', 'synth:groupby_z:comorbidity_score:prim_disease_hct', 'synth:freq:gvhd_proph')
PRIORITY_SIGNAL_COLUMNS: list[str] = ['conditioning_intensity', 'dri_score', 'prim_disease_hct', 'year_hct', 'in_vivo_tcd', 'cyto_score_detail']
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not ACTIVE_FEATURE_OPS: return out
    fb = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fb) < 2:
        for c in out.columns:
            if c not in fb and not str(c).endswith(("_isna", "_target_enc")): fb.append(str(c))
            if len(fb) >= 4: break
    if 'conditioning_intensity' in out.columns:
        _v = out['conditioning_intensity']
        out['conditioning_intensity_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    if 'dri_score' in out.columns:
        _v = out['dri_score']
        out['dri_score_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    if 'prim_disease_hct' in out.columns:
        _v = out['prim_disease_hct']
        out['prim_disease_hct_log1p'] = np.sign(_v) * np.log1p(np.abs(_v))
    for _c in fb[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))
    if 'conditioning_intensity' in out.columns and 'dri_score' in out.columns:
        _d = out['dri_score'].where(out['dri_score'].abs() >= 0.15, 0.15)
        out['conditioning_intensity_div_dri_score'] = (out['conditioning_intensity'] / _d).clip(-10.0, 10.0)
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
    _gcols = [c for c in ['hla_high_res_10', 'hla_high_res_6', 'hla_high_res_8', 'hla_low_res_10', 'hla_low_res_6', 'hla_low_res_8'] if c in out.columns]
    if len(_gcols) >= 2:
        out['hla_high_res_10_grp6_null_sum'] = out[_gcols].isna().sum(axis=1)
        out['hla_high_res_10_grp6_null_rate'] = out[_gcols].isna().mean(axis=1)
    if 'conditioning_intensity' in out.columns and 'gvhd_proph' in out.columns:
        _grp = out['gvhd_proph'].round(3)
        out['gvhd_proph_grp_logcnt'] = np.log1p(out.groupby(_grp)['conditioning_intensity'].transform('count'))
    if 'conditioning_intensity' in out.columns and 'dri_score' in out.columns:
        _pa = out['conditioning_intensity'].round(3).astype(str)
        _pr = _pa + '__' + out['dri_score'].round(3).astype(str)
        _vc = _pr.value_counts(normalize=True)
        out['conditioning_intensity_x_dri_score_freq'] = np.log1p(100.0 * _pr.map(_vc).fillna(0.0))
    if 'dri_score' in out.columns and 'gvhd_proph' in out.columns:
        _pa = out['dri_score'].round(3).astype(str)
        _pr = _pa + '__' + out['gvhd_proph'].round(3).astype(str)
        _vc = _pr.value_counts(normalize=True)
        out['dri_score_x_gvhd_proph_freq'] = np.log1p(100.0 * _pr.map(_vc).fillna(0.0))
    if 'comorbidity_score' in out.columns and 'prim_disease_hct' in out.columns:
        _grp = out['prim_disease_hct'].round(3)
        _mu = out.groupby(_grp)['comorbidity_score'].transform('mean')
        _sd = out.groupby(_grp)['comorbidity_score'].transform('std').fillna(1.0)
        _d = (out['comorbidity_score'] - _mu) / _sd.clip(1e-2)
        out['comorbidity_score_groupby_z_prim_disease_hct'] = _d.clip(-10, 10)
    if 'gvhd_proph' in out.columns:
        _vc = out['gvhd_proph'].round(3).value_counts(normalize=True)
        _m = out['gvhd_proph'].round(3).map(_vc).fillna(0.0)
        out['gvhd_proph_freq_enc'] = np.log1p(100.0 * _m)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    return feature_engineering(df)

"""Stage 2 · Feature Engineering (`pipeline/features.py`)."""
from __future__ import annotations
import numpy as np
import pandas as pd
ACTIVE_FEATURE_OPS: tuple[str, ...] = ()
PRIORITY_SIGNAL_COLUMNS: list[str] = ['cyto_score_detail', 'hla_low_res_8', 'hla_match_drb1_low', 'melphalan_dose', 'ethnicity', 'donor_related']
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not ACTIVE_FEATURE_OPS: return out
    fb = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fb) < 2:
        for c in out.columns:
            if c not in fb and not str(c).endswith(("_isna", "_target_enc")): fb.append(str(c))
            if len(fb) >= 4: break
    pass
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    return feature_engineering(df)

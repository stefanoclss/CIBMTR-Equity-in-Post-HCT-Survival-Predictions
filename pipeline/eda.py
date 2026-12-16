"""Exploratory Data Analysis (`pipeline/eda.py`) — qwen4-architect."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
def _to_pandas(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(df.to_dict(as_series=False)) if isinstance(df, pl.DataFrame) else df.copy()
def profile_dataset(
    df: pd.DataFrame | pl.DataFrame, target_col: str = "tbi_status"
) -> dict[str, Any]:
    pdf, nr = _to_pandas(df), max(len(df), 1)
    nulls = {str(c): round(float(pdf[c].isna().sum()) / nr, 4) for c in pdf.columns}
    nums = [str(c) for c in pdf.select_dtypes(include=["number", "bool"]).columns]
    cats = [str(c) for c in pdf.columns if str(c) not in nums]
    top_m = dict(sorted(nulls.items(), key=lambda kv: kv[1], reverse=True)[:10])
    out: dict[str, Any] = {"rows": len(pdf), "columns": pdf.shape[1], "numeric_columns": nums}
    out |= {"categorical_columns": cats, "top_missing_columns": top_m}
    if target_col in pdf.columns:
        yv = pd.to_numeric(pdf[target_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(yv) > 0:
            r = lambda fn: round(float(fn(yv)), 6)
            out["target_stats"] = {
                "mean": r(np.mean), "std": r(np.std), "min": r(np.min),
                "p50": r(np.median), "max": r(np.max),
            }
    return out
def plot_eda_overview(
    df: pd.DataFrame | pl.DataFrame,
    target_col: str = 'tbi_status',
    output_path: str | Path = "artifacts/eda_overview.png",
) -> Path:
    """Render a 4-panel missingness, target distribution, schema, and correlation overview."""
    pdf = _to_pandas(df)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8), facecolor="#F8FAFC")
    for ax in np.atleast_1d(axes).flat:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    fig.suptitle(f"Exploratory Forensics — {len(pdf):,} Rows x {pdf.shape[1]} Columns", y=0.98)

    missing_pct = (pdf.isna().mean() * 100.0).sort_values(ascending=False).head(12)
    axes[0, 0].barh([str(c)[:26] for c in missing_pct.index[::-1]], missing_pct.values[::-1], color="#0284C7")
    axes[0, 0].set_title("1. Top Column Missingness (%)", fontweight="bold")

    if target_col in pdf.columns:
        target_vals = pd.to_numeric(pdf[target_col], errors="coerce").dropna().to_numpy(dtype=float)
        n_bins = min(35, max(6, len(target_vals) // 5))
        axes[0, 1].hist(target_vals, bins=n_bins, color="#059669", edgecolor="white")
        axes[0, 1].set_title(f"2. Target (`{target_col}`)", fontweight="bold")
    else:
        axes[0, 1].set_title("2. Target Column Not Present", fontweight="bold")

    num_df = pdf.select_dtypes(include=["number", "bool"])
    schema_counts = [
        int((pdf.isna().sum() == 0).sum()),
        int(pdf.shape[1] - num_df.shape[1]),
        int(num_df.shape[1]),
    ]
    axes[1, 0].barh(["Complete", "Categorical", "Numeric"], schema_counts, color=["#10B981", "#F59E0B", "#6366F1"])
    axes[1, 0].set_title("3. Schema Breakdown", fontweight="bold")

    corr_cols = [c for c in num_df.columns if str(c) != target_col][:6]
    axes[1, 1].grid(False)
    if len(corr_cols) >= 2:
        corr_mat = num_df[corr_cols].corr().fillna(0.0).to_numpy(dtype=float)
        img = axes[1, 1].imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        axes[1, 1].set_xticks(range(len(corr_cols)), [f"F{i + 1}" for i in range(len(corr_cols))])
        y_labels = [f"F{i + 1}: {str(c)[:18]}" for i, c in enumerate(corr_cols)]
        axes[1, 1].set_yticks(range(len(corr_cols)), y_labels)
        fig.colorbar(img, ax=axes[1, 1], fraction=0.046)
        axes[1, 1].set_title("4. Correlation Matrix", fontweight="bold")

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file

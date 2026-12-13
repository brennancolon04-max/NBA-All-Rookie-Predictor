"""
reporting.py

Optional graphs and feature importance for the NBA all-rookie project.

Graphs (made from the pooled holdout / out-of-fold predictions of each tested model)
    binary : ROC curves, precision-recall curves, calibration plot, top-n precision by season
    share  : predicted vs actual vote share, ROC (predicted share vs all-rookie label),
             top-n precision by season

Feature importance
    native      : |coefficients| for LASSO / linear / LDA, built-in importances for
                  Random Forest / XGBoost / LightGBM. Normalized to sum to 1.
    permutation : how much the score drops when one feature is shuffled, measured on the
                  held-out data (average precision for binary, RMSE for share). Works for
                  every model. Near-duplicate features are removed before modeling, so
                  credit goes to the one that was kept, and removed duplicates show 0.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import evaluation as ev
from modelZoo import TASK_BINARY, TASK_SHARE, predict_scores

PLOTS = {
    "roc": ("ROC curves", (TASK_BINARY, TASK_SHARE)),
    "pr": ("Precision-recall curves", (TASK_BINARY,)),
    "calib": ("Calibration plot (predicted probability vs actual rate)", (TASK_BINARY,)),
    "scatter": ("Predicted vs actual vote share", (TASK_SHARE,)),
    "seasonhits": ("Top-n precision by season", (TASK_BINARY, TASK_SHARE)),
}


def plots_for_task(task):
    return {k: v for k, v in PLOTS.items() if task in v[1]}


def _slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #
def make_plots(frames, task, plot_keys, out_dir, stamp):
    """frames: list of prediction frames, each with a 'Method' column. Returns saved paths."""
    paths = []
    methods = [f["Method"].iloc[0] for f in frames]
    base = f"{task}_{stamp}"

    if "roc" in plot_keys:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for f, m in zip(frames, methods):
            if f["label"].nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(f["label"], f["pred"])
            ax.plot(fpr, tpr, lw=1.8, label=f"{m} (AUC {roc_auc_score(f['label'], f['pred']):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC curves" if task == TASK_BINARY
               else "ROC: predicted vote share vs. all-rookie label")
        ax.legend(loc="lower right", fontsize=8)
        paths.append(_save(fig, out_dir, f"{base}_roc"))

    if "pr" in plot_keys:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for f, m in zip(frames, methods):
            if f["label"].nunique() < 2:
                continue
            prec, rec, _ = precision_recall_curve(f["label"], f["pred"])
            ax.plot(rec, prec, lw=1.8,
                    label=f"{m} (AP {average_precision_score(f['label'], f['pred']):.3f})")
        ax.axhline(frames[0]["label"].mean(), color="k", ls="--", lw=1, label="Base rate")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower left", fontsize=8)
        paths.append(_save(fig, out_dir, f"{base}_pr"))

    if "calib" in plot_keys:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for f, m in zip(frames, methods):
            frac, mean_pred = calibration_curve(f["label"], np.clip(f["pred"], 0, 1),
                                                n_bins=8, strategy="quantile")
            ax.plot(mean_pred, frac, marker="o", ms=4, lw=1.5, label=m)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
        ax.set(xlabel="Mean predicted probability", ylabel="Observed all-rookie rate",
               title="Calibration (quantile bins)", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left", fontsize=8)
        paths.append(_save(fig, out_dir, f"{base}_calibration"))

    if "scatter" in plot_keys:
        n = len(frames)
        cols = min(3, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows), squeeze=False)
        for ax, f, m in zip(axes.ravel(), frames, methods):
            rmse = np.sqrt(mean_squared_error(f["share"], f["pred"]))
            ax.scatter(f["share"], f["pred"], s=10, alpha=0.35)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set(title=f"{m} (RMSE {rmse:.3f})", xlabel="Actual vote share",
                   ylabel="Predicted vote share")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        paths.append(_save(fig, out_dir, f"{base}_scatter"))

    if "seasonhits" in plot_keys:
        fig, ax = plt.subplots(figsize=(9, 5))
        for f, m in zip(frames, methods):
            t = ev.season_topn_table(f)
            if not t.empty:
                ax.plot(t["SEASON"], t["precision"], marker="o", ms=4, lw=1.4, label=m)
        ax.set(ylabel="Top-n precision (n = real team size)", ylim=(0, 1.05),
               title="Top-n precision by season")
        ax.tick_params(axis="x", rotation=60)
        ax.legend(fontsize=8, ncol=2)
        paths.append(_save(fig, out_dir, f"{base}_season_precision"))
    return paths


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #
def surviving_names(pipe, features):
    """Original feature names that actually reach the model after imputer + correlation filter."""
    names = pipe.named_steps["impute"].get_feature_names_out(np.asarray(features, dtype=object))
    return list(np.asarray(names)[pipe.named_steps["corr"].keep_])


def native_importance(pipe, features):
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        v = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        v = np.abs(np.ravel(model.coef_)).astype(float)
    else:
        return None
    names = surviving_names(pipe, features)
    if len(v) != len(names):
        return None
    out = pd.Series(0.0, index=list(features))
    out.loc[names] = v / v.sum() if v.sum() > 0 else v
    return out


def permutation_importance(pipe, task, features, X, y, n_repeats=3, seed=42):
    X = np.array(X, dtype=float, copy=True)
    y = np.asarray(y)
    if task == TASK_BINARY and y.sum() == 0:
        return None

    def score(Xm):
        s = predict_scores(pipe, task, Xm)
        return (average_precision_score(y, s) if task == TASK_BINARY
                else -float(np.sqrt(mean_squared_error(y, s))))

    pos = {f: i for i, f in enumerate(features)}
    base = score(X)
    rng = np.random.default_rng(seed)
    out = pd.Series(0.0, index=list(features))
    for name in surviving_names(pipe, features):
        j = pos[name]
        original = X[:, j].copy()
        drops = []
        for _ in range(n_repeats):
            X[:, j] = rng.permutation(original)
            drops.append(base - score(X))
        X[:, j] = original
        out.iloc[j] = float(np.mean(drops))
    return out


def fold_importances(pipe, key, task, features, X_val, y_val, types):
    """Importances for one fitted fold. types is a set containing 'native' and/or 'perm'."""
    res = {}
    if "native" in types:
        s = native_importance(pipe, features)
        if s is not None:
            res["native"] = s
    if "perm" in types and key != "bart":  # BART predicts too slowly to permute
        s = permutation_importance(pipe, task, features, X_val, y_val)
        if s is not None:
            res["permutation"] = s
    return res


def aggregate_importances(acc):
    """acc: {(method label, kind): [Series per fold]} -> long DataFrame (mean and std over folds)."""
    rows = []
    for (method, kind), series in acc.items():
        mat = pd.concat(series, axis=1)
        mean, std = mat.mean(axis=1), mat.std(axis=1).fillna(0.0)
        for feat in mean.index:
            rows.append({"Method": method, "Type": kind, "Feature": feat,
                         "Importance": mean[feat], "Std_Across_Folds": std[feat]})
    return pd.DataFrame(rows)


def plot_importances(imp_df, task, out_dir, stamp, top=20):
    paths = []
    for (method, kind), g in imp_df.groupby(["Method", "Type"], sort=False):
        if kind == "native":
            g = g[g["Importance"] > 0]  # LASSO zeroes most features out; don't draw empty bars
        g = g.reindex(g["Importance"].abs().sort_values(ascending=False).index).head(top)
        g = g.iloc[::-1]  # largest bar on top
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(g) + 1.8))
        ax.barh(g["Feature"], g["Importance"], xerr=g["Std_Across_Folds"] if g["Std_Across_Folds"].any()
                else None, color="#3b6ea5", ecolor="#999999", capsize=2)
        if kind == "native":
            ax.set_xlabel("Relative importance (sums to 1 across all features)")
        else:
            ax.set_xlabel("Score drop when shuffled (" + (
                "average precision" if task == TASK_BINARY else "RMSE increase") + ")")
        ax.set_title(f"{method}: {kind} importance, top {len(g)}")
        paths.append(_save(fig, out_dir, f"{task}_{stamp}_importance_{_slug(method)}_{kind}"))
    return paths


def finish(show):
    """Open the figures in windows (blocks until closed) or just release them."""
    if show:
        plt.show()
    plt.close("all")

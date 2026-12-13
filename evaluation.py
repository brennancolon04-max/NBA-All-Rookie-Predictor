"""
evaluation.py

Evaluation tools for the NBA all-rookie project.

Everything works on a "prediction frame" with these columns:
    SEASON, PLAYER_ID, PLAYER_NAME, label (0/1 all-rookie), share (vote share), pred
where `pred` is a probability (binary task) or a predicted vote share (share task).

Season-aware selection: all-rookie teams do not always have 10 players, so for each
season the top-n players by `pred` are picked, where n is that season's actual number
of all-rookie players. TopN precision is then the fraction of those picks that are
real all-rookie players (n picks vs n real players, so precision equals recall).
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from modelZoo import TASK_BINARY, TASK_SHARE


def _safe(fn, *args, **kwargs):
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return np.nan


# ----------------------------- season-aware top-n --------------------------- #
def season_topn_table(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, g in p.groupby("SEASON"):
        n = int(g["label"].sum())
        if n == 0:
            continue
        top = g.nlargest(n, "pred")
        hits = int(top["label"].sum())
        missed = g[(g["label"] == 1) & ~g.index.isin(top.index)]["PLAYER_NAME"].tolist()
        false_picks = top[top["label"] == 0]["PLAYER_NAME"].tolist()
        rows.append({"SEASON": season, "team_size": n, "hits": hits, "precision": hits / n,
                     "missed": "; ".join(missed), "false_picks": "; ".join(false_picks)})
    return pd.DataFrame(rows)


def _topn(p):
    t = season_topn_table(p)
    if t.empty:
        return {"TopN_Precision": np.nan, "Mean_Hits_Per_Season": np.nan}
    return {"TopN_Precision": t["hits"].sum() / t["team_size"].sum(),
            "Mean_Hits_Per_Season": t["hits"].mean()}


# ----------------------------- binary metrics ------------------------------- #
def _auc(p):
    return {"ROC_AUC": _safe(roc_auc_score, p["label"], p["pred"])}


def _ap(p):
    return {"Avg_Precision": _safe(average_precision_score, p["label"], p["pred"])}


def _logloss(p):
    return {"Log_Loss": _safe(log_loss, p["label"], np.clip(p["pred"], 1e-6, 1 - 1e-6),
                              labels=[0, 1])}


def _brier(p):
    return {"Brier": _safe(brier_score_loss, p["label"], np.clip(p["pred"], 0, 1))}


def _prf(p):
    yhat = (p["pred"] >= 0.5).astype(int)
    y = p["label"].astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"Precision@0.5": prec, "Recall@0.5": rec, "F1@0.5": f1,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


# ----------------------------- share metrics -------------------------------- #
def _rmse(p):
    return {"RMSE": float(np.sqrt(mean_squared_error(p["share"], p["pred"])))}


def _mae(p):
    return {"MAE": float(mean_absolute_error(p["share"], p["pred"]))}


def _r2(p):
    return {"R2": _safe(r2_score, p["share"], p["pred"])}


def _spearman(p):
    r = spearmanr(p["share"], p["pred"])[0]
    return {"Spearman": float(r) if np.isfinite(r) else np.nan}


def _season_spearman(p):
    vals = []
    for _, g in p.groupby("SEASON"):
        if len(g) >= 5 and g["pred"].nunique() > 1 and g["share"].nunique() > 1:
            vals.append(spearmanr(g["share"], g["pred"])[0])
    return {"Mean_Season_Spearman": float(np.nanmean(vals)) if vals else np.nan}


def _auc_vs_label(p):
    return {"AUC_vs_AllRookie": _safe(roc_auc_score, p["label"], p["pred"])}


# key -> (description, function, tasks)
METRICS = {
    "auc": ("ROC AUC", _auc, (TASK_BINARY,)),
    "ap": ("Average precision (PR AUC)", _ap, (TASK_BINARY,)),
    "logloss": ("Log loss", _logloss, (TASK_BINARY,)),
    "brier": ("Brier score", _brier, (TASK_BINARY,)),
    "prf": ("Precision / recall / F1 / confusion counts at 0.5", _prf, (TASK_BINARY,)),
    "rmse": ("RMSE of vote share", _rmse, (TASK_SHARE,)),
    "mae": ("MAE of vote share", _mae, (TASK_SHARE,)),
    "r2": ("R-squared", _r2, (TASK_SHARE,)),
    "spearman": ("Spearman rank correlation (all rookies pooled)", _spearman, (TASK_SHARE,)),
    "seasonspearman": ("Mean per-season Spearman correlation", _season_spearman, (TASK_SHARE,)),
    "auclabel": ("ROC AUC of predicted share vs. all-rookie label", _auc_vs_label, (TASK_SHARE,)),
    "topn": ("Season-aware top-n precision (n = real team size)", _topn,
             (TASK_BINARY, TASK_SHARE)),
}


def metrics_for_task(task):
    return {k: v for k, v in METRICS.items() if task in v[2]}


def compute_metrics(pred_frame: pd.DataFrame, task: str, selected=None) -> dict:
    """Compute the selected metrics (default: all for the task) as one flat dict."""
    avail = metrics_for_task(task)
    keys = [k for k in (selected or list(avail)) if k in avail]
    out = {}
    for k in keys:
        out.update(avail[k][1](pred_frame))
    return out

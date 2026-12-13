"""
allRookieModels.py

Menu-driven tool for predicting NBA all-rookie teams.

    python allRookieModels.py
    python allRookieModels.py --data data/allRookieVotes.csv

Menu
    1) Test methods           choose binary or vote-share, pick methods, optional CV
                              tuning, holdout or season-grouped k-fold evaluation,
                              pick evaluation scores, optionally save models
    2) Train and save models  fit on every labeled season and save for later use
    3) Predict current rookies  use saved models, project to a full season, top 15

Files needed in the same folder: modelZoo.py, evaluation.py, currentRookies.py,
csvBuilder.py (only for option 3, which also needs nba_api and internet access).
"""

import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import evaluation as ev
import reporting as rp
from modelZoo import (
    SPEC_BY_KEY, SPECS, TASK_BINARY, TASK_LABELS, TASK_SHARE, applies_to, fit_model,
    is_available, load_bundle, predict_scores, save_bundle, saved_keys, bundle_path,
)

LABEL_COL = "TARGET_ALL_ROOKIE"
SHARE_COL = "TARGET_VOTE_SHARE"
# Paths are anchored to this script's folder so they don't depend on where VS Code
# launches the run from. Your labeled CSV is expected next to the scripts:
# C:\Users\hails\OneDrive\Desktop\VSCodeFiles\NBAallRookie\allRookieVotes.csv
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "allRookieVotes.csv"
MODELS_DIR = HERE / "models"
RESULTS_DIR = HERE / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TOP_N_CURRENT = 15

NON_FEATURES = {"PLAYER_ID", "IS_ROOKIE", "API_ROOKIE_FLAG", "FIRST_NBA_SEASON",
                LABEL_COL, SHARE_COL}


# --------------------------------------------------------------------------- #
# Prompt helpers
# --------------------------------------------------------------------------- #
def ask_choice(prompt, options, default=None):
    """options: list of (key, text). Returns the chosen key."""
    print(f"\n{prompt}")
    for i, (_, text) in enumerate(options, 1):
        print(f"  {i}) {text}")
    while True:
        raw = input(f"Choice{f' [{default}]' if default else ''}: ").strip()
        if not raw and default:
            raw = str(default)
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print("  Please enter one of the numbers above.")


def ask_multi(prompt, options, default="all"):
    """options: list of (key, text). Accepts '1,3,5', ranges like '2-4', 'all' or Enter (= default).
    default may be 'all', 'none' or a list of keys. Returns a list of keys."""
    print(f"\n{prompt}")
    for i, (_, text) in enumerate(options, 1):
        print(f"  {i}) {text}")
    keys = [k for k, _ in options]
    while True:
        raw = input("Choices (e.g. 1,3,5 or 2-4; 'all'; Enter for default): ").strip().lower()
        if not raw:
            return keys if default == "all" else ([] if default == "none" else list(default))
        if raw == "all":
            return keys
        picked, ok = [], True
        for part in raw.replace(" ", "").split(","):
            if part.isdigit() and 1 <= int(part) <= len(keys):
                picked.append(keys[int(part) - 1])
            elif "-" in part and all(p.isdigit() for p in part.split("-", 1)):
                a, b = (int(p) for p in part.split("-", 1))
                if 1 <= a <= b <= len(keys):
                    picked += keys[a - 1:b]
                else:
                    ok = False
            else:
                ok = False
        if ok and picked:
            return list(dict.fromkeys(picked))
        print("  Could not read that. Use numbers from the list.")


def ask_int(prompt, default, lo=1, hi=10_000):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        if raw.isdigit() and lo <= int(raw) <= hi:
            return int(raw)
        print(f"  Enter a whole number between {lo} and {hi}.")


def ask_yes_no(prompt, default=False):
    d = "Y/n" if default else "y/N"
    while True:
        raw = input(f"{prompt} [{d}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False


def ask_task():
    return ask_choice("Prediction target:", [
        (TASK_BINARY, "Binary classification - was the rookie on an all-rookie team?"),
        (TASK_SHARE, "Vote share - predict the rookie's all-rookie vote share"),
    ])


def method_options(task, show_status=False, models_dir=MODELS_DIR):
    """Menu rows for the methods that apply to this task (unavailable ones are labeled)."""
    rows, saved = [], set(saved_keys(models_dir, task))
    for s in SPECS:
        if not applies_to(s, task):
            continue
        extra = []
        if task == TASK_BINARY and s.binary_note and s.key in ("linreg", "lasso"):
            extra.append(s.binary_note)
        if not is_available(s):
            extra.append(f"NOT INSTALLED - {s.install}")
        elif show_status:
            extra.append("saved" if s.key in saved else "not saved yet")
        rows.append((s.key, s.label + (f"  ({'; '.join(extra)})" if extra else "")))
    return rows


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_labeled(path):
    df = pd.read_csv(path)
    missing = [c for c in (LABEL_COL, SHARE_COL, "SEASON") if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing required column(s): {', '.join(missing)}")
    df = df.dropna(subset=[LABEL_COL, SHARE_COL]).reset_index(drop=True)
    df[LABEL_COL] = (df[LABEL_COL] > 0.5).astype(int)
    return df


def select_features(df, include_sparse):
    """Numeric feature columns. Tracking-defense/hustle columns only exist for recent
    seasons, so by default any column with >20% missing values is left out."""
    feats = []
    for c in df.select_dtypes("number").columns:
        if c in NON_FEATURES or "TEAM_ID" in c or c.startswith("TEAM_COUNT"):
            continue
        miss = df[c].isna().mean()
        if miss >= 1.0 or (miss > 0.2 and not include_sparse):
            continue
        feats.append(c)
    return feats


def choose_features(df):
    sparse = ask_yes_no(
        "Include tracking-defense and hustle stats? They only exist for recent seasons, so "
        "older rookies get median-filled values", default=False)
    feats = select_features(df, sparse)
    print(f"Using {len(feats)} features ({'including' if sparse else 'excluding'} "
          f"tracking/hustle stats).")
    return feats, sparse


def target_for(df, task):
    return (df[LABEL_COL] if task == TASK_BINARY else df[SHARE_COL]).to_numpy()


def pred_frame(df, scores):
    return pd.DataFrame({
        "SEASON": df["SEASON"].to_numpy(),
        "PLAYER_ID": df["PLAYER_ID"].to_numpy() if "PLAYER_ID" in df else np.nan,
        "PLAYER_NAME": df["PLAYER_NAME"].to_numpy() if "PLAYER_NAME" in df else "",
        "label": df[LABEL_COL].to_numpy(),
        "share": df[SHARE_COL].to_numpy(),
        "pred": np.asarray(scores, dtype=float),
    })


# --------------------------------------------------------------------------- #
# Option 1: test methods
# --------------------------------------------------------------------------- #
def evaluate(df, features, task, keys, scheme, n_holdout, k, tune, metric_keys, imp_req=None):
    """imp_req: None or {"keys": methods to compute feature importance for,
    "types": subset of {"native", "perm"}}. Returns (rows, frames, topn_tables, ok_keys,
    importance DataFrame or None)."""
    imp_acc = {}
    X = df[features].to_numpy(dtype=float)
    y = target_for(df, task)
    groups = df["SEASON"].to_numpy()
    seasons = sorted(df["SEASON"].unique())

    if scheme == "holdout":
        test_mask = df["SEASON"].isin(seasons[-n_holdout:]).to_numpy()
        splits = [(np.where(~test_mask)[0], np.where(test_mask)[0])]
    else:
        splits = list(GroupKFold(n_splits=k).split(X, y, groups))

    rows, frames, topn_tables, ok_keys = [], [], [], []
    for key in keys:
        spec = SPEC_BY_KEY[key]
        t0 = time.time()
        print(f"\n[{spec.label}] fitting ({len(splits)} fit{'s' if len(splits) > 1 else ''}"
              f"{', tuning with CV' if tune and spec.grid(task) else ''})...")
        try:
            oof = np.full(len(df), np.nan)
            params_seen = []
            for tr, te in splits:
                pipe, params = fit_model(spec, task, X[tr], y[tr], groups[tr], tune)
                oof[te] = predict_scores(pipe, task, X[te])
                params_seen.append(params)
                if imp_req and key in imp_req["keys"]:
                    # computed on this fold's held-out rows, then averaged across folds
                    for kind, ser in rp.fold_importances(
                            pipe, key, task, features, X[te], y[te], imp_req["types"]).items():
                        imp_acc.setdefault((spec.label, kind), []).append(ser)
            mask = ~np.isnan(oof)
            pf = pred_frame(df[mask], oof[mask])
            row = {"Method": spec.label}
            row.update(ev.compute_metrics(pf, task, metric_keys))
            if tune and spec.grid(task):
                row["Tuned params"] = (str(params_seen[0]) if len(params_seen) == 1
                                       else "tuned inside each fold")
            elif tune:
                row["Tuned params"] = "nothing to tune"
            row["Seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            pf["Method"] = spec.label
            frames.append(pf)
            tt = ev.season_topn_table(pf)
            tt.insert(0, "Method", spec.label)
            topn_tables.append(tt)
            ok_keys.append(key)
            print(f"  done in {row['Seconds']}s")
        except Exception as e:  # keep going so one broken model doesn't lose the others
            print(f"  FAILED: {type(e).__name__}: {e}")
            rows.append({"Method": spec.label, "Tuned params": f"FAILED: {e}"})
    imp_df = rp.aggregate_importances(imp_acc) if imp_acc else None
    return rows, frames, topn_tables, ok_keys, imp_df


def train_and_save(df, features, task, key, tune, meta_extra=None):
    spec = SPEC_BY_KEY[key]
    X = df[features].to_numpy(dtype=float)
    y = target_for(df, task)
    print(f"Fitting {spec.label} on all {len(df)} labeled rookies"
          f"{' (tuning with CV)' if tune and spec.grid(task) else ''}...")
    pipe, params = fit_model(spec, task, X, y, df["SEASON"].to_numpy(), tune)
    seasons = sorted(df["SEASON"].unique())
    meta = {"seasons": f"{seasons[0]} to {seasons[-1]}", "n_rows": len(df), "tuned": bool(tune),
            **(meta_extra or {})}
    path = save_bundle(MODELS_DIR, task, key, pipe, features, params, meta)
    print(f"  saved -> {path}")
    return path


def confirm_overwrite(task, key):
    p = bundle_path(MODELS_DIR, task, key)
    return (not p.exists()) or ask_yes_no(f"{p} already exists. Overwrite?", default=False)


def flow_test(df, args):
    task = ask_task()
    keys = ask_multi("Which methods do you want to test?", method_options(task), default="all")
    runnable = []
    for k in keys:
        if is_available(SPEC_BY_KEY[k]):
            runnable.append(k)
        else:
            print(f"Skipping {SPEC_BY_KEY[k].label}: not installed ({SPEC_BY_KEY[k].install}).")
    if not runnable:
        return

    features, sparse = choose_features(df)

    scheme = ask_choice("Evaluation scheme:", [
        ("holdout", "Holdout: train on earlier seasons, test on the most recent seasons"),
        ("kfold", "Cross-validation: season-grouped k-fold (every rookie class is predicted "
                  "by a model that never saw that season)"),
    ], default=1)
    n_seasons = df["SEASON"].nunique()
    n_holdout = k = 0
    if scheme == "holdout":
        n_holdout = ask_int("Number of most recent seasons to hold out", 5, 1, n_seasons - 3)
    else:
        k = ask_int("Number of folds", 5, 2, n_seasons)

    tunable = [x for x in runnable if SPEC_BY_KEY[x].grid(task)]
    tune = False
    if tunable:
        names = ", ".join(SPEC_BY_KEY[x].label for x in tunable)
        tune = ask_yes_no(f"Use cross-validation to tune hyperparameters where applicable "
                          f"({names})?" + (" This is nested inside each fold, so it is slow."
                                           if scheme == "kfold" else ""), default=False)

    avail = ev.metrics_for_task(task)
    metric_keys = ask_multi("Which evaluation scores do you want?",
                            [(k_, v[0]) for k_, v in avail.items()], default="all")

    # ---- optional extras: graphs and feature importance ----
    plot_opts = rp.plots_for_task(task)
    plot_keys = ask_multi("Which graphs do you want? (Enter for none)",
                          [(k_, v[0]) for k_, v in plot_opts.items()], default="none")

    imp_kind = ask_choice("Feature importance:", [
        ("none", "None"),
        ("native", "Built-in: coefficients (Linear, LASSO, LDA) or tree importances "
                   "(Random Forest, XGBoost, LightGBM). Fast, but not available for the other models"),
        ("perm", "Permutation: score drop when a feature is shuffled on held-out data. "
                 "Works for every model except BART, slower"),
        ("both", "Both"),
    ], default=1)
    imp_req = None
    if imp_kind != "none":
        imp_models = ask_multi("Compute feature importance for which of the tested models?",
                               [(k_, SPEC_BY_KEY[k_].label) for k_ in runnable], default="all")
        imp_req = {"keys": set(imp_models),
                   "types": {"native", "perm"} if imp_kind == "both" else {imp_kind}}
    show = ask_yes_no("Also open the graphs in windows when finished?", False) \
        if (plot_keys or imp_req) else False

    rows, frames, topn_tables, ok_keys, imp_df = evaluate(
        df, features, task, runnable, scheme, n_holdout, k, tune, metric_keys, imp_req)

    table = pd.DataFrame(rows)
    scope = (f"holdout = last {n_holdout} seasons" if scheme == "holdout"
             else f"{k}-fold CV grouped by season")
    print(f"\n=== {TASK_LABELS[task]} | {scope} ===")
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_colwidth", 60):
        print(table.round(4).to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = RESULTS_DIR / f"test_{task}_{stamp}"
    table.to_csv(f"{base}_metrics.csv", index=False)
    if frames:
        pd.concat(frames).to_csv(f"{base}_predictions.csv", index=False)
        pd.concat(topn_tables).to_csv(f"{base}_topn_by_season.csv", index=False)
    print(f"\nSaved results to {base}_metrics.csv (plus _predictions and _topn_by_season)")

    saved_plots = []
    if plot_keys and frames:
        saved_plots += rp.make_plots(frames, task, plot_keys, PLOTS_DIR, stamp)
    if imp_req:
        if imp_df is not None and len(imp_df):
            imp_df.to_csv(f"{base}_feature_importance.csv", index=False)
            saved_plots += rp.plot_importances(imp_df, task, PLOTS_DIR, stamp)
            print(f"Saved feature importance table to {base}_feature_importance.csv")
        got = set(map(tuple, imp_df[["Method", "Type"]].drop_duplicates().to_numpy())) \
            if imp_df is not None and len(imp_df) else set()
        names = {"native": "native", "perm": "permutation"}
        for key in imp_req["keys"]:
            label = SPEC_BY_KEY[key].label
            for t in sorted(imp_req["types"]):
                if (label, names[t]) not in got and key in ok_keys:
                    why = ("too slow for BART" if (t == "perm" and key == "bart")
                           else "no built-in importances for this model")
                    print(f"  No {names[t]} importance for {label}: {why}.")
    if saved_plots:
        print(f"Saved {len(saved_plots)} graph(s) to {PLOTS_DIR}")
    rp.finish(show)

    if ok_keys:
        to_save = ask_multi("Save any of these models for future use? (models are refit on all "
                            "labeled seasons)",
                            [(k_, SPEC_BY_KEY[k_].label) for k_ in ok_keys], default="none")
        for key in to_save:
            if confirm_overwrite(task, key):
                metrics = next((r for r in rows if r.get("Method") == SPEC_BY_KEY[key].label), {})
                train_and_save(df, features, task, key, tune,
                               {"include_sparse": sparse, "test_scope": scope,
                                "test_metrics": {k_: v for k_, v in metrics.items()
                                                 if isinstance(v, (int, float))}})


# --------------------------------------------------------------------------- #
# Option 2: train and save
# --------------------------------------------------------------------------- #
def flow_train(df, args):
    task = ask_task()
    keys = ask_multi("Which methods do you want to train and save?", method_options(task),
                     default="all")
    keys = [k for k in keys if is_available(SPEC_BY_KEY[k])]
    if not keys:
        print("None of those are installed.")
        return
    features, sparse = choose_features(df)
    tune = ask_yes_no("Tune hyperparameters with season-grouped CV where applicable?", False)
    for key in keys:
        if confirm_overwrite(task, key):
            try:
                train_and_save(df, features, task, key, tune, {"include_sparse": sparse})
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
# Option 3: current rookies
# --------------------------------------------------------------------------- #
def flow_current(get_df, args):
    task = ask_task()
    options = method_options(task, show_status=True)
    chosen = ask_multi("Which algorithms do you want to use on the current rookies?",
                       options, default=saved_keys(MODELS_DIR, task))
    chosen = [k for k in chosen if is_available(SPEC_BY_KEY[k])]
    if not chosen:
        print("No usable methods selected (save some first with option 1 or 2).")
        return

    saved = set(saved_keys(MODELS_DIR, task))
    missing = [k for k in chosen if k not in saved]
    if missing:
        names = ", ".join(SPEC_BY_KEY[k].label for k in missing)
        if ask_yes_no(f"No saved model yet for: {names}. Train and save them now?", True):
            df = get_df()
            features, sparse = choose_features(df)
            tune = ask_yes_no("Tune hyperparameters with CV where applicable?", False)
            for key in missing:
                try:
                    train_and_save(df, features, task, key, tune, {"include_sparse": sparse})
                except Exception as e:
                    print(f"  FAILED: {type(e).__name__}: {e}")
        chosen = [k for k in chosen if bundle_path(MODELS_DIR, task, k).exists()]
    bundles = {k: load_bundle(MODELS_DIR, task, k) for k in chosen}
    bundles = {k: b for k, b in bundles.items() if b}
    if not bundles:
        return

    import currentRookies as cr  # needs csvBuilder + nba_api, so imported only here

    start = ask_int("Season start year (2026 means 2026-27)",
                    cr.default_season_start(date.today()), 1996, 2100)
    min_gp = ask_int("Minimum games played to be ranked", 5, 1, 82)

    print("\nFetching current season data (about a dozen NBA API calls, may take a minute)...")
    try:
        frame, team_gp = cr.fetch_season_frame(start)
    except Exception as e:
        print(f"Could not fetch the season: {type(e).__name__}: {e}")
        return
    proj = cr.project_full_season(frame, team_gp)
    rookies = proj[(proj["IS_ROOKIE"] == 1) & (proj["GP_ACTUAL"] >= min_gp)].copy()
    if rookies.empty:
        print("No rookies found with that many games played.")
        return
    print(f"{len(rookies)} rookies with at least {min_gp} games. Teams have played "
          f"{int(proj['TEAM_GP'].min())}-{int(proj['TEAM_GP'].max())} games; totals are "
          f"projected to 82.")

    scored = cr.score_rookies(rookies, bundles, task)
    for key in bundles:
        print(f"\n=== Top {TOP_N_CURRENT} current rookies - {SPEC_BY_KEY[key].label} "
              f"({'all-rookie probability' if task == TASK_BINARY else 'predicted vote share'}) ===")
        print(cr.top_table(scored, f"SCORE_{key}", False, task, TOP_N_CURRENT)
              .to_string(index=False))
    if len(bundles) > 1:
        print(f"\n=== Top {TOP_N_CURRENT} current rookies - ensemble (average rank across "
              f"{len(bundles)} models) ===")
        print(cr.top_table(scored, "ENSEMBLE_AVG_RANK", True, task, TOP_N_CURRENT,
                           tie_break="ENSEMBLE_AVG_SCORE").to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ["PLAYER_NAME", "TEAM_ABBREVIATION", "GP_ACTUAL", "TEAM_GP", "GP", "MIN",
                        "PTS", "REB", "AST"] if c in scored]
    keep += [c for c in scored.columns if c.startswith(("SCORE_", "RANK_", "ENSEMBLE_"))]
    sort_col = "ENSEMBLE_AVG_RANK" if len(bundles) > 1 else f"RANK_{next(iter(bundles))}"
    out = RESULTS_DIR / f"current_rookies_{task}_{date.today():%Y%m%d}.csv"
    scored.sort_values(sort_col)[keep].to_csv(out, index=False)
    print(f"\nFull ranking of all {len(scored)} rookies saved to {out}")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA),
                   help="labeled CSV with TARGET_ALL_ROOKIE and TARGET_VOTE_SHARE columns")
    args = p.parse_args()

    cache = {}

    def get_df():
        if "df" not in cache:
            path = Path(args.data)
            if not path.exists() and (HERE / "data" / path.name).exists():
                path = HERE / "data" / path.name
            while not path.exists():
                path = Path(input(f"Could not find {path}. Path to the labeled CSV: ").strip())
            cache["df"] = load_labeled(path)
            d = cache["df"]
            print(f"Loaded {len(d)} labeled rookies from {path} "
                  f"({d['SEASON'].nunique()} seasons, {int(d[LABEL_COL].sum())} all-rookie).")
        return cache["df"]

    print("NBA all-rookie predictor")
    while True:
        choice = ask_choice("Main menu:", [
            ("test", "Test methods"),
            ("train", "Train and save models"),
            ("current", "Predict current rookies with saved models"),
            ("quit", "Quit"),
        ])
        try:
            if choice == "test":
                flow_test(get_df(), args)
            elif choice == "train":
                flow_train(get_df(), args)
            elif choice == "current":
                flow_current(get_df, args)
            else:
                return
        except EOFError:
            return
        except KeyboardInterrupt:
            print("\nCancelled - back to the main menu.")


if __name__ == "__main__":
    try:
        main()
    except EOFError:
        sys.exit(0)

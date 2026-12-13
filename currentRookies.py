"""
currentRookies.py

Score the current NBA rookie class with saved models.

Because the season is in progress, each player's counting totals are projected to a
full 82-game season from the fraction of his team's games he has played:

    projected GP = (player GP / team GP) * 82

e.g. 8 games played of the team's 16 -> 41 projected games. Season-total columns
(GP, W, L, MIN_TOTAL, POSS, DD2, TD3) are scaled by projected GP / GP, per-game and
rate columns are left alone, and the league-relative (_REL) columns are recomputed
from the projected totals so they match how the training data was built.

Works with either version of csvBuilder.py.
"""

import datetime as dt
import inspect

import numpy as np
import pandas as pd

import csvBuilder as bd
from modelZoo import TASK_BINARY, predict_scores

SEASON_GAMES = 82
SCALED_TOTALS = ["W", "L", "POSS", "DD2", "TD3", "DD2_P100", "TD3_P100"]
HAS_FIRST_YEAR = "first_year" in inspect.signature(bd.build_season).parameters


def default_season_start(today: dt.date) -> int:
    """Oct-Dec -> this calendar year's season; Jan-Sep -> the one that started last year."""
    return today.year if today.month >= 10 else today.year - 1


# --------------------------------------------------------------------------- #
# Fetching (always fresh: the season is still changing)
# --------------------------------------------------------------------------- #
def _clear_cache(season: str):
    for f in bd.RAW_DIR.glob(f"*_{season}.csv"):
        f.unlink()
    (bd.RAW_DIR / "common_all_players_all.csv").unlink(missing_ok=True)


def team_games_played(season: str) -> dict:
    from nba_api.stats.endpoints import LeagueDashTeamStats

    df = bd.fetch(
        "team_gp", season,
        lambda: LeagueDashTeamStats(
            season=season, season_type_all_star="Regular Season",
            per_mode_detailed="Totals", timeout=bd.TIMEOUT,
        ),
    )
    return dict(zip(df["TEAM_ID"], df["GP"]))


def fetch_season_frame(start_year: int):
    """Return (all-player frame for the season, {TEAM_ID: team games played})."""
    season = bd.season_str(start_year)
    _clear_cache(season)
    if HAS_FIRST_YEAR:
        first_year = bd.load_first_seasons(start_year)
        df = bd.build_season(start_year, include_tracking=True, first_year=first_year)
    else:
        df = bd.build_season(start_year, include_tracking=True)
    return df, team_games_played(season)


# --------------------------------------------------------------------------- #
# Projection to a full season
# --------------------------------------------------------------------------- #
def project_full_season(df: pd.DataFrame, team_gp: dict, season_games: int = SEASON_GAMES):
    df = df.copy()
    league_gp = max(team_gp.values()) if team_gp else df["GP"].max()
    tgp = df["TEAM_ID"].map(team_gp)
    # traded players: GP spans several teams, so use the league's games played instead
    multi = df["TEAM_COUNT"].fillna(1) > 1 if "TEAM_COUNT" in df else False
    tgp = tgp.where(~multi, league_gp).fillna(league_gp).clip(lower=1)

    frac = (df["GP"] / tgp).clip(upper=1.0)
    proj_gp = frac * season_games
    factor = np.where(df["GP"] > 0, proj_gp / df["GP"], 1.0)

    actual_gp = df["GP"].copy()
    df["GP"] = proj_gp
    for col in SCALED_TOTALS:
        if col in df:
            df[col] = df[col] * factor
    df["MIN_TOTAL"] = proj_gp * df["MIN"]

    # league-relative ratios must reflect the projected totals, so rebuild them
    df = df.drop(columns=[c for c in df.columns if c.endswith("_REL")])
    df = bd.add_league_relative(df)

    df["GP_ACTUAL"] = actual_gp
    df["TEAM_GP"] = tgp
    df["GAME_FRACTION"] = frac
    return df


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_rookies(rookies: pd.DataFrame, bundles: dict, task: str) -> pd.DataFrame:
    """bundles: {method key: saved bundle}. Adds one score column per model plus rank columns."""
    out = rookies.copy()
    rank_cols = []
    for key, b in bundles.items():
        X = out.reindex(columns=b["features"]).to_numpy(dtype=float)
        score = predict_scores(b["pipeline"], task, X)
        out[f"SCORE_{key}"] = score
        out[f"RANK_{key}"] = pd.Series(score, index=out.index).rank(ascending=False, method="min")
        rank_cols.append(f"RANK_{key}")
    if len(bundles) > 1:
        out["ENSEMBLE_AVG_RANK"] = out[rank_cols].mean(axis=1)
        out["ENSEMBLE_AVG_SCORE"] = out[[f"SCORE_{k}" for k in bundles]].mean(axis=1)
    return out


def top_table(scored: pd.DataFrame, by: str, ascending: bool, task: str, top_n: int = 15,
              tie_break: str = None) -> pd.DataFrame:
    sort_cols, asc = [by], [ascending]
    if tie_break:
        sort_cols.append(tie_break)
        asc.append(False)
    t = scored.sort_values(sort_cols, ascending=asc).head(top_n).copy()
    score_col = by if not by.endswith("AVG_RANK") else "ENSEMBLE_AVG_SCORE"
    label = "P(all-rookie)" if task == TASK_BINARY else "Pred vote share"
    cols = {
        "PLAYER_NAME": "Player", "TEAM_ABBREVIATION": "Team", "GP_ACTUAL": "GP",
        "GP": "Proj GP", "MIN": "MPG", "PTS": "PPG", "REB": "RPG", "AST": "APG",
    }
    view = t[[c for c in cols if c in t]].rename(columns=cols)
    if "GP" in view:
        view["GP"] = view["GP"].astype(int)
    view.insert(0, "#", range(1, len(view) + 1))
    vals = t[score_col].to_numpy()
    view[label] = np.clip(vals, 0, 1) if task != TASK_BINARY else vals
    if by.endswith("AVG_RANK"):
        view["Avg rank"] = t[by].to_numpy()
    return view.round({"Proj GP": 0, "MPG": 1, "PPG": 1, "RPG": 1, "APG": 1, label: 3, "Avg rank": 1})

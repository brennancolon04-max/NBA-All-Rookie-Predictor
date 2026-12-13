"""
csvBuilder.py

Builds a rookie-season stats CSV from stats.nba.com via nba_api.

For each season it pulls (league-wide, regular season):
  - Base per-game stats
  - Base per-100-possession stats          (columns suffixed _P100)
  - Advanced stats
  - Defense stats (LeagueDashPlayerStats "Defense" measure)
  - Optional tracking defense + hustle stats (2013-14 / 2015-16 onward)

League-relative columns (suffix _REL) = player value / league average for
that season. The league average is MINUTES-WEIGHTED across ALL players
(not just rookies), so percentage/rate stats approximate the true league rate.

Raw API responses are cached in data/raw so reruns resume instead of refetching.

Usage:
    python csvBuilder.py
    python csvBuilder.py --start-season 2005 --end-season 2025
    python csvBuilder.py --no-tracking
    python csvBuilder.py --all-players
"""

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    CommonAllPlayers,
    LeagueDashPlayerStats,
    LeagueDashPtDefend,
    LeagueHustleStatsPlayer,
)

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
OUT_PATH = DATA_DIR / "rookie_stats.csv"

SLEEP_SECONDS = 0.8
MAX_RETRIES = 4
TIMEOUT = 60

# Advanced/per-100/defense data on stats.nba.com begins in 1996-97.
FIRST_SEASON_START = 1996
PT_DEFEND_FIRST = 2013
HUSTLE_FIRST = 2015

# Columns dropped from secondary frames (already in the base frame).
SHARED_DROP = [
    "TEAM_ID", "AGE", "GP", "G", "W", "L", "W_PCT", "MIN", "TEAM_ABBREVIATION",
    "PLAYER_LAST_TEAM_ID", "TEAM_COUNT",
]

# Columns that never get a league-relative ratio.
REL_EXCLUDE = {"PLAYER_ID", "TEAM_ID", "AGE", "GP", "W", "L", "W_PCT", "MIN", "MIN_TOTAL", "TEAM_COUNT"}
REL_EXCLUDE_SUBSTR = ("PLUS_MINUS", "PLUSMINUS", "NET_RATING", "TEAM_ID")


def season_str(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def last_completed_season_start(today: dt.date) -> int:
    return today.year - 1 if today.month >= 7 else today.year - 2


# --------------------------------------------------------------------------- #
# Fetching (with disk cache + retries)
# --------------------------------------------------------------------------- #
def fetch(name: str, season: str, call) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}_{season}.csv"
    if path.exists():
        return pd.read_csv(path)

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            df = call().get_data_frames()[0]
            df.to_csv(path, index=False)
            time.sleep(SLEEP_SECONDS)
            return df
        except Exception as e:  # network / rate limit / timeout
            last_err = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Failed to fetch {name} {season}: {last_err}")


def league_dash(season, measure, per_mode, rookie=False) -> LeagueDashPlayerStats:
    kwargs = dict(
        season=season,
        season_type_all_star="Regular Season",
        measure_type_detailed_defense=measure,
        per_mode_detailed=per_mode,
        timeout=TIMEOUT,
    )
    if rookie:
        kwargs["player_experience_nullable"] = "Rookie"
    return LeagueDashPlayerStats(**kwargs)


def load_first_seasons(latest_start_year: int) -> dict:
    """PLAYER_ID -> start year of the player's first NBA season (FROM_YEAR).

    One league-wide call. A player is a rookie in season Y iff FROM_YEAR == Y,
    which avoids relying on the API's 'Rookie' experience filter.
    """
    s = season_str(latest_start_year)
    df = fetch(
        "common_all_players", "all",
        lambda: CommonAllPlayers(
            is_only_current_season=0, league_id="00", season=s, timeout=TIMEOUT
        ),
    )
    first = pd.to_numeric(df["FROM_YEAR"], errors="coerce")
    return dict(zip(df["PERSON_ID"], first))


# --------------------------------------------------------------------------- #
# Frame cleaning / merging
# --------------------------------------------------------------------------- #
def clean_base(df: pd.DataFrame) -> pd.DataFrame:
    drop = [
        c for c in df.columns
        if c.endswith("_RANK") or "FANTASY" in c or c in {"NICKNAME", "CFID", "CFPARAMS"}
    ]
    return df.drop(columns=drop)


def secondary(df: pd.DataFrame, key="PLAYER_ID", suffix="", prefix="") -> pd.DataFrame:
    """Keep key + numeric stat columns only, drop shared id-ish columns, rename."""
    df = df.copy()
    if key not in df.columns and "CLOSE_DEF_PERSON_ID" in df.columns:
        df = df.rename(columns={"CLOSE_DEF_PERSON_ID": key})
    df = clean_base(df)
    keep = [key] + [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != key and c not in SHARED_DROP
    ]
    df = df[keep].drop_duplicates(subset=key)
    df = df.rename(columns={c: f"{prefix}{c}{suffix}" for c in df.columns if c != key})
    return df


def merge_new_cols(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Left-merge, skipping columns the base frame already has."""
    other = other[[c for c in other.columns if c == "PLAYER_ID" or c not in base.columns]]
    return base.merge(other, on="PLAYER_ID", how="left")


# --------------------------------------------------------------------------- #
# Season build
# --------------------------------------------------------------------------- #
def add_league_relative(df: pd.DataFrame) -> pd.DataFrame:
    w = df["MIN_TOTAL"]
    new_cols = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in REL_EXCLUDE or col.endswith("_REL"):
            continue
        if any(s in col for s in REL_EXCLUDE_SUBSTR):
            continue
        mask = df[col].notna() & (w > 0)
        if not mask.any():
            continue
        avg = (df.loc[mask, col] * w[mask]).sum() / w[mask].sum()
        if abs(avg) < 1e-9:
            continue
        new_cols[f"{col}_REL"] = df[col] / avg
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def build_season(start_year: int, include_tracking: bool, first_year: dict) -> pd.DataFrame:
    s = season_str(start_year)
    print(f"  {s}")

    base = fetch("base_pergame", s, lambda: league_dash(s, "Base", "PerGame"))
    per100 = fetch("base_per100", s, lambda: league_dash(s, "Base", "Per100Possessions"))
    adv = fetch("advanced", s, lambda: league_dash(s, "Advanced", "PerGame"))
    dfn = fetch("defense", s, lambda: league_dash(s, "Defense", "PerGame"))
    rook = fetch("rookie_ids", s, lambda: league_dash(s, "Base", "PerGame", rookie=True))

    df = clean_base(base)
    df = df.merge(secondary(per100, suffix="_P100"), on="PLAYER_ID", how="left")
    df = merge_new_cols(df, secondary(adv))
    df = merge_new_cols(df, secondary(dfn))

    if include_tracking:
        if start_year >= PT_DEFEND_FIRST:
            for cat, tag in [("Overall", "DEFTRK_ALL_"), ("Less Than 6Ft", "DEFTRK_RIM_")]:
                name = "ptdefend_" + cat.replace(" ", "")
                d = fetch(
                    name, s,
                    lambda cat=cat: LeagueDashPtDefend(
                        season=s,
                        season_type_all_star="Regular Season",
                        defense_category=cat,
                        per_mode_simple="PerGame",
                        timeout=TIMEOUT,
                    ),
                )
                df = df.merge(secondary(d, prefix=tag), on="PLAYER_ID", how="left")
        if start_year >= HUSTLE_FIRST:
            h = fetch(
                "hustle", s,
                lambda: LeagueHustleStatsPlayer(
                    season=s,
                    season_type_all_star="Regular Season",
                    per_mode_time="PerGame",
                    timeout=TIMEOUT,
                ),
            )
            df = df.merge(secondary(h, prefix="HUSTLE_"), on="PLAYER_ID", how="left")

    # Derived columns
    df["MIN_TOTAL"] = df["GP"] * df["MIN"]
    df["FG3A_RATE"] = df["FG3A"] / df["FGA"].replace(0, np.nan)   # 3PA / FGA
    df["FTA_RATE"] = df["FTA"] / df["FGA"].replace(0, np.nan)     # FTA / FGA

    # League-relative ratios use ALL players, so compute before filtering to rookies.
    df = add_league_relative(df)

    df.insert(0, "SEASON", s)
    # Rookie = first NBA season equals this season. The API's own rookie flag is
    # kept only as a diagnostic column; it is not used for filtering.
    df["API_ROOKIE_FLAG"] = df["PLAYER_ID"].isin(set(rook["PLAYER_ID"])).astype(int)
    df["FIRST_NBA_SEASON"] = df["PLAYER_ID"].map(first_year)
    df["IS_ROOKIE"] = (df["FIRST_NBA_SEASON"] == start_year).astype(int)
    return df


def main():
    default_end = last_completed_season_start(dt.date.today())
    p = argparse.ArgumentParser()
    p.add_argument("--start-season", type=int, default=FIRST_SEASON_START,
                   help="start year of first season, e.g. 1996 for 1996-97")
    p.add_argument("--end-season", type=int, default=default_end,
                   help="start year of last season, e.g. 2025 for 2025-26")
    p.add_argument("--no-tracking", action="store_true",
                   help="skip tracking-defense and hustle stats")
    p.add_argument("--all-players", action="store_true",
                   help="keep non-rookies in the output too")
    args = p.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    first_year = load_first_seasons(max(args.end_season, default_end))

    frames = []
    print("Fetching seasons:")
    for y in range(args.start_season, args.end_season + 1):
        frames.append(
            build_season(y, include_tracking=not args.no_tracking, first_year=first_year)
        )

    out = pd.concat(frames, ignore_index=True)

    # Diagnostics on the rookie definition
    n_missing = int(out["FIRST_NBA_SEASON"].isna().sum())
    n_disagree = int((out["IS_ROOKIE"] != out["API_ROOKIE_FLAG"]).sum())
    print(f"Rows with no FROM_YEAR match: {n_missing}")
    print(f"Rows where API rookie flag disagrees with first-season rule: {n_disagree}")

    if not args.all_players:
        out = out[out["IS_ROOKIE"] == 1]
    out = out.sort_values(["SEASON", "PLAYER_NAME"]).reset_index(drop=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(out)} rows x {out.shape[1]} columns to {OUT_PATH}")


if __name__ == "__main__":
    main()

"""
check_player.py

Writes a one-row CSV for a single PLAYER_ID + SEASON with exactly the same
columns (and values) that csvBuilder.py puts in rookie_stats.csv, so you can
compare against real rookie stats and paste in corrections.

Needs csvBuilder.py in the same folder (works with the original or the updated version). Uses the same raw cache in data/raw,
so it is fast after the first run for a season. (For an in-progress season,
delete that season's files in data/raw first if you want fresh numbers.)

Interactive (loops until you press Enter on a blank PLAYER_ID):
    python check_player.py

One-shot:
    python check_player.py --player-id 893 --season 1996-97
    python check_player.py --player-id 893 --season 1996

Tracking-defense (2013-14+) and hustle (2015-16+) columns are filled in
automatically where they exist and left blank for earlier seasons. The output
columns are matched to data/rookie_stats.csv when that file is present.

Output: data/manual_check/<PLAYER_ID>_<SEASON>.csv
"""

import argparse
import datetime as dt
import inspect

import pandas as pd

import csvBuilder as bd

OUT_DIR = bd.DATA_DIR / "manual_check"


# Works with both versions of csvBuilder.py:
#   new: build_season(start_year, include_tracking, first_year) + load_first_seasons()
#   old: build_season(start_year, include_tracking), rookie flag straight from the API
HAS_FIRST_YEAR = "first_year" in inspect.signature(bd.build_season).parameters


def build_season_compat(season: int, first_year_for):
    if HAS_FIRST_YEAR:
        return bd.build_season(season, include_tracking=True, first_year=first_year_for(season))
    return bd.build_season(season, include_tracking=True)


def parse_season(text: str) -> int:
    """Accept '1996-97' or '1996' and return the start year."""
    return int(text.strip().split("-")[0])


def load_template_cols():
    """Column list (and order) of the main CSV, so the one-row file matches it."""
    if bd.OUT_PATH.exists():
        return list(pd.read_csv(bd.OUT_PATH, nrows=0).columns)
    print(f"{bd.OUT_PATH} not found; using csvBuilder.py's column order for this row.")
    return None


def note_tracking(season: int):
    unavailable = []
    if season < bd.PT_DEFEND_FIRST:
        unavailable.append(f"tracking defense (DEFTRK_*, starts {bd.season_str(bd.PT_DEFEND_FIRST)})")
    if season < bd.HUSTLE_FIRST:
        unavailable.append(f"hustle (HUSTLE_*, starts {bd.season_str(bd.HUSTLE_FIRST)})")
    if unavailable:
        print("Not available for this season, left blank: " + "; ".join(unavailable))


def get_row(player_id: int, season: int, cache: dict, first_year_for, template_cols):
    note_tracking(season)
    if season not in cache:
        cache[season] = build_season_compat(season, first_year_for)
    df = cache[season]
    row = df[df["PLAYER_ID"] == player_id]
    if row.empty:
        print(f"No row for PLAYER_ID {player_id} in {bd.season_str(season)}.")
        return None

    row = row.iloc[[0]]
    if template_cols is not None:
        dropped = [c for c in row.columns if c not in template_cols]
        row = row.reindex(columns=template_cols)  # missing columns become blank
        if dropped:
            print(f"Note: columns not in {bd.OUT_PATH.name} were left out: {', '.join(dropped)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{player_id}_{bd.season_str(season)}.csv"
    row.to_csv(path, index=False)

    name = row["PLAYER_NAME"].iloc[0]
    flag = "rookie" if row["IS_ROOKIE"].iloc[0] == 1 else "NOT flagged as rookie"
    print(f"{name} ({bd.season_str(season)}, {flag}) -> {path}")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--player-id", type=int)
    p.add_argument("--season", help="e.g. 1996-97 or 1996")
    args = p.parse_args()

    default_end = bd.last_completed_season_start(dt.date.today())
    cache: dict = {}
    first_year_cache: dict = {}

    def first_year_for(season: int) -> dict:
        key = max(season, default_end)
        if key not in first_year_cache:
            first_year_cache[key] = bd.load_first_seasons(key)
        return first_year_cache[key]

    template_cols = load_template_cols()

    # One-shot mode
    if args.player_id is not None and args.season:
        season = parse_season(args.season)
        get_row(args.player_id, season, cache, first_year_for, template_cols)
        return

    # Interactive mode
    while True:
        pid_text = input("PLAYER_ID (blank to quit): ").strip()
        if not pid_text:
            break
        try:
            player_id = int(pid_text)
            season = parse_season(input("SEASON (e.g. 1996-97 or 1996): "))
        except ValueError:
            print("Please enter a numeric PLAYER_ID and a season like 1996-97.")
            continue
        if season < bd.FIRST_SEASON_START:
            print(f"Seasons before {bd.season_str(bd.FIRST_SEASON_START)} are not available.")
            continue
        get_row(player_id, season, cache, first_year_for, template_cols)


if __name__ == "__main__":
    main()

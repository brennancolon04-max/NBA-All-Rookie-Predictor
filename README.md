# NBA All-Rookie Predictor

Predict which NBA rookies make the all-rookie teams, two ways:

- **Binary classification** - was the rookie on an all-rookie team?
- **Vote share regression** - what share of the all-rookie vote did the rookie get?

A menu-driven script lets you test eleven methods, save the ones you like, and score the
current rookie class with them. Player stats come from [`nba_api`](https://github.com/swar/nba_api).

## Quick start

```bash
pip install -r requirements.txt
python allRookieModels.py
```

The labeled dataset is included at `data/allRookieVotes.csv` (30 rookie classes, 1996-97 through
2025-26). Menu options:

1. **Test methods** - choose binary or vote share, pick methods, optionally tune hyperparameters
   with cross-validation, evaluate on a holdout of recent seasons or with season-grouped k-fold,
   choose which scores to see, and optionally make graphs and feature importance. Results are
   written to `results/`.
2. **Train and save models** - fit on every labeled season and save to `models/`.
3. **Predict current rookies** - choose binary or share, choose which algorithms, and get the
   top 15 current rookies (plus an average-rank ensemble when you pick several models).

## Methods

Linear Regression, KNN, LASSO, LDA, RDA, SVM, neural network, Random Forest, XGBoost, LightGBM
and BART.

| Method | Binary task | Vote-share task |
|---|---|---|
| Linear Regression | unpenalized logistic regression | OLS |
| LASSO | L1 logistic regression | LASSO |
| LDA, RDA | yes (RDA = regularized QDA) | not applicable (classifiers) |
| KNN, SVM, neural network, Random Forest, XGBoost, LightGBM, BART | classifier | regressor |

XGBoost and LightGBM need `pip install xgboost lightgbm`. BART needs `pip install pymc pymc-bart`,
is slow, and may lag behind the newest Python version; the menu marks uninstalled methods.

Every model sits behind the same preprocessing, fit on training data only: infinities to missing,
median imputation, winsorizing at the 1st/99th percentile, removal of near-duplicate features
(|correlation| above 0.9, or 0.99 for tree models), and standardization.

## Evaluation

- **Binary:** ROC AUC, average precision, log loss, Brier score, precision/recall/F1 at 0.5 with
  confusion counts, and season-aware top-n precision.
- **Vote share:** RMSE, MAE, R-squared, Spearman correlation (pooled and per season), AUC of the
  predicted share against the all-rookie label, and top-n precision.
- **Season-aware top-n:** all-rookie teams do not always have 10 players, so each season picks the
  top n players where n is that season's real team size.
- **Graphs (optional):** ROC curves, precision-recall curves, calibration plot, predicted vs actual
  vote share, and top-n precision by season.
- **Feature importance (optional):** built-in (coefficients or tree importances) and permutation
  importance on held-out data. Saved to `results/plots/` and as a CSV.

## Predicting the current rookie class

The season is still in progress, so counting totals are projected to 82 games from the fraction of
the team's games a player has played: projected GP = (player GP / team GP) x 82, so 8 of 16 team
games becomes 41. Season-total columns (GP, W, L, minutes, possessions, double-doubles,
triple-doubles) are scaled, and the league-relative columns are recomputed from the projected
totals. Current-season data is refetched on every run. This option needs internet access.

## Rebuilding the data

```bash
python csvBuilder.py                      # stats for every rookie class -> data/rookie_stats.csv
python csvBuilder.py --start-season 2005  # a narrower range
python csvBuilder.py --no-tracking        # skip tracking-defense and hustle stats
python playerStatFinder.py                # one-row CSV for a PLAYER_ID + SEASON, to spot-check values
```

`csvBuilder.py` pulls per-game, per-100-possession, advanced and defensive stats (plus tracking
defense and hustle stats where available) and adds league-relative `_REL` columns: each stat
divided by that season's minutes-weighted league average. Rookie status comes from each player's
first NBA season. Raw API responses are cached in `data/raw/`.

The NBA API has no all-rookie information, so `TARGET_ALL_ROOKIE` (0/1) and `TARGET_VOTE_SHARE`
were added by hand from Basketball-Reference. To use your own labels, add those two columns to
`rookie_stats.csv`, save it as `data/allRookieVotes.csv`, and run the menu script.

## Files

| File | Purpose |
|---|---|
| `allRookieModels.py` | Menu: test, train/save, predict current rookies |
| `modelZoo.py` | Preprocessing, the eleven models, tuning grids, save/load |
| `evaluation.py` | Metrics for the binary and vote-share tasks |
| `reporting.py` | Graphs and feature importance |
| `currentRookies.py` | Fetch the current season, project to 82 games, rank rookies |
| `csvBuilder.py` | Build the stats CSV from `nba_api` |
| `playerStatFinder.py` | Spot-check a single player-season |

## Data notes

Stats come from stats.nba.com through `nba_api`; all-rookie results and vote shares were compiled
from Basketball-Reference. Check those sites' terms before reusing the data beyond personal or
educational use. Some columns (tracking and hustle stats) only exist for recent seasons and are
left out of the models by default.

## License

MIT - see `LICENSE`.

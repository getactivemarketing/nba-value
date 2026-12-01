# Experiment spec: does a rising shot-attempt trend predict unders beyond the closing price?

Status: FROZEN, approved by Samir 2026-12-01, before any holdout game. Offline only.

## Origin (burned)
Best of 11 features tried on 2026-10-20..11-30 after seeing RotoBot's chart: -1.96 pts (SE 0.69) of over hit rate per SD
of trend, 14,031 main lines, t -2.8. Selected after the fact and not significant after 11 tests: expect it to shrink.

## Mechanism
Books and bettors overreact to a short run of high volume. New information vs the model: none is used today.

## Definition (fixed)
- trend = mean FGA of the player's last 5 played games minus mean FGA over all the player's prior 2026-27 games
  (2026-10-20 on, minutes > 0), strictly before the game's ET date; at least 5 prior games. Source edge_player_games.
- z = (trend - 0.2495) / 1.2502 (development mean and SD).
- Row: one line per (event, market, player), the line whose closing consensus is nearest 0.5; >= 3 books, >= 1 sharp;
  quotes in edge_quotes seen 0-30 min before tip; pair hold <= 10%; power devig with current weights; DFS excluded.
  Grade from box scores: player minutes > 0, no push. All 8 NBA prop markets pooled.

## Holdout and metric
ET slates 2026-12-02..2027-01-31. One look, 2027-02-02. Minimum 14,000 rows; if short, report INCONCLUSIVE.
Primary: slope of (over - closing fair) on z, game-clustered SE, two-sided 95% CI.
Secondary, reported: unders when trend >= +1.20 (dev 80th pct) at the best non-exchange closing price, ROI and CI.
## Decision
- KEEP (as a candidate for live design, a new spec): slope <= -0.8 pts AND CI upper bound < 0 AND secondary ROI > 0.
- REJECT: CI lower bound > -0.8 pts, or slope >= 0. Otherwise INCONCLUSIVE.
No other trend windows, markets or thresholds. A market split may be reported but cannot rescue a failed test.
Slope reported in percentage points per SD. Expected SE about 0.5 pts, so a true effect of about -1.0 or stronger is detectable.

## Leakage and limits
Box scores can be corrected later: features come from data available at analysis, not a pregame snapshot (small known risk).
Closing prices are not necessarily fillable. Beating the close is not proof of profit.
Three December experiments run together (shrink, recheck, this). Each has one primary metric; with three tests at 5%,
at least one false positive has roughly a 14% chance. A lone marginal pass is treated as weak evidence.

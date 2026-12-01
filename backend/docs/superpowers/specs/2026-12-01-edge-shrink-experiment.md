# Experiment spec: is the pick-time edge overstated, and does shrinking it help?

Status: FROZEN, approved by Samir 2026-12-01, before any holdout game. Model: NBA props, non-exchange books.

## Data split
- Development (A): 2026-10-20..11-10. Validation (B): 11-11..11-30. BOTH ARE BURNED: examined many times
  (exchange hide, form flag, Top 5 rules, matchup gate, 11-22 timing study, this audit). No profit claim from them.
- 12-01 is excluded (part-observed). Holdout: ET slates 2026-12-02..12-31. Do not compute results by variant before 2027-01-02.
  Normal operations (recaps, the public record) continue and are not a variant comparison.
- The Tonight's Picks 150-pick checkpoint is a separate, already registered test and is not changed here.

## Hypothesis and mechanism
At first sight a flagged price is partly a consensus error (winner's curse). On A+B the consensus moved against the pick
by 0.44 pts (SE 0.03) by close: overs 0.83, unders 0.21. Shrinking the edge should remove that bias.

## Variants (no new data; offline only; live code unchanged)
q = 1/decimal price. fair' = q + k*(fair-q); EV' = fair'*decimal - 1; bet if EV' >= 2%.
- A: k = 1 (current).
- B: k_over = 0.605, k_under = 0.869 (fit on period A only, frozen).
- C (control): k = 1, higher EV cutoff equal to 2%/0.770 = 2.6%, i.e. "just raise the threshold".
Unit: earliest non-exchange row per (event, market, player, side, line). Identical candidate rows for all variants.
Exclude first_seen_at >= tip. Price = logged first-seen price (a price observed by the poller, not a verified fill).

## Primary metric
Absolute pick-to-close bias, |mean(closing fair - fair')|, by side, over ALL candidates with a close.
Uncertainty: game-clustered bootstrap, 95% CI. Close excludes the pick's own book.
## Secondary (reported, and vetoes only)
RMSE to close; CLV of selected bets; hit rate minus fair'; ROI; same on one bet per player-game; the same for bets
alive >= 5 minutes (last_seen - first_seen; approximate, polls are 2-15 min apart).

## Decision
KEEP B if ALL: bias <= 0.35 pts on each side; RMSE below A with the CI of the difference excluding 0; CLV of selected
bets at least that of C minus 0.05; and ROI not more than 2 pts below A.
If B fails only the comparison with C, raise the cutoff instead (simpler). Otherwise REJECT.
Minimum sample: 4,000 candidates with a close; if short, extend to 2027-01-15 once, then decide.
KEEP means "probabilities are more honest". It is NOT evidence of higher profit.
Stop rule: if rejected, no further shrink/threshold variants on this data. One look only, no re-fit, no subgroups added.

## Leakage and limits
fair, price and books are logged at first sight (ON CONFLICT does not overwrite them), so inputs are pre-game.
closing_fair_prob/last_seen_at are outcomes: never usable for selection (a 5-minute re-check is usable only at T+5).
~41% of bets have no close; their calibration cannot be checked against one. Realized results still cover them.
Fills, limits and stale links are unobserved: executable profit cannot be claimed.
Multiple tests: 3 variants, one primary metric. Expected pre-test result (A->B): bias -0.48 -> -0.06, RMSE 2.865 -> 2.815,
CLV 1.34 -> 1.79 (single-k control 1.73), ROI not distinguishable.

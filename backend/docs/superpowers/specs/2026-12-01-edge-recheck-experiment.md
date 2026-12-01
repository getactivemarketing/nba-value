# Experiment spec: is the edge still there when a person could actually bet it?

Status: FROZEN, approved by Samir 2026-12-01. Separate from the frozen shrink experiment.

## Why passive logging is needed
edge_opportunities keeps only first_seen and last_seen. History pruning keeps only the first and last price per key,
so fair price and EV at a 5-minute recheck cannot be rebuilt later. Data before deploy cannot answer this question.

## Proposed change (observe only)
New table edge_rechecks, one row per opportunity (NBA props, non-exchange): opportunity_id (PK), checked_at,
still_offered (same book, line and side quoted at the check, at any price), price_at_check, fair_prob, ev.
After each reprice, for opportunities with age >= 5 min and no row yet: write one row from the quotes just polled.
Write only on a real poll of that event's props after first_seen + 5 min; never on cached quotes; never after tip.
Book pulled the line, or the fair price went thin: still_offered=false / ev NULL, still recorded.
No extra Odds API calls. No change to picks, board, posts, or EV. A failure must not break the tick
(own transaction, caught and logged). About 1k small rows/day.
Poll spacing is 2-15 min, so the actual check lands about 5 to 20 min after first sight; report it by checked_at delay.

## Variants (identical opportunities, earliest row per event/market/player/side/line)
A: bet at first sight (current). B: bet only if still offered AND price_at_check is the logged price or better AND
ev >= 2% at the check, at price_at_check. All variants use only rows whose check came 5 to 30 min after first sight. C: rejected by B (what the filter removes).

## Window and decision
Starts the first full ET slate after deploy; ends 2027-01-31. One look, 2027-02-02. No interim results by variant.
Primary: ROI of B, game-clustered 95% CI. Secondary: CLV of B re-based to the check, hit minus fair at check, B minus A.
- USABLE: B lower bound > 0.
- NOT USABLE: B upper bound < +1.0%.
- Otherwise INCONCLUSIVE: report that, no extension, no subgroup rescue.
Power: expect ~20k B bets, SE ~0.8 pts, so only a true ROI of about +2.3% or more is reliably provable.
Development estimate for the rough proxy was +1.4% (SE 1.0), so INCONCLUSIVE is a likely outcome. Stated in advance.

## Limits
Still offered is not the same as filled: limits and account restrictions stay unobserved.
Any change to src/edge engine/config/opportunities in the window must be logged here; it may void the test.

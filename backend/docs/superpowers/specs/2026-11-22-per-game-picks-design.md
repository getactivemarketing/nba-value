# Tonight's Picks: one pick per game, locked per tip wave

Date: 2026-11-22. Replaces the nightly Top 5 (spec 2026-11-11, `src/edge/nightly.py`).

## Why

The Top 5 went 12-26 (-8u on 32 picks by 11-18, 1-5 since). Grading was verified (53 legs, 0 mismatches
against box scores). The cause is how the card picks, not the board:

- It locks once, an hour before the slate's **first** tip, and takes the 5 best edges on the whole slate.
  Most picks are made 2-8 hours before their own game, often on prices that last minutes.
- Replaying that rule over 28 nights (126 picks): 57 wins vs 60.9 expected, ROI -0.2%.
- Taking **each game's best bet an hour before that game's own tip** (202 games since 10-20): hit 52.0% vs
  49.7% expected, ROI +11.5%. Rows alive at lock for games 3h+ later: +1.3% ROI vs +7.7% for games ~1h later.

These were found after the fact, by slicing the data many ways. The new card is a test, judged by the
checkpoint below, not a proven fix.

Samir chose (2026-11-22) option A: one pick per game for every game, grouped by tip time, each group locked an
hour before its first tip and posted as one card. Hit rate still matters to him (2026-11-19): keep the
"likely winners first" ranking.

## Goals

- Every game on the slate gets one pick (when one qualifies), locked 60-120 minutes before its own tip.
- One X post per tip wave, and one nightly recap of every pick and blind play, wins and losses.
- The site shows tonight's picks as they lock, and when the next wave locks.

Non-goals: changing the board, fair price, grading or CLV; NFL picks (NBA only, as today).

Anti-goals: a record that hides the old Top 5's losses; a pick for a game that already started; more X posts
than the existing caps allow (25/day, 6/hour); posting only wins.

## Approaches considered

- **A. One pick per game, every game, locked per tip wave (chosen).** Matches the evidence (per-game pick at
  ~T-60). The "Top 5" name goes away; 2-4 posts on a typical night.
- B. Keep 5 picks, locked per game: the first 5 games to tip get picks. Rejected: which games get picks
  depends on tip order, not value.
- C. Per-game lock on the site only, X keeps one post at the first lock. Rejected: late games' picks never
  reach X.

## Design

### Waves

Sort the ET day's games (status <> 'unavailable') by tip. A wave starts at the earliest game not yet in a wave
and takes every game tipping less than 60 minutes after that first tip. Wave lock = first tip - 60 minutes, so
every pick locks 60-120 minutes before its game. Waves are numbered 0, 1, 2... in tip order.

Waves are recomputed from the current schedule on every tick; games already locked keep their stored wave.
(Builder's call: if a tip moves after its wave locked, the pick stays as locked.)

Example 2026-11-18: 7:10-7:42 PM (6 games, lock 6:10 PM), 8:11-8:12 PM (3 games, lock 7:11 PM),
9:48-10:11 PM (3 games, lock 8:48 PM).

### The pick per game

At a wave's lock, for each game in the wave: the best row from `top5_eligible` (5+ books, not verify, not cold,
fair >= 0.50, edge <= 10%), ranked 55%+ first then by edge (`_likely_first`). Players with a blind play today
and players already picked tonight are skipped. No qualifying row: no pick for that game.

A game with no qualifying row at its wave's lock gets no pick that night; it is not retried later, so no pick
locks inside an hour of tip. Wave locks are recorded on their own (a row per locked wave, e.g. table
`edge_nightly_waves (sport, slate_date, wave, first_tip, locked_at, event_ids)`), not inferred from legs, so a
game with no pick never forms a new late wave. If the worker was down at a wave's lock time, it locks late
only while the wave's games are still 30+ minutes from tip; games inside 30 minutes get no pick.

### Parlay

At each wave lock, if tonight has no parlay yet, try `best_parlay` over that wave's eligible rows (3+ legs at
one book, one per game). So the parlay comes from the first wave with 3+ games that can fill it.

### Storage

`edge_nightly_legs` gains `wave INT` (NULL for legacy rows). `rank` stays unique per (sport, slate_date, kind)
and continues across waves (wave 0 ranks 0..k, wave 1 continues). Lock-safe `ADD COLUMN IF NOT EXISTS` in the
existing startup migration path.

### X posts (social runner)

Samir chose (2026-11-22): a nightly recap, plus receipts for winning blind plays.

- `value` becomes one post per wave: key `value:{sport}:{slate}:{wave}`, posted after that wave locks, with the
  existing 10-minute lead check on that wave's legs. One post per wave, even if the wave locked late.
- Card title "TONIGHT'S PICKS · {time} GAMES". Over 5 legs: split into images of 5 rows each, in one post.
- Text: "💰 Tonight's picks: {time} ET games (NBA)" + the existing body and link.
- **New: nightly recap** (kind `recap`, key `recap:{sport}:{slate}`): one post after every game with a posted
  pick or blind play is final (same verified-final check as today's finals). Card lists every posted pick and
  blind play with its result (W/L/P/VOID), and the night's totals for picks and for blind plays separately
  (record + units). Losses shown the same as wins. Over ~10 rows: split images.
- **Receipts:** only for winning blind plays (existing blind receipt). Per-pick "value" receipts stop.
- **Finals:** per-game final posts stop (the recap replaces them).
- Typical big night: cheat sheet 1 + blind 3 + waves ~4 + recap 1 + blind receipts ~2 = ~11 posts.
- Blind plays skip players already picked tonight, plus the likely pick for each game not yet locked
  (best `top5_eligible` row per game).
- Legacy rows (`wave` NULL) and old Top 5 post keys are left as they are; nothing new is posted for slates
  before the switch.

### Site (`NightlyCard`, `GET /edge/nightly`)

- Title "Tonight's Picks". Description: one pick per game, locked an hour before tip, likely winners first.
- Tonight: locked picks grouped by wave, each with its lock time; then "Next picks lock at {time}" while waves
  remain.
- API `tonight` gains `waves: [{wave, locks_at, legs}]` and `next_lock_at`; `top` stays as the flat list.

### Record

The new record starts with the first slate the new code locks (`PICKS_SINCE`, set at deploy; if part of that
day already locked as a Top 5, the new record starts the next day). The parlay record restarts too.
The old Top 5 record (picks and parlays, 2026-11-12 through the last Top 5 slate) is frozen and shown as its own
line on the site next to the new one, so its losses stay visible after they leave the 30-day window.
(Claude's call, in line with the anti-goal.)

## Checkpoint (decided now, before results)

After 150 graded picks: keep the per-game card if it beats the close on average (CLV > 0) and ROI >= 0.
Otherwise revisit. Hit rate is reported next to the model's expected hit rate. This is a query run at the
checkpoint (CLV of the matching `edge_opportunities` row at the pick's book and price), not a site feature.

## Left to the builder

Exact wave boundary at 60 minutes (strictly less than); image split layout; copy wording within the lines above.

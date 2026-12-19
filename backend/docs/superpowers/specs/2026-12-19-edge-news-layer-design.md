# Edge news layer: injuries, lineups and who picks up the minutes

Status: APPROVED to build by Samir 2026-12-19 ("we should start right away, lets go for it").
Changes real picks (Tonight's Picks, blind plays) from deploy, not from 2027-02-01.

## Why

Edge reads prices only. It cannot see who is in, out or starting, so (a) it bets prices that are
stale because news just broke (adverse selection: the market drifts ~0.44 pts against our picks
by close, 12-01 audit), and (b) it never goes after the players who gain when a teammate sits.
Picks lock 60 min before a wave's first tip, before final injury statuses and starting lineups
(~30 min before tip). Picks made closer to their own tip did better (11-22 review: +7.7% ROI ~1 h
out vs +1.3% at 3 h+; best pick per game at its own T-60: +11.5%). All after-the-fact findings.

## Goals

1. Know, per game, who is out / doubtful / questionable / probable and who starts, with timestamps.
2. Never post a pick on a player whose status, or a rotation teammate's status, changed after the
   price we are betting was seen. Never post a pick on a player not yet confirmed to play.
3. Estimate how a teammate's absence or a new starter changes each player's minutes and stats,
   from this season's box scores, and use it to find and rank props the books have not caught up on.
4. Show the news on pick cards and board rows (who is out on each team, "starting tonight").

## Non-goals / anti-goals

- Not a from-scratch player projection model replacing the market consensus.
- Phase 1 and 2 do NOT change the engine's fair price (`engine/config/opportunities/quotes.py`,
  `edge_*` settings stay as they are), so the board and the December experiments are untouched.
  Changing fair price (phase 3) requires Samir's word logged in the experiment specs and the
  freeze guards are never bypassed.
- Failure even if it "works": a news boost that only agrees with lines that already moved (no
  edge, just a higher-looking card), or picks that vanish because a feed is down (fail open on
  the board, fail closed on picks: no confirmed status, no pick).

## Data sources (verified 2026-12-19)

- BallDontLie `/v1/player_injuries` (our plan: 200 OK): status, return date, report text naming
  the game. Snapshot only, so we keep our own history (first seen / changed at).
- BallDontLie `lineups` and `box_scores/live`: 401 on our plan. Not used.
- ESPN public summary (`site.api.espn.com/.../nba/summary?event=`): per player `starter`,
  `didNotPlay`, `reason`, minutes and stats for finished games; injuries list. Used to backfill
  starters and absences for 2026-27 and, if ESPN posts starters pre-tip, for live lineups
  (to verify on a live slate; fallback: the official NBA starting lineups feed).

## Approaches considered

- A. Protection only (veto stale/uncertain picks, lock later). Cheap, safe, no upside capture.
- B. Protection + teammate-absence ("usage") model that ranks/finds news-driven picks, proven by
  backtest before it ranks live picks. **Chosen.** Captures upside without touching fair price.
- C. Fold news straight into the engine's fair price. Most complete, but changes every board row,
  voids the experiments and can't be validated first. Later, as phase 3, if B proves out.

## Design

Phase 1 (live first): news feed and protection
- `edge_nba_status` history: (player, team, game, status, source, seen_at). BDL injuries polled
  every 5 min from 4 h before a slate's first tip until last tip; ESPN summary polled per game from
  T-60 for starters.
- Backfill `edge_nba_lineups` (game, player, starter, dnp, reason, minutes) from ESPN for every
  2026-27 game.
- Picks (nightly + blind): skip a player who is Out/Doubtful/Questionable/GTD; skip a prop whose
  price was observed before the latest status change of that player or a rotation teammate
  (rotation = top 8 by minutes over last 10). Per-game lock moves from wave first tip -60 to
  first tip -30, after official statuses (late lock rules unchanged).
- API: `news` block per game on /edge/nightly, /edge/ev rows (outs per team, "starting").

Phase 2 (ranking, after backtest): teammate-absence model
- From box scores + backfilled absences: for player P and rotation teammate T, P's minutes and
  per-minute stats in games T missed vs played (min sample, shrunk toward position-group average).
  Starter promotion: bench player listed as starter -> starter-minutes baseline.
- Projected mean -> probability over the line (player's own distribution) -> "news edge" vs fair.
- Backtest 2026-10-20..12-18 on graded board picks: does news edge predict result beyond the close?
  Ranks live picks only if it does (pre-registered: ROI and CLV of news-flagged vs rest).
- If proven: on a status change, repoll that game's props once (credit budget capped) to catch
  books that have not moved.

Phase 3 (later, needs logged OK): blend news edge into engine fair price.

## Left to the builder

Table names/indexes, ESPN event-id mapping to Odds API events (by teams + date), poll cadence
tuning, name matching (reuse `players.normalize_name` / `NAME_ALIASES`).

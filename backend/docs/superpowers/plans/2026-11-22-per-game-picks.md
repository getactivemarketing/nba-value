# Tonight's Picks (per-game, per-wave lock) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the nightly Top 5 with one pick per game, locked per tip wave an hour before the wave's first tip, posted to X per wave, with one nightly recap post replacing per-game finals and per-pick receipts.

**Architecture:** `src/edge/nightly.py` gains pure wave/pick functions and a per-wave `maybe_lock`; a new table `edge_nightly_waves` records each locked wave and `edge_nightly_legs` gains `wave`. The social runner posts one `value` per wave and a new `recap` kind; finals and value receipts stop. The API and `NightlyCard` show picks grouped by wave, the new record, and the frozen Top 5 record.

**Tech Stack:** Python 3.11, psycopg2, SQLAlchemy models + `create_all`, FastAPI, Pillow cards, React 18 + TypeScript.

**Spec:** `backend/docs/superpowers/specs/2026-11-22-per-game-picks-design.md`

## Global Constraints

- NBA only (`VALUE_SPORTS = {"nba"}`); NFL unchanged.
- Eligible rows: `nightly.top5_eligible` as it stands (5+ books, not verify, not cold, fair >= 0.50, ev <= 0.10); ranking `_likely_first` (55%+ first, then ev).
- Wave: games tipping strictly less than 60 minutes after the wave's first tip. Lock = first tip - 60 minutes.
- Late lock: only games 30+ minutes from tip (`LATE_LOCK_MIN_LEAD = timedelta(minutes=30)`); closer games get no pick.
- No retry: a game in a locked wave with no qualifying row gets no pick that night.
- Legacy rows: `wave IS NULL` = old Top 5. New rows always carry `wave`.
- X caps unchanged (25/day, 6/hour). Losses shown the same as wins.
- Test commands: `cd backend && /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m pytest <path> -q -p no:cacheprovider`. DB tests need the throwaway Postgres on port 55432 described in `CLAUDE.md` (`EDGE_TEST_DB_URL=postgresql://edge@127.0.0.1:55432/edgetest`).
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push; pushing is Task 8 with Samir's OK.

## Review Focus

1. A tip time that moves after its wave locked: the pick stays; the game is never put in a new wave (Task 3 test `test_locked_games_never_join_a_new_wave`).
2. Worker down through one or more wave locks: each overdue wave locks separately, games inside 30 minutes of tip get no pick, and a wave whose games are all inside 30 minutes still records a lock row (Task 3 test `test_late_lock_skips_games_inside_30_minutes`).
3. A game postponed after its pick locked: the recap must not wait forever; postponed/cancelled games' plays count as void (Task 7 test `test_recap_treats_postponed_games_as_void`).
4. A wave with zero picks: no value post for it, no crash, the next wave still numbers correctly (Task 6 test `test_empty_wave_posts_nothing`).
5. Games ending after midnight ET: the recap belongs to the slate of the tip date and still posts the next morning (Task 7 test `test_recap_after_midnight_uses_yesterdays_slate`).

---

### Task 1: Wave grouping and pick-per-game (pure)

**Files:**
- Modify: `backend/src/edge/nightly.py`
- Test: `backend/tests/unit/test_edge_nightly.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Wave: first_tip: datetime; lock_at: datetime; event_ids: tuple[str, ...]`
  - `WAVE_SPAN = timedelta(minutes=60)`, `LATE_LOCK_MIN_LEAD = timedelta(minutes=30)`
  - `waves(games: list[tuple[str, datetime]]) -> list[Wave]` — games = (event_id, tip); sorted by tip; lock_at = first_tip - LOCK_BEFORE_FIRST_TIP.
  - `pick_per_game(rows: list[dict], event_ids: set[str], skip_players: set[str]) -> list[dict]` — from `top5_eligible(rows)` restricted to `event_ids`, players not in `skip_players`; `one_per_game(..., n=len(event_ids), key=_likely_first)`.

- [ ] **Step 1: Write the failing tests**

```python
def _t(h, m):  # ET wall time on 2026-11-18 -> aware UTC
    return datetime(2026, 11, 18, h, m, tzinfo=ET).astimezone(timezone.utc)

def test_waves_group_games_tipping_within_an_hour_of_the_first():
    games = [("a", _t(19, 10)), ("b", _t(19, 42)), ("c", _t(20, 11)), ("d", _t(20, 12)), ("e", _t(21, 48)),
             ("f", _t(22, 11))]
    w = nightly.waves(games)
    assert [x.event_ids for x in w] == [("a", "b"), ("c", "d"), ("e", "f")]
    assert w[0].lock_at == _t(18, 10) and w[2].first_tip == _t(21, 48)

def test_a_game_exactly_an_hour_later_starts_the_next_wave():
    assert [x.event_ids for x in nightly.waves([("a", _t(19, 0)), ("b", _t(20, 0))])] == [("a",), ("b",)]

def test_pick_per_game_takes_each_games_best_and_skips_players():
    rows = [row("A", "g1", fair=0.52, ev=0.09), row("B", "g1", fair=0.58, ev=0.03),
            row("C", "g2", fair=0.60, ev=0.05), row("D", "g3", fair=0.60, ev=0.05)]
    picks = nightly.pick_per_game(rows, {"g1", "g2"}, skip_players={"C"})
    assert [r["player"] for r in picks] == ["B"]
```
(`ET` from `src.edge.players`; `row` is the existing helper in this file.)

- [ ] **Step 2: Run to verify they fail** — `... -m pytest tests/unit/test_edge_nightly.py -q -p no:cacheprovider` → FAIL (`waves` not defined).
- [ ] **Step 3: Implement `Wave`, `waves`, `pick_per_game` in `nightly.py`.**
- [ ] **Step 4: Run to verify they pass** — same command → all pass.
- [ ] **Step 5: Commit** — `feat(nightly): tip waves and one pick per game (pure)`.

### Task 2: Schema — `wave` column and `edge_nightly_waves`

**Files:**
- Modify: `backend/src/models/edge.py` (EdgeNightlyLeg + new EdgeNightlyWave), `backend/src/database.py` (`EDGE_COLUMN_MIGRATIONS`)
- Test: `backend/tests/integration/test_startup_migrations_db.py`

**Interfaces:**
- Produces:
  - `EdgeNightlyLeg.wave: Mapped[int | None] = mapped_column(Integer)`; `EDGE_COLUMN_MIGRATIONS` entry `("edge_nightly_legs", "wave", "INTEGER")`.
  - `class EdgeNightlyWave(Base)`: `__tablename__ = "edge_nightly_waves"`, unique `(sport, slate_date, wave)` named `uq_edge_nightly_waves`; columns `id BIGINT pk`, `sport String(8)`, `slate_date Date`, `wave Integer`, `first_tip DateTime(tz)`, `locked_at DateTime(tz)`, `event_ids JSONB` (list of str), `picks Integer`.

- [ ] **Step 1: Write the failing test** `test_nightly_wave_column_and_table_exist`: after the existing init helper runs, `information_schema.columns` has `("edge_nightly_legs", "wave")` and table `edge_nightly_waves` exists with the unique constraint.
- [ ] **Step 2: Run** — `EDGE_TEST_DB_URL=... -m pytest tests/integration/test_startup_migrations_db.py -q -p no:cacheprovider` → FAIL.
- [ ] **Step 3: Add the model column, the new model, and the migration entry.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `feat(nightly): wave column and edge_nightly_waves table`.

### Task 3: Per-wave `maybe_lock`

**Files:**
- Modify: `backend/src/edge/nightly.py` (`maybe_lock`, new `_games`, `_locked_waves`)
- Test: `backend/tests/integration/test_edge_store_db.py` (replace `test_nightly_locks_once_then_grades_from_logged_picks`; keep the blind-player test, adapted)

**Interfaces:**
- Consumes: `waves`, `pick_per_game`, `best_parlay`, `top5_eligible` (Task 1); tables (Task 2).
- Produces: `maybe_lock(conn, now: datetime, sport: SportConfig = NBA) -> int` (legs written this call). Wave number = count of waves already locked for (sport, slate). Ranks continue from `max(rank)+1` for kind `top`. Parlay legs: kind `parlay`, `wave` = the wave that built it, only if no parlay rows exist for the slate.

Algorithm (the part the tests don't determine): games = today's non-unavailable events not in any locked wave's `event_ids`; for each `Wave` from `waves(games)` with `lock_at <= now`, in tip order: keep games with `tip - now >= LATE_LOCK_MIN_LEAD` when `now > lock_at + 1 minute`, else all games; skip players = today's blind players (`_blind_players`) + players already in today's `top` legs; insert the `edge_nightly_waves` row (with the wave's full `event_ids`, even games dropped as too close, and `picks` count) and the legs in one transaction; recompute nothing for locked games.

- [ ] **Step 1: Write the failing DB tests:**
  - `test_each_wave_locks_an_hour_before_its_first_tip`: two waves (7:10 + 7:40, 9:00); at 6:09 → 0; at 6:10 → legs for both 7 PM games with `wave=0`; at 7:59 → 0; at 8:00 → the 9 PM game's leg with `wave=1`, `rank` continuing.
  - `test_a_game_with_no_qualifying_bet_is_not_retried`: wave locks with one game lacking eligible rows; add an eligible row later; next tick writes nothing for it.
  - `test_locked_games_never_join_a_new_wave`: after wave 0 locks, move one of its tips to +3h; no new wave forms for it.
  - `test_late_lock_skips_games_inside_30_minutes`: worker first ticks 20 minutes before wave 0's tips and 70 minutes before wave 1's; wave 0 gets a lock row with 0 picks; wave 1 locks normally as `wave=1`.
  - `test_parlay_comes_from_the_first_wave_that_can_fill_it`: wave 0 has 2 games, wave 1 has 3 at one book → parlay rows carry `wave=1`.
- [ ] **Step 2: Run** — `EDGE_TEST_DB_URL=... -m pytest tests/integration/test_edge_store_db.py -k nightly -q -p no:cacheprovider` → FAIL.
- [ ] **Step 3: Implement.** Update the module docstring to describe waves; delete `_locked` (unused).
- [ ] **Step 4: Run** the same command, then `tests/unit -q` → all pass.
- [ ] **Step 5: Commit** — `feat(nightly): lock one pick per game per tip wave`.

### Task 4: API — `nightly()` with waves and two records

**Files:**
- Modify: `backend/src/edge/nightly.py` (`nightly`, `_card`, `_record`)
- Test: `backend/tests/integration/test_edge_store_db.py`

**Interfaces:**
- Produces `nightly(conn, now, sport, days=30) -> dict` with:
  - `tonight`: `{slate_date, locked_at, top, parlay, waves: [{wave, locks_at, legs}]}` or None; `top` stays the flat list (all waves, rank order).
  - `next_lock_at`: ISO of the next unlocked wave's `lock_at` today, else None (replaces `locks_at`; keep `locks_at` = same value for the old frontend until Task 5 ships).
  - `record`: from rows with `wave IS NOT NULL` (all time, not the 30-day window), same shape as today.
  - `legacy_record`: same shape from rows with `wave IS NULL` (all time), plus `first`/`last` slate dates.
  - `history`: unchanged (30 days), each card gains `legacy: bool`.
- [ ] **Step 1: Failing test** `test_nightly_api_groups_waves_and_keeps_the_top5_record`: seed legacy legs (wave NULL, 1 win 2 losses) and new legs in 2 waves; assert `tonight.waves` lengths, `next_lock_at`, `record.top` counts only new legs, `legacy_record.top` = 1-2 with first/last dates.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `feat(nightly): API returns waves, next lock and the frozen Top 5 record`.

### Task 5: Site — `NightlyCard` → "Tonight's Picks"

**Files:**
- Modify: `frontend/src/types/edge.ts` (`NightlyCard`, `NightlyResponse`), `frontend/src/components/edge/NightlyCard.tsx`

**Interfaces:**
- Consumes Task 4's response. Types: `NightlyWave { wave: number; locks_at: string; legs: NightlyLeg[] }`; `NightlyCard.waves?: NightlyWave[]`, `legacy?: boolean`; `NightlyResponse.next_lock_at: string | null`, `legacy_record: Record & { first: string; last: string }`.

- [ ] **Step 1: Implement.** Title "Tonight's Picks". Description: "One pick per game, locked an hour before tip. Likely winners (55%+) first, 5+ books behind the price, no cold picks." Tonight: one table per wave headed "Locked {time}"; then "Next picks lock at {time}" when `next_lock_at`. Last slate fallback as today (label "Top 5 · {date}" when `legacy`). Record lines: "Record: picks W-L (units) · parlays …" and, below, "Top 5 (retired, {first}–{last}): W-L (units) · parlays …".
- [ ] **Step 2: Verify** — `cd frontend && npx tsc --noEmit && npm run build` → no errors.
- [ ] **Step 3: Commit** — `feat(site): Tonight's Picks card grouped by wave`.

### Task 6: Social — one value post per wave; finals and value receipts off; blind guess per game

**Files:**
- Modify: `backend/src/edge/social/runner.py` (`_top_legs`, `value`, `blind`, `receipts`, `_receipt_candidates`), `backend/src/edge/social/cards.py` (`render_value`), `backend/src/edge/social/content.py` (`value_text`), `backend/src/config.py` (`social_kinds` default)
- Test: `backend/tests/unit/test_social_runner.py`, `backend/tests/unit/test_social_cards.py`, `backend/tests/unit/test_social_content.py`

**Interfaces:**
- Produces:
  - `_wave_legs(conn, sport, day) -> dict[int, list[dict]]` (kind `top`, `wave IS NOT NULL`, by wave); `_top_legs` stays (all `top` legs of the day) for blind exclusion.
  - value key `value:{sport}:{slate}:{wave}`; one post per wave with legs, each with `VALUE_MIN_LEAD` check on that wave's legs.
  - `cards.render_value(sport, slate, legs, faces, locked_at, *, logos=None, title_time: datetime | None = None) -> list[bytes]` — 5 rows per image; header `f"TRULINE · TONIGHT'S PICKS · {time} GAMES"` when `title_time` given (time = first tip ET, e.g. "7:10 PM").
  - `content.value_text(sport, locked_at, first_tip: datetime) -> str` starting `"💰 Tonight's picks: {7:10 PM} ET games ({NBA})\n\n"` then the existing body and link.
  - `config.social_kinds` default `"cheatsheet,value,blind,recap,receipt"` (final dropped; recap added in Task 7).
  - Receipts: `_receipt_candidates` returns blind wins only.
  - Blind guess: `top5 |= {r["player"] for r in nightly.pick_per_game(rows, unlocked_event_ids, set())}` where unlocked = today's events not in a locked wave.
- [ ] **Step 1: Failing tests:** `test_each_wave_posts_once_with_its_own_key`, `test_empty_wave_posts_nothing`, `test_value_card_splits_over_five_legs` (7 legs → 2 PNGs), `test_value_text_names_the_wave_time`, `test_no_value_receipts_and_no_finals_by_default`, `test_blind_skips_likely_picks_of_unlocked_games`. Update existing tests that assume one value post per slate or value receipts.
- [ ] **Step 2: Run** `tests/unit/test_social_*.py` → new tests FAIL.
- [ ] **Step 3: Implement.** Remove `finals`/`final_one` from the run loop only (keep the code; `final` is simply not in the default kinds).
- [ ] **Step 4: Run** `tests/unit -q` → all pass.
- [ ] **Step 5: Commit** — `feat(social): one Tonight's Picks post per wave; blind-only receipts`.

### Task 7: Social — nightly recap

**Files:**
- Modify: `backend/src/edge/social/runner.py` (new `recap`), `backend/src/edge/social/cards.py` (new `render_recap`), `backend/src/edge/social/content.py` (new `recap_text`, `recap_plays`)
- Test: `backend/tests/unit/test_social_runner.py`, `test_social_cards.py`, `test_social_content.py`; `backend/tests/integration/test_social_content_db.py` for `recap_plays`

**Interfaces:**
- Produces:
  - `content.recap_plays(conn, sport, slate: date) -> list[dict]` — posted-eligible picks (`edge_nightly_legs` kind `top`, `wave IS NOT NULL`) and blind plays for the slate, each `{kind: "pick"|"blind", n, bet, player, market, market_label, side, line, price, book, event_id, commence_time, matchup, result, profit_units, event_status}`.
  - Runner filters to plays whose original post went out (`was_posted` on `value:{sport}:{slate}:{wave}` / `blind:{sport}:{n}`).
  - `cards.render_recap(sport, slate, plays, faces, *, logos=None) -> list[bytes]` — rows: face, bet, price, W/L/P/VOID mark, units; footer totals "Picks 5-3 +1.6u · Blind 2-1 +0.9u"; 10 rows per image.
  - `content.recap_text(sport, slate, picks: tuple[int,int,int,float], blind: tuple[int,int,int,float]) -> str`: `"📊 {Nov 18} recap ({NBA})\n\nPicks: 5-3 +1.60u\nBlind plays: 2-1 +0.90u\n\n{link('/', 'recap')}"` (a line is omitted when that group is empty).
  - Key `recap:{sport}:{slate}`; due for slates today and yesterday (ET) once every play is graded or its game is postponed/cancelled (`status` in the existing unavailable set → treated as void), and each completed event passes `safety.final_ok`. Not subject to the hourly cap (add `"recap"` to `ledger.HOURLY_CAP_EXEMPT`).
- [ ] **Step 1: Failing tests:** `test_recap_waits_until_every_play_is_graded_and_final`, `test_recap_shows_losses_and_totals` (card + text), `test_recap_treats_postponed_games_as_void`, `test_recap_after_midnight_uses_yesterdays_slate`, `test_no_recap_when_nothing_was_posted`, `test_recap_plays_reads_picks_and_blind_plays` (DB).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement**; add `self.recap` to the per-sport run loop after `blind`. **Step 4: Run** unit + the DB file → PASS.
- [ ] **Step 5: Commit** — `feat(social): nightly recap of every posted pick and blind play`.

### Task 8: Verify, preview, deploy

- [ ] **Step 1:** Full unit suite and DB suite (per `CLAUDE.md`) → all pass.
- [ ] **Step 2:** Render previews from prod data (read-only scratch script using `views.ev_rows` + `nightly.waves`/`pick_per_game` for today, and `render_recap` for the last slate with legacy legs mapped as picks); show Samir the PNGs.
- [ ] **Step 3:** With Samir's OK: push `main`; confirm both Railway services SUCCESS and Vercel deployed; confirm `SOCIAL_KINDS` is unset on `edge-worker` (so the new default applies).
- [ ] **Step 4:** After the first wave locks: check `edge_nightly_waves`, `edge_nightly_legs` (wave set), the X post, and `/edge/nightly`; after the slate: the recap post.
- [ ] **Step 5:** Update memory (`truline-edge.md`): switch date, checkpoint at 150 picks.

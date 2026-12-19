# Edge News Layer, Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tonight's Picks and blind plays never bet a player who may not play, or a price seen before injury news on his team; picks lock 30 min before tip, after official statuses; the season's starters/absences are backfilled for phase 2.

**Architecture:** New module `src/edge/nba_news.py` polls BallDontLie NBA injuries into `edge_nba_status` (current status + `changed_at`). A pure `screen(rows, news, now)` drops risky rows; `nightly.maybe_lock` and the blind runner call it. `src/edge/lineups.py` backfills ESPN box-score starters/DNPs into `edge_nba_lineups`. The pricing engine and board are untouched.

**Tech Stack:** Python 3, psycopg2, httpx, SQLAlchemy models (auto-created by `init_edge_tables`), pytest.

**Spec:** `backend/docs/superpowers/specs/2026-12-19-edge-news-layer-design.md`

## Global Constraints

- Do not edit `src/edge/{engine,config,opportunities,quotes}.py`, `edge_*` settings in `src/config.py`, or EDGE_* Railway vars (freeze; guards must never be bypassed).
- BallDontLie calls go through `BdlClient._get` (rate limit 1.05 s). ESPN calls: plain httpx, timeout 20 s, ≥0.5 s between calls.
- News never blocks odds: every news step catches exceptions and writes `news_error` state.
- Statuses that block a pick: `Out`, `Doubtful`, `Questionable`, `Day-To-Day` (BDL values seen 2026-12-19).
- Rotation = a team's 8 players with the most average minutes over each player's last 10 games in `edge_player_games`.
- Lock: `LOCK_BEFORE_FIRST_TIP = 30 min`, `LATE_LOCK_MIN_LEAD = 15 min`. Feed is fresh if last successful poll < 20 min ago.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Feed down at lock time: waves must hold (not lock) while the feed is stale, and lock with 0 picks once within 5 min of first tip — never lock unscreened picks. (Task 3 test.)
2. A player missing from the BDL list = healthy; a player who drops off the list is a status change (`cleared`) and counts as news for teammates. (Task 1 test.)
3. Injury rows for players we've never matched (`bdl_player_id` not in `edge_players`) must still be stored and count for their team via BDL team id → abbreviation. (Task 1 test.)
4. Rows with `observed_at` as ISO string vs datetime: `screen` must accept both. (Task 2 test.)
5. A player traded mid-season: team comes from the injury feed / latest box score, not stale `edge_players.team`. (Task 2 uses the team from `news`, rows from `edge_player_games` latest game.)

---

### Task 1: Injury feed into `edge_nba_status`

**Files:**
- Modify: `backend/src/models/edge.py` (add `EdgeNbaStatus`)
- Modify: `backend/src/edge/players.py` (add `BdlClient.player_injuries`)
- Create: `backend/src/edge/nba_news.py`
- Modify: `backend/src/edge/worker.py` (call `nba_news_step` in `tick` just before `nightly.maybe_lock`)
- Test: `backend/tests/unit/test_edge_nba_news.py`, `backend/tests/integration/test_edge_nba_news_db.py`

**Interfaces:**
- Produces: table `edge_nba_status(bdl_player_id int PK, team varchar(4) not null, player_name varchar(120), status varchar(16) not null, description text, return_date date null, changed_at timestamptz not null, seen_at timestamptz not null)`; status `cleared` for players who left the list.
- Produces: `async BdlClient.player_injuries() -> list[dict]` (paged `player_injuries`, per_page 100, cursor).
- Produces: `nba_news.parse(raw: list[dict], team_abbr: dict[int, str]) -> dict[int, dict]` keyed by bdl id: `{team, player_name, status, description, return_date}`.
- Produces: `nba_news.store(conn, parsed: dict[int, dict], now: datetime) -> int` (changes written).
- Produces: `async nba_news.nba_news_step(conn, bdl, now) -> int`; state keys `nba:news_ok_at`, `nba:last_news_step`, `news_error`.
- Produces: `nba_news.load(conn) -> dict[int, dict]` current rows (incl. `changed_at`).
- Produces: `nba_news.fresh(conn, now) -> bool` (ok_at within 20 min).

- [ ] **Step 1: Write failing unit tests** in `test_edge_nba_news.py`:
  - `test_parse_maps_team_and_status`: raw row `{"player": {"id": 7, "first_name": "A", "last_name": "B", "team_id": 1}, "status": "Day-To-Day", "description": "x", "return_date": "2026-12-22"}` with `{1: "ATL"}` → `{7: {"team": "ATL", "player_name": "A B", "status": "Day-To-Day", "description": "x", "return_date": date(2026,12,22)}}`.
  - `test_parse_skips_unknown_team`: team_id not in map → row omitted.
  - `test_poll_interval`: `nba_news.interval(now, first_tip)` = 5 min when `first_tip - 4h <= now <= last_tip`, else 60 min (signature `interval(now, tips: list[datetime]) -> timedelta`).
- [ ] **Step 2: Run** `python3.13 -m pytest tests/unit/test_edge_nba_news.py -q -p no:cacheprovider` → FAIL (module missing).
- [ ] **Step 3: Implement** model, `player_injuries`, `parse`, `interval`.
- [ ] **Step 4: Write failing DB tests** in `test_edge_nba_news_db.py` (pattern: `test_edge_rechecks_db.py`, `EDGE_TEST_DB_URL`):
  - `test_store_new_status_sets_changed_at`: first store → row with `changed_at == seen_at == now`.
  - `test_store_same_status_keeps_changed_at`: second store, same status, later `now` → `changed_at` unchanged, `seen_at` updated.
  - `test_store_status_change_moves_changed_at`: Questionable → Out → `changed_at` = second now.
  - `test_store_dropped_player_becomes_cleared`: player absent from next poll → status `cleared`, `changed_at` = now; absent again → `changed_at` unchanged.
  - `test_store_unmatched_player_stored`: bdl id not in `edge_players` still stored with its team.
- [ ] **Step 5: Implement** `store` (upsert, one transaction), `load`, `fresh`, `nba_news_step` (respect `interval` using today's tips from `nightly.todays_games`; on success set `nba:news_ok_at`; on exception rollback + `news_error`, return 0). Wire into `worker.tick` inside the NBA branch before `nightly.maybe_lock`, in its own try/except.
- [ ] **Step 6: Run** unit + the new DB test (DB recipe in `Truline/CLAUDE.md`) → PASS.
- [ ] **Step 7: Commit** `feat(edge): NBA injury feed into edge_nba_status`.

### Task 2: `screen` — drop rows the news makes unsafe

**Files:**
- Modify: `backend/src/edge/nba_news.py`
- Test: `backend/tests/unit/test_edge_nba_news.py`

**Interfaces:**
- Consumes: `load(conn)` shape from Task 1.
- Produces: `nba_news.rotation(conn, teams: set[str], now) -> dict[str, set[int]]` (team → 8 bdl ids; team = player's latest game row in `edge_player_games`).
- Produces: `nba_news.screen(rows: list[dict], news: dict[int, dict], rotations: dict[str, set[int]], player_team: dict[int, str]) -> list[dict]` (pure). Drops a row if (a) its `bdl_player_id` has a blocking status, or (b) any player on the row's team (his own id or a rotation teammate) has `changed_at` later than the row's `observed_at`. Team for (b): `player_team[bdl_id]`.
- Produces: `nba_news.screen_conn(conn, rows, now) -> list[dict]` = load + rotation + player_team, then `screen`.

- [ ] **Step 1: Write failing tests**:
  - `test_screen_drops_blocking_statuses`: one row per status Out/Doubtful/Questionable/Day-To-Day dropped; `cleared` kept.
  - `test_screen_drops_price_seen_before_teammate_news`: teammate in rotation changed_at 18:00, row observed_at 17:55 → dropped; observed_at 18:05 → kept.
  - `test_screen_ignores_non_rotation_teammate`: deep-bench teammate change after observed_at → kept.
  - `test_screen_ignores_other_team_news`: opponent's change → kept (phase 1 scope).
  - `test_screen_accepts_iso_observed_at`: `observed_at` as ISO string works.
  - `test_screen_player_without_news_kept`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `screen`, `rotation` (one SQL over `edge_player_games`, last 10 games per player, avg minutes, top 8 per team), `screen_conn`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(edge): screen picks against injury news`.

### Task 3: Picks use the screen; lock at T-30

**Files:**
- Modify: `backend/src/edge/nightly.py` (`LOCK_BEFORE_FIRST_TIP`, `LATE_LOCK_MIN_LEAD`, `maybe_lock`)
- Modify: `backend/src/edge/social/runner.py:~111/613` (blind rows screened)
- Test: `backend/tests/unit/test_edge_nightly.py`, existing nightly DB tests, `test_social_runner*.py`

**Interfaces:**
- Consumes: `nba_news.screen_conn`, `nba_news.fresh`.
- Produces: `NEWS_HOLD_UNTIL = timedelta(minutes=5)`; in `maybe_lock`, rows = `nba_news.screen_conn(conn, rows, now)`; if `not nba_news.fresh(conn, now)`, `due` keeps only waves with `first_tip - now <= NEWS_HOLD_UNTIL` and those lock with `picks = []`, no parlay, and log `nightly ... held: news stale`.

- [ ] **Step 1: Update/add failing tests**: `test_waves_lock_30_min_before_first_tip` (lock_at = first_tip − 30 min); `test_late_lock_keeps_games_15_min_out`; DB: `test_maybe_lock_holds_while_news_stale` (stale → 0 waves written at T-30; at T-4 → wave written with 0 picks); `test_maybe_lock_skips_questionable_player` (status Questionable → that game's pick is the next eligible player); runner: blind select receives screened rows (a Questionable player never becomes a blind play).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; update `_next_lock_at`/`locks_at` copy that says "an hour" (docstrings, `nightly()` payload unchanged in shape).
- [ ] **Step 4: Run** full unit suite + nightly/social DB tests → PASS (3 `test_social_runner_db` failures pre-exist on main; confirm same 3 only).
- [ ] **Step 5: Commit** `feat(edge): picks skip injury risk and lock 30 min before tip`.

### Task 4: News on the API and Tonight's Picks page

**Files:**
- Modify: `backend/src/edge/nightly.py` (`nightly()` adds `news`), `backend/src/edge/views.py` (`public_status` adds `news_ok_at`)
- Modify: `frontend/src/pages/EdgeHome.tsx` (+ its API type)
- Test: `backend/tests/unit/test_edge_nightly.py` / DB nightly test

**Interfaces:**
- Produces: `nightly()["news"]: list[{"team": str, "player": str, "status": str, "changed_at": iso}]` for teams playing today, statuses other than `cleared`, sorted team then status severity.

- [ ] **Step 1: Failing test** `test_nightly_includes_todays_news` (only teams on today's slate; `cleared` excluded).
- [ ] **Step 2: Implement** backend; frontend: under each game card on Tonight's Picks, a muted line `Out: X · Questionable: Y` for that game's two teams (empty → nothing).
- [ ] **Step 3: Run** backend tests → PASS; `cd frontend && npm run build` → success.
- [ ] **Step 4: Commit** `feat(edge): show injury news on Tonight's Picks`.

### Task 5: ESPN starters/absence backfill (phase 2 data)

**Files:**
- Modify: `backend/src/models/edge.py` (add `EdgeNbaLineup`)
- Create: `backend/src/edge/lineups.py` (+ `__main__` entry: `python -m src.edge.lineups backfill 2026-10-20 2026-12-18`)
- Test: `backend/tests/unit/test_edge_lineups.py` (fixture: trimmed ESPN summary JSON saved under `tests/fixtures/espn_summary_401910133.json`)

**Interfaces:**
- Produces: table `edge_nba_lineups(espn_game_id int, game_date date, team varchar(4), player_name varchar(120), player_norm varchar(80), bdl_player_id int null, starter bool, dnp bool, reason varchar(80) null, minutes float, PK(espn_game_id, player_norm))`.
- Produces: `lineups.parse_summary(js: dict) -> list[dict]` (one dict per athlete; team abbr mapped ESPN→BDL via a small dict for the ESPN abbreviations that differ, e.g. `GS→GSW, NY→NYK, SA→SAS, NO→NOP, UTAH→UTA, WSH→WAS`), `lineups.match_bdl(conn, rows)` (normalize_name + team against `edge_player_games`/`edge_players`), `async lineups.backfill(conn, start: date, end: date) -> int`.

- [ ] **Step 1: Failing tests**: `test_parse_summary_starters` (fixture: 5 starters per team, Hartenstein starter, minutes 30.0); `test_parse_summary_dnp_reason`; `test_espn_abbr_mapping`.
- [ ] **Step 2: Implement**; scoreboard per date (`.../scoreboard?dates=YYYYMMDD`) → event ids → summary each; skip non-final games.
- [ ] **Step 3: Run** → PASS.
- [ ] **Step 4: Commit** `feat(edge): ESPN starters and absences backfill`.

### Task 6: Ship

- [ ] Full unit suite + DB suites green (only the 3 known `test_social_runner_db` failures).
- [ ] Ask Samir before merge/push. After push: both Railway services SUCCESS, `/edge/nightly` 200 with `news`, worker log shows `edge_nba_status` rows, first slate locks at T-30.
- [ ] Run the backfill once against prod (read ESPN, write `edge_nba_lineups` only) — ask Samir first; needs `railway login`.

# backend/src/edge/worker.py
"""Edge ingest / pricing / grading loop. Runs as its own Railway service:

    python -m src.edge.worker

It never stops silently: every failure lands in edge_worker_state.last_error
(redacted) and the heartbeat keeps ticking so /edge/status and the frontend
banner can tell "delayed" from "dead".
"""
from __future__ import annotations

import asyncio
import logging
import time
from zoneinfo import ZoneInfo
from datetime import date, datetime, timedelta, timezone

from src.config import settings
from src.database import init_edge_tables
from src.edge import grading, matchups, matchups_store, nba_news, nfl_injuries, nightly, nfl_players, opportunities, players, rechecks, schedule, store, tagging
from src.edge.client import EdgeOddsClient, OddsApiError, Usage
from src.edge.config import LINE_MARKETS, SportConfig, enabled_sports, state_key
from src.edge.engine import price_quotes
from src.edge.ingest import event_row, parse_event
from src.edge.social import ledger as social_ledger
from src.edge.social import runner as social_runner
from src.utils.redact import install_redaction, redact
from src.utils.season import current_nba_season, current_nfl_season

log = logging.getLogger("edge.worker")
TICK_SECONDS = 30
# Keep polling scores until a started game is final: overtime can run past
# kickoff + 4 h, and the next game of the sport may be days away (MNF, TNF).
SCORES_WINDOW_HOURS = 24
STALE_LOCK = timedelta(minutes=10)  # heartbeat age at which a standby evicts the holder


class Backoff:
    def __init__(self) -> None:
        self.seconds = 0

    def failure(self, status: int, now: datetime) -> datetime:
        if status == 401:
            return now + timedelta(minutes=15)
        self.seconds = 30 if self.seconds == 0 else min(self.seconds * 2, 600)
        return now + timedelta(seconds=self.seconds)

    def success(self) -> None:
        self.seconds = 0


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _parse(v: str | None) -> datetime | None:
    return datetime.fromisoformat(v) if v else None


def _record_usage(conn, endpoint: str, usage: Usage, now: datetime) -> None:
    store.log_api_call(conn, endpoint, usage.last or 0, usage.remaining, now)
    if usage.remaining is not None:
        store.set_state(conn, "credits_remaining", str(usage.remaining), now)
    if usage.used is not None:
        store.set_state(conn, "credits_used", str(usage.used), now)


def _reprice(conn, event_ids: list[str], events: list[dict], now: datetime, factor: int,
             lines_window_hours: int = 36, tagger=None) -> int:
    if not event_ids:
        return 0
    commence = {e["event_id"]: e["commence_time"] for e in events}
    quotes = schedule.fresh(store.load_quotes(conn, event_ids), commence, now, factor, lines_window_hours)
    priced = price_quotes(quotes, settings.edge_min_ev, settings.edge_verify_ev)
    return opportunities.record(conn, priced, now, tagger=tagger, events=events)


def _tagger_for(conn, now: datetime, touched: list[str], sport: SportConfig):
    """Build the live tagger only when there is something to record."""
    return tagging.live_tagger(conn, now) if touched and sport.slug == "nfl" and sport.has_players else None


async def tick(conn, client: EdgeOddsClient, bdl, now: datetime,
               sports: list[SportConfig] | None = None, nfl_bdl=None) -> dict:
    sports = enabled_sports(settings.edge_sports) if sports is None else sports
    state = store.get_state(conn)
    out: dict = {}

    current = int(state.get("guard_factor", "1"))
    factor = schedule.guard_factor(
        store.cost_last_24h(conn, now), current, settings.edge_credit_cap,
        int(state["credits_remaining"]) if state.get("credits_remaining") else None,
        _parse(state.get("guard_changed_at")), now)
    if factor != current:
        log.warning("edge credit guard factor %s -> %s", current, factor)
        store.set_state(conn, "guard_factor", str(factor), now)
        store.set_state(conn, "guard_changed_at", _iso(now), now)

    for sport in sports:
        try:
            out[sport.slug] = await _tick_sport(conn, client, bdl, sport, state, factor, now, nfl_bdl)
            store.set_state(conn, f"sport_error:{sport.slug}", "", now)
        except OddsApiError as e:
            if e.status in (401, 429):
                raise  # account-wide: the key is shared, back off globally
            conn.rollback()
            store.set_state(conn, f"sport_error:{sport.slug}", f"odds_api {e.status}: {e}"[:300], now)
        except Exception as e:  # noqa: BLE001 - one sport never blocks the other
            log.exception("edge %s tick failed", sport.slug)
            conn.rollback()
            store.set_state(conn, f"sport_error:{sport.slug}", redact(f"{type(e).__name__}: {e}")[:300], now)

    last_grade = _parse(state.get("last_grading"))
    if last_grade is None or now - last_grade >= timedelta(minutes=10):
        out["graded"] = grading.run_grading(conn, now)
        store.set_state(conn, "last_grading", _iso(now), now)

    out["pruned"] = prune_step(conn, now)

    if any(s.slug == "nba" for s in sports):
        out["news"] = await nba_news.nba_news_step(conn, bdl, now)  # never raises; before picks lock
        try:
            out["nightly"] = nightly.maybe_lock(conn, now)
        except Exception as e:  # noqa: BLE001 - tonight's picks never block odds
            log.exception("nightly lock failed")
            conn.rollback()
            store.set_state(conn, "nightly_error", redact(f"{type(e).__name__}: {e}")[:300], now)

    # BallDontLie work never blocks odds: failures land in bdl_error.
    for step in (box_scores_step, backfill_step):
        try:
            await step(conn, bdl, now)
        except Exception as e:  # noqa: BLE001
            store.set_state(conn, "bdl_error", redact(f"{step.__name__}: {type(e).__name__}: {e}")[:300], now)

    if settings.edge_nfl_players and nfl_bdl is not None and any(s.slug == "nfl" for s in sports):
        for name, step in (("nfl_stats_step", nfl_stats_step), ("nfl_backfill_step", nfl_backfill_step)):
            try:
                await step(conn, nfl_bdl, now)
            except Exception as e:  # noqa: BLE001 - BallDontLie never blocks odds
                conn.rollback()
                store.set_state(conn, "bdl_error", redact(f"{name}: {type(e).__name__}: {e}")[:300], now)
        nfl_snaps_step(conn, now)
        try:
            nfl_td_reload_step(conn, now)
        except Exception as e:  # noqa: BLE001 - never blocks odds
            conn.rollback()
            store.set_state(conn, "bdl_error", redact(f"nfl_td_reload_step: {type(e).__name__}: {e}")[:300], now)
        await nfl_matchups_step(conn, now)
        await nfl_injuries_step(conn, nfl_bdl, now)

    out["social"] = await social_step(conn, now)
    return out


async def social_step(conn, now: datetime) -> dict:
    """X posts (src/edge/social/runner.py), after every sport's work. Never raises: a social error
    lands in social_error and odds polling carries on."""
    try:
        return await social_runner.social_step(conn, now)
    except Exception as e:  # noqa: BLE001 - social never blocks odds
        log.exception("social step failed")
        try:
            conn.rollback()
            store.set_state(conn, "social_error", redact(f"{type(e).__name__}: {e}")[:300], now)
        except Exception:  # noqa: BLE001
            pass
        return {}


async def nfl_stats_step(conn, nfl_bdl, now: datetime) -> int:
    """Hourly: refresh this season's NFL schedule, then load settled box scores."""
    last = _parse(store.get_state(conn).get("nfl:last_stats_step"))
    if last is not None and now - last < timedelta(minutes=60):
        return 0
    store.set_state(conn, "nfl:last_stats_step", _iso(now), now)
    await nfl_players.refresh_schedule(conn, nfl_bdl, current_nfl_season(now.date()), now)
    return await nfl_players.load_due_stats(conn, nfl_bdl, now)


def nfl_snaps_step(conn, now: datetime, frame=None) -> int:
    """Every 6 h: nflverse snap counts. Errors land in snaps_error, never block."""
    last = _parse(store.get_state(conn).get("nfl:last_snaps_step"))
    if last is not None and now - last < timedelta(hours=6):
        return 0
    store.set_state(conn, "nfl:last_snaps_step", _iso(now), now)
    try:
        n = nfl_players.load_snaps(conn, current_nfl_season(now.date()), now, frame)
        store.set_state(conn, "snaps_error", "", now)
        return n
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        store.set_state(conn, "snaps_error", redact(f"{type(e).__name__}: {e}")[:300], now)
        return 0


async def nfl_backfill_step(conn, nfl_bdl, now: datetime) -> int:
    """Until done: last season's schedule + snaps once, then settled box scores a few games per tick."""
    season = current_nfl_season(now.date())
    state = store.get_state(conn)
    # Last season's snaps: separate key and a 6 h gate, off the event loop. An nflverse outage
    # must not re-fetch the schedule or block odds every tick.
    last_snaps = _parse(state.get("nfl:last_backfill_snaps"))
    if state.get("backfill_nfl_snaps") != str(season - 1) and (
            last_snaps is None or now - last_snaps >= timedelta(hours=6)):
        store.set_state(conn, "nfl:last_backfill_snaps", _iso(now), now)
        try:
            await asyncio.to_thread(nfl_players.load_snaps, conn, season - 1, now)
            store.set_state(conn, "backfill_nfl_snaps", str(season - 1), now)
        except Exception as e:  # noqa: BLE001
            conn.rollback()
            store.set_state(conn, "snaps_error", redact(f"backfill snaps: {type(e).__name__}: {e}")[:300], now)
    try:
        if state.get("backfill_nfl_schedule") != str(season - 1):
            await nfl_players.refresh_schedule(conn, nfl_bdl, season - 1, now)
            store.set_state(conn, "backfill_nfl_schedule", str(season - 1), now)
        n = await nfl_players.load_due_stats(conn, nfl_bdl, now, limit=6)
        store.set_state(conn, "backfill_nfl_next", "done" if n == 0 else _iso(now), now)
        return n
    except Exception as e:  # noqa: BLE001 - nothing is marked loaded; next tick retries
        conn.rollback()
        store.set_state(conn, "bdl_error", redact(f"nfl backfill: {type(e).__name__}: {e}")[:300], now)
        return 0


def nfl_td_reload_step(conn, now: datetime) -> bool:
    """Once: box scores loaded before the TD columns existed hold zeros. Clear stats_loaded_at so
    load_due_stats (6 games a tick) re-pulls them. Gated by the state key nfl:td_reload."""
    if store.get_state(conn).get("nfl:td_reload") == "1":
        return False
    with conn.cursor() as cur:
        cur.execute("UPDATE edge_nfl_games SET stats_loaded_at = NULL")
    conn.commit()
    store.set_state(conn, "nfl:td_reload", "1", now)
    return True


MATCHUPS_TIMEOUT_S = 300


async def nfl_matchups_step(conn, now: datetime, frames=None) -> int:
    """Daily: nflverse pbp + rosters for this and last season, aggregated and upserted. Errors land
    in matchups_error and never raise. `frames` = (pbp, rosters) skips the download (test seam)."""
    last = _parse(store.get_state(conn).get("nfl:last_matchups_step"))
    if last is not None and now - last < timedelta(hours=24):
        return 0
    store.set_state(conn, "nfl:last_matchups_step", _iso(now), now)
    try:
        season = current_nfl_season(now.date())

        def build():
            if frames is not None:
                pbp, rosters = frames
            else:
                seasons = [season - 1, season]
                pbp, rosters = matchups.load_pbp(seasons), matchups.load_rosters(seasons)
            return matchups.aggregate(pbp, rosters)

        team_games, player_games = await asyncio.wait_for(asyncio.to_thread(build), MATCHUPS_TIMEOUT_S)
        n = matchups_store.upsert(conn, team_games, player_games, now)
        store.set_state(conn, "nfl:matchups_ok_at", _iso(now), now)
        store.set_state(conn, "matchups_error", "", now)
        return n
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        store.set_state(conn, "matchups_error", redact(f"{type(e).__name__}: {e}")[:300], now)
        store.set_state(conn, "nfl:last_matchups_step", _iso(now - timedelta(hours=23)), now)  # retry in ~1 h
        return 0


_ET = ZoneInfo("America/New_York")


def _injuries_interval(now: datetime) -> timedelta:
    """2 h from Thursday 00:00 through Monday 23:59 ET (game days), 6 h otherwise."""
    return timedelta(hours=2) if now.astimezone(_ET).weekday() in (3, 4, 5, 6, 0) else timedelta(hours=6)


async def nfl_injuries_step(conn, nfl_bdl, now: datetime) -> int:
    """BallDontLie injury snapshot. Errors land in injuries_error and never raise."""
    last = _parse(store.get_state(conn).get("nfl:last_injuries_step"))
    if last is not None and now - last < _injuries_interval(now):
        return 0
    store.set_state(conn, "nfl:last_injuries_step", _iso(now), now)
    try:
        raw = await nfl_injuries.fetch_live(nfl_bdl)
        n = nfl_injuries.store_live(conn, nfl_injuries.live_rows(raw, now), now)
        store.set_state(conn, "nfl:injuries_ok_at", _iso(now), now)
        store.set_state(conn, "injuries_error", "", now)
        return n
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        store.set_state(conn, "injuries_error", redact(f"{type(e).__name__}: {e}")[:300], now)
        return 0


async def _tick_sport(conn, client, bdl, sport: SportConfig, state: dict, factor: int, now: datetime,
                      nfl_bdl=None) -> dict:
    out: dict = {}
    window = sport.lines_window_hours

    # Events: free call, hourly.
    last_ev = _parse(state.get(state_key(sport, "last_events_refresh")))
    if last_ev is None or now - last_ev >= timedelta(minutes=60):
        events_json, _ = await client.get_events(sport)
        store.upsert_events(conn, [event_row(e) for e in events_json])
        store.drop_missing_events(conn, [e["id"] for e in events_json], now, sport=sport.key)
        store.set_state(conn, state_key(sport, "last_events_refresh"), _iso(now), now)

    events = store.upcoming_events(conn, now, hours=window, sport=sport.key)
    plan = schedule.plan_polls(events, now, factor, window)
    touched: list[str] = []
    props_polled: list[str] = []

    if plan.lines:
        data, usage = await client.get_game_odds(sport)
        _record_usage(conn, "odds", usage, now)
        upcoming = {e["event_id"] for e in events}
        quotes = [q for ev in data if ev["id"] in upcoming for q in parse_event(ev, now)]
        out["line_history"] = store.write_quotes(conn, quotes)
        store.retire_missing(conn, sorted(upcoming), list(LINE_MARKETS), now)
        store.mark_polled(conn, sorted(upcoming), "last_lines_poll", now)
        touched += sorted(upcoming)

    by_id = {e["event_id"]: e for e in events}
    for eid in plan.prop_events:
        try:
            data, usage = await client.get_event_odds(eid, sport)
        except OddsApiError as e:
            if e.status in (401, 429):
                raise  # account-wide: global backoff
            if e.status in (404, 422):
                log.warning("edge event %s gone upstream (%s); dropping", eid, e.status)
                store.mark_unavailable(conn, [eid])
            else:
                log.error("edge props poll failed for %s: %s", eid, e)
                store.set_state(conn, "last_event_error", f"{eid}: {e}"[:300], now)
            continue  # other events still poll; reprice and grading still run
        _record_usage(conn, "event_odds", usage, now)
        quotes = parse_event(data, now)
        store.write_quotes(conn, quotes)
        store.retire_missing(conn, [eid], list(sport.prop_markets), now)
        store.mark_polled(conn, [eid], "last_props_poll", now)
        if sport.has_players:
            if sport.slug == "nba":
                await players.resolve_new_players(conn, bdl, quotes, by_id[eid], now)
            elif nfl_bdl is not None and settings.edge_nfl_players:
                await nfl_players.resolve_new_players(conn, nfl_bdl, quotes, by_id[eid], now)
        touched.append(eid)
        props_polled.append(eid)

    tagger = _tagger_for(conn, now, touched, sport)
    out["opportunities"] = _reprice(conn, sorted(set(touched)), events, now, factor, window, tagger)
    out["rechecks"] = rechecks.safe_record(conn, props_polled, now)

    # Scores while this sport's games are live.
    last_scores = _parse(state.get(state_key(sport, "last_scores_poll")))
    if grading.games_in_progress(conn, now, sport.key, hours=SCORES_WINDOW_HOURS) and (
            last_scores is None or now - last_scores >= timedelta(minutes=30)):
        data, usage = await client.get_scores(days_from=1, sport=sport)
        _record_usage(conn, "scores", usage, now)
        grading.update_scores(conn, data)
        store.set_state(conn, state_key(sport, "last_scores_poll"), _iso(now), now)

    return out


async def box_scores_step(conn, bdl, now: datetime) -> int:
    """Reload box scores for the last few ET days (settings.edge_box_reload_days) plus today, hourly.

    Only finished games are stored (players.box_row), so a game still going at
    the first load lands on a later one, and the league's stat corrections
    replace the first numbers. Grading (grading.run_grading) re-checks recent props against them.
    Today is loaded too so tonight's finished games are graded (and recapped) the same night.
    """
    last = _parse(store.get_state(conn).get("last_box_attempt"))
    if last is not None and now - last < timedelta(minutes=60):
        return 0
    store.set_state(conn, "last_box_attempt", _iso(now), now)
    loaded = 0
    yday = players.et_date(now) - timedelta(days=1)
    days = max(1, settings.edge_box_reload_days)
    for d in [yday - timedelta(days=i) for i in range(days - 1, -1, -1)] + [yday + timedelta(days=1)]:
        loaded += await players.ingest_box_scores(conn, bdl, d)
    store.set_state(conn, "bdl_error", "", now)
    return loaded


PRUNE_AFTER = timedelta(days=3)    # games older than this are graded and closed
PRUNE_OVERLAP = timedelta(days=2)  # re-scan behind the last cutoff for late-graded games
PRUNE_FIRST_WINDOW = timedelta(days=7)  # first run: history only exists since the worker started


def prune_step(conn, now: datetime) -> int:
    """Daily: thin price history for games that tipped more than 3 days ago, and drop social card
    images older than a week (ledger.prune_images).

    Never raises: a failure (e.g. a statement timeout) is recorded in
    prune_error and retried the next day, so it cannot block the tick.
    """
    state = store.get_state(conn)
    last = _parse(state.get("last_prune"))
    if last is not None and now - last < timedelta(hours=24):
        return 0
    prev_cutoff = _parse(state.get("history_pruned_before"))
    before = now - PRUNE_AFTER
    after = prev_cutoff - PRUNE_OVERLAP if prev_cutoff else before - PRUNE_FIRST_WINDOW
    try:
        deleted = store.prune_history(conn, before=before, after=after)
        social_ledger.prune_images(conn, now)
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        store.set_state(conn, "prune_error", redact(f"{type(e).__name__}: {e}")[:300], now)
        store.set_state(conn, "last_prune", _iso(now), now)
        return 0
    store.set_state(conn, "history_pruned_before", _iso(before), now)
    store.set_state(conn, "last_prune", _iso(now), now)
    store.set_state(conn, "prune_error", "", now)
    return deleted


async def backfill_step(conn, bdl, now: datetime, days: int = 3) -> int:
    """Load last season's box scores a few days per tick, resuming from a cursor.

    Runs between polls (never before them), so a deploy on game night does
    not delay odds, and an error only costs the current step.
    """
    prev = current_nba_season(now.date()) - 1
    key = f"backfill_{prev}_next"
    start, end = date(prev, 10, 15), date(prev + 1, 6, 30)
    cursor = store.get_state(conn).get(key)
    d = date.fromisoformat(cursor) if cursor else start
    rows = 0
    try:
        for _ in range(days):
            if d > end:
                break
            rows += await players.ingest_box_scores(conn, bdl, d)
            d += timedelta(days=1)
            store.set_state(conn, key, d.isoformat(), now)
    except Exception as e:  # noqa: BLE001 - cursor stays put; next tick retries this date
        conn.rollback()
        store.set_state(conn, "bdl_error", redact(f"backfill {d}: {type(e).__name__}: {e}")[:300], now)
    return rows


def _reconnect(old):
    """Close first: a live old session would keep holding the worker lock."""
    try:
        old.close()
    except Exception:  # noqa: BLE001
        pass
    return store.connect()


async def ensure_schema() -> bool:
    """Build the edge tables and columns before the first tick. A failure is logged and never
    blocks the loop: the steps that need the schema record their own errors and retry."""
    try:
        added, skipped = await init_edge_tables()
        if added or skipped:
            log.info("edge schema: columns added %s; skipped (lock busy) %s", added, skipped)
        return True
    except Exception:  # noqa: BLE001 - odds polling must start regardless
        log.exception("edge schema setup failed; continuing")
        return False


async def _run() -> None:
    await ensure_schema()
    client = EdgeOddsClient()
    bdl = players.BdlClient()
    nfl_bdl = nfl_players.BdlNflClient()
    backoff = Backoff()
    blocked_until: datetime | None = None
    conn = store.connect()
    locked = False  # the advisory lock lives and dies with `conn`'s session
    standby_logged: datetime | None = None
    try:
        while True:
            now = datetime.now(timezone.utc)
            try:
                if conn.closed:
                    conn, locked = store.connect(), False
                if not locked:
                    locked = store.try_worker_lock(conn)
                    if not locked and store.take_over_stale_lock(conn, now, STALE_LOCK):
                        log.warning("evicted an edge worker with a stale heartbeat")
                        locked = store.try_worker_lock(conn)
                    if not locked:
                        # No heartbeat while standing by: it would hide a dead primary.
                        if standby_logged is None or now - standby_logged >= timedelta(minutes=10):
                            log.warning("another edge worker holds the lock; standing by")
                            standby_logged = now
                        await asyncio.sleep(TICK_SECONDS)
                        continue
                store.set_state(conn, "heartbeat_at", _iso(now), now)
                if blocked_until is None or now >= blocked_until:
                    result = await tick(conn, client, bdl, now, nfl_bdl=nfl_bdl)
                    backoff.success()
                    blocked_until = None
                    store.set_state(conn, "last_error", "", now)
                    log.info("edge tick %s", result)
            except OddsApiError as e:
                blocked_until = backoff.failure(e.status, now)
                log.error("edge odds api error %s: %s", e.status, e)
                store.set_state(conn, "last_error", f"odds_api {e.status}: {e}"[:500], now)
            except Exception as e:  # noqa: BLE001 - the loop must survive anything
                log.exception("edge tick failed")
                try:
                    conn.rollback()
                    store.set_state(conn, "last_error", redact(f"{type(e).__name__}: {e}")[:500], now)
                except Exception:  # noqa: BLE001
                    conn, locked = _reconnect(conn), False
            await asyncio.sleep(TICK_SECONDS)
    finally:
        try:
            conn.close()  # never leave a session (and its lock) behind on restart
        except Exception:  # noqa: BLE001
            pass


def configure_logging() -> None:
    install_redaction()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


def main() -> None:
    configure_logging()
    while True:
        try:
            asyncio.run(_run())
        except Exception:  # noqa: BLE001
            log.exception("edge worker crashed; restarting in 30s")
            time.sleep(30)


if __name__ == "__main__":
    main()

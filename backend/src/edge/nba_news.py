# backend/src/edge/nba_news.py
"""NBA news layer, phase 1 (spec docs/superpowers/specs/2026-12-19-edge-news-layer-design.md).

BallDontLie's injury list is polled into edge_nba_status: one row per player with his current status and
when it last changed. Players who leave the list become 'cleared'. Picks use it to skip players who may
not play and prices seen before news broke on their team. The pricing engine never reads it.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

log = logging.getLogger(__name__)

FAST_POLL = timedelta(minutes=5)
SLOW_POLL = timedelta(minutes=60)
FAST_FROM = timedelta(hours=4)       # fast polling starts this long before the slate's first tip
FRESH_FOR = timedelta(minutes=20)    # picks need a successful poll this recent
CLEARED = "cleared"
SUSPECT_MIN = 10  # an empty poll when at least this many players were listed is a feed fault


class SuspectPoll(Exception):
    """The feed answered with an empty list while players were listed: keep what we have."""


def _date(v) -> date | None:
    try:
        return date.fromisoformat(v) if v else None
    except (TypeError, ValueError):
        return None


def parse(raw: list[dict], team_abbr: dict[int, str]) -> dict[int, dict]:
    """BallDontLie injury rows -> {bdl_player_id: {team, player_name, status, description, return_date}}.
    Rows whose team we can't name are dropped."""
    out: dict[int, dict] = {}
    for r in raw:
        p = r.get("player") or {}
        team = team_abbr.get(p.get("team_id"))
        if p.get("id") is None or team is None or not r.get("status"):
            continue
        out[int(p["id"])] = {"team": team, "player_name": f"{p.get('first_name', '')} {p.get('last_name', '')}".strip(),
                             "status": r["status"], "description": r.get("description"),
                             "return_date": _date(r.get("return_date"))}
    return out


def interval(now: datetime, tips: list[datetime]) -> timedelta:
    """Poll every 5 min from 4 h before the slate's first tip through its last tip, hourly otherwise."""
    if tips and min(tips) - FAST_FROM <= now <= max(tips):
        return FAST_POLL
    return SLOW_POLL


def store(conn, parsed: dict[int, dict], now: datetime) -> int:
    """Write one poll. A new or changed status sets changed_at = now; an unchanged one only refreshes
    seen_at. Players on file but missing from this poll become 'cleared' (once). Returns changes."""
    changes = 0
    with conn.cursor() as cur:
        cur.execute("SELECT bdl_player_id, status FROM edge_nba_status")
        current = dict(cur.fetchall())
        listed = sum(st != CLEARED for st in current.values())
        if not parsed and listed >= SUSPECT_MIN:
            conn.rollback()
            raise SuspectPoll(f"empty injury list while {listed} players were listed")
        for pid, r in parsed.items():
            changed = current.get(pid) != r["status"]
            changes += changed
            cur.execute(
                """INSERT INTO edge_nba_status (bdl_player_id, team, player_name, status, description,
                                                return_date, changed_at, seen_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (bdl_player_id) DO UPDATE SET team = EXCLUDED.team,
                       player_name = EXCLUDED.player_name, status = EXCLUDED.status,
                       description = EXCLUDED.description, return_date = EXCLUDED.return_date,
                       seen_at = EXCLUDED.seen_at,
                       changed_at = CASE WHEN %s THEN EXCLUDED.changed_at ELSE edge_nba_status.changed_at END""",
                (pid, r["team"], r["player_name"], r["status"], r["description"], r["return_date"], now, now,
                 changed))
        gone = [pid for pid, st in current.items() if pid not in parsed and st != CLEARED]
        if gone:
            cur.execute("""UPDATE edge_nba_status SET status = %s, changed_at = %s, seen_at = %s
                           WHERE bdl_player_id = ANY(%s)""", (CLEARED, now, now, gone))
        changes += len(gone)
    conn.commit()
    return changes


def load(conn) -> dict[int, dict]:
    """Current status per BallDontLie player id, including 'cleared' rows."""
    with conn.cursor() as cur:
        cur.execute("""SELECT bdl_player_id, team, player_name, status, description, return_date,
                              changed_at, seen_at FROM edge_nba_status""")
        cols = [d[0] for d in cur.description]
        rows = {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
    conn.rollback()
    return rows


def _parse_ts(v: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(v) if v else None
    except ValueError:
        return None


def fresh(conn, now: datetime) -> bool:
    """True if the injury list was read successfully within the last 20 minutes."""
    from src.edge import store as edge_store
    ok = _parse_ts(edge_store.get_state(conn).get("nba:news_ok_at"))
    conn.rollback()
    return ok is not None and now - ok < FRESH_FOR


async def nba_news_step(conn, bdl, now: datetime) -> int:
    """Poll the injury list on its schedule. Never raises: errors land in news_error."""
    from src.edge import nightly, store as edge_store
    state = edge_store.get_state(conn)
    last = _parse_ts(state.get("nba:last_news_step"))
    tips = [t for _, t in nightly.todays_games(conn, nightly.NBA, nightly.slate_date(now))]
    if last is not None and now - last < interval(now, tips):
        return 0
    edge_store.set_state(conn, "nba:last_news_step", now.isoformat(), now)
    try:
        n = store(conn, parse(await bdl.player_injuries(), await bdl.teams()), now)
        edge_store.set_state(conn, "nba:news_ok_at", now.isoformat(), now)
        edge_store.set_state(conn, "news_error", "", now)
        if n:
            log.info("nba news: %d status changes", n)
        return n
    except Exception as e:  # noqa: BLE001 - news never blocks odds
        log.exception("nba news step failed")
        conn.rollback()
        edge_store.set_state(conn, "news_error", f"{type(e).__name__}: {e}"[:300], now)
        return 0

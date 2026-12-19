# backend/src/edge/nba_news.py
"""NBA news layer, phase 1 (spec docs/superpowers/specs/2026-12-19-edge-news-layer-design.md).

BallDontLie's injury list is polled into edge_nba_status: one row per player with his current status and
when it last changed. Players who leave the list become 'cleared'. Picks use it to skip players who may
not play and prices seen before news broke on their team. The pricing engine never reads it.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta

from src.edge.players import ET

log = logging.getLogger(__name__)

FAST_POLL = timedelta(minutes=5)
SLOW_POLL = timedelta(minutes=60)
FAST_FROM = timedelta(hours=4)       # fast polling starts this long before the slate's first tip
FRESH_FOR = timedelta(minutes=20)    # picks need a successful poll this recent
FAST_FROM_ET_HOUR = 10               # ...and from 10:00 ET on a slate day, when blind plays open
STATUS_LEN = 40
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
                             "status": str(r["status"])[:STATUS_LEN], "description": r.get("description"),
                             "return_date": _date(r.get("return_date"))}
    return out


def interval(now: datetime, tips: list[datetime]) -> timedelta:
    """Poll every 5 min on a slate day from 10:00 ET (blind plays open) or 4 h before the first tip,
    whichever is earlier, through the last tip; hourly otherwise."""
    if not tips:
        return SLOW_POLL
    first = min(tips)
    ten_et = datetime.combine(first.astimezone(ET).date(), time(FAST_FROM_ET_HOUR), tzinfo=ET)
    if min(first - FAST_FROM, ten_et) <= now <= max(tips):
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
    try:
        state = edge_store.get_state(conn)
        last = _parse_ts(state.get("nba:last_news_step"))
        tips = [t for _, t in nightly.todays_games(conn, nightly.NBA, nightly.slate_date(now))]
        if last is not None and now - last < interval(now, tips):
            return 0
        edge_store.set_state(conn, "nba:last_news_step", now.isoformat(), now)
        n = store(conn, parse(await bdl.player_injuries(), await bdl.teams()), now)
        edge_store.set_state(conn, "nba:news_ok_at", now.isoformat(), now)
        edge_store.set_state(conn, "news_error", "", now)
        if n:
            log.info("nba news: %d status changes", n)
        return n
    except Exception as e:  # noqa: BLE001 - news never blocks odds
        log.exception("nba news step failed")
        try:
            conn.rollback()
            edge_store.set_state(conn, "news_error", f"{type(e).__name__}: {e}"[:300], now)
        except Exception:  # noqa: BLE001 - the database itself is down; the tick carries on
            log.exception("nba news: could not record news_error")
        return 0


# ---- screening picks --------------------------------------------------------------------------

PLAYABLE = frozenset({CLEARED, "Probable", "Available"})  # any other status (Out, Doubtful, Questionable,
                                                          # Day-To-Day, Suspension, new ones) blocks a pick
SETTLE = timedelta(minutes=10)   # a price counts as post-news only if seen this long after the change
ROTATION_SIZE = 8
ROTATION_GAMES = 10
ROTATION_RECENT = timedelta(days=45)  # games older than this (last season's backfill) don't count


def _ts(v) -> datetime | None:
    if isinstance(v, datetime):
        return v
    return _parse_ts(v) if isinstance(v, str) else None


def screen(rows: list[dict], news: dict[int, dict], rotations: dict[str, set[int]],
           player_team: dict[int, str]) -> list[dict]:
    """Drop props on a player who may not play (any status but cleared/Probable/Available), and props whose
    price was last seen before news on his team settled: his own status change or a rotation
    teammate's, within SETTLE. Opponent news is out of scope (phase 1)."""
    latest: dict[str, datetime] = {}  # team -> latest status change among its rotation
    for pid, n in news.items():
        if pid in rotations.get(n["team"], ()):
            t = latest.get(n["team"])
            latest[n["team"]] = n["changed_at"] if t is None or n["changed_at"] > t else t
    out = []
    for r in rows:
        pid = r.get("bdl_player_id")
        own = news.get(pid) if pid is not None else None
        if own and own["status"] not in PLAYABLE:
            continue
        team = player_team.get(pid) or (own or {}).get("team")
        changes = [t for t in (latest.get(team), own["changed_at"] if own else None) if t is not None]
        seen = _ts(r.get("observed_at"))
        if changes and (seen is None or seen < max(changes) + SETTLE):
            continue
        out.append(r)
    return out


def rotation(conn, teams: set[str], now: datetime) -> tuple[dict[str, set[int]], dict[int, str]]:
    """(team -> its 8 players with the most average minutes over their last 10 games,
    player -> team of his latest game) for the given teams, from edge_player_games in the last 45 days."""
    if not teams:
        return {}, {}
    with conn.cursor() as cur:
        cur.execute(
            """WITH g AS (SELECT bdl_player_id, team, minutes, game_date,
                                 row_number() OVER (PARTITION BY bdl_player_id ORDER BY game_date DESC) AS rn
                          FROM edge_player_games WHERE game_date >= %s),
                    p AS (SELECT bdl_player_id, (array_agg(team ORDER BY game_date DESC))[1] AS team,
                                 avg(minutes) AS mpg
                          FROM g WHERE rn <= %s GROUP BY bdl_player_id)
               SELECT bdl_player_id, team, mpg FROM p WHERE team = ANY(%s)""",
            ((now - ROTATION_RECENT).date(), ROTATION_GAMES, sorted(teams)))
        rows = cur.fetchall()
    conn.rollback()
    player_team = {pid: team for pid, team, _ in rows}
    rotations: dict[str, set[int]] = {}
    for team in teams:
        top = sorted((r for r in rows if r[1] == team), key=lambda r: r[2] or 0, reverse=True)[:ROTATION_SIZE]
        rotations[team] = {r[0] for r in top}
    return rotations, player_team


def screen_conn(conn, rows: list[dict], now: datetime) -> list[dict]:
    """screen() with news, rotations and teams read from the database."""
    news = load(conn)
    teams = {n["team"] for n in news.values()}
    rotations, player_team = rotation(conn, teams, now)
    return screen(rows, news, rotations, player_team)

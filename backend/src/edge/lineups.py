# backend/src/edge/lineups.py
"""Who started and who sat, per NBA game, from ESPN's public box scores (news layer phase 2 data,
spec docs/superpowers/specs/2026-12-19-edge-news-layer-design.md).

    python -m src.edge.lineups backfill 2026-10-20 2026-12-18

reads each day's finished games and writes edge_nba_lineups: one row per player with starter / did-not-play
(and ESPN's reason) and minutes, matched to BallDontLie ids by name within the team. Read-only on ESPN.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from datetime import date, datetime, timedelta

import httpx

from src.edge.players import ET, normalize_name
from src.edge.teams import ABBR_BY_NAME

log = logging.getLogger(__name__)

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_TO_BDL = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
_BDL = frozenset(ABBR_BY_NAME.values())
MIN_INTERVAL = 0.5


def bdl_abbr(espn: str) -> str | None:
    a = ESPN_TO_BDL.get(espn, espn)
    return a if a in _BDL else None


def minutes_of(stats: list) -> float:
    """ESPN's MIN cell ('30', '12:30' or '--') as minutes."""
    if not stats:
        return 0.0
    v = str(stats[0])
    try:
        if ":" in v:
            m, s = v.split(":", 1)
            return int(m) + int(s) / 60
        return float(v)
    except ValueError:
        return 0.0


def parse_summary(js: dict) -> list[dict]:
    """One row per athlete of a FINISHED game; [] for a game in progress or not started."""
    comp = js["header"]["competitions"][0]
    if not comp["status"]["type"].get("completed"):
        return []
    game_id = int(js["header"]["id"])
    tip = datetime.fromisoformat(comp["date"].replace("Z", "+00:00"))
    day = tip.astimezone(ET).date()
    rows = []
    for t in js["boxscore"]["players"]:
        team = bdl_abbr(t["team"]["abbreviation"])
        if team is None:
            log.warning("lineups: unknown ESPN team %s in game %s", t["team"]["abbreviation"], game_id)
            continue
        for a in t["statistics"][0]["athletes"]:
            name = a["athlete"]["displayName"]
            dnp = bool(a.get("didNotPlay"))
            rows.append({"espn_game_id": game_id, "game_date": day, "team": team, "player_name": name,
                         "player_norm": normalize_name(name), "starter": bool(a.get("starter")), "dnp": dnp,
                         "reason": a.get("reason") or None, "minutes": 0.0 if dnp else minutes_of(a.get("stats") or [])})
    return rows


def match_bdl(conn, rows: list[dict]) -> None:
    """Fill bdl_player_id by normalized name within the team, from edge_player_games around the date,
    falling back to edge_players. Unmatched rows keep None."""
    if not rows:
        return
    day = rows[0]["game_date"]
    with conn.cursor() as cur:
        cur.execute("""SELECT DISTINCT p.bdl_player_id, p.odds_name, g.team FROM edge_players p
                       JOIN edge_player_games g ON g.bdl_player_id = p.bdl_player_id
                       WHERE p.bdl_player_id IS NOT NULL AND g.game_date BETWEEN %s AND %s""",
                    (day - timedelta(days=30), day + timedelta(days=1)))
        known = {(team, normalize_name(name)): pid for pid, name, team in cur.fetchall()}
    conn.rollback()
    for r in rows:
        r["bdl_player_id"] = known.get((r["team"], r["player_norm"]))


def store(conn, rows: list[dict]) -> int:
    with conn.cursor() as cur:
        for r in rows:
            cur.execute("""INSERT INTO edge_nba_lineups (espn_game_id, game_date, team, player_name, player_norm,
                                                         bdl_player_id, starter, dnp, reason, minutes)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                           ON CONFLICT (espn_game_id, player_norm) DO UPDATE SET
                             team = EXCLUDED.team, player_name = EXCLUDED.player_name,
                             bdl_player_id = EXCLUDED.bdl_player_id, starter = EXCLUDED.starter,
                             dnp = EXCLUDED.dnp, reason = EXCLUDED.reason, minutes = EXCLUDED.minutes""",
                        (r["espn_game_id"], r["game_date"], r["team"], r["player_name"], r["player_norm"],
                         r.get("bdl_player_id"), r["starter"], r["dnp"], r["reason"], r["minutes"]))
    conn.commit()
    return len(rows)


async def _get(client: httpx.AsyncClient, path: str, params: dict) -> dict:
    await asyncio.sleep(MIN_INTERVAL)
    r = await client.get(f"{ESPN}/{path}", params=params, timeout=20.0)
    r.raise_for_status()
    return r.json()


async def backfill(conn, start: date, end: date, transport: httpx.AsyncBaseTransport | None = None) -> int:
    """Every finished game from start to end (ET dates, inclusive). Returns player rows written."""
    written = 0
    async with httpx.AsyncClient(transport=transport) as client:
        d = start
        while d <= end:
            board = await _get(client, "scoreboard", {"dates": d.strftime("%Y%m%d")})
            for ev in board.get("events", []):
                rows = parse_summary(await _get(client, "summary", {"event": ev["id"]}))
                match_bdl(conn, rows)
                written += store(conn, rows)
            log.info("lineups %s: %d games", d, len(board.get("events", [])))
            d += timedelta(days=1)
    return written


def main(argv: list[str]) -> int:
    import psycopg2
    from src.config import settings
    if len(argv) != 4 or argv[1] != "backfill":
        print("usage: python -m src.edge.lineups backfill START END", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO)
    url = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
    conn = psycopg2.connect(url)
    try:
        n = asyncio.run(backfill(conn, date.fromisoformat(argv[2]), date.fromisoformat(argv[3])))
    finally:
        conn.close()
    print(f"lineups: {n} player rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

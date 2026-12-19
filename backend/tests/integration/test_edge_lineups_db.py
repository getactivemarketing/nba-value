"""ESPN lineup backfill against a throwaway Postgres and a fake ESPN. Needs EDGE_TEST_DB_URL."""
import asyncio
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import psycopg2
import pytest
from sqlalchemy import create_engine

from src.database import Base
import src.models  # noqa: F401  registers the edge tables
from src.edge import lineups

URL = os.environ.get("EDGE_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not URL, reason="EDGE_TEST_DB_URL not set")
EDGE_TABLES = [t for name, t in Base.metadata.tables.items() if name.startswith("edge_")]
FIX = json.loads((Path(__file__).parent.parent / "fixtures" / "espn_summary_401910133.json").read_text())


@pytest.fixture
def conn():
    engine = create_engine(URL)
    Base.metadata.drop_all(engine, tables=EDGE_TABLES)
    Base.metadata.create_all(engine, tables=EDGE_TABLES)
    engine.dispose()
    c = psycopg2.connect(URL)
    yield c
    c.close()


def test_backfill_writes_rows_and_matches_bdl_ids(conn, monkeypatch):
    monkeypatch.setattr(lineups, "MIN_INTERVAL", 0)
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO edge_players (odds_name, bdl_player_id, team, match_method, confidence, updated_at)
                       VALUES ('Isaiah Hartenstein', 555, 'OKC', 'exact', 1, %s)""", (now,))
        cur.execute("""INSERT INTO edge_player_games (bdl_player_id, bdl_game_id, season, game_date, team, opponent,
                       is_home, minutes, pts, reb, ast, fg3m, stl, blk, tov)
                       VALUES (555, 1, 2026, '2026-12-16', 'OKC', 'BOS', true, 30, 0,0,0,0,0,0,0)""")
    conn.commit()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/scoreboard"):
            return httpx.Response(200, json={"events": [{"id": "401910133"}]})
        return httpx.Response(200, json=FIX)

    n = asyncio.run(lineups.backfill(conn, date(2026, 12, 18), date(2026, 12, 18), httpx.MockTransport(handler)))
    assert n == 24
    with conn.cursor() as cur:
        cur.execute("SELECT bdl_player_id, starter FROM edge_nba_lineups WHERE player_norm = 'isaiah hartenstein'")
        assert cur.fetchone() == (555, True)
        cur.execute("SELECT count(*) FROM edge_nba_lineups WHERE dnp")
        assert cur.fetchone()[0] == 3
    # idempotent: a second run rewrites the same rows
    asyncio.run(lineups.backfill(conn, date(2026, 12, 18), date(2026, 12, 18), httpx.MockTransport(handler)))
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM edge_nba_lineups")
        assert cur.fetchone()[0] == 24

"""NBA injury news store against a throwaway Postgres. Needs EDGE_TEST_DB_URL."""
import os
from datetime import datetime, timedelta, timezone

import psycopg2
import pytest
from sqlalchemy import create_engine

from src.database import Base
import src.models  # noqa: F401  registers the edge tables
from src.edge import nba_news, store

URL = os.environ.get("EDGE_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not URL, reason="EDGE_TEST_DB_URL not set")
NOW = datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(minutes=5)
EDGE_TABLES = [t for name, t in Base.metadata.tables.items() if name.startswith("edge_")]


@pytest.fixture
def conn():
    engine = create_engine(URL)
    Base.metadata.drop_all(engine, tables=EDGE_TABLES)
    Base.metadata.create_all(engine, tables=EDGE_TABLES)
    engine.dispose()
    c = psycopg2.connect(URL)
    yield c
    c.close()


def parsed(status="Questionable", pid=7, team="ATL"):
    return {pid: {"team": team, "player_name": "A B", "status": status, "description": "x", "return_date": None}}


def test_store_new_status_sets_changed_at(conn):
    assert nba_news.store(conn, parsed(), NOW) == 1
    row = nba_news.load(conn)[7]
    assert row["status"] == "Questionable" and row["changed_at"] == NOW and row["seen_at"] == NOW


def test_store_same_status_keeps_changed_at(conn):
    nba_news.store(conn, parsed(), NOW)
    assert nba_news.store(conn, parsed(), LATER) == 0
    row = nba_news.load(conn)[7]
    assert row["changed_at"] == NOW and row["seen_at"] == LATER


def test_store_status_change_moves_changed_at(conn):
    nba_news.store(conn, parsed("Questionable"), NOW)
    assert nba_news.store(conn, parsed("Out"), LATER) == 1
    row = nba_news.load(conn)[7]
    assert row["status"] == "Out" and row["changed_at"] == LATER


def test_store_dropped_player_becomes_cleared(conn):
    nba_news.store(conn, parsed("Out"), NOW)
    assert nba_news.store(conn, {}, LATER) == 1
    row = nba_news.load(conn)[7]
    assert row["status"] == nba_news.CLEARED and row["changed_at"] == LATER
    assert nba_news.store(conn, {}, LATER + timedelta(minutes=5)) == 0
    assert nba_news.load(conn)[7]["changed_at"] == LATER


def test_store_cleared_player_back_on_list_is_a_change(conn):
    nba_news.store(conn, parsed("Out"), NOW)
    nba_news.store(conn, {}, LATER)
    t = LATER + timedelta(minutes=5)
    assert nba_news.store(conn, parsed("Questionable"), t) == 1
    assert nba_news.load(conn)[7]["changed_at"] == t


def test_store_unmatched_player_stored(conn):
    """No edge_players row for this BallDontLie id: still stored with its team."""
    nba_news.store(conn, parsed(pid=12345, team="BOS"), NOW)
    assert nba_news.load(conn)[12345]["team"] == "BOS"


def test_fresh_reads_last_successful_poll(conn):
    assert nba_news.fresh(conn, NOW) is False
    store.set_state(conn, "nba:news_ok_at", NOW.isoformat(), NOW)
    assert nba_news.fresh(conn, NOW + timedelta(minutes=19)) is True
    assert nba_news.fresh(conn, NOW + timedelta(minutes=21)) is False


def test_store_refuses_empty_poll_after_a_full_list(conn):
    """An empty answer when we had a real list is a feed fault, not 20 players healing at once."""
    full = {pid: parsed("Out", pid=pid)[pid] for pid in range(1, 12)}
    nba_news.store(conn, full, NOW)
    with pytest.raises(nba_news.SuspectPoll):
        nba_news.store(conn, {}, LATER)
    assert all(r["status"] == "Out" for r in nba_news.load(conn).values())


class FakeBdl:
    def __init__(self, rows=None, fail=False):
        self.rows, self.fail, self.calls = rows or [], fail, 0

    async def player_injuries(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return self.rows

    async def teams(self):
        return {1: "ATL"}


RAW = [{"player": {"id": 7, "first_name": "A", "last_name": "B", "team_id": 1}, "status": "Out",
        "description": "x", "return_date": None}]


def test_step_polls_and_marks_ok(conn):
    import asyncio
    bdl = FakeBdl(RAW)
    assert asyncio.run(nba_news.nba_news_step(conn, bdl, NOW)) == 1
    assert nba_news.fresh(conn, NOW) is True
    assert asyncio.run(nba_news.nba_news_step(conn, bdl, NOW + timedelta(minutes=10))) == 0  # hourly off-slate
    assert bdl.calls == 1


def test_step_error_never_raises_and_is_not_fresh(conn):
    import asyncio
    assert asyncio.run(nba_news.nba_news_step(conn, FakeBdl(fail=True), NOW)) == 0
    assert nba_news.fresh(conn, NOW) is False
    assert "boom" in store.get_state(conn)["news_error"]


@pytest.mark.asyncio
async def test_tick_polls_news_before_locking_picks(conn):
    from src.edge import worker
    from src.edge.config import NBA
    from tests.integration.test_edge_store_db import _FakeOdds

    class Bdl(FakeBdl):
        async def roster(self, team):
            return []

    out = await worker.tick(conn, _FakeOdds([]), Bdl(RAW), NOW.replace(hour=5), sports=[NBA])
    assert out["news"] == 1
    assert nba_news.load(conn)[7]["status"] == "Out"

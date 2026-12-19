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


def _game(cur, pid, team, day, minutes):
    cur.execute("""INSERT INTO edge_player_games (bdl_player_id, bdl_game_id, season, game_date, team, opponent,
                                                  is_home, minutes, pts, reb, ast, fg3m, stl, blk, tov)
                   VALUES (%s, %s, 2026, %s, %s, 'BOS', true, %s, 0, 0, 0, 0, 0, 0, 0)""",
                (pid, 1000 + day, f"2026-12-{day:02d}", team, minutes))


def test_rotation_top_eight_by_recent_minutes_and_latest_team(conn):
    with conn.cursor() as cur:
        for pid in range(1, 11):              # ten ATL players, pid 10 plays most
            for day in range(1, 4):
                _game(cur, pid, "ATL", day, 10 + pid)
        _game(cur, 99, "ATL", 1, 40)           # traded: latest game is for MIA
        _game(cur, 99, "MIA", 5, 40)
    conn.commit()
    rotations, team = nba_news.rotation(conn, {"ATL"}, datetime(2026, 12, 10, tzinfo=timezone.utc))
    assert rotations["ATL"] == {3, 4, 5, 6, 7, 8, 9, 10}
    assert 99 not in team and 99 not in rotations["ATL"]  # traded to MIA: not an ATL player any more
    assert team[5] == "ATL"


def test_screen_conn_drops_price_before_teammate_news(conn):
    with conn.cursor() as cur:
        for pid in (1, 2):
            _game(cur, pid, "ATL", 1, 30)
    conn.commit()
    nba_news.store(conn, parsed("Out", pid=2), NOW)
    row = {"player": "P1", "bdl_player_id": 1, "observed_at": (NOW - timedelta(minutes=1)).isoformat()}
    assert nba_news.screen_conn(conn, [row], NOW) == []
    later = dict(row, observed_at=(NOW + timedelta(minutes=15)).isoformat())
    assert nba_news.screen_conn(conn, [later], NOW) == [later]


def test_nightly_includes_todays_news(conn):
    """Injury news for teams on today's slate, by game; cleared players and other teams left out."""
    from src.edge import nightly
    tip = datetime(2026, 12, 20, 0, 10, tzinfo=timezone.utc)  # 7:10 pm ET on 12-19
    store.upsert_events(conn, [{"event_id": "g1", "sport": "basketball_nba", "home_team": "Boston Celtics",
                                "away_team": "Detroit Pistons", "commence_time": tip}])
    def p(pid, team, status):
        return {pid: {"team": team, "player_name": f"P{pid}", "status": status, "description": None,
                      "return_date": None}}
    nba_news.store(conn, {**p(1, "BOS", "Questionable"), **p(2, "DET", "Out"), **p(3, "LAL", "Out"),
                          **p(4, "BOS", "Out")}, NOW)
    nba_news.store(conn, {**p(1, "BOS", "Questionable"), **p(2, "DET", "Out"), **p(3, "LAL", "Out")}, LATER)
    got = nightly.nightly(conn, NOW)["news"]
    assert [(n["event_id"], n["team"], n["player"], n["status"]) for n in got] == [
        ("g1", "BOS", "P1", "Questionable"), ("g1", "DET", "P2", "Out")]
    assert got[0]["changed_at"] == NOW.isoformat()


def test_admin_status_reports_news_feed(conn):
    from src.edge import views
    store.set_state(conn, "news_error", "RuntimeError: boom", NOW)
    store.set_state(conn, "nba:news_ok_at", NOW.isoformat(), NOW)
    st = views.status(conn, NOW)
    assert st["news_error"] == "RuntimeError: boom" and st["news_ok_at"] == NOW.isoformat()


def test_rotation_ignores_players_without_recent_games(conn):
    """Last season's backfill: a player who hasn't played in 45+ days is not in anyone's rotation."""
    with conn.cursor() as cur:
        for pid in range(1, 9):
            _game(cur, pid, "ATL", 1, 20)
        cur.execute("""INSERT INTO edge_player_games (bdl_player_id, bdl_game_id, season, game_date, team, opponent,
                       is_home, minutes, pts, reb, ast, fg3m, stl, blk, tov)
                       VALUES (77, 9, 2025, '2026-04-10', 'ATL', 'BOS', true, 40, 0,0,0,0,0,0,0)""")
    conn.commit()
    rotations, team = nba_news.rotation(conn, {"ATL"}, datetime(2026, 12, 10, tzinfo=timezone.utc))
    assert 77 not in rotations["ATL"] and 77 not in team
    assert rotations["ATL"] == set(range(1, 9))


def test_status_column_holds_a_long_status(conn):
    nba_news.store(conn, parsed("Out For Season (Personal)"), NOW)
    assert nba_news.load(conn)[7]["status"] == "Out For Season (Personal)"


def test_step_never_raises_even_before_the_poll(conn, monkeypatch):
    import asyncio
    from src.edge import nightly

    def boom(*a, **k):
        raise RuntimeError("db hiccup")
    monkeypatch.setattr(nightly, "todays_games", boom)
    assert asyncio.run(nba_news.nba_news_step(conn, FakeBdl(RAW), NOW)) == 0
    assert "db hiccup" in store.get_state(conn)["news_error"]


def test_nightly_flags_stale_news_while_games_remain(conn):
    from src.edge import nightly
    tip = datetime(2026, 12, 20, 0, 10, tzinfo=timezone.utc)
    store.upsert_events(conn, [{"event_id": "g1", "sport": "basketball_nba", "home_team": "Boston Celtics",
                                "away_team": "Detroit Pistons", "commence_time": tip}])
    assert nightly.nightly(conn, NOW)["news_stale"] is True
    store.set_state(conn, "nba:news_ok_at", NOW.isoformat(), NOW)
    assert nightly.nightly(conn, NOW)["news_stale"] is False
    assert nightly.nightly(conn, tip + timedelta(hours=1))["news_stale"] is False  # no games left tonight

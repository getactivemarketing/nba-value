"""Observe-only pick rechecks against a throwaway Postgres. Needs EDGE_TEST_DB_URL."""
import os
from datetime import datetime, timedelta, timezone

import psycopg2
import pytest
from psycopg2.extras import RealDictCursor
from sqlalchemy import create_engine

from src.database import Base
import src.models  # noqa: F401  registers the edge tables
from src.edge import opportunities, rechecks, store, worker
from src.edge.config import NBA, NFL
from src.edge.engine import Fair, Priced
from src.edge.quotes import Quote

URL = os.environ.get("EDGE_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not URL, reason="EDGE_TEST_DB_URL not set")
NOW = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(minutes=5)
EDGE_TABLES = [t for name, t in Base.metadata.tables.items() if name.startswith("edge_")]
BOOKS = ("pinnacle", "draftkings", "fanduel")  # the -110/-110 consensus: fair 50%


@pytest.fixture
def conn():
    engine = create_engine(URL)
    Base.metadata.drop_all(engine, tables=EDGE_TABLES)
    Base.metadata.create_all(engine, tables=EDGE_TABLES)
    engine.dispose()
    c = psycopg2.connect(URL)
    yield c
    c.close()


def quote(book, side, price, at):
    return Quote("e1", "player_points", "Jayson Tatum", side, 27.5, book, price, None, at)


def market(at, betmgm=115, books=BOOKS):
    qs = [quote(b, s, -110, at) for b in books for s in ("over", "under")]
    return qs + ([quote("betmgm", "over", betmgm, at)] if betmgm is not None else [])


def seed(conn, book="betmgm", sport="basketball_nba", tip=NOW + timedelta(hours=2), first_seen=NOW):
    store.upsert_events(conn, [{"event_id": "e1", "sport": sport, "home_team": "Detroit Pistons",
                                "away_team": "Boston Celtics", "commence_time": tip}])
    opportunities.record(conn, [Priced(quote(book, "over", 115, first_seen), Fair(0.5, 3, True), 0.075, True, False)],
                         first_seen)


def poll(conn, at, qs):
    store.write_quotes(conn, qs)
    store.retire_missing(conn, ["e1"], list(NBA.prop_markets), at)


def rows(conn):
    conn.rollback()
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM edge_rechecks")
        return cur.fetchall()


def test_records_price_fair_and_ev_from_the_poll(conn):
    seed(conn)
    poll(conn, LATER, market(LATER, betmgm=110))
    assert rechecks.record(conn, ["e1"], LATER) == 1
    [r] = rows(conn)
    assert r["checked_at"] == LATER and r["still_offered"] is True and r["price_at_check"] == 110
    assert float(r["fair_prob"]) == pytest.approx(0.5) and float(r["ev"]) == pytest.approx(0.05)


def test_waits_five_minutes(conn):
    seed(conn)
    at = LATER - timedelta(seconds=1)
    poll(conn, at, market(at))
    assert rechecks.record(conn, ["e1"], at) == 0
    assert rows(conn) == []


def test_first_check_is_never_overwritten(conn):
    seed(conn)
    poll(conn, LATER, market(LATER, betmgm=110))
    rechecks.record(conn, ["e1"], LATER)
    later = LATER + timedelta(minutes=5)
    poll(conn, later, market(later, betmgm=130))
    assert rechecks.record(conn, ["e1"], later) == 0
    assert rows(conn)[0]["price_at_check"] == 110


def test_pulled_line_is_recorded_as_not_offered(conn):
    seed(conn)
    poll(conn, LATER, market(LATER, betmgm=None))
    rechecks.record(conn, ["e1"], LATER)
    [r] = rows(conn)
    assert r["still_offered"] is False and (r["price_at_check"], r["fair_prob"], r["ev"]) == (None, None, None)


def test_thin_market_keeps_the_price_without_an_ev(conn):
    seed(conn)
    poll(conn, LATER, market(LATER, books=("pinnacle",)))
    rechecks.record(conn, ["e1"], LATER)
    [r] = rows(conn)
    assert r["still_offered"] is True and r["price_at_check"] == 115 and r["fair_prob"] is None and r["ev"] is None


def test_ignores_quotes_older_than_this_poll(conn):
    seed(conn)
    store.write_quotes(conn, market(NOW))  # cached, not re-polled
    rechecks.record(conn, ["e1"], LATER)
    assert rows(conn)[0]["still_offered"] is False


def test_only_polled_events(conn):
    seed(conn)
    poll(conn, LATER, market(LATER))
    assert rechecks.record(conn, [], LATER) == 0
    assert rechecks.record(conn, ["other"], LATER) == 0


@pytest.mark.parametrize("kw", [{"book": "novig"}, {"book": "prophetx"}, {"sport": NFL.key}, {"tip": LATER}])
def test_skips_exchanges_nfl_and_tipped_games(conn, kw):
    seed(conn, **kw)
    poll(conn, LATER, market(LATER))
    assert rechecks.record(conn, ["e1"], LATER) == 0


def test_safe_record_swallows_errors_and_leaves_the_connection_usable(conn):
    seed(conn)
    with conn.cursor() as cur:
        cur.execute("DROP TABLE edge_rechecks")
    conn.commit()
    assert rechecks.safe_record(conn, ["e1"], LATER) == 0
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM edge_opportunities")
        assert cur.fetchone()[0] == 1


class _Client:
    def __init__(self, broken=False):
        self.broken = broken

    async def get_game_odds(self, sport):
        return [], _Usage()

    async def get_events(self, sport):
        return [], _Usage()

    async def get_event_odds(self, eid, sport):
        return {}, _Usage()


class _Usage:
    last, remaining, used = 1, 4_000_000, 1


async def tick_once(conn, monkeypatch):
    async def none(*a, **k):
        return None
    monkeypatch.setattr(worker, "parse_event", lambda data, now: market(now))
    monkeypatch.setattr(worker.players, "resolve_new_players", none)
    state = {"last_events_refresh": LATER.isoformat()}
    return await worker._tick_sport(conn, _Client(), None, NBA, state, 1, LATER)


async def test_tick_rechecks_after_a_props_poll(conn, monkeypatch):
    seed(conn)
    await tick_once(conn, monkeypatch)
    assert len(rows(conn)) == 1


async def test_tick_survives_a_recheck_failure_with_picks_unchanged(conn, monkeypatch):
    seed(conn)
    with conn.cursor() as cur:
        cur.execute("DROP TABLE edge_rechecks")
    conn.commit()
    out = await tick_once(conn, monkeypatch)
    with conn.cursor() as cur:
        cur.execute("SELECT last_seen_at FROM edge_opportunities")
        assert cur.fetchone()[0] == LATER
    assert out["opportunities"] == 1

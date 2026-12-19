from datetime import date, datetime, timedelta, timezone

from src.edge import nba_news

NOW = datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc)


def raw(pid=7, team_id=1, status="Day-To-Day", desc="x", ret="2026-12-22"):
    return {"player": {"id": pid, "first_name": "A", "last_name": "B", "team_id": team_id},
            "status": status, "description": desc, "return_date": ret}


def test_parse_maps_team_and_status():
    assert nba_news.parse([raw()], {1: "ATL"}) == {
        7: {"team": "ATL", "player_name": "A B", "status": "Day-To-Day", "description": "x",
            "return_date": date(2026, 12, 22)}}


def test_parse_skips_unknown_team():
    assert nba_news.parse([raw(team_id=99)], {1: "ATL"}) == {}


def test_parse_tolerates_missing_return_date():
    assert nba_news.parse([raw(ret=None)], {1: "ATL"})[7]["return_date"] is None


def test_poll_interval_fast_on_game_window():
    tips = [NOW + timedelta(hours=3), NOW + timedelta(hours=5)]
    assert nba_news.interval(NOW, tips) == timedelta(minutes=5)        # within 4 h of first tip
    assert nba_news.interval(NOW + timedelta(hours=5), tips) == timedelta(minutes=5)  # at last tip


def test_poll_interval_slow_off_window():
    tips = [NOW + timedelta(hours=6)]
    assert nba_news.interval(NOW, tips) == timedelta(minutes=60)       # more than 4 h before
    assert nba_news.interval(NOW + timedelta(hours=7), tips) == timedelta(minutes=60)  # after last tip
    assert nba_news.interval(NOW, []) == timedelta(minutes=60)          # no games

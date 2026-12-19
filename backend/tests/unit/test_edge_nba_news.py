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


def test_parse_truncates_long_status():
    assert nba_news.parse([raw(status="X" * 60)], {1: "ATL"})[7]["status"] == "X" * 40


def test_parse_tolerates_missing_return_date():
    assert nba_news.parse([raw(ret=None)], {1: "ATL"})[7]["return_date"] is None


def test_poll_interval_fast_on_game_window():
    tips = [NOW + timedelta(hours=3), NOW + timedelta(hours=5)]
    assert nba_news.interval(NOW, tips) == timedelta(minutes=5)        # within 4 h of first tip
    assert nba_news.interval(NOW + timedelta(hours=5), tips) == timedelta(minutes=5)  # at last tip


def test_poll_interval_slow_off_window():
    tips = [datetime(2026, 12, 20, 0, 10, tzinfo=timezone.utc)]        # 7:10 pm ET on 12-19
    assert nba_news.interval(datetime(2026, 12, 19, 14, 59, tzinfo=timezone.utc), tips) == timedelta(minutes=60)  # 9:59 ET
    assert nba_news.interval(tips[0] + timedelta(minutes=1), tips) == timedelta(minutes=60)  # after last tip
    assert nba_news.interval(NOW, []) == timedelta(minutes=60)          # no games


def test_poll_interval_fast_from_10_et_on_a_slate_day():
    """Blind plays open at 10:00 ET and need fresh news: poll fast from then, not only 4 h before tip."""
    tips = [datetime(2026, 12, 20, 0, 10, tzinfo=timezone.utc)]        # 7:10 pm ET on 12-19
    assert nba_news.interval(datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc), tips) == timedelta(minutes=5)  # 10:00 ET


# ---- screen ---------------------------------------------------------------------------------

T = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)
ROT = {"ATL": {1, 2, 3, 4, 5, 6, 7, 8}, "BOS": {21, 22}}
TEAM = {**{i: "ATL" for i in range(1, 10)}, 21: "BOS", 22: "BOS"}


def prop(pid=1, observed=T):
    return {"player": f"P{pid}", "bdl_player_id": pid, "observed_at": observed, "event_id": "e1"}


def news(pid, status, changed=T - timedelta(hours=5), team=None):
    return {pid: {"team": team or TEAM.get(pid, "ATL"), "status": status, "changed_at": changed}}


def test_screen_drops_blocking_statuses():
    for st in ("Out", "Doubtful", "Questionable", "Day-To-Day", "Out For Season", "Suspension", "Something New"):
        assert nba_news.screen([prop(1)], news(1, st), ROT, TEAM) == [], st
    for st in (nba_news.CLEARED, "Probable", "Available"):
        assert nba_news.screen([prop(1)], news(1, st), ROT, TEAM) == [prop(1)], st


def test_screen_drops_price_seen_before_teammate_news():
    n = news(2, "Out", changed=T)
    assert nba_news.screen([prop(1, observed=T - timedelta(minutes=5))], n, ROT, TEAM) == []
    # books need time to react: a poll 5 min after the news is still too early, 10 min is enough
    assert nba_news.screen([prop(1, observed=T + timedelta(minutes=5))], n, ROT, TEAM) == []
    assert nba_news.screen([prop(1, observed=T + timedelta(minutes=10))], n, ROT, TEAM) == [prop(1, T + timedelta(minutes=10))]


def test_screen_drops_price_seen_before_own_status_cleared():
    """He was Questionable and was just cleared: the price we saw predates that news."""
    n = news(1, nba_news.CLEARED, changed=T)
    assert nba_news.screen([prop(1, observed=T - timedelta(minutes=1))], n, ROT, TEAM) == []


def test_screen_ignores_non_rotation_teammate():
    assert nba_news.screen([prop(1, observed=T - timedelta(minutes=5))], news(9, "Out", changed=T), ROT, TEAM) \
        == [prop(1, T - timedelta(minutes=5))]


def test_screen_ignores_other_team_news():
    assert nba_news.screen([prop(1, observed=T - timedelta(minutes=5))], news(21, "Out", changed=T), ROT, TEAM) \
        == [prop(1, T - timedelta(minutes=5))]


def test_screen_accepts_iso_observed_at():
    r = prop(1, observed=(T - timedelta(minutes=5)).isoformat())
    assert nba_news.screen([r], news(2, "Out", changed=T), ROT, TEAM) == []


def test_screen_player_without_news_kept():
    assert nba_news.screen([prop(1)], {}, ROT, TEAM) == [prop(1)]


def test_screen_unknown_team_uses_news_team():
    """Player not in player_team (no box score yet): his own status still blocks him."""
    assert nba_news.screen([prop(50)], news(50, "Out", team="ATL"), ROT, TEAM) == []

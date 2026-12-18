import dataclasses
from datetime import datetime, timedelta, timezone

from src.edge import nightly
from src.edge.social import blind
from src.edge.social.nba_matchup import Panel
from src.edge.social.nfl_matchup import NflPanel

NOW = datetime(2026, 11, 16, 20, tzinfo=timezone.utc)
TIP = NOW + timedelta(hours=3)


def row(player="A One", event="e1", ev=0.08, tip=TIP, market="player_points", side="over", line=20.5, **kw):
    r = {"event_id": event, "matchup": "Detroit Pistons @ Boston Celtics", "commence_time": tip.isoformat(),
         "market": market, "market_label": "Points", "player": player, "side": side, "line": line,
         "bet": "x", "book": "fanduel", "price": 116, "fair_prob": 0.52, "ev": ev, "n_books": 9,
         "verify": False, "form_flag": False, "form": {"hits": 8, "games": 10, "rate": 0.8}, "bdl_player_id": 1}
    r.update(kw)
    return r


def panel(fav=True):
    return Panel(fav, 25, 20, 10, 25.0, 1.0, 34.0)


def panels_for(rows, fav=True):
    return {blind.panel_key(r): panel(fav) for r in rows}


def test_select_excludes_top5_players_and_unfavorable():
    rows = [row("A", "e1", 0.09), row("B", "e2", 0.08), row("C", "e3", 0.07)]
    panels = panels_for(rows)
    panels[blind.panel_key(rows[2])] = panel(False)
    out = blind.select(rows, {"A"}, panels, NOW)
    assert [r["player"] for r in out] == ["B"]


def test_select_missing_panel_is_not_favorable():
    rows = [row("A", "e1")]
    assert blind.select(rows, set(), {}, NOW) == []


def test_select_accepts_nfl_panel():
    r = row("A")
    p = {blind.panel_key(r): NflPanel(True, 3, 0.2, None, ["def_soft"])}
    assert blind.select([r], set(), p, NOW) == [r]


def test_select_requires_60_min_before_tip():
    ok = row("A", "e1", tip=NOW + timedelta(minutes=60))
    late = row("B", "e2", tip=NOW + timedelta(minutes=59))
    started = row("C", "e3", tip=NOW - timedelta(minutes=5))
    rows = [ok, late, started]
    assert [r["player"] for r in blind.select(rows, set(), panels_for(rows), NOW)] == ["A"]


def test_select_one_per_game_and_max_three():
    rows = [row("A", "e1", 0.09), row("B", "e1", 0.08), row("C", "e2", 0.07), row("D", "e3", 0.06),
            row("E", "e4", 0.05)]
    out = blind.select(rows, set(), panels_for(rows), NOW)
    assert [r["player"] for r in out] == ["A", "C", "D"]


def test_select_drops_ineligible_and_non_props():
    thin = row("A", "e1", n_books=4)
    verify = row("B", "e2", verify=True)
    game = row("", "e3", market="h2h")
    rows = [thin, verify, game]
    assert blind.select(rows, set(), panels_for(rows), NOW) == []


def test_select_uses_tonights_pick_filter():
    """Blind plays take the same bets Tonight's Picks may: 50%+ to win and EV no higher than 10%.
    Below-50% blind plays went 10-26, -14.0u (17 wins expected) through 2026-12-17."""
    longshot = row("A", "e1", 0.06, fair_prob=0.49)
    too_good = row("B", "e2", 0.11, fair_prob=0.56)
    ok = row("C", "e3", 0.05, fair_prob=0.50)
    rows = [longshot, too_good, ok]
    assert [r["player"] for r in blind.select(rows, set(), panels_for(rows), NOW)] == ["C"]


def test_select_ranks_likely_winners_first():
    coin = row("A", "e1", 0.09, fair_prob=0.52)
    likely = row("B", "e2", 0.03, fair_prob=0.58)
    rows = [coin, likely]
    assert [r["player"] for r in blind.select(rows, set(), panels_for(rows), NOW, n=1)] == ["B"]


def test_zero_qualifying_returns_empty():
    assert blind.select([], set(), {}, NOW) == []


def test_panel_key_normalizes_line():
    assert blind.panel_key(row(line=20.5)) == blind.panel_key(row(line="20.50"))


def test_blind_card_has_no_identity_fields():
    names = {f.name for f in dataclasses.fields(blind.BlindCard)}
    assert not names & {"player", "team", "opponent", "matchup", "event_id", "home_team", "away_team"}


def play(**kw):
    p = {"sport": "nba", "n": 7, "position": "F", "market_label": "Points", "side": "over", "line": 20.5,
         "price": 116, "ev": 0.1, "n_books": 9, "commence_time": TIP,
         "form": {"hits": 8, "games": 10, "rate": 0.8, "avg": 24.3, "avg_games": 10}, "panel": dataclasses.asdict(panel())}
    p.update(kw)
    return p


def test_tip_label_hides_a_lone_tip_time():
    other = TIP + timedelta(hours=1)
    assert blind.to_card(play(), {"e1": TIP}).tip_label == "Tonight"
    assert blind.to_card(play(), {"e1": TIP, "e2": other}).tip_label == "Tonight"  # a time would name the game
    assert blind.to_card(play(), {}).tip_label == "Tonight"


def test_tip_label_is_et_when_games_share_the_tip():
    # 23:00 UTC in November is 6:00 PM ET
    two = {"e1": TIP, "e2": TIP, "e3": TIP + timedelta(hours=1)}
    assert blind.to_card(play(), two).tip_label == "6:00 PM ET"


def test_tip_label_counts_games_not_props():
    # several props from one lone game are one tip: still "Tonight"
    assert blind.tip_label(TIP, {"e1": TIP}) == "Tonight"
    assert blind.to_card(play(), {"e1": TIP, "e2": TIP + timedelta(hours=2)}).tip_label == "Tonight"


def test_to_card_carries_form_and_no_identity():
    c = blind.to_card(play(), {"e1": TIP, "e2": TIP})
    assert (c.l10_hits, c.l10_games, c.l10_avg, c.l10_avg_games) == (8, 10, 24.3, 10)
    assert c.n == 7 and c.position == "F" and c.price == 116
    assert c.panel["opp_vs_pos_rank"] == 25
    assert blind.to_card(play(form=None), {"e1": TIP}).l10_hits is None


def test_explain_template():
    p = {"n_books": 9, "fair_prob": 0.49, "book": "fanduel", "price": 116}
    assert blind.explain(p) == "9 books price this at 49%; FanDuel pays +116, which needs only 46%."
    assert "-110" in blind.explain({**p, "price": -110}) and "52%" in blind.explain({**p, "price": -110})


# ---- build_panels (DB reads faked) ----------------------------------------------------------

from src.edge import matchups, matchups_store, players  # noqa: E402
from src.edge.social import nba_matchup  # noqa: E402


class FakeCur:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        pass

    def fetchall(self):
        return self.rows


class FakeConn:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.rollbacks = 0

    def cursor(self, **kw):
        return FakeCur(self.rows)

    def commit(self):
        pass

    def rollback(self):
        self.rollbacks += 1


def _good():
    return nba_matchup.TeamRanks("X", {("F", "player_points"): 25}, drtg_rank=20, pace_rank=5)


def _bad():
    return nba_matchup.TeamRanks("Y", {("F", "player_points"): 1}, drtg_rank=2, pace_rank=5)


def test_nba_panel_uses_the_opponents_ranks_for_home_and_away(monkeypatch):
    usage = nba_matchup.PlayerUsage(25.0, 25.0, 34.0, 34.0, 40)
    # DET (away) is a soft defense, BOS (home) a tough one
    monkeypatch.setattr(nba_matchup, "load_context",
                        lambda conn, season: ({"DET": _good(), "BOS": _bad()}, lambda pid: usage))
    games = [{"game_date": NOW.date() - timedelta(days=i + 1), "minutes": 30.0, "pts": 20 + i, "reb": 0,
              "ast": 0, "fg3m": 0} for i in range(10)]
    monkeypatch.setattr(players, "load_recent_games", lambda conn, ids: {1: games, 2: games})
    home = row("Home Guy", "e1", bdl_player_id=1)
    away = row("Away Guy", "e1", bdl_player_id=2)
    for r in (home, away):
        r["matchup"] = "Detroit Pistons @ Boston Celtics"
    conn = FakeConn([("Home Guy", "BOS", "F"), ("Away Guy", "DET", "F")])
    out = blind.build_panels(conn, "nba", [home, away], NOW)
    assert out[blind.panel_key(home)].favorable is True   # faces DET's ranks
    assert out[blind.panel_key(away)].favorable is False  # faces BOS's ranks
    assert out[blind.panel_key(home)].opp_vs_pos_rank == 25 and out[blind.panel_key(away)].opp_vs_pos_rank == 1
    assert (home["team"], home["position"]) == ("BOS", "F") and (away["team"], away["position"]) == ("DET", "F")
    assert home["home_team"] == "Boston Celtics" and home["away_team"] == "Detroit Pistons"
    assert home["form"]["avg"] == 24.5 and home["form"]["hits"] == 8  # mean of 20..29
    assert home["form"]["avg_games"] == 10


def test_nba_panels_skip_players_not_in_the_game_and_fail_closed_on_errors(monkeypatch):
    usage = nba_matchup.PlayerUsage(25.0, 25.0, 34.0, 34.0, 40)
    monkeypatch.setattr(nba_matchup, "load_context", lambda conn, season: ({"DET": _good()}, lambda pid: usage))
    monkeypatch.setattr(players, "load_recent_games", lambda conn, ids: {})
    r = row("Trade Guy", bdl_player_id=1)
    assert blind.build_panels(FakeConn([("Trade Guy", "LAL", "F")]), "nba", [r], NOW) == {}

    def boom(conn, season):
        raise RuntimeError("no db")
    monkeypatch.setattr(nba_matchup, "load_context", boom)
    conn = FakeConn([("Trade Guy", "BOS", "F")])
    assert blind.build_panels(conn, "nba", [r], NOW) == {} and conn.rollbacks == 1


def test_nfl_panel_is_favorable_on_def_soft_tailwind(monkeypatch):
    ctx = matchups.build_context([], [], {}, 2026, 99)
    monkeypatch.setattr(matchups_store, "load", lambda conn, seasons: ([], []))
    monkeypatch.setattr(matchups, "build_context", lambda *a: ctx)
    monkeypatch.setattr(matchups, "resolve_player", lambda c, player, teams: ("k", "KC", "RB", "DET"))
    tag = [{"key": "def_soft", "direction": "tailwind", "detail": ""}]
    good = row("Rb One", "e1", market="player_rush_yds", tags=tag, matchup="Detroit Lions @ Kansas City Chiefs")
    flat = row("Rb Two", "e2", market="player_rush_yds", tags=[], matchup="Detroit Lions @ Kansas City Chiefs")
    out = blind.build_panels(FakeConn(), "nfl", [good, flat], NOW)
    assert out[blind.panel_key(good)].favorable is True
    assert out[blind.panel_key(flat)].favorable is False
    assert (good["team"], good["position"]) == ("KC", "RB")


def test_nfl_panels_fill_last_10_form_from_nfl_box_scores(monkeypatch):
    """Ruling 29: the NFL blind card's form tiles come from content.nfl_recent_form (hits/games) and
    the same games' average."""
    from datetime import date

    from src.edge import nfl_players
    ctx = matchups.build_context([], [], {}, 2026, 99)
    monkeypatch.setattr(matchups_store, "load", lambda conn, seasons: ([], []))
    monkeypatch.setattr(matchups, "build_context", lambda *a: ctx)
    monkeypatch.setattr(matchups, "resolve_player", lambda c, player, teams: ("k", "KC", "RB", "DET"))
    yards = [80, 90, 40, 75, 100, 60, 30, 85, 70, 95, 200]  # newest first; the 11th game is outside the last 10
    games = [{"game_date": date(2026, 11, 9) - timedelta(days=7 * i), "season": 2026, "week": 10 - i,
              "rush_yds": y, "rec_yds": 0, "receptions": 0} for i, y in enumerate(yards)]
    asked = []
    monkeypatch.setattr(nfl_players, "load_games",
                        lambda conn, pid, team, name: asked.append((pid, team, name)) or games)
    r = row("Rb One", "e1", market="player_rush_yds", line=64.5, tags=[], form=None, bdl_player_id=55,
            matchup="Detroit Lions @ Kansas City Chiefs")
    thin = row("Rb Two", "e2", market="player_rush_yds", line=64.5, tags=[], form=None, bdl_player_id=None,
               matchup="Detroit Lions @ Kansas City Chiefs")
    blind.build_panels(FakeConn(), "nfl", [r, thin], NOW)
    assert asked == [(55, "KC", "Rb One")]
    assert r["form"] == {"hits": 7, "games": 10, "rate": 0.7, "avg": 72.5, "avg_games": 10}
    assert thin["form"] is None  # no player id: no form, the card shows "—"


def test_nfl_lone_slot_label_is_the_kickoff_time():
    """Ruling 31: an NFL game alone in its slot shows its kickoff time ("Tonight" is wrong at 1 PM);
    the card draws "kicks off <label>"."""
    sunday_1pm = datetime(2026, 11, 15, 18, 0, tzinfo=timezone.utc)
    snf = datetime(2026, 11, 16, 1, 20, tzinfo=timezone.utc)
    assert blind.tip_label(sunday_1pm, {"g1": sunday_1pm}, "nfl") == "1:00 PM ET"
    assert blind.tip_label(snf, {"g1": snf}, "nfl") == "8:20 PM ET"
    assert blind.tip_label(TIP, {"e1": TIP}, "nba") == "Tonight"  # NBA keeps hiding a lone tip time
    nfl_play = {**play(), "sport": "nfl", "commence_time": sunday_1pm}
    assert blind.to_card(nfl_play, {"g1": sunday_1pm}).tip_label == "1:00 PM ET"


def test_nfl_blind_card_says_kicks_off_at_the_time(monkeypatch):
    from PIL import ImageDraw

    from src.edge.social import cards
    drawn = []
    orig = ImageDraw.ImageDraw.text
    monkeypatch.setattr(ImageDraw.ImageDraw, "text",
                        lambda self, xy, text, *a, **kw: drawn.append(str(text)) or orig(self, xy, text, *a, **kw))
    sunday_1pm = datetime(2026, 11, 15, 18, 0, tzinfo=timezone.utc)
    cards.render_blind(blind.to_card({**play(), "sport": "nfl", "commence_time": sunday_1pm}, {"g1": sunday_1pm}))
    text = "\n".join(drawn)
    assert "kicks off 1:00 PM ET" in text and "tonight" not in text

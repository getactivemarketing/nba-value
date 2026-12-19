from datetime import date, datetime, timedelta, timezone

import pytest

from src.edge import nightly
from src.edge.players import ET

NOW = datetime(2026, 11, 11, 23, 0, tzinfo=timezone.utc)  # 6 pm ET


def row(player, game, book="betmgm", ev=0.05, price=-150, fair=0.62, n_books=8, flag=False, verify=False,
        market="player_points"):
    return {"event_id": game, "matchup": f"{game} matchup", "commence_time": "2026-11-12T00:10:00+00:00",
            "market": market, "market_label": "Points", "player": player, "side": "over", "line": 20.5,
            "bet": f"{player} Over 20.5 Points", "book": book, "price": price, "fair_prob": fair, "ev": ev,
            "n_books": n_books, "verify": verify, "form": {"hits": 6, "games": 10, "rate": 0.6},
            "form_flag": flag, "bdl_player_id": 1}


def test_eligible_skips_players_not_matched_to_box_scores():
    """A player with no box-score id can never be graded (11-23: Nic Claxton blocked the recap)."""
    unmatched = {**row("Claxton", "g2"), "bdl_player_id": None}
    assert [r["player"] for r in nightly.eligible([row("A", "g1"), unmatched])] == ["A"]
    assert nightly.pick_per_game([unmatched], {"g2"}, set()) == []


def test_eligible_keeps_only_well_priced_props_that_are_not_cold():
    rows = [row("A", "g1"), row("B", "g2", n_books=4), row("C", "g3", flag=True), row("D", "g4", verify=True),
            row("", "g5", market="h2h")]
    assert [r["player"] for r in nightly.eligible(rows)] == ["A"]


def test_top5_eligible_keeps_coin_flips_or_better_and_drops_suspect_big_edges():
    # Edges over 10% are mostly stale or wrong lines (they hit about 5 points under their fair price).
    rows = [row("A", "g1", fair=0.55), row("B", "g2", fair=0.50), row("Z", "g6", fair=0.499),
            row("C", "g3", ev=0.10), row("D", "g4", ev=0.101), row("E", "g5", n_books=4)]
    assert [r["player"] for r in nightly.top5_eligible(rows)] == ["A", "B", "C"]
    assert [r["player"] for r in nightly.eligible(rows)] == ["A", "B", "Z", "C", "D"]  # blind plays: no hit-rate rule


def test_top_picks_take_likely_winners_first_then_fill_to_five():
    # 55%+ bets lead, by edge; 50-55% bets fill the open spots, by edge; still one per game and player.
    rows = [row("A", "g1", fair=0.56, ev=0.02), row("B", "g2", fair=0.60, ev=0.04),
            row("C", "g3", fair=0.52, ev=0.09), row("D", "g4", fair=0.51, ev=0.03),
            row("E", "g5", fair=0.53, ev=0.05), row("F", "g6", fair=0.50, ev=0.01),
            row("G", "g1", fair=0.52, ev=0.08)]  # g1 already has A, a likely winner
    assert [r["player"] for r in nightly.top_picks(nightly.top5_eligible(rows))] == ["B", "A", "C", "E", "D"]


def test_parlay_prefers_likely_winners_at_its_book():
    rows = [row("A", "g1", fair=0.52, ev=0.09), row("B", "g1", fair=0.58, ev=0.03),
            row("C", "g2", fair=0.57, ev=0.03), row("D", "g3", fair=0.56, ev=0.03)]
    assert [l["player"] for l in nightly.best_parlay(nightly.top5_eligible(rows))["legs"]] == ["B", "C", "D"]


def test_top_picks_take_the_best_edge_per_game_and_per_player():
    rows = [row("A", "g1", ev=0.09), row("B", "g1", ev=0.08), row("A", "g2", ev=0.07, book="bovada"),
            row("C", "g2", ev=0.03), row("D", "g3", ev=0.06), row("E", "g4", ev=0.05), row("F", "g5", ev=0.04),
            row("G", "g6", ev=0.02)]
    assert [r["player"] for r in nightly.top_picks(rows)] == ["A", "D", "E", "F", "C"]


def test_parlay_is_built_at_the_one_book_with_the_most_legs_then_the_best_value():
    rows = [row(p, f"g{i}", book="betmgm", ev=0.04) for i, p in enumerate("ABCDE")]
    rows += [row(p, f"g{i}", book="bovada", ev=0.10) for i, p in enumerate("FGHI")]  # 4 legs only
    rows += [row("J", "g0", book="betmgm", ev=0.01)]  # a weaker 2nd leg in g0: one leg per game
    p = nightly.best_parlay(rows)
    assert p["book"] == "betmgm" and [l["player"] for l in p["legs"]] == list("ABCDE")


def test_parlay_math_multiplies_prices_and_chances():
    rows = [row(p, f"g{i}", price=100, fair=0.55) for i, p in enumerate("ABC")]
    p = nightly.best_parlay(rows)
    assert p["decimal"] == pytest.approx(8.0) and p["american"] == 700
    assert p["hit_prob"] == pytest.approx(0.55 ** 3, abs=1e-4)
    assert p["ev"] == pytest.approx(8 * 0.55 ** 3 - 1, abs=1e-4)


def test_no_parlay_under_three_legs():
    assert nightly.best_parlay([row("A", "g1"), row("B", "g2")]) is None


@pytest.mark.parametrize("results, outcome, profit", [
    (["win", "win", "win"], "win", 7.0),
    (["win", "loss", None], "loss", -1.0),
    (["win", None, "win"], None, None),
    (["win", "push", "win"], "win", 3.0),  # a push drops out: pays 2 x 2
    (["push", "void", "push"], "push", 0.0),
])
def test_parlay_result(results, outcome, profit):
    legs = [{"price": 100, "result": r} for r in results]
    assert nightly.parlay_result(legs) == (outcome, profit)


def test_slate_date_is_the_et_day():
    assert nightly.slate_date(NOW) == date(2026, 11, 11)
    assert nightly.slate_date(NOW + timedelta(hours=4)) == date(2026, 11, 11)  # 11 pm ET, same slate


def _t(h, m):  # ET wall time on 2026-11-18 -> aware UTC
    return datetime(2026, 11, 18, h, m, tzinfo=ET).astimezone(timezone.utc)


def test_waves_group_games_tipping_within_an_hour_of_the_first():
    games = [("a", _t(19, 10)), ("b", _t(19, 42)), ("c", _t(20, 11)), ("d", _t(20, 12)), ("e", _t(21, 48)),
             ("f", _t(22, 11))]
    w = nightly.waves(games)
    assert [x.event_ids for x in w] == [("a", "b"), ("c", "d"), ("e", "f")]
    assert w[0].lock_at == _t(18, 40) and w[2].first_tip == _t(21, 48)  # 30 min before the first tip


def test_a_game_exactly_an_hour_later_starts_the_next_wave():
    assert [x.event_ids for x in nightly.waves([("a", _t(19, 0)), ("b", _t(20, 0))])] == [("a",), ("b",)]


def test_pick_per_game_takes_each_games_best_and_skips_players():
    rows = [row("A", "g1", fair=0.52, ev=0.09), row("B", "g1", fair=0.58, ev=0.03),
            row("C", "g2", fair=0.60, ev=0.05), row("D", "g3", fair=0.60, ev=0.05)]
    picks = nightly.pick_per_game(rows, {"g1", "g2"}, skip_players={"C"})
    assert [r["player"] for r in picks] == ["B"]

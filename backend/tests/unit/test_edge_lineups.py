import json
from datetime import date
from pathlib import Path

from src.edge import lineups

FIX = json.loads((Path(__file__).parent.parent / "fixtures" / "espn_summary_401910133.json").read_text())


def by_name(rows):
    return {r["player_name"]: r for r in rows}


def test_parse_summary_starters():
    rows = lineups.parse_summary(FIX)
    assert {r["team"] for r in rows} == {"OKC", "CHA"}
    for team in ("OKC", "CHA"):
        assert sum(r["starter"] for r in rows if r["team"] == team) == 5
    h = by_name(rows)["Isaiah Hartenstein"]
    assert h["starter"] is True and h["dnp"] is False and h["minutes"] == 30.0
    assert h["espn_game_id"] == 401910133 and h["game_date"] == date(2026, 12, 18)  # 7 pm ET 12-18
    assert h["player_norm"] == "isaiah hartenstein"


def test_parse_summary_dnp_reason():
    c = by_name(lineups.parse_summary(FIX))["Alex Caruso"]
    assert c["dnp"] is True and c["reason"] == "LEFT ANKLE SPRAIN" and c["minutes"] == 0.0 and c["starter"] is False


def test_parse_summary_skips_unfinished_games():
    live = json.loads(json.dumps(FIX))
    live["header"]["competitions"][0]["status"]["type"]["completed"] = False
    assert lineups.parse_summary(live) == []


def test_espn_abbr_mapping():
    assert [lineups.bdl_abbr(a) for a in ("GS", "NY", "SA", "NO", "UTAH", "WSH", "OKC")] == \
        ["GSW", "NYK", "SAS", "NOP", "UTA", "WAS", "OKC"]


def test_parse_minutes_handles_blank_and_colon():
    assert lineups.minutes_of(["30"]) == 30.0
    assert lineups.minutes_of(["--"]) == 0.0
    assert lineups.minutes_of([]) == 0.0
    assert lineups.minutes_of(["12:30"]) == 12.5

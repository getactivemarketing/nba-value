"""runner.social_step with every DB helper faked (no DB, no network) and a FakePoster."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import settings
from src.edge import nightly
from src.edge.social import blind, cards, content, headshots, ledger, poster as poster_mod, runner
from src.edge.social.poster import PostResult, UrlLookup

NOV16_11ET = datetime(2026, 11, 16, 16, 0, tzinfo=timezone.utc)  # EST: 11:00 ET = 16:00 UTC
OCT21_11ET = datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)  # EDT: 11:00 ET = 15:00 UTC
DAY = date(2026, 11, 16)
TIP = datetime(2026, 11, 17, 0, 30, tzinfo=timezone.utc)  # 7:30 PM ET 11/16


class FakePoster:
    def __init__(self, dry_run=False, ok=True, retryable=False, url=None):
        self.dry_run, self.ok, self.retryable, self.url = dry_run, ok, retryable, url
        self.calls = []

    def post(self, texts, images):
        self.calls.append((texts, images))
        return PostResult(self.ok, "sub-1" if self.ok else None, [], self.url, retryable=self.retryable,
                          error=None if self.ok else "boom")

    def lookup(self, sid):
        return UrlLookup("unknown")


class FakeLedger:
    def __init__(self):
        self.rows, self.brake, self.next_id = {}, False, 1

    def claim(self, conn, sport, kind, key, now, *, dry_run=False):
        r = self.rows.get((kind, key))
        if r is None:
            r = self.rows[(kind, key)] = {"id": self.next_id, "sport": sport, "kind": kind, "key": key,
                                          "status": "pending", "attempts": 1, "image": None, "post_url": None}
            self.next_id += 1
            return ledger.Claim(r["id"], 1)
        if r["status"] == "failed" and r["attempts"] < ledger.MAX_ATTEMPTS:
            r["status"], r["attempts"] = "pending", r["attempts"] + 1
            return ledger.Claim(r["id"], r["attempts"])
        return None

    def finish(self, conn, claim, status, now, *, text, image=None, media_url=None, submission_id=None,
               post_url=None, detail=None):
        r = next(r for r in self.rows.values() if r["id"] == claim.id)
        r.update(status=status, text=text, image=image, submission_id=submission_id, post_url=post_url,
                 detail=detail)
        return True

    def find(self, conn, kind, key):
        return self.rows.get((kind, key))

    def statuses(self, kind=None):
        return {k: r["status"] for (kd, k), r in self.rows.items() if kind is None or kd == kind}


def _sheet(n, tip=TIP):
    return [{"player": f"P{i}", "matchup": "A @ B", "commence_time": tip.isoformat()} for i in range(n)]


class World:
    """What the faked DB helpers return."""

    def __init__(self):
        self.live_rows, self.gate, self.legs, self.blind_plays = [], "pass", [], []
        self.wave_legs, self.unlocked = {}, set()
        self.news_blocked: set[str] = set()
        self.final_events, self.receipts, self.cheatsheet = [], [], []
        self.recorded = []
        self.second = None  # None: the second source agrees with the event's score
        self.clock = None   # wall clock runner._utcnow() returns (step() sets it to the pass's now)
        self.mono = 0.0     # runner._monotonic(): the pass budget clock
        self.unknown_noted = []
        self.blind_players_today, self.cheatsheet_exclude = set(), None
        self.last_blind = None  # when the sport's last blind play went out (posted or dry run)
        self.record_calls, self.record_rejects = [], set()
        self.recap_plays = []
        self.slate_locked, self.slate_events = True, []


def _play(n=1, **kw):
    return {"sport": "nba", "n": n, "slate_date": DAY, "event_id": "e1", "market": "player_points",
            "market_label": "Points", "player": "A One", "side": "over", "line": 20.5, "book": "fanduel",
            "price": 116, "fair_prob": 0.49, "ev": 0.08, "n_books": 9, "form": None, "position": "F",
            "panel": None, "commence_time": TIP, **kw}


def _live(**kw):
    return {"event_id": "e1", "market": "player_points", "player": "A One", "side": "over", "line": 20.5,
            "book": "fanduel", "price": 116, "ev": 0.06, "fair_prob": 0.49, "commence_time": TIP.isoformat(), "n_books": 9,
            "verify": False, "form_flag": False, "bdl_player_id": 1, **kw}


@pytest.fixture
def world(monkeypatch):
    w, led = World(), FakeLedger()
    monkeypatch.setattr(settings, "social_sports", "nba")
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind,recap,receipt")
    for name in ("claim", "finish", "find"):
        monkeypatch.setattr(ledger, name, getattr(led, name))
    monkeypatch.setattr(ledger, "brake_tripped", lambda conn, sport, now: led.brake)
    monkeypatch.setattr(ledger, "unresolved", lambda conn, now, limit=5: [])
    monkeypatch.setattr(ledger, "unknown_submissions", lambda conn, now, limit=5: [])
    monkeypatch.setattr(ledger, "note_submission", lambda conn, claim, sid, media_url=None: None)
    monkeypatch.setattr(runner, "_live_rows", lambda conn, sport, now: w.live_rows)
    monkeypatch.setattr(runner, "_news_screen",
                        lambda conn, sport, rows, now: [r for r in rows if r["player"] not in w.news_blocked])
    monkeypatch.setattr(runner, "_gate", lambda conn, sport: w.gate)
    monkeypatch.setattr(runner, "_top_legs", lambda conn, sport, day: w.legs)
    monkeypatch.setattr(runner, "_wave_legs", lambda conn, sport, day: w.wave_legs)
    monkeypatch.setattr(runner, "_unlocked_event_ids", lambda conn, sport, day: set(w.unlocked))
    monkeypatch.setattr(runner, "_blind_to_post", lambda conn, sport, now: w.blind_plays)
    monkeypatch.setattr(runner, "_slate_tips", lambda conn, sport, day: {"e1": TIP})
    monkeypatch.setattr(runner, "_today_teams", lambda conn, sport, day: set())
    monkeypatch.setattr(runner, "_final_events", lambda conn, sport, now: w.final_events)
    monkeypatch.setattr(runner, "_receipt_candidates", lambda conn, sport, now: w.receipts)
    monkeypatch.setattr(content, "recap_plays", lambda conn, sport, day: [dict(p) for p in w.recap_plays] if day == DAY else [])
    monkeypatch.setattr(runner, "_slate_locked", lambda conn, sport, day: w.slate_locked)
    monkeypatch.setattr(runner, "_slate_events", lambda conn, sport, day: list(w.slate_events))
    monkeypatch.setattr(runner, "_assign_teams", lambda conn, sport, rows: None)
    monkeypatch.setattr(runner, "_box_line", lambda conn, sport, play: (None, None))
    def cheatsheet_rows(conn, sport, rows, exclude=frozenset()):
        w.cheatsheet_exclude = set(exclude)
        return w.cheatsheet
    monkeypatch.setattr(runner, "_cheatsheet_rows", cheatsheet_rows)
    monkeypatch.setattr(runner, "_blind_players", lambda conn, sport, day: set(w.blind_players_today))
    monkeypatch.setattr(runner, "_second_source", lambda conn, sport, ev: w.second if w.second is not None
                        else (ev["home_score"], ev["away_score"]))
    monkeypatch.setattr(runner, "_headshots_due", lambda conn, sport, now: False)
    monkeypatch.setattr(runner, "_blind_due", lambda conn, sport, now: True)
    monkeypatch.setattr(runner, "_last_blind_post", lambda conn, sport: w.last_blind)
    monkeypatch.setattr(runner, "_utcnow", lambda: w.clock)
    monkeypatch.setattr(runner, "_monotonic", lambda: w.mono)
    monkeypatch.setattr(runner, "_note_unknown", lambda conn, now: w.unknown_noted.append(now))
    monkeypatch.setattr(blind, "build_panels", lambda conn, sport, rows, now: {})
    monkeypatch.setattr(blind, "select", lambda rows, top5, panels, now: [r for r in rows if r.get("pick")])

    def record(conn, sport, picks, panels, now):
        w.record_calls.append([p["player"] for p in picks])
        ok = [p for p in picks if p["player"] not in w.record_rejects]  # record()'s cross-tick limits
        w.recorded.extend(ok)
        ns = list(range(len(w.recorded) - len(ok) + 1, len(w.recorded) + 1))
        w.blind_plays.extend(_play(n, player=p["player"], event_id=p["event_id"]) for n, p in zip(ns, ok))
        return ns
    monkeypatch.setattr(blind, "record", record)
    monkeypatch.setattr(cards, "render_recap", lambda *a, **k: [b"png:render_recap"])
    for name in ("render_blind", "render_cheatsheet", "render_final", "render_receipt"):
        monkeypatch.setattr(cards, name, lambda *a, _n=name, **k: f"png:{_n}".encode())
    monkeypatch.setattr(cards, "render_value", lambda *a, **k: [b"png:render_value"])

    async def no_png(*a, **k):
        return None
    monkeypatch.setattr(headshots, "fetch_png", no_png)
    monkeypatch.setattr(headshots, "fetch_logo", no_png)
    w.ledger = led
    CURRENT["world"] = w
    return w


CURRENT = {}


async def step(now, p, clock=None):
    CURRENT["world"].clock = clock or now
    return await runner.social_step(object(), now, poster=p, http=object())


# ---- the brief's tests ------------------------------------------------------------------------

async def test_dry_run_never_calls_blotato(world, monkeypatch):
    called = []
    monkeypatch.setattr(poster_mod.blotato, "upload_media", lambda *a, **k: called.append("upload"))
    monkeypatch.setattr(poster_mod.blotato, "post_thread", lambda *a, **k: called.append("post"))
    monkeypatch.setattr(settings, "twitter_posting_enabled", True)
    monkeypatch.setattr(settings, "social_dry_run", True)
    world.cheatsheet = _sheet(6)
    world.clock = NOV16_11ET
    await runner.social_step(object(), NOV16_11ET, http=object())  # default poster
    assert called == []
    row = world.ledger.rows[("cheatsheet", "cheatsheet:nba:2026-11-16")]
    assert row["status"] == "dry_run" and row["image"] == b"png:render_cheatsheet"


def test_default_poster_is_dry_run_unless_both_switches_say_post(monkeypatch):
    for enabled, dry, real in ((False, False, False), (True, True, False), (False, True, False), (True, False, True)):
        monkeypatch.setattr(settings, "twitter_posting_enabled", enabled)
        monkeypatch.setattr(settings, "social_dry_run", dry)
        assert isinstance(runner.default_poster(), poster_mod.BlotatoPoster) is real


async def test_brake_stops_all_posting(world):
    world.ledger.brake = True
    world.cheatsheet = _sheet(6)
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    p = FakePoster()
    out = await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.rows == {}
    assert out["nba"]["brake"] is True


async def test_blind_waits_for_gate_pass(world):
    world.live_rows = [_live(pick=True)]
    p = FakePoster()
    for gate in (None, "fail", "pending"):
        world.gate = gate
        await step(NOV16_11ET, p)
        assert world.recorded == [] and p.calls == []
    world.gate = "pass"
    await step(NOV16_11ET, p)
    assert len(world.recorded) == 1
    assert world.ledger.statuses("blind") == {"blind:nba:1": "posted"}
    texts, images = p.calls[0]
    assert "Blind Play #1" in texts[0] and "/blind/nba/1" in texts[1]
    assert images == [[b"png:render_blind"], []]


async def test_same_key_not_posted_twice_across_ticks(world):
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    world.cheatsheet = _sheet(6)
    p = FakePoster()
    await step(NOV16_11ET, p)
    await step(NOV16_11ET + timedelta(minutes=1), p)
    await step(NOV16_11ET + timedelta(hours=2), p)
    kinds = sorted(t[0][:12] for t, _ in p.calls)
    assert len(p.calls) == 2, kinds  # one cheat sheet, one blind play


@pytest.mark.parametrize("at_11", [OCT21_11ET, NOV16_11ET])
async def test_cheatsheet_fires_at_11_et_across_dst(world, at_11):
    world.cheatsheet = _sheet(6)
    p = FakePoster()
    await step(at_11 - timedelta(minutes=1), p)
    assert p.calls == []
    await step(at_11, p)
    assert len(p.calls) == 1 and "Cheat Sheet" in p.calls[0][0][0]
    day = at_11.date().isoformat()
    assert world.ledger.statuses("cheatsheet") == {f"cheatsheet:nba:{day}": "posted"}


async def test_social_error_does_not_break_tick(world, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db gone")
    monkeypatch.setattr(runner, "_live_rows", boom)
    monkeypatch.setattr(ledger, "unresolved", boom)
    world.final_events = []
    out = await step(NOV16_11ET, FakePoster())
    assert isinstance(out, dict)


async def test_receipt_uses_two_images_without_post_url(world):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "posted", "image": b"orig-card",
                                                    "post_url": None}
    world.receipts = [_receipt()]
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    texts, images = p.calls[0]
    assert images == [[b"png:render_receipt", b"orig-card"]]
    assert "Blind Play #1 was A One" in texts[0] and "/blind/nba/1" in texts[0]


async def test_receipt_quotes_known_post_url_with_one_image(world):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "posted", "image": b"orig-card",
                                                    "post_url": "https://x.com/trulineapp/status/1"}
    world.receipts = [_receipt()]
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    texts, images = p.calls[0]
    assert images == [[b"png:render_receipt"]] and "https://x.com/trulineapp/status/1" in texts[0]


# ---- safety -----------------------------------------------------------------------------------

async def test_blind_skipped_when_ev_gone_or_inside_60_minutes(world):
    world.blind_plays = [_play(1), _play(2, player="B Two")]
    world.live_rows = [_live(player="B Two", commence_time=(NOV16_11ET + timedelta(minutes=59)).isoformat())]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == []
    assert world.ledger.statuses("blind") == {"blind:nba:1": "skipped", "blind:nba:2": "skipped"}


async def test_blind_needs_the_same_book_still_plus_ev(world):
    world.blind_plays = [_play()]
    world.live_rows = [_live(book="betmgm")]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("blind") == {"blind:nba:1": "skipped"}


def _leg(rank, tip=TIP):
    return {"rank": rank, "player": f"P{rank}", "matchup": "A @ B", "commence_time": tip, "event_id": f"e{rank}",
            "market": "player_points", "market_label": "Points", "side": "over", "line": 20.5, "bet": "x",
            "book": "fanduel", "price": 110, "fair_prob": 0.5, "ev": 0.05, "n_books": 8,
            "locked_at": TIP - timedelta(hours=2), "slate_date": DAY}


async def test_value_posts_locked_legs_once_and_skips_if_a_game_started(world):
    world.wave_legs = {0: [_leg(0), _leg(1)]}
    p = FakePoster()
    await step(TIP - timedelta(minutes=30), p)  # inside 60 min is fine for value plays
    assert world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "posted"}
    assert "Tonight's picks" in p.calls[0][0][0]
    world.ledger.rows.clear()
    world.wave_legs = {0: [_leg(0), _leg(1, tip=TIP - timedelta(hours=1))]}
    p = FakePoster()
    await step(TIP - timedelta(minutes=30), p)
    assert p.calls == [] and world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "skipped"}


async def test_each_wave_posts_once_with_its_own_key(world):
    late = TIP + timedelta(hours=3)
    world.wave_legs = {0: [_leg(0)], 1: [_leg(1, tip=late)]}
    p = FakePoster()
    await step(TIP - timedelta(hours=2), p)
    assert world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "posted",
                                              "value:nba:2026-11-16:1": "posted"}
    assert len(p.calls) == 2
    await step(TIP - timedelta(hours=2), p)  # a second pass posts nothing new
    assert len(p.calls) == 2


async def test_empty_wave_posts_nothing(world):
    world.wave_legs = {}
    p = FakePoster()
    await step(TIP - timedelta(hours=2), p)
    assert p.calls == [] and world.ledger.statuses("value") == {}


async def test_wave_lead_check_uses_that_waves_own_legs(world):
    """Wave 0 already started; wave 1 is fine and still posts."""
    world.wave_legs = {0: [_leg(0, tip=NOV16_11ET + timedelta(minutes=5))],
                       1: [_leg(1, tip=NOV16_11ET + timedelta(hours=3))]}
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "skipped",
                                              "value:nba:2026-11-16:1": "posted"}
    assert len(p.calls) == 1


async def test_value_card_gets_the_wave_time_and_per_wave_rank(world, monkeypatch):
    seen = []
    monkeypatch.setattr(cards, "render_value", lambda *a, **k: seen.append((a, k)) or [b"p1", b"p2"])
    world.wave_legs = {1: [_leg(4), _leg(5)]}
    p = FakePoster()
    await step(TIP - timedelta(hours=2), p)
    (args, kw), = seen
    assert [l["rank"] for l in args[2]] == [1, 2]
    assert kw["title_time"] == TIP  # no first_tip on the legs: the earliest leg tip
    assert p.calls[0][1] == [[b"p1", b"p2"]]


async def test_value_card_title_uses_the_waves_first_tip(world, monkeypatch):
    seen = []
    monkeypatch.setattr(cards, "render_value", lambda *a, **k: seen.append(k) or [b"p"])
    first = TIP - timedelta(minutes=40)
    world.wave_legs = {0: [{**_leg(0), "first_tip": first}]}
    await step(TIP - timedelta(hours=2), FakePoster())
    assert seen[0]["title_time"] == first


async def test_no_value_receipts_and_no_finals_by_default(world, monkeypatch):
    assert "final" not in settings.__class__.model_fields["social_kinds"].default.split(",")
    assert settings.__class__.model_fields["social_kinds"].default == "cheatsheet,value,blind,recap,receipt"
    world.ledger.rows[("value", "value:nba:2026-11-16:0")] = {"id": 99, "status": "posted", "image": b"v",
                                                             "post_url": None}
    world.receipts = [_receipt(kind="value", n=None, rank=0, bet="A One Over 20.5 Points")]
    world.final_events = [_event()]
    monkeypatch.setattr(content, "posted_plays", lambda conn, eid: [
        {"kind": "blind", "sport": "nba", "n": 1, "player": "A", "market": "player_points", "side": "over",
         "line": 1.5, "price": 100, "result": "win", "profit_units": 1.0}])
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    assert world.ledger.statuses("receipt") == {} and world.ledger.statuses("final") == {}
    assert p.calls == []


def _event(**kw):
    return {"event_id": "e1", "home_team": "Boston Celtics", "away_team": "Detroit Pistons", "commence_time": TIP,
            "status": "final", "completed": True, "home_score": 110, "away_score": 104, **kw}


async def test_final_waits_for_second_source_and_grading(world, monkeypatch):
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind,final,receipt")  # finals are opt-in now
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "posted", "image": None, "post_url": None}
    world.final_events = [_event()]
    plays = [{"kind": "blind", "sport": "nba", "n": 1, "player": "A One", "market": "player_points",
              "side": "over", "line": 20.5, "price": 116, "result": None, "profit_units": None}]
    monkeypatch.setattr(content, "posted_plays", lambda conn, eid: plays)
    monkeypatch.setattr(content, "team_records", lambda conn, sport, start: {})
    world.second = (110, 103)
    p = FakePoster()
    now = TIP + timedelta(hours=3)
    await step(now, p)
    assert p.calls == [] and "final" not in {k for k, _ in world.ledger.rows}  # ungraded: wait
    plays[0].update(result="win", profit_units=1.16)
    await step(now, p)
    assert p.calls == []  # second source disagrees: wait, never post
    world.second = (110, 104)
    await step(now, p)
    assert world.ledger.statuses("final") == {"final:e1": "posted"}
    assert "Detroit Pistons 104, Boston Celtics 110" in p.calls[0][0][0] and "1-0" in p.calls[0][0][0]


async def test_final_ignores_plays_that_were_never_posted(world, monkeypatch):
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind,final,receipt")  # finals are opt-in now
    world.final_events = [_event()]
    monkeypatch.setattr(content, "posted_plays", lambda conn, eid: [
        {"kind": "blind", "sport": "nba", "n": 7, "player": "A", "market": "player_points", "side": "over",
         "line": 1.5, "price": 100, "result": "win", "profit_units": 1.0}])
    p = FakePoster()
    await step(TIP + timedelta(hours=3), p)
    assert world.ledger.statuses("final") == {}


def _value_play(wave, **kw):
    return {"kind": "value", "sport": "nba", "n": 0, "player": "C Three", "market": "player_points",
            "market_label": "Points", "side": "over", "line": 18.5, "price": 105, "result": "win",
            "profit_units": 1.05, "wave": wave, **kw}


@pytest.mark.parametrize("wave, posted_key, included", [
    (0, "value:nba:2026-11-16:0", True),
    (1, "value:nba:2026-11-16:0", False),   # this wave's post never went out
    (None, "value:nba:2026-11-16", True),   # legacy Top 5 keeps the per-slate key
])
async def test_finals_include_value_legs_by_their_wave_post(world, monkeypatch, wave, posted_key, included):
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind,final,receipt")
    world.ledger.rows[("value", posted_key)] = {"id": 99, "status": "posted", "image": None, "post_url": None}
    world.final_events = [_event()]
    monkeypatch.setattr(content, "posted_plays", lambda conn, eid: [_value_play(wave)])
    monkeypatch.setattr(content, "team_records", lambda conn, sport, start: {})
    await step(TIP + timedelta(hours=3), FakePoster())
    assert world.ledger.statuses("final") == ({"final:e1": "posted"} if included else {})


def _receipt(**kw):
    return {"kind": "blind", "sport": "nba", "n": 1, "rank": None, "slate_date": DAY, "event_id": "e1",
            "player": "A One", "market": "player_points", "market_label": "Points", "side": "over", "line": 20.5,
            "price": 116, "ev": 0.08, "panel": None, "position": "F", "result": "win",
            "event": _event(), "matchup": "Detroit Pistons @ Boston Celtics", **kw}


async def test_live_mode_never_receipts_a_dry_run_play(world, monkeypatch):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "dry_run", "image": b"o", "post_url": None}
    world.receipts = [_receipt()]
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    assert p.calls == []
    await step(NOV16_11ET + timedelta(days=1), FakePoster(dry_run=True))
    assert world.ledger.statuses("receipt") == {"receipt:blind:nba:1": "dry_run"}


async def test_receipt_skipped_when_box_score_disagrees_with_the_grade(world, monkeypatch):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "posted", "image": b"o", "post_url": None}
    monkeypatch.setattr(runner, "_box_line", lambda conn, sport, play: (18.0, "18 pts · 2 reb · 1 ast"))
    world.receipts = [_receipt()]
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    assert p.calls == [] and world.ledger.statuses("receipt") == {"receipt:blind:nba:1": "skipped"}


async def test_render_error_marks_failed_and_other_posts_continue(world, monkeypatch):
    def bad(*a, **k):
        raise ValueError("font missing")
    monkeypatch.setattr(cards, "render_cheatsheet", bad)
    world.cheatsheet = _sheet(6)
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert world.ledger.statuses() == {"cheatsheet:nba:2026-11-16": "failed", "blind:nba:1": "posted"}


async def test_unsure_post_is_never_retried_but_upload_failure_is(world):
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    await step(NOV16_11ET, FakePoster(ok=False, retryable=False))
    assert world.ledger.statuses("blind") == {"blind:nba:1": "skipped"}
    world.ledger.rows.clear()
    p = FakePoster(ok=False, retryable=True)
    await step(NOV16_11ET, p)
    assert world.ledger.statuses("blind") == {"blind:nba:1": "failed"}
    await step(NOV16_11ET, p)
    assert len(p.calls) == 2


@pytest.mark.parametrize("when,due", [
    (datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc), True),   # Thu 10:00 EST
    (datetime(2026, 11, 22, 15, 0, tzinfo=timezone.utc), True),   # Sun
    (datetime(2026, 11, 23, 15, 0, tzinfo=timezone.utc), True),   # Mon
    (datetime(2026, 11, 21, 15, 0, tzinfo=timezone.utc), False),  # Sat
    (datetime(2026, 11, 19, 14, 59, tzinfo=timezone.utc), False),  # Thu 9:59
    (datetime(2026, 10, 22, 14, 0, tzinfo=timezone.utc), True),   # Thu 10:00 EDT
])
def test_nfl_cheatsheet_days(when, due):
    assert (runner.cheatsheet_due("nfl", when) is not None) is due


# ---- poster -----------------------------------------------------------------------------------

def test_blotato_poster_uploads_then_posts_thread(monkeypatch):
    up, posted = [], []
    monkeypatch.setattr(poster_mod.blotato, "upload_media", lambda b, filename: up.append(b) or f"u{len(up)}")
    monkeypatch.setattr(poster_mod.blotato, "post_thread",
                        lambda texts, schedule_at, media_urls_per_post: posted.append((texts, schedule_at,
                                                                                       media_urls_per_post))
                        or {"postSubmissionId": "s1"})
    monkeypatch.setattr(poster_mod.blotato, "get_post_status",
                        lambda sid: {"status": "published", "publicUrl": "https://x.com/t/status/9"})
    r = poster_mod.BlotatoPoster().post(["a", "b"], [[b"1", b"2"], []])
    assert posted == [(["a", "b"], None, [["u1", "u2"], []])]
    assert r.ok and r.submission_id == "s1" and r.post_url == "https://x.com/t/status/9"


def test_blotato_poster_failure_modes(monkeypatch):
    monkeypatch.setattr(poster_mod.blotato, "upload_media", lambda b, filename: None)
    r = poster_mod.BlotatoPoster().post(["a"], [[b"1"]])
    assert not r.ok and r.retryable
    monkeypatch.setattr(poster_mod.blotato, "upload_media", lambda b, filename: "u")
    monkeypatch.setattr(poster_mod.blotato, "post_thread", lambda *a, **k: None)
    r = poster_mod.BlotatoPoster().post(["a"], [[b"1"]])
    assert not r.ok and not r.retryable


async def test_post_urls_are_looked_up_later(world, monkeypatch):
    noted = []
    monkeypatch.setattr(ledger, "unresolved", lambda conn, now, limit=5: [(5, "s5")])
    monkeypatch.setattr(ledger, "note_lookup", lambda conn, i, state, post_url=None, error=None:
                        noted.append((i, state, post_url)))

    class P(FakePoster):
        def lookup(self, sid):
            return UrlLookup("published", "https://x.com/t/status/5")
    await step(NOV16_11ET - timedelta(hours=5), P())
    assert noted == [(5, "published", "https://x.com/t/status/5")]


# ---- preview CLI ------------------------------------------------------------------------------

def test_preview_writes_png_and_txt(tmp_path: Path, monkeypatch):
    from src.edge.social import __main__ as cli
    rows = [{"id": 3, "kind": "blind", "key": "blind:nba:1", "text": "hello", "image": memoryview(b"\x89PNG")},
            {"id": 4, "kind": "final", "key": "final:e/1", "text": "bye", "image": None}]
    monkeypatch.setattr(cli, "_dry_runs", lambda conn, since: rows)
    n = cli.export(object(), tmp_path, date(2026, 11, 16))
    files = sorted(p.name for p in tmp_path.iterdir())
    assert n == 2 and files == ["00003_blind_blind-nba-1.png", "00003_blind_blind-nba-1.txt",
                                "00004_final_final-e-1.txt"]
    assert (tmp_path / "00003_blind_blind-nba-1.png").read_bytes() == b"\x89PNG"


def test_blind_pass_runs_every_five_minutes_and_headshots_once_a_day(monkeypatch):
    st = {}
    monkeypatch.setattr(runner.store, "get_state", lambda conn: dict(st))
    monkeypatch.setattr(runner.store, "set_state", lambda conn, k, v, now: st.__setitem__(k, v))
    t = NOV16_11ET
    assert runner._blind_due(None, "nba", t) and not runner._blind_due(None, "nba", t + timedelta(minutes=4))
    assert runner._blind_due(None, "nba", t + timedelta(minutes=5)) and runner._blind_due(None, "nfl", t)
    assert runner._headshots_due(None, "nba", t) and not runner._headshots_due(None, "nba", t + timedelta(hours=12))
    assert runner._headshots_due(None, "nba", t + timedelta(hours=13))  # midnight ET passed


async def test_unknown_rows_are_reconciled_only_when_blotato_confirms(world, monkeypatch):
    confirmed = []
    monkeypatch.setattr(ledger, "unknown_submissions", lambda conn, now, limit=5: [(7, "s7"), (8, "s8")])
    monkeypatch.setattr(ledger, "confirm_posted", lambda conn, i, url: confirmed.append((i, url)) or True)

    class P(FakePoster):
        def lookup(self, sid):
            return UrlLookup("published", "https://x.com/t/status/7") if sid == "s7" else UrlLookup("pending")
    await step(NOV16_11ET - timedelta(hours=5), P())
    assert confirmed == [(7, "https://x.com/t/status/7")]
    await step(NOV16_11ET - timedelta(hours=5), FakePoster(dry_run=True))  # dry run never asks Blotato
    assert len(confirmed) == 1


async def test_unknown_key_is_never_posted_again(world):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 50, "status": "unknown", "attempts": 1, "image": None,
                                                    "post_url": None}
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("blind") == {"blind:nba:1": "unknown"}



# ---- fix round 1: late posts, Blotato stalls, receipt dedupe -----------------------------------

def _advance_clock_on_render(world, monkeypatch, name, by=None, mono=None):
    """The card takes a while to draw: the wall clock (or the pass budget clock) moves on."""
    def render(*a, **k):
        if by is not None:
            world.clock = world.clock + by
        if mono is not None:
            world.mono += mono
        return f"png:{name}".encode()
    monkeypatch.setattr(cards, name, render)


async def test_blind_late_at_post_time_is_skipped_and_never_posted(world, monkeypatch):
    world.blind_plays = [_play()]
    world.live_rows = [_live()]
    _advance_clock_on_render(world, monkeypatch, "render_blind", by=TIP - NOV16_11ET - timedelta(minutes=59))
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == []
    row = world.ledger.rows[("blind", "blind:nba:1")]
    assert row["status"] == "skipped" and row["detail"]["reason"] == "late at post time"


async def test_value_leg_nine_minutes_from_tip_is_skipped(world):
    world.wave_legs = {0: [_leg(0), _leg(1, tip=NOV16_11ET + timedelta(minutes=9))]}
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "skipped"}


async def test_value_late_at_post_time_is_skipped(world, monkeypatch):
    world.wave_legs = {0: [_leg(0), _leg(1, tip=NOV16_11ET + timedelta(minutes=30))]}
    _advance_clock_on_render(world, monkeypatch, "render_value", by=timedelta(minutes=21))
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("value") == {"value:nba:2026-11-16:0": "skipped"}


async def test_cheatsheet_counts_only_props_tipping_ten_minutes_out(world, monkeypatch):
    world.cheatsheet = _sheet(5) + _sheet(1, tip=NOV16_11ET + timedelta(minutes=9))
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("cheatsheet") == {"cheatsheet:nba:2026-11-16": "skipped"}


async def test_cheatsheet_late_at_post_time_is_skipped(world, monkeypatch):
    world.cheatsheet = _sheet(6, tip=NOV16_11ET + timedelta(minutes=30))
    _advance_clock_on_render(world, monkeypatch, "render_cheatsheet", by=timedelta(minutes=21))
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.statuses("cheatsheet") == {"cheatsheet:nba:2026-11-16": "skipped"}


class TimeoutPoster(FakePoster):
    def post(self, texts, images):
        self.calls.append((texts, images))
        raise TimeoutError("blotato stalled")


@pytest.mark.parametrize("bad", [FakePoster(ok=False, retryable=True), TimeoutPoster()])
async def test_first_blotato_failure_stops_the_pass_and_leaves_the_rest_unclaimed(world, bad):
    bad.calls = []
    world.blind_plays = [_play(1), _play(2, player="B Two", event_id="e2")]
    world.live_rows = [_live(), _live(player="B Two", event_id="e2")]
    world.cheatsheet = _sheet(6)
    world.legs = [_leg(0)]
    await step(NOV16_11ET, bad)
    assert len(bad.calls) == 1  # the cheat sheet, the first post; nothing after it
    assert set(world.ledger.statuses()) == {"cheatsheet:nba:2026-11-16"}
    assert world.recorded == []  # no blind play was numbered either


async def test_failed_url_lookup_stops_posting_in_that_pass(world, monkeypatch):
    monkeypatch.setattr(ledger, "unknown_submissions", lambda conn, now, limit=5: [(7, "s7")])
    world.cheatsheet = _sheet(6)
    p = FakePoster()  # lookup() answers UrlLookup("unknown"): Blotato didn't answer
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.ledger.rows == {}


async def test_pass_budget_exhausted_starts_no_more_posts(world, monkeypatch):
    world.blind_plays = [_play(1), _play(2, player="B Two", event_id="e2")]
    world.live_rows = [_live(), _live(player="B Two", event_id="e2")]
    _advance_clock_on_render(world, monkeypatch, "render_blind", mono=runner.SOCIAL_PASS_BUDGET + 1)
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert len(p.calls) == 1 and world.ledger.statuses("blind") == {"blind:nba:1": "posted"}


async def test_url_lookups_respect_the_budget(world, monkeypatch):
    asked = []
    monkeypatch.setattr(ledger, "unresolved", lambda conn, now, limit=5: [(1, "a"), (2, "b")])

    class P(FakePoster):
        def lookup(self, sid):
            asked.append(sid)
            world.mono += runner.SOCIAL_PASS_BUDGET + 1
            return UrlLookup("pending")
    await step(NOV16_11ET - timedelta(hours=5), P())
    assert asked == ["a"]


async def test_receipts_cover_blind_wins_only(world):
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 98, "status": "skipped", "image": None, "post_url": None}
    world.ledger.rows[("value", "value:nba:2026-11-16:0")] = {"id": 99, "status": "posted", "image": b"v",
                                                             "post_url": None}
    same_bet = dict(event_id="e1", player="A One", market="player_points", side="over", line=20.5)
    world.receipts = [_receipt(**same_bet)]
    p = FakePoster()
    await step(NOV16_11ET + timedelta(days=1), p)
    assert world.ledger.statuses("receipt") == {}


async def test_unknown_count_is_noted_every_pass(world):
    await step(NOV16_11ET, FakePoster())
    await step(NOV16_11ET, FakePoster(dry_run=True))
    assert world.unknown_noted == [NOV16_11ET, NOV16_11ET]


# ---- final review fixes ---------------------------------------------------------------------------

async def test_cheatsheet_leaves_out_todays_blind_play_players(world):
    world.blind_players_today = {"A One"}
    world.cheatsheet = _sheet(6)
    await step(NOV16_11ET, FakePoster())
    assert world.cheatsheet_exclude == {"A One"}


@pytest.mark.parametrize("sport, excluded", [("nba", {"A One"}), ("nfl", set())])
async def test_blind_skips_likely_picks_of_unlocked_games(world, monkeypatch, sport, excluded):
    """NBA: the likely pick of each still-unlocked game is kept off blind plays. NFL has no value post."""
    monkeypatch.setattr(settings, "social_sports", sport)
    seen, asked = [], []
    monkeypatch.setattr(blind, "select", lambda rows, top5, panels, now: seen.append(set(top5)) or [])
    real = nightly.pick_per_game
    monkeypatch.setattr(nightly, "pick_per_game",
                        lambda rows, ids, skip: asked.append((set(ids), set(skip))) or real(rows, ids, skip))
    world.unlocked = {"e1"}
    world.live_rows = [_live(fair_prob=0.6)]  # a likely winner: material for e1's pick
    await step(NOV16_11ET, FakePoster())
    assert seen == [excluded]
    if sport == "nba":
        assert asked == [({"e1"}, set())]


async def test_blind_never_selects_a_player_the_news_screen_drops(world, monkeypatch):
    seen = []
    monkeypatch.setattr(blind, "select", lambda rows, top5, panels, now: seen.append([r["player"] for r in rows]) or [])
    world.live_rows = [_live(fair_prob=0.6)]
    world.news_blocked = {"A One"}
    await step(NOV16_11ET, FakePoster())
    assert seen == [[]]


async def test_blind_ignores_likely_picks_of_locked_games(world, monkeypatch):
    seen = []
    monkeypatch.setattr(blind, "select", lambda rows, top5, panels, now: seen.append(set(top5)) or [])
    world.unlocked = {"e2"}  # e1 is locked: its pick is already in _top_legs, not guessed
    world.live_rows = [_live(fair_prob=0.6)]
    await step(NOV16_11ET, FakePoster())
    assert seen == [set()]


# 10:00 ET is 14:00 UTC under EDT (Oct 21) and 15:00 UTC under EST (Nov 16); 22:00 ET is 02:00 / 03:00 UTC.
WINDOW_EDGES = [(datetime(2026, 10, 21, 14, 0, tzinfo=timezone.utc), datetime(2026, 10, 22, 2, 0, tzinfo=timezone.utc)),
                (datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc), datetime(2026, 11, 17, 3, 0, tzinfo=timezone.utc))]


@pytest.mark.parametrize("opens, closes", WINDOW_EDGES)
async def test_blind_posts_only_between_10_and_22_et_across_dst(world, opens, closes):
    late_tip = closes + timedelta(minutes=90)  # 11:30 PM ET, same slate
    world.live_rows = [_live(pick=True, commence_time=late_tip.isoformat())]
    world.blind_plays = [_play(commence_time=late_tip)]
    for t in (opens - timedelta(minutes=1), closes):
        p = FakePoster()
        await step(t, p)
        assert p.calls == [] and world.recorded == [], t  # nothing numbered or posted outside the window
    for t in (opens, closes - timedelta(minutes=1)):
        world.ledger.rows.clear()
        p = FakePoster()
        await step(t, p)
        assert len(p.calls) == 1 and "Blind Play #1" in p.calls[0][0][0], t


async def test_blind_posts_are_20_minutes_apart(world):
    world.live_rows = [_live(pick=True)]
    world.blind_plays = [_play()]
    world.last_blind = NOV16_11ET - timedelta(minutes=19)
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert p.calls == [] and world.recorded == []
    world.last_blind = NOV16_11ET - timedelta(minutes=20)
    await step(NOV16_11ET, p)
    assert len(p.calls) == 1 and world.ledger.statuses("blind") == {"blind:nba:1": "posted"}


async def test_at_most_one_blind_post_per_pass(world):
    world.blind_plays = [_play(1), _play(2, player="B Two", event_id="e2"), _play(3, player="C Three", event_id="e3")]
    world.live_rows = [_live(), _live(player="B Two", event_id="e2"), _live(player="C Three", event_id="e3")]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert len(p.calls) == 1 and world.ledger.statuses("blind") == {"blind:nba:1": "posted"}
    world.last_blind = NOV16_11ET
    await step(NOV16_11ET + timedelta(minutes=20), p)
    assert len(p.calls) == 2 and world.ledger.statuses("blind") == {"blind:nba:1": "posted", "blind:nba:2": "posted"}


async def test_a_skipped_blind_play_does_not_use_up_the_pass(world):
    world.blind_plays = [_play(1), _play(2, player="B Two", event_id="e2")]
    world.live_rows = [_live(player="B Two", event_id="e2")]  # #1 is no longer +EV: skipped
    p = FakePoster(dry_run=True)
    await step(NOV16_11ET, p)
    assert world.ledger.statuses("blind") == {"blind:nba:1": "skipped", "blind:nba:2": "dry_run"}


@pytest.mark.parametrize("show", [True, False])
async def test_final_card_records_follow_the_setting(world, monkeypatch, show):
    """Ruling 30: SOCIAL_SHOW_RECORDS off draws no W-L records (they may not match real standings)."""
    monkeypatch.setattr(settings, "social_show_records", show)
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind,final,receipt")  # finals are opt-in now
    world.ledger.rows[("blind", "blind:nba:1")] = {"id": 99, "status": "posted", "image": None, "post_url": None}
    world.final_events = [_event()]
    monkeypatch.setattr(content, "posted_plays", lambda conn, eid: [
        {"kind": "blind", "sport": "nba", "n": 1, "player": "A One", "market": "player_points",
         "market_label": "Points", "side": "over", "line": 20.5, "price": 116, "result": "win", "profit_units": 1.16}])
    recs = {"BOS": {"w": 9, "l": 3, "t": 0, "games": 12, "label": "9-3"}}
    monkeypatch.setattr(content, "team_records", lambda conn, sport, start: recs)
    got = []
    monkeypatch.setattr(cards, "render_final", lambda event, records, *a, **k: got.append(records) or b"png")
    await step(TIP + timedelta(hours=3), FakePoster())
    assert got == [recs if show else {}]


async def test_headshot_refresh_runs_inside_the_pass_budget(world, monkeypatch):
    refreshed = []

    async def refresh(conn, sport, teams, now, http, stop=None):
        refreshed.append(stop)
        return 0
    monkeypatch.setattr(headshots, "refresh", refresh)
    monkeypatch.setattr(runner, "_headshots_due", lambda conn, sport, now: True)
    await step(NOV16_11ET, FakePoster())
    assert len(refreshed) == 1 and refreshed[0] is not None  # gets the budget check to stop between teams
    world.unknown_noted = []
    monkeypatch.setattr(runner, "_note_unknown", lambda conn, now: setattr(world, "mono", world.mono + 999))
    await step(NOV16_11ET, FakePoster())
    assert len(refreshed) == 1  # past the budget: not started


def test_blind_receipt_and_final_and_cheatsheet_wording():
    site = settings.site_url.rstrip("/")
    assert content.blind_receipt_text(4, "Rb One", -110, "nfl").startswith(
        "✅ CASHED. Blind Play #4 was Rb One.\n\nCalled it before kickoff at -110. Did you guess right?")
    assert "before tip" in content.blind_receipt_text(4, "A One", 116, "nba")
    ev = {"away_team": "Detroit Pistons", "home_team": "Boston Celtics", "away_score": 104, "home_score": 110}
    assert content.final_text("nba", ev, 1, 0, 0, 1.16).endswith(
        f"\n\n{site}/?utm_source=x&utm_medium=social&utm_campaign=final")
    assert content.cheatsheet_text("nba", DAY).endswith(
        f"\n\n{site}/?utm_source=x&utm_medium=social&utm_campaign=cheatsheet")



# ---- Ruling 33: record one blind play per pass, right before posting it -----------------------

def _three_candidates(world):
    world.live_rows = [_live(pick=True), _live(pick=True, player="B Two", event_id="e2"),
                       _live(pick=True, player="C Three", event_id="e3")]


async def test_three_candidates_record_one_play_per_pass(world):
    _three_candidates(world)
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert world.record_calls == [["A One"]] and [r["player"] for r in world.recorded] == ["A One"]
    assert world.ledger.statuses("blind") == {"blind:nba:1": "posted"}  # recorded and posted in one pass
    world.last_blind = NOV16_11ET
    world.record_rejects = {"A One"}  # record() refuses a player already on the slate
    await step(NOV16_11ET + timedelta(minutes=20), p)
    assert world.record_calls == [["A One"], ["A One"], ["B Two"]]
    assert [r["player"] for r in world.recorded] == ["A One", "B Two"]  # one more, not two
    assert world.ledger.statuses("blind") == {"blind:nba:1": "posted", "blind:nba:2": "posted"}


async def test_record_is_called_with_one_pick_and_tries_the_next_when_refused(world):
    _three_candidates(world)
    world.record_rejects = {"A One"}  # e.g. A One already has a play this slate
    await step(NOV16_11ET, FakePoster())
    assert world.record_calls == [["A One"], ["B Two"]]
    assert [r["player"] for r in world.recorded] == ["B Two"]


async def test_the_recorded_play_posts_in_the_same_pass(world):
    _three_candidates(world)
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert len(world.recorded) == 1 and len(p.calls) == 1 and "Blind Play #1" in p.calls[0][0][0]
    assert world.ledger.statuses("blind") == {"blind:nba:1": "posted"}


async def test_an_unposted_recorded_play_posts_before_anything_new_is_recorded(world):
    """Crash-safe: a play recorded on an earlier pass (worker died before posting) goes first."""
    _three_candidates(world)
    world.blind_plays = [_play(1)]
    p = FakePoster()
    await step(NOV16_11ET, p)
    assert world.record_calls == [] and world.ledger.statuses("blind") == {"blind:nba:1": "posted"}


@pytest.mark.parametrize("opens, closes", WINDOW_EDGES)
async def test_nothing_recorded_outside_the_window_or_inside_the_gap(world, opens, closes):
    _three_candidates(world)
    await step(opens - timedelta(minutes=1), FakePoster())
    await step(closes, FakePoster())
    world.last_blind = opens + timedelta(hours=1)
    await step(opens + timedelta(hours=1, minutes=19), FakePoster())
    assert world.record_calls == [] and world.recorded == []


# ---- nightly recap ----------------------------------------------------------------------------

def _rp(kind="pick", n=1, wave=0, result="win", status="final", completed=True, event_id="e1", **kw):
    units = {"win": 1.0, "loss": -1.0}.get(result)
    return {"kind": kind, "n": n, "wave": wave if kind == "pick" else None, "bet": f"P{n} Over 1.5 Points",
            "player": f"P{n}", "market": "player_points", "market_label": "Points", "side": "over", "line": 1.5,
            "price": 100, "book": "fanduel", "event_id": event_id, "commence_time": TIP,
            "matchup": "Detroit Pistons @ Boston Celtics", "result": result, "profit_units": units,
            "event_status": status,
            "event": {"event_id": event_id, "home_team": "Boston Celtics", "away_team": "Detroit Pistons",
                      "commence_time": TIP, "status": status, "completed": completed, "home_score": 110,
                      "away_score": 104}, **kw}


def _posted(world, *keys):
    for kind, key in keys:
        world.ledger.rows[(kind, key)] = {"id": 900 + len(world.ledger.rows), "status": "posted", "image": None,
                                          "post_url": None}


LATE = TIP + timedelta(hours=4)  # 11:30 PM ET 11/16


async def test_recap_waits_until_every_play_is_graded_and_final(world):
    _posted(world, ("value", "value:nba:2026-11-16:0"), ("blind", "blind:nba:1"))
    world.recap_plays = [_rp(), _rp("blind", 1, result=None)]
    p = FakePoster()
    await step(LATE, p)
    assert p.calls == []  # one play still ungraded
    world.recap_plays = [_rp(), _rp("blind", 1, result="loss", completed=False, event_id="e2")]
    await step(LATE, p)
    assert p.calls == []  # graded but the game is not completed
    world.recap_plays = [_rp(), _rp("blind", 1, result="loss")]
    world.second = (110, 103)
    await step(LATE, p)
    assert p.calls == []  # second source disagrees
    world.second = None
    await step(LATE, p)
    assert world.ledger.statuses("recap") == {"recap:nba:2026-11-16": "posted"}
    await step(LATE, p)
    assert len(p.calls) == 1  # once


async def test_recap_shows_losses_and_totals(world, monkeypatch):
    _posted(world, ("value", "value:nba:2026-11-16:0"), ("value", "value:nba:2026-11-16:1"), ("blind", "blind:nba:1"))
    world.recap_plays = [_rp(n=1), _rp(n=2, wave=1, result="loss"), _rp("blind", 1, result="loss")]
    seen = []
    monkeypatch.setattr(cards, "render_recap", lambda sport, slate, plays, faces, **k: seen.append(plays) or [b"a", b"b"])
    p = FakePoster()
    await step(LATE, p)
    texts, images = p.calls[0]
    assert "Picks: 1-1 +0.00u" in texts[0] and "Blind plays: 0-1 -1.00u" in texts[0] and "Nov 16 recap (NBA)" in texts[0]
    assert images == [[b"a", b"b"]]
    assert [x["result"] for x in seen[0]] == ["win", "loss", "loss"]  # losses on the card too


async def test_recap_treats_postponed_games_as_void(world, monkeypatch):
    _posted(world, ("value", "value:nba:2026-11-16:0"), ("blind", "blind:nba:1"))
    seen = []
    monkeypatch.setattr(cards, "render_recap", lambda sport, slate, plays, faces, **k: seen.append(plays) or [b"a"])
    world.recap_plays = [_rp(), _rp("blind", 1, result=None, status="postponed", completed=False, event_id="e2"),
                         _rp("pick", 3, result=None, status="unavailable", completed=False, event_id="e3")]
    p = FakePoster()
    await step(LATE, p)
    assert len(p.calls) == 1
    assert [x["result"] for x in seen[0]] == ["win", "void", "void"]
    assert "Picks: 1-0 +1.00u" in p.calls[0][0][0] and "Blind" not in p.calls[0][0][0]


async def test_recap_voids_a_play_still_ungraded_long_after_a_final(world, monkeypatch):
    """11-23: a pick on a player missing from the box scores never got a grade and held the recap
    forever. Once its game is final and the tip is UNGRADED_VOID_AFTER past, it counts as void."""
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    seen = []
    monkeypatch.setattr(cards, "render_recap", lambda sport, slate, plays, faces, **k: seen.append(plays) or [b"a"])
    world.recap_plays = [_rp(), _rp(n=2, result=None)]
    p = FakePoster()
    await step(TIP + runner.UNGRADED_VOID_AFTER - timedelta(minutes=1), p)
    assert p.calls == []  # a grade may still come
    await step(TIP + runner.UNGRADED_VOID_AFTER, p)
    assert len(p.calls) == 1
    assert [x["result"] for x in seen[0]] == ["win", "void"]
    assert "Picks: 1-0 +1.00u" in p.calls[0][0][0]


async def test_recap_with_only_void_plays_still_posts_without_totals_line(world):
    _posted(world, ("blind", "blind:nba:1"))
    world.recap_plays = [_rp("blind", 1, result=None, status="cancelled", completed=False)]
    p = FakePoster()
    await step(LATE, p)
    assert len(p.calls) == 1


async def test_recap_after_midnight_uses_yesterdays_slate(world):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    world.recap_plays = [_rp()]
    p = FakePoster()
    await step(TIP + timedelta(hours=7), p)  # 2:30 AM ET 11/17
    assert world.ledger.statuses("recap") == {"recap:nba:2026-11-16": "posted"}
    assert "Nov 16 recap" in p.calls[0][0][0]


async def test_recap_gives_up_after_yesterday(world):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    world.recap_plays = [_rp()]
    p = FakePoster()
    await step(TIP + timedelta(days=2), p)
    assert p.calls == []


async def test_no_recap_when_nothing_was_posted(world):
    world.recap_plays = [_rp(), _rp("blind", 1)]  # no ledger rows: neither original post went out
    p = FakePoster()
    await step(LATE, p)
    assert p.calls == [] and world.ledger.statuses("recap") == {}
    _posted(world, ("blind", "blind:nba:1"))
    await step(LATE, p)
    assert len(p.calls) == 1  # only the posted blind play is on it


async def test_recap_is_exempt_from_the_hourly_cap_and_can_be_switched_off(world, monkeypatch):
    assert "recap" in ledger.HOURLY_CAP_EXEMPT
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    world.recap_plays = [_rp()]
    monkeypatch.setattr(settings, "social_kinds", "cheatsheet,value,blind")
    p = FakePoster()
    await step(LATE, p)
    assert p.calls == []


async def test_recap_splits_images_and_caps_at_four(world, monkeypatch):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    world.recap_plays = [_rp(n=i) for i in range(1, 6)]
    monkeypatch.setattr(cards, "render_recap", lambda *a, **k: [b"i%d" % i for i in range(6)])
    p = FakePoster()
    await step(LATE, p)
    assert p.calls[0][1] == [[b"i0", b"i1", b"i2", b"i3"]]


async def test_recap_waits_for_every_game_of_the_slate_across_waves(world):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    ev = lambda eid, **kw: {"event_id": eid, "status": "final", "completed": True, **kw}
    world.recap_plays = [_rp(n=1, wave=0)]
    world.slate_events = [ev("e1"), ev("e9", status="scheduled", completed=False)]  # wave 1 not locked yet
    p = FakePoster()
    await step(LATE, p)
    assert p.calls == [] and world.ledger.statuses("recap") == {}
    _posted(world, ("value", "value:nba:2026-11-16:1"))
    world.recap_plays = [_rp(n=1, wave=0), _rp(n=2, wave=1, event_id="e9")]
    await step(LATE, p)
    assert p.calls == []  # wave 1's game still not final
    world.slate_events = [ev("e1"), ev("e9"), ev("e8", status="postponed", completed=False,
                                                    commence_time=LATE - timedelta(hours=7))]
    await step(LATE, p)
    assert len(p.calls) == 1 and "Picks: 2-0 +2.00u" in p.calls[0][0][0]


async def test_no_recap_for_a_slate_before_the_switch(world):
    _posted(world, ("blind", "blind:nba:1"))
    world.recap_plays = [_rp("blind", 1)]
    world.slate_locked = False  # no edge_nightly_waves row: pre-switch
    p = FakePoster()
    await step(LATE, p)
    assert p.calls == [] and world.ledger.statuses("recap") == {}


async def test_a_graded_win_in_an_unavailable_game_stays_a_win(world, monkeypatch):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    seen = []
    monkeypatch.setattr(cards, "render_recap", lambda sport, slate, plays, faces, **k: seen.append(plays) or [b"a"])
    world.recap_plays = [_rp(status="unavailable", completed=True)]  # graded win; the feed lost the game later
    p = FakePoster()
    await step(LATE, p)
    assert [x["result"] for x in seen[0]] == ["win"] and "Picks: 1-0 +1.00u" in p.calls[0][0][0]


async def test_an_unavailable_game_blocks_the_recap_until_six_hours_past_its_tip(world, monkeypatch, caplog):
    _posted(world, ("value", "value:nba:2026-11-16:0"))
    seen = []
    monkeypatch.setattr(cards, "render_recap", lambda sport, slate, plays, faces, **k: seen.append(plays) or [b"a"])
    world.recap_plays = [_rp(), _rp(n=2, wave=0, result=None, status="unavailable", completed=False, event_id="e2")]
    ev = lambda tip: [{"event_id": "e1", "status": "final", "completed": True, "commence_time": TIP},
                      {"event_id": "e2", "status": "unavailable", "completed": False, "commence_time": tip}]
    world.slate_events = ev(LATE - timedelta(hours=1))  # a 404 on a game that tipped an hour ago
    p = FakePoster()
    with caplog.at_level("INFO", logger=runner.log.name):
        await step(LATE, p)
    assert p.calls == [] and world.ledger.statuses("recap") == {}
    waits = [r.getMessage() for r in caplog.records if "recap nba 2026-11-16 waits" in r.getMessage() and "e2" in r.getMessage()]
    assert len(waits) == 1
    world.slate_events = ev(LATE - timedelta(hours=7))
    await step(LATE, p)
    assert len(p.calls) == 1 and [x["result"] for x in seen[0]] == ["win", "void"]

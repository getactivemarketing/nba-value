# backend/src/edge/nightly.py
"""Tonight's picks: one pick per NBA game, locked per tip wave, plus a parlay at one book, graded like
every other pick.

Games tipping within an hour of a wave's first tip form a wave; the wave locks 30 minutes before that
first tip (after official injury statuses), so every pick locks 30-90 minutes before its own game. Each
game gets its best qualifying prop that survives the injury-news screen (nba_news.screen: no player who
may not play, no price seen before news on his team settled). If the news feed is stale the wave waits,
and locks with no picks 5 minutes before its first tip. If the worker was down at lock time, the wave
locks late and games inside 15 minutes of tip get no pick. Each locked wave is recorded in edge_nightly_waves, so a game with no pick never re-forms a wave.

Picks come from the same board rows (views.ev_rows). A pick qualifies when 5+ books set its fair
price, it isn't marked "verify", recent form isn't cold, the model gives it 50%+ to win and its edge
is 10% or less (bigger edges are mostly stale or wrong lines: they hit about 5 points under their fair
price). Bets of 55%+ rank first, by edge. The parlay comes from the first wave that can fill it (3+
games at one book). Results come from the matching edge_opportunities row: a prop's result is the
same at every book and price.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from psycopg2.extras import RealDictCursor

from src.config import settings
from src.edge import nba_news, views
from src.edge.teams import ABBR_BY_NAME
from src.edge.config import NBA, SportConfig
from src.edge.engine import american_to_decimal, prob_to_american
from src.edge.grading import profit_units
from src.edge.players import ET, et_date
from src.edge.social import ledger as social_ledger

log = logging.getLogger(__name__)

LOCK_BEFORE_FIRST_TIP = timedelta(minutes=30)
WAVE_SPAN = timedelta(minutes=60)           # games tipping within this of a wave's first tip join it
LATE_LOCK_MIN_LEAD = timedelta(minutes=15)  # a late wave still locks only if this far from its first tip
NEWS_HOLD_UNTIL = timedelta(minutes=5)      # stale news: hold a due wave until this close to its first tip
MIN_BOOKS = 5
MIN_FAIR_PROB = 0.55   # likely winners: ranked first
FILL_FAIR_PROB = 0.50  # fill the open spots from here
MAX_EV = 0.10
TOP_N = 5
MIN_PARLAY_LEGS = 3
LEG_FIELDS = ("event_id", "matchup", "commence_time", "market", "market_label", "player", "side", "line",
              "bet", "book", "price", "fair_prob", "ev", "n_books", "form")


# ---- pure selection -------------------------------------------------------------------------

def eligible(rows: list[dict]) -> list[dict]:
    """Well-priced props that aren't cold (blind plays start from these too). The player must be matched
    to box scores (`bdl_player_id`): an unmatched player's prop can never be graded."""
    return [r for r in rows if r["player"] and r.get("bdl_player_id") is not None and r["n_books"] >= MIN_BOOKS
            and not r["verify"] and not r.get("form_flag")]


def top5_eligible(rows: list[dict]) -> list[dict]:
    """Eligible props the Top 5 and its parlay may use: coin flips or better with a believable edge."""
    return [r for r in eligible(rows) if r["fair_prob"] >= FILL_FAIR_PROB and r["ev"] <= MAX_EV]


def likely_first(r: dict) -> tuple:
    return (r["fair_prob"] >= MIN_FAIR_PROB, r["ev"])


def one_per_game(rows: list[dict], n: int, key=lambda r: r["ev"]) -> list[dict]:
    games, players, out = set(), set(), []
    for r in sorted(rows, key=key, reverse=True):
        if r["event_id"] in games or r["player"] in players:
            continue
        out.append(r)
        games.add(r["event_id"])
        players.add(r["player"])
        if len(out) == n:
            break
    return out


def top_picks(rows: list[dict], n: int = TOP_N) -> list[dict]:
    """Likely winners first, then the rest, each by best edge; one pick per game and per player, so
    the picks don't ride on one game."""
    return one_per_game(rows, n, key=likely_first)


def _parlay_price(legs: list[dict]) -> dict:
    dec = math.prod(american_to_decimal(int(l["price"])) for l in legs)
    prob = math.prod(float(l["fair_prob"]) for l in legs)
    return {"decimal": round(dec, 4), "american": prob_to_american(1 / dec), "hit_prob": round(prob, 4),
            "ev": round(dec * prob - 1, 4)}


def best_parlay(rows: list[dict], n: int = TOP_N) -> dict | None:
    """A parlay has to be bet at one book. Take each book's best leg per game (up to n) and pick
    the book with the most legs, then the most value. Legs are from different games, so the
    chances multiply."""
    best = None
    for book in sorted({r["book"] for r in rows}):
        legs = one_per_game([r for r in rows if r["book"] == book], n, key=likely_first)
        if len(legs) < MIN_PARLAY_LEGS:
            continue
        cand = {"book": book, "legs": legs, **_parlay_price(legs)}
        if best is None or (len(legs), cand["ev"]) > (len(best["legs"]), best["ev"]):
            best = cand
    return best


def parlay_result(legs: list[dict]) -> tuple[str | None, float | None]:
    """Any loss loses; any ungraded leg leaves it open; pushes and voids drop out of the price."""
    results = [l["result"] for l in legs]
    if "loss" in results:
        return "loss", -1.0
    if any(r is None for r in results):
        return None, None
    winners = [l for l in legs if l["result"] == "win"]
    if not winners:
        return "push", 0.0
    return "win", round(math.prod(american_to_decimal(int(l["price"])) for l in winners) - 1, 4)


@dataclass(frozen=True)
class Wave:
    first_tip: datetime
    lock_at: datetime
    event_ids: tuple[str, ...]  # in tip order


def waves(games: list[tuple[str, datetime]]) -> list[Wave]:
    """Group (event_id, tip) games into waves: a game joins the open wave if it tips strictly less
    than WAVE_SPAN after that wave's first tip, otherwise it starts the next wave."""
    out: list[tuple[datetime, list[str]]] = []
    for event_id, tip in sorted(games, key=lambda g: g[1]):
        if out and tip - out[-1][0] < WAVE_SPAN:
            out[-1][1].append(event_id)
        else:
            out.append((tip, [event_id]))
    return [Wave(first, first - LOCK_BEFORE_FIRST_TIP, tuple(ids)) for first, ids in out]


def pick_per_game(rows: list[dict], event_ids: set[str], skip_players: set[str]) -> list[dict]:
    """The best Top 5-eligible prop in each of the given games, skipping already-picked players."""
    pool = [r for r in top5_eligible(rows) if r["event_id"] in event_ids and r["player"] not in skip_players]
    return one_per_game(pool, n=len(event_ids), key=likely_first)


def slate_date(now: datetime) -> date:
    return et_date(now)


# ---- DB ---------------------------------------------------------------------------------------

def _day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime(day.year, day.month, day.day, tzinfo=ET)
    return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(timezone.utc)


def todays_games(conn, sport: SportConfig, day: date) -> list[tuple[str, datetime]]:
    """(event_id, tip) of the ET day's games that aren't marked unavailable."""
    lo, hi = _day_bounds(day)
    with conn.cursor() as cur:
        cur.execute("""SELECT event_id, commence_time FROM edge_events WHERE sport = %s
                       AND status <> 'unavailable' AND commence_time >= %s AND commence_time < %s
                       ORDER BY commence_time, event_id""", (sport.key, lo, hi))
        return [(r[0], r[1]) for r in cur.fetchall()]


def locked_event_ids(conn, sport_slug: str, day: date) -> set[str]:
    """Games covered by a locked wave tonight, with or without a pick."""
    with conn.cursor() as cur:
        cur.execute("SELECT event_ids FROM edge_nightly_waves WHERE sport = %s AND slate_date = %s",
                    (sport_slug, day))
        return {e for (ids,) in cur.fetchall() for e in ids}


def _blind_players(conn, sport: SportConfig, day: date) -> set[str]:
    """Players with a blind play on the slate while blind posting is live for the sport: the Top 5
    leaves them out so the Value card never names a blind play. In dry run nothing goes out, so the
    site's Top 5 is left alone."""
    if settings.social_dry_run or not social_ledger.enabled("blind", sport.slug):
        return set()
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT player FROM edge_blind_plays WHERE sport = %s AND slate_date = %s",
                    (sport.slug, day))
        return {r[0] for r in cur.fetchall()}


LATE_GRACE = timedelta(minutes=1)  # a lock this far past its time counts as late


def _insert_leg(cur, sport, day, kind, rank, wave, now, r) -> None:
    cur.execute(
        """INSERT INTO edge_nightly_legs (sport, slate_date, kind, rank, wave, locked_at, event_id, matchup,
               commence_time, market, market_label, player, side, line, bet, book, price, fair_prob,
               ev, n_books, form)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (sport, slate_date, kind, rank) DO NOTHING""",
        (sport.slug, day, kind, rank, wave, now, r["event_id"], r["matchup"], r["commence_time"],
         r["market"], r["market_label"], r["player"], r["side"], r["line"], r["bet"], r["book"],
         r["price"], r["fair_prob"], r["ev"], r["n_books"], json.dumps(r["form"]) if r.get("form") else None))


def maybe_lock(conn, now: datetime, sport: SportConfig = NBA) -> int:
    """Lock each tip wave's picks (one per game) from 30 minutes before the wave's first tip, from board
    rows that pass the injury-news screen. While news is stale a due wave waits; within 5 minutes of its
    first tip it locks with no picks. A wave the worker reaches late locks only the games still 15+
    minutes from tip. A wave whose time has come is
    locked even with no picks, so its games are never retried. Today's blind-play players and players
    already picked tonight are left out. Returns legs written."""
    day = slate_date(now)
    with conn.cursor() as cur:  # part of the day already locked as the old Top 5: per-game picks start tomorrow
        cur.execute("""SELECT EXISTS (SELECT 1 FROM edge_nightly_legs WHERE sport = %s AND slate_date = %s
                                      AND wave IS NULL)
                           AND NOT EXISTS (SELECT 1 FROM edge_nightly_waves WHERE sport = %s AND slate_date = %s)""",
                    (sport.slug, day, sport.slug, day))
        legacy = cur.fetchone()[0]
    conn.rollback()
    if legacy:
        return 0
    locked = locked_event_ids(conn, sport.slug, day)
    games = [g for g in todays_games(conn, sport, day) if g[0] not in locked]
    due = [w for w in waves(games) if w.lock_at <= now]
    news_ok = nba_news.fresh(conn, now)
    if not news_ok:
        held = [w for w in due if w.first_tip - now > NEWS_HOLD_UNTIL]
        if held:
            log.warning("nightly %s %s: %d wave(s) held, injury news stale", sport.slug, day, len(held))
        due = [w for w in due if w.first_tip - now <= NEWS_HOLD_UNTIL]
    if not due:
        return 0
    tips = dict(games)
    lo, hi = _day_bounds(day)
    rows = [r for r in views.ev_rows(conn, now, sport=sport)
            if lo <= datetime.fromisoformat(r["commence_time"]) < hi] if news_ok else []
    rows = nba_news.screen_conn(conn, rows, now)
    blind = _blind_players(conn, sport, day)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM edge_nightly_waves WHERE sport = %s AND slate_date = %s",
                    (sport.slug, day))
        wave_no = cur.fetchone()[0]
        cur.execute("""SELECT COALESCE(max(rank) FILTER (WHERE kind = 'top'), -1),
                              count(*) FILTER (WHERE kind = 'parlay'),
                              COALESCE(array_agg(player) FILTER (WHERE kind = 'top'), '{}')
                       FROM edge_nightly_legs WHERE sport = %s AND slate_date = %s""", (sport.slug, day))
        last_rank, parlays, picked = cur.fetchone()
    rank, have_parlay, skip = last_rank + 1, parlays > 0, blind | set(picked)
    written = 0
    for w in due:
        late = now > w.lock_at + LATE_GRACE
        ids = {e for e in w.event_ids if not late or tips[e] - now >= LATE_LOCK_MIN_LEAD}
        picks = pick_per_game(rows, ids, skip)
        parlay = None
        if not have_parlay:
            parlay = best_parlay([r for r in top5_eligible(rows) if r["event_id"] in ids
                                  and r["player"] not in skip])
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO edge_nightly_waves (sport, slate_date, wave, first_tip, locked_at,
                               event_ids, picks) VALUES (%s,%s,%s,%s,%s,%s,%s)
                           ON CONFLICT (sport, slate_date, wave) DO NOTHING""",
                        (sport.slug, day, wave_no, w.first_tip, now, json.dumps(list(w.event_ids)), len(picks)))
            for i, r in enumerate(picks):
                _insert_leg(cur, sport, day, "top", rank + i, wave_no, now, r)
            for i, r in enumerate(parlay["legs"] if parlay else []):
                _insert_leg(cur, sport, day, "parlay", i, wave_no, now, r)
        conn.commit()
        log.info("nightly %s %s wave %d locked%s: %d picks, parlay %s", sport.slug, day, wave_no,
                 " late" if late else "", len(picks), parlay["book"] if parlay else None)
        written += len(picks) + (len(parlay["legs"]) if parlay else 0)
        rank += len(picks)
        skip |= {r["player"] for r in picks}
        have_parlay = have_parlay or parlay is not None
        wave_no += 1
    return written


def _leg_out(r: dict) -> dict:
    result = r["result"]
    return {**{k: r[k] for k in LEG_FIELDS},
            "commence_time": r["commence_time"].astimezone(timezone.utc).isoformat(), "line": float(r["line"]),
            "fair_prob": float(r["fair_prob"]), "ev": float(r["ev"]), "result": result,
            "profit_units": round(profit_units(result, int(r["price"])), 4) if result else None}


def _card(day: date, legs: list[dict]) -> dict:
    top = [l for l in legs if l["kind"] == "top"]
    par = [l for l in legs if l["kind"] == "parlay"]
    card = {"slate_date": day.isoformat(), "locked_at": legs[0]["locked_at"].astimezone(timezone.utc).isoformat(),
            "legacy": any(l["wave"] is None for l in legs),
            "top": [_leg_out(l) for l in top], "parlay": None}
    if par:
        out = [_leg_out(l) for l in par]
        result, profit = parlay_result(out)
        card["parlay"] = {"book": par[0]["book"], "legs": out, **_parlay_price(out), "result": result,
                          "profit_units": profit}
    return card


def _cards(rows: list[dict]) -> list[dict]:
    by_day: dict[date, list[dict]] = {}
    for r in rows:
        by_day.setdefault(r["slate_date"], []).append(r)
    return [_card(d, legs) for d, legs in by_day.items()]


def _record(cards: list[dict]) -> dict:
    graded = [l for c in cards for l in c["top"] if l["result"] in ("win", "loss", "push", "void")]
    parlays = [c["parlay"] for c in cards if c["parlay"] and c["parlay"]["result"]]
    return {
        "top": {"n": len(graded), "wins": sum(l["result"] == "win" for l in graded),
                "losses": sum(l["result"] == "loss" for l in graded),
                "units": round(sum(l["profit_units"] for l in graded), 2)},
        "parlay": {"n": len(parlays), "wins": sum(p["result"] == "win" for p in parlays),
                   "units": round(sum(p["profit_units"] for p in parlays), 2)},
    }


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat()


def _tonight_waves(conn, sport: SportConfig, today: date, legs: list[dict]) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute("""SELECT wave, first_tip, locked_at FROM edge_nightly_waves
                       WHERE sport = %s AND slate_date = %s ORDER BY wave""", (sport.slug, today))
        stored = cur.fetchall()
    return [{"wave": w, "locks_at": _iso(first_tip - LOCK_BEFORE_FIRST_TIP), "locked_at": _iso(locked_at),
             "legs": [_leg_out(l) for l in legs if l["kind"] == "top" and l["wave"] == w]}
            for w, first_tip, locked_at in stored]


def _next_lock_at(conn, now: datetime, sport: SportConfig, today: date) -> str | None:
    locked = locked_event_ids(conn, sport.slug, today)
    pending = waves([g for g in todays_games(conn, sport, today) if g[0] not in locked])
    return _iso(pending[0].lock_at) if pending and pending[0].lock_at > now else None


_SEVERITY = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Day-To-Day": 3}


def todays_news(conn, sport: SportConfig, day: date) -> list[dict]:
    """Injury statuses (not 'cleared') for both teams of each of the day's games, by game, team, severity."""
    lo, hi = _day_bounds(day)
    with conn.cursor() as cur:
        cur.execute("""SELECT event_id, home_team, away_team, commence_time FROM edge_events WHERE sport = %s
                       AND status <> 'unavailable' AND commence_time >= %s AND commence_time < %s""",
                    (sport.key, lo, hi))
        games = cur.fetchall()
    conn.rollback()
    by_team = {}
    for eid, home, away, tip in games:
        for name in (home, away):
            if ABBR_BY_NAME.get(name):
                by_team[ABBR_BY_NAME[name]] = (tip, eid)
    out = [{"event_id": by_team[n["team"]][1], "team": n["team"], "player": n["player_name"], "status": n["status"],
            "changed_at": n["changed_at"].astimezone(timezone.utc).isoformat(), "_tip": by_team[n["team"]][0]}
           for n in nba_news.load(conn).values() if n["team"] in by_team and n["status"] != nba_news.CLEARED]
    out.sort(key=lambda n: (n["_tip"], n["event_id"], n["team"], _SEVERITY.get(n["status"], 9), n["player"] or ""))
    for n in out:
        del n["_tip"]
    return out


def _games_left(conn, sport: SportConfig, day: date, now: datetime) -> bool:
    return any(tip > now for _, tip in todays_games(conn, sport, day))


def nightly(conn, now: datetime, sport: SportConfig = NBA, days: int = 30) -> dict:
    """Tonight's card by wave (and when the next wave locks), recent cards, and two records: the per-game
    picks and the frozen Top 5 (rows locked before waves existed), each over all time."""
    today = slate_date(now)
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # A prop's result is the same at every book and price, so any graded logged row will do.
        cur.execute("""SELECT n.*, res.result FROM edge_nightly_legs n
                       LEFT JOIN LATERAL (
                         SELECT o.result FROM edge_opportunities o
                         WHERE o.event_id = n.event_id AND o.market = n.market AND o.player = n.player
                           AND o.side = n.side AND o.line = n.line AND o.result IS NOT NULL LIMIT 1) res ON true
                       WHERE n.sport = %s
                       ORDER BY n.slate_date DESC, n.kind, n.rank""", (sport.slug,))
        rows = [dict(r) for r in cur.fetchall()]
    recent = [r for r in rows if r["slate_date"] > today - timedelta(days=days)]
    cards = _cards(recent)
    tonight = next((c for c in cards if c["slate_date"] == today.isoformat()), None)
    if tonight:
        tonight["waves"] = _tonight_waves(conn, sport, today, [r for r in recent if r["slate_date"] == today])
    past = [r for r in rows if r["slate_date"] != today]
    legacy = [r for r in rows if r["wave"] is None]
    legacy_record = _record(_cards([r for r in past if r["wave"] is None]))
    legacy_record["first"] = min((r["slate_date"] for r in legacy), default=None)
    legacy_record["last"] = max((r["slate_date"] for r in legacy), default=None)
    for k in ("first", "last"):
        legacy_record[k] = legacy_record[k].isoformat() if legacy_record[k] else None
    next_lock = _next_lock_at(conn, now, sport, today)
    return {"slate_date": today.isoformat(), "next_lock_at": next_lock, "locks_at": next_lock,
            "tonight": tonight, "history": [c for c in cards if c is not tonight],
            "record": _record(_cards([r for r in past if r["wave"] is not None])),
            "legacy_record": legacy_record,
            "news": todays_news(conn, sport, today) if sport.slug == "nba" else [],
            "news_stale": sport.slug == "nba" and _games_left(conn, sport, today, now) and not nba_news.fresh(conn, now)}

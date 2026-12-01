"""Observe-only second look at each NBA prop pick, for the 2026-12 recheck experiment
(docs/superpowers/specs/2026-12-01-edge-recheck-experiment.md).

Nothing reads edge_rechecks in the app: picks, board and posts are unaffected.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from psycopg2.extras import RealDictCursor, execute_values

from src.config import settings
from src.edge import store
from src.edge.config import HIDDEN_PICK_BOOKS, NBA
from src.edge.engine import price_quotes

log = logging.getLogger("edge.rechecks")
MIN_AGE = timedelta(minutes=5)
TIMEOUT_MS = 5000


def record(conn, event_ids: list[str], now: datetime) -> int:
    """One row per opportunity, from the first props poll at least MIN_AGE after it was first seen.
    `event_ids` are the events whose props this tick polled (at `now`)."""
    if not event_ids:
        return 0
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SET LOCAL statement_timeout = %s", (TIMEOUT_MS,))
        cur.execute("""SELECT o.id, o.event_id, o.market, o.player, o.side, o.line, o.book
                       FROM edge_opportunities o JOIN edge_events e USING (event_id)
                       LEFT JOIN edge_rechecks r ON r.opportunity_id = o.id
                       WHERE o.event_id = ANY(%s) AND e.sport = %s AND e.commence_time > %s
                         AND o.player <> '' AND o.book <> ALL(%s)
                         AND o.first_seen_at <= %s AND r.opportunity_id IS NULL""",
                    (event_ids, NBA.key, now, list(HIDDEN_PICK_BOOKS), now - MIN_AGE))
        due = cur.fetchall()
        if due:
            quotes = [q for q in store.load_quotes(conn, sorted({o["event_id"] for o in due})) if q.observed_at == now]
            priced = {p.quote.key: p for p in price_quotes(quotes, settings.edge_min_ev, settings.edge_verify_ev)}
            rows = []
            for o in due:
                p = priced.get((o["event_id"], o["market"], o["player"], float(o["line"]), o["side"], o["book"]))
                fair = p.fair.prob if p else None
                rows.append((o["id"], now, p is not None, p.quote.price if p else None,
                             None if fair is None else round(fair, 5),
                             None if p is None or p.ev is None else round(p.ev, 5)))
            execute_values(cur, """INSERT INTO edge_rechecks
                (opportunity_id, checked_at, still_offered, price_at_check, fair_prob, ev)
                VALUES %s ON CONFLICT (opportunity_id) DO NOTHING""", rows)
    conn.commit()
    return len(due)


def safe_record(conn, event_ids: list[str], now: datetime) -> int:
    """`record`, but a failure is logged and rolled back: the experiment must never break a tick."""
    try:
        return record(conn, event_ids, now)
    except Exception:  # noqa: BLE001
        log.exception("edge recheck failed")
        conn.rollback()
        return 0

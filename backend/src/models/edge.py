# backend/src/models/edge.py
"""TruLine Edge tables. See docs/superpowers/specs/2026-10-15-edge-ev-finder-design.md §5.

edge_quotes is MUTABLE-CURRENT (one row per price key); edge_quote_history is
its append-only counterpart, written only when a key's price changes — it is
what makes line movement and closing-line value possible.
"""
from datetime import date, datetime

from sqlalchemy import (BigInteger, Boolean, Date, DateTime, Float, Index, Integer,
                        Numeric, String, Text, UniqueConstraint, func)
from sqlalchemy.dialects.postgresql import BYTEA, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base


class EdgeEvent(Base):
    __tablename__ = "edge_events"
    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sport: Mapped[str] = mapped_column(String(40), nullable=False)
    home_team: Mapped[str] = mapped_column(String(60), nullable=False)
    away_team: Mapped[str] = mapped_column(String(60), nullable=False)
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(12), nullable=False, default="scheduled")
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)
    last_lines_poll: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_props_poll: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EdgeQuote(Base):
    __tablename__ = "edge_quotes"
    __table_args__ = (UniqueConstraint("event_id", "market", "player", "side", "line", "book",
                                       name="uq_edge_quotes_key"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    market: Mapped[str] = mapped_column(String(48), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False, default="")
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)
    book: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    link: Mapped[str | None] = mapped_column(Text)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeQuoteHistory(Base):
    __tablename__ = "edge_quote_history"
    __table_args__ = (Index("ix_edge_hist_market", "event_id", "market", "player", "line", "observed_at"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    market: Mapped[str] = mapped_column(String(48), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False, default="")
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)
    book: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    link: Mapped[str | None] = mapped_column(Text)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgePlayer(Base):
    __tablename__ = "edge_players"
    odds_name: Mapped[str] = mapped_column(String(80), primary_key=True)
    bdl_player_id: Mapped[int | None] = mapped_column(Integer, index=True)
    team: Mapped[str | None] = mapped_column(String(4))
    position: Mapped[str | None] = mapped_column(String(4))  # G|F|C group, see players.position_group
    match_method: Mapped[str] = mapped_column(String(12), nullable=False)  # exact|normalized|fuzzy|manual|unmatched
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgePlayerGame(Base):
    __tablename__ = "edge_player_games"
    __table_args__ = (UniqueConstraint("bdl_player_id", "game_date", name="uq_edge_player_games"),
                      Index("ix_edge_pg_team_date", "team", "game_date"))
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    bdl_player_id: Mapped[int] = mapped_column(Integer, nullable=False)
    bdl_game_id: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    opponent: Mapped[str] = mapped_column(String(4), nullable=False)
    is_home: Mapped[bool] = mapped_column(Boolean, nullable=False)
    minutes: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reb: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ast: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fg3m: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stl: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    blk: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tov: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fgm: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    fga: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    fta: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    oreb: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")


class EdgeOpportunity(Base):
    __tablename__ = "edge_opportunities"
    __table_args__ = (UniqueConstraint("event_id", "market", "player", "side", "line", "book", "price",
                                       name="uq_edge_opportunity"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    market: Mapped[str] = mapped_column(String(48), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False, default="")
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)
    book: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    link: Mapped[str | None] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    fair_prob: Mapped[float] = mapped_column(Numeric(6, 5), nullable=False)
    ev: Mapped[float] = mapped_column(Numeric(7, 5), nullable=False)
    max_ev: Mapped[float] = mapped_column(Numeric(7, 5), nullable=False)
    n_books: Mapped[int] = mapped_column(Integer, nullable=False)
    devig_method: Mapped[str] = mapped_column(String(12), nullable=False, default="power")
    closing_done: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    closing_fair_prob: Mapped[float | None] = mapped_column(Numeric(6, 5))
    clv: Mapped[float | None] = mapped_column(Numeric(7, 5))
    clv_note: Mapped[str | None] = mapped_column(String(80))
    result: Mapped[str | None] = mapped_column(String(8))  # win|loss|push|void
    profit_units: Mapped[float | None] = mapped_column(Numeric(7, 4))
    tags: Mapped[list | None] = mapped_column(JSONB)  # [{key, direction}] shown when first seen (NFL)


class EdgeRecheck(Base):
    """Observe-only: what each NBA prop pick looked like at the first poll 5+ minutes later."""
    __tablename__ = "edge_rechecks"
    opportunity_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    still_offered: Mapped[bool] = mapped_column(Boolean, nullable=False)
    price_at_check: Mapped[int | None] = mapped_column(Integer)
    fair_prob: Mapped[float | None] = mapped_column(Numeric(6, 5))
    ev: Mapped[float | None] = mapped_column(Numeric(7, 5))


class EdgeApiCall(Base):
    __tablename__ = "edge_api_calls"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    called_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    endpoint: Mapped[str] = mapped_column(String(32), nullable=False)
    cost: Mapped[int] = mapped_column(Integer, nullable=False)
    remaining: Mapped[int | None] = mapped_column(Integer)


class EdgeNightlyLeg(Base):
    """Tonight's top 5 and parlay, locked an hour before the first game (src/edge/nightly.py).
    Results are read from edge_opportunities, not stored here."""
    __tablename__ = "edge_nightly_legs"
    __table_args__ = (UniqueConstraint("sport", "slate_date", "kind", "rank", name="uq_edge_nightly_legs"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), nullable=False)
    slate_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(8), nullable=False)  # top|parlay
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    locked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    matchup: Mapped[str] = mapped_column(String(130), nullable=False)
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    market: Mapped[str] = mapped_column(String(48), nullable=False)
    market_label: Mapped[str] = mapped_column(String(24), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)
    bet: Mapped[str] = mapped_column(String(160), nullable=False)
    book: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    fair_prob: Mapped[float] = mapped_column(Numeric(6, 5), nullable=False)
    ev: Mapped[float] = mapped_column(Numeric(7, 5), nullable=False)
    n_books: Mapped[int] = mapped_column(Integer, nullable=False)
    form: Mapped[dict | None] = mapped_column(JSONB)
    wave: Mapped[int | None] = mapped_column(Integer)  # tip wave the pick was locked in (per-game picks)


class EdgeNightlyWave(Base):
    """One row per locked tip wave: which games it covered and how many picks it produced."""
    __tablename__ = "edge_nightly_waves"
    __table_args__ = (UniqueConstraint("sport", "slate_date", "wave", name="uq_edge_nightly_waves"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), nullable=False)
    slate_date: Mapped[date] = mapped_column(Date, nullable=False)
    wave: Mapped[int] = mapped_column(Integer, nullable=False)
    first_tip: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    locked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_ids: Mapped[list] = mapped_column(JSONB, nullable=False)  # list[str]
    picks: Mapped[int] = mapped_column(Integer, nullable=False)


class EdgeEmailSignup(Base):
    """Email list from the signup form on the Edge pages (src/edge/signups.py)."""
    __tablename__ = "edge_email_signups"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(254), nullable=False, unique=True)
    source: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class EdgeWorkerState(Base):
    __tablename__ = "edge_worker_state"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNflPlayer(Base):
    """Odds API NFL player name -> BallDontLie NFL id. Keyed with team: NFL names repeat across teams."""
    __tablename__ = "edge_nfl_players"
    odds_name: Mapped[str] = mapped_column(String(80), primary_key=True)
    team: Mapped[str] = mapped_column(String(4), primary_key=True)
    bdl_player_id: Mapped[int | None] = mapped_column(Integer, index=True)
    position: Mapped[str | None] = mapped_column(String(8))
    match_method: Mapped[str] = mapped_column(String(12), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNflGame(Base):
    __tablename__ = "edge_nfl_games"
    bdl_game_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    home: Mapped[str] = mapped_column(String(4), nullable=False)
    away: Mapped[str] = mapped_column(String(4), nullable=False)
    postseason: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status_state: Mapped[str | None] = mapped_column(String(16))
    home_score: Mapped[int | None] = mapped_column(Integer)  # BDL score, stored only once final
    away_score: Mapped[int | None] = mapped_column(Integer)
    final_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stats_loaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    snaps_loaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EdgeNflPlayerGame(Base):
    __tablename__ = "edge_nfl_player_games"
    __table_args__ = (UniqueConstraint("bdl_player_id", "bdl_game_id", name="uq_edge_nfl_player_games"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    bdl_player_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    bdl_game_id: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    opponent: Mapped[str] = mapped_column(String(4), nullable=False)
    is_home: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pass_att: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    pass_cmp: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    pass_yds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    pass_tds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    pass_int: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rush_att: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rush_yds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    receptions: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rec_yds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rush_tds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    rec_tds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    ret_tds: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")


class EdgeNflSnap(Base):
    """nflverse snap counts: the participation record that tells 'played, no stats' from 'inactive'."""
    __tablename__ = "edge_nfl_snaps"
    __table_args__ = (UniqueConstraint("season", "week", "team", "player_norm", name="uq_edge_nfl_snaps"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    player_norm: Mapped[str] = mapped_column(String(80), nullable=False)
    snaps: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNflInjury(Base):
    """Current BallDontLie injury snapshot, replaced wholesale on each load."""
    __tablename__ = "edge_nfl_injuries"
    __table_args__ = (UniqueConstraint("team", "player_norm", name="uq_edge_nfl_injuries"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    player_norm: Mapped[str] = mapped_column(String(80), nullable=False)
    player_name: Mapped[str] = mapped_column(String(120), nullable=False)
    pos: Mapped[str | None] = mapped_column(String(4))
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    reported_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNflTeamWeek(Base):
    """Per (season, week, team, pos) allowed/produced aggregates from nflverse pbp."""
    __tablename__ = "edge_nfl_team_weeks"
    __table_args__ = (UniqueConstraint("season", "week", "team", "pos", name="uq_edge_nfl_team_weeks"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    pos: Mapped[str] = mapped_column(String(4), nullable=False)
    yds: Mapped[float] = mapped_column(Float, nullable=False)
    rz_opps: Mapped[int] = mapped_column(Integer, nullable=False)
    tds: Mapped[int] = mapped_column(Integer, nullable=False)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNflPlayerWeek(Base):
    """Per (season, week, team, player) usage and team/position denominators."""
    __tablename__ = "edge_nfl_player_weeks"
    __table_args__ = (UniqueConstraint("season", "week", "team", "player_key", name="uq_edge_nfl_player_weeks"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    player_key: Mapped[str] = mapped_column(String(80), nullable=False)
    player_name: Mapped[str] = mapped_column(String(120), nullable=False)
    pos: Mapped[str] = mapped_column(String(4), nullable=False)
    carries: Mapped[int] = mapped_column(Integer, nullable=False)
    targets: Mapped[int] = mapped_column(Integer, nullable=False)
    rz_carries: Mapped[int] = mapped_column(Integer, nullable=False)
    rz_targets: Mapped[int] = mapped_column(Integer, nullable=False)
    team_carries: Mapped[int] = mapped_column(Integer, nullable=False)
    team_targets: Mapped[int] = mapped_column(Integer, nullable=False)
    team_rz_opps: Mapped[int] = mapped_column(Integer, nullable=False)
    pos_carries: Mapped[int] = mapped_column(Integer, nullable=False)
    pos_targets: Mapped[int] = mapped_column(Integer, nullable=False)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeTagStatus(Base):
    """Backtest verdict per (tag, direction); written by the verdict job, read at serve time."""
    __tablename__ = "edge_tag_status"
    __table_args__ = (UniqueConstraint("tag", "direction", name="uq_edge_tag_status"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    tag: Mapped[str] = mapped_column(String(24), nullable=False)
    direction: Mapped[str] = mapped_column(String(12), nullable=False)
    verdict: Mapped[str] = mapped_column(String(12), nullable=False)
    clv_lift: Mapped[float | None] = mapped_column(Float)
    n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    run_id: Mapped[str | None] = mapped_column(String(40))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeBtSnapshot(Base):
    """Phase C backtest: one raw Odds API historical response per (event, kind, label). Never read by live code."""
    __tablename__ = "edge_bt_snapshots"
    __table_args__ = (UniqueConstraint("event_id", "kind", "label", name="uq_edge_bt_snapshots"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    game_id: Mapped[str | None] = mapped_column(String(32), index=True)   # nflverse id; NULL for events rows
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)    # Odds API id, or 'day:YYYY-MM-DD'
    kind: Mapped[str] = mapped_column(String(8), nullable=False)         # events | props | lines
    label: Mapped[str] = mapped_column(String(8), nullable=False)        # t24h | t6h | t1h | close | list
    kickoff: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    snapshot_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    home: Mapped[str] = mapped_column(String(4), nullable=False, default="")
    away: Mapped[str] = mapped_column(String(4), nullable=False, default="")
    credits: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class EdgeBtPick(Base):
    """Phase C backtest: one +EV pick found by a replay run."""
    __tablename__ = "edge_bt_picks"
    __table_args__ = (UniqueConstraint("run_id", "event_id", "label", "market", "player", "side", "line", "book",
                                       name="uq_edge_bt_picks"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False)
    week: Mapped[int] = mapped_column(Integer, nullable=False)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(8), nullable=False)
    market: Mapped[str] = mapped_column(String(40), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False, default="")  # '' for game lines
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(7, 2), nullable=False)
    book: Mapped[str] = mapped_column(String(24), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    fair_prob: Mapped[float] = mapped_column(Float, nullable=False)
    ev: Mapped[float] = mapped_column(Float, nullable=False)
    verify: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pin_ev: Mapped[float | None] = mapped_column(Float)          # EV with Novig/ProphetX left out of the consensus
    n_books: Mapped[int] = mapped_column(Integer, nullable=False)
    sharps: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    closing_prob: Mapped[float | None] = mapped_column(Float)
    clv: Mapped[float | None] = mapped_column(Float)
    result: Mapped[str | None] = mapped_column(String(8))
    profit: Mapped[float | None] = mapped_column(Float)
    tags: Mapped[list | None] = mapped_column(JSONB)  # [{key, direction}] point-in-time matchup tags


class EdgeSocialPost(Base):
    """One row per automatic X post, keyed once per (kind, key). See src/edge/social/ledger.py."""
    __tablename__ = "edge_social_posts"
    __table_args__ = (UniqueConstraint("kind", "key", name="uq_edge_social_posts_kind_key"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    key: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(10), nullable=False)  # pending|posted|dry_run|failed|skipped|unknown
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    text: Mapped[str | None] = mapped_column(Text)
    image: Mapped[bytes | None] = mapped_column(BYTEA)
    media_url: Mapped[str | None] = mapped_column(Text)
    submission_id: Mapped[str | None] = mapped_column(String(80))
    post_url: Mapped[str | None] = mapped_column(Text)
    detail: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class EdgeHeadshot(Base):
    """ESPN player id per odds-feed name (NULL = no unique roster match, so cards show a silhouette)."""
    __tablename__ = "edge_headshots"
    sport: Mapped[str] = mapped_column(String(8), primary_key=True)
    odds_name: Mapped[str] = mapped_column(String(80), primary_key=True)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    espn_id: Mapped[int | None] = mapped_column(Integer)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeBlindPlay(Base):
    """A +EV prop posted blind to X, numbered per sport (src/edge/social/blind.py). Grading is read from
    edge_opportunities (same bet, any book), not stored here."""
    __tablename__ = "edge_blind_plays"
    __table_args__ = (UniqueConstraint("sport", "event_id", "market", "player", "side", "line",
                                       name="uq_edge_blind_plays_bet"),)
    sport: Mapped[str] = mapped_column(String(8), primary_key=True)
    n: Mapped[int] = mapped_column(Integer, primary_key=True)
    slate_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    market: Mapped[str] = mapped_column(String(48), nullable=False)
    market_label: Mapped[str] = mapped_column(String(24), nullable=False)
    player: Mapped[str] = mapped_column(String(80), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    line: Mapped[float] = mapped_column(Numeric(6, 2), nullable=False)
    book: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    fair_prob: Mapped[float] = mapped_column(Numeric(6, 5), nullable=False)
    ev: Mapped[float] = mapped_column(Numeric(7, 5), nullable=False)
    n_books: Mapped[int] = mapped_column(Integer, nullable=False)
    form: Mapped[dict | None] = mapped_column(JSONB)
    position: Mapped[str | None] = mapped_column(String(4))
    panel: Mapped[dict | None] = mapped_column(JSONB)
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class EdgeNbaStatus(Base):
    """Current BallDontLie NBA injury status per player (news layer, spec 2026-12-19). changed_at moves
    only when the status changes; a player who leaves the list becomes 'cleared'."""
    __tablename__ = "edge_nba_status"
    bdl_player_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    player_name: Mapped[str | None] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    return_date: Mapped[date | None] = mapped_column(Date)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EdgeNbaLineup(Base):
    """Who started / sat per NBA game, from ESPN box scores (news layer phase 2 data)."""
    __tablename__ = "edge_nba_lineups"
    __table_args__ = (Index("ix_edge_nba_lineups_team_date", "team", "game_date"),)
    espn_game_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    player_norm: Mapped[str] = mapped_column(String(80), primary_key=True)
    game_date: Mapped[date] = mapped_column(Date, nullable=False)
    team: Mapped[str] = mapped_column(String(4), nullable=False)
    player_name: Mapped[str] = mapped_column(String(120), nullable=False)
    bdl_player_id: Mapped[int | None] = mapped_column(Integer, index=True)
    starter: Mapped[bool] = mapped_column(Boolean, nullable=False)
    dnp: Mapped[bool] = mapped_column(Boolean, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(80))
    minutes: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

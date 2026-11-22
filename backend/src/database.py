"""Database connection and session management."""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.config import settings

# Create async engine (use async_database_url for Railway compatibility)
engine = create_async_engine(
    settings.async_database_url,
    echo=settings.debug,
    pool_pre_ping=True,
    pool_size=3,
    max_overflow=2,
    pool_recycle=180,
    pool_timeout=30,
)

# Session factory
async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Alias for convenience (context manager style)
async_session = async_session_maker


class Base(DeclarativeBase):
    """Base class for all database models."""

    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for getting database sessions."""
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def add_missing_columns(eng, migrations, lock_timeout_ms: int = 5000):
    """ALTER only the columns that are actually missing, each with a lock timeout.

    Runs while the previous container still serves. ADD COLUMN IF NOT EXISTS
    takes an ACCESS EXCLUSIVE lock even when the column exists, so issuing it
    unconditionally let one open transaction on the old container hang boot
    until the healthcheck failed. Returns (added, skipped) as (table, column).
    """
    from sqlalchemy import text

    async with eng.connect() as conn:
        rows = (await conn.execute(text(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema()"))).all()
    have = {(t, c) for t, c in rows}
    tables = {t for t, _ in have}
    added, skipped = [], []
    for table, column, col_type in migrations:
        if table not in tables or (table, column) in have:
            continue
        try:
            async with eng.begin() as conn:  # one transaction each: a failure skips only itself
                await conn.execute(text(f"SET LOCAL lock_timeout = '{int(lock_timeout_ms)}ms'"))
                await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_type}"))
            added.append((table, column))
        except Exception:  # noqa: BLE001 - lock busy: never block boot; next boot retries
            skipped.append((table, column))
    return added, skipped


# Edge columns that create_all won't add to existing tables. Shared by init_db (API boot) and
# init_edge_tables (worker boot), so whichever service starts first builds the edge schema.
EDGE_COLUMN_MIGRATIONS = [
    # Edge NFL anytime TD: touchdown counts on box scores that predate the columns.
    ("edge_nfl_player_games", "rush_tds", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_nfl_player_games", "rec_tds", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_nfl_player_games", "ret_tds", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_bt_picks", "tags", "JSONB"),
    ("edge_opportunities", "tags", "JSONB"),
    # Edge NBA usage/pace/defense: shooting volume on box scores, and a G/F/C group per player.
    ("edge_player_games", "fgm", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_player_games", "fga", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_player_games", "fta", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_player_games", "oreb", "INTEGER NOT NULL DEFAULT 0"),
    ("edge_players", "position", "VARCHAR(4)"),
    # Social autopost: BDL final scores, the independent source a recap's score is checked against.
    ("edge_nfl_games", "home_score", "INTEGER"),
    ("edge_nfl_games", "away_score", "INTEGER"),
    # Per-game picks: the tip wave a nightly leg was locked in.
    ("edge_nightly_legs", "wave", "INTEGER"),
]


async def init_edge_tables(eng=None):
    """Create missing edge_* tables and columns only. The edge worker runs this on boot because
    it can tick before the API's init_db (2026-10-18). Returns add_missing_columns' (added, skipped)."""
    import src.models  # noqa: F401  registers the edge tables on Base.metadata

    eng = eng or engine
    tables = [t for name, t in Base.metadata.tables.items() if name.startswith("edge_")]
    async with eng.begin() as conn:
        await conn.run_sync(lambda c: Base.metadata.create_all(c, tables=tables))
    return await add_missing_columns(eng, EDGE_COLUMN_MIGRATIONS)


async def init_db() -> None:
    """Initialize database tables and run pending column migrations."""
    from sqlalchemy import text

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Add columns that create_all won't add to existing tables
    column_migrations = [
        ("mlb_games", "home_first_inning_runs", "INTEGER"),
        ("mlb_games", "away_first_inning_runs", "INTEGER"),
        ("mlb_team_stats", "first_inning_scored", "INTEGER"),
        ("mlb_team_stats", "first_inning_scoreless", "INTEGER"),
        ("mlb_team_stats", "first_inning_score_pct", "NUMERIC(4,3)"),
        ("mlb_team_stats", "first_inning_runs_avg", "NUMERIC(4,2)"),
        ("mlb_team_stats", "team_whip", "NUMERIC(5,3)"),
        ("mlb_games", "pregame_tweet_posted", "BOOLEAN DEFAULT FALSE"),
        ("mlb_games", "first_inning_tweet_posted", "BOOLEAN DEFAULT FALSE"),
        ("mlb_games", "final_tweet_posted", "BOOLEAN DEFAULT FALSE"),
        ("mlb_prediction_snapshots", "celebration_tweet_posted", "BOOLEAN DEFAULT FALSE"),
        # Closing-line value (roadmap Phase 1). Additive + nullable; old rows
        # stay valid and simply carry NULL = "never measured".
        ("mlb_prediction_snapshots", "closing_novig_prob", "NUMERIC(6,5)"),
        ("mlb_prediction_snapshots", "clv", "NUMERIC(7,5)"),
        ("mlb_prediction_snapshots", "clv_books", "INTEGER"),
        ("prediction_snapshots", "celebration_tweet_posted", "BOOLEAN DEFAULT FALSE"),
        *EDGE_COLUMN_MIGRATIONS,
    ]

    added, skipped = await add_missing_columns(engine, column_migrations)
    if added or skipped:
        print(f"[DB] columns added: {added}; skipped (lock busy, retried next boot): {skipped}", flush=True)

    # Add unique constraints needed for ON CONFLICT upserts
    unique_constraints = [
        ("mlb_predictions", "uq_mlb_predictions_game_market", "game_id, market_type"),
    ]

    async with engine.begin() as conn:
        for table, name, columns in unique_constraints:
            try:
                # Check if constraint exists first (PostgreSQL doesn't have IF NOT EXISTS for constraints)
                exists_result = await conn.execute(text(
                    "SELECT 1 FROM pg_constraint WHERE conname = :name"
                ), {"name": name})
                if exists_result.scalar() is None:
                    await conn.execute(text(
                        f"ALTER TABLE {table} ADD CONSTRAINT {name} UNIQUE ({columns})"
                    ))
            except Exception:
                pass  # Constraint conflict or table doesn't exist

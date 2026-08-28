import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


DB_DIR = Path("data")

# Each thread/agent passes its own database path.
# No global DB_PATH is used.


def now():
    return datetime.now(timezone.utc).isoformat()


def get_db(db_path):
    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        db_path,
        timeout=30,
    )

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    return conn


def jdump(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_database(db_path):

    with get_db(db_path) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                agent_name TEXT,
                strategy_version TEXT,
                started_at TEXT,
                ended_at TEXT,
                games_requested INTEGER,
                concurrency INTEGER,

                rating_before_json TEXT,
                rating_after_json TEXT
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,

                session_id TEXT,
                agent_name TEXT,
                strategy_version TEXT,

                family TEXT,
                your_player TEXT,

                opponent_type TEXT,
                opponent_name TEXT,

                started_at TEXT,
                completed_at TEXT,

                final_outcome TEXT,

                player_1_payoff REAL,
                player_2_payoff REAL,

                initial_state TEXT,
                final_state TEXT,
                final_result TEXT,

                completed INTEGER DEFAULT 0
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS rounds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                game_id TEXT NOT NULL,
                session_id TEXT,

                agent_name TEXT,
                strategy_version TEXT,

                family TEXT,
                round INTEGER,

                event_json TEXT,

                created_at TEXT,

                UNIQUE(game_id, round)
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS moves (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                game_id TEXT NOT NULL,
                session_id TEXT,

                agent_name TEXT,
                strategy_version TEXT,

                family TEXT,
                phase TEXT,
                round INTEGER,

                current_player TEXT,

                valid_actions TEXT,
                state_json TEXT,
                action_json TEXT,

                created_at TEXT
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS rating_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                session_id TEXT,
                agent_name TEXT,

                captured_at TEXT,

                bargaining_rating REAL,
                bargaining_games INTEGER,

                negotiation_rating REAL,
                negotiation_games INTEGER,

                persuasion_rating REAL,
                persuasion_games INTEGER,

                raw_stats_json TEXT
            )
        """)

        db.commit()


# ============================================================
# SESSION
# ============================================================

def create_session(
    db_path,
    agent_name,
    strategy_version,
    games_requested,
    concurrency,
    rating_before=None,
):

    import uuid

    session_id = str(
        uuid.uuid4()
    )

    with get_db(db_path) as db:

        db.execute("""
            INSERT INTO sessions (
                session_id,
                agent_name,
                strategy_version,
                started_at,
                games_requested,
                concurrency,
                rating_before_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            agent_name,
            strategy_version,
            now(),
            games_requested,
            concurrency,
            jdump(
                rating_before
            )
            if rating_before is not None
            else None,
        ))

        db.commit()

    return session_id


def finish_session(
    db_path,
    session_id,
    rating_after=None,
):

    with get_db(db_path) as db:

        db.execute("""
            UPDATE sessions
            SET
                ended_at = ?,
                rating_after_json = ?
            WHERE session_id = ?
        """, (
            now(),

            jdump(
                rating_after
            )
            if rating_after is not None
            else None,

            session_id,
        ))

        db.commit()


# ============================================================
# RATING HISTORY
# ============================================================

def save_rating_snapshot(
    db_path,
    session_id,
    agent_name,
    stats,
):

    scores = stats.get(
        "scores",
        {},
    )

    bargaining = scores.get(
        "bargaining",
        {},
    )

    negotiation = scores.get(
        "negotiation",
        {},
    )

    persuasion = scores.get(
        "persuasion",
        {},
    )

    with get_db(db_path) as db:

        db.execute("""
            INSERT INTO rating_history (
                session_id,
                agent_name,
                captured_at,

                bargaining_rating,
                bargaining_games,

                negotiation_rating,
                negotiation_games,

                persuasion_rating,
                persuasion_games,

                raw_stats_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            agent_name,
            now(),

            bargaining.get(
                "rating"
            ),

            bargaining.get(
                "games_played"
            ),

            negotiation.get(
                "rating"
            ),

            negotiation.get(
                "games_played"
            ),

            persuasion.get(
                "rating"
            ),

            persuasion.get(
                "games_played"
            ),

            jdump(stats),
        ))

        db.commit()


# ============================================================
# GAME START
# ============================================================

def save_game_start(
    db_path,
    game,
    session_id,
    agent_name,
    strategy_version,
):

    game_id = game.get(
        "game_id"
    )

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    opponent = game.get(
        "opponent",
        {},
    ) or {}

    with get_db(db_path) as db:

        db.execute("""
            INSERT OR IGNORE INTO games (
                game_id,
                session_id,
                agent_name,
                strategy_version,

                family,
                your_player,

                opponent_type,
                opponent_name,

                started_at,
                initial_state
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            game_id,

            session_id,

            agent_name,

            strategy_version,

            game.get(
                "game_family"
            ),

            game.get(
                "your_player"
            ),

            opponent.get(
                "type"
            ),

            opponent.get(
                "name"
            ),

            now(),

            jdump(state),
        ))

        db.commit()


# ============================================================
# GAME STATE
# ============================================================

def save_game_state(
    db_path,
    game,
):

    game_id = game.get(
        "game_id"
    )

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    with get_db(db_path) as db:

        db.execute("""
            UPDATE games

            SET final_state = ?

            WHERE game_id = ?
        """, (
            jdump(state),
            game_id,
        ))

        db.commit()


# ============================================================
# HISTORY
# ============================================================

def save_history(
    db_path,
    game,
    session_id,
    agent_name,
    strategy_version,
):

    game_id = game.get(
        "game_id"
    )

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    history = state.get(
        "history",
        [],
    )

    if not isinstance(
        history,
        list,
    ):
        return

    with get_db(db_path) as db:

        for event in history:

            if not isinstance(
                event,
                dict,
            ):
                continue

            round_number = event.get(
                "round"
            )

            if round_number is None:
                continue

            db.execute("""
                INSERT OR REPLACE INTO rounds (
                    game_id,
                    session_id,

                    agent_name,
                    strategy_version,

                    family,
                    round,

                    event_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                game_id,

                session_id,

                agent_name,

                strategy_version,

                game.get(
                    "game_family"
                ),

                round_number,

                jdump(event),

                now(),
            ))

        db.commit()


# ============================================================
# MOVE
# ============================================================

def save_move(
    db_path,
    game,
    action,
    session_id,
    agent_name,
    strategy_version,
):

    game_id = game.get(
        "game_id"
    )

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    valid_actions = game.get(
        "valid_actions",
        {},
    )

    with get_db(db_path) as db:

        db.execute("""
            INSERT INTO moves (
                game_id,
                session_id,

                agent_name,
                strategy_version,

                family,
                phase,
                round,

                current_player,

                valid_actions,
                state_json,
                action_json,

                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            game_id,

            session_id,

            agent_name,

            strategy_version,

            game.get(
                "game_family"
            ),

            game.get(
                "phase"
            ),

            state.get(
                "round"
            ),

            state.get(
                "current_player"
            ),

            jdump(
                valid_actions
            ),

            jdump(
                state
            ),

            jdump(
                action
            ),

            now(),
        ))

        db.commit()


# ============================================================
# GAME COMPLETION
# ============================================================

def mark_game_complete(
    db_path,
    game,
):

    game_id = game.get(
        "game_id"
    )

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    # The SDK game dict normally does not expose
    # the final result directly to strategy().
    #
    # Therefore we preserve the complete final
    # visible state and mark completion when
    # the state itself reports completed.

    completed = (
        state.get("phase")
        == "completed"
    )

    if not completed:
        return

    result = state.get(
        "result"
    )

    with get_db(db_path) as db:

        db.execute("""
            UPDATE games
            SET
                completed = 1,
                completed_at = ?,
                final_result = ?,
                final_outcome = ?
            WHERE game_id = ?
        """, (
            now(),

            jdump(result)
            if result is not None
            else None,

            result.get("outcome")
            if isinstance(
                result,
                dict,
            )
            else None,

            game_id,
        ))

        db.commit()


# ============================================================
# DATABASE STATS
# ============================================================

def database_stats(
    db_path
):

    init_database(
        db_path
    )

    with get_db(db_path) as db:

        sessions = db.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]

        games = db.execute(
            "SELECT COUNT(*) FROM games"
        ).fetchone()[0]

        rounds = db.execute(
            "SELECT COUNT(*) FROM rounds"
        ).fetchone()[0]

        moves = db.execute(
            "SELECT COUNT(*) FROM moves"
        ).fetchone()[0]

        ratings = db.execute(
            "SELECT COUNT(*) FROM rating_history"
        ).fetchone()[0]

    return {
        "sessions": sessions,
        "games": games,
        "rounds": rounds,
        "moves": moves,
        "rating_snapshots": ratings,
    }
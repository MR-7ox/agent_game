import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================
DB_DIR = Path("data")
DB_PATH = DB_DIR / "glee_training.db"


DB_LOCK = threading.Lock()


# ============================================================
# HELPERS
# ============================================================

def set_database(name):
    global DB_PATH

    DB_PATH = DB_DIR / name

def now():
    return datetime.now(timezone.utc).isoformat()


def get_db():
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return sqlite3.connect(
        DB_PATH,
        timeout=30,
    )


def to_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def init_database():

    with DB_LOCK:

        with get_db() as conn:

            # ------------------------------------------------
            # SESSIONS
            # ------------------------------------------------

            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    strategy_version TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    games_requested INTEGER,
                    concurrency INTEGER
                )
            """)

            # ------------------------------------------------
            # GAMES
            # ------------------------------------------------

            conn.execute("""
                CREATE TABLE IF NOT EXISTS games (
                    game_id TEXT PRIMARY KEY,

                    session_id TEXT,

                    strategy_version TEXT,

                    family TEXT,

                    player TEXT,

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

            # ------------------------------------------------
            # ROUNDS
            #
            # Stores the COMPLETE GLEE history event as JSON.
            # This handles different structures for:
            #
            # bargaining
            # negotiation
            # persuasion
            # ------------------------------------------------

            conn.execute("""
                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    game_id TEXT NOT NULL,

                    session_id TEXT,

                    strategy_version TEXT,

                    family TEXT,

                    round INTEGER,

                    event_json TEXT NOT NULL,

                    created_at TEXT,

                    UNIQUE(game_id, round)
                )
            """)

            # ------------------------------------------------
            # MOVES
            #
            # Stores every decision our agent makes.
            # ------------------------------------------------

            conn.execute("""
                CREATE TABLE IF NOT EXISTS moves (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    game_id TEXT NOT NULL,

                    session_id TEXT,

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

            conn.commit()


# ============================================================
# SESSION
# ============================================================

def create_session(
    strategy_version,
    games_requested,
    concurrency,
):

    session_id = str(uuid.uuid4())

    with DB_LOCK:

        with get_db() as conn:

            conn.execute("""
                INSERT INTO sessions (
                    session_id,
                    strategy_version,
                    started_at,
                    games_requested,
                    concurrency
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                session_id,
                strategy_version,
                now(),
                games_requested,
                concurrency,
            ))

            conn.commit()

    return session_id


def finish_session(session_id):

    if not session_id:
        return

    with DB_LOCK:

        with get_db() as conn:

            conn.execute("""
                UPDATE sessions
                SET ended_at = ?
                WHERE session_id = ?
            """, (
                now(),
                session_id,
            ))

            conn.commit()


# ============================================================
# GAME START
# ============================================================

def save_game_start(
    game,
    session_id,
    strategy_version,
):

    game_id = game.get("game_id")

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

    with DB_LOCK:

        with get_db() as conn:

            conn.execute("""
                INSERT OR IGNORE INTO games (
                    game_id,
                    session_id,
                    strategy_version,
                    family,
                    player,
                    opponent_type,
                    opponent_name,
                    started_at,
                    initial_state,
                    completed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """, (
                game_id,

                session_id,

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

                to_json(state),
            ))

            conn.commit()


# ============================================================
# CURRENT / FINAL STATE
# ============================================================

def save_game_state(
    game,
    session_id,
    strategy_version,
):

    game_id = game.get("game_id")

    if not game_id:
        return

    state = game.get(
        "game_state",
        {},
    )

    with DB_LOCK:

        with get_db() as conn:

            conn.execute("""
                UPDATE games

                SET final_state = ?

                WHERE game_id = ?
            """, (
                to_json(state),
                game_id,
            ))

            conn.commit()


# ============================================================
# HISTORY / ROUNDS
# ============================================================

def save_history(
    game,
    session_id,
    strategy_version,
):

    game_id = game.get("game_id")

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

    if not isinstance(history, list):
        return

    with DB_LOCK:

        with get_db() as conn:

            for event in history:

                if not isinstance(event, dict):
                    continue

                round_number = event.get(
                    "round"
                )

                if round_number is None:
                    continue

                conn.execute("""
                    INSERT OR REPLACE INTO rounds (
                        game_id,
                        session_id,
                        strategy_version,
                        family,
                        round,
                        event_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    game_id,

                    session_id,

                    strategy_version,

                    game.get(
                        "game_family"
                    ),

                    round_number,

                    to_json(event),

                    now(),
                ))

            conn.commit()


# ============================================================
# SAVE AGENT MOVE
# ============================================================

def save_move(
    game,
    action,
    session_id,
    strategy_version,
):

    game_id = game.get("game_id")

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

    with DB_LOCK:

        with get_db() as conn:

            conn.execute("""
                INSERT INTO moves (
                    game_id,
                    session_id,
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
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                game_id,

                session_id,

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

                to_json(
                    valid_actions
                ),

                to_json(
                    state
                ),

                to_json(
                    action
                ),

                now(),
            ))

            conn.commit()


# ============================================================
# DATABASE INFORMATION
# ============================================================

def database_path():

    return str(
        DB_PATH.absolute()
    )


def database_stats():

    init_database()

    with get_db() as conn:

        sessions = conn.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]

        games = conn.execute(
            "SELECT COUNT(*) FROM games"
        ).fetchone()[0]

        rounds = conn.execute(
            "SELECT COUNT(*) FROM rounds"
        ).fetchone()[0]

        moves = conn.execute(
            "SELECT COUNT(*) FROM moves"
        ).fetchone()[0]

    return {
        "sessions": sessions,
        "games": games,
        "rounds": rounds,
        "moves": moves,
    }
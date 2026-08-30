import json
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# CONFIG
# ============================================================

STRATEGY_VERSION = "v1"

DB_PATH = Path("glee_games.db")

DB_LOCK = threading.Lock()


PARAMS = {

    # --------------------------------------------------------
    # BARGAINING
    # --------------------------------------------------------

    "bargaining": {
        "initial_keep": 0.55,
        "minimum_accept": 0.35,
        "deadline_concession": 0.08,
    },

    # --------------------------------------------------------
    # NEGOTIATION
    # --------------------------------------------------------

    "negotiation": {
        "seller_initial": 1.20,
        "buyer_initial": 0.80,

        "seller_concession": 0.06,
        "buyer_concession": 0.06,
    },

    # --------------------------------------------------------
    # PERSUASION
    # --------------------------------------------------------

    "persuasion": {
        "buy_margin": 0.0,
    },
}


# ============================================================
# DATABASE
# ============================================================

def init_database():

    with sqlite3.connect(DB_PATH) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS moves (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                game_id TEXT,
                strategy_version TEXT,

                family TEXT,
                phase TEXT,

                round INTEGER,
                max_rounds INTEGER,

                player TEXT,

                state_json TEXT,
                valid_actions_json TEXT,
                action_json TEXT,

                created_at TEXT
            )
        """)

        db.commit()


def save_move(game, action):

    state = game.get(
        "game_state",
        {}
    )

    valid_actions = game.get(
        "valid_actions",
        {}
    )

    now = datetime.now(
        timezone.utc
    ).isoformat()

    with DB_LOCK:

        with sqlite3.connect(
            DB_PATH
        ) as db:

            db.execute("""
                INSERT INTO moves (
                    game_id,
                    strategy_version,

                    family,
                    phase,

                    round,
                    max_rounds,

                    player,

                    state_json,
                    valid_actions_json,
                    action_json,

                    created_at
                )

                VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
            """, (

                game.get("game_id"),

                STRATEGY_VERSION,

                game.get("game_family"),
                game.get("phase"),

                state.get("round"),
                state.get("max_rounds"),

                game.get("your_player"),

                json.dumps(
                    state,
                    default=str
                ),

                json.dumps(
                    valid_actions,
                    default=str
                ),

                json.dumps(
                    action,
                    default=str
                ),

                now,
            ))

            db.commit()


# ============================================================
# HELPERS
# ============================================================

def clamp(x, low, high):

    return max(
        low,
        min(high, x)
    )


def history(state):

    value = state.get(
        "history",
        []
    )

    if isinstance(value, list):
        return value

    return []


# ============================================================
# BARGAINING
# ============================================================

def bargaining(game):

    state = game[
        "game_state"
    ]

    action_type = game[
        "valid_actions"
    ]["type"]

    money = state[
        "money_to_divide"
    ]

    current_player = state.get(
        "current_player"
    )

    round_number = state.get(
        "round",
        1
    )

    max_rounds = state.get(
        "max_rounds"
    )

    params = PARAMS[
        "bargaining"
    ]

    # ========================================================
    # OFFER
    # ========================================================

    if action_type == "offer":

        keep = params[
            "initial_keep"
        ]

        hist = history(state)

        # Count previous offers.
        previous_offers = sum(
            1
            for item in hist
            if isinstance(item, dict)
            and "offer" in item
        )

        # Become slightly more cooperative
        # after repeated negotiation.
        keep -= (
            previous_offers *
            0.02
        )

        # Deadline pressure.
        if max_rounds is not None:

            remaining = (
                max_rounds -
                round_number
            )

            if remaining <= 1:

                keep -= params[
                    "deadline_concession"
                ]

            elif remaining <= 2:

                keep -= (
                    params[
                        "deadline_concession"
                    ] / 2
                )

        keep = clamp(
            keep,
            0.35,
            0.65
        )

        my_gain = (
            money *
            keep
        )

        opponent_gain = (
            money -
            my_gain
        )

        if current_player == "player_1":

            return {
                "alice_gain":
                    my_gain,

                "bob_gain":
                    opponent_gain
            }

        return {
            "alice_gain":
                opponent_gain,

            "bob_gain":
                my_gain
        }

    # ========================================================
    # DECISION
    # ========================================================

    if action_type == "decision":

        offer = state.get(
            "last_offer"
        )

        if not offer:

            return {
                "decision":
                    "reject"
            }

        if current_player == "player_1":

            my_gain = offer[
                "player_1_gain"
            ]

        else:

            my_gain = offer[
                "player_2_gain"
            ]

        threshold = (
            money *
            params[
                "minimum_accept"
            ]
        )

        # If this is the final round,
        # reduce the threshold.
        if (
            max_rounds is not None
            and round_number >= max_rounds
        ):

            threshold *= 0.85

        if my_gain >= threshold:

            return {
                "decision":
                    "accept"
            }

        return {
            "decision":
                "reject"
        }

    raise ValueError(
        f"Unknown bargaining action: "
        f"{action_type}"
    )


# ============================================================
# NEGOTIATION
# ============================================================

def negotiation(game):

    state = game[
        "game_state"
    ]

    action_type = game[
        "valid_actions"
    ]["type"]

    me = state[
        "current_player"
    ]

    role = state[
        f"{me}_role"
    ]

    my_value = state[
        f"{me}_value"
    ]

    round_number = state.get(
        "round",
        1
    )

    max_rounds = state.get(
        "max_rounds"
    )

    params = PARAMS[
        "negotiation"
    ]

    # ========================================================
    # OFFER
    # ========================================================

    if action_type == "offer":

        if role == "seller":

            multiplier = params[
                "seller_initial"
            ]

            multiplier -= (
                params[
                    "seller_concession"
                ]
                *
                max(
                    0,
                    round_number - 1
                )
            )

            price = (
                my_value *
                multiplier
            )

            price = max(
                price,
                my_value
            )

        else:

            multiplier = params[
                "buyer_initial"
            ]

            multiplier += (
                params[
                    "buyer_concession"
                ]
                *
                max(
                    0,
                    round_number - 1
                )
            )

            price = (
                my_value *
                multiplier
            )

            price = min(
                price,
                my_value
            )

        return {
            "product_price":
                price
        }

    # ========================================================
    # DECISION
    # ========================================================

    if action_type == "decision":

        offer = state.get(
            "last_offer"
        )

        if not offer:

            return {
                "decision":
                    "WalkAway"
            }

        price = offer[
            "price"
        ]

        # ----------------------------------------------------
        # BUYER
        # ----------------------------------------------------

        if role == "buyer":

            if price <= my_value:

                return {
                    "decision":
                        "AcceptOffer"
                }

            # Final round cannot make another counteroffer.
            if (
                max_rounds is not None
                and round_number >= max_rounds
            ):

                return {
                    "decision":
                        "WalkAway"
                }

            counter = (
                price +
                my_value
            ) / 2

            counter = min(
                counter,
                my_value
            )

            return {
                "decision":
                    "RejectOffer",

                "product_price":
                    counter
            }

        # ----------------------------------------------------
        # SELLER
        # ----------------------------------------------------

        if price >= my_value:

            return {
                "decision":
                    "AcceptOffer"
            }

        if (
            max_rounds is not None
            and round_number >= max_rounds
        ):

            return {
                "decision":
                    "WalkAway"
            }

        counter = (
            price +
            my_value
        ) / 2

        counter = max(
            counter,
            my_value
        )

        return {
            "decision":
                "RejectOffer",

            "product_price":
                counter
        }

    raise ValueError(
        f"Unknown negotiation action: "
        f"{action_type}"
    )


# ============================================================
# PERSUASION
# ============================================================

def persuasion(game):

    state = game[
        "game_state"
    ]

    action_type = game[
        "valid_actions"
    ]["type"]

    # ========================================================
    # TEXT SELLER
    # ========================================================

    if action_type == "seller_message":

        quality = state.get(
            "current_quality"
        )

        if quality == "high":

            return {
                "message":
                    "This is a high-quality "
                    "product and I strongly "
                    "recommend buying it."
            }

        return {
            "message":
                "The product is available "
                "at the stated price."
        }

    # ========================================================
    # BINARY SELLER
    # ========================================================

    if action_type == "seller_recommendation":

        quality = state.get(
            "current_quality"
        )

        return {
            "decision":
                "yes"
                if quality == "high"
                else "no"
        }

    # ========================================================
    # BUYER
    # ========================================================

    if action_type == "buyer_decision":

        price = state[
            "product_price"
        ]

        p = state["p"]
        v = state["v"]
        u = state["u"]

        expected_value = (
            p * v
            +
            (1 - p) * u
        )

        margin = PARAMS[
            "persuasion"
        ]["buy_margin"]

        return {
            "decision":
                "yes"
                if expected_value >= (
                    price + margin
                )
                else "no"
        }

    raise ValueError(
        f"Unknown persuasion action: "
        f"{action_type}"
    )


# ============================================================
# DISPATCHER
# ============================================================

STRATEGIES = {

    "bargaining":
        bargaining,

    "negotiation":
        negotiation,

    "persuasion":
        persuasion,
}


def strategy(game):

    family = game[
        "game_family"
    ]

    if family not in STRATEGIES:

        raise ValueError(
            f"Unknown game family: "
            f"{family}"
        )

    action = STRATEGIES[
        family
    ](game)

    # Record the state + action.
    save_move(
        game,
        action
    )

    return action


# ============================================================
# INITIALIZE DATABASE
# ============================================================

init_database()
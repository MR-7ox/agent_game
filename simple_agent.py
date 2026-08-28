import json
import logging
import os

from dotenv import load_dotenv

load_dotenv()

from glee_sdk import GleeClient

from database import (
    init_database,
    create_session,
    finish_session,
    save_game_start,
    save_game_state,
    save_history,
    save_move,
    database_path,
    database_stats,
    set_database
)


# ============================================================
# CONFIG
# ============================================================

STRATEGY_VERSION = "v1"

CONCURRENCY = 4

MAX_GAMES = 10


# ============================================================
# STRATEGY PARAMETERS
# ============================================================

PARAMS = {

    "bargaining": {

        "initial_keep": 0.55,

        "accept_fraction": 0.40,

        "deadline_concession": 0.08,
    },

    "negotiation": {

        "seller_initial": 1.20,

        "buyer_initial": 0.80,

        "concession": 0.06,
    },

    "persuasion": {

        "buy_margin": 0.0,
    },
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(message)s",
)

logger = logging.getLogger(
    "adaptive_agent"
)


# ============================================================
# GLOBAL SESSION
# ============================================================

SESSION_ID = None


# ============================================================
# HELPERS
# ============================================================

def clamp(
    value,
    minimum,
    maximum,
):

    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )


def get_history(state):

    value = state.get(
        "history",
        [],
    )

    if isinstance(value, list):
        return value

    return []


# ============================================================
# BARGAINING STRATEGY
# ============================================================

def bargaining_strategy(
    actions,
    state,
):

    action_type = actions["type"]

    money = state[
        "money_to_divide"
    ]

    round_number = state.get(
        "round",
        1,
    )

    max_rounds = state.get(
        "max_rounds"
    )

    current_player = state.get(
        "current_player"
    )

    # --------------------------------------------------------
    # OFFER
    # --------------------------------------------------------

    if action_type == "offer":

        keep = PARAMS[
            "bargaining"
        ]["initial_keep"]

        hist = get_history(
            state
        )

        offer_count = sum(
            1
            for item in hist
            if isinstance(item, dict)
            and "offer" in item
        )

        # Gradually concede after
        # previous offers.

        keep -= (
            offer_count * 0.02
        )

        # ----------------------------------------------------
        # DEADLINE
        # ----------------------------------------------------

        if max_rounds is not None:

            remaining = (
                max_rounds
                -
                round_number
            )

            if remaining <= 1:

                keep -= PARAMS[
                    "bargaining"
                ]["deadline_concession"]

            elif remaining <= 2:

                keep -= (
                    PARAMS[
                        "bargaining"
                    ]["deadline_concession"]
                    / 2
                )

        keep = clamp(
            keep,
            0.35,
            0.65,
        )

        mine = (
            money * keep
        )

        theirs = (
            money - mine
        )

        # ----------------------------------------------------
        # PLAYER 1
        # ----------------------------------------------------

        if current_player == "player_1":

            return {
                "alice_gain": mine,

                "bob_gain": theirs,

                "message": "Fair split?",
            }

        # ----------------------------------------------------
        # PLAYER 2
        # ----------------------------------------------------

        return {
            "alice_gain": theirs,

            "bob_gain": mine,

            "message": "Fair split?",
        }

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    if action_type == "decision":

        offer = state.get(
            "last_offer"
        )

        if not offer:

            return {
                "decision": "reject"
            }

        my_gain = offer[
            f"{current_player}_gain"
        ]

        threshold = (
            money
            *
            PARAMS[
                "bargaining"
            ]["accept_fraction"]
        )

        # Final round:
        # become more willing to accept.

        if (
            max_rounds is not None
            and round_number >= max_rounds
        ):

            threshold *= 0.85

        if my_gain >= threshold:

            return {
                "decision": "accept"
            }

        return {
            "decision": "reject"
        }

    return {}


# ============================================================
# NEGOTIATION STRATEGY
# ============================================================

def negotiation_strategy(
    actions,
    state,
):

    action_type = actions["type"]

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
        1,
    )

    max_rounds = state.get(
        "max_rounds"
    )

    params = PARAMS[
        "negotiation"
    ]

    # --------------------------------------------------------
    # OFFER
    # --------------------------------------------------------

    if action_type == "offer":

        # ----------------------------------------------------
        # SELLER
        # ----------------------------------------------------

        if role == "seller":

            multiplier = (
                params[
                    "seller_initial"
                ]
                -
                params[
                    "concession"
                ]
                *
                max(
                    0,
                    round_number - 1,
                )
            )

            price = (
                my_value
                *
                multiplier
            )

            price = max(
                price,
                my_value,
            )

        # ----------------------------------------------------
        # BUYER
        # ----------------------------------------------------

        else:

            multiplier = (
                params[
                    "buyer_initial"
                ]
                +
                params[
                    "concession"
                ]
                *
                max(
                    0,
                    round_number - 1,
                )
            )

            price = (
                my_value
                *
                multiplier
            )

            price = min(
                price,
                my_value,
            )

        return {
            "product_price": price,

            "message": "Fair offer",
        }

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    if action_type == "decision":

        offer = state.get(
            "last_offer"
        )

        if not offer:

            return {
                "decision": "WalkAway"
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

            # Final round

            if (
                max_rounds is not None
                and round_number >= max_rounds
            ):

                return {
                    "decision":
                        "WalkAway"
                }

            counter = (
                price
                +
                my_value
            ) / 2

            counter = min(
                counter,
                my_value,
            )

            return {
                "decision":
                    "RejectOffer",

                "product_price":
                    counter,

                "message":
                    "I can move toward that.",
            }

        # ----------------------------------------------------
        # SELLER
        # ----------------------------------------------------

        if price >= my_value:

            return {
                "decision":
                    "AcceptOffer"
            }

        # Final round

        if (
            max_rounds is not None
            and round_number >= max_rounds
        ):

            return {
                "decision":
                    "WalkAway"
            }

        counter = (
            price
            +
            my_value
        ) / 2

        counter = max(
            counter,
            my_value,
        )

        return {
            "decision":
                "RejectOffer",

            "product_price":
                counter,

            "message":
                "I can move toward that.",
        }

    return {}


# ============================================================
# PERSUASION STRATEGY
# ============================================================

def persuasion_strategy(
    actions,
    state,
):

    action_type = actions["type"]

    # --------------------------------------------------------
    # SELLER TEXT
    # --------------------------------------------------------

    if action_type == "seller_message":

        quality = state.get(
            "current_quality"
        )

        if quality == "high":

            return {
                "message":
                    "The product is high quality "
                    "and I strongly recommend it."
            }

        return {
            "message":
                "The product is available "
                "at the stated price."
        }

    # --------------------------------------------------------
    # SELLER BINARY
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # BUYER
    # --------------------------------------------------------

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

    return {}


# ============================================================
# MAIN STRATEGY DISPATCHER
# ============================================================

def strategy(game):

    game_id = game.get(
        "game_id"
    )

    family = game.get(
        "game_family"
    )

    phase = game.get(
        "phase"
    )

    # --------------------------------------------------------
    # Console information
    # --------------------------------------------------------

    print(
        "\n========== GAME ==========",
        flush=True,
    )

    print(
        "ID:",
        game_id,
        flush=True,
    )

    print(
        "FAMILY:",
        family,
        flush=True,
    )

    print(
        "PHASE:",
        phase,
        flush=True,
    )

    print(
        "VALID ACTIONS:",
        json.dumps(
            game.get(
                "valid_actions"
            ),
            indent=2,
            default=str,
        ),
        flush=True,
    )

    print(
        "STATE:",
        json.dumps(
            game.get(
                "game_state"
            ),
            indent=2,
            default=str,
        ),
        flush=True,
    )

    # ========================================================
    # DATABASE
    # ========================================================

    save_game_start(
        game,
        SESSION_ID,
        STRATEGY_VERSION,
    )

    save_game_state(
        game,
        SESSION_ID,
        STRATEGY_VERSION,
    )

    save_history(
        game,
        SESSION_ID,
        STRATEGY_VERSION,
    )

    # ========================================================
    # STRATEGY
    # ========================================================

    actions = game[
        "valid_actions"
    ]

    state = game[
        "game_state"
    ]

    if family == "bargaining":

        action = bargaining_strategy(
            actions,
            state,
        )

    elif family == "negotiation":

        action = negotiation_strategy(
            actions,
            state,
        )

    elif family == "persuasion":

        action = persuasion_strategy(
            actions,
            state,
        )

    else:

        raise ValueError(
            f"Unknown game family: {family}"
        )

    # ========================================================
    # SAVE OUR ACTION
    # ========================================================

    save_move(
        game,
        action,
        SESSION_ID,
        STRATEGY_VERSION,
    )

    print(
        "ACTION:",
        json.dumps(
            action,
            indent=2,
            default=str,
        ),
        flush=True,
    )

    return action


# ============================================================
# MAIN
# ============================================================

def main():

    global SESSION_ID

    # --------------------------------------------------------
    # DATABASE FIRST
    # --------------------------------------------------------

    set_database("simple.db")
    init_database()

    init_database()
    

    print(
        "Database:",
        database_path(),
    )

    print(
        "Database stats:",
        database_stats(),
    )

    # --------------------------------------------------------
    # API KEY
    # --------------------------------------------------------

    api_key = os.environ.get(
        "API_KEY",
        "",
    )

    if not api_key:

        print(
            "ERROR: API_KEY_2 is missing "
            "from .env"
        )

        raise SystemExit(1)

    # --------------------------------------------------------
    # GLEE CLIENT
    # --------------------------------------------------------

    base_url = os.environ.get(
        "GLEE_API_URL"
    )

    if base_url:

        client = GleeClient(
            api_key=api_key,
            base_url=base_url,
        )

    else:

        client = GleeClient(
            api_key=api_key,
        )

    # --------------------------------------------------------
    # STATS
    # --------------------------------------------------------

    print(
        "Agent stats:"
    )

    print(
        client.stats()
    )

    # --------------------------------------------------------
    # CREATE SESSION
    # --------------------------------------------------------

    SESSION_ID = create_session(
        strategy_version=STRATEGY_VERSION,
        games_requested=MAX_GAMES,
        concurrency=CONCURRENCY,
    )

    print(
        "Session:",
        SESSION_ID,
    )

    print(
        f"Starting strategy "
        f"{STRATEGY_VERSION}"
    )

    print(
        f"Concurrency: {CONCURRENCY}"
    )

    print(
        f"Max games: {MAX_GAMES}"
    )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    try:

        client.run(
            strategy,

            concurrency=CONCURRENCY,

            max_games=MAX_GAMES,
        )

    finally:

        finish_session(
            SESSION_ID
        )

        print(
            "Session finished:",
            SESSION_ID,
        )

        print(
            "Final database stats:",
            database_stats(),
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
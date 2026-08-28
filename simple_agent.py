import logging
import os
import threading
import json
from pathlib import Path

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

    save_rating_snapshot,
    mark_game_complete,

    database_stats,
)


# ============================================================
# GLOBAL CONFIG
# ============================================================

STRATEGY_VERSION = "v2"

# Games running simultaneously PER AGENT.
CONCURRENCY = 12

# Completed games PER AGENT.
MAX_GAMES = 1000


# ============================================================
# FOUR AGENTS
# ============================================================
AGENTS = [
    {
        "name": "Romanoff",
        "api_env": "API_KEY",
        "database": "romanoff.db",
    },

    {
        "name": "Captain America",
        "api_env": "API_KEY_2",
        "database": "captain_america.db",
    },

    {
        "name": "Nikolas",
        "api_env": "API_KEY_3",
        "database": "nikolas.db",
    },

    {
        "name": "Winter Soldier",
        "api_env": "API_KEY_4",
        "database": "winter_soldier.db",
    },

    {
        "name": "AGENT_SUMMERS",
        "api_env": "API_KEY_5",
        "database": "new_agent.db",
    },
]

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s "
        "%(levelname)s "
        "%(threadName)s "
        "%(message)s"
    ),
)

logger = logging.getLogger(
    "GLEE-MULTI"
)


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


def history(state):

    value = state.get(
        "history",
        [],
    )

    if isinstance(
        value,
        list,
    ):
        return value

    return []


# ============================================================
# BARGAINING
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

        # Start slightly aggressive,
        # then concede as the game progresses.

        keep = 0.55

        previous_offers = sum(
            1
            for item in history(state)
            if isinstance(
                item,
                dict,
            )
            and (
                "offer" in item
                or "player_1_gain" in item
            )
        )

        keep -= (
            previous_offers * 0.015
        )

        if max_rounds is not None:

            remaining = (
                max_rounds
                - round_number
            )

            if remaining <= 1:
                keep -= 0.08

            elif remaining <= 2:
                keep -= 0.04

        keep = clamp(
            keep,
            0.40,
            0.60,
        )

        mine = money * keep

        theirs = (
            money - mine
        )

        if current_player == "player_1":

            return {
                "alice_gain": mine,
                "bob_gain": theirs,
                "message": "Fair split?",
            }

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
            money * 0.40
        )

        # Become more willing to
        # accept near the deadline.

        if (
            max_rounds is not None
            and round_number
            >= max_rounds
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
# NEGOTIATION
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

    # --------------------------------------------------------
    # OFFER
    # --------------------------------------------------------

    if action_type == "offer":

        if role == "seller":

            # Seller starts above value
            # and gradually concedes.

            multiplier = (
                1.20
                - 0.06
                *
                max(
                    0,
                    round_number - 1,
                )
            )

            price = (
                my_value
                * multiplier
            )

            price = max(
                price,
                my_value,
            )

        else:

            # Buyer starts below value
            # and gradually raises offer.

            multiplier = (
                0.80
                + 0.06
                *
                max(
                    0,
                    round_number - 1,
                )
            )

            price = (
                my_value
                * multiplier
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

            if (
                max_rounds is not None
                and round_number
                >= max_rounds
            ):

                return {
                    "decision":
                        "WalkAway"
                }

            # IMPORTANT:
            # Use valid_actions to determine
            # whether a counteroffer is legal.

            fields = actions.get(
                "fields",
                {},
            )

            if "product_price" in fields:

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
                }

            return {
                "decision":
                    "WalkAway"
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
            and round_number
            >= max_rounds
        ):

            return {
                "decision":
                    "WalkAway"
            }

        fields = actions.get(
            "fields",
            {},
        )

        if "product_price" in fields:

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
            }

        return {
            "decision":
                "WalkAway"
        }

    return {}


# ============================================================
# PERSUASION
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
                    "Today's unit is high quality. "
                    "I recommend buying it."
            }

        return {
            "message":
                "I would pass on this unit; "
                "the quality looks weak."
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

        # Buy only when expected
        # value beats price.

        return {
            "decision":
                "yes"
                if expected_value > price
                else "no"
        }

    return {}


# ============================================================
# DISPATCHER
# ============================================================

def calculate_action(
    game
):

    family = game[
        "game_family"
    ]

    actions = game[
        "valid_actions"
    ]

    state = game[
        "game_state"
    ]

    if family == "bargaining":

        return bargaining_strategy(
            actions,
            state,
        )

    if family == "negotiation":

        return negotiation_strategy(
            actions,
            state,
        )

    if family == "persuasion":

        return persuasion_strategy(
            actions,
            state,
        )

    raise ValueError(
        f"Unknown game family: {family}"
    )


# ============================================================
# CREATE STRATEGY FOR ONE AGENT
# ============================================================

def make_strategy(
    agent,
    db_path,
    session_id,
):

    def strategy(game):

        # ----------------------------------------------------
        # DATABASE: GAME
        # ----------------------------------------------------

        save_game_start(
            db_path,
            game,
            session_id,
            agent["name"],
            STRATEGY_VERSION,
        )

        # ----------------------------------------------------
        # DATABASE: STATE
        # ----------------------------------------------------

        save_game_state(
            db_path,
            game,
        )

        # ----------------------------------------------------
        # DATABASE: COMPLETE HISTORY
        # ----------------------------------------------------

        save_history(
            db_path,
            game,
            session_id,
            agent["name"],
            STRATEGY_VERSION,
        )

        # ----------------------------------------------------
        # CALCULATE MOVE
        # ----------------------------------------------------

        action = calculate_action(
            game
        )

        # ----------------------------------------------------
        # DATABASE: OUR MOVE
        # ----------------------------------------------------

        save_move(
            db_path,
            game,
            action,
            session_id,
            agent["name"],
            STRATEGY_VERSION,
        )

        # ----------------------------------------------------
        # DATABASE: COMPLETION
        # ----------------------------------------------------

        mark_game_complete(
            db_path,
            game,
        )

        logger.info(
            "%s | %s | round=%s | action=%s",
            agent["name"],
            game.get(
                "game_family"
            ),
            game.get(
                "game_state",
                {},
            ).get(
                "round"
            ),
            action,
        )

        return action

    return strategy


# ============================================================
# RUN ONE AGENT
# ============================================================

def run_agent(
    agent
):

    name = agent[
        "name"
    ]

    api_env = agent[
        "api_env"
    ]

    db_file = agent[
        "database"
    ]

    api_key = os.environ.get(
        api_env
    )

    if not api_key:

        logger.error(
            "%s: %s is missing",
            name,
            api_env,
        )

        return

    db_path = (
        Path("data")
        /
        db_file
    )

    # --------------------------------------------------------
    # DATABASE
    # --------------------------------------------------------

    init_database(
        db_path
    )

    # --------------------------------------------------------
    # CLIENT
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
    # RATING BEFORE
    # --------------------------------------------------------

    try:

        rating_before = (
            client.stats()
        )

    except Exception as exc:

        logger.exception(
            "%s: failed to get stats: %s",
            name,
            exc,
        )

        rating_before = {}

    # --------------------------------------------------------
    # SESSION
    # --------------------------------------------------------

    session_id = create_session(
        db_path,

        name,

        STRATEGY_VERSION,

        MAX_GAMES,

        CONCURRENCY,

        rating_before,
    )

    # Store initial rating.

    save_rating_snapshot(
        db_path,
        session_id,
        name,
        rating_before,
    )

    logger.info(
        "%s STARTING | API=%s | DB=%s",
        name,
        api_env,
        db_path,
    )

    logger.info(
        "%s BEFORE STATS: %s",
        name,
        json.dumps(
            rating_before,
            default=str,
        ),
    )

    # --------------------------------------------------------
    # STRATEGY
    # --------------------------------------------------------

    strategy = make_strategy(
        agent,
        db_path,
        session_id,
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

    except Exception as exc:

        logger.exception(
            "%s ERROR: %s",
            name,
            exc,
        )

    finally:

        # ----------------------------------------------------
        # RATING AFTER
        # ----------------------------------------------------

        try:

            rating_after = (
                client.stats()
            )

        except Exception as exc:

            logger.exception(
                "%s: failed to get final stats: %s",
                name,
                exc,
            )

            rating_after = {}

        save_rating_snapshot(
            db_path,
            session_id,
            name,
            rating_after,
        )

        finish_session(
            db_path,
            session_id,
            rating_after,
        )

        logger.info(
            "%s AFTER STATS: %s",
            name,
            json.dumps(
                rating_after,
                default=str,
            ),
        )

        logger.info(
            "%s DATABASE: %s",
            name,
            database_stats(
                db_path
            ),
        )

        logger.info(
            "%s FINISHED",
            name,
        )


# ============================================================
# RUN ALL FOUR
# ============================================================

def main():

    threads = []

    for agent in AGENTS:

        thread = threading.Thread(
            target=run_agent,
            args=(agent,),
            name=agent["name"],
        )

        thread.start()

        threads.append(
            thread
        )

    for thread in threads:

        thread.join()

    print()
    print(
        "=========================================="
    )
    print(
        "ALL FOUR AGENTS FINISHED"
    )
    print(
        "=========================================="
    )

    for agent in AGENTS:

        db_path = (
            Path("data")
            /
            agent["database"]
        )

        print(
            agent["name"],
            database_stats(
                db_path
            ),
        )


if __name__ == "__main__":

    main()
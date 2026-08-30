"""
Winter Soldier - Maximum Concurrency Test
100 concurrent games, aggressive optimization, single agent
"""

import logging
import os
import json
import joblib
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

STRATEGY_VERSION = "v6_winter_soldier_stable"
CONCURRENCY = 12   # Avoid turn timeouts from API and SQLite contention
MAX_GAMES = 30     # Fit the timed trial while covering all three families
AGENT_API_ENV = os.environ.get("GLEE_AGENT_API", "API_KEY_3")
AGENT_NAME = os.environ.get("GLEE_AGENT_NAME", "winter_soldier")
DATABASE_NAME = os.environ.get("GLEE_AGENT_DB", "winter_soldier.db")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
)
logger = logging.getLogger("WINTER-SOLDIER")

from glee_sdk import GleeClient
from database import (
    init_database, create_session, finish_session, save_game_start,
    save_game_state, save_history, save_move, save_rating_snapshot,
    mark_game_complete, database_stats,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

def load_latest_models():
    if not MODELS_DIR.exists():
        return None, None, False
    model_dirs = sorted([d for d in MODELS_DIR.iterdir() if d.is_dir()])
    if not model_dirs:
        return None, None, False
    latest = model_dirs[-1]
    logger.info(f"Loading models from: {latest}")
    try:
        bargaining = joblib.load(latest / "bargaining_model.joblib")
        bargaining_feat = joblib.load(latest / "bargaining_features.joblib")
        negotiation = joblib.load(latest / "negotiation_model.joblib")
        negotiation_feat = joblib.load(latest / "negotiation_features.joblib")
        persuasion = joblib.load(latest / "persuasion_model.joblib")
        persuasion_feat = joblib.load(latest / "persuasion_features.joblib")
        return {
            'bargaining': {'model': bargaining, 'features': bargaining_feat},
            'negotiation': {'model': negotiation, 'features': negotiation_feat},
            'persuasion': {'model': persuasion, 'features': persuasion_feat},
        }, latest, True
    except Exception as e:
        logger.warning(f"Failed to load models: {e}")
        return None, None, False

MODELS, MODEL_DIR, MODELS_LOADED = load_latest_models()

# ============================================================
# OPTIMIZED STRATEGIES
# ============================================================

def bargaining_strategy(actions, state):
    """Optimized bargaining - accept good offers"""
    action_type = actions["type"]
    money = state["money_to_divide"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    current_player = state.get("current_player")
    
    if action_type == "offer":
        keep = 0.55
        if max_rounds:
            remaining = max_rounds - round_number
            if remaining <= 1:
                keep -= 0.08
            elif remaining <= 2:
                keep -= 0.04
        keep = max(0.40, min(0.60, keep))
        mine = money * keep
        theirs = money - mine
        
        if current_player == "player_1":
            return {"alice_gain": mine, "bob_gain": theirs, "message": "Fair split."}
        return {"alice_gain": theirs, "bob_gain": mine, "message": "Fair split."}
    
    if action_type == "decision":
        offer = state.get("last_offer")
        if not offer:
            return {"decision": "reject"}
        
        current_player = state.get("current_player")
        my_gain = offer.get("player_1_gain", 0) if current_player == "player_1" else offer.get("player_2_gain", 0)
        my_offer_fraction = my_gain / money if money > 0 else 0.5
        
        # Accept if >= 45% (aggressive)
        decision = "accept" if my_offer_fraction >= 0.45 else "reject"
        return {"decision": decision}
    return {}

def negotiation_strategy(actions, state):
    """Optimized negotiation"""
    action_type = actions["type"]
    me = state["current_player"]
    role = state[f"{me}_role"]
    my_value = state[f"{me}_value"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    
    if action_type == "offer":
        if role == "seller":
            multiplier = 1.20 - 0.06 * max(0, round_number - 1)
            price = max(my_value * multiplier, my_value)
        else:
            multiplier = 0.80 + 0.06 * max(0, round_number - 1)
            price = min(my_value * multiplier, my_value)
        return {"product_price": price, "message": "Fair offer"}
    
    if action_type == "decision":
        offer = state.get("last_offer")
        if not offer:
            return {"decision": "WalkAway"}
        
        price = offer.get("price", state.get("product_price", 0))
        
        if role == "buyer":
            if price <= my_value * 1.05:
                return {"decision": "AcceptOffer"}
        else:
            if price >= my_value * 0.95:
                return {"decision": "AcceptOffer"}
        
        rounds_remaining = (max_rounds - round_number) if max_rounds else 0
        if rounds_remaining <= 0:
            return {"decision": "WalkAway"}

        # The API requires a product_price whenever RejectOffer is used.
        # Move the counter toward our reservation value as time runs out.
        if role == "buyer":
            counter_multiplier = min(0.98, 0.80 + 0.08 * max(0, round_number - 1))
        else:
            counter_multiplier = max(1.02, 1.20 - 0.08 * max(0, round_number - 1))

        return {
            "decision": "RejectOffer",
            "product_price": my_value * counter_multiplier,
            "message": "Counteroffer",
        }
    return {}

def persuasion_strategy(actions, state):
    """Pure EV calculation"""
    action_type = actions["type"]
    
    if action_type == "seller_message":
        quality = state.get("current_quality")
        return {"message": "High quality!" if quality == "high" else "Weak quality."}
    
    if action_type == "seller_recommendation":
        quality = state.get("current_quality")
        return {"decision": "yes" if quality == "high" else "no"}
    
    if action_type == "buyer_decision":
        price = state.get("product_price", 0)
        p = state.get("p", 0.5)
        v = state.get("v", 10)
        u = state.get("u", 0)
        expected_value = p * v + (1 - p) * u
        return {"decision": "yes" if expected_value > price else "no"}
    
    return {}

def calculate_action(game):
    family = game["game_family"]
    actions = game["valid_actions"]
    state = game["game_state"]
    
    if family == "bargaining":
        return bargaining_strategy(actions, state)
    if family == "negotiation":
        return negotiation_strategy(actions, state)
    if family == "persuasion":
        return persuasion_strategy(actions, state)
    raise ValueError(f"Unknown: {family}")

def make_strategy(db_path, session_id):
    def strategy(game):
        save_game_start(db_path, game, session_id, AGENT_NAME, STRATEGY_VERSION)
        save_game_state(db_path, game)
        save_history(db_path, game, session_id, AGENT_NAME, STRATEGY_VERSION)
        action = calculate_action(game)
        save_move(db_path, game, action, session_id, AGENT_NAME, STRATEGY_VERSION)
        mark_game_complete(db_path, game)
        return action
    return strategy

def main():
    logger.info("="*70)
    logger.info("WINTER SOLDIER - MAXIMUM CONCURRENCY TEST")
    logger.info(f"Strategy: {STRATEGY_VERSION}")
    logger.info(f"Concurrency: {CONCURRENCY} concurrent games")
    logger.info(f"Max games: {MAX_GAMES}")
    logger.info(f"Models loaded: {MODELS_LOADED}")
    logger.info("="*70)
    
    # Winter Soldier configuration
    api_key = os.environ.get(AGENT_API_ENV)
    if not api_key:
        logger.error(f"{AGENT_API_ENV} ({AGENT_NAME}) not found!")
        return
    
    db_path = Path("data") / DATABASE_NAME
    init_database(db_path)
    
    # Create client
    base_url = os.environ.get("GLEE_API_URL")
    client = GleeClient(api_key=api_key, base_url=base_url) if base_url else GleeClient(api_key=api_key)
    
    # Get rating before
    try:
        rating_before = client.stats()
        logger.info(f"Rating before: {rating_before}")
    except Exception as e:
        logger.warning(f"Failed to get initial stats: {e}")
        rating_before = {}
    
    # Create session
    session_id = create_session(db_path, AGENT_NAME, STRATEGY_VERSION, MAX_GAMES, CONCURRENCY, rating_before)
    save_rating_snapshot(db_path, session_id, AGENT_NAME, rating_before)
    
    # Create strategy
    strategy = make_strategy(db_path, session_id)
    
    # Run games
    logger.info(f"\n🚀 Starting {MAX_GAMES} games with {CONCURRENCY} concurrency...\n")
    
    try:
        client.run(strategy, concurrency=CONCURRENCY, max_games=MAX_GAMES)
    except Exception as exc:
        logger.exception(f"Error during execution: {exc}")
    
    finally:
        # Get rating after
        try:
            rating_after = client.stats()
            logger.info(f"Rating after: {rating_after}")
        except Exception as e:
            logger.warning(f"Failed to get final stats: {e}")
            rating_after = {}
        
        save_rating_snapshot(db_path, session_id, AGENT_NAME, rating_after)
        finish_session(db_path, session_id, rating_after)
        
        logger.info("\n" + "="*70)
        logger.info("EXECUTION COMPLETE")
        logger.info("="*70)
        print(database_stats(db_path))

if __name__ == "__main__":
    main()

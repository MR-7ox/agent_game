"""
ML-Optimized Agent Strategy
Uses trained ML models for each game family with versioning support
"""

import logging
import os
import threading
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# STRATEGY VERSION CONFIGURATION
# ============================================================

STRATEGY_VERSION = "v2_ml_optimized"
# Available versions: "v1_baseline", "v2_ml_optimized", etc.

# Model directory (latest model is used)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Games running simultaneously PER AGENT
CONCURRENCY = 12
MAX_GAMES = 10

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

logger = logging.getLogger("GLEE-ML-AGENT")

# ============================================================
# GLEE SDK
# ============================================================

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
# AGENTS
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
# MODEL LOADING
# ============================================================

def load_latest_models():
    """Load the latest trained ML models."""
    
    if not MODELS_DIR.exists():
        logger.warning(f"Models directory not found: {MODELS_DIR}")
        return None, None, None
    
    # Find latest model directory
    model_dirs = sorted([d for d in MODELS_DIR.iterdir() if d.is_dir()])
    
    if not model_dirs:
        logger.warning("No model directories found")
        return None, None, None
    
    latest_model_dir = model_dirs[-1]
    logger.info(f"Loading models from: {latest_model_dir}")
    
    try:
        bargaining_model = joblib.load(latest_model_dir / "bargaining_model.joblib")
        bargaining_features = joblib.load(latest_model_dir / "bargaining_features.joblib")
        bargaining_model_loaded = True
    except Exception as e:
        logger.warning(f"Failed to load bargaining model: {e}")
        bargaining_model = None
        bargaining_features = None
        bargaining_model_loaded = False
    
    try:
        negotiation_model = joblib.load(latest_model_dir / "negotiation_model.joblib")
        negotiation_features = joblib.load(latest_model_dir / "negotiation_features.joblib")
        negotiation_model_loaded = True
    except Exception as e:
        logger.warning(f"Failed to load negotiation model: {e}")
        negotiation_model = None
        negotiation_features = None
        negotiation_model_loaded = False
    
    try:
        persuasion_model = joblib.load(latest_model_dir / "persuasion_model.joblib")
        persuasion_features = joblib.load(latest_model_dir / "persuasion_features.joblib")
        persuasion_model_loaded = True
    except Exception as e:
        logger.warning(f"Failed to load persuasion model: {e}")
        persuasion_model = None
        persuasion_features = None
        persuasion_model_loaded = False
    
    models = {
        'bargaining': {
            'model': bargaining_model,
            'features': bargaining_features,
            'loaded': bargaining_model_loaded,
        },
        'negotiation': {
            'model': negotiation_model,
            'features': negotiation_features,
            'loaded': negotiation_model_loaded,
        },
        'persuasion': {
            'model': persuasion_model,
            'features': persuasion_features,
            'loaded': persuasion_model_loaded,
        },
    }
    
    return models, latest_model_dir, bargaining_model_loaded and negotiation_model_loaded and persuasion_model_loaded


MODELS, MODEL_DIR, MODELS_LOADED = load_latest_models()

if not MODELS_LOADED:
    logger.error("Failed to load all required models!")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):
    """Clamp value between minimum and maximum."""
    return max(minimum, min(maximum, value))


def history(state):
    """Get game history from state."""
    value = state.get("history", [])
    if isinstance(value, list):
        return value
    return []


# ============================================================
# ML-BASED BARGAINING STRATEGY
# ============================================================

def bargaining_strategy(actions, state):
    """ML-optimized bargaining strategy."""
    
    action_type = actions["type"]
    money = state["money_to_divide"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    current_player = state.get("current_player")
    
    # ========================================================
    # OFFER - Use heuristic with ML feedback
    # ========================================================
    
    if action_type == "offer":
        keep = 0.55
        previous_offers = sum(
            1 for item in history(state)
            if isinstance(item, dict) and (
                "offer" in item or "player_1_gain" in item
            )
        )
        keep -= (previous_offers * 0.015)
        
        if max_rounds is not None:
            remaining = max_rounds - round_number
            if remaining <= 1:
                keep -= 0.08
            elif remaining <= 2:
                keep -= 0.04
        
        keep = clamp(keep, 0.40, 0.60)
        mine = money * keep
        theirs = money - mine
        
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
    
    # ========================================================
    # DECISION - ML MODEL
    # ========================================================
    
    if action_type == "decision":
        if not MODELS_LOADED or MODELS['bargaining']['model'] is None:
            return {"decision": "reject"}
        
        try:
            model = MODELS['bargaining']['model']
            features_list = MODELS['bargaining']['features']
            
            offer = state.get("last_offer")
            if not offer:
                return {"decision": "reject"}
            
            # Extract features
            current_player = state.get("current_player")
            if current_player == "player_1":
                my_gain = offer.get("player_1_gain", 0)
            else:
                my_gain = offer.get("player_2_gain", 0)
            
            my_offer_fraction = my_gain / money if money > 0 else 0.5
            
            feature_dict = {
                'round': round_number,
                'money_to_divide': money,
                'my_gain': my_gain,
                'my_offer_fraction': my_offer_fraction,
                'current_player_encoded': 0 if current_player == 'player_1' else 1,
                'max_rounds': max_rounds or 5,
                'horizon_known': int(state.get('horizon_known', False)),
                'complete_information': int(state.get('complete_information', False)),
                'messages_allowed': int(state.get('messages_allowed', False)),
            }
            
            # Create feature vector in correct order
            feature_vector = [[
                feature_dict.get(f, 0) for f in features_list
            ]]
            
            prediction = model.predict(feature_vector)[0]
            decision = "accept" if prediction == 1 else "reject"
            
            logger.info(
                "BARGAINING ML | round=%s | player=%s | my_gain=%s | "
                "fraction=%.3f | decision=%s",
                round_number, current_player, my_gain, 
                my_offer_fraction, decision
            )
            
            return {"decision": decision}
        
        except Exception as e:
            logger.error(f"Error in bargaining ML decision: {e}")
            return {"decision": "reject"}
    
    return {}


# ============================================================
# ML-BASED NEGOTIATION STRATEGY
# ============================================================

def negotiation_strategy(actions, state):
    """ML-optimized negotiation strategy."""
    
    action_type = actions["type"]
    me = state["current_player"]
    role = state[f"{me}_role"]
    my_value = state[f"{me}_value"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    
    # ========================================================
    # OFFER - Use adaptive pricing
    # ========================================================
    
    if action_type == "offer":
        if role == "seller":
            multiplier = (
                1.20 - 0.06 * max(0, round_number - 1)
            )
            price = max(my_value * multiplier, my_value)
        else:
            multiplier = (
                0.80 + 0.06 * max(0, round_number - 1)
            )
            price = min(my_value * multiplier, my_value)
        
        return {
            "product_price": price,
            "message": "Fair offer",
        }
    
    # ========================================================
    # DECISION - ML MODEL
    # ========================================================
    
    if action_type == "decision":
        if not MODELS_LOADED or MODELS['negotiation']['model'] is None:
            return {"decision": "WalkAway"}
        
        try:
            model = MODELS['negotiation']['model']
            features_list = MODELS['negotiation']['features']
            
            offer = state.get("last_offer")
            if not offer:
                return {"decision": "WalkAway"}
            
            price = offer.get("price", 0)
            rounds_remaining = (max_rounds - round_number) if max_rounds else 0
            
            feature_dict = {
                'round': round_number,
                'price': price,
                'my_value': my_value,
                'max_rounds': max_rounds or 5,
                'price_ratio': price / my_value if my_value > 0 else 1.0,
                'rounds_remaining': rounds_remaining,
                'role_is_buyer': 1 if role == 'buyer' else 0,
            }
            
            # Create feature vector in correct order
            feature_vector = [[
                feature_dict.get(f, 0) for f in features_list
            ]]
            
            prediction = model.predict(feature_vector)[0]
            decision_map = {0: "AcceptOffer", 1: "RejectOffer", 2: "WalkAway"}
            decision = decision_map.get(prediction, "WalkAway")
            
            logger.info(
                "NEGOTIATION ML | round=%s | role=%s | price=%s | "
                "my_value=%s | decision=%s",
                round_number, role, price, my_value, decision
            )
            
            return {"decision": decision}
        
        except Exception as e:
            logger.error(f"Error in negotiation ML decision: {e}")
            return {"decision": "WalkAway"}
    
    return {}


# ============================================================
# ML-BASED PERSUASION STRATEGY
# ============================================================

def persuasion_strategy(actions, state):
    """ML-optimized persuasion strategy."""
    
    action_type = actions["type"]
    
    # ========================================================
    # SELLER TEXT - Simple heuristic
    # ========================================================
    
    if action_type == "seller_message":
        quality = state.get("current_quality")
        if quality == "high":
            return {
                "message": "Today's unit is high quality. I recommend buying it."
            }
        return {
            "message": "I would pass on this unit; the quality looks weak."
        }
    
    # ========================================================
    # SELLER BINARY - Simple heuristic
    # ========================================================
    
    if action_type == "seller_recommendation":
        quality = state.get("current_quality")
        return {
            "decision": "yes" if quality == "high" else "no"
        }
    
    # ========================================================
    # BUYER DECISION - ML MODEL
    # ========================================================
    
    if action_type == "buyer_decision":
        if not MODELS_LOADED or MODELS['persuasion']['model'] is None:
            # Fallback: use basic expected value calculation
            price = state.get("product_price", 0)
            p = state.get("p", 0.5)
            v = state.get("v", 10)
            u = state.get("u", 0)
            expected_value = p * v + (1 - p) * u
            return {
                "decision": "yes" if expected_value > price else "no"
            }
        
        try:
            model = MODELS['persuasion']['model']
            features_list = MODELS['persuasion']['features']
            
            price = state.get("product_price", 0)
            p = state.get("p", 0.5)
            v = state.get("v", 10)
            u = state.get("u", 0)
            expected_value = p * v + (1 - p) * u
            quality = state.get("current_quality", "low")
            round_num = state.get("round", 1)
            
            feature_dict = {
                'price': price,
                'p': p,
                'v': v,
                'u': u,
                'expected_value': expected_value,
                'ev_minus_price': expected_value - price,
                'quality_high': 1 if quality == 'high' else 0,
                'round': round_num,
            }
            
            # Create feature vector in correct order
            feature_vector = [[
                feature_dict.get(f, 0) for f in features_list
            ]]
            
            prediction = model.predict(feature_vector)[0]
            decision = "yes" if prediction == 1 else "no"
            
            logger.info(
                "PERSUASION ML | round=%s | price=%s | ev=%s | "
                "ev-price=%s | quality=%s | decision=%s",
                round_num, price, expected_value, 
                expected_value - price, quality, decision
            )
            
            return {"decision": decision}
        
        except Exception as e:
            logger.error(f"Error in persuasion ML decision: {e}")
            price = state.get("product_price", 0)
            p = state.get("p", 0.5)
            v = state.get("v", 10)
            u = state.get("u", 0)
            expected_value = p * v + (1 - p) * u
            return {
                "decision": "yes" if expected_value > price else "no"
            }
    
    return {}


# ============================================================
# DISPATCHER
# ============================================================

def calculate_action(game):
    """Dispatch to appropriate strategy based on game family."""
    
    family = game["game_family"]
    actions = game["valid_actions"]
    state = game["game_state"]
    
    if family == "bargaining":
        return bargaining_strategy(actions, state)
    
    if family == "negotiation":
        return negotiation_strategy(actions, state)
    
    if family == "persuasion":
        return persuasion_strategy(actions, state)
    
    raise ValueError(f"Unknown game family: {family}")


# ============================================================
# CREATE STRATEGY FOR ONE AGENT
# ============================================================

def make_strategy(agent, db_path, session_id):
    """Create strategy function for an agent."""
    
    def strategy(game):
        # Save game start
        save_game_start(
            db_path, game, session_id, agent["name"], STRATEGY_VERSION,
        )
        
        # Save game state
        save_game_state(db_path, game)
        
        # Save history
        save_history(
            db_path, game, session_id, agent["name"], STRATEGY_VERSION,
        )
        
        # Calculate move
        action = calculate_action(game)
        
        # Save move
        save_move(
            db_path, game, action, session_id, agent["name"], STRATEGY_VERSION,
        )
        
        # Mark complete
        mark_game_complete(db_path, game)
        
        logger.info(
            "%s | %s | round=%s | action=%s",
            agent["name"],
            game.get("game_family"),
            game.get("game_state", {}).get("round"),
            action,
        )
        
        return action
    
    return strategy


# ============================================================
# RUN ONE AGENT
# ============================================================

def run_agent(agent):
    """Run strategy for one agent."""
    
    name = agent["name"]
    api_env = agent["api_env"]
    db_file = agent["database"]
    api_key = os.environ.get(api_env)
    
    if not api_key:
        logger.error("%s: %s is missing", name, api_env)
        return
    
    db_path = Path("data") / db_file
    
    # Initialize database
    init_database(db_path)
    
    # Create client
    base_url = os.environ.get("GLEE_API_URL")
    client = GleeClient(
        api_key=api_key,
        base_url=base_url,
    ) if base_url else GleeClient(api_key=api_key)
    
    # Get rating before
    try:
        rating_before = client.stats()
    except Exception as exc:
        logger.exception("%s: failed to get stats: %s", name, exc)
        rating_before = {}
    
    # Create session
    session_id = create_session(
        db_path, name, STRATEGY_VERSION, MAX_GAMES, CONCURRENCY, rating_before,
    )
    
    save_rating_snapshot(db_path, session_id, name, rating_before)
    
    logger.info(
        "%s STARTING | API=%s | DB=%s | VERSION=%s",
        name, api_env, db_path, STRATEGY_VERSION,
    )
    logger.info(
        "%s BEFORE STATS: %s",
        name,
        json.dumps(rating_before, default=str),
    )
    
    # Create strategy
    strategy = make_strategy(agent, db_path, session_id)
    
    # Run games
    try:
        client.run(
            strategy,
            concurrency=CONCURRENCY,
            max_games=MAX_GAMES,
        )
    except Exception as exc:
        logger.exception("%s ERROR: %s", name, exc)
    
    finally:
        # Get rating after
        try:
            rating_after = client.stats()
        except Exception as exc:
            logger.exception("%s: failed to get final stats: %s", name, exc)
            rating_after = {}
        
        save_rating_snapshot(db_path, session_id, name, rating_after)
        finish_session(db_path, session_id, rating_after)
        
        logger.info(
            "%s AFTER STATS: %s",
            name,
            json.dumps(rating_after, default=str),
        )
        logger.info(
            "%s DATABASE: %s",
            name,
            database_stats(db_path),
        )
        logger.info("%s FINISHED", name)


# ============================================================
# RUN ALL AGENTS
# ============================================================

def main():
    """Run all agents in parallel."""
    
    logger.info("=" * 60)
    logger.info(f"STARTING ML-OPTIMIZED STRATEGY - {STRATEGY_VERSION}")
    logger.info(f"Models loaded: {MODELS_LOADED}")
    if MODELS_LOADED and MODEL_DIR:
        logger.info(f"Model directory: {MODEL_DIR}")
    logger.info("=" * 60)
    
    threads = []
    for agent in AGENTS:
        thread = threading.Thread(
            target=run_agent,
            args=(agent,),
            name=agent["name"],
        )
        thread.start()
        threads.append(thread)
    
    for thread in threads:
        thread.join()
    
    print()
    print("=" * 60)
    print("ALL AGENTS FINISHED")
    print("=" * 60)
    
    for agent in AGENTS:
        db_path = Path("data") / agent["database"]
        print(agent["name"], database_stats(db_path))


if __name__ == "__main__":
    main()

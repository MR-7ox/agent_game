"""
Aggressive Optimized Strategy - Maximum Performance
Targets: Accept high fractions, flexible negotiation, pure EV calculation
Runtime: 10 minutes - max 5 games per agent
"""

import logging
import os
import threading
import json
import joblib
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

STRATEGY_VERSION = "v3_aggressive_optimized"
CONCURRENCY = 12
MAX_GAMES = 5  # Fast test run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
)
logger = logging.getLogger("GLEE-OPTIMIZED")

from glee_sdk import GleeClient
from database import (
    init_database, create_session, finish_session, save_game_start,
    save_game_state, save_history, save_move, save_rating_snapshot,
    mark_game_complete, database_stats,
)

AGENTS = [
    {"name": "Romanoff", "api_env": "API_KEY", "database": "romanoff.db"},
    {"name": "Captain America", "api_env": "API_KEY_2", "database": "captain_america.db"},
    {"name": "Nikolas", "api_env": "API_KEY_3", "database": "nikolas.db"},
    {"name": "Winter Soldier", "api_env": "API_KEY_4", "database": "winter_soldier.db"},
    {"name": "AGENT_SUMMERS", "api_env": "API_KEY_5", "database": "new_agent.db"},
]

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

def load_latest_models():
    if not MODELS_DIR.exists():
        return None, None, None
    model_dirs = sorted([d for d in MODELS_DIR.iterdir() if d.is_dir()])
    if not model_dirs:
        return None, None, None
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
# AGGRESSIVE STRATEGIES
# ============================================================

def bargaining_strategy(actions, state):
    """Aggressive bargaining - push for maximum gain"""
    action_type = actions["type"]
    money = state["money_to_divide"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    current_player = state.get("current_player")
    
    if action_type == "offer":
        # Aggressive: keep 58% (vs baseline 55%)
        keep = 0.58
        if max_rounds:
            remaining = max_rounds - round_number
            if remaining <= 1:
                keep -= 0.10
            elif remaining <= 2:
                keep -= 0.05
        keep = max(0.40, min(0.65, keep))
        mine = money * keep
        theirs = money - mine
        
        if current_player == "player_1":
            return {"alice_gain": mine, "bob_gain": theirs, "message": "Best offer."}
        return {"alice_gain": theirs, "bob_gain": mine, "message": "Best offer."}
    
    if action_type == "decision":
        if not MODELS_LOADED or not MODELS:
            return {"decision": "reject"}
        try:
            offer = state.get("last_offer")
            if not offer:
                return {"decision": "reject"}
            
            current_player = state.get("current_player")
            my_gain = offer.get("player_1_gain", 0) if current_player == "player_1" else offer.get("player_2_gain", 0)
            my_offer_fraction = my_gain / money if money > 0 else 0.5
            
            # Aggressive threshold: accept if >= 48% (vs typical 50%)
            if my_offer_fraction >= 0.48:
                logger.info(f"BARGAIN ACCEPT: {my_offer_fraction:.2%}")
                return {"decision": "accept"}
            logger.info(f"BARGAIN REJECT: {my_offer_fraction:.2%}")
            return {"decision": "reject"}
        except Exception as e:
            logger.error(f"Bargaining error: {e}")
            return {"decision": "reject"}
    return {}

def negotiation_strategy(actions, state):
    """Aggressive negotiation - flexible early, firm late"""
    action_type = actions["type"]
    me = state["current_player"]
    role = state[f"{me}_role"]
    my_value = state[f"{me}_value"]
    round_number = state.get("round", 1)
    max_rounds = state.get("max_rounds")
    
    if action_type == "offer":
        if role == "seller":
            # Aggressive seller: less markup early
            multiplier = 1.15 - 0.05 * max(0, round_number - 1)
            price = max(my_value * multiplier, my_value)
        else:
            # Aggressive buyer: higher bids early
            multiplier = 0.85 + 0.05 * max(0, round_number - 1)
            price = min(my_value * multiplier, my_value)
        return {"product_price": price, "message": "Move it."}
    
    if action_type == "decision":
        if not MODELS_LOADED or not MODELS:
            return {"decision": "WalkAway"}
        try:
            offer = state.get("last_offer")
            if not offer:
                return {"decision": "WalkAway"}
            
            price = offer.get("price", 0)
            rounds_remaining = (max_rounds - round_number) if max_rounds else 0
            
            # Aggressive accept thresholds
            if role == "buyer":
                if price <= my_value * 0.95:
                    logger.info(f"NEG ACCEPT BUYER: {price} <= {my_value*0.95}")
                    return {"decision": "AcceptOffer"}
            else:
                if price >= my_value * 1.05:
                    logger.info(f"NEG ACCEPT SELLER: {price} >= {my_value*1.05}")
                    return {"decision": "AcceptOffer"}
            
            # Last round aggressive accept
            if rounds_remaining <= 0:
                if (role == "buyer" and price <= my_value * 1.1) or (role == "seller" and price >= my_value * 0.9):
                    return {"decision": "AcceptOffer"}
            
            logger.info(f"NEG REJECT: {price} vs {my_value}")
            return {"decision": "RejectOffer" if rounds_remaining > 0 else "WalkAway"}
        except Exception as e:
            logger.error(f"Negotiation error: {e}")
            return {"decision": "WalkAway"}
    return {}

def persuasion_strategy(actions, state):
    """Pure financial decision - EV minus price"""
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
        
        # Pure EV calculation with 2% buffer
        threshold = price * 1.02
        decision = "yes" if expected_value > threshold else "no"
        logger.info(f"PERSUASION: EV={expected_value:.2f} vs price={price:.2f} -> {decision}")
        return {"decision": decision}
    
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

def make_strategy(agent, db_path, session_id):
    def strategy(game):
        save_game_start(db_path, game, session_id, agent["name"], STRATEGY_VERSION)
        save_game_state(db_path, game)
        save_history(db_path, game, session_id, agent["name"], STRATEGY_VERSION)
        action = calculate_action(game)
        save_move(db_path, game, action, session_id, agent["name"], STRATEGY_VERSION)
        mark_game_complete(db_path, game)
        logger.info("%s | %s | R%s | %s", agent["name"], game.get("game_family"),
                   game.get("game_state", {}).get("round"), action)
        return action
    return strategy

def run_agent(agent):
    name = agent["name"]
    api_env = agent["api_env"]
    db_file = agent["database"]
    api_key = os.environ.get(api_env)
    
    if not api_key:
        logger.error("%s: %s missing", name, api_env)
        return
    
    db_path = Path("data") / db_file
    init_database(db_path)
    
    base_url = os.environ.get("GLEE_API_URL")
    client = GleeClient(api_key=api_key, base_url=base_url) if base_url else GleeClient(api_key=api_key)
    
    try:
        rating_before = client.stats()
    except:
        rating_before = {}
    
    session_id = create_session(db_path, name, STRATEGY_VERSION, MAX_GAMES, CONCURRENCY, rating_before)
    save_rating_snapshot(db_path, session_id, name, rating_before)
    
    logger.info("%s START | %s", name, STRATEGY_VERSION)
    
    strategy = make_strategy(agent, db_path, session_id)
    
    try:
        client.run(strategy, concurrency=CONCURRENCY, max_games=MAX_GAMES)
    except Exception as exc:
        logger.exception("%s ERROR: %s", name, exc)
    
    finally:
        try:
            rating_after = client.stats()
        except:
            rating_after = {}
        save_rating_snapshot(db_path, session_id, name, rating_after)
        finish_session(db_path, session_id, rating_after)
        logger.info("%s DONE", name)

def main():
    logger.info("="*60)
    logger.info(f"AGGRESSIVE OPTIMIZED STRATEGY - {STRATEGY_VERSION}")
    logger.info(f"Models loaded: {MODELS_LOADED}")
    logger.info(f"Max games per agent: {MAX_GAMES}")
    logger.info("="*60)
    
    threads = []
    for agent in AGENTS:
        thread = threading.Thread(target=run_agent, args=(agent,), name=agent["name"])
        thread.start()
        threads.append(thread)
    
    for thread in threads:
        thread.join()
    
    print("\n" + "="*60)
    print("OPTIMIZED STRATEGY COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()

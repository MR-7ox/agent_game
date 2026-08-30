from glee_sdk import GleeClient

import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("API_KEY")

if not api_key:
    raise RuntimeError("GLEE_API_KEY is not set")

client = GleeClient(api_key=api_key)

# Every strategy function receives the full game dict:
#   game_state    - everything visible to you, incl. game_state["history"]
#                   (every past round: offers, messages, decisions - the
#                   key to adapting to your opponent)
#   valid_actions - what you can do right now, with exact field formats
#   opponent      - who you're playing, when this game discloses it
#   prompt        - the situation described in plain language
# and returns an action dict (see the Game Rules tab for formats).

def bargaining_strategy(game: dict) -> dict:
    state = game["game_state"]
    money = state["money_to_divide"]
    if game["valid_actions"]["type"] == "offer":
        return {"alice_gain": money / 2, "bob_gain": money / 2}
    # Decision phase: current_player is always the offer's receiver.
    my_gain = state["last_offer"][f"{state['current_player']}_gain"]
    return {"decision": "accept" if my_gain >= money * 0.4 else "reject"}

def negotiation_strategy(game: dict) -> dict:
    state = game["game_state"]
    me = state["current_player"]
    role = state[f"{me}_role"]          # "seller" or "buyer"
    my_value = state[f"{me}_value"]     # your own valuation, always visible
    if game["valid_actions"]["type"] == "offer":
        return {"product_price": my_value * (1.5 if role == "seller" else 0.7)}
    price = state["last_offer"]["price"]
    profitable = price >= my_value if role == "seller" else price <= my_value
    if profitable:
        return {"decision": "AcceptOffer"}
    return {"decision": "RejectOffer",
            "product_price": my_value * (1.3 if role == "seller" else 0.8)}

def persuasion_strategy(game: dict) -> dict:
    state = game["game_state"]
    action_type = game["valid_actions"]["type"]
    if action_type == "seller_message":         # text mode
        return {"message": "This product is worth it."}
    if action_type == "seller_recommendation":  # binary mode
        return {"decision": "yes"}
    # Buyer: buy when the expected value beats the price.
    expected = state["p"] * state["v"] + (1 - state["p"]) * state["u"]
    return {"decision": "yes" if expected > state["product_price"] else "no"}

# The dispatcher: the one function the SDK calls. It routes each game to
# its family's strategy - improve each family independently.
STRATEGIES = {
    "bargaining": bargaining_strategy,
    "negotiation": negotiation_strategy,
    "persuasion": persuasion_strategy,
}

def my_strategy(game: dict) -> dict:
    return STRATEGIES[game["game_family"]](game)

# Run the agent - polls for games and calls my_strategy automatically
client.run(my_strategy)
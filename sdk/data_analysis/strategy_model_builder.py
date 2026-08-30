"""
Strategy Model Builder
Analyzes game data and creates ML models for each game family.
Supports versioning for testing different strategies.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import logging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json
from datetime import datetime

# ============================================================
# SETUP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("StrategyBuilder")

DATA_DIR = Path(__file__).resolve().parent / "pandas_data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATA LOADING
# ============================================================

def load_game_data():
    """Load all game data from parquet files."""
    
    games_df = pd.read_parquet(DATA_DIR / "games.parquet")
    moves_df = pd.read_parquet(DATA_DIR / "moves.parquet")
    rounds_df = pd.read_parquet(DATA_DIR / "rounds.parquet")
    
    # Parse JSON columns
    moves_df['state'] = moves_df['state_json'].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    moves_df['action'] = moves_df['action_json'].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    
    logger.info(f"Loaded games: {len(games_df)} rows")
    logger.info(f"Loaded moves: {len(moves_df)} rows")
    logger.info(f"Loaded rounds: {len(rounds_df)} rows")
    
    return games_df, moves_df, rounds_df


# ============================================================
# BARGAINING STRATEGY MODEL
# ============================================================

def build_bargaining_model():
    """Build ML model for bargaining game decisions (accept/reject)."""
    
    logger.info("=" * 60)
    logger.info("BUILDING BARGAINING MODEL")
    logger.info("=" * 60)
    
    games_df, moves_df, rounds_df = load_game_data()
    
    # Filter bargaining moves with decision phase
    bargaining_moves = moves_df[
        (moves_df['family'] == 'bargaining') &
        (moves_df['phase'] == 'decision')
    ].copy()
    
    logger.info(f"Bargaining decision moves: {len(bargaining_moves)}")
    
    if len(bargaining_moves) == 0:
        logger.warning("No bargaining decision moves found")
        return None, None
    
    # Extract features
    features = []
    targets = []
    
    for idx, row in bargaining_moves.iterrows():
        try:
            game_state = row['state']
            action = row['action']
            
            # Extract decision
            decision = action.get('decision', 'reject')
            if decision not in ['accept', 'reject']:
                continue
            
            # Extract features
            money = game_state.get('money_to_divide', 0)
            last_offer = game_state.get('last_offer', {})
            
            if not last_offer:
                continue
            
            current_player = game_state.get('current_player', 'player_1')
            
            if current_player == 'player_1':
                my_gain = last_offer.get('player_1_gain', 0)
            else:
                my_gain = last_offer.get('player_2_gain', 0)
            
            my_offer_fraction = my_gain / money if money > 0 else 0.5
            
            feature_dict = {
                'round': game_state.get('round', 1),
                'money_to_divide': money,
                'my_gain': my_gain,
                'my_offer_fraction': my_offer_fraction,
                'current_player': current_player,
                'max_rounds': game_state.get('max_rounds', 5),
                'horizon_known': int(game_state.get('horizon_known', False)),
                'complete_information': int(game_state.get('complete_information', False)),
                'messages_allowed': int(game_state.get('messages_allowed', False)),
            }
            
            features.append(feature_dict)
            targets.append(1 if decision == 'accept' else 0)
        
        except Exception as e:
            logger.debug(f"Error processing row {idx}: {e}")
            continue
    
    if len(features) == 0:
        logger.warning("No valid features extracted")
        return None, None
    
    feature_df = pd.DataFrame(features)
    feature_df['target'] = targets
    
    logger.info(f"Total training samples: {len(feature_df)}")
    logger.info(f"Accepts: {sum(targets)} | Rejects: {len(targets) - sum(targets)}")
    logger.info(f"Features: {feature_df.columns.tolist()}")
    
    # Prepare training data
    X = feature_df.drop('target', axis=1)
    y = feature_df['target']
    
    # Encode categorical features
    le_player = LabelEncoder()
    X['current_player_encoded'] = le_player.fit_transform(X['current_player'])
    X = X.drop('current_player', axis=1)
    
    # Fill any NaN values
    X = X.fillna(0)
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"\nModel Accuracy: {accuracy:.3f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nTop Features:\n{feature_importance.head(10)}")
    
    return model, X.columns.tolist()


# ============================================================
# NEGOTIATION STRATEGY MODEL
# ============================================================

def build_negotiation_model():
    """Build ML model for negotiation game decisions (Accept/Reject/WalkAway)."""
    
    logger.info("=" * 60)
    logger.info("BUILDING NEGOTIATION MODEL")
    logger.info("=" * 60)
    
    games_df, moves_df, rounds_df = load_game_data()
    
    # Filter negotiation moves with decision phase
    negotiation_moves = moves_df[
        (moves_df['family'] == 'negotiation') &
        (moves_df['phase'] == 'decision')
    ].copy()
    
    logger.info(f"Negotiation decision moves: {len(negotiation_moves)}")
    
    if len(negotiation_moves) == 0:
        logger.warning("No negotiation decision moves found")
        return None, None
    
    # Extract features
    features = []
    targets = []
    
    decision_map = {
        'AcceptOffer': 0,
        'RejectOffer': 1,
        'WalkAway': 2,
    }
    
    for idx, row in negotiation_moves.iterrows():
        try:
            game_state = row['state']
            action = row['action']
            
            decision = action.get('decision', 'WalkAway')
            if decision not in decision_map:
                continue
            
            # Extract features
            round_num = game_state.get('round', 1)
            max_rounds = game_state.get('max_rounds', 5)
            last_offer = game_state.get('last_offer', {})
            
            price = last_offer.get('price', 0)
            current_player = game_state.get('current_player', 'player_1')
            
            # Determine my value based on role
            role = game_state.get(f'{current_player}_role', 'buyer')
            my_value = game_state.get(f'{current_player}_value', 0)
            
            if my_value is None or my_value == 0:
                continue
            
            feature_dict = {
                'round': round_num,
                'price': price,
                'my_value': my_value,
                'max_rounds': max_rounds,
                'price_ratio': price / my_value if my_value > 0 else 1.0,
                'rounds_remaining': max_rounds - round_num,
                'role_is_buyer': 1 if role == 'buyer' else 0,
            }
            
            features.append(feature_dict)
            targets.append(decision_map[decision])
        
        except Exception as e:
            logger.debug(f"Error processing row {idx}: {e}")
            continue
    
    if len(features) == 0:
        logger.warning("No valid features extracted")
        return None, None
    
    feature_df = pd.DataFrame(features)
    feature_df['target'] = targets
    
    logger.info(f"Total training samples: {len(feature_df)}")
    logger.info(f"Decision distribution:\n{pd.Series(targets).value_counts()}")
    logger.info(f"Features: {feature_df.columns.tolist()}")
    
    # Prepare training data
    X = feature_df.drop('target', axis=1)
    y = feature_df['target']
    
    # Fill any NaN values
    X = X.fillna(0)
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"\nModel Accuracy: {accuracy:.3f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nTop Features:\n{feature_importance.head(10)}")
    
    return model, X.columns.tolist()


# ============================================================
# PERSUASION STRATEGY MODEL
# ============================================================

def build_persuasion_model():
    """Build ML model for persuasion game (buyer decision: yes/no)."""
    
    logger.info("=" * 60)
    logger.info("BUILDING PERSUASION MODEL")
    logger.info("=" * 60)
    
    games_df, moves_df, rounds_df = load_game_data()
    
    # Filter persuasion moves with buyer_decision phase
    persuasion_moves = moves_df[
        (moves_df['family'] == 'persuasion') &
        (moves_df['phase'] == 'buyer_decision')
    ].copy()
    
    logger.info(f"Persuasion buyer_decision moves: {len(persuasion_moves)}")
    
    if len(persuasion_moves) == 0:
        logger.warning("No persuasion buyer_decision moves found")
        return None, None
    
    # Extract features
    features = []
    targets = []
    
    for idx, row in persuasion_moves.iterrows():
        try:
            game_state = row['state']
            action = row['action']
            
            decision = action.get('decision', 'no')
            price = game_state.get('product_price', 0)
            p = game_state.get('p', 0.5)
            v = game_state.get('v', 10)
            u = game_state.get('u', 0)
            
            expected_value = p * v + (1 - p) * u
            quality = game_state.get('current_quality', 'low')
            
            feature_dict = {
                'price': price,
                'p': p,
                'v': v,
                'u': u,
                'expected_value': expected_value,
                'ev_minus_price': expected_value - price,
                'quality_high': 1 if quality == 'high' else 0,
                'round': game_state.get('round', 1),
            }
            
            features.append(feature_dict)
            targets.append(1 if decision == 'yes' else 0)
        
        except Exception as e:
            logger.debug(f"Error processing row {idx}: {e}")
            continue
    
    if len(features) == 0:
        logger.warning("No valid features extracted")
        return None, None
    
    feature_df = pd.DataFrame(features)
    feature_df['target'] = targets
    
    logger.info(f"Total training samples: {len(feature_df)}")
    logger.info(f"Yes: {sum(targets)} | No: {len(targets) - sum(targets)}")
    logger.info(f"Features: {feature_df.columns.tolist()}")
    
    # Prepare training data
    X = feature_df.drop('target', axis=1)
    y = feature_df['target']
    
    # Fill any NaN values
    X = X.fillna(0)
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"\nModel Accuracy: {accuracy:.3f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nTop Features:\n{feature_importance.head(10)}")
    
    return model, X.columns.tolist()


# ============================================================
# SAVE MODELS
# ============================================================

def save_models(version="v1"):
    """Build and save all models."""
    
    logger.info(f"\n{'='*60}")
    logger.info(f"BUILDING STRATEGY MODELS - VERSION {version}")
    logger.info(f"{'='*60}\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version_dir = OUTPUT_DIR / f"{version}_{timestamp}"
    version_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Bargaining
    bargaining_model, bargaining_features = build_bargaining_model()
    if bargaining_model:
        joblib.dump(
            bargaining_model,
            version_dir / "bargaining_model.joblib"
        )
        joblib.dump(
            bargaining_features,
            version_dir / "bargaining_features.joblib"
        )
        results['bargaining'] = {
            'status': 'success',
            'model_path': str(version_dir / "bargaining_model.joblib"),
            'features_path': str(version_dir / "bargaining_features.joblib"),
        }
        logger.info(f"✓ Saved bargaining model to {version_dir}")
    else:
        results['bargaining'] = {'status': 'failed'}
    
    # Negotiation
    negotiation_model, negotiation_features = build_negotiation_model()
    if negotiation_model:
        joblib.dump(
            negotiation_model,
            version_dir / "negotiation_model.joblib"
        )
        joblib.dump(
            negotiation_features,
            version_dir / "negotiation_features.joblib"
        )
        results['negotiation'] = {
            'status': 'success',
            'model_path': str(version_dir / "negotiation_model.joblib"),
            'features_path': str(version_dir / "negotiation_features.joblib"),
        }
        logger.info(f"✓ Saved negotiation model to {version_dir}")
    else:
        results['negotiation'] = {'status': 'failed'}
    
    # Persuasion
    persuasion_model, persuasion_features = build_persuasion_model()
    if persuasion_model:
        joblib.dump(
            persuasion_model,
            version_dir / "persuasion_model.joblib"
        )
        joblib.dump(
            persuasion_features,
            version_dir / "persuasion_features.joblib"
        )
        results['persuasion'] = {
            'status': 'success',
            'model_path': str(version_dir / "persuasion_model.joblib"),
            'features_path': str(version_dir / "persuasion_features.joblib"),
        }
        logger.info(f"✓ Saved persuasion model to {version_dir}")
    else:
        results['persuasion'] = {'status': 'failed'}
    
    # Save metadata
    metadata = {
        'version': version,
        'timestamp': timestamp,
        'models_dir': str(version_dir),
        'results': results,
    }
    
    with open(version_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"\n✓ All models saved to: {version_dir}")
    
    return version_dir, metadata


if __name__ == "__main__":
    save_models(version="v1_data_driven")

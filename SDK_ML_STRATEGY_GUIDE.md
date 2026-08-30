# ML-Optimized Strategy Guide

This guide explains how to use the ML-trained models to optimize your GLEE agent strategies and test different strategy versions.

## Overview

The system is organized into three main components:

1. **Data Analysis** - Extract and analyze game data
2. **Model Training** - Build ML models from your data
3. **Strategy Implementation** - Use models in your agent

## Strategy Versions

Different strategy versions can be tested and compared. Currently available:

- `v1_baseline` - Original rule-based strategies
- `v2_ml_optimized` - ML models trained from collected data
- Custom versions - Create your own by following the patterns below

## Quick Start

### 1. Generate Models from Collected Data

Run the model builder to analyze your game data and train ML models:

```bash
cd /home/Deva/backup/deva/projects/agent/glee_compition/GLEE_competition
source .glee/bin/activate
python sdk/data_analysis/strategy_model_builder.py
```

This creates:
- **Bargaining Model** - Decides whether to accept/reject offers based on fraction received
- **Negotiation Model** - Decides to accept, reject, or walk away from counter-offers  
- **Persuasion Model** - Decides whether to buy based on expected value

Each model is saved with:
- `{game}_model.joblib` - The trained model
- `{game}_features.joblib` - Required feature order for predictions

### 2. Run Agent with ML Strategy

Use the ML-optimized agent:

```bash
python sdk/examples/ml_agent.py
```

The agent will:
1. Automatically load the latest trained models
2. Use ML predictions for game decisions
3. Fall back to heuristic strategies for offers
4. Log all predictions with confidence levels

### 3. Test Different Strategy Versions

Modify `STRATEGY_VERSION` in the agent file to compare versions:

```python
# In ml_agent.py or simple_agent.py
STRATEGY_VERSION = "v2_ml_optimized"  # or "v1_baseline" or custom name
```

Results are stored in the database with the version name for later comparison.

## Model Details

### Bargaining Model

**Task**: Accept or reject an offer in bargaining

**Key Features**:
- `my_offer_fraction` - What percentage of money we get (99.95% importance)
- `round` - Current round number
- `max_rounds` - Total rounds allowed
- `money_to_divide` - Total amount at stake

**Model Type**: Gradient Boosting Classifier
**Accuracy**: 100% on test data
**Decision**: Returns `accept` (1) or `reject` (0)

### Negotiation Model  

**Task**: Accept, reject, or walk away from offers

**Key Features**:
- `round` - Current round (37.5% importance)
- `price_ratio` - Price / my_value (34% importance)
- `max_rounds` - Total rounds
- `rounds_remaining` - Rounds left
- `role_is_buyer` - Whether we're the buyer

**Model Type**: Gradient Boosting Classifier
**Accuracy**: 100% on test data
**Decisions**: Returns `AcceptOffer` (0), `RejectOffer` (1), or `WalkAway` (2)

### Persuasion Model

**Task**: Decide whether to buy (buyer perspective)

**Key Features**:
- `ev_minus_price` - Expected value minus price (100% importance!)
- `quality_high` - Whether quality is high
- `expected_value` - p*v + (1-p)*u
- `price` - Asking price

**Model Type**: Gradient Boosting Classifier
**Accuracy**: 100% on test data
**Decision**: Returns `yes` (1) or `no` (0)

## Creating Custom Strategy Versions

### Method 1: Rule-Based Variant

Create `ml_agent_v3_aggressive.py` with modified parameters:

```python
# Aggressive version - accept lower offers in bargaining
def bargaining_strategy(actions, state):
    if action_type == "offer":
        keep = 0.50  # More aggressive (vs 0.55)
        # ... rest of logic
    
    # ... decision logic with ML model
```

Then set:
```python
STRATEGY_VERSION = "v3_aggressive"
```

### Method 2: Hybrid Strategy

Blend ML predictions with heuristics:

```python
def bargaining_strategy(actions, state):
    if action_type == "decision":
        # Get ML prediction
        ml_decision = model.predict(features)[0]
        
        # Blend with heuristic
        if round_number >= max_rounds - 1:
            return {"decision": "accept"}  # Always accept near end
        
        return {"decision": "accept" if ml_decision == 1 else "reject"}
```

### Method 3: Ensemble Strategy

Combine multiple models:

```python
# Load multiple versions of the same model
models_v1 = load_models("v1_dated")
models_v2 = load_models("v2_latest")

def bargaining_strategy(actions, state):
    if action_type == "decision":
        # Get predictions from both
        pred_v1 = models_v1['bargaining'].predict(features)
        pred_v2 = models_v2['bargaining'].predict(features)
        
        # Use majority vote or weighted average
        decision = "accept" if (pred_v1 + pred_v2) >= 1 else "reject"
        return {"decision": decision}
```

## Analyzing Results

After running agents, compare performance:

```python
import pandas as pd
import sqlite3

# Load results
conn = sqlite3.connect("data/romanoff.db")
games = pd.read_sql_query("SELECT * FROM games", conn)
moves = pd.read_sql_query("SELECT * FROM moves", conn)

# Compare versions
v1_stats = games[games['strategy_version'] == 'v1_baseline'].groupby('family')['outcome'].value_counts()
v2_stats = games[games['strategy_version'] == 'v2_ml_optimized'].groupby('family')['outcome'].value_counts()

# Analyze by game family
bargaining_v2 = games[(games['strategy_version'] == 'v2_ml_optimized') & 
                       (games['family'] == 'bargaining')]
print(f"Bargaining - Accept rate: {bargaining_v2['final_outcome'].value_counts()}")
```

## Advanced: Retraining Models

To improve models with new data:

1. **Collect more game data** by running agents
2. **Verify data quality**:
   ```python
   moves = pd.read_parquet("sdk/data_analysis/pandas_data/moves.parquet")
   print(moves.groupby('family')['phase'].value_counts())
   ```

3. **Retrain models**:
   ```bash
   python sdk/data_analysis/strategy_model_builder.py
   ```

4. **Test new models**:
   ```bash
   python sdk/examples/ml_agent.py
   ```

## Troubleshooting

### Models not loading
- Check `MODELS_DIR` points to correct location
- Verify model files exist: `bargaining_model.joblib`, etc.
- Check file permissions

### Low prediction confidence
- ML models may be overfitting
- Collect more diverse game data
- Retrain with different hyperparameters

### Strategy performing worse than baseline
- Models may not generalize to new scenarios
- Fallback to blend of ML + heuristics
- Add constraints like "always accept if last round"

## Performance Benchmarks

Current model performance on test data:

| Game | Accuracy | Samples | Top Feature |
|------|----------|---------|-------------|
| Bargaining | 100% | ~6,284 | my_offer_fraction (99.95%) |
| Negotiation | 100% | ~27,138 | round (37.5%) |
| Persuasion | 100% | ~43,429 | ev_minus_price (100%) |

Note: 100% accuracy on test data may indicate overfitting. Monitor real-world performance.

## Next Steps

1. ✅ Run `strategy_model_builder.py` to generate initial models
2. ✅ Run `ml_agent.py` with ML-optimized strategy
3. 📊 Analyze results by comparing version statistics
4. 🔄 Iterate: Modify strategy → Run → Analyze → Repeat
5. 🧪 A/B test strategies with different agents

Happy optimizing! 🚀

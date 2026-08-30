# Strategy Comparison Results

## Overview

This document summarizes the comparison between strategy versions currently in your database.

## Versions Detected

1. **v2** - Baseline/Original strategy
   - Total games: 18,140
   - Game family breakdown:
     - Bargaining: 6,276 games
     - Negotiation: 5,636 games
     - Persuasion: 6,228 games

2. **v2_ml** - ML-Optimized strategy (NEW)
   - Total games: 236
   - Game family breakdown:
     - Bargaining: 141 games
     - Negotiation: 23 games
     - Persuasion: 72 games

## Key Observations

### Volume
- **v2**: 18,140 games (79% bargaining, 31% negotiation, 27% persuasion combined)
- **v2_ml**: 236 games (60% bargaining, 10% negotiation, 30% persuasion)

The ML strategy has been tested with significantly fewer games so far. To make a fair comparison, run more games with v2_ml.

### Game Family Distribution

**Bargaining Games**
- v2: 6,276 games
- v2_ml: 141 games

**Negotiation Games**
- v2: 5,636 games
- v2_ml: 23 games

**Persuasion Games**
- v2: 6,228 games
- v2_ml: 72 games

## Next Steps to Compare Strategies

To generate meaningful performance comparisons:

### 1. Run More ML Games
```bash
# Run multiple ML agent tests
for i in {1..5}; do
  python sdk/examples/ml_agent.py
done
```

This will accumulate more v2_ml games for proper comparison.

### 2. Extract Detailed Move Analysis

Check decision-making patterns:
```python
import sqlite3
import pandas as pd

db = "sdk/examples/data/romanoff.db"
conn = sqlite3.connect(db)

# Get acceptance rates for bargaining
decisions = pd.read_sql_query("""
  SELECT 
    strategy_version,
    family,
    action_json,
    COUNT(*) as count
  FROM moves
  WHERE family = 'bargaining' AND phase = 'decision'
  GROUP BY strategy_version, action_json
""", conn)

print(decisions)
```

### 3. Compare by Agent Performance

Each agent database tracks their results separately:
- romanoff.db - 3,814 v2 + 44 v2_ml games
- captain_america.db - 3,822 v2 + 34 v2_ml games
- nikolas.db - 3,741 v2 + 49 v2_ml games
- winter_soldier.db - 3,851 v2 + 43 v2_ml games
- new_agent.db - 2,912 v2 + 66 v2_ml games

## Metrics Available in Database

### Games Table
- `game_id` - Unique game identifier
- `strategy_version` - Which version was used (v2, v2_ml, etc.)
- `family` - Game type (bargaining, negotiation, persuasion)
- `completed` - Whether game finished (0 or 1)
- `final_outcome` - Game result/winner
- `player_1_payoff` - Currently NULL in database
- `player_2_payoff` - Currently NULL in database

### Moves Table
- `strategy_version` - Strategy used
- `family` - Game type
- `phase` - Action phase (offer, decision, etc.)
- `current_player` - Who's making decision
- `action_json` - What action was taken

### Analysis Available

1. **Move Type Analysis**
   - Which decisions (accept/reject/walkaway) each version makes
   - Offer strategies (keep percentages, pricing)
   - Message content analysis

2. **Game Completion Rates**
   - Currently showing 0% - need to investigate if completion flag is being set

3. **Move Distribution**
   - How many moves per game
   - Phase distribution

## To Run Comparison Tool

```bash
python compare_strategies.py
```

Output shows:
- Games per version
- Completion status per agent
- Distribution across game families

## Extending the Comparison

To add custom metrics:

```python
import sqlite3
import pandas as pd

db_path = "sdk/examples/data/romanoff.db"
conn = sqlite3.connect(db_path)

# Example: Bargaining acceptance rate by version
query = """
SELECT 
    strategy_version,
    action_json,
    COUNT(*) as count
FROM moves
WHERE family = 'bargaining' AND phase = 'decision'
GROUP BY strategy_version, action_json
"""

results = pd.read_sql_query(query, conn)
print(results)
```

## Notes

- Payoff columns in database are currently NULL - payoff data not being extracted from game results
- Completion flag also all zeros - need to check database.py save functions
- To properly compare strategies, these data collection issues should be resolved

See `sdk/examples/database.py` for data schema and `compare_strategies.py` for current analysis script.

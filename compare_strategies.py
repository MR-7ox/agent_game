"""
Strategy Comparison Tool
Compare performance of different strategy versions across agents
"""

import sqlite3
import pandas as pd
from pathlib import Path
from collections import defaultdict
import json

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "sdk" / "examples" / "data"

DATABASES = [
    "romanoff.db",
    "captain_america.db",
    "nikolas.db",
    "winter_soldier.db",
    "new_agent.db",
]


# ============================================================
# ANALYSIS FUNCTIONS
# ============================================================

def analyze_version_performance(db_path, version_filter=None):
    """Analyze game performance for a strategy version."""
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Get all games
        query = "SELECT * FROM games"
        if version_filter:
            query += f" WHERE strategy_version = '{version_filter}'"
        
        games = pd.read_sql_query(query, conn)
        
        if games.empty:
            return None
        
        # Handle NULL payoffs gracefully
        completed = games['completed'].sum() if 'completed' in games.columns else 0
        
        results = {
            'total_games': len(games),
            'completed_games': int(completed),
            'by_family': {},
        }
        
        # Only include payoff stats if data exists
        if games['player_1_payoff'].notna().any():
            results['total_payoff_p1'] = games['player_1_payoff'].sum()
            results['total_payoff_p2'] = games['player_2_payoff'].sum()
            results['avg_payoff_p1'] = games['player_1_payoff'].mean()
            results['avg_payoff_p2'] = games['player_2_payoff'].mean()
        else:
            results['avg_payoff_p1'] = 0
            results['avg_payoff_p2'] = 0
        
        # By game family
        for family in games['family'].unique():
            family_games = games[games['family'] == family]
            family_result = {
                'count': len(family_games),
                'completion_rate': family_games['completed'].mean() if 'completed' in games.columns else 0,
            }
            
            # Add payoff stats if available
            if family_games['player_1_payoff'].notna().any():
                family_result['avg_p1_payoff'] = family_games['player_1_payoff'].mean()
                family_result['avg_p2_payoff'] = family_games['player_2_payoff'].mean()
            
            results['by_family'][family] = family_result
        
        conn.close()
        return results
    
    except Exception as e:
        print(f"Error analyzing {db_path}: {e}")
        return None


def get_all_versions(db_path):
    """Get all strategy versions used in a database."""
    
    try:
        conn = sqlite3.connect(db_path)
        versions = pd.read_sql_query(
            "SELECT DISTINCT strategy_version FROM games",
            conn
        )['strategy_version'].tolist()
        conn.close()
        return versions
    except Exception as e:
        print(f"Error getting versions from {db_path}: {e}")
        return []


def compare_versions_across_agents():
    """Compare all versions across all agents."""
    
    print("=" * 80)
    print("STRATEGY VERSION COMPARISON")
    print("=" * 80)
    print()
    
    # Collect all versions
    all_versions = set()
    version_results = defaultdict(lambda: defaultdict(dict))
    
    for db_file in DATABASES:
        db_path = DATA_DIR / db_file
        
        if not db_path.exists():
            print(f"⚠️  Database not found: {db_path}")
            continue
        
        agent_name = db_file.replace(".db", "")
        print(f"\n📊 Analyzing {agent_name}...")
        
        versions = get_all_versions(db_path)
        all_versions.update(versions)
        
        for version in versions:
            results = analyze_version_performance(db_path, version)
            if results:
                version_results[version][agent_name] = results
                completion = results.get('completed_games', 0)
                total = results['total_games']
                print(
                    f"  {version}: {total} games | "
                    f"Completed: {completion} ({completion/total*100:.1f}%)"
                )
    
    # Summary by version
    print("\n" + "=" * 80)
    print("SUMMARY BY VERSION")
    print("=" * 80)
    print()
    
    for version in sorted(all_versions):
        print(f"\n🎯 {version}")
        print("-" * 80)
        
        total_games = 0
        total_completed = 0
        agent_count = 0
        
        # By game family
        family_stats = defaultdict(lambda: {'games': 0, 'completed': 0})
        
        for agent_name, results in version_results[version].items():
            total_games_agent = results['total_games']
            completed_agent = results.get('completed_games', 0)
            
            print(f"\n  {agent_name}:")
            print(f"    Total games: {total_games_agent}")
            print(f"    Completed: {completed_agent} ({completed_agent/total_games_agent*100:.1f}%)")
            
            total_games += total_games_agent
            total_completed += completed_agent
            agent_count += 1
            
            for family, fam_results in results['by_family'].items():
                family_stats[family]['games'] += fam_results['count']
                family_stats[family]['completed'] += fam_results['completion_rate'] * fam_results['count']
        
        if agent_count > 0:
            print(f"\n  AGGREGATE STATS:")
            print(f"    Total games: {total_games}")
            print(f"    Total completed: {total_completed} ({total_completed/total_games*100:.1f}%)")
            
            print(f"\n  BY GAME FAMILY:")
            for family in sorted(family_stats.keys()):
                stats = family_stats[family]
                if stats['games'] > 0:
                    completion_rate = stats['completed'] / stats['games']
                    print(
                        f"    {family}: {int(stats['games'])} games | "
                        f"Completion: {completion_rate*100:.1f}%"
                    )


def get_move_analysis(db_path, version_filter=None, game_family=None):
    """Analyze specific moves for a version."""
    
    try:
        conn = sqlite3.connect(db_path)
        
        query = """
        SELECT 
            phase,
            COUNT(*) as count,
            COUNT(CASE WHEN action_json LIKE '%accept%' THEN 1 END) as accepts
        FROM moves
        WHERE family = ?
        """
        
        params = [game_family or 'bargaining']
        
        if version_filter:
            query += " AND strategy_version = ?"
            params.append(version_filter)
        
        query += " GROUP BY phase"
        
        results = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return results
    
    except Exception as e:
        print(f"Error analyzing moves: {e}")
        return None


def detailed_game_analysis(db_path, version_filter, game_family):
    """Get detailed statistics for a specific game type and version."""
    
    print(f"\n{'='*80}")
    print(f"DETAILED ANALYSIS: {version_filter} - {game_family}")
    print(f"{'='*80}\n")
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Game statistics
        games = pd.read_sql_query(
            f"""
            SELECT * FROM games 
            WHERE strategy_version = ? AND family = ?
            """,
            conn,
            params=[version_filter, game_family]
        )
        
        if games.empty:
            print(f"No games found for {version_filter} - {game_family}")
            return
        
        print(f"Total games: {len(games)}")
        
        if 'completed' in games.columns:
            completion_rate = games['completed'].mean()
            print(f"Completion rate: {completion_rate:.2%}")
        
        # Show payoff stats if available
        if games['player_1_payoff'].notna().any():
            print(f"Avg P1 payoff: ${games['player_1_payoff'].mean():.2f}")
            print(f"Avg P2 payoff: ${games['player_2_payoff'].mean():.2f}")
        
        # Move statistics
        moves = pd.read_sql_query(
            f"""
            SELECT phase, COUNT(*) as count
            FROM moves
            WHERE strategy_version = ? AND family = ?
            GROUP BY phase
            """,
            conn,
            params=[version_filter, game_family]
        )
        
        if not moves.empty:
            print(f"\nMoves by phase:")
            for _, row in moves.iterrows():
                print(f"  {row['phase']}: {row['count']}")
        
        conn.close()
    
    except Exception as e:
        print(f"Error: {e}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    
    # Run comparison
    compare_versions_across_agents()
    
    # Optional: Detailed analysis
    # Uncomment to analyze specific version and game family
    # 
    # db_path = DATA_DIR / "romanoff.db"
    # detailed_game_analysis(db_path, "v2_ml_optimized", "bargaining")
    
    print("\n" + "=" * 80)
    print("Analysis complete! Check database for detailed results.")
    print("=" * 80)

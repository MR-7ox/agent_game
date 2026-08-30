from pathlib import Path
import sqlite3
import pandas as pd

# data_analysis/ -> data/
DATA_DIR = Path(__file__).resolve().parent.parent

EXCLUDE = {
    "glee_training.db",
    "glee_results.db",
    "glee_results2.db",
}

db_files = sorted(
    p for p in DATA_DIR.glob("*.db")
    if p.name not in EXCLUDE
)

print("DATABASE DIRECTORY:")
print(DATA_DIR)

print("\nDATABASES FOUND:")
for db in db_files:
    print(" -", db.name)

if not db_files:
    raise RuntimeError(
        f"No databases found in {DATA_DIR}"
    )

combined = {}

for db_path in db_files:

    print("\n" + "=" * 60)
    print("DATABASE:", db_path.name)
    print("=" * 60)

    conn = sqlite3.connect(db_path)

    tables = pd.read_sql_query(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
        """,
        conn,
    )["name"].tolist()

    for table in tables:

        df = pd.read_sql_query(
            f'SELECT * FROM "{table}"',
            conn,
        )

        df.insert(
            0,
            "source_database",
            db_path.name,
        )

        if table not in combined:
            combined[table] = []

        combined[table].append(df)

        print(
            f"{table}: "
            f"{len(df)} rows × "
            f"{len(df.columns)} columns"
        )

    conn.close()


# Combine identical tables
for table in combined:

    combined[table] = pd.concat(
        combined[table],
        ignore_index=True,
        sort=False,
    )


# Output
OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "pandas_data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

for table, df in combined.items():

    output = OUTPUT_DIR / f"{table}.parquet"

    df.to_parquet(
        output,
        index=False,
    )

    print(
        f"Saved {table}: {output}"
    )


print("\nDONE")
print("Output:", OUTPUT_DIR)
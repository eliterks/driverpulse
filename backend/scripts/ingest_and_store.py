import sqlite3
import pandas as pd
from pathlib import Path


def create_db(db_path: Path):
    """Create SQLite database with a simple telemetry table.

    The table stores accelerometer readings and a timestamp.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            accel_x REAL NOT NULL,
            accel_y REAL NOT NULL,
            accel_z REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def ingest_csv_to_db(csv_path: Path, db_path: Path):
    """Read a CSV file with columns: timestamp, accel_x, accel_y, accel_z
    and insert the rows into the SQLite database.
    """
    df = pd.read_csv(csv_path)
    # Minimal validation
    required_cols = {"timestamp", "accel_x", "accel_y", "accel_z"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV file must contain columns: {required_cols}")
    conn = sqlite3.connect(db_path)
    df.to_sql("telemetry", conn, if_exists="append", index=False)
    conn.close()
    print(f"Inserted {len(df)} rows into {db_path}")


def query_all(db_path: Path) -> pd.DataFrame:
    """Return all rows as a pandas DataFrame for quick inspection."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM telemetry", conn)
    conn.close()
    return df


if __name__ == "__main__":
    # Example usage: python ingest_and_store.py data/accelerometer_data.csv
    import sys
    if len(sys.argv) != 2:
        print("Usage: python ingest_and_store.py <path_to_csv>")
        sys.exit(1)
    csv_file = Path(sys.argv[1])
    db_file = Path(__file__).parent.parent / "data" / "telemetry.db"
    create_db(db_file)
    ingest_csv_to_db(csv_file, db_file)
    df = query_all(db_file)
    print(df.head())

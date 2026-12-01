"""
database.py
===========
Stores every prediction in a small local SQLite database so users can review
and delete their prediction history.

SQLite is a file-based database that comes built into Python: there is no
server to install. All data lives in one file: data/predictions.db
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from train_model import DATA_DIR

DB_PATH = DATA_DIR / "predictions.db"


@contextmanager
def get_connection():
    """Open the database, save (commit) changes if all went well, and always close it."""
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create the predictions table the first time the app runs."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at         TEXT    NOT NULL,
                cement             REAL    NOT NULL,
                blast_furnace_slag REAL    NOT NULL,
                fly_ash            REAL    NOT NULL,
                water              REAL    NOT NULL,
                superplasticizer   REAL    NOT NULL,
                coarse_aggregate   REAL    NOT NULL,
                fine_aggregate     REAL    NOT NULL,
                age                INTEGER NOT NULL,
                predicted_strength REAL    NOT NULL
            )
            """
        )


def save_prediction(inputs: dict, predicted_strength: float) -> int:
    """Save one prediction and return its new ID.

    The '?' placeholders let SQLite insert the values safely
    (this protects against SQL injection).
    """
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at, cement, blast_furnace_slag, fly_ash, water,
                superplasticizer, coarse_aggregate, fine_aggregate, age,
                predicted_strength
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                inputs["cement"],
                inputs["blast_furnace_slag"],
                inputs["fly_ash"],
                inputs["water"],
                inputs["superplasticizer"],
                inputs["coarse_aggregate"],
                inputs["fine_aggregate"],
                int(inputs["age"]),
                round(float(predicted_strength), 2),
            ),
        )
        return cursor.lastrowid


def get_predictions() -> pd.DataFrame:
    """Return all saved predictions, newest first, as a pandas table."""
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)


def get_summary() -> dict:
    """Return the number of predictions and their average strength."""
    with get_connection() as conn:
        count, average = conn.execute(
            "SELECT COUNT(*), AVG(predicted_strength) FROM predictions"
        ).fetchone()
    return {"count": count, "average": average}  # average is None when empty


def delete_prediction(prediction_id: int):
    """Delete one prediction by its ID."""
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))


def delete_all_predictions():
    """Delete every saved prediction."""
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions")

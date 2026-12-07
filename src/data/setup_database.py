from __future__ import annotations

import sqlite3

import pandas as pd

from src.config import DB_PATH, PROCESSED_EMPLOYEE_DATA


def setup_database(csv_path=PROCESSED_EMPLOYEE_DATA, db_path=DB_PATH) -> None:
    df = pd.read_csv(csv_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("employees", conn, if_exists="replace", index=False)
        appraisal = df[["employee_id", "last_appraisal_rating", "manager_feedback_score", "peer_feedback_score", "projects_completed"]]
        appraisal.to_sql("appraisals", conn, if_exists="replace", index=False)
        training = df[["employee_id", "training_hours", "training_score", "growth_signal_index"]]
        training.to_sql("training_records", conn, if_exists="replace", index=False)


if __name__ == "__main__":
    setup_database()
    print(f"Created database at {DB_PATH}")

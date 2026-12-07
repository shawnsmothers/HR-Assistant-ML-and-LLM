from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_EMPLOYEE_DATA, RAW_EMPLOYEE_DATA


CATEGORICAL_FEATURES = ["department", "job_level", "location", "internal_mobility_interest"]
TARGET = "satisfaction_score"
RISK_TARGET = "satisfaction_risk"
ID_COLUMNS = ["employee_id", "manager_id"]


def load_employee_data(path: Path = RAW_EMPLOYEE_DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    engineered["tenure_years"] = (engineered["tenure_months"] / 12).round(2)
    engineered["burnout_pressure_index"] = (
        engineered["workload_score"] * 0.55
        + engineered["overtime_hours_monthly"] * 0.06
        + engineered["leave_days_taken_ytd"] * 0.04
    ).round(2)
    engineered["growth_signal_index"] = (
        engineered["training_hours"] * 0.04
        + engineered["training_score"] * 0.05
        + engineered["projects_completed"] * 0.35
        + engineered["recognition_count_ytd"] * 0.55
    ).round(2)
    engineered["feedback_strength"] = (
        engineered["manager_feedback_score"] * 0.6 + engineered["peer_feedback_score"] * 0.4
    ).round(2)
    return engineered


def save_processed_data(input_path: Path = RAW_EMPLOYEE_DATA, output_path: Path = PROCESSED_EMPLOYEE_DATA) -> pd.DataFrame:
    df = build_model_frame(load_employee_data(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    saved = save_processed_data()
    print(f"Wrote {len(saved)} rows to {PROCESSED_EMPLOYEE_DATA}")

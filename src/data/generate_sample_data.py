from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "employees.csv"


def generate_employee_dataset(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    departments = ["Engineering", "Sales", "HR", "Finance", "Operations", "Customer Success", "Marketing", "Product"]
    job_levels = ["L1", "L2", "L3", "L4", "L5"]
    locations = ["Bengaluru", "Pune", "Hyderabad", "Gurugram", "Mumbai", "Remote"]
    managers = [f"MGR{idx:03d}" for idx in range(1, 61)]

    df = pd.DataFrame(
        {
            "employee_id": [f"E{idx:05d}" for idx in range(10001, 10001 + n_rows)],
            "department": rng.choice(departments, n_rows, p=[0.24, 0.16, 0.08, 0.1, 0.14, 0.12, 0.08, 0.08]),
            "job_level": rng.choice(job_levels, n_rows, p=[0.28, 0.27, 0.22, 0.15, 0.08]),
            "location": rng.choice(locations, n_rows),
            "manager_id": rng.choice(managers, n_rows),
            "tenure_months": rng.integers(3, 145, n_rows),
            "age": rng.integers(22, 59, n_rows),
            "remote_days_per_week": rng.integers(0, 6, n_rows),
            "projects_completed": rng.poisson(5, n_rows).clip(0, 18),
            "training_hours": rng.gamma(4, 8, n_rows).round(1).clip(0, 120),
            "training_score": rng.normal(78, 10, n_rows).round(1).clip(35, 100),
            "last_appraisal_rating": rng.normal(3.4, 0.7, n_rows).round(2).clip(1, 5),
            "manager_feedback_score": rng.normal(7.1, 1.4, n_rows).round(1).clip(1, 10),
            "peer_feedback_score": rng.normal(7.4, 1.2, n_rows).round(1).clip(1, 10),
            "workload_score": rng.normal(6.5, 1.6, n_rows).round(1).clip(1, 10),
            "overtime_hours_monthly": rng.gamma(2.3, 5.5, n_rows).round(1).clip(0, 70),
            "leave_days_taken_ytd": rng.poisson(9, n_rows).clip(0, 38),
            "promotion_last_2_years": rng.binomial(1, 0.22, n_rows),
            "salary_percentile_in_role": rng.normal(55, 18, n_rows).round(1).clip(5, 98),
            "engagement_survey_score": rng.normal(72, 13, n_rows).round(1).clip(20, 100),
            "recognition_count_ytd": rng.poisson(3, n_rows).clip(0, 18),
            "internal_mobility_interest": rng.choice(["low", "medium", "high"], n_rows, p=[0.45, 0.38, 0.17]),
        }
    )

    dept_pressure = df["department"].map({"Sales": 4, "Operations": 3, "Customer Success": 2}).fillna(0)
    score = (
        42
        + df["manager_feedback_score"] * 3.1
        + df["peer_feedback_score"] * 1.8
        + df["last_appraisal_rating"] * 4.8
        + df["training_score"] * 0.10
        + df["engagement_survey_score"] * 0.23
        + df["recognition_count_ytd"] * 1.2
        + df["promotion_last_2_years"] * 5.5
        + df["salary_percentile_in_role"] * 0.07
        - df["workload_score"] * 2.6
        - df["overtime_hours_monthly"] * 0.28
        - df["leave_days_taken_ytd"] * 0.20
        - dept_pressure
        + rng.normal(0, 6, n_rows)
    ).clip(0, 100)

    df["satisfaction_score"] = score.round(1)
    df["satisfaction_risk"] = pd.cut(
        df["satisfaction_score"],
        bins=[-1, 55, 72, 101],
        labels=["high", "medium", "low"],
    ).astype(str)
    return df


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_employee_dataset()
    df.to_csv(RAW_PATH, index=False)
    print(f"Wrote {len(df)} rows to {RAW_PATH}")


if __name__ == "__main__":
    main()

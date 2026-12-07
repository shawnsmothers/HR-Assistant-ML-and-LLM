from __future__ import annotations

import sqlite3

from langchain_core.tools import tool

from src.config import DB_PATH


def _fetch_one(query: str, params: tuple) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, params).fetchone()
    return dict(row) if row else {}


@tool
def get_employee_profile(employee_id: str) -> dict:
    """Fetch a complete employee profile from the HR database by employee_id."""
    return _fetch_one("SELECT * FROM employees WHERE employee_id = ?", (employee_id,))


@tool
def get_employee_ml_features(employee_id: str) -> dict:
    """Fetch model-ready employee features for satisfaction prediction."""
    row = get_employee_profile.invoke({"employee_id": employee_id})
    for key in ["satisfaction_score", "satisfaction_risk", "employee_id", "manager_id"]:
        row.pop(key, None)
    return row


@tool
def search_employees_by_department(department: str, limit: int = 10) -> list[dict]:
    """Find employees in a department. Use for department-level HR queries."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT employee_id, department, job_level, satisfaction_risk, satisfaction_score FROM employees WHERE department = ? LIMIT ?",
            (department, limit),
        ).fetchall()
    return [dict(row) for row in rows]

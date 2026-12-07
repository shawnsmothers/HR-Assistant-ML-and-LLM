from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EmployeeProfile(BaseModel):
    employee_id: str
    department: str
    job_level: str
    location: str
    tenure_months: int
    last_appraisal_rating: float
    manager_feedback_score: float
    peer_feedback_score: float
    satisfaction_risk: Literal["low", "medium", "high"]


class EmployeeFeatures(BaseModel):
    department: str
    job_level: str
    location: str
    tenure_months: int
    age: int
    remote_days_per_week: int
    projects_completed: int
    training_hours: float
    training_score: float
    last_appraisal_rating: float
    manager_feedback_score: float
    peer_feedback_score: float
    workload_score: float
    overtime_hours_monthly: float
    leave_days_taken_ytd: int
    promotion_last_2_years: int
    salary_percentile_in_role: float
    engagement_survey_score: float
    recognition_count_ytd: int
    internal_mobility_interest: str
    tenure_years: float
    burnout_pressure_index: float = Field(description="Composite workload and absence risk signal.")
    growth_signal_index: float
    feedback_strength: float

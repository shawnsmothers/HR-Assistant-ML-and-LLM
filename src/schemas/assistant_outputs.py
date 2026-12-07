from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HRAssistantResponse(BaseModel):
    answer_type: Literal["general_answer", "policy_answer", "employee_lookup", "risk_assessment", "action_plan"]
    summary: str
    evidence: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class EmployeeRiskAssessment(BaseModel):
    employee_id: str
    satisfaction_score: float
    risk_level: Literal["low", "medium", "high"]
    key_drivers: list[str]
    recommended_actions: list[str]
    confidence: float

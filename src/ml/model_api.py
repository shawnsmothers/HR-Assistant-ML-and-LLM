from __future__ import annotations

import re

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import PROCESSED_EMPLOYEE_DATA, PROJECT_ROOT
from src.ml.predictor import SatisfactionPredictor


app = FastAPI(title="Employee Satisfaction ML API")
predictor = SatisfactionPredictor()


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "satisfaction-model"}


@app.post("/predict-satisfaction")
def predict_satisfaction(features: dict) -> dict:
    return predictor.predict_one(features)


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    message = request.message.casefold()
    employee_id = re.search(r"\be\d+\b", message)
    if employee_id:
        lookup_id = employee_id.group().upper()
        employees = pd.read_csv(PROCESSED_EMPLOYEE_DATA).set_index("employee_id")
        if lookup_id not in employees.index:
            return {"summary": f"No employee found with ID {lookup_id}."}
        employee = employees.loc[lookup_id]
        if "risk" in message or "predict" in message:
            prediction = predictor.predict_one(employee.to_dict())
            return {
                "summary": (
                    f"{lookup_id} has predicted {prediction['risk_level']} satisfaction risk "
                    f"with a satisfaction score of {prediction['satisfaction_score']:.2f}."
                )
            }
        return {
            "summary": (
                f"{lookup_id} works in {employee['department']} at level "
                f"{employee['job_level']} and is based in {employee['location']}."
            )
        }

    policy_dir = PROJECT_ROOT / "data" / "policies"
    if "risk" in message and ("satisfaction" in message or "retention" in message):
        policy = policy_dir / "learning_development_policy.txt"
        guidance = next(
            line for line in policy.read_text(encoding="utf-8").splitlines()
            if line.startswith("Retention support:")
        )
        return {"summary": guidance, "evidence": [policy.name]}

    terms = set(re.findall(r"[a-z]{3,}", message)) - {
        "what", "does", "the", "say", "about", "policy", "can", "how", "for", "are",
        "and", "with", "tell", "work", "employee", "employees",
    }
    passages = []
    for policy in sorted(policy_dir.glob("*.txt")):
        for line in policy.read_text(encoding="utf-8").splitlines():
            heading, separator, _ = line.partition(":")
            if separator:
                score = len(terms.intersection(re.findall(r"[a-z]{3,}", heading.casefold())))
                if score:
                    passages.append((score, line, policy.name))
    if passages:
        _, summary, source = max(passages, key=lambda passage: passage[0])
        return {"summary": summary, "evidence": [source]}
    return {"summary": "Ask about an HR policy or include an employee ID for a profile or risk prediction."}

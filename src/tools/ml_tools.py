from __future__ import annotations

import requests
from langchain_core.tools import tool

from src.config import ML_API_URL


@tool
def predict_employee_satisfaction(features: dict) -> dict:
    """Call the ML API to predict satisfaction score and risk level from employee features."""
    response = requests.post(f"{ML_API_URL}/predict-satisfaction", json=features, timeout=15)
    response.raise_for_status()
    return response.json()

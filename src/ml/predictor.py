from __future__ import annotations

import joblib
import pandas as pd

from src.config import MODEL_PATH


def risk_from_score(score: float) -> str:
    if score < 55:
        return "high"
    if score < 72:
        return "medium"
    return "low"


class SatisfactionPredictor:
    def __init__(self, model_path=MODEL_PATH):
        artifact = joblib.load(model_path)
        self.pipeline = artifact["pipeline"]
        self.feature_columns = artifact["feature_columns"]

    def predict_one(self, features: dict) -> dict:
        frame = pd.DataFrame([{key: features.get(key) for key in self.feature_columns}])
        score = float(self.pipeline.predict(frame)[0])
        return {"satisfaction_score": round(score, 2), "risk_level": risk_from_score(score)}

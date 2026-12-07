from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import MODEL_METADATA_PATH, MODEL_PATH, PROCESSED_EMPLOYEE_DATA


def train_satisfaction_model():
    df = pd.read_csv(PROCESSED_EMPLOYEE_DATA)
    X = df.drop(columns=["satisfaction_score", "satisfaction_risk", "employee_id", "manager_id"])
    y = df["satisfaction_score"]
    feature_columns = X.columns.tolist()
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.drop("job_level").tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "job_level",
                OrdinalEncoder(
                    categories=[["L1", "L2", "L3", "L4", "L5"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ["job_level"],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=220, min_samples_leaf=3, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {"mae": round(mean_absolute_error(y_test, preds), 3), "r2": round(r2_score(y_test, preds), 3)}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "feature_columns": feature_columns}, MODEL_PATH)
    MODEL_METADATA_PATH.write_text(json.dumps({"metrics": metrics, "feature_columns": feature_columns}, indent=2))
    return metrics


if __name__ == "__main__":
    print(train_satisfaction_model())

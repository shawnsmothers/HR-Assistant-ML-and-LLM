from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_EMPLOYEE_DATA = PROJECT_ROOT / "data" / "processed" / "employee_features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "satisfaction_model.pkl"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

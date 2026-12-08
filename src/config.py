import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv()

RAW_EMPLOYEE_DATA = PROJECT_ROOT / "data" / "raw" / "employees.csv"
PROCESSED_EMPLOYEE_DATA = PROJECT_ROOT / "data" / "processed" / "employee_features.csv"
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
DB_PATH = PROJECT_ROOT / "db" / "hr_assistant.db"
VECTORSTORE_DIR = PROJECT_ROOT / "db" / "policy_vectorstore"
MODEL_PATH = PROJECT_ROOT / "models" / "satisfaction_model.pkl"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ML_API_URL = os.getenv("ML_API_URL", "http://127.0.0.1:8000").rstrip("/")

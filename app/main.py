from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.chains.hr_assistant_chain import run_hr_assistant
from src.tools.db_tools import get_employee_profile
from src.rag.retriever import search_policy


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


app = FastAPI(title="HR Help Assistant")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "hr-help-assistant"}


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    response = run_hr_assistant(request.message)
    return response.model_dump()


@app.get("/employee/{employee_id}")
def employee(employee_id: str) -> dict:
    return get_employee_profile.invoke({"employee_id": employee_id})


@app.get("/policy/search")
def policy_search(query: str) -> list[dict]:
    return search_policy(query)

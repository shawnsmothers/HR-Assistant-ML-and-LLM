from __future__ import annotations

import re

from langchain_core.messages import HumanMessage
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from src.config import OPENAI_MODEL
from src.prompts.prompt_templates import build_hr_prompt
from src.schemas.assistant_outputs import HRAssistantResponse
from src.tools.db_tools import get_employee_ml_features, get_employee_profile, search_employees_by_department
from src.tools.ml_tools import predict_employee_satisfaction
from src.tools.rag_tools import search_hr_policy


TOOLS = [
    get_employee_profile,
    get_employee_ml_features,
    search_employees_by_department,
    predict_employee_satisfaction,
    search_hr_policy,
]
TOOL_BY_NAME = {tool.name: tool for tool in TOOLS}


def _extract_employee_id(text: str) -> str | None:
    match = re.search(r"\bE\d{5}\b", text.upper())
    return match.group(0) if match else None


def _run_prediction_flow(user_message: str, llm: ChatOpenAI) -> HRAssistantResponse | None:
    employee_id = _extract_employee_id(user_message)
    prediction_terms = ["predict", "prediction", "satisfaction", "risk"]
    if not employee_id or not any(term in user_message.lower() for term in prediction_terms):
        return None

    profile = get_employee_profile.invoke({"employee_id": employee_id})
    features = get_employee_ml_features.invoke({"employee_id": employee_id})
    prediction = predict_employee_satisfaction.invoke({"features": features})

    structured_llm = llm.with_structured_output(HRAssistantResponse)
    return structured_llm.invoke(
        [
            HumanMessage(
                content=(
                    "Create a structured HR risk assessment response.\n"
                    f"User request: {user_message}\n"
                    f"Employee profile: {profile}\n"
                    f"ML prediction: {prediction}\n"
                    "Explain this as decision support, include evidence and practical HR recommendations."
                )
            )
        ]
    )


def run_hr_assistant(user_message: str) -> HRAssistantResponse:
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    prediction_response = _run_prediction_flow(user_message, llm)
    if prediction_response:
        return prediction_response

    prompt = build_hr_prompt()
    tool_llm = llm.bind_tools(TOOLS)

    messages = prompt.invoke({"user_message": user_message}).to_messages()
    first_response = tool_llm.invoke(messages)
    messages.append(first_response)

    for tool_call in first_response.tool_calls:
        selected_tool = TOOL_BY_NAME[tool_call["name"]]
        result = selected_tool.invoke(tool_call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    structured_llm = llm.with_structured_output(HRAssistantResponse)
    final_messages = messages + [
        HumanMessage(
            content=(
                "Create the final response using the HRAssistantResponse schema. "
                "Use the tool results as evidence where relevant."
            )
        )
    ]
    return structured_llm.invoke(final_messages)

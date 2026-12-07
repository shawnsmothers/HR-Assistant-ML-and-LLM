from __future__ import annotations

import os

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_URL = os.getenv("HR_ASSISTANT_API_URL", "http://127.0.0.1:8002")


st.set_page_config(
    page_title="HR Help Assistant",
    page_icon="HR",
    layout="centered",
)

st.title("HR Help Assistant")
st.caption("Ask policy, employee lookup, or satisfaction-risk questions.")

with st.sidebar:
    st.header("Sample Questions")
    samples = [
        "What does the policy say about maternity leave?",
        "Show me the profile for employee E10001.",
        "Predict satisfaction risk for employee E10001.",
        "What actions should HR take for a high satisfaction-risk employee?",
    ]
    selected_sample = st.radio("Try one", samples, label_visibility="collapsed")

    st.divider()
    st.subheader("Backend")
    api_url = st.text_input("FastAPI URL", value=API_URL, key="chat_api_url")
    st.caption("Local chat backend runs on port 8002.")


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi. Ask me about HR policies, employee records, or satisfaction-risk signals.",
        }
    ]


def call_chat_api(message: str) -> dict:
    response = requests.post(
        f"{api_url.rstrip('/')}/chat",
        json={"message": message, "session_id": "streamlit-demo"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def render_structured_response(payload: dict) -> None:
    st.markdown(payload.get("summary", "No summary returned."))

    evidence = payload.get("evidence") or []
    recommendations = payload.get("recommendations") or []
    follow_ups = payload.get("follow_up_questions") or []

    if evidence:
        with st.expander("Evidence", expanded=True):
            for item in evidence:
                st.write(f"- {item}")

    if recommendations:
        with st.expander("Recommended HR Actions", expanded=True):
            for item in recommendations:
                st.write(f"- {item}")

    if follow_ups:
        with st.expander("Follow-up Questions"):
            for item in follow_ups:
                st.write(f"- {item}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if isinstance(message["content"], dict):
            render_structured_response(message["content"])
        else:
            st.markdown(message["content"])


col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Use sample prompt"):
        st.session_state.pending_prompt = selected_sample
with col2:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


prompt = st.chat_input("Ask an HR question...")
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking the right HR tools..."):
            try:
                result = call_chat_api(prompt)
                render_structured_response(result)
                st.session_state.messages.append({"role": "assistant", "content": result})
            except requests.exceptions.RequestException as exc:
                error_message = (
                    "I could not reach the HR assistant API. "
                    "Make sure FastAPI is running, then try again."
                )
                st.error(error_message)
                st.caption(str(exc))
                st.session_state.messages.append({"role": "assistant", "content": error_message})

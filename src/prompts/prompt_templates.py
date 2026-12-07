from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.prompts.system_prompts import HR_ASSISTANT_SYSTEM_PROMPT


def build_hr_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", HR_ASSISTANT_SYSTEM_PROMPT),
            (
                "human",
                "User request delimited by triple backticks:\n```{user_message}```\n\n"
                "Use tools only when needed. Produce a concise, structured HR response.",
            ),
        ]
    )

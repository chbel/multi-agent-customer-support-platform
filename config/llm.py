import os

from langchain_openai import ChatOpenAI


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it:free"


def get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured.")

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL,
        temperature=0,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
    )

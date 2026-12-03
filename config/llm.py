import os

from langchain_openai import ChatOpenAI


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_OPENROUTER_FALLBACK_MODELS = (
    "nvidia/nemotron-3.5-lightning:free,"
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)


def get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured.")

    fallback_models = [
        model.strip()
        for model in (
            os.getenv("OPENROUTER_FALLBACK_MODELS")
            or DEFAULT_OPENROUTER_FALLBACK_MODELS
        ).split(",")
        if model.strip()
    ]

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL,
        temperature=0,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        # OpenRouter tries these in order when the primary model is
        # rate-limited or unavailable (common with free models).
        extra_body={"models": fallback_models},
    )

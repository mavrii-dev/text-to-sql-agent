"""Groq model selection.

No work happens at import time: the API key is read and validated the first
time a model is actually requested.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# low  -> cheap, fast tasks (question curation, answer formatting)
# medium/high -> stronger reasoning for SQL generation
MODELS = {
    "low": "openai/gpt-oss-20b",
    "medium": "openai/gpt-oss-120b",
    "high": "openai/gpt-oss-120b",
}


def pick_llm(level: str) -> ChatGroq:
    """Return a configured ChatGroq client for the requested capability level."""
    try:
        model = MODELS[level.lower()]
    except KeyError:
        raise ValueError(
            f"Unsupported level: {level!r}. Choose one of: {', '.join(MODELS)}"
        ) from None

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env (see .env.example) "
            "or export it in your shell."
        )

    return ChatGroq(model=model, temperature=0, api_key=api_key)

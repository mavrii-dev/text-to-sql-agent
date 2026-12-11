"""Groq model selection.

No work happens at import time: the API key is read and validated the first
time a model is actually requested.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import SecretStr

load_dotenv()

# low    -> cheap, fast tasks (question curation, answer formatting)
# medium -> SQL generation
# high   -> a stronger model for SQL generation, selected with
#           GROQ_SQL_MODEL_LEVEL
DEFAULT_MODELS = {
    "low": "openai/gpt-oss-20b",
    "medium": "openai/gpt-oss-120b",
    "high": "openai/gpt-oss-120b",
}

# Kept as an alias so existing imports of MODELS keep working.
MODELS = DEFAULT_MODELS

# Every level can be pointed at another model without touching the code.
MODEL_ENV_VARS = {
    "low": "GROQ_MODEL_LOW",
    "medium": "GROQ_MODEL_MEDIUM",
    "high": "GROQ_MODEL_HIGH",
}

# Which capability level generates the SQL.  This is how the "high" level
# stays reachable: set it to high to generate SQL with the stronger model.
SQL_LEVEL_ENV_VAR = "GROQ_SQL_MODEL_LEVEL"
DEFAULT_SQL_LEVEL = "medium"

# Request settings for every call.
REQUEST_TIMEOUT_S = 30
MAX_RETRIES = 2
MAX_TOKENS = 1024


def resolve_model(level: str) -> str:
    """Return the model id for a capability level, honouring the env override."""
    key = level.lower()
    if key not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported level: {level!r}. Choose one of: {', '.join(DEFAULT_MODELS)}"
        )
    return os.getenv(MODEL_ENV_VARS[key]) or DEFAULT_MODELS[key]


def sql_model_level() -> str:
    """Return the capability level used for SQL generation."""
    level = os.getenv(SQL_LEVEL_ENV_VAR, DEFAULT_SQL_LEVEL).strip().lower()
    return level if level in DEFAULT_MODELS else DEFAULT_SQL_LEVEL


def pick_llm(level: str) -> ChatGroq:
    """Return a configured ChatGroq client for the requested capability level."""
    model = resolve_model(level)

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env (see .env.example) "
            "or export it in your shell."
        )

    return ChatGroq(
        model=model,
        temperature=0,
        api_key=SecretStr(api_key),
        max_tokens=MAX_TOKENS,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=MAX_RETRIES,
    )

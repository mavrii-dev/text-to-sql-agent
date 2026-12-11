"""Nodes for the text-to-SQL analyst graph.

Each node receives the current :class:`AgentSchema` and returns a partial
update.  The LLM factory is imported by name so tests can monkeypatch it.
"""

from __future__ import annotations

import json

from models.schema import AgentSchema
from utils.database import (
    check_sql_safety,
    clean_sql,
    execute_query,
    format_result_for_prompt,
    get_db_schema,
)
from utils.llm_pick import pick_llm, sql_model_level

MAX_SQL_ATTEMPTS = 3

CURATE_PROMPT = """You rewrite user questions into clear, self-contained \
analytical questions for a SQL agent.

Rules:
- Preserve the user's intent and any filters, dates, or entities.
- Do not invent constraints or tables.
- If the question is already clear, return it unchanged.
- Return ONLY the rewritten question, with no quotes, preamble, or explanation.

User question: {question}
"""

SQL_PROMPT = """You are a senior SQLite analyst. Write one read-only SQL query \
that answers the question using the schema below.

Schema:
{schema}

Question: {question}
{feedback}
Rules:
- Use SQLite syntax.
- Return ONE statement that starts with SELECT or WITH. Never use INSERT, \
UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, or multiple statements.
- Only reference tables and columns that exist in the schema.
- Select only the columns the question asks for; do not include surrogate IDs \
or helper columns unless they are requested.
- Give computed columns clear aliases.
- Do not add a LIMIT unless the question asks for a specific number of rows.
- Return ONLY the SQL query, with no markdown fences and no explanation.
"""

ANSWER_PROMPT = """You are a data analyst answering a business question from a \
SQL query result.

Question: {question}
SQL used:
{sql}

Query result (JSON):
{result}

Write a concise, plain-English answer. State the key numbers and mention the \
relevant dimensions. If the result is empty, say that no matching data was \
found. Do not mention SQL unless it helps explain the answer. Do not invent \
data that is not in the result.
"""


def _text(response: object) -> str:
    """Extract plain text from a LangChain message or return a string as-is."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


def curate_question(state: AgentSchema) -> dict:
    """Rewrite the raw question into a clear analytical question."""
    llm = pick_llm("low")
    response = llm.invoke(CURATE_PROMPT.format(question=state.user_question))
    curated = _text(response).strip().strip('"').strip()

    return {
        "curated_question": curated or state.user_question,
        "sql_attempts": 0,
        "sql_error": "",
    }


def build_context(state: AgentSchema) -> dict:
    """Introspect the database and build the SQL-generation context."""
    schema = get_db_schema(state.db_path)
    return {"db_schema": schema}


def generate_sql(state: AgentSchema) -> dict:
    """Generate (or regenerate) a SQL query, using the last error as feedback."""
    feedback = ""
    if state.sql_error:
        feedback = (
            f"\nThe previous attempt failed.\n"
            f"Previous SQL: {state.generated_sql_query}\n"
            f"Database error: {state.sql_error}\n"
            f"Write a corrected query.\n"
        )
    elif state.safety_rejected and state.safety_reason:
        feedback = (
            f"\nThe previous attempt was rejected: {state.safety_reason}\n"
            f"Previous SQL: {state.generated_sql_query}\n"
            f"Write a safe, read-only SELECT/WITH query.\n"
        )

    llm = pick_llm(sql_model_level())
    response = llm.invoke(
        SQL_PROMPT.format(
            schema=state.db_schema,
            question=state.curated_question,
            feedback=feedback,
        )
    )

    return {
        "generated_sql_query": clean_sql(_text(response)),
        "sql_attempts": state.sql_attempts + 1,
        "sql_error": "",
        "safety_reason": "",
        "safety_rejected": False,
        "is_safe": "No",
    }


def validate_sql(state: AgentSchema) -> dict:
    """Reject anything that is not a single read-only statement."""
    is_safe, reason = check_sql_safety(state.generated_sql_query)
    return {
        "is_safe": "Yes" if is_safe else "No",
        "safety_reason": reason,
        "safety_rejected": not is_safe,
    }


def execute_sql(state: AgentSchema) -> dict:
    """Run the validated query and store its JSON-encoded result.

    The safety check runs a second time here.  Validation lives in its own
    node, but a future rewiring of the graph must not be able to skip it,
    so nothing is executed until the statement passes the check again.
    """
    is_safe, reason = check_sql_safety(state.generated_sql_query)
    if not is_safe:
        error = f"safety check failed: {reason}"
        return {
            "sql_query_execution_result": json.dumps(
                {
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                    "error": error,
                },
                default=str,
            ),
            "sql_error": error,
            "is_safe": "No",
        }

    result = execute_query(state.generated_sql_query, state.db_path)
    return {
        "sql_query_execution_result": json.dumps(result, default=str),
        "sql_error": result["error"],
    }


def handle_unsafe(state: AgentSchema) -> dict:
    """Terminate the run with a refusal when the generated SQL is unsafe."""
    return {
        "final_answer": (
            "I can't run this request because the generated statement is not "
            f"a read-only query: {state.safety_reason} "
            "The agent only allows single SELECT/WITH statements."
        )
    }


def generate_answer(state: AgentSchema) -> dict:
    """Turn the query result into a natural-language answer."""
    if state.sql_error:
        return {
            "final_answer": (
                "I couldn't produce a working query after "
                f"{state.sql_attempts} attempt(s). The last database error was: "
                f"{state.sql_error}"
            )
        }

    result = json.loads(state.sql_query_execution_result or "{}")
    result_text = format_result_for_prompt(result)

    llm = pick_llm("low")
    response = llm.invoke(
        ANSWER_PROMPT.format(
            question=state.curated_question,
            sql=state.generated_sql_query,
            result=result_text,
        )
    )

    return {"final_answer": _text(response)}

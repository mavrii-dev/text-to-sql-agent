"""LangGraph wiring for the text-to-SQL pipeline."""

from langgraph.graph import END, START, StateGraph

from agents.sql_analyst import (
    MAX_SQL_ATTEMPTS,
    build_context,
    curate_question,
    execute_sql,
    generate_answer,
    generate_sql,
    handle_unsafe,
    validate_sql,
)
from models.schema import AgentSchema


def route_after_validation(state: AgentSchema) -> str:
    """Execute safe SQL; retry unsafe SQL; refuse once the budget is spent.

    A rejected query is retried with the safety reason fed back to the
    model, using the same attempt budget as the execution-error retry.
    """
    if state.is_safe == "Yes":
        return "execute_sql"
    if state.sql_attempts < MAX_SQL_ATTEMPTS:
        return "generate_sql"
    return "handle_unsafe"


def route_after_execution(state: AgentSchema) -> str:
    """Retry failed SQL until the attempt budget is exhausted."""
    if state.sql_error and state.sql_attempts < MAX_SQL_ATTEMPTS:
        return "generate_sql"
    return "generate_answer"


def build_graph():
    """Compile the analyst graph."""
    graph = StateGraph(AgentSchema)

    graph.add_node("curate_question", curate_question)
    graph.add_node("build_context", build_context)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("validate_sql", validate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("handle_unsafe", handle_unsafe)
    graph.add_node("generate_answer", generate_answer)

    graph.add_edge(START, "curate_question")
    graph.add_edge("curate_question", "build_context")
    graph.add_edge("build_context", "generate_sql")
    graph.add_edge("generate_sql", "validate_sql")

    graph.add_conditional_edges(
        "validate_sql",
        route_after_validation,
        {
            "execute_sql": "execute_sql",
            "generate_sql": "generate_sql",
            "handle_unsafe": "handle_unsafe",
        },
    )
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execution,
        {
            "generate_sql": "generate_sql",
            "generate_answer": "generate_answer",
        },
    )

    graph.add_edge("handle_unsafe", END)
    graph.add_edge("generate_answer", END)

    return graph.compile()

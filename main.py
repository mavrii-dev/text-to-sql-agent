"""CLI entry point for the text-to-SQL data agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agents.graph import build_graph
from utils.database import DEFAULT_DB_PATH, init_sample_db


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask natural-language questions about a SQLite database."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask. Omit it to start an interactive session.",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"Path to the SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Create and seed the sample e-commerce database, then use it.",
    )
    parser.add_argument(
        "--no-force-init",
        dest="force_init",
        action="store_false",
        help=(
            "With --init-db, keep whatever is already in the database "
            "instead of rebuilding the sample tables from scratch."
        ),
    )
    parser.add_argument(
        "--show-sql",
        action="store_true",
        help="Print the generated SQL alongside the answer.",
    )
    parser.add_argument(
        "--show-result",
        action="store_true",
        help="Print the raw JSON query result (useful for debugging).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show the full traceback when the agent fails, instead of a short message.",
    )
    return parser.parse_args(argv)


def ensure_database(db_path: Path, *, init: bool, force: bool = True) -> Path:
    """Create the sample database when requested or when the file is missing."""
    if init or not db_path.exists():
        created = init_sample_db(db_path, force=force)
        print(f"[init] Sample database ready at {created}", file=sys.stderr)
        return created
    return db_path


def _field(state: object, name: str) -> object:
    if isinstance(state, dict):
        return state.get(name, "")
    return getattr(state, name, "")


def ask(
    app,
    question: str,
    db_path: Path,
    *,
    show_sql: bool = False,
    show_result: bool = False,
    debug: bool = False,
) -> int:
    """Run one question through the graph and print the answer.

    With debug enabled the exception is re-raised, so the user sees the
    full traceback instead of a short message.
    """
    try:
        state = app.invoke({"user_question": question, "db_path": str(db_path)})
    except Exception as exc:
        if debug:
            raise
        if isinstance(exc, (FileNotFoundError, RuntimeError)):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Agent run failed: {exc}", file=sys.stderr)
        return 1

    print(f"\nAnswer: {_field(state, 'final_answer')}")

    if show_sql:
        sql = _field(state, "generated_sql_query")
        print(f"\nSQL: {sql or '(none generated)'}")
        print(f"Safe: {_field(state, 'is_safe')} ({_field(state, 'safety_reason')})")

    if show_result:
        raw = _field(state, "sql_query_execution_result") or "{}"
        try:
            pretty = json.dumps(json.loads(str(raw)), indent=2, ensure_ascii=False)
        except (TypeError, json.JSONDecodeError):
            pretty = str(raw)
        print(f"\nResult:\n{pretty}")

    return 0


def interactive(app, db_path: Path, **options) -> int:
    print("Text-to-SQL data agent. Type 'exit' or press Ctrl-D to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            ask(app, question, db_path, **options)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_path = Path(args.db).expanduser().resolve()
    db_path = ensure_database(db_path, init=args.init_db, force=args.force_init)

    try:
        app = build_graph()
    except Exception as exc:  # pragma: no cover - configuration errors
        if args.debug:
            raise
        print(f"Could not build the agent: {exc}", file=sys.stderr)
        return 1

    options = {
        "show_sql": args.show_sql,
        "show_result": args.show_result,
        "debug": args.debug,
    }

    if args.question:
        return ask(app, " ".join(args.question), db_path, **options)
    return interactive(app, db_path, **options)


if __name__ == "__main__":
    raise SystemExit(main())

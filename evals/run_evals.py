#!/usr/bin/env python3
"""Execution-accuracy evaluation for the text-to-SQL agent.

Each case in ``questions.json`` has a natural-language question, a reference
SQL query, and the expected result rows.  A case passes when the agent's query
returns the same rows as the reference query (row order and column aliases are
ignored; column order and values are compared, floats to two decimals).

Two modes:

    --fixed   Execute the reference SQL directly.  No LLM or API key needed;
              this validates the fixture and runs in CI.
    (agent)   Run the real LangGraph pipeline and score the generated SQL.
              Requires GROQ_API_KEY.

Both modes print a breakdown per category and per difficulty, and
--json-out writes the same per-case data (result, latency, SQL) to a file.

Examples:
    python evals/run_evals.py --fixed
    python evals/run_evals.py --limit 5
    python evals/run_evals.py --id top_country_revenue --verbose
    python evals/run_evals.py --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import build_graph  # noqa: E402
from utils.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    check_sql_safety,
    execute_query,
    init_sample_db,
)

QUESTIONS_PATH = Path(__file__).with_name("questions.json")


def load_cases(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        cases = json.load(handle)
    required = {"id", "question", "reference_sql", "expected"}
    for case in cases:
        missing = required - case.keys()
        if missing:
            raise ValueError(f"Eval case {case.get('id', '?')} is missing {missing}")
        for label in ("category", "difficulty"):
            if not case.get(label):
                raise ValueError(
                    f"Eval case {case['id']} is missing a {label}"
                )
    return cases


def _normalise(value):
    if isinstance(value, float):
        return round(value, 2)
    return value


def _signature(rows: list[tuple]) -> Counter:
    """Order-insensitive multiset of rows, with floats rounded for comparison."""
    return Counter(tuple(_normalise(value) for value in row) for row in rows)


def rows_from_result(result: dict) -> list[tuple]:
    columns = result.get("columns", [])
    return [tuple(row.get(column) for column in columns) for row in result.get("rows", [])]


def field(state: object, name: str):
    if isinstance(state, dict):
        return state.get(name, "")
    return getattr(state, name, "")


def print_failure(
    case: dict,
    *,
    expected: list[tuple],
    actual: list[tuple],
    sql: str = "",
    error: str = "",
) -> None:
    print(f"FAIL  {case['id']}")
    print(f"      question: {case['question']}")
    if error:
        print(f"      error:    {error}")
    print(f"      expected: {json.dumps(expected)}")
    print(f"      actual:   {json.dumps(actual)}")
    if sql:
        print(f"      sql:      {sql}")


def run_fixed(
    cases: list[dict],
    db_path: Path,
    *,
    verbose: bool,
    records: list[dict] | None = None,
) -> int:
    print(f"Mode: fixed reference SQL (no LLM)\nDatabase: {db_path}\n")
    passed = 0
    records = records if records is not None else []

    for case in cases:
        started = time.perf_counter()
        case_passed = False
        error = ""

        is_safe, reason = check_sql_safety(case["reference_sql"])
        if not is_safe:
            error = reason
            print_failure(case, expected=case["expected"], actual=[], error=reason)
        else:
            result = execute_query(case["reference_sql"], db_path)
            if result["error"]:
                error = result["error"]
                print_failure(
                    case,
                    expected=case["expected"],
                    actual=[],
                    error=result["error"],
                    sql=case["reference_sql"],
                )
            else:
                actual = rows_from_result(result)
                expected = [tuple(row) for row in case["expected"]]
                case_passed = _signature(actual) == _signature(expected)
                if case_passed:
                    passed += 1
                    print(f"PASS  {case['id']}")
                    if verbose:
                        print(f"      sql: {case['reference_sql']}")
                else:
                    print_failure(
                        case,
                        expected=expected,
                        actual=actual,
                        sql=case["reference_sql"],
                    )

        records.append(
            _record(
                case,
                passed=case_passed,
                latency_ms=(time.perf_counter() - started) * 1000,
                sql=case["reference_sql"],
                error=error,
            )
        )

    return _summary(passed, len(cases), records)


def run_agent(
    cases: list[dict],
    db_path: Path,
    *,
    verbose: bool,
    delay: float,
    records: list[dict] | None = None,
) -> int:
    print(f"Mode: full agent\nDatabase: {db_path}\n")
    app = build_graph()
    passed = 0
    records = records if records is not None else []

    for index, case in enumerate(cases):
        started = time.perf_counter()
        case_passed = False
        case_sql = ""
        case_error = ""
        try:
            state = app.invoke(
                {"user_question": case["question"], "db_path": str(db_path)}
            )
            raw_result = field(state, "sql_query_execution_result") or "{}"
            result = json.loads(raw_result)
            actual = rows_from_result(result)
            expected = [tuple(row) for row in case["expected"]]
            sql = str(field(state, "generated_sql_query"))
            sql_error = str(field(state, "sql_error"))
            is_safe = str(field(state, "is_safe"))

            case_sql = sql
            error = ""
            if is_safe != "Yes":
                error = f"query rejected: {field(state, 'safety_reason')}"
            elif sql_error:
                error = sql_error
            case_error = error

            if not error and _signature(actual) == _signature(expected):
                case_passed = True
                passed += 1
                print(f"PASS  {case['id']}")
                if verbose:
                    print(f"      sql: {sql}")
            else:
                print_failure(
                    case,
                    expected=expected,
                    actual=actual,
                    sql=sql,
                    error=error,
                )
        except Exception as exc:  # keep the run going when one case fails
            case_error = str(exc)
            print_failure(case, expected=case["expected"], actual=[], error=str(exc))

        records.append(
            _record(
                case,
                passed=case_passed,
                latency_ms=(time.perf_counter() - started) * 1000,
                sql=case_sql,
                error=case_error,
            )
        )

        if delay and index < len(cases) - 1:
            time.sleep(delay)

    return _summary(passed, len(cases), records)


def _record(
    case: dict,
    *,
    passed: bool,
    latency_ms: float = 0.0,
    sql: str = "",
    error: str = "",
) -> dict:
    """Build the per-case record used by the summary and the JSON report."""
    return {
        "id": case.get("id", "?"),
        "category": case.get("category", "uncategorized"),
        "difficulty": case.get("difficulty", "unknown"),
        "passed": passed,
        "latency_ms": round(latency_ms, 1),
        "sql": sql,
        "error": error,
    }


def _write_json_report(records: list[dict], path: Path) -> None:
    """Write the per-case records to a JSON report."""
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[report] Wrote {len(records)} case(s) to {path}")


def _print_breakdown(records: list[dict], key: str) -> None:
    """Print the pass rate per category or per difficulty."""
    totals: dict[str, list[int]] = {}
    for record in records:
        bucket = totals.setdefault(record.get(key) or "unknown", [0, 0])
        bucket[1] += 1
        if record["passed"]:
            bucket[0] += 1

    if not totals:
        return

    print(f"\nBy {key}:")
    for name in sorted(totals):
        ok, count = totals[name]
        print(f"  {name:<12} {ok}/{count} ({ok / count:.0%})")


def _summary(passed: int, total: int, records: list[dict]) -> int:
    if total == 0:
        print("No eval cases selected.")
        return 2
    print(f"\n{passed}/{total} passed ({passed / total:.0%})")
    _print_breakdown(records, "category")
    _print_breakdown(records, "difficulty")
    return 0 if passed == total else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Run reference SQL directly instead of the agent (no API key needed).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N cases.",
    )
    parser.add_argument(
        "--id",
        default=None,
        help="Only run the case with this id.",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite database to evaluate against (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between agent calls (default: 0.5).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print SQL for passing cases too.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Write a JSON report of the run (per case: result, latency, SQL).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = load_cases()

    if args.id:
        cases = [case for case in cases if case["id"] == args.id]
        if not cases:
            print(f"No eval case with id {args.id!r}.", file=sys.stderr)
            return 2
    if args.limit is not None:
        cases = cases[: args.limit]

    db_path = Path(args.db).expanduser().resolve()
    if not db_path.exists():
        init_sample_db(db_path)
        print(f"[init] Created sample database at {db_path}\n", file=sys.stderr)

    records: list[dict] = []

    if args.fixed:
        exit_code = run_fixed(cases, db_path, verbose=args.verbose, records=records)
    else:
        exit_code = run_agent(
            cases, db_path, verbose=args.verbose, delay=args.delay, records=records
        )

    if args.json_out:
        _write_json_report(records, Path(args.json_out))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

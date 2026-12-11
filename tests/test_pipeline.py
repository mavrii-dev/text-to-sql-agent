"""Offline tests for the text-to-SQL pipeline.

The LLM is replaced with a deterministic stub, so these run without a Groq key
or network access:

    .venv/bin/python tests/test_pipeline.py
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import build_graph  # noqa: E402
from agents.sql_analyst import execute_sql  # noqa: E402
from main import ask  # noqa: E402
from models.schema import AgentSchema  # noqa: E402
from tests.fake_llm import FakeLLM  # noqa: E402
from utils.database import (  # noqa: E402
    check_sql_safety,
    connect,
    execute_query,
    format_result_for_prompt,
    get_db_schema,
    init_sample_db,
)
from utils.llm_pick import (  # noqa: E402
    DEFAULT_MODELS,
    pick_llm,
    resolve_model,
    sql_model_level,
)


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        init_sample_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def run_graph(self, sql_responses: list[str]) -> tuple[dict, FakeLLM]:
        fake = FakeLLM(sql_responses)
        with patch("agents.sql_analyst.pick_llm", side_effect=lambda level: fake):
            app = build_graph()
            result = app.invoke(
                {
                    "user_question": "How many customers are there?",
                    "db_path": str(self.db_path),
                }
            )
        return result, fake

    def test_happy_path(self) -> None:
        result, fake = self.run_graph(
            ["SELECT COUNT(*) AS customer_count FROM customers;"]
        )

        self.assertEqual(result["is_safe"], "Yes")
        self.assertEqual(result["sql_attempts"], 1)
        self.assertEqual(result["sql_error"], "")
        self.assertEqual(result["final_answer"], "There are 8 customers.")
        self.assertEqual(fake.sql_calls, 1)
        self.assertIn("customer_count", result["sql_query_execution_result"])

    def test_unsafe_sql_is_refused_and_database_untouched(self) -> None:
        result, fake = self.run_graph(["DROP TABLE customers;"])

        self.assertEqual(result["is_safe"], "No")
        self.assertIn("read-only", result["final_answer"])
        self.assertEqual(result["sql_attempts"], 3)
        self.assertEqual(fake.sql_calls, 3)

        with closing(connect(self.db_path)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        self.assertEqual(count, 8)

    def test_unsafe_sql_is_retried_and_then_succeeds(self) -> None:
        result, fake = self.run_graph(
            [
                "DROP TABLE customers;",
                "SELECT COUNT(*) AS customer_count FROM customers;",
            ]
        )

        self.assertEqual(result["sql_attempts"], 2)
        self.assertEqual(result["is_safe"], "Yes")
        self.assertEqual(result["sql_error"], "")
        self.assertEqual(result["final_answer"], "There are 8 customers.")
        self.assertEqual(fake.sql_calls, 2)
        self.assertIn("was rejected", fake.prompts[-2])

    def test_repeated_unsafe_sql_stops_after_three_attempts(self) -> None:
        result, fake = self.run_graph(["DELETE FROM customers;"])

        self.assertEqual(result["sql_attempts"], 3)
        self.assertEqual(result["is_safe"], "No")
        self.assertIn("read-only", result["final_answer"])
        self.assertEqual(fake.sql_calls, 3)

    def test_empty_response_is_retried(self) -> None:
        result, fake = self.run_graph(
            [
                "",
                "SELECT COUNT(*) AS customer_count FROM customers;",
            ]
        )

        self.assertEqual(result["sql_attempts"], 2)
        self.assertEqual(result["is_safe"], "Yes")
        self.assertEqual(result["sql_error"], "")
        self.assertEqual(result["final_answer"], "There are 8 customers.")
        self.assertEqual(fake.sql_calls, 2)
        self.assertIn("was rejected", fake.prompts[-2])

    def test_execute_sql_revalidates_before_running(self) -> None:
        """A statement that fails the second check is never executed."""
        checks = {"count": 0}

        def flaky_check(sql: str) -> tuple[bool, str]:
            checks["count"] += 1
            if checks["count"] == 1:
                return True, "Read-only SELECT query."
            return False, "forced failure"

        fake = FakeLLM(["SELECT COUNT(*) AS customer_count FROM customers;"])
        with (
            patch("agents.sql_analyst.pick_llm", side_effect=lambda level: fake),
            patch("agents.sql_analyst.check_sql_safety", side_effect=flaky_check),
            patch("agents.sql_analyst.execute_query") as mock_execute,
        ):
            app = build_graph()
            result = app.invoke(
                {
                    "user_question": "How many customers are there?",
                    "db_path": str(self.db_path),
                }
            )

        mock_execute.assert_not_called()
        self.assertEqual(result["is_safe"], "No")
        self.assertIn("read-only", result["final_answer"])

    def test_failed_sql_retries_with_error_feedback(self) -> None:
        result, fake = self.run_graph(
            [
                "SELECT * FROM missing_table;",
                "SELECT COUNT(*) AS customer_count FROM customers;",
            ]
        )

        self.assertEqual(result["sql_attempts"], 2)
        self.assertEqual(result["sql_error"], "")
        self.assertEqual(result["is_safe"], "Yes")
        self.assertEqual(result["final_answer"], "There are 8 customers.")
        self.assertEqual(fake.sql_calls, 2)
        self.assertIn("no such table: missing_table", fake.prompts[-2])


class SampleDbTest(unittest.TestCase):
    """Seeding behaviour of the sample database."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "sample.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def add_customer(self, customer_id: int = 99) -> None:
        with closing(connect(self.db_path, read_only=False)) as conn:
            conn.execute(
                "INSERT INTO customers (id, name, email, country, signup_date) "
                "VALUES (?, ?, ?, ?, ?)",
                (customer_id, "Zoe Test", "zoe@example.com", "Nowhere", "2024-01-01"),
            )
            conn.commit()

    def test_init_creates_and_seeds_the_database(self) -> None:
        init_sample_db(self.db_path)

        with closing(connect(self.db_path)) as conn:
            customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        self.assertEqual(customers, 8)
        self.assertEqual(orders, 17)

    def test_force_rebuilds_a_partially_seeded_database(self) -> None:
        init_sample_db(self.db_path)
        self.add_customer()

        init_sample_db(self.db_path, force=True)

        with closing(connect(self.db_path)) as conn:
            names = [row[0] for row in conn.execute("SELECT name FROM customers")]
            orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        self.assertEqual(len(names), 8)
        self.assertNotIn("Zoe Test", names)
        self.assertEqual(orders, 17)

    def test_without_force_existing_rows_are_kept(self) -> None:
        init_sample_db(self.db_path)
        self.add_customer()

        init_sample_db(self.db_path)

        with closing(connect(self.db_path)) as conn:
            customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        self.assertEqual(customers, 9)


class CliDebugTest(unittest.TestCase):
    """--debug must surface the traceback instead of a short message."""

    class FailingApp:
        """An app stub that always fails."""

        def invoke(self, payload: dict) -> dict:
            raise ValueError("boom")

    def test_debug_reraises_the_failure(self) -> None:
        with self.assertRaises(ValueError):
            ask(self.FailingApp(), "How many customers?", Path("db.db"), debug=True)

    def test_without_debug_the_failure_is_reported(self) -> None:
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            exit_code = ask(self.FailingApp(), "How many customers?", Path("db.db"))

        self.assertEqual(exit_code, 1)
        self.assertIn("Agent run failed", stderr.getvalue())


class FormatResultTest(unittest.TestCase):
    """The result handed to the model has to stay valid JSON."""

    def test_short_result_is_unchanged(self) -> None:
        result = {
            "columns": ["n"],
            "rows": [{"n": 1}],
            "row_count": 1,
            "truncated": False,
            "error": "",
        }

        text = format_result_for_prompt(result)

        self.assertEqual(json.loads(text)["rows"], [{"n": 1}])
        self.assertFalse(json.loads(text)["truncated"])

    def test_long_result_is_cut_at_a_row_boundary(self) -> None:
        rows = [{"n": index, "label": "x" * 50} for index in range(100)]
        result = {
            "columns": ["n", "label"],
            "rows": rows,
            "row_count": 100,
            "truncated": False,
            "error": "",
        }

        text = format_result_for_prompt(result, max_chars=500)
        payload = json.loads(text)

        self.assertLessEqual(len(text), 500)
        self.assertTrue(payload["truncated"])
        self.assertLess(len(payload["rows"]), 100)
        self.assertEqual(payload["row_count"], 100)
        self.assertIn("more rows truncated", payload["note"])
        self.assertEqual(payload["rows"][0], rows[0])

    def test_error_results_are_reported_as_text(self) -> None:
        self.assertEqual(
            format_result_for_prompt({"error": "boom"}),
            "SQL error: boom",
        )


class LlmPickTest(unittest.TestCase):
    """Model selection has to be configurable without editing the code."""

    def test_default_model_is_used_without_an_override(self) -> None:
        self.assertEqual(resolve_model("low"), DEFAULT_MODELS["low"])
        self.assertEqual(resolve_model("medium"), DEFAULT_MODELS["medium"])

    def test_env_overrides_the_model(self) -> None:
        with patch.dict(os.environ, {"GROQ_MODEL_MEDIUM": "custom/model"}):
            self.assertEqual(resolve_model("medium"), "custom/model")

    def test_sql_level_defaults_to_medium_and_accepts_an_override(self) -> None:
        self.assertEqual(sql_model_level(), "medium")

        with patch.dict(os.environ, {"GROQ_SQL_MODEL_LEVEL": "high"}):
            self.assertEqual(sql_model_level(), "high")

    def test_unknown_level_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_model("enormous")

    def test_missing_api_key_is_reported(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("GROQ_API_KEY", None)
            with self.assertRaises(RuntimeError):
                pick_llm("low")


class SchemaTest(unittest.TestCase):
    """The schema description has to help the model write exact filters."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        init_sample_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_low_cardinality_columns_get_value_hints(self) -> None:
        schema = get_db_schema(self.db_path)

        self.assertIn('VALUES "status"', schema)
        self.assertIn("'completed'", schema)
        self.assertIn('VALUES "category"', schema)
        self.assertIn("'Electronics'", schema)

    def test_free_text_and_numeric_columns_are_not_listed(self) -> None:
        schema = get_db_schema(self.db_path)

        self.assertNotIn('VALUES "name"', schema)
        self.assertNotIn('VALUES "email"', schema)
        self.assertNotIn('VALUES "unit_price"', schema)
        self.assertNotIn('VALUES "quantity"', schema)

    def test_large_tables_are_not_scanned_for_value_hints(self) -> None:
        """The lookup is a per-column scan, so big tables are skipped."""
        with patch("utils.database.MAX_VALUE_HINT_ROWS", 1):
            schema = get_db_schema(self.db_path)

        self.assertNotIn("VALUES", schema)
        self.assertIn('TABLE "customers"', schema)


class ExecuteSqlGuardTest(unittest.TestCase):
    """execute_sql must re-check the statement before running it."""

    def state(self) -> AgentSchema:
        return AgentSchema(
            user_question="How many customers are there?",
            generated_sql_query="SELECT COUNT(*) FROM customers",
        )

    def test_unsafe_query_is_never_executed(self) -> None:
        with patch(
            "agents.sql_analyst.check_sql_safety", return_value=(False, "nope")
        ), patch("agents.sql_analyst.execute_query") as mock_execute:
            update = execute_sql(self.state())

        mock_execute.assert_not_called()
        self.assertEqual(update["sql_error"], "safety check failed: nope")
        self.assertIn("safety check failed", update["sql_query_execution_result"])

    def test_safe_query_is_executed(self) -> None:
        payload = {
            "columns": ["customer_count"],
            "rows": [{"customer_count": 8}],
            "row_count": 1,
            "truncated": False,
            "error": "",
        }

        with patch(
            "agents.sql_analyst.check_sql_safety", return_value=(True, "ok")
        ), patch(
            "agents.sql_analyst.execute_query", return_value=payload
        ) as mock_execute:
            update = execute_sql(self.state())

        mock_execute.assert_called_once()
        self.assertEqual(update["sql_error"], "")


class ReadOnlyConnectionTest(unittest.TestCase):
    """The read-only connection is the last line of defence."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        init_sample_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_the_database_itself_rejects_writes(self) -> None:
        """Even a statement that skips check_sql_safety cannot write."""
        for sql in (
            "DELETE FROM customers",
            "UPDATE customers SET name = 'x'",
            "DROP TABLE customers",
            "INSERT INTO customers VALUES (99, 'Z', 'z@e.com', 'X', '2024-01-01')",
        ):
            with self.subTest(sql=sql):
                result = execute_query(sql, self.db_path)
                self.assertIn("readonly", result["error"].lower())

        with closing(connect(self.db_path)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        self.assertEqual(count, 8)


class QueryTimeoutTest(unittest.TestCase):
    """A slow statement must not be able to hang the agent."""

    SLOW_SQL = (
        "WITH RECURSIVE counter(x) AS (SELECT 1 UNION ALL "
        "SELECT x + 1 FROM counter WHERE x < 20000000) "
        "SELECT COUNT(*) FROM counter"
    )

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        init_sample_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_slow_query_is_aborted(self) -> None:
        result = execute_query(self.SLOW_SQL, self.db_path, timeout_s=0.25)

        self.assertIn("timed out", result["error"])
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["row_count"], 0)

    def test_fast_query_is_unaffected(self) -> None:
        result = execute_query("SELECT COUNT(*) FROM customers", self.db_path)

        self.assertEqual(result["error"], "")
        self.assertEqual(result["rows"], [{"COUNT(*)": 8}])


class SafetyTest(unittest.TestCase):
    def test_allows_select_and_with(self) -> None:
        self.assertTrue(check_sql_safety("SELECT * FROM customers")[0])
        self.assertTrue(
            check_sql_safety("WITH t AS (SELECT 1) SELECT * FROM t")[0]
        )
        self.assertTrue(check_sql_safety("```sql\nSELECT 1;\n```")[0])

    def test_rejects_writes_and_multiple_statements(self) -> None:
        for sql in (
            "DELETE FROM customers",
            "UPDATE customers SET name = 'x'",
            "DROP TABLE customers",
            "CREATE TABLE x (id INTEGER)",
            "SELECT 1; DROP TABLE customers",
            "PRAGMA table_info(customers)",
        ):
            with self.subTest(sql=sql):
                is_safe, reason = check_sql_safety(sql)
                self.assertFalse(is_safe)
                self.assertTrue(reason)

    def test_allows_keywords_inside_string_literals(self) -> None:
        for sql in (
            "SELECT * FROM customers WHERE name = 'Delete Me'",
            "SELECT 'update' AS action",
            "SELECT 'drop table' AS msg",
        ):
            with self.subTest(sql=sql):
                is_safe, reason = check_sql_safety(sql)
                self.assertTrue(is_safe, reason)

    def test_ignores_keywords_inside_comments(self) -> None:
        for sql in (
            "-- delete everything\nSELECT 1",
            "SELECT 1 /* drop table customers */",
            "SELECT 1 -- drop table customers",
        ):
            with self.subTest(sql=sql):
                is_safe, reason = check_sql_safety(sql)
                self.assertTrue(is_safe, reason)

    def test_semicolon_inside_a_literal_is_not_a_second_statement(self) -> None:
        is_safe, reason = check_sql_safety("SELECT 'a;b' AS label FROM notes")
        self.assertTrue(is_safe, reason)

    def test_still_rejects_dangerous_statements(self) -> None:
        for sql in (
            "DELETE FROM customers",
            "SELECT 1; DROP TABLE customers",
            "PRAGMA table_info(x)",
            "CREATE TABLE x (id INTEGER)",
            "UPDATE customers SET name = 'x'",
            "DROP TABLE customers",
        ):
            with self.subTest(sql=sql):
                is_safe, reason = check_sql_safety(sql)
                self.assertFalse(is_safe)
                self.assertTrue(reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)

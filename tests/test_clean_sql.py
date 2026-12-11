"""Unit tests for :func:`utils.database.clean_sql`.

`clean_sql` has to survive whatever the model emits: a markdown fence,
prose around the query, or both.  Only the statement itself may reach the
safety checker.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.database import clean_sql  # noqa: E402


class CleanSqlTest(unittest.TestCase):
    """Extraction of a single statement from noisy LLM output."""

    def test_fenced_block_with_sql_tag(self) -> None:
        self.assertEqual(clean_sql("```sql\nSELECT 1\n```"), "SELECT 1")

    def test_fenced_block_without_tag(self) -> None:
        self.assertEqual(clean_sql("```\nSELECT 1\n```"), "SELECT 1")

    def test_prose_preamble_before_select(self) -> None:
        self.assertEqual(
            clean_sql("Sure! Here's the query:\nSELECT COUNT(*) FROM customers"),
            "SELECT COUNT(*) FROM customers",
        )

    def test_prose_preamble_before_with(self) -> None:
        self.assertEqual(
            clean_sql("Let me check that.\nWITH t AS (SELECT 1) SELECT * FROM t"),
            "WITH t AS (SELECT 1) SELECT * FROM t",
        )

    def test_trailing_prose_after_fence_is_dropped(self) -> None:
        self.assertEqual(
            clean_sql("```sql\nSELECT 1\n```\nThis query counts the rows."),
            "SELECT 1",
        )

    def test_prose_before_and_after_fence(self) -> None:
        self.assertEqual(
            clean_sql("Here you go:\n```sql\nSELECT 2\n```\nEnjoy!"),
            "SELECT 2",
        )

    def test_empty_input(self) -> None:
        self.assertEqual(clean_sql(""), "")
        self.assertEqual(clean_sql("   \n  "), "")

    def test_prose_without_any_sql(self) -> None:
        self.assertEqual(clean_sql("I am not sure how to answer that."), "")

    def test_semicolons_inside_string_literals_are_kept(self) -> None:
        self.assertEqual(
            clean_sql("SELECT 'a;b;c' AS label FROM notes;"),
            "SELECT 'a;b;c' AS label FROM notes",
        )

    def test_single_trailing_semicolon_is_stripped(self) -> None:
        self.assertEqual(clean_sql("SELECT 1;"), "SELECT 1")
        self.assertEqual(clean_sql("```sql\nSELECT 1;\n```"), "SELECT 1")


if __name__ == "__main__":
    unittest.main(verbosity=2)

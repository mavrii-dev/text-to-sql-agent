"""Offline regression test for the agent path.

Every eval case carries the SQL that is expected to answer it, so the whole
graph can be driven with a scripted LLM: curation, SQL generation, the
safety check, execution, and the answer step.  The comparison uses the same
row-signature logic as the eval harness, which keeps the fixture and the
agent path regression-protected in CI without an API key.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.graph import build_graph  # noqa: E402
from evals.run_evals import _signature, load_cases, rows_from_result  # noqa: E402
from tests.fake_llm import FakeLLM  # noqa: E402
from utils.database import init_sample_db  # noqa: E402


class AgentEvalTest(unittest.TestCase):
    """Every eval case has to survive the graph with its scripted SQL."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "sample.db"
        init_sample_db(self.db_path)
        self.cases = load_cases()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_every_case_returns_the_expected_rows(self) -> None:
        sql_by_question = {
            case["question"]: case["reference_sql"] for case in self.cases
        }
        fake = FakeLLM(sql_by_question=sql_by_question, answer="Scripted answer.")

        with patch("agents.sql_analyst.pick_llm", side_effect=lambda level: fake):
            app = build_graph()
            for case in self.cases:
                with self.subTest(case=case["id"]):
                    state = app.invoke(
                        {
                            "user_question": case["question"],
                            "db_path": str(self.db_path),
                        }
                    )

                    self.assertEqual(state["is_safe"], "Yes")
                    self.assertEqual(state["sql_error"], "")
                    self.assertEqual(state["sql_attempts"], 1)
                    self.assertEqual(state["final_answer"], "Scripted answer.")

                    result = json.loads(state["sql_query_execution_result"] or "{}")
                    actual = rows_from_result(result)
                    expected = [tuple(row) for row in case["expected"]]
                    self.assertEqual(_signature(actual), _signature(expected))

    def test_the_whole_fixture_is_covered(self) -> None:
        self.assertEqual(len(self.cases), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)

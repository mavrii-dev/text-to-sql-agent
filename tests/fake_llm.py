"""A deterministic LLM stub shared by the offline test modules.

The stub never talks to the network.  It replays scripted answers for the
SQL-generation step and canned text for the other two steps, so the whole
graph can be exercised without a Groq key.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

CURATE_MARKER = "You rewrite"
SQL_MARKER = "You are a senior SQLite analyst"
ANSWER_MARKER = "You are a data analyst"

_USER_QUESTION = re.compile(r"User question:\s*(.+?)(?:\n|$)", re.DOTALL)
_LABELED_QUESTION = re.compile(r"Question:\s*(.+?)(?:\n|$)", re.DOTALL)


class FakeLLM:
    """Return scripted SQL responses and canned text for the other steps.

    Two scripting modes are supported:

    * sql_responses is a list consumed one entry per SQL-generation call;
      the last entry is repeated once the list is exhausted.
    * sql_by_question maps a question to its SQL, which lets the eval
      harness answer every case with the SQL it expects.
    """

    def __init__(
        self,
        sql_responses: list[str] | None = None,
        *,
        sql_by_question: dict[str, str] | None = None,
        curated_question: str = "",
        answer: str = "There are 8 customers.",
    ) -> None:
        self.sql_responses = list(sql_responses or [])
        self.sql_by_question = dict(sql_by_question or {})
        self.curated_question = curated_question
        self.answer = answer
        self.sql_calls = 0
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        if prompt.startswith(CURATE_MARKER):
            return SimpleNamespace(content=self._curated(prompt))
        if SQL_MARKER in prompt:
            return SimpleNamespace(content=self._sql(prompt))
        if ANSWER_MARKER in prompt:
            return SimpleNamespace(content=self.answer)
        raise AssertionError(f"Unexpected prompt: {prompt[:100]!r}")

    def _curated(self, prompt: str) -> str:
        if self.curated_question:
            return self.curated_question
        match = _USER_QUESTION.search(prompt)
        return match.group(1).strip() if match else ""

    def _sql(self, prompt: str) -> str:
        self.sql_calls += 1
        if self.sql_by_question:
            match = _LABELED_QUESTION.search(prompt)
            question = match.group(1).strip() if match else ""
            return self.sql_by_question.get(question, "")
        index = min(self.sql_calls - 1, len(self.sql_responses) - 1)
        return self.sql_responses[index] if self.sql_responses else ""

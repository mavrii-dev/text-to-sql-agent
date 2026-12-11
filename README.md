# Text-to-SQL Agent

[![tests](https://github.com/mavrii-dev/text-to-sql-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/mavrii-dev/text-to-sql-agent/actions/workflows/tests.yml)

A small text-to-SQL analytics agent built with **LangGraph**, **LangChain**, and
**Groq**. Ask a plain-English question; the agent inspects a SQLite database,
writes a read-only SQL query, executes it, and explains the result.

## Pipeline

```
START
  │
  ▼
curate_question      rewrite the question for clarity
  │
  ▼
build_context        introspect tables/columns/FKs/value hints into context
  │
  ▼
generate_sql         LLM writes one SQLite SELECT query
  │
  ▼
validate_sql         reject anything that is not a single read-only statement
  │
  ├── rejected & attempts < 3 ──► generate_sql (retry with the reason)
  │
  ▼
execute_sql          re-check the SQL, then run it read-only
  │
  ├── error & attempts < 3 ────► generate_sql (retry with error feedback)
  │
  ▼
generate_answer      summarise the result in plain English ──► END
```

The three generation attempts are a single shared budget: a query that is
rejected for safety and a query that fails at execution both retry from
`generate_sql`, with the reason fed back to the model.

## Quick start

```bash
uv sync

cp .env.example .env
# edit .env and add your key from https://console.groq.com/keys

# create + seed the sample e-commerce database, then ask a question
uv run python main.py --init-db --show-sql \
  "Which countries have the highest total completed order value?"

# interactive mode
uv run python main.py
```

You can also use the existing virtualenv directly:

```bash
.venv/bin/python main.py --init-db "How many customers are there?"
```

### CLI options

| Option | Description |
|---|---|
| `--db PATH` | Use a different SQLite database |
| `--init-db` | Rebuild the sample database at `data/sample.db` from scratch |
| `--no-force-init` | With `--init-db`, keep the existing rows instead of rebuilding |
| `--show-sql` | Print the generated SQL and safety verdict |
| `--show-result` | Print the raw JSON query result |
| `--debug` | Show the full traceback when the agent fails |

If the database file is missing, the sample database is created automatically.
The agent works with any SQLite file; columns and foreign keys are introspected
at runtime.

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | yes | Groq API key |
| `GROQ_MODEL_LOW` | no | Model for question curation and answer formatting |
| `GROQ_MODEL_MEDIUM` | no | Model for SQL generation |
| `GROQ_MODEL_HIGH` | no | Stronger model, selected with `GROQ_SQL_MODEL_LEVEL` |
| `GROQ_SQL_MODEL_LEVEL` | no | Capability level that writes the SQL |

## Sample questions

- How many customers are there?
- Which countries have the highest total completed order value?
- What are the top three best-selling products by quantity?
- Show monthly revenue for 2024.
- Which customers have never placed an order?

## Safety model

The agent is **read-only**, enforced in three independent layers:

1. `check_sql_safety()` allows only a single `SELECT`/`WITH` statement and
   rejects DML/DDL keywords and multi-statement strings.  The scan ignores
   string literals and comments, so `WHERE name = 'Delete Me'` is a filter,
   not a `DELETE`.
2. The check runs again inside `execute_sql`, so a future rewiring of the
   graph cannot skip it.
3. The SQLite connection uses `mode=ro`, so the database cannot be modified
   even if the first two layers are bypassed.

Results are capped at 100 rows, each statement is bounded by a 5 second
wall-clock timeout, and the generated SQL is retried up to three times with
the failure reason fed back to the model.

## Project layout

```
main.py                 CLI (single question or interactive REPL)
agents/
  graph.py              LangGraph nodes, edges, conditional routing
  sql_analyst.py        Node implementations and prompts
models/
  schema.py             Pydantic graph state
utils/
  database.py           sample DB, schema introspection, safety, execution
  llm_pick.py           Groq model selection by capability level
tests/
  fake_llm.py           shared, deterministic LLM stub
  test_pipeline.py      offline pipeline tests
  test_clean_sql.py     SQL extraction tests
  test_agent_eval.py    agent path over the eval fixture, without an API key
evals/
  questions.json        20 questions with reference SQL, gold rows, and tags
  run_evals.py          execution-accuracy harness (fixed or agent mode)
.github/workflows/
  tests.yml             CI: offline tests, stubbed agent eval, lint
```

## Tests and evaluation

**Unit tests** stub out Groq, so they need no API key or network access:

```bash
# everything
uv run python -m unittest discover -s tests -t . -v

# or one module at a time
uv run python tests/test_pipeline.py
uv run python tests/test_clean_sql.py
uv run python tests/test_agent_eval.py
```

`tests/test_agent_eval.py` runs every eval case through the real graph with a
scripted LLM that replays the reference SQL, so the agent path is
regression-protected in CI without an API key.

**Linting and type checking**:

```bash
uv run ruff check .
uv run mypy .
```

**Evaluation** runs 20 questions against the sample database and compares the
agent's result rows with a reference query. Row order and column aliases are
ignored; values are compared with floats rounded to two decimals.  Both modes
print a breakdown per category and per difficulty.

```bash
# Validate the eval fixture and reference SQL (no LLM, used by CI)
uv run python evals/run_evals.py --fixed

# Score the real agent (requires GROQ_API_KEY)
uv run python evals/run_evals.py

# Debug a single case, or run only the first five
uv run python evals/run_evals.py --id top_country_revenue --verbose
uv run python evals/run_evals.py --limit 5

# Machine-readable report: id, category, difficulty, passed, latency, SQL
uv run python evals/run_evals.py --json-out report.json
```

The reference fixture is 20/20 in CI. A full agent run scored **20/20** on the
bundled database at the time of writing; results can vary with the model.

CI (`.github/workflows/tests.yml`) runs the offline tests, the stubbed agent
eval, the fixed eval, ruff, and mypy on Python 3.12 and 3.13, so no API key
is stored in GitHub.

## Notes

- The sample database is generated at `data/sample.db` and is git-ignored.
- `--init-db` rebuilds the four sample tables from scratch; pass
  `--no-force-init` to keep the rows that are already there.
- `.env` is git-ignored. Never commit a real API key; use `.env.example` as
  the template and rotate any key that has been exposed.
- This is a demo, not a hardened production service: there is no auth and no
  per-user isolation.

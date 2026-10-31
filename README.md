# Data Agent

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
build_context        introspect tables/columns/FKs into prompt context
  │
  ▼
generate_sql         LLM writes one SQLite SELECT query
  │
  ▼
validate_sql         reject anything that is not a single read-only statement
  │
  ├── unsafe ──────────────► handle_unsafe ──► END
  │
  ▼
execute_sql          run on a read-only connection
  │
  ├── error & attempts < 3 ─► generate_sql (retry with error feedback)
  │
  ▼
generate_answer      summarise the result in plain English ──► END
```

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
| `--init-db` | Create/seed the sample database at `data/sample.db` |
| `--show-sql` | Print the generated SQL and safety verdict |
| `--show-result` | Print the raw JSON query result |

If the database file is missing, the sample database is created automatically.
The agent works with any SQLite file; columns and foreign keys are introspected
at runtime.

## Sample questions

- How many customers are there?
- Which countries have the highest total completed order value?
- What are the top three best-selling products by quantity?
- Show monthly revenue for 2024.
- Which customers have never placed an order?

## Safety model

The agent is **read-only**, enforced in two independent layers:

1. `check_sql_safety()` allows only a single `SELECT`/`WITH` statement and
   rejects DML/DDL keywords and multi-statement strings.
2. The SQLite connection uses `mode=ro`, so the database cannot be modified
   even if the first layer is bypassed.

Results are capped at 100 rows and the generated SQL is retried up to three
times with the database error fed back to the model.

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
  test_pipeline.py      offline tests with a fake LLM
```

## Tests

The tests stub out Groq, so they need no API key or network access:

```bash
.venv/bin/python tests/test_pipeline.py
```

## Notes

- The sample database is generated at `data/sample.db` and is git-ignored.
- `.env` is git-ignored. Never commit a real API key; use `.env.example` as
  the template and rotate any key that has been exposed.
- This is a demo, not a hardened production service: there is no auth, no
  query timeout, and no per-user isolation.

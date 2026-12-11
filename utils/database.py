"""SQLite helpers: sample database, schema introspection, and safe execution.

The agent is strictly read-only.  Safety is enforced three times:

1. :func:`check_sql_safety` rejects anything that is not a single SELECT/WITH
   statement before it reaches the database.
2. The check runs again in the ``execute_sql`` node, so a rewired graph
   cannot skip it.
3. The connection is opened with SQLite's ``mode=ro`` URI, so even a mistake in
   the checker cannot mutate the database.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sample.db"

MAX_RESULT_ROWS = 100

# Wall-clock budget for a single statement and how often SQLite checks it.
DEFAULT_QUERY_TIMEOUT_S = 5.0
_PROGRESS_INTERVAL = 1000

# A column is described with its possible values when it has few distinct
# ones.  Above this count the column is too varied to be worth listing.
MAX_VALUE_HINT_DISTINCT = 12
# Average value length above which a column counts as free text.
_MAX_VALUE_HINT_LENGTH = 10
# Tables larger than this are not scanned for value hints: the lookup is
# a per-column scan, and a table that big rarely has a low-cardinality
# column worth listing.
MAX_VALUE_HINT_ROWS = 10_000

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|"
    r"pragma|vacuum|truncate|grant|revoke|begin|commit|rollback|reindex|"
    r"analyze)\b",
    re.IGNORECASE,
)

# String literals, quoted names and comments are blanked out before the
# keyword scan, so "WHERE name = 'Delete Me'" is not mistaken for a
# DELETE statement.  Each removed region becomes a single space so that
# neighbouring tokens cannot merge into one.
_SQL_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_SQL_QUOTED_NAME = re.compile(r'"(?:[^"]|"")*"')
_SQL_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_LINE_COMMENT = re.compile(r"--(?=[ \t\r\n]|$)[^\n]*")
_FENCE_BLOCK = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
_FENCE_INLINE = re.compile(r"```(.*?)```", re.DOTALL)
_SQL_KEYWORD_START = re.compile(r"\b(?:SELECT|WITH)\b", re.IGNORECASE)
_SQL_LINE_START = re.compile(r"^[ \t]*(?:SELECT|WITH)\b", re.IGNORECASE | re.MULTILINE)


def _fenced_content(text: str) -> str | None:
    """Return the body of the first fenced code block, if there is one."""
    match = _FENCE_BLOCK.search(text) or _FENCE_INLINE.search(text)
    return match.group(1) if match else None


def _strip_prose(text: str) -> str:
    """Drop everything that precedes the first SQL statement in the text."""
    match = _SQL_LINE_START.search(text) or _SQL_KEYWORD_START.search(text)
    return text[match.start() :].strip() if match else ""


def clean_sql(sql: str) -> str:
    """Extract a single SQL statement from raw LLM output.

    LLMs frequently wrap the query in a markdown fence or in prose ("Sure,
    here is the query: ...").  Only the statement itself is kept, so the
    safety checker and the database never see the surrounding chatter.
    """
    text = (sql or "").strip()
    if not text:
        return ""

    fenced = _fenced_content(text)
    candidates = [fenced] if fenced is not None else []
    candidates.append(text)

    for raw in candidates:
        candidate = _strip_prose(raw).strip()
        if candidate.endswith(";"):
            candidate = candidate[:-1].rstrip()
        candidate = candidate.strip()
        if candidate:
            return candidate
    return ""


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out string literals and comments before the keyword scan."""
    stripped = _SQL_STRING_LITERAL.sub(" ", sql)
    stripped = _SQL_QUOTED_NAME.sub(" ", stripped)
    stripped = _SQL_BLOCK_COMMENT.sub(" ", stripped)
    return _SQL_LINE_COMMENT.sub(" ", stripped)


def check_sql_safety(sql: str) -> tuple[bool, str]:
    """Return ``(is_safe, reason)`` for a candidate SQL statement.

    The scan ignores string literals and comments, so a filter such as
    ``name = 'Delete Me'`` is not mistaken for a DELETE statement, while a
    real ``DROP TABLE`` still is.  A semicolon inside a literal does not
    count as a second statement either.
    """
    cleaned = clean_sql(sql)

    if not cleaned:
        return False, "The generated SQL is empty."

    scanned = _strip_literals_and_comments(cleaned)

    if ";" in scanned:
        return False, "Multiple SQL statements are not allowed."

    keyword_match = _FORBIDDEN_KEYWORDS.search(scanned)
    if keyword_match is not None:
        keyword = keyword_match.group(1).upper()
        return False, f"Only read-only queries are allowed (found {keyword})."

    first_word = re.match(r"\s*([A-Za-z]+)", scanned)
    if not first_word or first_word.group(1).upper() not in {"SELECT", "WITH"}:
        return False, "Only SELECT or WITH queries are allowed."

    return True, "Read-only SELECT query."


def connect(
    db_path: str | Path = DEFAULT_DB_PATH, *, read_only: bool = True
) -> sqlite3.Connection:
    """Open a SQLite connection, read-only by default.

    The ``timeout`` below is SQLite's busy timeout: it only covers lock
    contention, not the cost of a statement.  Statement cost is bounded
    separately, by the progress handler installed in :func:`execute_query`.
    """
    path = Path(db_path).expanduser().resolve()

    if read_only:
        if not path.exists():
            raise FileNotFoundError(
                f"Database not found: {path}. Run `python main.py --init-db` first."
            )
        uri = f"file:{quote(path.as_posix())}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _quote_identifier(name: str) -> str:
    """Quote an identifier discovered from SQLite metadata."""
    return '"' + name.replace('"', '""') + '"'


def _is_numeric_column(declared_type: str) -> bool:
    """Return True for columns that hold numbers rather than text."""
    upper = (declared_type or "").upper()
    return any(
        token in upper
        for token in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC", "BLOB")
    )


def _value_hint(
    conn: sqlite3.Connection, table: str, column: sqlite3.Row, row_count: int
) -> str:
    """Return a VALUES hint line for a low-cardinality column.

    Listing the values a column can hold helps the model write exact
    filters.  Columns with many distinct values are skipped, and so are
    free-text columns such as names or e-mail addresses: either every row
    has its own value or the values are long strings.
    """
    if _is_numeric_column(column["type"]):
        return ""

    if row_count > MAX_VALUE_HINT_ROWS:
        return ""

    rows = conn.execute(
        f"SELECT DISTINCT {_quote_identifier(column['name'])} "
        f"FROM {_quote_identifier(table)} LIMIT {MAX_VALUE_HINT_DISTINCT + 1}"
    ).fetchall()

    if not rows or len(rows) > MAX_VALUE_HINT_DISTINCT:
        return ""

    values = [row[0] for row in rows if row[0] is not None]
    if not values or not all(isinstance(value, str) for value in values):
        return ""

    average_length = sum(len(value) for value in values) / len(values)
    if len(values) >= row_count and average_length > _MAX_VALUE_HINT_LENGTH:
        return ""

    rendered = ", ".join(f"'{value}'" for value in sorted(values))
    return f'  - VALUES "{column["name"]}" (distinct {len(values)}): {rendered}'


def get_db_schema(db_path: str | Path = DEFAULT_DB_PATH) -> str:
    """Describe tables, columns, foreign keys, row counts, and value hints."""
    with closing(connect(db_path)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]

        if not tables:
            return "The database contains no tables."

        lines: list[str] = []
        for table in tables:
            quoted = _quote_identifier(table)
            row_count = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            lines.append(f'TABLE "{table}" ({row_count} rows)')

            columns = list(conn.execute(f"PRAGMA table_info({quoted})"))
            for column in columns:
                suffix = " PRIMARY KEY" if column["pk"] else ""
                not_null = " NOT NULL" if column["notnull"] else ""
                lines.append(
                    f'  - "{column["name"]}" {column["type"]}{suffix}{not_null}'
                )

            for fk in conn.execute(f"PRAGMA foreign_key_list({quoted})"):
                lines.append(
                    f'  - FOREIGN KEY "{fk["from"]}" REFERENCES '
                    f'"{fk["table"]}"("{fk["to"]}")'
                )

            for column in columns:
                hint = _value_hint(conn, table, column, row_count)
                if hint:
                    lines.append(hint)

        return "\n".join(lines)


class QueryTimeout(Exception):
    """Raised by the progress handler when a statement runs out of time."""


def _timeout_message(timeout_s: float) -> str:
    """Return the user-facing message for a timed-out statement."""
    return f"query timed out after {timeout_s:g}s"


def _error_result(message: str) -> dict:
    """Return the standard result shape for a failed query."""
    return {
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
        "error": message,
    }


def execute_query(
    sql: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    max_rows: int = MAX_RESULT_ROWS,
    timeout_s: float = DEFAULT_QUERY_TIMEOUT_S,
) -> dict:
    """Execute a read-only query and return columns, rows, and any error.

    The statement is bounded by a wall-clock budget: SQLite calls the
    progress handler every few opcodes and the handler aborts the
    statement once the deadline has passed.
    """
    deadline = time.monotonic() + timeout_s
    timed_out = False

    def progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            raise QueryTimeout(_timeout_message(timeout_s))
        return 0

    try:
        with closing(connect(db_path, read_only=True)) as conn:
            conn.set_progress_handler(progress_handler, _PROGRESS_INTERVAL)
            try:
                cursor = conn.execute(sql)
                columns = [item[0] for item in cursor.description or []]
                rows = cursor.fetchmany(max_rows + 1)
            finally:
                conn.set_progress_handler(None, 0)
            truncated = len(rows) > max_rows
            return {
                "columns": columns,
                "rows": [dict(row) for row in rows[:max_rows]],
                "row_count": len(rows[:max_rows]),
                "truncated": truncated,
                "error": "",
            }
    except QueryTimeout as exc:
        return _error_result(str(exc))
    except sqlite3.Error as exc:
        if timed_out:
            return _error_result(_timeout_message(timeout_s))
        return _error_result(str(exc))


def format_result_for_prompt(result: dict, *, max_chars: int = 6000) -> str:
    """Serialize a query result for inclusion in an LLM prompt.

    A result that does not fit is cut at a row boundary, so the text stays
    valid JSON: trailing rows are dropped and the number of dropped rows is
    reported in a note.
    """
    if result.get("error"):
        return f"SQL error: {result['error']}"

    columns = result.get("columns", [])
    rows = result.get("rows", [])
    row_count = result.get("row_count", len(rows))

    payload: dict = {
        "columns": columns,
        "rows": rows,
        "row_count": row_count,
        "truncated": bool(result.get("truncated", False)),
    }
    text = json.dumps(payload, default=str, ensure_ascii=False)
    if len(text) <= max_chars:
        return text

    kept = len(rows)
    while kept > 0:
        kept -= 1
        dropped = len(rows) - kept
        candidate = {
            **payload,
            "rows": rows[:kept],
            "truncated": True,
            "note": f"... ({dropped} more rows truncated)",
        }
        text = json.dumps(candidate, default=str, ensure_ascii=False)
        if len(text) <= max_chars:
            return text

    # Even without rows the payload is too large: keep the header only.
    candidate = {
        "columns": columns,
        "rows": [],
        "row_count": row_count,
        "truncated": True,
        "note": f"... ({len(rows)} more rows truncated)",
    }
    return json.dumps(candidate, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Sample database
# ---------------------------------------------------------------------------

CUSTOMERS = [
    (1, "Alice Johnson", "alice@example.com", "United Kingdom", "2023-01-15"),
    (2, "Bruno Silva", "bruno@example.com", "Brazil", "2023-02-03"),
    (3, "Chen Wei", "chen@example.com", "China", "2023-02-21"),
    (4, "Diana Prince", "diana@example.com", "United States", "2023-03-10"),
    (5, "Ethan Brown", "ethan@example.com", "Canada", "2023-04-02"),
    (6, "Fatima Zahra", "fatima@example.com", "Morocco", "2023-04-19"),
    (7, "George Papadopoulos", "george@example.com", "Greece", "2023-05-07"),
    (8, "Hana Sato", "hana@example.com", "Japan", "2023-05-25"),
]

PRODUCTS = [
    (1, "Mechanical Keyboard", "Electronics", 89.99),
    (2, "Noise-Cancelling Headphones", "Electronics", 199.50),
    (3, "Standing Desk", "Furniture", 349.00),
    (4, "Ergonomic Chair", "Furniture", 275.25),
    (5, "USB-C Hub", "Electronics", 45.00),
    (6, "Desk Lamp", "Furniture", 32.50),
    (7, "Notebook Set", "Stationery", 12.75),
    (8, "Water Bottle", "Lifestyle", 18.99),
]

ORDER_STATUSES = ["completed", "completed", "shipped", "pending", "cancelled"]


# The four sample tables, in an order that respects foreign keys.
SAMPLE_TABLES = ("order_items", "orders", "products", "customers")


def init_sample_db(
    db_path: str | Path = DEFAULT_DB_PATH, *, force: bool = False
) -> Path:
    """Create and seed the sample e-commerce database.

    By default the tables are created when missing and seeded only when they
    are empty.  With force=True the four sample tables are dropped and
    rebuilt from scratch, which repairs a database left half-seeded by an
    earlier crash.
    """
    path = Path(db_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect(path, read_only=False)) as conn:
        if force:
            for table in SAMPLE_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {_quote_identifier(table)}")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                country TEXT NOT NULL,
                signup_date TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_price REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(id),
                order_date TEXT NOT NULL,
                status TEXT NOT NULL,
                total_amount REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS order_items (
                id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL REFERENCES orders(id),
                product_id INTEGER NOT NULL REFERENCES products(id),
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL
            );
            """
        )

        if conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]:
            conn.commit()
            return path

        conn.executemany(
            "INSERT INTO customers (id, name, email, country, signup_date) "
            "VALUES (?, ?, ?, ?, ?)",
            CUSTOMERS,
        )
        conn.executemany(
            "INSERT INTO products (id, name, category, unit_price) "
            "VALUES (?, ?, ?, ?)",
            PRODUCTS,
        )

        rng = random.Random(42)
        prices = {product_id: price for product_id, _, _, price in PRODUCTS}
        order_rows = []
        item_rows = []
        item_id = 1
        order_id = 1

        for customer_id in range(1, len(CUSTOMERS) + 1):
            for _ in range(rng.randint(1, 3)):
                order_date = date(2024, 1, 1) + timedelta(days=rng.randint(0, 364))
                items = rng.sample(PRODUCTS, rng.randint(1, 3))
                total = 0.0
                order_items = []

                for product_id, _, _, _ in items:
                    quantity = rng.randint(1, 3)
                    unit_price = prices[product_id]
                    total += quantity * unit_price
                    order_items.append((item_id, order_id, product_id, quantity, unit_price))
                    item_id += 1

                order_rows.append(
                    (
                        order_id,
                        customer_id,
                        order_date.isoformat(),
                        rng.choice(ORDER_STATUSES),
                        round(total, 2),
                    )
                )
                item_rows.extend(order_items)
                order_id += 1

        conn.executemany(
            "INSERT INTO orders (id, customer_id, order_date, status, total_amount) "
            "VALUES (?, ?, ?, ?, ?)",
            order_rows,
        )
        conn.executemany(
            "INSERT INTO order_items (id, order_id, product_id, quantity, unit_price) "
            "VALUES (?, ?, ?, ?, ?)",
            item_rows,
        )
        conn.commit()

    return path

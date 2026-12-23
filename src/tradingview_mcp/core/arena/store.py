"""
Arena storage: arenas, agents, hourly equity, agent runs and their steps.

One SQLite file in the owner's data directory, deliberately NOT scoped by
space: the arena is the owner's, and the agents competing in it must not be
able to read or write it through their own links.

Location: ``TRADINGVIEW_MCP_DATA_DIR/arena/arena.sqlite3`` (or
``~/.tradingview-mcp/arena/arena.sqlite3``).
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from tradingview_mcp.core import spaces

_init_lock = Lock()
_initialised: set = set()

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,14}$")

DEFAULT_RULES: Dict[str, Any] = {
    # Every position and order must carry a stop.
    "require_stop": True,
    # Loss at the stop, as a share of equity, at most this.
    "max_risk_pct": 2.0,
    # Position value (notional) as a share of equity, at most this.
    "max_position_pct": 50.0,
    # Open positions plus resting orders, at most this many.
    "max_open": 5,
    # Down this much since the day began (UTC): no new trades that day.
    "max_daily_loss_pct": 6.0,
}


def db_path() -> Path:
    return spaces.data_dir() / "arena" / "arena.sqlite3"


def now_ms() -> int:
    return int(time.time() * 1000)


def iso(ms: Optional[int]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(
        timespec="seconds")


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    key = str(path)
    if key not in _initialised:
        with _init_lock:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.DatabaseError:
                pass
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS arenas (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    name             TEXT NOT NULL UNIQUE,
                    title            TEXT,
                    created_ms       INTEGER NOT NULL,
                    starts_ms        INTEGER NOT NULL,
                    ends_ms          INTEGER,
                    stopped_ms       INTEGER,
                    starting_balance REAL NOT NULL,
                    currency         TEXT NOT NULL DEFAULT 'USDT',
                    fee_pct          REAL NOT NULL,
                    max_leverage     REAL NOT NULL,
                    rules            TEXT NOT NULL,
                    benchmark        TEXT NOT NULL DEFAULT 'BTCUSDT',
                    benchmark_start  REAL
                );
                CREATE TABLE IF NOT EXISTS agents (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    arena_id    INTEGER NOT NULL REFERENCES arenas(id),
                    name        TEXT NOT NULL,
                    space       TEXT NOT NULL UNIQUE,
                    model       TEXT,
                    strategy    TEXT,
                    every_minutes INTEGER NOT NULL DEFAULT 60,
                    created_ms  INTEGER NOT NULL,
                    retired_ms  INTEGER,
                    UNIQUE(arena_id, name)
                );
                -- One row per agent per hour. The current hour is rewritten
                -- on every tick, so it always holds the latest value and,
                -- once the hour is over, its close. agent_id 0 is the
                -- benchmark: the starting balance held in BTC.
                CREATE TABLE IF NOT EXISTS equity (
                    arena_id    INTEGER NOT NULL,
                    agent_id    INTEGER NOT NULL,
                    hour_ms     INTEGER NOT NULL,
                    at_ms       INTEGER NOT NULL,
                    equity      REAL NOT NULL,
                    cash        REAL,
                    open_count  INTEGER,
                    price       REAL,
                    PRIMARY KEY (arena_id, agent_id, hour_ms)
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id      INTEGER NOT NULL,
                    started_ms    INTEGER NOT NULL,
                    finished_ms   INTEGER,
                    model         TEXT,
                    input_tokens  INTEGER,
                    output_tokens INTEGER,
                    tool_calls    INTEGER,
                    summary       TEXT,
                    error         TEXT
                );
                -- What happened inside a run, step by step: one row per
                -- model call and one per tool call. Kept 90 days.
                CREATE TABLE IF NOT EXISTS run_steps (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id             INTEGER NOT NULL,
                    at_ms              INTEGER NOT NULL,
                    kind               TEXT NOT NULL,
                    name               TEXT,
                    stop_reason        TEXT,
                    request_id         TEXT,
                    model              TEXT,
                    input_tokens       INTEGER,
                    output_tokens      INTEGER,
                    cache_read_tokens  INTEGER,
                    cache_write_tokens INTEGER,
                    cost_usd           REAL,
                    tool_input         TEXT,
                    is_error           INTEGER,
                    seconds            REAL,
                    result             TEXT,
                    text               TEXT
                );
                CREATE INDEX IF NOT EXISTS run_steps_run ON run_steps (run_id, id);
                CREATE INDEX IF NOT EXISTS run_steps_at ON run_steps (at_ms);
                """
            )
            # Columns added after the first release; old databases gain them.
            have = {r[1] for r in conn.execute("PRAGMA table_info(runs)")}
            for column, kind in (("cache_read_tokens", "INTEGER"),
                                 ("cache_write_tokens", "INTEGER"),
                                 ("cost_usd", "REAL"),
                                 # A turn the scheduler passed over, and why
                                 # (e.g. "budget pacing"); not a run.
                                 ("skipped", "TEXT"),
                                 ("skip_count", "INTEGER"),
                                 # The models that answered, when not only
                                 # the one asked (a server-side fallback).
                                 ("answered_by", "TEXT")):
                if column not in have:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {kind}")
            have = {r[1] for r in conn.execute("PRAGMA table_info(agents)")}
            # The template an agent was made from and its effort level; null
            # (older agents, or none given) means none and the server default.
            for column in ("template", "effort"):
                if column not in have:
                    conn.execute(f"ALTER TABLE agents ADD COLUMN {column} TEXT")
            conn.commit()
            _initialised.add(key)
    return conn


def _row(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    out = dict(row)
    if "rules" in out and isinstance(out["rules"], str):
        out["rules"] = json.loads(out["rules"])
    return out


# ── Arenas ────────────────────────────────────────────────────────────────────

def add_arena(name: str, title: Optional[str], starts_ms: int,
              ends_ms: Optional[int], starting_balance: float, fee_pct: float,
              max_leverage: float, rules: Dict[str, Any],
              benchmark: str = "BTCUSDT") -> Dict[str, Any]:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO arenas (name, title, created_ms, starts_ms, ends_ms, "
            "starting_balance, fee_pct, max_leverage, rules, benchmark) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (name, title, now_ms(), starts_ms, ends_ms, starting_balance,
             fee_pct, max_leverage, json.dumps(rules), benchmark),
        )
        arena_id = cur.lastrowid
    return get_arena(arena_id)


def get_arena(ref: Any) -> Optional[Dict[str, Any]]:
    """By id or by name."""
    column = "id" if isinstance(ref, int) else "name"
    with _connect() as conn:
        row = conn.execute(f"SELECT * FROM arenas WHERE {column} = ?",
                           (ref,)).fetchone()
    return _row(row)


def list_arenas() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM arenas ORDER BY id DESC").fetchall()
    return [_row(r) for r in rows]


def update_arena(arena_id: int, **fields: Any) -> None:
    if not fields:
        return
    if "rules" in fields and not isinstance(fields["rules"], str):
        fields["rules"] = json.dumps(fields["rules"])
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(f"UPDATE arenas SET {sets} WHERE id = ?",
                     (*fields.values(), arena_id))


def arena_state(arena: Dict[str, Any], at_ms: Optional[int] = None) -> str:
    at_ms = at_ms if at_ms is not None else now_ms()
    if arena.get("stopped_ms") is not None and at_ms >= arena["stopped_ms"]:
        return "finished"
    if at_ms < arena["starts_ms"]:
        return "upcoming"
    if arena.get("ends_ms") is not None and at_ms >= arena["ends_ms"]:
        return "finished"
    return "running"


def arena_end_ms(arena: Dict[str, Any]) -> Optional[int]:
    """When it ended or will end: a stop wins over the planned end."""
    ends = [m for m in (arena.get("stopped_ms"), arena.get("ends_ms")) if m]
    return min(ends) if ends else None


# ── Agents ────────────────────────────────────────────────────────────────────

def add_agent(arena_id: int, name: str, space: str, model: Optional[str],
              strategy: Optional[str], every_minutes: int,
              template: Optional[str] = None,
              effort: Optional[str] = None) -> Dict[str, Any]:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO agents (arena_id, name, space, model, strategy, "
            "every_minutes, created_ms, template, effort) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (arena_id, name, space, model, strategy, every_minutes, now_ms(),
             template, effort),
        )
        agent_id = cur.lastrowid
    return get_agent(agent_id)


def get_agent(agent_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM agents WHERE id = ?",
                           (agent_id,)).fetchone()
    return _row(row)


def agent_by_space(space: Optional[str]) -> Optional[Dict[str, Any]]:
    """The agent a space belongs to, or None. Cheap when there is no arena."""
    if not space or not db_path().exists():
        return None
    with _connect() as conn:
        row = conn.execute("SELECT * FROM agents WHERE space = ?",
                           (space,)).fetchone()
    return _row(row)


def agent_by_name(arena_id: int, name: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM agents WHERE arena_id = ? AND name = ?",
            (arena_id, name)).fetchone()
    return _row(row)


def list_agents(arena_id: int, include_retired: bool = True) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM agents WHERE arena_id = ?"
    if not include_retired:
        sql += " AND retired_ms IS NULL"
    with _connect() as conn:
        rows = conn.execute(sql + " ORDER BY id", (arena_id,)).fetchall()
    return [_row(r) for r in rows]


def delete_arena(arena_id: int) -> None:
    """Remove an arena and everything recorded for it. Only for undoing an
    arena that was just made and failed to set up; the agents' spaces and
    wallets are the caller's to close."""
    with _connect() as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM agents WHERE arena_id = ?",
                                          (arena_id,))]
        for agent_id in ids:
            conn.execute("DELETE FROM run_steps WHERE run_id IN "
                         "(SELECT id FROM runs WHERE agent_id = ?)", (agent_id,))
            conn.execute("DELETE FROM runs WHERE agent_id = ?", (agent_id,))
            conn.execute("DELETE FROM settings WHERE key = ?", (f"join-price-{agent_id}",))
        conn.execute("DELETE FROM equity WHERE arena_id = ?", (arena_id,))
        conn.execute("DELETE FROM agents WHERE arena_id = ?", (arena_id,))
        conn.execute("DELETE FROM arenas WHERE id = ?", (arena_id,))


def update_agent(agent_id: int, **fields: Any) -> None:
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(f"UPDATE agents SET {sets} WHERE id = ?",
                     (*fields.values(), agent_id))


# ── Equity ────────────────────────────────────────────────────────────────────

def record_equity(arena_id: int, agent_id: int, at_ms: int, equity: float,
                  cash: Optional[float] = None, open_count: Optional[int] = None,
                  price: Optional[float] = None) -> None:
    hour_ms = at_ms - at_ms % 3_600_000
    with _connect() as conn:
        conn.execute(
            "INSERT INTO equity (arena_id, agent_id, hour_ms, at_ms, equity, "
            "cash, open_count, price) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(arena_id, agent_id, hour_ms) DO UPDATE SET "
            "at_ms = excluded.at_ms, equity = excluded.equity, "
            "cash = excluded.cash, open_count = excluded.open_count, "
            "price = excluded.price",
            (arena_id, agent_id, hour_ms, at_ms, float(equity), cash,
             open_count, price),
        )


def equity_series(arena_id: int, agent_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT hour_ms, at_ms, equity, cash, open_count, price FROM equity "
            "WHERE arena_id = ? AND agent_id = ? ORDER BY hour_ms",
            (arena_id, agent_id)).fetchall()
    return [dict(r) for r in rows]


# ── Settings ──────────────────────────────────────────────────────────────────

def dashboard_key() -> str:
    """The random key in the dashboard's address, made on first use."""
    import secrets

    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = 'dashboard_key'"
                           ).fetchone()
        if row:
            return row["value"]
        key = secrets.token_urlsafe(18)
        conn.execute("INSERT OR IGNORE INTO settings (key, value) VALUES "
                     "('dashboard_key', ?)", (key,))
        row = conn.execute("SELECT value FROM settings WHERE key = 'dashboard_key'"
                           ).fetchone()
    return row["value"]


def get_setting(key: str) -> Optional[str]:
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_setting(key: str, value: str) -> None:
    with _connect() as conn:
        conn.execute("INSERT INTO settings (key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))


# ── Runs ──────────────────────────────────────────────────────────────────────

def start_run(agent_id: int, model: Optional[str]) -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO runs (agent_id, started_ms, model) VALUES (?, ?, ?)",
            (agent_id, now_ms(), model))
        return cur.lastrowid


def update_run(run_id: int, **fields: Any) -> None:
    """Write the running totals of a run that is still going, so a run cut
    off by a restart keeps what it had spent."""
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(f"UPDATE runs SET {sets} WHERE id = ?",
                     (*fields.values(), run_id))


def finish_run(run_id: int, **fields: Any) -> None:
    fields.setdefault("finished_ms", now_ms())
    update_run(run_id, **fields)


def skip_run(agent_id: int, model: Optional[str], reason: str,
             summary: Optional[str] = None) -> int:
    """Record a turn the scheduler passed over. A streak of skips for the
    same reason stays one row (its time and count updated), so the run list
    is not flooded."""
    at = now_ms()
    with _connect() as conn:
        last = conn.execute("SELECT id, skipped, skip_count FROM runs WHERE agent_id = ? "
                            "ORDER BY id DESC LIMIT 1", (agent_id,)).fetchone()
        if last and last["skipped"] == reason:
            conn.execute("UPDATE runs SET started_ms = ?, finished_ms = ?, summary = ?, "
                         "skip_count = COALESCE(skip_count, 1) + 1 WHERE id = ?",
                         (at, at, summary, last["id"]))
            return last["id"]
        cur = conn.execute(
            "INSERT INTO runs (agent_id, started_ms, finished_ms, model, input_tokens, "
            "output_tokens, tool_calls, cost_usd, summary, skipped, skip_count) "
            "VALUES (?, ?, ?, ?, 0, 0, 0, 0, ?, ?, 1)",
            (agent_id, at, at, model, summary, reason))
        return cur.lastrowid


def close_unfinished(started_before_ms: int, error: str) -> int:
    """Mark runs that never finished (the process stopped under them) as
    finished with ``error``, keeping the tokens and cost recorded so far.
    Returns how many."""
    if not db_path().exists():
        return 0
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE runs SET finished_ms = ?, error = COALESCE(error, ?) "
            "WHERE finished_ms IS NULL AND started_ms < ?",
            (now_ms(), error, started_before_ms))
        return cur.rowcount


def list_runs(agent_id: int, limit: int = 20,
              include_skipped: bool = True) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM runs WHERE agent_id = ?"
    if not include_skipped:
        sql += " AND skipped IS NULL"
    with _connect() as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?",
                            (agent_id, limit)).fetchall()
    return [dict(r) for r in rows]


def run_cost(agent_id: int, since_ms: int = 0) -> Dict[str, float]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(cost_usd), 0) AS cost, "
            "COALESCE(SUM(input_tokens), 0) + COALESCE(SUM(output_tokens), 0) AS tokens "
            "FROM runs WHERE agent_id = ? AND started_ms >= ? AND skipped IS NULL",
            (agent_id, since_ms)
        ).fetchone()
    return {"runs": row["runs"], "cost_usd": round(row["cost"], 4), "tokens": row["tokens"]}


def average_run_cost(agent_id: Optional[int] = None, model: Optional[str] = None,
                     limit: int = 20) -> Optional[float]:
    """Mean cost of the last ``limit`` finished, priced runs (an agent's, a
    model's, or all), or None if there are none. Measured, from token counts."""
    if not db_path().exists():
        return None
    sql = ("SELECT cost_usd FROM runs WHERE finished_ms IS NOT NULL AND skipped IS NULL "
           "AND cost_usd > 0")
    args: List[Any] = []
    if agent_id is not None:
        sql += " AND agent_id = ?"
        args.append(agent_id)
    if model is not None:
        sql += " AND model = ?"
        args.append(model)
    with _connect() as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
    costs = [float(r[0]) for r in rows]
    return sum(costs) / len(costs) if costs else None


def total_cost_since(since_ms: int) -> float:
    """Estimated USD spent on agent runs, every arena, since ``since_ms``."""
    if not db_path().exists():
        return 0.0
    with _connect() as conn:
        row = conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM runs WHERE started_ms >= ?",
                           (since_ms,)).fetchone()
    return float(row[0])


def last_run(agent_id: int, include_skipped: bool = False) -> Optional[Dict[str, Any]]:
    """The agent's latest run; a skipped turn only if ``include_skipped``."""
    runs = list_runs(agent_id, 1, include_skipped=include_skipped)
    return runs[0] if runs else None


def get_run(run_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


# ── Run steps ─────────────────────────────────────────────────────────────────

STEP_DAYS = 90
_STEP_FIELDS = ("name", "stop_reason", "request_id", "model", "input_tokens",
                "output_tokens", "cache_read_tokens", "cache_write_tokens", "cost_usd",
                "tool_input", "is_error", "seconds", "result", "text")


def add_step(run_id: int, kind: str, **fields: Any) -> None:
    """One step of a run: ``kind`` is "model" (a model call) or "tool"."""
    values = {k: fields.get(k) for k in _STEP_FIELDS}
    if values["tool_input"] is not None and not isinstance(values["tool_input"], str):
        values["tool_input"] = json.dumps(values["tool_input"], default=str)[:4000]
    if values["is_error"] is not None:
        values["is_error"] = 1 if values["is_error"] else 0
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO run_steps (run_id, at_ms, kind, {', '.join(_STEP_FIELDS)}) "
            f"VALUES (?, ?, ?, {', '.join('?' for _ in _STEP_FIELDS)})",
            (run_id, fields.get("at_ms") or now_ms(), kind, *values.values()))


def run_steps(run_id: int) -> List[Dict[str, Any]]:
    """Every step of a run, in order."""
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM run_steps WHERE run_id = ? ORDER BY id",
                            (run_id,)).fetchall()
    out = []
    for r in rows:
        step = {k: v for k, v in dict(r).items() if v is not None}
        if "is_error" in step:
            step["is_error"] = bool(step["is_error"])
        out.append(step)
    return out


def prune_steps(before_ms: int) -> int:
    """Drop steps older than ``before_ms``. Returns how many."""
    if not db_path().exists():
        return 0
    with _connect() as conn:
        return conn.execute("DELETE FROM run_steps WHERE at_ms < ?", (before_ms,)).rowcount

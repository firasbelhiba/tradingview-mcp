"""
The journal — notes an agent leaves for its own next run.

An agent that wakes every hour with no memory re-derives its view from
scratch, flips its thesis on noise and repeats the mistake it made yesterday.
The journal gives it continuity: a thesis per coin, a plan, lessons from
closed trades. Each space has its own (the owner's, a friend's, an agent's),
in ``journal.sqlite3`` next to that space's wallets; nobody reads another's.

Kinds, so a reader can ask for just what it needs:
  thesis   what I think a coin will do and why, and what would prove it wrong
  plan     what I intend to do next and under which condition
  lesson   what a closed trade taught me
  note     anything else
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from tradingview_mcp.core import spaces
from tradingview_mcp.core.errors import ErrorCode, make_error

KINDS = ("thesis", "plan", "lesson", "note")
_MAX_TEXT = 2000
_MAX_ROWS = 2000  # oldest notes beyond this are dropped

_init_lock = Lock()
_initialised: set = set()


def db_path() -> Path:
    return spaces.scoped(spaces.data_dir()) / "journal.sqlite3"


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    key = str(path)
    if key not in _initialised:
        with _init_lock:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS notes ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " at TEXT NOT NULL, kind TEXT NOT NULL, symbol TEXT,"
                " text TEXT NOT NULL)"
            )
            conn.commit()
            _initialised.add(key)
    return conn


def write(text: str, kind: str = "note", symbol: Optional[str] = None) -> dict:
    text = (text or "").strip()
    kind = (kind or "note").strip().lower()
    if not text:
        return make_error(ErrorCode.INVALID_PARAMETER, "text is empty")
    if kind not in KINDS:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"kind must be one of {', '.join(KINDS)}")
    if symbol:
        from tradingview_mcp.core.services.paper_pricing import normalise_symbol
        symbol = normalise_symbol(symbol)
    truncated = len(text) > _MAX_TEXT
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO notes (at, kind, symbol, text) VALUES (?, ?, ?, ?)",
            (at, kind, symbol, text[:_MAX_TEXT]))
        note_id = cur.lastrowid
        conn.execute(
            "DELETE FROM notes WHERE id <= ?", (note_id - _MAX_ROWS,))
    return {"saved": {"id": note_id, "at": at, "kind": kind, "symbol": symbol},
            "truncated_to": _MAX_TEXT if truncated else None}


def read(limit: int = 20, kind: Optional[str] = None,
         symbol: Optional[str] = None) -> dict:
    if not db_path().exists():
        return {"notes": [], "count": 0,
                "hint": "No notes yet. Write a thesis or plan with "
                        "journal_write so your next run starts from it."}
    limit = max(1, min(int(limit or 20), 200))
    sql, params = "SELECT * FROM notes", []
    where = []
    if kind:
        where.append("kind = ?")
        params.append(kind.strip().lower())
    if symbol:
        from tradingview_mcp.core.services.paper_pricing import normalise_symbol
        where.append("symbol = ?")
        params.append(normalise_symbol(symbol))
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _connect() as conn:
        rows: List[Dict[str, Any]] = [dict(r) for r in conn.execute(sql, params)]
    rows.reverse()  # oldest first reads as a story
    return {"notes": rows, "count": len(rows)}

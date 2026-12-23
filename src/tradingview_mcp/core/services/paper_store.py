"""
Paper Store — persistence for the simulated wallet.

NOTHING HERE TOUCHES REAL MONEY. There is no exchange key, no order
endpoint and no withdrawal path anywhere in this package; a "position" is a
row in a local SQLite file, priced against real market data. The simulation
is for learning what a strategy would have done.

Separate database from the alert store: the two domains share nothing, and a
schema change to one should not risk the other's rows. Same data directory,
so one folder holds everything the server remembers.

Storage location, in order:
  TRADINGVIEW_MCP_PAPER_DB    explicit path to the database file
  TRADINGVIEW_MCP_DATA_DIR    directory to put ``paper_trading.sqlite3`` in
  ~/.tradingview-mcp/paper_trading.sqlite3
"""
from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextvars import ContextVar
from threading import Lock
from typing import Any, Dict, List, Optional

# 3: stop and target changes are dated (position_levels), positions keep a
# settled-through cursor, the first stop and the close note; realised_pnl
# has the entry fee taken off (fees_in_pnl marks each row that has).
_SCHEMA_VERSION = 3

# A sentinel, because None is a meaningful argument here: it means
# the default wallet, not "nothing was passed".
_UNSET: Any = object()
_init_lock = Lock()
_initialised: set = set()

OPEN = "open"
CLOSED = "closed"

# Kinds of row in position_levels.
STOP = "stop_loss"
TARGET = "take_profit"


class NotEnoughCash(RuntimeError):
    """The wallet's cash no longer covers a debit that was checked earlier."""


# Order states. PENDING rests; the other three are terminal.
PENDING = "pending"
FILLED = "filled"
CANCELLED = "cancelled"
EXPIRED = "expired"

SPOT = "spot"
FUTURES = "futures"


# ── Which wallet ──────────────────────────────────────────────────────────────
#
# A ContextVar rather than a module global: tool calls are offloaded with
# asyncio.to_thread, which copies the caller's context into the worker, so
# each call sees its own selection and two concurrent calls on different
# wallets cannot read each other's.

_WALLET_NAME: ContextVar[Optional[str]] = ContextVar("paper_wallet", default=None)

# Deliberately strict. This name becomes a path segment on a server that
# answers from the open internet, so the question is not "what reads nicely"
# but "what cannot escape the data directory". No dots, so no "..".
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

DEFAULT_WALLET = "main"


class BadWalletName(ValueError):
    """The name could not be used as a filename safely."""


def normalise_wallet_name(name: Optional[str]) -> Optional[str]:
    """``None`` for the default wallet, or a name proven safe as a filename."""
    if name is None:
        return None
    cleaned = str(name).strip().lower()
    if not cleaned or cleaned == DEFAULT_WALLET:
        return None
    if not _NAME_RE.match(cleaned):
        raise BadWalletName(
            f"wallet name {name!r} is not usable: use 1-32 characters of "
            "a-z, 0-9, hyphen or underscore, starting with a letter or "
            "digit. The name becomes a filename, so anything else is refused."
        )
    return cleaned


def select_wallet(name: Optional[str]) -> Optional[str]:
    """Point this call at a wallet. Raises BadWalletName on anything unsafe."""
    chosen = normalise_wallet_name(name)
    _WALLET_NAME.set(chosen)
    return chosen


def active_wallet() -> str:
    return _WALLET_NAME.get() or DEFAULT_WALLET


def wallet_dir() -> Path:
    """Where this call's wallets live: the owner's directory, or a space's."""
    from tradingview_mcp.core.spaces import scoped

    explicit = os.environ.get("TRADINGVIEW_MCP_PAPER_DB")
    if explicit:
        return scoped(Path(explicit).expanduser().parent)
    data_dir = os.environ.get("TRADINGVIEW_MCP_DATA_DIR")
    return scoped(
        Path(data_dir).expanduser() if data_dir else Path.home() / ".tradingview-mcp"
    )


def list_wallet_names() -> List[str]:
    """Every wallet that has a file on disk, the default one included."""
    names = []
    directory = wallet_dir()
    if db_path(None).exists():
        names.append(DEFAULT_WALLET)
    if directory.is_dir():
        for path in sorted(directory.glob("paper-*.sqlite3")):
            candidate = path.name[len("paper-"):-len(".sqlite3")]
            if _NAME_RE.match(candidate):
                names.append(candidate)
    return names


def db_path(name: Optional[str] = _UNSET) -> Path:
    """The file backing a wallet. Omit the name to use this call's selection.

    The default wallet keeps the original filename, so an installation that
    predates named wallets opens exactly the database it always did.
    """
    chosen = _WALLET_NAME.get() if name is _UNSET else normalise_wallet_name(name)
    explicit = os.environ.get("TRADINGVIEW_MCP_PAPER_DB")
    if explicit:
        # The explicit file is the owner's; inside a space the same file
        # name is used in that space's own directory.
        path = wallet_dir() / Path(explicit).name
        if chosen is None:
            return path
        return path.with_name(f"paper-{chosen}.sqlite3")
    base = wallet_dir()
    if chosen is None:
        return base / "paper_trading.sqlite3"
    return base / f"paper-{chosen}.sqlite3"


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.DatabaseError:
        pass
    _ensure_schema(conn, str(path))
    return conn


def _ensure_schema(conn: sqlite3.Connection, key: str) -> None:
    if key in _initialised:
        return
    with _init_lock:
        if key in _initialised:
            return
        # One explicit transaction for the whole schema, migration included:
        # Python's sqlite3 does not wrap DDL in one by itself, and a migration
        # that stopped halfway would leave some rows changed and others not.
        # IMMEDIATE also makes a second process wait instead of migrating too.
        conn.execute("BEGIN IMMEDIATE")
        try:
            _create_tables(conn)
            _migrate(conn)
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        _initialised.add(key)


def _create_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS wallet (
            id              INTEGER PRIMARY KEY CHECK (id = 1),
            currency        TEXT    NOT NULL,
            starting_balance REAL   NOT NULL,
            cash            REAL    NOT NULL,
            fee_pct         REAL    NOT NULL,
            max_leverage    REAL    NOT NULL,
            created_at      TEXT    NOT NULL,
            reset_count     INTEGER NOT NULL DEFAULT 0,
            note            TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS positions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT    NOT NULL,
            market          TEXT    NOT NULL,
            side            TEXT    NOT NULL,
            quantity        REAL    NOT NULL,
            entry_price     REAL    NOT NULL,
            notional        REAL    NOT NULL,
            leverage        REAL    NOT NULL,
            margin          REAL    NOT NULL,
            stop_loss       REAL,
            take_profit     REAL,
            status          TEXT    NOT NULL,
            opened_at       TEXT    NOT NULL,
            opened_ms       INTEGER NOT NULL,
            entry_fee       REAL    NOT NULL DEFAULT 0,
            exit_fee        REAL    NOT NULL DEFAULT 0,
            funding_paid    REAL    NOT NULL DEFAULT 0,
            closed_at       TEXT,
            closed_ms       INTEGER,
            exit_price      REAL,
            realised_pnl    REAL,
            close_reason    TEXT,
            note            TEXT,
            initial_stop    REAL,
            close_note      TEXT,
            settled_through_ms INTEGER,
            fees_in_pnl     INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS orders (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol          TEXT    NOT NULL,
            market          TEXT    NOT NULL,
            side            TEXT    NOT NULL,
            notional        REAL    NOT NULL,
            leverage        REAL    NOT NULL,
            margin_held     REAL    NOT NULL,
            limit_price     REAL    NOT NULL,
            stop_loss       REAL,
            take_profit     REAL,
            status          TEXT    NOT NULL,
            placed_at       TEXT    NOT NULL,
            placed_ms       INTEGER NOT NULL,
            expires_ms      INTEGER,
            resolved_at     TEXT,
            resolved_ms     INTEGER,
            position_id     INTEGER,
            resolution      TEXT,
            note            TEXT,
            settled_through_ms INTEGER
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status)"
    )
    # Every stop and target a position has had, with the time it took
    # effect. A level applies only to bars that opened at or after
    # effective_ms: a stop moved today must not be checked against
    # yesterday's prices.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS position_levels (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            position_id     INTEGER NOT NULL,
            kind            TEXT    NOT NULL,
            price           REAL,
            set_ms          INTEGER NOT NULL,
            effective_ms    INTEGER NOT NULL,
            note            TEXT
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_levels_position "
        "ON position_levels(position_id)"
    )


# Columns added after the first release, for files created before them.
# ALTER TABLE ADD COLUMN keeps every existing row and gives it the default.
_ADDED_COLUMNS = {
    "positions": (
        ("initial_stop", "REAL"),
        ("close_note", "TEXT"),
        ("settled_through_ms", "INTEGER"),
        ("fees_in_pnl", "INTEGER NOT NULL DEFAULT 0"),
    ),
    "orders": (
        ("settled_through_ms", "INTEGER"),
    ),
}


def _columns(conn: sqlite3.Connection, table: str) -> set:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring a file written by an older version up to this schema, in place.

    Runs when the file's user_version is older than this code's. Each step
    is also safe to run twice, because an older build that opens the file
    later writes its own, lower user_version back: the next start runs this
    again, the per-row marker below keeps the fee from being taken off a
    second time, and the level check adds a row only where a position's
    stop or target no longer matches its latest dated row.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version >= _SCHEMA_VERSION:
        return
    for table, added in _ADDED_COLUMNS.items():
        present = _columns(conn, table)
        for name, declaration in added:
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    # realised_pnl used to leave the entry fee out (it came out of cash at
    # the open and was never counted again). Take it off each closed row
    # once; fees_in_pnl marks the rows that already have it, so no row is
    # ever charged twice.
    conn.execute(
        f"UPDATE positions SET realised_pnl = realised_pnl - entry_fee, "
        f"fees_in_pnl = 1 WHERE status = '{CLOSED}' AND fees_in_pnl = 0 "
        f"AND realised_pnl IS NOT NULL"
    )

    _date_undated_levels(conn)


def _date_undated_levels(conn: sqlite3.Connection) -> None:
    """Give each open position a dated row for the stop and target it shows.

    Settlement enforces the latest dated row of each kind, while the
    positions' columns are what wallet status shows. Two things leave them
    apart: a file from before levels were dated has no rows at all, and
    after a rollback an older build moved a stop by writing the column
    alone (rule bots trail theirs on every run). When either change was
    made is not known, so the missing row counts from now.

    Dating it from the open instead tested a stop trailed weeks later
    against lows from before it existed: old spot reads saw only the newest
    1000 bars, so a spot trade the old build had kept open was stopped out
    at the upgrade, at a price set long after the low that "hit" it. The
    cost of dating from now is that a level crossed between the old build's
    last check and the upgrade, and recovered, is not booked. Liquidation
    is not a dated level and is still checked from the open.
    """
    stamp = now_ms()
    positions = conn.execute(
        f"SELECT id, stop_loss, take_profit, initial_stop FROM positions "
        f"WHERE status = '{OPEN}'"
    ).fetchall()
    for row in positions:
        dated = conn.execute(
            "SELECT kind, price, effective_ms FROM position_levels "
            "WHERE position_id = ? ORDER BY effective_ms, id", (row["id"],),
        ).fetchall()
        latest = {level["kind"]: level for level in dated}
        note = (
            "changed by an older build; time unknown" if dated
            else "set by an older build that did not date levels; time unknown"
        )
        for kind in (STOP, TARGET):
            shown = row[kind]
            start = stamp
            if kind in latest:
                if _same_level(latest[kind]["price"], shown):
                    continue
                # Never behind the row it replaces (a target dated from the
                # bar after a fill can sit a minute ahead), or that row
                # would take over again once its time came.
                start = max(stamp, int(latest[kind]["effective_ms"]))
            elif shown is None:
                continue
            _insert_level(conn, row["id"], kind, shown, stamp, start, note)
            # A stop added by an older build to a trade this build opened
            # without one is its first stop. A trade with no rows at all
            # was opened by an older build: its first stop stays unknown.
            if (kind == STOP and shown is not None and dated
                    and STOP not in latest and row["initial_stop"] is None):
                conn.execute("UPDATE positions SET initial_stop = ? WHERE id = ?",
                             (float(shown), row["id"]))


def _same_level(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return float(a) == float(b)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


# ── Wallet ────────────────────────────────────────────────────────────────────

def get_wallet() -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM wallet WHERE id = 1").fetchone()
    return dict(row) if row else None


def reset_wallet(balance: float, currency: str, fee_pct: float,
                 max_leverage: float, note: Optional[str] = None) -> Dict[str, Any]:
    """Create or wipe the wallet.

    A reset deletes every position, open and closed, and every order, resting
    or resolved. That is the point of a practice wallet — but it is
    unrecoverable, so the caller confirms it. Orders go too: a resting order
    left behind held margin from the old cash, and cancelling it after the
    reset paid that margin into the new wallet a second time.
    """
    with _connect() as conn:
        previous = conn.execute("SELECT reset_count FROM wallet WHERE id = 1").fetchone()
        count = (previous["reset_count"] + 1) if previous else 0
        with conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM position_levels")
            conn.execute("DELETE FROM orders")
            conn.execute("DELETE FROM wallet")
            conn.execute(
                """
                INSERT INTO wallet (id, currency, starting_balance, cash, fee_pct,
                                    max_leverage, created_at, reset_count, note)
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (currency, float(balance), float(balance), float(fee_pct),
                 float(max_leverage), _now(), count, note),
            )
        row = conn.execute("SELECT * FROM wallet WHERE id = 1").fetchone()
    return dict(row)


def set_cash(amount: float) -> None:
    with _connect() as conn:
        conn.execute("UPDATE wallet SET cash = ? WHERE id = 1", (float(amount),))


def adjust_cash(delta: float) -> None:
    with _connect() as conn:
        conn.execute("UPDATE wallet SET cash = cash + ? WHERE id = 1", (float(delta),))


# ── Positions ─────────────────────────────────────────────────────────────────

def _debit(conn: sqlite3.Connection, amount: Optional[float],
           must_fit: bool = True) -> None:
    """Take ``amount`` from cash in the caller's transaction.

    Conditional on the cash being there unless ``must_fit`` is False, so
    that two calls which each checked the balance a moment earlier cannot
    both spend it; raises NotEnoughCash and the transaction writes nothing.
    """
    if not amount:
        return
    if not must_fit:
        conn.execute("UPDATE wallet SET cash = cash - ? WHERE id = 1",
                     (float(amount),))
        return
    cur = conn.execute(
        "UPDATE wallet SET cash = cash - ? WHERE id = 1 AND cash >= ?",
        (float(amount), float(amount) - 1e-9),
    )
    if cur.rowcount == 0:
        raise NotEnoughCash(f"cash no longer covers {amount:.2f}")


def _insert_level(conn: sqlite3.Connection, position_id: int, kind: str,
                  price: Optional[float], set_ms: int, effective_ms: int,
                  note: Optional[str]) -> None:
    conn.execute(
        "INSERT INTO position_levels (position_id, kind, price, set_ms, "
        "effective_ms, note) VALUES (?, ?, ?, ?, ?, ?)",
        (position_id, kind, None if price is None else float(price),
         int(set_ms), int(effective_ms), note),
    )


def add_position(debit: Optional[float] = None,
                 stop_from_ms: Optional[int] = None,
                 target_from_ms: Optional[int] = None,
                 debit_must_fit: bool = True,
                 **fields: Any) -> Dict[str, Any]:
    """Insert an open position, its first levels and its cost in one go.

    ``debit`` comes out of cash in the same transaction (NotEnoughCash if it
    is no longer there, unless ``debit_must_fit`` is False: a fill whose
    order is already claimed must not be refused halfway). The stop and
    target are dated from ``opened_ms`` unless ``stop_from_ms`` or
    ``target_from_ms`` say otherwise; the first stop is also kept as
    ``initial_stop``, which later moves never change.
    """
    columns = (
        "symbol", "market", "side", "quantity", "entry_price", "notional",
        "leverage", "margin", "stop_loss", "take_profit", "status",
        "opened_at", "opened_ms", "entry_fee", "note", "initial_stop",
    )
    fields.setdefault("initial_stop", fields.get("stop_loss"))
    values = [fields.get(c) for c in columns]
    opened_ms = int(fields["opened_ms"])
    with _connect() as conn:
        _debit(conn, debit, debit_must_fit)
        cur = conn.execute(
            f"INSERT INTO positions ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            values,
        )
        position_id = cur.lastrowid
        for kind, start in ((STOP, stop_from_ms), (TARGET, target_from_ms)):
            if fields.get(kind) is not None:
                _insert_level(conn, position_id, kind, fields[kind], now_ms(),
                              opened_ms if start is None else start,
                              "set when the position opened")
        row = conn.execute("SELECT * FROM positions WHERE id = ?",
                           (position_id,)).fetchone()
    return dict(row)


def get_position(position_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM positions WHERE id = ?",
                           (position_id,)).fetchone()
    return dict(row) if row else None


def list_positions(status: Optional[str] = None,
                   limit: Optional[int] = None) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM positions"
    params: list = []
    if status:
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def update_position(position_id: int, **fields: Any) -> None:
    if not fields:
        return
    assignments = ", ".join(f"{k} = ?" for k in fields)
    with _connect() as conn:
        conn.execute(
            f"UPDATE positions SET {assignments} WHERE id = ?",
            list(fields.values()) + [position_id],
        )


def set_levels(position_id: int, levels: Dict[str, Optional[float]],
               effective_ms: int, note: Optional[str] = None) -> bool:
    """Move the stop and/or target of an open position, keeping the history.

    ``levels`` maps STOP/TARGET to the new price. Each change is a new row
    dated ``effective_ms``; the old rows stay, so the settler checks each bar
    against the level that was in force when it opened, and the history of
    a trailed stop can be shown. A position that never had a stop gets its
    first one recorded as ``initial_stop``. False if it is no longer open.
    """
    with _connect() as conn:
        row = conn.execute(
            "SELECT initial_stop FROM positions WHERE id = ? AND status = ?",
            (position_id, OPEN),
        ).fetchone()
        if row is None:
            return False
        updates = {k: v for k, v in levels.items() if k in (STOP, TARGET)}
        if updates.get(STOP) is not None and row["initial_stop"] is None:
            had_stop = conn.execute(
                "SELECT 1 FROM position_levels WHERE position_id = ? "
                "AND kind = ? LIMIT 1", (position_id, STOP),
            ).fetchone()
            if not had_stop:
                updates["initial_stop"] = updates[STOP]
        for kind in (STOP, TARGET):
            if kind in levels:
                _insert_level(conn, position_id, kind, levels[kind], now_ms(),
                              effective_ms, note)
        if updates:
            assignments = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE positions SET {assignments} WHERE id = ?",
                list(updates.values()) + [position_id],
            )
    return True


def list_levels(position_id: int) -> List[Dict[str, Any]]:
    """A position's stops and targets, oldest first."""
    return levels_for([position_id]).get(position_id, [])


def levels_for(position_ids: List[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Level history for several positions at once, oldest first, keyed by id.

    Readers (the dashboard, trade history) use this for the timeline of a
    trade: where the stop started, each move, and when it took effect.
    """
    ids = [int(i) for i in position_ids]
    if not ids:
        return {}
    marks = ", ".join("?" for _ in ids)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM position_levels WHERE position_id IN ({marks}) "
            "ORDER BY effective_ms, id", ids,
        ).fetchall()
    out: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["position_id"], []).append(dict(r))
    return out


def set_position_cursor(position_id: int, through_ms: int) -> None:
    """Every bar that closed at or before ``through_ms`` has been checked."""
    with _connect() as conn:
        conn.execute(
            "UPDATE positions SET settled_through_ms = ? WHERE id = ? "
            "AND status = ? AND (settled_through_ms IS NULL "
            "OR settled_through_ms < ?)",
            (int(through_ms), position_id, OPEN, int(through_ms)),
        )


# ── Orders ────────────────────────────────────────────────────────────────────
#
# A resting order the wallet has not filled yet. It holds margin from the
# moment it is placed, the way an exchange does: without that, two orders
# resting on the same cash could both fill, which would teach something false
# about position sizing.

def add_order(debit: Optional[float] = None, **fields: Any) -> Dict[str, Any]:
    """Insert a resting order; ``debit`` (its margin) leaves cash in the
    same transaction, or NotEnoughCash is raised and nothing is written."""
    columns = (
        "symbol", "market", "side", "notional", "leverage", "margin_held",
        "limit_price", "stop_loss", "take_profit", "status", "placed_at",
        "placed_ms", "expires_ms", "note",
    )
    values = [fields.get(c) for c in columns]
    with _connect() as conn:
        _debit(conn, debit)
        cur = conn.execute(
            f"INSERT INTO orders ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            values,
        )
        row = conn.execute("SELECT * FROM orders WHERE id = ?",
                           (cur.lastrowid,)).fetchone()
    return dict(row)


def get_order(order_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM orders WHERE id = ?",
                           (order_id,)).fetchone()
    return dict(row) if row else None


def list_orders(status: Optional[str] = None,
                limit: Optional[int] = None) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM orders"
    params: list = []
    if status:
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def resolve_order(order_id: int, status: str, resolution: str,
                  position_id: Optional[int] = None,
                  resolved_ms: Optional[int] = None,
                  cash_delta: float = 0.0) -> bool:
    """Take an order out of PENDING, recording what became of it.

    False when it was no longer pending: two settlements running at once
    (the background watcher and a tool call) must not both fill one order
    or both hand its margin back. ``cash_delta`` (margin handed back, say)
    moves in the same transaction, and only if this call resolved it.
    """
    resolved_ms = resolved_ms if resolved_ms is not None else now_ms()
    from datetime import datetime as _dt
    resolved_at = _dt.fromtimestamp(
        resolved_ms / 1000.0, tz=timezone.utc
    ).isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE orders SET status = ?, resolution = ?, position_id = ?, "
            "resolved_at = ?, resolved_ms = ? WHERE id = ? AND status = ?",
            (status, resolution, position_id, resolved_at, resolved_ms,
             order_id, PENDING),
        )
        done = cur.rowcount > 0
        if done and cash_delta:
            conn.execute("UPDATE wallet SET cash = cash + ? WHERE id = 1",
                         (float(cash_delta),))
    return done


def set_order_cursor(order_id: int, through_ms: int) -> None:
    """Every bar that closed at or before ``through_ms`` has been checked."""
    with _connect() as conn:
        conn.execute(
            "UPDATE orders SET settled_through_ms = ? WHERE id = ? "
            "AND status = ? AND (settled_through_ms IS NULL "
            "OR settled_through_ms < ?)",
            (int(through_ms), order_id, PENDING, int(through_ms)),
        )


def link_order_position(order_id: int, position_id: int) -> None:
    """Record which position a filled order opened."""
    with _connect() as conn:
        conn.execute("UPDATE orders SET position_id = ? WHERE id = ?",
                     (position_id, order_id))


def close_position(position_id: int, exit_price: float, realised_pnl: float,
                   reason: str, exit_fee: float, funding_paid: float,
                   closed_ms: Optional[int] = None,
                   close_note: Optional[str] = None,
                   cash_delta: float = 0.0) -> bool:
    """Close an open position. False when it was already closed, so a
    watcher and a tool call settling at once cannot both pay it out.

    ``realised_pnl`` is net of every cost, the entry fee included.
    ``cash_delta`` (margin plus result) is paid in the same transaction,
    and only by the call that closed it.
    """
    closed_ms = closed_ms if closed_ms is not None else now_ms()
    from datetime import datetime as _dt
    closed_at = _dt.fromtimestamp(closed_ms / 1000.0, tz=timezone.utc).isoformat(
        timespec="seconds"
    )
    with _connect() as conn:
        cur = conn.execute(
            """
            UPDATE positions
               SET status = ?, exit_price = ?, realised_pnl = ?, close_reason = ?,
                   exit_fee = ?, funding_paid = ?, closed_at = ?, closed_ms = ?,
                   close_note = ?, fees_in_pnl = 1
             WHERE id = ? AND status = ?
            """,
            (CLOSED, float(exit_price), float(realised_pnl), reason,
             float(exit_fee), float(funding_paid), closed_at, closed_ms,
             close_note, position_id, OPEN),
        )
        done = cur.rowcount > 0
        if done and cash_delta:
            conn.execute("UPDATE wallet SET cash = cash + ? WHERE id = 1",
                         (float(cash_delta),))
    return done


def set_order_resolution(order_id: int, resolution: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE orders SET resolution = ? WHERE id = ?",
                     (resolution, order_id))

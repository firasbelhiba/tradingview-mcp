"""
Telegram notifications — alerts that reach a phone, not just a chat.

MCP is request/response: nothing a server says reaches anyone until they
ask. So an alert that fired at 3am was only seen whenever someone next
asked, and a paper trade that hit its stop was only discovered on the next
wallet read. This module closes that gap for a server that runs all the
time, such as the hosted one.

Two parts, kept apart on purpose:

  * **The outbox.** The moment an alert fires, a paper position is closed
    by its stop, target or liquidation, or a resting order fills or
    expires, a message is written to ``outbox.sqlite3`` in the data
    directory of whoever owns it (the owner's, or a friend's space). It is
    written by whichever call decided the outcome — the background watcher,
    or a person's own tool call — so nothing is missed because a person got
    there first. Each event has a key, and a key is written once, so two
    settlements racing each other still produce one message.
  * **The watcher.** A background thread that, every few minutes, settles
    every wallet and checks every alert of everyone who has a Telegram chat,
    then sends what the outbox holds. A message that fails stays in the
    outbox and is retried on the next pass.

Off unless ``TRADINGVIEW_MCP_TELEGRAM_TOKEN`` is set. Settings:

  TRADINGVIEW_MCP_TELEGRAM_TOKEN    the bot's token, from @BotFather
  TRADINGVIEW_MCP_TELEGRAM_CHAT_ID  the owner's chat
  TRADINGVIEW_MCP_WATCH_MINUTES     minutes between passes, default 5; 0 stops
                                    the watcher (messages from tool calls are
                                    then sent by nothing — leave it on)

A friend's space gets messages once a chat is linked to it:

  python -m tradingview_mcp.core.notify chats            who has written to the bot
  python -m tradingview_mcp.core.notify link NAME CHAT   send NAME's messages there
  python -m tradingview_mcp.core.notify unlink NAME
  python -m tradingview_mcp.core.notify test [NAME]      send a test message

Linking is done by the owner, never by the friend: a chat that could attach
itself to a space by name could read someone else's trades.
"""
from __future__ import annotations

import contextvars
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from tradingview_mcp.core import spaces

_API = "https://api.telegram.org"
_MAX_ATTEMPTS = 12          # about an hour of retries at the default cadence
_KEEP_DAYS = 30             # sent messages older than this are deleted
_TEXT_LIMIT = 3500          # Telegram allows 4096; a note can be long

_init_lock = threading.Lock()
_initialised: set = set()


def _note(line: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"{stamp} [notify] {line}", file=sys.stderr, flush=True)


# ── Settings ──────────────────────────────────────────────────────────────────

def token() -> Optional[str]:
    value = os.environ.get("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "").strip()
    return value or None


def watch_minutes() -> float:
    raw = os.environ.get("TRADINGVIEW_MCP_WATCH_MINUTES", "").strip()
    try:
        value = float(raw) if raw else 5.0
    except ValueError:
        return 5.0
    return 0.0 if value <= 0 else max(1.0, min(value, 1440.0))


def chat_for(space: Optional[str]) -> Optional[str]:
    """The chat a space's messages go to; the owner's for ``None``."""
    if space is None:
        value = os.environ.get("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "").strip()
        return value or None
    for entry in spaces.read_registry()["spaces"].values():
        if entry.get("name") == space:
            chat = entry.get("telegram_chat")
            return str(chat) if chat else None
    return None


def chat_here() -> Optional[str]:
    """The chat for the space this call runs in, or None if nobody listens."""
    if not token():
        return None
    try:
        return chat_for(spaces.CURRENT.get())
    except Exception:  # noqa: BLE001 - a notification must never break a call
        return None


def status() -> dict:
    """What a tool can tell a person about push notifications here."""
    on = chat_here() is not None
    minutes = watch_minutes()
    return {
        "telegram": "on" if on else "off",
        "checked_every_minutes": minutes if on and minutes else None,
    }


# ── The outbox ────────────────────────────────────────────────────────────────

def outbox_path() -> Path:
    return spaces.scoped(spaces.data_dir()) / "outbox.sqlite3"


def _connect() -> sqlite3.Connection:
    path = outbox_path()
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    key         TEXT NOT NULL UNIQUE,
                    created_at  TEXT NOT NULL,
                    text        TEXT NOT NULL,
                    sent_at     TEXT,
                    attempts    INTEGER NOT NULL DEFAULT 0,
                    last_error  TEXT
                )
                """
            )
            conn.commit()
            _initialised.add(key)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(key: str, text: str) -> bool:
    """Queue a message for whoever owns this call. True if newly queued.

    Does nothing when nobody listens here, so a server without Telegram, or
    a friend with no chat linked, collects nothing that would arrive as a
    flood the day a chat is linked. Never raises.
    """
    if chat_here() is None:
        return False
    try:
        with _connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO messages (key, created_at, text) "
                "VALUES (?, ?, ?)",
                (key, _now(), text[:_TEXT_LIMIT]),
            )
        return cur.rowcount > 0
    except Exception as exc:  # noqa: BLE001
        _note(f"could not queue {key}: {type(exc).__name__}: {exc}")
        return False


def pending() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE sent_at IS NULL AND attempts < ? "
            "ORDER BY id",
            (_MAX_ATTEMPTS,),
        ).fetchall()
    return [dict(r) for r in rows]


class SendFailed(Exception):
    def __init__(self, reason: str, permanent: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.permanent = permanent


def send_message(chat: str, text: str, bot_token: Optional[str] = None) -> None:
    """One Telegram message. Raises SendFailed, never anything else."""
    import requests

    bot_token = bot_token or token()
    if not bot_token:
        raise SendFailed("no bot token is set", permanent=True)
    try:
        response = requests.post(
            f"{_API}/bot{bot_token}/sendMessage",
            json={"chat_id": chat, "text": text,
                  "disable_web_page_preview": True},
            timeout=15,
        )
    except requests.RequestException as exc:
        raise SendFailed(f"{type(exc).__name__}") from exc
    if response.status_code == 200:
        return
    try:
        description = response.json().get("description", "")
    except ValueError:
        description = response.text[:120]
    # 400 (bad chat), 401 (bad token) and 403 (bot blocked) do not get
    # better by retrying; 429 and 5xx do.
    permanent = response.status_code in (400, 401, 403, 404)
    raise SendFailed(f"HTTP {response.status_code}: {description}"[:200],
                     permanent=permanent)


def flush() -> Dict[str, int]:
    """Send what this space's outbox holds. ``{"sent": n, "failed": m}``."""
    chat = chat_here()
    if chat is None or not outbox_path().exists():
        return {"sent": 0, "failed": 0}
    sent = failed = 0
    for message in pending():
        try:
            send_message(chat, message["text"])
        except SendFailed as exc:
            failed += 1
            with _connect() as conn:
                conn.execute(
                    "UPDATE messages SET attempts = ?, last_error = ? WHERE id = ?",
                    (_MAX_ATTEMPTS if exc.permanent else message["attempts"] + 1,
                     exc.reason, message["id"]),
                )
            if exc.permanent:
                # Every other message would fail the same way.
                break
            continue
        sent += 1
        with _connect() as conn:
            conn.execute(
                "UPDATE messages SET sent_at = ?, attempts = attempts + 1, "
                "last_error = NULL WHERE id = ?",
                (_now(), message["id"]),
            )
    with _connect() as conn:
        cutoff = datetime.fromtimestamp(
            time.time() - _KEEP_DAYS * 86400, tz=timezone.utc
        ).isoformat(timespec="seconds")
        conn.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,))
    return {"sent": sent, "failed": failed}


# ── What the messages say ─────────────────────────────────────────────────────

def _px(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000:
        return f"{number:,.0f}" if number == int(number) else f"{number:,.2f}"
    if abs(number) >= 1:
        return f"{number:,.2f}".rstrip("0").rstrip(".")
    # Five significant digits, written out: 0.000012345, not 1.2345e-05.
    if number == 0:
        return "0"
    import math

    decimals = max(2, 4 - math.floor(math.log10(abs(number))))
    return f"{number:.{decimals}f}".rstrip("0").rstrip(".")


def _money(value: Any, currency: str) -> str:
    number = float(value or 0)
    sign = "+" if number > 0 else ("-" if number < 0 else "")
    return f"{sign}{abs(number):,.2f} {currency}"


def _wallet_label(wallet_name: str) -> str:
    return "" if wallet_name == "main" else f" [{wallet_name}]"


_EXIT_WORDS = {
    "stop_loss": ("🛑", "hit its stop"),
    "take_profit": ("🎯", "hit its target"),
    "liquidated": ("💥", "was liquidated"),
}


def nice_condition(condition: Any, threshold: Any) -> str:
    """'BTCUSDT price above 78500.0' -> 'BTCUSDT price above 78,500'."""
    text = str(condition)
    if threshold is None:
        return text
    raw = str(threshold)
    head, sep, tail = text.rpartition(raw)
    return f"{head}{_px(threshold)}{tail}" if sep else text


def alert_fired(entry: Dict[str, Any]) -> None:
    hour = int(time.time() // 3600)
    lines = [
        f"🔔 {nice_condition(entry.get('condition'), entry.get('threshold'))}",
        f"Now: {_px(entry.get('value'))}",
    ]
    if entry.get("note"):
        lines.append(str(entry["note"]))
    if entry.get("disarmed"):
        lines.append("(one-shot alert: it is now off)")
    record(f"alert:{entry.get('alert_id')}:{hour}", "\n".join(lines))


def position_settled(fill: Dict[str, Any], wallet_name: str,
                     currency: str) -> None:
    icon, words = _EXIT_WORDS.get(fill.get("reason"), ("📌", "was closed"))
    text = (
        f"{icon} Paper trade{_wallet_label(wallet_name)}: "
        f"{fill.get('symbol')} {fill.get('side')} {words} at "
        f"{_px(fill.get('exit_price'))}\n"
        f"Result: {_money(fill.get('realised_pnl'), currency)}"
    )
    record(f"position:{wallet_name}:{fill.get('position_id')}:closed", text)


def order_resolved(result: Dict[str, Any], wallet_name: str) -> None:
    outcome = result.get("outcome")
    label = _wallet_label(wallet_name)
    if outcome == "filled":
        text = (
            f"✅ Limit order filled{label}: {result.get('symbol')} "
            f"{result.get('side')} at {_px(result.get('fill_price'))} "
            f"(position #{result.get('position_id')} is open)"
        )
    elif outcome == "expired":
        text = (
            f"⌛ Limit order expired{label}: {result.get('symbol')} at "
            f"{_px(result.get('limit_price'))} was never reached"
        )
    elif outcome == "cancelled_at_fill":
        text = (
            f"⚠️ Limit order cancelled{label}: {result.get('symbol')} was "
            f"reached but the wallet could not pay the entry fee"
        )
    else:
        return
    record(f"order:{wallet_name}:{result.get('order_id')}:{outcome}", text)


# ── The watcher ───────────────────────────────────────────────────────────────

def listening_spaces() -> List[Optional[str]]:
    """``None`` for the owner, then every space with a chat linked."""
    if not token():
        return []
    found: List[Optional[str]] = []
    if chat_for(None):
        found.append(None)
    for entry in spaces.read_registry()["spaces"].values():
        name = entry.get("name")
        if entry.get("telegram_chat") and spaces.valid_name(name or ""):
            found.append(name)
    return found


def _watch_space(space: Optional[str]) -> Dict[str, int]:
    """Settle every wallet and check every alert in one space, then send."""
    from tradingview_mcp.core.services import alert_store, paper_store
    from tradingview_mcp.core.services import alert_service
    from tradingview_mcp.core.services.paper_trading_service import (
        settle_everything,
    )

    spaces.CURRENT.set(space)
    for name in paper_store.list_wallet_names():
        try:
            paper_store.select_wallet(name)
            settle_everything()
        except Exception as exc:  # noqa: BLE001
            _note(f"space={space or 'owner'} wallet={name} settle failed: "
                  f"{type(exc).__name__}: {str(exc)[:120]}")
    paper_store.select_wallet(None)
    if alert_store.db_path().exists():
        try:
            alert_service.check_alerts()
        except Exception as exc:  # noqa: BLE001
            _note(f"space={space or 'owner'} alert check failed: "
                  f"{type(exc).__name__}: {str(exc)[:120]}")
    from tradingview_mcp.core import daily_summary

    daily_summary.maybe_queue()  # after the check, so alert values are fresh
    return flush()


def watch_once() -> Dict[str, int]:
    """One pass over everyone who listens. Each space runs in its own context
    so nothing one sets (space, wallet) leaks into the next."""
    totals = {"sent": 0, "failed": 0}
    for space in listening_spaces():
        try:
            result = contextvars.Context().run(_watch_space, space)
        except Exception as exc:  # noqa: BLE001
            _note(f"space={space or 'owner'} pass failed: "
                  f"{type(exc).__name__}: {str(exc)[:120]}")
            continue
        totals["sent"] += result["sent"]
        totals["failed"] += result["failed"]
    if totals["sent"] or totals["failed"]:
        _note(f"sent={totals['sent']} failed={totals['failed']}")
    return totals


_watcher: Optional[threading.Thread] = None


def start_watcher(first_delay: float = 30.0) -> Optional[threading.Thread]:
    """Start the background loop if Telegram is configured. Idempotent."""
    global _watcher
    minutes = watch_minutes()
    if not token() or not minutes:
        return None
    if _watcher and _watcher.is_alive():
        return _watcher

    def loop() -> None:
        time.sleep(first_delay)
        while True:
            started = time.monotonic()
            try:
                watch_once()
            except Exception as exc:  # noqa: BLE001 - the loop must survive
                _note(f"pass failed: {type(exc).__name__}: {str(exc)[:120]}")
            elapsed = time.monotonic() - started
            time.sleep(max(5.0, minutes * 60 - elapsed))

    _watcher = threading.Thread(target=loop, name="telegram-watcher", daemon=True)
    _watcher.start()
    who = len(listening_spaces())
    _note(f"watcher on: every {minutes:g} min, {who} chat(s) listening")
    return _watcher


# ── Command line ──────────────────────────────────────────────────────────────

def _recent_chats(bot_token: str) -> List[Dict[str, Any]]:
    import requests

    response = requests.get(f"{_API}/bot{bot_token}/getUpdates", timeout=15)
    response.raise_for_status()
    seen: Dict[str, Dict[str, Any]] = {}
    for update in response.json().get("result", []):
        message = update.get("message") or update.get("edited_message") or {}
        chat = message.get("chat") or {}
        if "id" in chat:
            seen[str(chat["id"])] = {
                "chat": str(chat["id"]),
                "name": " ".join(
                    p for p in (chat.get("first_name"), chat.get("last_name"))
                    if p
                ) or chat.get("title") or "",
                "username": chat.get("username") or "",
                "said": (message.get("text") or "")[:40],
            }
    return list(seen.values())


def _set_chat(name: str, chat: Optional[str]) -> bool:
    path = spaces.registry_path()
    raw = spaces.read_registry(path)
    found = False
    for entry in raw["spaces"].values():
        if entry.get("name") == name:
            found = True
            if chat:
                entry["telegram_chat"] = chat
            else:
                entry.pop("telegram_chat", None)
    if found:
        spaces._write_registry(raw, path)
    return found


_USAGE = """usage: python -m tradingview_mcp.core.notify COMMAND
  chats            who has written to the bot (their chat numbers)
  link NAME CHAT   send space NAME's messages to that chat
  unlink NAME      stop sending NAME's messages
  test [NAME]      send a test message (to the owner without NAME)
  summary [NAME] [--dry]
                   send the morning summary now (--dry: only print it)"""


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    bot_token = token()
    if not args or args[0] not in ("chats", "link", "unlink", "test", "summary"):
        print(_USAGE)
        return 2
    command = args[0]
    if not bot_token and command in ("chats", "test"):
        print("TRADINGVIEW_MCP_TELEGRAM_TOKEN is not set.")
        return 1
    if command == "chats":
        chats = _recent_chats(bot_token)
        if not chats:
            print("Nobody has written to the bot recently. Send it a message "
                  "(anything, e.g. /start) and run this again.")
            return 0
        for c in chats:
            handle = f" @{c['username']}" if c["username"] else ""
            print(f"{c['chat']:>15}  {c['name']}{handle}  said: {c['said']!r}")
        return 0
    if command == "link":
        if len(args) != 3 or not args[2].lstrip("-").isdigit():
            print("usage: link NAME CHAT_ID   (the number shown by 'chats')")
            return 2
        if not _set_chat(args[1], args[2]):
            print(f"No space called {args[1]!r}.")
            return 1
        print(f"{args[1]}'s alerts and trades now go to chat {args[2]}.")
        return 0
    if command == "unlink":
        if len(args) != 2 or not _set_chat(args[1], None):
            print("usage: unlink NAME   (an existing space)")
            return 1
        print(f"{args[1]} gets no more Telegram messages.")
        return 0
    if command == "summary":
        dry = "--dry" in args
        rest = [a for a in args[1:] if a != "--dry"]
        space = rest[0] if rest else None
        return contextvars.Context().run(_summary_now, space, dry, bot_token)
    # test
    space = args[1] if len(args) > 1 else None
    chat = chat_for(space)
    if not chat:
        print("No chat is set for "
              + (f"space {space!r}." if space else
                 "the owner (TRADINGVIEW_MCP_TELEGRAM_CHAT_ID)."))
        return 1
    try:
        send_message(chat, "✅ Trading bot: Telegram alerts are working. "
                           "You'll get a message here when an alert fires or "
                           "a paper trade hits its stop or target.",
                     bot_token)
    except SendFailed as exc:
        print(f"Telegram refused: {exc.reason}")
        return 1
    print("Sent. Check Telegram.")
    return 0


def _summary_now(space: Optional[str], dry: bool,
                 bot_token: Optional[str]) -> int:
    from tradingview_mcp.core import daily_summary

    if space is not None and not spaces.valid_name(space):
        print(f"{space!r} is not a space name.")
        return 2
    spaces.CURRENT.set(space)
    text = daily_summary.build(remember=not dry)
    print(text)
    if dry:
        return 0
    chat = chat_for(space)
    if not bot_token or not chat:
        print("\n(not sent: no token, or no chat for "
              + (f"space {space!r})" if space else "the owner)"))
        return 1
    try:
        send_message(chat, text, bot_token)
    except SendFailed as exc:
        print(f"\nTelegram refused: {exc.reason}")
        return 1
    print("\nSent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

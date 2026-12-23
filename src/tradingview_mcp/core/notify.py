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

Sending is careful with Telegram and with the person's phone: at most one
message a second, at most 20 a pass (the rest are folded into one), a stop
when Telegram answers 429 until the time it asks for, and nothing at all
while muted or in quiet hours. A failure that is Telegram's (a 5xx, the
network, a 429) costs the message nothing: it waits for the next pass. A
message still unsent after 6 hours (or after quiet hours, if longer) is
dropped as stale, and one refused for good (a bad chat or token, a blocked
bot) is given up; one short note says how many, instead of a flood or a
silent gap. The arena's final report is never dropped as stale. The last
delivery error is kept and shown by ``status``.

For the owner, each pass also watches the arena: one message when the
recorder or the agent runner stops making passes, or the price feed stops
(no BTC price recorded while the recorder runs), and one when it is seen
working again (a fresh pass, a new price: not merely the first minutes
after a restart, when nothing is judged yet, nor the arena's end). Per
agent: when its drawdown from peak crosses an alert line (5% and 10% by
default; each line at most once per UTC day), when the arena's daily-loss
rule blocks its new trades (once per UTC day), and when it falls below the
arena's total drawdown floor (once each time, not every day it stays
there). What one pass finds for one agent is one message. All of it goes
through the outbox like everything else.

**Commands.** Between passes the watcher reads the owner's chat (getUpdates,
a short long-poll, with the offset saved in the outbox) and answers
read-only commands: /standings [arena], /wallet [name], /status, /summary,
/mute [hours], /unmute, /help. Only the owner's chat is answered, and only
what the owner typed there (a forward is not a command); any other chat is
ignored without a reply (and remembered for ``chats``). After a restart,
commands older than a few minutes are skipped, never replayed. A command
repeated in one poll is answered once, and once the next pass is due the
rest get one "busy" line. No command trades, resets, pauses an agent or
shows a link, a key or a server path. Replies are not held by mute or
quiet hours: they answer what was just asked.

Off unless ``TRADINGVIEW_MCP_TELEGRAM_TOKEN`` is set. Settings:

  TRADINGVIEW_MCP_TELEGRAM_TOKEN    the bot's token, from @BotFather
  TRADINGVIEW_MCP_TELEGRAM_CHAT_ID  the owner's chat
  TRADINGVIEW_MCP_WATCH_MINUTES     minutes between passes, default 5; 0 stops
                                    the watcher (messages from tool calls are
                                    then sent by nothing — leave it on)
  TRADINGVIEW_MCP_QUIET_HOURS       e.g. "23:00-07:00", in the morning
                                    summary's time zone; nothing is sent
                                    then. ``notify quiet`` overrides it.
  TRADINGVIEW_MCP_TELEGRAM_COMMANDS "off" stops reading the owner's chat
  TRADINGVIEW_MCP_DRAWDOWN_ALERTS   drawdown alert lines in %, default "5,10";
                                    "off" for none (rule blocks still alert)

Command line (NAME is a friend's space; without it, the owner's):

  python -m tradingview_mcp.core.notify check            is the token valid (getMe)
  python -m tradingview_mcp.core.notify setup            find your chat and test it
  python -m tradingview_mcp.core.notify chats            who has written to the bot
  python -m tradingview_mcp.core.notify link NAME CHAT   send NAME's messages there
  python -m tradingview_mcp.core.notify unlink NAME
  python -m tradingview_mcp.core.notify test [NAME]      send a test message
  python -m tradingview_mcp.core.notify status [NAME]    delivery, mute, quiet hours
  python -m tradingview_mcp.core.notify mute [8h] [NAME] pause (for 30m, 8h, 2d...)
  python -m tradingview_mcp.core.notify unmute [NAME]
  python -m tradingview_mcp.core.notify quiet 23:00-07:00|off [NAME]

The token is never printed: errors show Telegram's status code and its own
description, and ``check`` and ``setup`` show only the bot's @username.

Linking is done by the owner, never by the friend: a chat that could attach
itself to a space by name could read someone else's trades.
"""
from __future__ import annotations

import contextvars
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from tradingview_mcp.core import spaces

_API = "https://api.telegram.org"
# A message whose attempts reach this is given up: stale, or refused for
# good. Telegram's own trouble (5xx, network, 429) never counts toward it.
_MAX_ATTEMPTS = 12
_KEEP_DAYS = 30             # sent messages older than this are deleted
_TEXT_LIMIT = 3500          # Telegram allows 4096; a note can be long
_TELEGRAM_LIMIT = 4096
_CUT_MARK = "\n… (cut: ask Claude for the rest)"
_STALE_AFTER_S = 6 * 3600   # unsent this long: dropped, not delivered late
_MAX_PER_PASS = 20          # beyond this, the rest are folded into one message
_SEND_GAP_S = 1.0           # Telegram asks for at most one message a second
_NEVER_STALE = ("arena-final-",)   # once per arena: late beats never
_DROPPED_PREFIX = "dropped:"

_init_lock = threading.Lock()
_initialised: set = set()


def _note(line: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"{stamp} [notify] {_scrub(line)}", file=sys.stderr, flush=True)


def _scrub(text: Any, bot_token: Optional[str] = None) -> str:
    """Text safe to print or store: no bot token in it, whatever it was."""
    text = str(text)
    for secret in {bot_token, token()}:
        if secret:
            text = text.replace(secret, "<token>")
    return re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot<token>", text)


def _fit(text: str, limit: int = _TEXT_LIMIT) -> str:
    """``text`` cut to ``limit`` at a blank line or line end, with a visible
    marker, so a cut message says it was cut instead of stopping mid-word."""
    if len(text) <= limit:
        return text
    room = limit - len(_CUT_MARK)
    head = text[:room]
    for sep in ("\n\n", "\n"):
        at = head.rfind(sep)
        if at >= room // 2:
            head = head[:at]
            break
    return head.rstrip() + _CUT_MARK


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
    """What a tool can tell a person about push notifications here.

    ``telegram`` says whether it is set up. When something stands in the
    way of delivery, it says so too: the last error Telegram gave and since
    when, how many messages wait, a mute, quiet hours.
    """
    on = chat_here() is not None
    minutes = watch_minutes()
    out: Dict[str, Any] = {
        "telegram": "on" if on else "off",
        "checked_every_minutes": minutes if on and minutes else None,
    }
    if on:
        try:
            out.update(_delivery_state())
        except Exception:  # noqa: BLE001 - status must answer whatever happens
            pass
    return out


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
            # Mute, quiet hours and the last delivery error: per space, so
            # they live with that space's messages.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS settings ("
                " key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            # Who wrote to the bot, kept by the command reader: once it
            # confirms updates, ``chats`` can no longer see them live.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS chats ("
                " chat TEXT PRIMARY KEY, type TEXT, name TEXT, username TEXT,"
                " said TEXT, seen_at TEXT NOT NULL)"
            )
            conn.commit()
            _initialised.add(key)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")


def _get(name: str) -> Optional[str]:
    """A setting of this space's outbox; None if unset or no outbox yet."""
    if not outbox_path().exists():
        return None
    with _connect() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?",
                           (name,)).fetchone()
    return None if row is None else row["value"]


def _put(name: str, value: Optional[str]) -> None:
    with _connect() as conn:
        if value is None:
            conn.execute("DELETE FROM settings WHERE key = ?", (name,))
        else:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (name, value),
            )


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
                (key, _now(), _fit(text)),
            )
        return cur.rowcount > 0
    except Exception as exc:  # noqa: BLE001
        _note(f"could not queue {key}: {type(exc).__name__}: {exc}")
        return False


def mark_sent(key: str, text: str) -> bool:
    """Record ``key`` as delivered, for a message sent some other way (the
    morning summary sent by hand). A queued copy is not sent again."""
    try:
        now = _now()
        with _connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO messages (key, created_at, text, sent_at,"
                " attempts) VALUES (?, ?, ?, ?, 1)",
                (key, now, _fit(text), now),
            )
            conn.execute("UPDATE messages SET sent_at = ? WHERE key = ? AND"
                         " sent_at IS NULL", (now, key))
        return True
    except Exception as exc:  # noqa: BLE001
        _note(f"could not mark {key} sent: {type(exc).__name__}")
        return False


def pending() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE sent_at IS NULL AND attempts < ? "
            "ORDER BY id",
            (_MAX_ATTEMPTS,),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Mute and quiet hours ──────────────────────────────────────────────────────

def mute(until: Optional[datetime] = None) -> Dict[str, Any]:
    """Send nothing from this space until ``until`` (UTC), or until unmuted.

    Messages keep being queued meanwhile; those still under 6 hours old go
    out when the mute ends, older ones are dropped with one note."""
    value = "forever" if until is None else until.astimezone(timezone.utc).isoformat(
        timespec="seconds")
    _put("muted_until", value)
    return {"muted_until": None if until is None else value,
            "muted": "until unmuted" if until is None else f"until {value}"}


def unmute() -> Dict[str, Any]:
    _put("muted_until", None)
    return {"muted": False}


def muted_until(now: Optional[float] = None) -> Optional[str]:
    """``"forever"``, the ISO time the mute ends, or None when not muted."""
    value = _get("muted_until")
    if not value or value == "forever":
        return value or None
    try:
        ends = datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None
    return value if ends > (now if now is not None else time.time()) else None


def _parse_hours(spec: str) -> Optional[Tuple[dtime, dtime]]:
    raw = (spec or "").strip().lower()
    if raw in ("", "off", "no", "none", "0", "false"):
        return None
    try:
        first, second = raw.replace(" ", "").split("-")
        h1, m1 = first.split(":")
        h2, m2 = second.split(":")
        start, end = dtime(int(h1), int(m1)), dtime(int(h2), int(m2))
    except ValueError:
        raise ValueError(f"{spec!r} is not HH:MM-HH:MM") from None
    return None if start == end else (start, end)


def set_quiet_hours(spec: Optional[str]) -> Dict[str, Any]:
    """Set this space's quiet hours ("23:00-07:00"), or "off". Overrides
    TRADINGVIEW_MCP_QUIET_HOURS. Raises ValueError on a bad spec."""
    window = _parse_hours(spec or "off")
    _put("quiet_hours", "off" if window is None else
         f"{window[0]:%H:%M}-{window[1]:%H:%M}")
    return {"quiet_hours": _quiet_label()}


def quiet_hours() -> Optional[Tuple[dtime, dtime]]:
    """This space's quiet window, or None. Never raises."""
    stored = None
    try:
        stored = _get("quiet_hours")
    except Exception:  # noqa: BLE001
        pass
    spec = stored if stored is not None else os.environ.get(
        "TRADINGVIEW_MCP_QUIET_HOURS", "")
    try:
        return _parse_hours(spec)
    except ValueError:
        _note(f"quiet hours {spec!r} are not HH:MM-HH:MM; ignored")
        return None


def _zone():
    from tradingview_mcp.core import daily_summary

    return daily_summary.zone()


def in_quiet_hours(now: Optional[datetime] = None) -> bool:
    window = quiet_hours()
    if window is None:
        return False
    start, end = window
    local = (now or datetime.now(timezone.utc)).astimezone(_zone()).time()
    if start < end:
        return start <= local < end
    return local >= start or local < end   # the window spans midnight


def _quiet_length_s() -> float:
    window = quiet_hours()
    if window is None:
        return 0.0
    start, end = (t.hour * 60 + t.minute for t in window)
    return ((end - start) % 1440) * 60.0


def _quiet_label() -> Optional[str]:
    window = quiet_hours()
    if window is None:
        return None
    name = getattr(_zone(), "key", None) or "UTC"
    return f"{window[0]:%H:%M}-{window[1]:%H:%M} ({name})"


def _held(now: float) -> Optional[str]:
    """Why nothing may be sent right now, or None."""
    if muted_until(now):
        return "muted"
    if in_quiet_hours(datetime.fromtimestamp(now, tz=timezone.utc)):
        return "quiet hours"
    try:
        if float(_get("retry_at") or 0) > now:
            return "Telegram asked to wait"
    except ValueError:
        pass
    return None


def _delivery_state() -> Dict[str, Any]:
    """Status fields, only those with something to say."""
    out: Dict[str, Any] = {}
    if not outbox_path().exists():
        label = _quiet_label()
        return {"quiet_hours": label} if label else {}
    error = _get("last_error")
    held = _held(time.time())
    if error:
        out["delivery"] = f"failing: {error}"
        out["failing_since"] = _get("failing_since")
        out["last_sent_at"] = _get("last_sent_at")
    muted = muted_until()
    if muted:
        out["muted_until"] = "until unmuted" if muted == "forever" else muted
    label = _quiet_label()
    if label:
        out["quiet_hours"] = label
    if error or held:
        with _connect() as conn:
            waiting = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE sent_at IS NULL AND"
                " attempts < ?", (_MAX_ATTEMPTS,)).fetchone()[0]
        if waiting:
            out["unsent"] = waiting
        if held:
            out["held"] = held
    return {k: v for k, v in out.items() if v is not None}


# ── Sending ───────────────────────────────────────────────────────────────────

class SendFailed(Exception):
    def __init__(self, reason: str, permanent: bool = False,
                 retry_after: Optional[float] = None):
        super().__init__(reason)
        self.reason = reason
        self.permanent = permanent
        self.retry_after = retry_after


def _call(method: str, bot_token: str, payload: Optional[dict] = None,
          timeout: float = 15) -> Any:
    """One Telegram Bot API call. Returns its ``result``; raises SendFailed
    with Telegram's status and description, never the URL (it holds the
    token) and never another exception (its text could hold the URL).
    ``timeout``: seconds to wait for the answer (a long-poll needs more)."""
    import requests

    url = f"{_API}/bot{bot_token}/{method}"
    try:
        if payload is None:
            response = requests.get(url, timeout=timeout)
        else:
            response = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        # "from None": a traceback of the original would print the URL.
        raise SendFailed(f"could not reach Telegram ({type(exc).__name__})") from None
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {"description": _scrub(response.text[:120], bot_token)}
    if response.status_code == 200 and body.get("ok", True):
        return body.get("result")
    description = body.get("description") or getattr(response, "reason", "") or ""
    retry_after = None
    if response.status_code == 429:
        try:
            retry_after = float((body.get("parameters") or {}).get("retry_after"))
        except (TypeError, ValueError):
            retry_after = 30.0
    # 400 (bad chat), 401 (bad token), 403 (bot blocked) and 404 (no such
    # bot) do not get better by retrying; 429 and 5xx do.
    permanent = response.status_code in (400, 401, 403, 404)
    raise SendFailed(_scrub(f"HTTP {response.status_code}: {description}",
                            bot_token)[:200],
                     permanent=permanent, retry_after=retry_after)


def send_message(chat: str, text: str, bot_token: Optional[str] = None) -> None:
    """One Telegram message. Raises SendFailed, never anything else."""
    bot_token = bot_token or token()
    if not bot_token:
        raise SendFailed("no bot token is set", permanent=True)
    _call("sendMessage", bot_token,
          {"chat_id": chat, "text": _fit(text, _TELEGRAM_LIMIT),
           "disable_web_page_preview": True})


def bot_username(bot_token: Optional[str] = None) -> str:
    """The bot's @username, from getMe: proof the token works."""
    bot_token = bot_token or token()
    if not bot_token:
        raise SendFailed("no bot token is set", permanent=True)
    me = _call("getMe", bot_token) or {}
    return str(me.get("username") or me.get("first_name") or "?")


def _wait(seconds: float) -> None:
    time.sleep(seconds)


def _delivered(row_ids: List[int]) -> None:
    now = _now()
    with _connect() as conn:
        conn.executemany(
            "UPDATE messages SET sent_at = ?, attempts = attempts + 1, "
            "last_error = NULL WHERE id = ?", [(now, i) for i in row_ids])
    if _get("last_error"):
        _note("delivery works again")
    for name in ("last_error", "failing_since"):
        _put(name, None)
    _put("last_sent_at", now)


def _failed(exc: SendFailed, rows: List[Dict[str, Any]]) -> None:
    # Only a refusal for good gives a message up, and the note counts it.
    # A 429, a 5xx or the network is Telegram's trouble, not the message's:
    # no attempt is spent, the outbox waits for the next pass, and age alone
    # (_drop_stale) decides when news is too old to send. Spending attempts
    # here used to give up the head of the queue, the arena's final report
    # included, after about an hour of outage, and silently.
    given_up = 0
    with _connect() as conn:
        for row in rows:
            attempts = _MAX_ATTEMPTS if exc.permanent else row["attempts"]
            if exc.permanent and not row["key"].startswith(_DROPPED_PREFIX):
                given_up += 1
            conn.execute(
                "UPDATE messages SET attempts = ?, last_error = ? WHERE id = ?",
                (attempts, exc.reason, row["id"]))
    if given_up:
        _put("dropped_unreported",
             str(int(_get("dropped_unreported") or 0) + given_up))
    if exc.retry_after is not None:
        _put("retry_at", str(time.time() + max(1.0, exc.retry_after)))
    if _get("last_error") != exc.reason:
        # Logged once per kind of error, not once a pass.
        _note(f"Telegram refused a message: {exc.reason}")
    if not _get("last_error"):
        _put("failing_since", _now())
    _put("last_error", exc.reason)


def _drop_stale(now: float) -> int:
    """Give up messages too old to be news. Returns how many real messages
    went (notes about earlier drops are replaced, not counted)."""
    max_age = max(_STALE_AFTER_S, _quiet_length_s() + 3600.0)
    cutoff = _iso(now - max_age)
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, key FROM messages WHERE sent_at IS NULL AND attempts < ?"
            " AND created_at < ?", (_MAX_ATTEMPTS, cutoff)).fetchall()
        doomed = [r for r in rows if not r["key"].startswith(_NEVER_STALE)]
        conn.executemany(
            "UPDATE messages SET attempts = ?, last_error = ? WHERE id = ?",
            [(_MAX_ATTEMPTS, "stale: not sent", r["id"]) for r in doomed])
    dropped = sum(1 for r in doomed if not r["key"].startswith(_DROPPED_PREFIX))
    unreported = int(_get("dropped_unreported") or 0) + dropped
    if dropped:
        _note(f"dropped {dropped} message(s) older than {max_age / 3600:g} h")
        _put("dropped_unreported", str(unreported))
    if not unreported:
        return dropped
    # Stale drops and refusals for good (counted in _failed) alike.
    text = (f"⏸ {unreported} older message(s) were not sent (muted, quiet "
            f"hours, or Telegram unreachable or refusing them; news over "
            f"{max_age / 3600:g} hours old is not sent late). Ask Claude for "
            "your wallet, alerts and arena to catch up.")
    with _connect() as conn:
        live = conn.execute(
            "SELECT text FROM messages WHERE key LIKE ? AND sent_at IS NULL"
            " AND attempts < ?", (_DROPPED_PREFIX + "%", _MAX_ATTEMPTS)).fetchone()
        if live is None or live["text"] != text:
            # One note at a time, carrying the running count: an older unsent
            # note is replaced, so a long outage cannot pile notes up.
            conn.execute("DELETE FROM messages WHERE key LIKE ? AND sent_at IS NULL",
                         (_DROPPED_PREFIX + "%",))
            conn.execute(
                "INSERT OR IGNORE INTO messages (key, created_at, text) VALUES (?, ?, ?)",
                (f"{_DROPPED_PREFIX}{int(now)}:{unreported}", _now(), text))
    return dropped


def _digest(rows: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """As many whole messages as fit in one, and the rows they cover."""
    head = "📦 {n} more update(s):"
    taken: List[Dict[str, Any]] = []
    body = ""
    for row in rows:
        candidate = body + "\n\n" + row["text"]
        if taken and len(head) + len(candidate) + 60 > _TEXT_LIMIT:
            break
        body = candidate
        taken.append(row)
    text = head.format(n=len(taken)) + body
    left = len(rows) - len(taken)
    if left:
        text += f"\n\n(+{left} more in the next message)"
    return _fit(text), taken


def flush(now: Optional[float] = None) -> Dict[str, int]:
    """Send what this space's outbox holds. ``{"sent": n, "failed": m}``.

    In order, one a second, at most ``_MAX_PER_PASS`` messages a pass (the
    rest folded into one); nothing while muted, in quiet hours or told by
    Telegram to wait. A failure stops the pass, so later news never
    overtakes earlier news."""
    chat = chat_here()
    if chat is None or not outbox_path().exists():
        return {"sent": 0, "failed": 0}
    now = time.time() if now is None else now
    if _held(now):
        _forget_old()
        return {"sent": 0, "failed": 0}
    _drop_stale(now)
    # The note about dropped messages first: it explains the gap before it.
    rows = sorted(pending(), key=lambda r: (not r["key"].startswith(_DROPPED_PREFIX),
                                            r["id"]))
    singles = rows if len(rows) <= _MAX_PER_PASS else rows[:_MAX_PER_PASS - 1]
    batches: List[Tuple[str, List[Dict[str, Any]]]] = [(r["text"], [r]) for r in singles]
    if len(rows) > len(singles):
        batches.append(_digest(rows[len(singles):]))
    sent = failed = 0
    for i, (text, covered) in enumerate(batches):
        if i:
            _wait(_SEND_GAP_S)
        try:
            send_message(chat, text)
        except SendFailed as exc:
            failed += 1
            _failed(exc, covered)
            break
        sent += 1
        _delivered([r["id"] for r in covered])
        if any(r["key"].startswith(_DROPPED_PREFIX) for r in covered):
            _put("dropped_unreported", None)
    _forget_old()
    return {"sent": sent, "failed": failed}


def _forget_old() -> None:
    """Delete messages older than ``_KEEP_DAYS``, sent or not."""
    with _connect() as conn:
        cutoff = _iso(time.time() - _KEEP_DAYS * 86400)
        conn.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,))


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


def _span(seconds: Optional[float]) -> str:
    """A length of time in words: "4 min", "2.5 h", "3.0 days"."""
    if seconds is None:
        return "?"
    minutes = max(0, int(float(seconds) // 60))
    if minutes < 60:
        return f"{minutes} min"
    hours = minutes / 60
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} days"


# ── Arena watch: health and drawdown ──────────────────────────────────────────
# The owner's pass only. Each check reads the arena store and queues through
# the outbox, so mute, quiet hours, stale drops and key dedup all apply. The
# small state each needs (what was already said) lives in the owner's outbox
# settings, not in the arena store.

_DRAWDOWN_DEFAULT = (5.0, 10.0)
_HEALTH_NAMES = {"recorder": "The arena recorder", "runner": "The agent runner",
                 "feed": "The price feed"}
_HEALTH_PREFIX = "health-"


def drawdown_levels() -> Tuple[float, ...]:
    """The drawdown alert lines, in %, from TRADINGVIEW_MCP_DRAWDOWN_ALERTS
    ("5,10" by default; "off" for none)."""
    raw = os.environ.get("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "").strip().lower()
    if raw in ("off", "no", "none", "0", "false"):
        return ()
    if not raw:
        return _DRAWDOWN_DEFAULT
    levels = set()
    for part in raw.replace(";", ",").split(","):
        try:
            value = float(part.strip().rstrip("%"))
        except ValueError:
            continue
        if 0 < value < 100:
            levels.add(value)
    if not levels:
        _note(f"TRADINGVIEW_MCP_DRAWDOWN_ALERTS={raw!r} has no level between 0 "
              "and 100; using 5,10")
        return _DRAWDOWN_DEFAULT
    return tuple(sorted(levels))


def _arena_messages_on() -> bool:
    """TRADINGVIEW_MCP_ARENA_TELEGRAM=off silences every arena message."""
    mode = os.environ.get("TRADINGVIEW_MCP_ARENA_TELEGRAM", "trades").strip().lower()
    return mode not in ("off", "no", "0", "false")


def arena_watch(now_ms: Optional[int] = None) -> Dict[str, int]:
    """The owner's arena checks for one pass: health, then each agent's
    drawdown. Returns how many messages each queued. Never raises."""
    out = {"health": 0, "drawdown": 0}
    try:
        if (spaces.CURRENT.get() is not None or chat_here() is None
                or not _arena_messages_on()):
            return out
        from tradingview_mcp.core.arena import store

        if not store.db_path().exists():
            return out
    except Exception:  # noqa: BLE001
        return out
    for name, check in (("health", health_check), ("drawdown", drawdown_check)):
        try:
            out[name] = check(now_ms)
        except Exception as exc:  # noqa: BLE001 - the rest of the pass still runs
            _note(f"arena {name} check failed: {type(exc).__name__}: {str(exc)[:120]}")
    return out


def health_problems(now_ms: Optional[int] = None) -> Dict[str, str]:
    """What is wrong with the arena's background work now, by kind
    ("recorder", "runner", "feed"); empty when all is well.

    The recorder and the runner are late by the same measure as /health and
    the standings (``heartbeat_state``): only while an arena runs, never in
    the first minutes after a restart. A runner with Claude agents off still
    beats (it runs the rule bots), so "off" is not a problem. The feed fails
    when no BTC price is recorded for a few ticks while the recorder runs."""
    from tradingview_mcp.core.arena import recorder, service, store

    now = now_ms if now_ms is not None else store.now_ms()
    beats = service.heartbeat_state(now)
    problems: Dict[str, str] = {}
    for kind in ("recorder", "runner"):
        info = beats.get(kind) or {}
        if not info.get("stale"):
            continue
        age = info.get("age_seconds")
        late = _span(info.get("late_after_seconds"))
        problems[kind] = (
            f"{_HEALTH_NAMES[kind]} has made no pass "
            + ("since the server started" if age is None else f"for {_span(age)}")
            + f" (late after {late}). "
            + ("Arena values are not being updated." if kind == "recorder"
               else "Agents are not being run."))
    if beats.get("arena_running") and "recorder" not in problems:
        tick = recorder.tick_minutes()
        limit = int(max(3 * tick, 15) * 60_000)
        if now - int(getattr(service, "_STARTED_MS", 0) or 0) > limit:
            for arena in store.list_arenas():
                if store.arena_state(arena, now) != "running":
                    continue
                bench = store.equity_series(arena["id"], 0)
                newest = int(bench[-1]["at_ms"]) if bench else 0
                since = max(newest, int(arena["starts_ms"]))
                if now - since > limit:
                    problems["feed"] = (
                        f"No {arena.get('benchmark') or 'BTC'} price recorded for "
                        f"{_span((now - since) / 1000)} while the recorder runs: "
                        "the price feed is failing, so arena values are stale.")
                    break
    return problems


def _rewrite_unsent(key: str, text: str) -> bool:
    """Replace a queued message's text if it has not gone out yet."""
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE messages SET text = ? WHERE key = ? AND sent_at IS NULL"
            " AND attempts < ?", (_fit(text), key, _MAX_ATTEMPTS))
    return cur.rowcount > 0


def _came_back(kind: str, state: Dict[str, Any], now: int,
               beats: Dict[str, Any]) -> bool:
    """Whether there is proof that ``kind`` works again. No warning now is
    not proof: ``heartbeat_state`` judges nothing in the first minutes after
    a restart, nor once no arena runs, and the feed is not judged while the
    recorder is late. The recorder or the runner is back when its last pass
    is within its limit; the feed when a running arena got a benchmark
    price after the warning."""
    from tradingview_mcp.core.arena import store

    if kind in ("recorder", "runner"):
        info = beats.get(kind) or {}
        age, limit = info.get("age_seconds"), info.get("late_after_seconds")
        return age is not None and limit is not None and age <= limit
    since = int(state.get("since") or 0)
    for arena in store.list_arenas():
        if store.arena_state(arena, now) != "running":
            continue
        bench = store.equity_series(arena["id"], 0)
        if bench and int(bench[-1]["at_ms"]) > since:
            return True
    return False


def health_check(now_ms: Optional[int] = None) -> int:
    """One message when a problem starts, one when it is seen working again:
    per kind, per episode. A warning still unsent when the problem ends
    (muted, quiet hours) is rewritten to say both, so the phone gets one
    message, not "down" then "back". Without proof it works again (the
    first minutes after a restart) the episode stays open; if the arena
    ended meanwhile it is closed without a word. Returns how many messages
    were queued."""
    from tradingview_mcp.core.arena import service, store

    now = now_ms if now_ms is not None else store.now_ms()
    problems = health_problems(now)
    beats = service.heartbeat_state(now)
    queued = 0
    for kind in _HEALTH_NAMES:
        setting = _HEALTH_PREFIX + kind
        try:
            state = json.loads(_get(setting) or "null")
        except ValueError:
            state = None
        if state is not None and not isinstance(state, dict):
            state = None
        problem = problems.get(kind)
        if problem and not state:
            key = f"health:{kind}:{now}"
            if record(key, f"⚠️ {problem}"):
                queued += 1
            _put(setting, json.dumps({"since": now, "key": key}))
        elif state and not problem:
            if not _came_back(kind, state, now, beats):
                if not beats.get("arena_running"):
                    # The arena ended while it was down: nothing is watched
                    # any more, and nothing shows it is back.
                    _put(setting, None)
                # Else not judged yet (just restarted): still down for all
                # we know, so neither "back" nor a second warning.
                continue
            _put(setting, None)
            lasted = _span((now - int(state.get("since") or now)) / 1000)
            name = _HEALTH_NAMES[kind]
            if _rewrite_unsent(str(state.get("key")),
                               f"ℹ️ {name} stopped for about {lasted} and is "
                               "working again. Nothing to do."):
                continue
            if record(f"health-ok:{kind}:{state.get('since')}",
                      f"✅ {name} is working again (it was down for about {lasted})."):
                queued += 1
    return queued


def _levels_said_today(setting: str, day: str) -> set:
    """The drawdown lines already said for an agent on ``day`` (UTC)."""
    try:
        said = json.loads(_get(setting) or "null")
    except ValueError:
        said = None
    if not isinstance(said, dict) or said.get("day") != day:
        return set()
    try:
        return {float(v) for v in said.get("levels") or []}
    except (TypeError, ValueError):
        return set()


def _risk_message(who: str, events: List[Tuple[str, str, str]]) -> str:
    """One agent's news from one pass as one message: ``events`` are
    (key, icon, text) in the order found."""
    if len(events) == 1:
        _, icon, text = events[0]
        return f"{icon} {who}: {text}"
    icon = "🛑" if any(e[1] == "🛑" for e in events) else "📉"
    return f"{icon} {who}:\n" + "\n".join(f"• {text}" for _, _, text in events)


def drawdown_check(now_ms: Optional[int] = None) -> int:
    """Per agent of each running arena, from its recorded equity:

      * its drawdown from peak crossing an alert line (``drawdown_levels``):
        the highest line crossed, again only after it has come back above
        that line, and each line at most once per UTC day;
      * the arena's daily-loss rule blocking its new trades: once per UTC
        day;
      * the arena's total drawdown floor blocking its new trades: once when
        it falls below, again only after it has been back above. A blocked
        agent usually stays below, and a message every day says nothing new.

    What one pass finds for one agent is one message (the first pass after
    a deploy can find all three). Returns how many messages were queued."""
    from tradingview_mcp.core.arena import rules, store

    now = now_ms if now_ms is not None else store.now_ms()
    day = time.strftime("%Y-%m-%d", time.gmtime(now / 1000))
    levels = drawdown_levels()
    queued = 0
    for arena in store.list_arenas():
        if store.arena_state(arena, now) != "running":
            continue
        title = arena.get("title") or arena["name"]
        currency = arena.get("currency") or "USDT"
        start = float(arena["starting_balance"])
        stored_rules = arena.get("rules") or {}
        day_limit = {**store.DEFAULT_RULES, **stored_rules}.get("max_daily_loss_pct")
        floor_pct = stored_rules.get("max_total_drawdown_pct")
        for agent in store.list_agents(arena["id"], include_retired=False):
            series = store.equity_series(arena["id"], agent["id"])
            if not series:
                continue
            values = [start, *(float(r["equity"]) for r in series)]
            equity, peak = values[-1], max(values)
            who = f"{agent['name']} · {title}"
            at = time.strftime("%H:%M UTC", time.gmtime(int(series[-1]["at_ms"]) / 1000))
            events: List[Tuple[str, str, str]] = []

            setting = f"dd-level-{agent['id']}"
            try:
                told = float(_get(setting) or 0)
            except ValueError:
                told = 0.0
            drawdown = (peak - equity) / peak * 100 if peak > 0 else 0.0
            crossed = max((lv for lv in levels if drawdown >= lv), default=0.0)
            said_key = f"dd-said-{agent['id']}"
            said = _levels_said_today(said_key, day)
            if crossed > told and crossed not in said:
                events.append((
                    f"arena-dd:{agent['id']}:{day}:{crossed:g}", "📉",
                    f"{drawdown:.1f}% below its peak ({peak:,.2f} → "
                    f"{equity:,.2f} {currency} at {at}), past the {crossed:g}% "
                    "alert line."))
                _put(said_key, json.dumps({"day": day,
                                           "levels": sorted(said | {crossed})}))
            if crossed != told:
                _put(setting, f"{crossed:g}" if crossed else None)

            day_start = rules.day_start_equity(agent, arena)
            if day_limit and day_start > 0:
                loss = (day_start - equity) / day_start * 100
                loss_key = f"dayloss-said-{agent['id']}"
                if loss >= float(day_limit) and _get(loss_key) != day:
                    events.append((
                        f"arena-dayloss:{agent['id']}:{day}", "🛑",
                        f"down {loss:.1f}% today ({day_start:,.2f} → "
                        f"{equity:,.2f} {currency} at {at}). The arena's "
                        f"{float(day_limit):g}% daily-loss rule blocks its new "
                        "trades until 00:00 UTC; open positions keep their stops."))
                    _put(loss_key, day)

            floor_key = f"floor-{agent['id']}"
            below = (start - equity) / start * 100 if start > 0 else 0.0
            under = floor_pct is not None and start > 0 and below > float(floor_pct)
            if under and not _get(floor_key):
                events.append((
                    f"arena-floor:{agent['id']}:{now}", "🛑",
                    f"{below:.1f}% below its start ({start:,.2f} → "
                    f"{equity:,.2f} {currency} at {at}). The arena's "
                    f"{float(floor_pct):g}% drawdown rule blocks its new "
                    "trades; open positions keep their stops."))
                _put(floor_key, "1")
            elif not under and _get(floor_key):
                _put(floor_key, None)   # back above: a new fall is news again

            if events and record(events[0][0], _risk_message(who, events)):
                queued += 1
    return queued


# ── Commands from the owner's chat ────────────────────────────────────────────
# Read between watcher passes (``_idle_until``), in the watcher's own thread.
# Each getUpdates call long-polls for at most _POLL_TIMEOUT_S, so a command
# is answered within seconds. A command repeated in one poll is answered
# once, and once the next pass is due the rest get one "busy" line instead
# of an answer, so the pass waits for one slow answer at most.

_POLL_TIMEOUT_S = 20
_POLL_BACKOFF_S = 30.0          # after a failed poll (network, 409, bad token)
_FIRST_POLL_MAX_AGE_S = 300     # after a restart: older commands are skipped
_MAX_COMMAND_AGE_S = 1800       # never answer a command older than this
_MAX_REPLIES_PER_POLL = 5
_UPDATES_PER_CALL = 100         # the most getUpdates hands out in one call
_MUTE_DEFAULT_H = 8.0
_MUTE_MAX_H = 7 * 24.0
_OFFSET_KEY = "telegram_update_offset"
_KEEP_CHATS = 50
# "live": the backlog that waited through a restart has been read (a batch
# came back short), so the restart's tighter age limit no longer applies.
_poll_state: Dict[str, Any] = {"live": False, "error": None}
# Set on a message whose text came from somewhere else: a forward, or a
# message composed through an inline bot. Such text is never a command.
_NOT_TYPED = ("forward_origin", "forward_from", "forward_from_chat",
              "forward_sender_name", "forward_date", "is_automatic_forward",
              "via_bot")

_HELP = (
    "Commands (read-only: nothing here trades or changes an agent):\n"
    "/standings [arena]: the arena leaderboard\n"
    "/wallet [name]: your paper wallet, or one by name\n"
    "/status: server health (recorder, runner, budget, pauses)\n"
    "/summary: the morning summary, now\n"
    "/mute [hours]: silence alerts (8 h if no number; 30m and 2d work too)\n"
    "/unmute: send alerts again\n"
    "/help: this list"
)


def commands_on() -> bool:
    """Whether the watcher reads the owner's chat: a token and an owner chat,
    unless TRADINGVIEW_MCP_TELEGRAM_COMMANDS is off."""
    raw = os.environ.get("TRADINGVIEW_MCP_TELEGRAM_COMMANDS", "").strip().lower()
    if raw in ("off", "no", "0", "false"):
        return False
    return bool(token() and chat_for(None))


def _chat_entry(message: Dict[str, Any]) -> Optional[Dict[str, str]]:
    chat = message.get("chat") or {}
    if "id" not in chat:
        return None
    return {
        "chat": str(chat["id"]),
        "type": chat.get("type") or "",
        "name": " ".join(p for p in (chat.get("first_name"), chat.get("last_name"))
                         if p) or chat.get("title") or "",
        "username": chat.get("username") or "",
        "said": (message.get("text") or "")[:40],
    }


def _remember_chat(message: Dict[str, Any]) -> None:
    """Note who wrote, for ``notify chats``: the reader confirms updates, so
    Telegram no longer hands them to anyone else."""
    entry = _chat_entry(message)
    if entry is None:
        return
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chats (chat, type, name, username, said, seen_at)"
            " VALUES (:chat, :type, :name, :username, :said, :seen_at)"
            " ON CONFLICT(chat) DO UPDATE SET type = excluded.type,"
            " name = excluded.name, username = excluded.username,"
            " said = excluded.said, seen_at = excluded.seen_at",
            {**entry, "seen_at": _now()})
        conn.execute("DELETE FROM chats WHERE chat NOT IN (SELECT chat FROM chats"
                     " ORDER BY seen_at DESC LIMIT ?)", (_KEEP_CHATS,))


def _stored_chats() -> List[Dict[str, str]]:
    if not outbox_path().exists():
        return []
    with _connect() as conn:
        rows = conn.execute("SELECT chat, type, name, username, said FROM chats"
                            " ORDER BY seen_at").fetchall()
    return [{k: (r[k] or "") for k in r.keys()} for r in rows]


def _mute_hours(arg: Optional[str]) -> Optional[float]:
    """Hours asked for by /mute, before the 7-day cap: none given is 8; "2"
    is hours; 30m, 2h, 2d work. None for anything else: zero or less, and
    what is not a finite number ("nan", "inf", "1e400")."""
    if arg is None:
        return _MUTE_DEFAULT_H
    raw = arg.strip().lower()
    try:
        hours = float(raw)
    except ValueError:
        match = _DURATION.match(raw)
        if not match:
            return None
        hours = float(match.group(1)) * {"m": 1 / 60, "h": 1.0, "d": 24.0}[match.group(2)]
    if not math.isfinite(hours) or hours <= 0:
        return None
    return hours


def _cmd_standings(args: List[str]) -> str:
    from tradingview_mcp.core import daily_summary

    return daily_summary.arena_text(args[0] if args else None)


def _cmd_wallet(args: List[str]) -> str:
    from tradingview_mcp.core import daily_summary

    return daily_summary.wallet_text(args[0] if args else None)


def _cmd_status(args: List[str]) -> str:
    from tradingview_mcp.core import daily_summary

    return daily_summary.status_text()


def _cmd_summary(args: List[str]):
    from tradingview_mcp.core import daily_summary

    # A preview does not move tomorrow's "since yesterday" baseline; once
    # sent, it counts as today's summary like ``notify summary`` does.
    text = daily_summary.build(remember=False)
    return text, lambda: daily_summary.note_sent_by_hand(text)


def _cmd_mute(args: List[str]) -> str:
    asked = _mute_hours(args[0] if args else None)
    if asked is None:
        return "Use /mute (8 hours), /mute 2 (hours), /mute 30m or /mute 2d."
    until = datetime.now(timezone.utc) + timedelta(hours=min(asked, _MUTE_MAX_H))
    mute(until)
    zone = _zone()
    capped = (f" (capped at {_MUTE_MAX_H / 24:g} days)" if asked > _MUTE_MAX_H
              else "")
    # The date too: a week's mute ends on the same weekday, at about now.
    return (f"🔕 Muted until {until.astimezone(zone):%a %d %b %H:%M} "
            f"({getattr(zone, 'key', None) or 'UTC'}){capped}. Alerts wait; "
            "those over 6 hours old are then dropped. /unmute to resume.")


def _cmd_unmute(args: List[str]):
    unmute()
    return "🔔 Unmuted. Waiting messages go out now.", flush


def _cmd_help(args: List[str]) -> str:
    return _HELP


_BOT_COMMANDS: Dict[str, Callable[[List[str]], Any]] = {
    "standings": _cmd_standings, "wallet": _cmd_wallet, "status": _cmd_status,
    "summary": _cmd_summary, "mute": _cmd_mute, "unmute": _cmd_unmute,
    "help": _cmd_help, "start": _cmd_help,
}


def _command_name(text: str) -> str:
    """"/Help@SomeBot x" -> "help": lower case, letters, digits and _ only,
    so a reply that names it echoes nothing odd."""
    words = text.split() or ["/"]
    return re.sub(r"[^a-z0-9_]", "", words[0][1:].split("@", 1)[0].lower())[:32]


def _command_key(text: str) -> Tuple[str, ...]:
    """What makes two commands the same question: the name and the
    arguments ``answer`` reads, in lower case."""
    return (_command_name(text), *(w.lower() for w in text.split()[1:3]))


def answer(text: str) -> Tuple[str, Optional[Callable[[], Any]]]:
    """The reply to one command from the owner, and what to do once it is
    sent (or None). Never raises: a failure is the reply."""
    words = text.split()
    command = _command_name(text)
    handler = _BOT_COMMANDS.get(command)
    if handler is None:
        return f"Unknown command /{command}. /help lists what I answer.", None
    try:
        out = handler(words[1:3])
    except Exception as exc:  # noqa: BLE001
        _note(f"/{command} failed: {type(exc).__name__}: {str(exc)[:120]}")
        return (f"Could not answer /{command} just now ({type(exc).__name__}). "
                "Try again in a few minutes."), None
    reply, after = out if isinstance(out, tuple) else (out, None)
    return _fit(str(reply)), after


def poll_commands(timeout: float = 0, now: Optional[float] = None,
                  deadline: Optional[float] = None,
                  clock: Callable[[], float] = time.monotonic) -> int:
    """One getUpdates call: answer the owner's commands, note who else wrote,
    answer nobody else. Returns how many commands were answered. Raises
    SendFailed when Telegram refuses the call (a 409 means another reader is
    polling). ``deadline``: a ``clock`` time (the next pass) after which no
    further command is answered; those left get one "busy" line."""
    bot = token()
    owner = chat_for(None)
    if not commands_on() or not bot or not owner:
        return 0

    def run() -> int:
        spaces.CURRENT.set(None)
        return _poll(bot, owner, timeout, now, deadline, clock)

    return contextvars.Context().run(run)


def _command_in(update: Any, owner: str, clock: float,
                max_age: float) -> Optional[str]:
    """The command in one update, if it is one to answer: text the owner
    typed in the owner's chat, starting with "/", recent enough. None for
    anything else: another chat (no answer, not even a refusal), a forward
    or a message composed through an inline bot (its text came from
    elsewhere), plain text, an edit, a command too old."""
    message = update.get("message") if isinstance(update, dict) else None
    if not isinstance(message, dict):
        return None
    try:
        _remember_chat(message)
    except Exception:  # noqa: BLE001 - only for the ``chats`` command
        pass
    chat = message.get("chat")
    if not isinstance(chat, dict) or str(chat.get("id")) != str(owner):
        return None
    if any(message.get(mark) not in (None, False) for mark in _NOT_TYPED):
        return None
    text = message.get("text")
    if not isinstance(text, str) or not text.startswith("/"):
        return None
    try:
        sent_at = float(message.get("date") or 0)
    except (TypeError, ValueError):
        sent_at = 0.0
    if clock - sent_at > max_age:
        return None
    return text.strip()


def _send_busy(owner: str, bot: str, left: List[str]) -> None:
    """One line for the commands not answered this time."""
    names: List[str] = []
    for text in left:
        name = "/" + _command_name(text)
        if name not in names:
            names.append(name)
    shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more"
                                     if len(names) > 10 else "")
    try:
        send_message(owner, f"⏳ Busy: not answered {shown}. Ask again in a "
                            "minute.", bot)
    except SendFailed as exc:
        if exc.retry_after is not None:
            _put("retry_at", str(time.time() + max(1.0, exc.retry_after)))
        _note(f"could not say busy: {exc.reason}")


def _poll(bot: str, owner: str, timeout: float, now: Optional[float],
          deadline: Optional[float] = None,
          timer: Callable[[], float] = time.monotonic) -> int:
    try:
        if float(_get("retry_at") or 0) > (time.time() if now is None else now):
            return 0   # Telegram asked to wait: the commands keep till then
    except ValueError:
        pass
    wait = max(0, int(timeout))
    payload: Dict[str, Any] = {"timeout": wait, "allowed_updates": ["message"],
                               "limit": _UPDATES_PER_CALL}
    offset = _get(_OFFSET_KEY)
    if offset and offset.isdigit():
        payload["offset"] = int(offset)
    updates = _call("getUpdates", bot, payload, timeout=wait + 15) or []
    if not isinstance(updates, list):
        updates = []
    clock = time.time() if now is None else now
    # Until the backlog from a restart is read, what waited while the server
    # was down is skipped; after that only what is far too old to still be a
    # question. A full batch means more may wait from the downtime.
    max_age = _MAX_COMMAND_AGE_S if _poll_state["live"] else _FIRST_POLL_MAX_AGE_S
    if len(updates) < _UPDATES_PER_CALL:
        _poll_state["live"] = True
    ids = [u["update_id"] for u in updates
           if isinstance(u, dict) and isinstance(u.get("update_id"), int)]
    if ids:
        # Confirmed before anything is answered: a command is never replayed,
        # even if answering it fails or the server stops halfway.
        _put(_OFFSET_KEY, str(max(ids) + 1))
    asks: List[str] = []
    seen: set = set()
    for update in updates:
        try:
            text = _command_in(update, owner, clock, max_age)
        except Exception as exc:  # noqa: BLE001 - one odd update costs only itself
            _note(f"skipped an update: {type(exc).__name__}")
            continue
        if text is None:
            continue
        key = _command_key(text)
        if key not in seen:   # the same question twice: one answer
            seen.add(key)
            asks.append(text)
    replies = 0
    for i, text in enumerate(asks):
        # The first is always answered (it is confirmed already); the rest
        # only up to the cap and while the next pass is not yet due.
        if i >= _MAX_REPLIES_PER_POLL or (
                i and deadline is not None and timer() >= deadline):
            _wait(_SEND_GAP_S)
            _send_busy(owner, bot, asks[i:])
            break
        reply, after = answer(text)
        if i:
            _wait(_SEND_GAP_S)
        try:
            send_message(owner, reply, bot)
        except SendFailed as exc:
            if exc.retry_after is not None:
                _put("retry_at", str(time.time() + max(1.0, exc.retry_after)))
            _note(f"could not answer a command: {exc.reason}")
            break
        replies += 1
        if after is not None:
            try:
                after()
            except Exception as exc:  # noqa: BLE001
                _note(f"after a command: {type(exc).__name__}: {str(exc)[:120]}")
    return replies


def _idle_until(deadline: float, clock: Callable[[], float] = time.monotonic,
                sleep: Callable[[float], None] = time.sleep) -> None:
    """Wait until ``deadline`` (a ``clock`` time), answering the owner's
    commands meanwhile. Without commands it simply sleeps."""
    while True:
        left = deadline - clock()
        if left <= 0:
            return
        if not commands_on():
            sleep(left)
            return
        started = clock()
        try:
            poll_commands(timeout=min(_POLL_TIMEOUT_S, max(1, int(left))),
                          deadline=deadline, clock=clock)
            _poll_state["error"] = None
            if clock() - started < 1.0:
                sleep(min(1.0, max(0.0, deadline - clock())))
        except Exception as exc:  # noqa: BLE001 - the watcher must survive
            reason = exc.reason if isinstance(exc, SendFailed) else type(exc).__name__
            if reason != _poll_state["error"]:
                # Once per kind of failure, not once every 30 seconds.
                _note(f"reading commands failed: {reason}")
                _poll_state["error"] = reason
            sleep(min(_POLL_BACKOFF_S, max(0.0, deadline - clock())))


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

    if space is None:
        arena_watch()            # the arena is the owner's alone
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
        # Between passes it reads the owner's commands; no thread of its own.
        _idle_until(time.monotonic() + first_delay)
        while True:
            started = time.monotonic()
            try:
                watch_once()
            except Exception as exc:  # noqa: BLE001 - the loop must survive
                _note(f"pass failed: {type(exc).__name__}: {str(exc)[:120]}")
            _idle_until(max(time.monotonic() + 5.0, started + minutes * 60))

    _watcher = threading.Thread(target=loop, name="telegram-watcher", daemon=True)
    _watcher.start()
    who = len(listening_spaces())
    _note(f"watcher on: every {minutes:g} min, {who} chat(s) listening"
          + (", reading the owner's commands" if commands_on() else ""))
    return _watcher


# ── Command line ──────────────────────────────────────────────────────────────

def _recent_chats(bot_token: str) -> List[Dict[str, Any]]:
    """Who has written to the bot lately: what Telegram still holds, plus
    what the command reader noted (it confirms updates, so Telegram stops
    handing them out). Raises SendFailed on a refusal, unless it is only
    another reader polling at the same moment and some chats are known."""
    seen: Dict[str, Dict[str, Any]] = {c["chat"]: c for c in _stored_chats()}
    try:
        updates = _call("getUpdates", bot_token) or []
    except SendFailed as exc:
        if exc.permanent or not seen:
            raise
        updates = []
    for update in updates:
        message = update.get("message") or update.get("edited_message") or {}
        entry = _chat_entry(message)
        if entry is not None:
            seen[entry["chat"]] = entry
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
  check            check the token with Telegram (shows only the bot's @username)
  setup            check the token, find your chat, send it a test message
  chats            who has written to the bot (their chat numbers)
  link NAME CHAT   send space NAME's messages to that chat
  unlink NAME      stop sending NAME's messages
  test [NAME]      send a test message (to the owner without NAME)
  status [NAME]    whether messages get through: last error, mute, quiet hours
  mute [FOR] [NAME]
                   send nothing for FOR (30m, 8h, 2d), or until unmute
  unmute [NAME]    send again
  quiet HH:MM-HH:MM|off [NAME]
                   no messages in that window each day (summary time zone)
  summary [NAME] [--dry]
                   send the morning summary now (--dry: only print it)
In Telegram, the owner's chat can send /help for the read-only commands."""

_COMMANDS = ("check", "setup", "chats", "link", "unlink", "test", "status",
             "mute", "unmute", "quiet", "summary")
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([mhd])$")


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in _COMMANDS:
        print(_USAGE)
        return 2
    try:
        return _main(args)
    except SendFailed as exc:
        # Every Telegram call raises this with a safe reason; never a
        # traceback, which could show the token in a URL.
        print(f"Telegram refused: {exc.reason}")
        return 1


def _main(args: List[str]) -> int:
    bot_token = token()
    command = args[0]
    if not bot_token and command in ("check", "setup", "chats", "test"):
        print("TRADINGVIEW_MCP_TELEGRAM_TOKEN is not set.")
        return 1
    if command == "check":
        try:
            name = bot_username(bot_token)
        except SendFailed as exc:
            print(f"Telegram refused the token: {exc.reason}. "
                  "Get a new one from @BotFather.")
            return 1
        print(f"The token works: bot @{name}.")
        return 0
    if command == "setup":
        return _setup(bot_token)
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
    if command in ("status", "mute", "unmute", "quiet"):
        return _space_command(command, args[1:])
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


def _setup(bot_token: str) -> int:
    """Check the token, find the one private chat that wrote to the bot,
    say which line to put in the env file, and send that chat a test."""
    try:
        name = bot_username(bot_token)
    except SendFailed as exc:
        print(f"Telegram refused the token: {exc.reason}. "
              "Get a new one from @BotFather.")
        return 1
    print(f"The token works: bot @{name}.")
    chats = [c for c in _recent_chats(bot_token) if c.get("type") in ("private", "")]
    if not chats:
        print(f"Next: open Telegram, send /start to @{name}, then run this again.")
        return 1
    if len(chats) > 1:
        print("Several people have written to the bot. Put the line for your "
              "own chat in the server's env file, then restart the server:")
        for c in chats:
            handle = f" @{c['username']}" if c["username"] else ""
            print(f"  TRADINGVIEW_MCP_TELEGRAM_CHAT_ID={c['chat']}   # {c['name']}{handle}")
        return 1
    chat = chats[0]["chat"]
    if chat_for(None) == chat:
        print(f"Chat {chat} is already the owner's chat.")
    else:
        print("Put this line in the server's env file, then restart the server:")
        print(f"  TRADINGVIEW_MCP_TELEGRAM_CHAT_ID={chat}")
    try:
        send_message(chat, "✅ Trading bot: this chat is set up. Alerts, paper "
                           "trade stops and targets, and the morning summary "
                           "will arrive here.", bot_token)
    except SendFailed as exc:
        print(f"The test message was refused: {exc.reason}")
        return 1
    print("Sent a test message to that chat. Check Telegram.")
    return 0


def _space_command(command: str, rest: List[str]) -> int:
    """status, mute, unmute and quiet: they act on one space's outbox."""
    duration = None
    window = None
    if command == "mute" and rest and (_DURATION.match(rest[0]) or rest[0] == "forever"):
        duration = rest.pop(0)
    if command == "quiet":
        if not rest:
            print("usage: quiet HH:MM-HH:MM|off [NAME]")
            return 2
        window = rest.pop(0)
    if len(rest) > 1:
        print(_USAGE)
        return 2
    space = rest[0] if rest else None
    if space is not None and (not spaces.valid_name(space) or not any(
            e.get("name") == space
            for e in spaces.read_registry()["spaces"].values())):
        print(f"No space called {space!r}.")
        return 1

    def run() -> int:
        spaces.CURRENT.set(space)
        who = f"space {space}" if space else "the owner"
        if command == "mute":
            until = None
            match = _DURATION.match(duration or "")
            if match:
                unit = {"m": 60, "h": 3600, "d": 86400}[match.group(2)]
                until = datetime.now(timezone.utc) + timedelta(
                    seconds=float(match.group(1)) * unit)
            mute(until)
            print(f"Muted for {who} "
                  + ("until you unmute." if until is None else
                     f"until {until.astimezone(_zone()):%Y-%m-%d %H:%M} "
                     f"({getattr(_zone(), 'key', None) or 'UTC'}).")
                  + " Messages wait; those over 6 hours old are dropped.")
            return 0
        if command == "unmute":
            unmute()
            print(f"Unmuted for {who}.")
            return 0
        if command == "quiet":
            try:
                out = set_quiet_hours(window)
            except ValueError as exc:
                print(str(exc))
                return 2
            print(f"Quiet hours for {who}: {out['quiet_hours'] or 'off'}.")
            return 0
        state = status()
        if state["telegram"] == "off":
            print(f"Telegram is off for {who} (no token, or no chat).")
            return 0
        for key, value in state.items():
            if value is not None:
                print(f"{key}: {value}")
        return 0

    return contextvars.Context().run(run)


def _summary_now(space: Optional[str], dry: bool,
                 bot_token: Optional[str]) -> int:
    from tradingview_mcp.core import daily_summary

    if space is not None and not spaces.valid_name(space):
        print(f"{space!r} is not a space name.")
        return 2
    spaces.CURRENT.set(space)
    # Only the scheduled summary moves tomorrow's "since yesterday" baseline.
    text = daily_summary.build(remember=False)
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
    # Sent by hand once today's time has come: the scheduled one is not
    # sent again on top of it.
    daily_summary.note_sent_by_hand(text)
    print("\nSent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

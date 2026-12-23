"""
The morning summary — one Telegram message a day with where things stand.

Alerts and stop/target messages say when something HAPPENED. This says where
everything IS: each wallet's value and its change since the last summary,
every open trade with how far it is from its stop and target, resting
orders, how far each alert is from firing, and one line of market context.
Read on a phone before the day starts, without opening Claude.

Sent by the Telegram watcher (``core/notify.py``), so it needs that set up.
Settings:

  TRADINGVIEW_MCP_DAILY_SUMMARY_AT   local time to send, "08:00" by default;
                                     "off" sends none
  TRADINGVIEW_MCP_TIMEZONE           whose morning, e.g. "Europe/Paris";
                                     UTC by default

The summary goes out on the first watcher pass at or after that time, and up
to three hours later if the server was down at the time; after that the day
is skipped rather than delivered in the evening as a "morning" summary. One
per day per person: it goes through the outbox under the key
``summary:<date>``, which is written once. A summary sent by hand
(``notify summary``) once that time has come counts as the day's one.

It fits in one Telegram message. The arena comes right after the market
line, long lists end in "+N more", and if it is still too long whole
sections are left out from the end, with a line saying so.

Everything here reads; nothing places, closes or changes a trade.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core import notify

_LATE_LIMIT = timedelta(hours=3)
_MAX_ROWS = 10      # trades, orders, alerts or agents listed before "+N more"
_FOOTER = "Simulated trades, not advice."


# ── When ──────────────────────────────────────────────────────────────────────

def send_at() -> Optional[dtime]:
    raw = os.environ.get("TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "").strip().lower()
    if raw in ("off", "no", "none", "0", "false"):
        return None
    if not raw:
        return dtime(8, 0)
    try:
        hours, minutes = raw.split(":")
        return dtime(int(hours), int(minutes))
    except ValueError:
        notify._note(f"TRADINGVIEW_MCP_DAILY_SUMMARY_AT={raw!r} is not HH:MM; "
                     "using 08:00")
        return dtime(8, 0)


def zone():
    """The configured time zone, or UTC if it is unset or unknown."""
    name = os.environ.get("TRADINGVIEW_MCP_TIMEZONE", "").strip()
    if not name or name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 - unknown name, or no tz database
        notify._note(f"time zone {name!r} is unknown here; using UTC")
        return timezone.utc


def due(now: Optional[datetime] = None) -> Optional[str]:
    """Today's date (local) if a summary is due now, else None."""
    at = send_at()
    if at is None:
        return None
    local = (now or datetime.now(timezone.utc)).astimezone(zone())
    start = local.replace(hour=at.hour, minute=at.minute, second=0,
                          microsecond=0)
    if start <= local < start + _LATE_LIMIT:
        return local.date().isoformat()
    return None


# ── Memory: the wallet value at the last summary ──────────────────────────────

def _snapshot_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS summary_equity ("
        " wallet TEXT PRIMARY KEY, equity REAL NOT NULL, at TEXT NOT NULL)"
    )


def _previous_equity(wallet: str) -> Optional[float]:
    with notify._connect() as conn:
        _snapshot_table(conn)
        row = conn.execute("SELECT equity FROM summary_equity WHERE wallet = ?",
                           (wallet,)).fetchone()
    return None if row is None else float(row["equity"])


def _remember_equity(values: Dict[str, float]) -> None:
    with notify._connect() as conn:
        _snapshot_table(conn)
        for wallet, equity in values.items():
            conn.execute(
                "INSERT INTO summary_equity (wallet, equity, at) VALUES (?, ?, ?)"
                " ON CONFLICT(wallet) DO UPDATE SET equity = excluded.equity,"
                " at = excluded.at",
                (wallet, float(equity), notify._now()),
            )


# ── What it says ──────────────────────────────────────────────────────────────

def _away(level: Optional[float], price: Optional[float]) -> Optional[str]:
    if level is None or not price:
        return None
    return f"{abs(level - price) / price * 100:.1f}% away"


def _market_line() -> Optional[str]:
    parts: List[str] = []
    try:
        from tradingview_mcp.core.services import binance_service

        ticker = binance_service.get_ticker_24h("BTCUSDT")
        price = float(ticker["lastPrice"])
        change = float(ticker["priceChangePercent"])
        parts.append(f"BTC {notify._px(price)} ({change:+.1f}% 24h)")
    except Exception:  # noqa: BLE001 - context, not the point of the message
        pass
    try:
        from tradingview_mcp.core.services.sentiment_index_service import (
            get_fear_greed,
        )

        current = get_fear_greed(2).get("current") or {}
        if current.get("value") is not None:
            parts.append(f"Fear & Greed {current['value']} "
                         f"({current.get('classification')})")
    except Exception:  # noqa: BLE001
        pass
    return " · ".join(parts) or None


def _wallet_block(name: str) -> Tuple[List[str], Optional[float]]:
    from tradingview_mcp.core.services import paper_trading_service as svc

    status = svc.wallet_status(wallet=name)
    if "error" in status:
        return [], None
    w = status["wallet"]
    currency = w["currency"]
    equity = float(w["equity"])
    label = "Wallet" if name == "main" else f"Wallet {name}"

    since = ""
    previous = _previous_equity(name)
    if previous is not None:
        since = f", {notify._money(equity - previous, currency)} since yesterday"
    lines = [
        f"💼 {label}: {equity:,.2f} {currency} "
        f"({w['total_return_pct']:+.1f}% total{since})"
    ]

    positions = status["open_positions"]
    for p in positions[:_MAX_ROWS]:
        if p.get("current_price") is None:
            lines.append(f"• {p['symbol']} {p['side']}: price unavailable, "
                         "not checked")
            continue
        lines.append(
            f"• {p['symbol']} {p['side']} from {notify._px(p['entry_price'])}, "
            f"now {notify._px(p['current_price'])}: "
            f"{notify._money(p['unrealised_pnl'], currency)}"
        )
        levels = []
        if p.get("stop_loss") is not None:
            levels.append(f"stop {notify._px(p['stop_loss'])} "
                          f"({_away(p['stop_loss'], p['current_price'])})")
        if p.get("take_profit") is not None:
            levels.append(f"target {notify._px(p['take_profit'])} "
                          f"({_away(p['take_profit'], p['current_price'])})")
        lines.append("   " + (" · ".join(levels) if levels else "no stop or target set"))
    if len(positions) > _MAX_ROWS:
        lines.append(f"• +{len(positions) - _MAX_ROWS} more open trades")

    marks = {p["symbol"]: p.get("current_price")
             for p in status["open_positions"] if p.get("current_price")}
    orders = status.get("pending_orders") or []
    for o in orders[:_MAX_ROWS]:
        mark = marks.get(o["symbol"]) or _mark(o["symbol"], o.get("market"))
        distance = _away(o["limit_price"], mark)
        lines.append(
            f"⏳ {o['symbol']} {o['side']} limit {notify._px(o['limit_price'])}"
            + (f" ({distance})" if distance else "")
        )
    if len(orders) > _MAX_ROWS:
        lines.append(f"⏳ +{len(orders) - _MAX_ROWS} more limit orders")

    if not status["open_positions"] and not status.get("pending_orders"):
        lines.append("No open trades or orders.")
    if status.get("unsettled_positions"):
        lines.append("⚠️ Some positions could not be checked against their "
                     "stops; ask Claude for the wallet.")
    return lines, equity


def _mark(symbol: str, market: Optional[str]) -> Optional[float]:
    try:
        from tradingview_mcp.core.services import paper_pricing as px

        return float(px.mark_price(symbol, market or "futures")[0])
    except Exception:  # noqa: BLE001
        return None


def _alerts_block() -> List[str]:
    from tradingview_mcp.core.services import alert_service, alert_store

    if not alert_store.db_path().exists():
        return []
    armed = alert_service.list_alerts(alert_store.ARMED).get("alerts") or []
    if not armed:
        return []
    lines = [f"🔔 Alerts ({len(armed)} waiting)"]
    for a in armed[:_MAX_ROWS]:
        value = a.get("last_value")
        condition = notify.nice_condition(a["condition"], a["threshold"])
        if value is None:
            lines.append(f"• {condition}: not checked yet")
            continue
        lines.append(f"• {condition}: now {notify._px(value)}, "
                     f"{_away(a['threshold'], value) or 'at the level'}")
    if len(armed) > _MAX_ROWS:
        lines.append(f"• +{len(armed) - _MAX_ROWS} more alerts")
    return lines


def _calendar_block() -> List[str]:
    """Today's high-impact US releases, in the summary's time zone."""
    from tradingview_mcp.core.services import calendar_service

    cal = calendar_service.upcoming(24, "High", ["USD"])
    rows = [e for e in (cal.get("events") or []) if e["in_hours"] >= 0]
    if not rows:
        return []
    lines = ["📅 Market-moving releases in the next 24 h:"]
    for e in rows[:6]:
        local = datetime.fromisoformat(e["at_utc"]).astimezone(zone())
        lines.append(f"• {local:%H:%M} {e['title']}"
                     + (f" (forecast {e['forecast']}, previous {e['previous']})"
                        if e.get("forecast") else ""))
    return lines


def _agent_line(r: Dict[str, Any]) -> str:
    """One standings row on one line. Fields other than rank, agent, return
    and trades are read only when the standings carry them."""
    ret = r.get("return_pct")
    rank = r.get("rank")
    line = (f"{rank}." if rank else "–") + f" {r.get('agent', '?')}"
    if ret is not None:
        line += f" {ret:+.2f}%"
    after = r.get("return_after_ai_cost_pct")
    if after is not None and ret is not None and abs(after - ret) >= 0.005:
        line += f" ({after:+.2f}% after AI cost)"
    vs = r.get("vs_buy_and_hold_pct")
    if vs is not None:
        line += f" ({vs:+.2f}% vs BTC)"
    line += f" · {r.get('trades', 0)} trades"
    state = str(r.get("status") or "")
    if state.startswith(("failing", "paused", "idle")):
        line += f" · {state}"
    return line


def _arena_blocks() -> List[List[str]]:
    """The owner's arenas: running ones, and any that ended in the last day."""
    from tradingview_mcp.core import spaces
    from tradingview_mcp.core.arena import service, store

    if spaces.CURRENT.get() is not None or not store.db_path().exists():
        return []
    now = store.now_ms()
    blocks = []
    for arena in store.list_arenas():
        state = store.arena_state(arena, now)
        end = store.arena_end_ms(arena)
        if state == "upcoming" or (state == "finished" and (end or 0) < now - 86_400_000):
            continue
        board = service.standings(arena["name"])
        rows = board.get("leaderboard") or []
        head = f"⚔️ {arena.get('title') or arena['name']}"
        if state == "finished":
            head += " · finished"
        elif end:
            left = (end - now) / 3_600_000
            head += f" · {left / 24:.1f} days left" if left > 48 else f" · {left:.0f} h left"
        lines = [head]
        for r in rows[:_MAX_ROWS]:
            lines.append(_agent_line(r))
        if len(rows) > _MAX_ROWS:
            lines.append(f"+{len(rows) - _MAX_ROWS} more agents")
        hold = ((board.get("benchmarks") or {}).get("buy_and_hold") or {}).get("return_pct")
        if hold is not None:
            lines.append(f"BTC buy & hold {hold:+.2f}%")
        failed = 0
        for agent in store.list_agents(arena["id"]):
            failed += sum(1 for run in store.list_runs(agent["id"], 100)
                          if run["started_ms"] >= now - 86_400_000 and run.get("error"))
        if failed:
            lines.append(f"⚠️ {failed} agent run(s) in the last 24 h ended with an error")
        if not rows:
            lines.append("No agents yet.")
        blocks.append(lines)
    return blocks


def build(today: Optional[str] = None, remember: bool = True) -> str:
    """The summary for the space this call runs in.

    ``remember`` stores each wallet's value for tomorrow's "since
    yesterday"; a preview passes False so it does not move that baseline.
    """
    from tradingview_mcp.core.services import paper_store

    local = datetime.now(timezone.utc).astimezone(zone())
    title = local.strftime("%a %d %b")
    sections: List[List[str]] = []

    market = _market_line()
    if market:
        sections.append([f"📈 {market}"])

    # The arena right after the market: it is what a cut must not lose.
    try:
        sections.extend(_arena_blocks())
    except Exception as exc:  # noqa: BLE001 - the rest of the summary still goes
        sections.append([f"⚔️ Arena standings unavailable: {type(exc).__name__}"])

    equities: Dict[str, float] = {}
    names = paper_store.list_wallet_names()
    for name in names:
        lines, equity = _wallet_block(name)
        if lines:
            sections.append(lines)
        if equity is not None:
            equities[name] = equity
    paper_store.select_wallet(None)
    if not names:
        sections.append(["💼 No paper wallet yet."])

    alerts = _alerts_block()
    if alerts:
        sections.append(alerts)

    try:
        calendar = _calendar_block()
        if calendar:
            sections.append(calendar)
    except Exception:  # noqa: BLE001 - the calendar is a nice-to-have
        pass

    if remember:
        _remember_equity(equities)
    return _assemble(f"☀️ Morning summary · {title}", sections)


def _assemble(title: str, sections: List[List[str]],
              limit: int = notify._TEXT_LIMIT) -> str:
    """Title, sections and footer in one message of at most ``limit``.

    When it is too long, whole sections are left out from the end (the
    first kept is cut at a line if even it does not fit), a line says how
    many, and the footer always stays."""
    blocks = ["\n".join(s) for s in sections]
    text = "\n\n".join([title, *blocks, _FOOTER])
    if len(text) <= limit:
        return text
    kept: List[str] = []
    for i, block in enumerate(blocks):
        left = len(blocks) - i - 1
        mark = f"… {left} more section(s) cut: ask Claude for the full summary."
        trial = "\n\n".join([title, *kept, block, mark, _FOOTER])
        if len(trial) > limit:
            break
        kept.append(block)
    dropped = len(blocks) - len(kept)
    mark = f"… {dropped} more section(s) cut: ask Claude for the full summary."
    if not kept and blocks:
        room = limit - len("\n\n".join([title, "", mark, _FOOTER]))
        kept.append(notify._fit(blocks[0], max(room, 80)))
        dropped -= 1
        mark = f"… {dropped} more section(s) cut: ask Claude for the full summary."
    parts = [title, *kept] + ([mark] if dropped else []) + [_FOOTER]
    return notify._fit("\n\n".join(parts), limit)


def note_sent_by_hand(text: str, now: Optional[datetime] = None) -> bool:
    """A summary was just sent by hand. Once today's send time has come, it
    counts as today's summary, so the scheduled one does not follow it.
    Before that time the scheduled one still goes out. Never raises."""
    at = send_at()
    if at is None:
        return False
    local = (now or datetime.now(timezone.utc)).astimezone(zone())
    start = local.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    if local < start:
        return False
    return notify.mark_sent(f"summary:{local.date().isoformat()}", text)


def maybe_queue(now: Optional[datetime] = None) -> bool:
    """Queue today's summary if it is due and not yet queued. Never raises."""
    if notify.chat_here() is None:
        return False
    today = due(now)
    if today is None:
        return False
    key = f"summary:{today}"
    try:
        with notify._connect() as conn:
            already = conn.execute("SELECT 1 FROM messages WHERE key = ?",
                                   (key,)).fetchone()
        if already:
            return False
        return notify.record(key, build(today))
    except Exception as exc:  # noqa: BLE001
        notify._note(f"summary failed: {type(exc).__name__}: {str(exc)[:120]}")
        return False

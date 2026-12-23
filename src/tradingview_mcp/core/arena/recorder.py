"""
The arena recorder — keeps every agent's numbers current.

A background thread that, every few minutes, for each arena that is running
(or just finished and not yet closed out):

  * settles each agent's wallet, so a stop or target hit since the last look
    is booked at its level, whether or not the agent is awake;
  * records each agent's equity at live prices for the current hour (the
    hour's row is rewritten until the hour ends, so it always holds the
    latest value and finally the close);
  * records the benchmark: the starting balance held in BTC from the price
    at the arena's start.

Each pass writes the time to the "heartbeat-recorder" setting, so the
standings, /health and server_status can tell a stalled recorder from a
quiet market.

Runs whenever an arena exists, independent of Telegram. Settings:

  TRADINGVIEW_MCP_ARENA_TICK_MINUTES   minutes between ticks, default 5
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, Optional

from tradingview_mcp.core.arena import store
from tradingview_mcp.core.arena.service import in_space


def _note(line: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"{stamp} [arena] {line}", file=sys.stderr, flush=True)


def tick_minutes() -> float:
    raw = os.environ.get("TRADINGVIEW_MCP_ARENA_TICK_MINUTES", "").strip()
    try:
        value = float(raw) if raw else 5.0
    except ValueError:
        value = 5.0
    return max(1.0, min(value, 60.0))


def _benchmark_price(symbol: str) -> Optional[float]:
    try:
        from tradingview_mcp.core.services import paper_pricing as px

        return float(px.mark_price(symbol, "spot")[0])
    except Exception as exc:  # noqa: BLE001
        _note(f"benchmark price for {symbol} unavailable: {exc}")
        return None


def _start_price(arena: Dict[str, Any], at_ms: int) -> Optional[float]:
    """BTC's price when the arena started: the open of the bar holding the
    start, when this first tick comes more than a minute after it (a tick
    every few minutes, or a server that was down at the start). Else, or if
    no bar can be had, the price now."""
    starts = int(arena["starts_ms"])
    if at_ms - starts > 60_000:
        try:
            from tradingview_mcp.core.services import paper_pricing as px

            bars, _ = px.bars_since(arena["benchmark"], starts, "spot", now_ms=at_ms)
            first = bars[0] if bars else None
            if first and first.get("open_ms") is not None and first["open_ms"] <= starts \
                    and first.get("open"):
                return float(first["open"])
        except Exception as exc:  # noqa: BLE001
            _note(f"price at the start of {arena['name']} unavailable: {exc}")
    return _benchmark_price(arena["benchmark"])


def beat(now_ms: Optional[int] = None) -> None:
    """Note that the recorder made a pass. Only where an arena store
    exists: a server with no arena gets no arena file."""
    if store.db_path().exists():
        store.set_setting("heartbeat-recorder",
                          str(now_ms if now_ms is not None else store.now_ms()))


def _agent_numbers() -> Optional[Dict[str, Any]]:
    """Settle and value the wallet of the space this runs in."""
    from tradingview_mcp.core.arena import rules
    from tradingview_mcp.core.services import paper_store
    from tradingview_mcp.core.services.paper_trading_service import (
        settle_everything,
    )

    paper_store.select_wallet(None)
    wallet = paper_store.get_wallet()
    if not wallet:
        return None
    settle_everything()
    equity = rules.wallet_equity()
    if equity is None:
        return None
    wallet = paper_store.get_wallet()
    return {
        "equity": equity,
        "cash": wallet["cash"],
        "open_count": len(paper_store.list_positions(paper_store.OPEN)),
    }


def record_arena(arena: Dict[str, Any], at_ms: Optional[int] = None) -> Dict[str, int]:
    """One tick for one arena. Returns counts, for logs and tests."""
    at_ms = at_ms if at_ms is not None else store.now_ms()
    end = store.arena_end_ms(arena)
    if end is not None and at_ms > end:
        at_ms = end  # a finished arena's last row belongs to its end
    done = {"agents": 0, "failed": 0}

    if arena.get("benchmark_start") is None:
        price = _start_price(arena, at_ms)
        if price:
            store.update_arena(arena["id"], benchmark_start=price)
            arena = {**arena, "benchmark_start": price}
    if arena.get("benchmark_start"):
        price = _benchmark_price(arena["benchmark"])
        if price:
            held = arena["starting_balance"] * price / arena["benchmark_start"]
            store.record_equity(arena["id"], 0, at_ms, held, price=price)

    for agent in store.list_agents(arena["id"]):
        try:
            numbers = in_space(agent["space"], _agent_numbers)
        except Exception as exc:  # noqa: BLE001
            done["failed"] += 1
            _note(f"{arena['name']}/{agent['name']}: {type(exc).__name__}: "
                  f"{str(exc)[:120]}")
            continue
        if numbers is None:
            done["failed"] += 1
            continue
        store.record_equity(arena["id"], agent["id"], at_ms, numbers["equity"],
                            cash=numbers["cash"],
                            open_count=numbers["open_count"])
        done["agents"] += 1
    return done


def _needs_ticking(arena: Dict[str, Any], now_ms: int) -> bool:
    state = store.arena_state(arena, now_ms)
    if state == "running":
        return True
    if state == "finished":
        # One more tick after the end books the final hour, then it rests,
        # even if the benchmark price could not be had (else every later
        # tick would rewrite the end with post-end values).
        if store.get_setting(f"final-{arena['id']}"):
            return False
        end = store.arena_end_ms(arena) or now_ms
        last = store.equity_series(arena["id"], 0)
        return not last or last[-1]["at_ms"] < end
    return False


def mark_final(arena: Dict[str, Any], at_ms: int) -> None:
    """Note that the final values are in, and how late after the end they
    were taken (the server may have been down at the end)."""
    end = store.arena_end_ms(arena) or at_ms
    store.set_setting(f"final-{arena['id']}", str(at_ms))
    late = max(0, (at_ms - end) // 60_000)
    if late > 15:
        store.set_setting(f"final-late-{arena['id']}", str(late))


def tick() -> Dict[str, int]:
    if not store.db_path().exists():
        return {"arenas": 0}
    now = store.now_ms()
    count = 0
    for arena in store.list_arenas():
        if not _needs_ticking(arena, now):
            continue
        try:
            record_arena(arena, now)
            count += 1
            if store.arena_state(arena, now) == "finished":
                mark_final(arena, now)
                from tradingview_mcp.core.arena import service
                service.queue_final_report(arena)
        except Exception as exc:  # noqa: BLE001
            _note(f"{arena['name']}: tick failed: {type(exc).__name__}: {exc}")
    beat(now)
    return {"arenas": count}


_thread: Optional[threading.Thread] = None


def start(first_delay: float = 20.0) -> threading.Thread:
    """Start the recorder loop. Idempotent; cheap when no arena exists."""
    global _thread
    if _thread and _thread.is_alive():
        return _thread
    minutes = tick_minutes()

    def loop() -> None:
        time.sleep(first_delay)
        while True:
            started = time.monotonic()
            try:
                tick()
            except Exception as exc:  # noqa: BLE001
                _note(f"tick failed: {type(exc).__name__}: {exc}")
            time.sleep(max(5.0, minutes * 60 - (time.monotonic() - started)))

    _thread = threading.Thread(target=loop, name="arena-recorder", daemon=True)
    _thread.start()
    return _thread

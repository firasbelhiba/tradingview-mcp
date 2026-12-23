"""
The arena dashboard — one web page to watch the war.

Served by the MCP server itself at ``/arena/<key>`` (the page),
``/arena/<key>/data`` (its numbers as JSON) and
``/arena/<key>/export/{trades,equity,runs}.csv`` (downloads). The key is random
and only the owner's tools reveal it; on a hosted server the page also sits
behind the same secret path as the connector. Read-only: nothing on it trades.

The page shows, refreshed every minute while the tab is open:
  * whether the data is still coming in: the newest recorded value, and a
    red "data stale" badge when the recorder or the values have stopped;
  * every agent's equity hour by hour on one chart, with BTC buy-and-hold
    dashed, the starting balance as a line and each trade's entry and exit
    marked on its agent's line, and under it each line's drawdown from its
    own peak;
  * the leaderboard, with both benchmarks as rows so "did anyone beat
    simply holding BTC?" is answered at a glance;
  * head to head after AI cost: each Claude agent against the other
    Claude agents, each rule bot, BTC buy-and-hold and doing nothing, each
    pair from when the later of the two joined, with its beta to BTC;
  * open positions marked at live prices: unrealised P&L, room to the stop
    and the target, time in the trade (unpriced ones listed, not hidden);
  * the spread of each agent's closed-trade results, in R (or % of size
    when the trades have no first stop);
  * P&L per agent per day (UTC), and per hour for the last 24 hours;
  * the trades with the agent's reasoning, newest first, with how many
    there are and a way to load more;
  * each agent's last runs (when, how long, tokens, what it said).

``?agent=<name>`` turns the page into one agent's view: its equity and
drawdown, its trades (newest 500, then "show more") with their first stop,
each stop move and why they closed, its numbers in R, its P&L by coin and
by long/short, its journal and its last runs with their errors.

Times are in UTC or the visitor's local time, and say which. Long arenas
are thinned to about 600 points per line so the payload and the chart stay
small. No external scripts or fonts: it works offline and loads nothing
from third parties.
"""
from __future__ import annotations

import hmac
import threading
import time
from concurrent.futures import Future, wait
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core.arena import service, stats, store


def key_ok(key: str) -> bool:
    if not key or not store.db_path().exists():
        return False
    # Bytes, not str: compare_digest refuses non-ASCII strings with a
    # TypeError, which would turn a wrong address into a 500 instead of the
    # 404 that makes it look like nothing is there.
    return hmac.compare_digest(key.encode("utf-8"),
                               store.dashboard_key().encode("utf-8"))


# The recorder's heartbeat, and each line's newest value, may lag this many
# ticks before the page says so. The recorder rewrites the current hour on
# every tick, so a value that stops moving while the heartbeat is fresh
# means it could not value that wallet (the price feed failed, say).
STALE_TICKS = 3
STALE_MIN_MINUTES = 15
# A running arena with nothing recorded at all gets this long after its start.
STALE_START_MS = 2 * 3_600_000


def stale_after_ms(tick_minutes: float) -> int:
    """How old a running arena's newest value may get: a few ticks."""
    return int(max(STALE_TICKS * tick_minutes, STALE_MIN_MINUTES) * 60_000)


def _ms_setting(key: str) -> Optional[int]:
    try:
        raw = store.get_setting(key)
        return int(float(raw)) if raw else None
    except (TypeError, ValueError):
        return None


def _ago(ms: float) -> str:
    minutes = max(0, int(ms // 60_000))
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    return f"{hours / 24:.1f} days"


def freshness(arena: Dict[str, Any], last_at: Dict[str, Optional[int]],
              since: Dict[str, int], now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Whether the numbers are still being recorded.

    ``last_at`` maps each series (agents and the benchmark) to its newest
    recorded time, ``since`` to when it should have started recording. Only
    a running arena can be stale: a finished one is meant to stop and an
    upcoming one has not begun. The "Updated" time alone cannot tell: it is
    the server's clock, so a stopped recorder would still look live.
    """
    from tradingview_mcp.core.arena import recorder

    now = now_ms if now_ms is not None else store.now_ms()
    tick = recorder.tick_minutes()
    beat = _ms_setting("heartbeat-recorder")
    runner_beat = _ms_setting("heartbeat-runner")
    newest = max((t for t in last_at.values() if t is not None), default=None)
    limit = stale_after_ms(tick)
    reasons: List[str] = []
    lagging: List[str] = []
    if store.arena_state(arena, now) == "running":
        if beat is not None and now - beat > STALE_TICKS * tick * 60_000:
            reasons.append(f"the recorder last ran {_ago(now - beat)} ago "
                           f"(it should run every {tick:g} min)")
        if newest is not None and now - newest > limit:
            reasons.append(f"the newest value is {_ago(now - newest)} old")
        elif newest is None and now - arena["starts_ms"] > STALE_START_MS:
            reasons.append(f"nothing recorded in the {_ago(now - arena['starts_ms'])} "
                           "since the start")
        for name, at in last_at.items():
            reference = at if at is not None else since.get(name, arena["starts_ms"])
            if now - max(reference, arena["starts_ms"]) > limit:
                lagging.append(name)
    return {
        "stale": bool(reasons),
        "reasons": reasons,
        "lagging": lagging if newest is not None else [],
        "newest_value_at": store.iso(newest),
        "recorder_ran_at": store.iso(beat),
        "runner_ran_at": store.iso(runner_beat),
        "tick_minutes": tick,
        "stale_after_minutes": limit // 60_000,
    }


# ── Open positions at live prices ─────────────────────────────────────────────

# A mark is reused this long, so a page refreshing every minute (or several
# tabs) does not ask the exchange for the same price again and again.
MARK_TTL_S = 30.0
# A request waits at most this long for its marks; the ones not in by then
# are listed unpriced rather than holding the page up behind a slow feed.
MARK_BUDGET_S = 4.0
# Most price fetches running at once, across all requests.
MARK_THREADS = 8
SLOW_FEED = "not priced this time: the price feed is slow"

Mark = Tuple[Optional[float], Optional[str]]
_marks: Dict[Tuple[str, str], Tuple[float, Optional[float], Optional[str]]] = {}
_inflight: Dict[Tuple[str, str], Future] = {}
_marks_lock = threading.Lock()


def _fetch_mark(key: Tuple[str, str], done: Future) -> None:
    """Fetch one mark and cache it. Failures are cached too, so a dead feed
    costs one attempt per coin per TTL, not one per refresh."""
    result: Mark = (None, "no live price: the fetch stopped")
    try:
        from tradingview_mcp.core.services import paper_pricing as px

        result = (float(px.mark_price(*key)[0]), None)
    except Exception as exc:  # noqa: BLE001  one bad symbol must not break the page
        result = (None, f"no live price: {str(exc)[:80]}")
    finally:
        with _marks_lock:
            if len(_marks) > 500:
                _marks.clear()
            _marks[key] = (time.monotonic() + MARK_TTL_S, *result)
            _inflight.pop(key, None)
        done.set_result(result)


def _start_fetch(key: Tuple[str, str]) -> Optional[Future]:
    """The fetch already running for this coin, or a new one; None when too
    many are running. One per coin at a time, so a dead feed (each attempt
    can take minutes) does not start new threads on every refresh."""
    with _marks_lock:
        running = _inflight.get(key)
        if running is not None or len(_inflight) >= MARK_THREADS:
            return running
        done: Future = Future()
        _inflight[key] = done
    try:
        threading.Thread(target=_fetch_mark, args=(key, done), daemon=True,
                         name=f"arena-mark-{key[0]}").start()
    except RuntimeError:  # no thread to be had: price it another time
        with _marks_lock:
            _inflight.pop(key, None)
        return None
    return done


def marks(keys: List[Tuple[str, str]], budget_s: float) -> Dict[Tuple[str, str], Mark]:
    """``(price, None)`` or ``(None, why)`` for each ``(symbol, market)``.

    The fetches run in parallel on their own threads and the request waits
    for them at most ``budget_s``: one fetch can take minutes when the feed
    is down (the price service retries, on up to three endpoints). A fetch
    still running then keeps going and fills the cache for the next refresh.
    """
    deadline = time.monotonic() + budget_s
    out: Dict[Tuple[str, str], Mark] = {}
    waiting: Dict[Tuple[str, str], Future] = {}
    now = time.monotonic()
    for key in dict.fromkeys(keys):
        with _marks_lock:
            hit = _marks.get(key)
        if hit and hit[0] > now:
            out[key] = (hit[1], hit[2])
            continue
        running = _start_fetch(key)
        if running is None:
            out[key] = (None, SLOW_FEED)
        else:
            waiting[key] = running
    if waiting:
        wait(list(waiting.values()), timeout=max(0.0, deadline - time.monotonic()))
    for key, running in waiting.items():
        out[key] = running.result() if running.done() else (None, SLOW_FEED)
    return out


def _positions(space: str) -> List[Dict[str, Any]]:
    """Every position in the agent's wallet, read inside its own space."""
    from tradingview_mcp.core.services import paper_store

    def read():
        paper_store.select_wallet(None)
        if not paper_store.db_path(None).exists():
            return []
        return paper_store.list_positions(None)
    try:
        return service.in_space(space, read)
    except Exception:  # noqa: BLE001  an unreadable wallet must not break the page
        return []


def _pct(part: float, whole: float) -> Optional[float]:
    return round(part / whole * 100, 2) if whole else None


def open_position(agent: str, p: Dict[str, Any], now_ms: int,
                  priced: Mark) -> Dict[str, Any]:
    """One open position marked at the live price, ``priced`` being its
    ``(mark, None)`` or ``(None, why)``. A position that cannot be priced
    keeps its row, with the reason, rather than disappearing."""
    mark, error = priced
    entry = float(p["entry_price"])
    long = p["side"] == "long"
    stop, target = p.get("stop_loss"), p.get("take_profit")
    row: Dict[str, Any] = {
        "agent": agent,
        "position_id": p["id"],
        "symbol": p["symbol"],
        "side": p["side"],
        "market": p["market"],
        "notional": round(float(p["notional"]), 2),
        "leverage": p["leverage"],
        "margin": round(float(p["margin"]), 2),
        "entry_price": entry,
        "stop_loss": stop,
        "take_profit": target,
        "initial_stop": p.get("initial_stop"),
        "opened_at": p["opened_at"],
        "opened_ms": p["opened_ms"],
        "held_minutes": max(0, (now_ms - int(p["opened_ms"])) // 60_000),
        "mark": mark,
        "price_error": error,
        "unrealised_pnl": None,
        "unrealised_pct_of_margin": None,
        "to_stop_pct": None,
        "to_target_pct": None,
        "r_multiple": None,
    }
    if mark is None:
        return row
    move = (mark - entry) if long else (entry - mark)
    unrealised = move * float(p["quantity"])
    row["unrealised_pnl"] = round(unrealised, 2)
    row["unrealised_pct_of_margin"] = _pct(unrealised, float(p["margin"]))
    # Room left, as a share of the price: positive until the level is crossed.
    if stop is not None:
        row["to_stop_pct"] = _pct((mark - stop) if long else (stop - mark), mark)
    if target is not None:
        row["to_target_pct"] = _pct((target - mark) if long else (mark - target), mark)
    initial = p.get("initial_stop")
    if initial is not None and float(initial) != entry:
        row["r_multiple"] = round(move / abs(entry - float(initial)), 2)
    return row


# ── Trades ────────────────────────────────────────────────────────────────────

TRADES_SHOWN = 100     # trades on the page by default, newest first
TRADES_MAX = 5000      # most the page can ask for ("show more")
REASONING_MAX = 2000   # characters of an agent's reasoning sent per trade


def trades_limit(raw: Any) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return TRADES_SHOWN
    return max(1, min(n, TRADES_MAX))


def _clip(text: Optional[str]) -> Optional[str]:
    if text is None or len(text) <= REASONING_MAX:
        return text
    return text[:REASONING_MAX].rstrip() + "…"


def trade_row(agent: str, p: Dict[str, Any]) -> Dict[str, Any]:
    """One position as the trade feed shows it. Fields added to positions
    later (the first stop, the closing note) are read with .get()."""
    return {
        "agent": agent,
        "position_id": p["id"],
        "symbol": p["symbol"],
        "side": p["side"],
        "market": p["market"],
        "leverage": p["leverage"],
        "notional": round(float(p["notional"]), 2),
        "entry_price": p["entry_price"],
        "stop_loss": p.get("stop_loss"),
        "take_profit": p.get("take_profit"),
        "initial_stop": p.get("initial_stop"),
        "status": p["status"],
        "exit_price": p.get("exit_price"),
        "close_reason": p.get("close_reason"),
        "close_note": _clip(p.get("close_note")),
        "realised_pnl": (round(p["realised_pnl"], 2)
                         if p.get("realised_pnl") is not None else None),
        "opened_at": p["opened_at"],
        "opened_ms": p["opened_ms"],
        "closed_at": p.get("closed_at"),
        "closed_ms": p.get("closed_ms"),
        "reasoning": _clip(p.get("note")),
    }


# ── Trade markers on the equity chart ─────────────────────────────────────────

MARKERS_MAX = 400      # entry and exit marks on one chart, at most
MARKER_TEXT = 160      # characters of reasoning or exit note per mark


def _short(text: Optional[str], limit: int = MARKER_TEXT) -> Optional[str]:
    if text is None or len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def trade_markers(feed: List[Dict[str, Any]],
                  limit: int = MARKERS_MAX) -> Tuple[List[Dict[str, Any]], int]:
    """Each trade's entry and, once closed, its exit, oldest first, and how
    many there are. Past ``limit`` they are thinned: one mark per agent, kind
    and stretch of time, keeping the trade with the largest result, with the
    stretches widened until the marks fit."""
    marks: List[Dict[str, Any]] = []
    for t in feed:
        base = {"agent": t["agent"], "id": t["position_id"], "symbol": t["symbol"],
                "side": t["side"], "pnl": t.get("realised_pnl")}
        marks.append({**base, "kind": "entry", "t": t["opened_ms"],
                      "price": t["entry_price"], "text": _short(t.get("reasoning"))})
        if t["status"] == "closed" and t.get("closed_ms") is not None:
            marks.append({**base, "kind": "exit", "t": t["closed_ms"],
                          "price": t.get("exit_price"), "reason": t.get("close_reason"),
                          "text": _short(t.get("close_note"))})

    def order(m: Dict[str, Any]) -> Tuple[int, int, str]:
        return (m["t"], m["id"], m["kind"])
    marks.sort(key=order)
    total = len(marks)
    if total <= limit:
        return marks, total
    first, span = marks[0]["t"], max(1, marks[-1]["t"] - marks[0]["t"])
    width = max(_HOUR_MS, span // 100)
    while True:
        kept: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        for m in marks:
            key = (m["agent"], m["kind"], (m["t"] - first) // width)
            if key not in kept or abs(m["pnl"] or 0) > abs(kept[key]["pnl"] or 0):
                kept[key] = m
        if len(kept) <= limit or width > span:
            # One stretch per agent and still too many: the largest results.
            best = sorted(kept.values(), key=lambda m: -abs(m["pnl"] or 0))[:limit]
            return sorted(best, key=order), total
        width *= 2


# ── Closed-trade results ──────────────────────────────────────────────────────

R_STEP, R_LOW, R_HIGH = 0.5, -3.0, 5.0   # R bins, and where the end bins start


def _closed_in_order(positions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted((p for p in positions if p["status"] == "closed"),
                  key=lambda p: (p.get("closed_ms") or 0, p["id"]))


def _pct_values(closed: List[Dict[str, Any]]) -> List[float]:
    return [v for v in (stats.pct_of_notional(p) for p in closed) if v is not None]


def trade_results(closed: List[Dict[str, Any]],
                  pct_step: Optional[float] = None) -> Dict[str, Any]:
    """The spread of closed-trade results as histogram bins. In R (net
    result over the risk at the first stop) when any trade has a first stop,
    the others then left out and counted; in % of the trade's size when none
    has. ``pct_step`` shares one bin width between agents."""
    rs = [v for v in (stats.r_multiple(p) for p in closed) if v is not None]
    if rs:
        unit, values, step = "R", rs, R_STEP
        bins = stats.histogram(rs, step, R_LOW, R_HIGH)
    else:
        unit, values = "%", _pct_values(closed)
        step = pct_step or stats.nice_step(values)
        ordered = sorted(values)
        edge = (lambda q: round(stats._quantile(ordered, q) / step) * step) if values else None
        bins = stats.histogram(values, step, edge(0.05), edge(0.95)) if values else []
    return {
        "unit": unit,
        "step": step,
        "trades": len(closed),
        "counted": len(values),
        # Trades without a first stop have no R: left out of an R view.
        "left_out": len(closed) - len(values),
        "wins": sum(1 for v in values if v > 0),
        "average": round(sum(values) / len(values), 2) if values else None,
        "best": round(max(values), 2) if values else None,
        "worst": round(min(values), 2) if values else None,
        "bins": bins,
    }


# ── One agent's own view ──────────────────────────────────────────────────────

DRILL_TRADES = 500     # an agent's trades on its own view by default, newest first
DRILL_RUNS = 20
DRILL_NOTES = 50
LEVELS_KEPT = 10       # stop (and target) levels shown per trade: the first and the latest


def _levels(space: str, ids: List[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Each position's dated stops and targets, read in the agent's space."""
    from tradingview_mcp.core.services import paper_store

    def read():
        paper_store.select_wallet(None)
        if not paper_store.db_path(None).exists():
            return {}
        return paper_store.levels_for(ids)
    try:
        return service.in_space(space, read)
    except Exception:  # noqa: BLE001  a missing history must not break the page
        return {}


def drill_limit(raw: Any) -> int:
    """How many of the agent's trades its view sends ("show more" asks for
    more, up to the page's cap)."""
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return DRILL_TRADES
    return max(1, min(n, TRADES_MAX))


def pnl_by(closed: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    """Closed-trade P&L grouped by ``key`` ("symbol" or "side"), best first:
    trades, wins and net P&L (after fees and funding) for each."""
    groups: Dict[str, Dict[str, Any]] = {}
    for p in closed:
        name = str(p.get(key) or "?")
        g = groups.setdefault(name, {key: name, "trades": 0, "wins": 0, "pnl": 0.0,
                                     "fees": 0.0})
        pnl = float(p.get("realised_pnl") or 0.0)
        g["trades"] += 1
        g["wins"] += 1 if pnl > 0 else 0
        g["pnl"] += pnl
        g["fees"] += float(p.get("entry_fee") or 0) + float(p.get("exit_fee") or 0)
    out = sorted(groups.values(), key=lambda g: (-g["pnl"], g[key]))
    for g in out:
        g["pnl"] = round(g["pnl"], 2) + 0.0
        g["fees"] = round(g["fees"], 2) + 0.0
        g["win_rate_pct"] = round(g["wins"] / g["trades"] * 100, 1)
    return out


def _level_rows(levels: List[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    rows = [lv for lv in levels if lv["kind"] == kind]
    if len(rows) > LEVELS_KEPT:  # a trailed stop moves every run: first and latest
        rows = rows[:1] + rows[-(LEVELS_KEPT - 1):]
    return [{"kind": "stop" if kind == "stop_loss" else "target", "price": lv["price"],
             "from": store.iso(lv["effective_ms"]), "note": _short(lv.get("note"), 200)}
            for lv in rows]


def _drill_runs(agent: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{
        "started_at": store.iso(r["started_ms"]),
        "seconds": (round((r["finished_ms"] - r["started_ms"]) / 1000)
                    if r.get("finished_ms") else None),
        "model": r.get("model"),
        "answered_by": r.get("answered_by"),
        "tokens": (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0),
        "tool_calls": r.get("tool_calls"),
        "cost_usd": r.get("cost_usd"),
        "summary": _short(r.get("summary"), 600),
        "error": _short(r.get("error"), 600),
        "skipped": r.get("skipped"),
        "skip_count": r.get("skip_count"),
    } for r in store.list_runs(agent["id"], DRILL_RUNS)]


def _drill_notes(agent: Dict[str, Any]) -> List[Dict[str, Any]]:
    from tradingview_mcp.core.arena import journal

    try:
        notes = service.in_space(agent["space"], journal.read, DRILL_NOTES).get("notes", [])
    except Exception:  # noqa: BLE001  a journal must never break the page
        return []
    return [{"at": n.get("at"), "kind": n.get("kind"), "symbol": n.get("symbol"),
             "text": str(n.get("text") or "")[:600]} for n in reversed(notes)]


def agent_drill(agent: Dict[str, Any], positions: List[Dict[str, Any]],
                now_ms: int, limit: int = DRILL_TRADES) -> Dict[str, Any]:
    """One agent in full: its newest ``limit`` trades with their first stop,
    each stop move and why they closed, its numbers (in R where trades have
    a first stop), its P&L by coin and by side, the spread of its results,
    its journal and its last runs."""
    from tradingview_mcp.core.arena import rulebots

    rows = sorted(positions, key=lambda p: (p["opened_ms"], p["id"]), reverse=True)
    shown = rows[:limit]
    levels = _levels(agent["space"], [p["id"] for p in shown])
    trades = []
    for p in shown:
        lv = levels.get(p["id"], [])
        r = stats.r_multiple(p)
        pct = stats.pct_of_notional(p)
        end = p.get("closed_ms") if p["status"] == "closed" else now_ms
        trades.append({
            **trade_row(agent["name"], p),
            "quantity": p.get("quantity"),
            "r_multiple": round(r, 2) if r is not None else None,
            "pct_of_size": round(pct, 2) if pct is not None else None,
            "fees": round(float(p.get("entry_fee") or 0) + float(p.get("exit_fee") or 0), 2),
            "held_minutes": max(0, (int(end or now_ms) - int(p["opened_ms"])) // 60_000),
            "stop_moves": max(0, sum(1 for x in lv if x["kind"] == "stop_loss") - 1),
            "levels": _level_rows(lv, "stop_loss") + _level_rows(lv, "take_profit"),
        })
    closed = _closed_in_order(positions)
    rs = [v for v in (stats.r_multiple(p) for p in closed) if v is not None]
    holds = [(p["closed_ms"] - p["opened_ms"]) / _HOUR_MS for p in closed if p.get("closed_ms")]
    marks, marks_total = trade_markers([trade_row(agent["name"], p) for p in rows])
    return {
        "agent": agent["name"],
        "model": agent.get("model"),
        "rule_bot": rulebots.is_rule(agent.get("model")),
        "strategy": agent.get("strategy"),
        "runs_every_minutes": agent.get("every_minutes"),
        "joined_at": store.iso(agent.get("created_ms")),
        "retired": bool(agent.get("retired_ms")),
        "stats": {
            **stats.trade_stats(closed),
            **stats.r_stats(rs),
            "longest_losing_streak": stats.losing_streak(
                [float(p.get("realised_pnl") or 0) for p in closed]),
            "avg_hold_hours": round(sum(holds) / len(holds), 1) if holds else None,
        },
        "results": trade_results(closed),
        "pnl_by_symbol": pnl_by(closed, "symbol"),
        "pnl_by_side": pnl_by(closed, "side"),
        "trades": trades,
        "trades_total": len(rows),
        "trades_limit": limit,
        "markers": marks,
        "markers_total": marks_total,
        "journal": _drill_notes(agent),
        "runs": _drill_runs(agent),
    }


def _head_to_head(record: Dict[str, Any], closed: Dict[str, int]) -> Dict[str, Any]:
    """stats.head_to_head for the page, without its clock (the page redraws
    only when its data changes) or its advice to an assistant."""
    try:
        out = stats.head_to_head(record, trade_counts=closed)
    except Exception as exc:  # noqa: BLE001  the comparison must not break the page
        return {"error": f"could not compare the agents this time ({type(exc).__name__})"}
    if "error" in out:
        return {"error": "could not compare the agents this time"}
    return {k: v for k, v in out.items() if k not in ("as_of", "display_hint", "arena")}


# ── CSV downloads ─────────────────────────────────────────────────────────────

EXPORTS = ("trades", "equity", "runs")
_TRADE_COLUMNS = (
    "agent", "model", "position_id", "symbol", "market", "side", "leverage",
    "quantity", "notional", "entry_price", "initial_stop", "stop_loss",
    "take_profit", "status", "opened_at", "closed_at", "exit_price",
    "close_reason", "realised_pnl", "fees", "r_multiple", "reasoning", "close_note",
)
_EQUITY_COLUMNS = (
    "hour_utc", "hour_ms", "series", "kind", "equity", "ai_cost_to_date_usd",
    "equity_after_ai_cost", "cash", "open_positions", "btc_price",
)
_RUN_COLUMNS = (
    "agent", "agent_model", "run_id", "started_at", "finished_at", "seconds",
    "model", "answered_by", "input_tokens", "output_tokens", "cache_read_tokens",
    "cache_write_tokens", "tool_calls", "cost_usd", "skipped", "skip_count",
    "summary", "error",
)


def _cell(value: Any) -> Any:
    """A CSV value a spreadsheet will not run: text starting with = + - @ or
    a control character is a formula to Excel and Sheets, so it gets a
    leading apostrophe. Agents write the reasoning; they do not get to write
    formulas into the owner's spreadsheet."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _csv(columns: Tuple[str, ...], rows: List[Dict[str, Any]]) -> str:
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if row.get(c) is None else _cell(row.get(c)) for c in columns])
    # A byte-order mark, so Excel reads the reasoning's accents and arrows as UTF-8.
    return "\ufeff" + buf.getvalue()


def export_csv(arena_name: Optional[str], name: str) -> Optional[Tuple[str, str]]:
    """``(filename, csv text)`` for ``trades.csv``, ``equity.csv`` or
    ``runs.csv`` of one arena (the newest if not named); None for anything
    else. Every trade, every recorded hour and every run: no cap, unlike the
    page."""
    import re

    from tradingview_mcp.core.arena import rulebots

    what = name[:-4] if name.endswith(".csv") else None
    if what not in EXPORTS or not store.db_path().exists():
        return None
    arenas = store.list_arenas()
    record = next((a for a in arenas if a["name"] == arena_name), None) or (
        arenas[0] if arenas else None)
    if record is None:
        return None
    agents = store.list_agents(record["id"])
    rows: List[Dict[str, Any]] = []
    if what == "trades":
        for agent in agents:
            for p in _positions(agent["space"]):
                r = stats.r_multiple(p)
                rows.append({
                    **{k: p.get(k) for k in _TRADE_COLUMNS},
                    "agent": agent["name"], "model": agent.get("model"),
                    "position_id": p["id"], "reasoning": p.get("note"),
                    "fees": round(float(p.get("entry_fee") or 0)
                                  + float(p.get("exit_fee") or 0), 4),
                    "r_multiple": round(r, 4) if r is not None else None,
                })
        rows.sort(key=lambda r: (r["opened_at"] or "", r["agent"], r["position_id"]))
        text = _csv(_TRADE_COLUMNS, rows)
    elif what == "runs":
        for agent in agents:
            for r in store.list_runs(agent["id"], 1_000_000):
                rows.append({
                    **{k: r.get(k) for k in _RUN_COLUMNS},
                    "agent": agent["name"], "agent_model": agent.get("model"),
                    "run_id": r["id"], "started_ms": r["started_ms"],
                    "started_at": store.iso(r["started_ms"]),
                    "finished_at": store.iso(r.get("finished_ms")),
                    "seconds": (round((r["finished_ms"] - r["started_ms"]) / 1000, 1)
                                if r.get("finished_ms") else None),
                })
        rows.sort(key=lambda r: (r["started_ms"], r["agent"], r["run_id"]))
        text = _csv(_RUN_COLUMNS, rows)
    else:
        for agent in agents:
            kind = "rule bot" if rulebots.is_rule(agent.get("model")) else "claude agent"
            for r in stats.after_cost(store.equity_series(record["id"], agent["id"]),
                                      store.list_runs(agent["id"], 100_000)):
                rows.append({"hour_utc": store.iso(r["hour_ms"]), "hour_ms": r["hour_ms"],
                             "series": agent["name"], "kind": kind,
                             "equity": round(r["equity_before_cost"], 4),
                             "ai_cost_to_date_usd": round(r["ai_cost"], 4),
                             "equity_after_ai_cost": round(r["equity"], 4),
                             "cash": r.get("cash"), "open_positions": r.get("open_count")})
        for r in store.equity_series(record["id"], 0):
            rows.append({"hour_utc": store.iso(r["hour_ms"]), "hour_ms": r["hour_ms"],
                         "series": "BTC buy & hold", "kind": "benchmark",
                         "equity": round(float(r["equity"]), 4), "ai_cost_to_date_usd": 0,
                         "equity_after_ai_cost": round(float(r["equity"]), 4),
                         "btc_price": r.get("price")})
        rows.sort(key=lambda r: (r["hour_ms"], r["kind"] == "benchmark", r["series"]))
        text = _csv(_EQUITY_COLUMNS, rows)
    safe = re.sub(r"[^a-z0-9-]", "", str(record["name"]).lower()) or "arena"
    return f"{safe}-{what}.csv", text


# ── Chart series ──────────────────────────────────────────────────────────────

# Points per line on the charts. A year-long arena has 8,760 hours per agent:
# sent whole, that is a heavy payload every minute and more points than the
# chart has pixels. Longer series are thinned to one point per window.
MAX_POINTS = 600
_HOUR_MS = 3_600_000


def chart_step_ms(first_ms: Optional[int], last_ms: Optional[int]) -> int:
    """The window for thinning: one hour, or as many hours as keep every
    line under MAX_POINTS. The same for every line, so they stay aligned."""
    if first_ms is None or last_ms is None:
        return _HOUR_MS
    hours = (last_ms - first_ms) // _HOUR_MS + 1
    return _HOUR_MS * max(1, -(-hours // (MAX_POINTS - 2)))


def thin(points: List[List[float]], step_ms: int, deepest: bool = False) -> List[List[float]]:
    """At most one point per ``step_ms`` window, plus the first and the last.

    Equity keeps each window's last value (its close). A drawdown keeps the
    window's deepest value, so thinning never hides how far a line fell."""
    if step_ms <= _HOUR_MS or len(points) <= 2:
        return points
    out = [points[0]]
    window = None
    for p in points[1:-1]:
        w = p[0] - p[0] % step_ms
        if w != window:
            out.append(p)
            window = w
        elif not deepest or p[1] < out[-1][1]:
            out[-1] = p
    out.append(points[-1])
    return out


def drawdown(points: List[List[float]], start: float) -> List[List[float]]:
    """Each hour's fall from the running peak, in % (0 or negative). The
    peak starts at the starting balance, as in the leaderboard's max DD."""
    peak = start
    out = []
    for t, v in points:
        peak = max(peak, v)
        out.append([t, round((v / peak - 1) * 100, 2) if peak > 0 else 0.0])
    return out


def _runner_state() -> Dict[str, Any]:
    from tradingview_mcp.core.arena import runner

    on, why = runner.enabled()
    b = runner.budget()
    return {"on": on, "reason": None if on else why,
            "spent_today_usd": b["spent_today_usd"], "daily_cap_usd": b["daily_cap_usd"],
            "exhausted": b["exhausted"]}


def agent_journal(agent: Dict[str, Any]) -> Dict[str, Any]:
    """What the agent wrote for itself: the latest thesis per coin, its
    current plan and its last lessons. Read inside its own space."""
    from tradingview_mcp.core.arena import journal

    try:
        notes = service.in_space(agent["space"], journal.read, 200).get("notes", [])
    except Exception:  # noqa: BLE001  a journal must never break the page
        return {"theses": [], "plan": None, "lessons": []}
    theses: Dict[str, Dict[str, Any]] = {}
    plan = None
    lessons: List[Dict[str, Any]] = []
    for n in notes:  # oldest first, so later notes win
        brief = {"at": n["at"], "symbol": n.get("symbol"), "text": n["text"][:600]}
        if n["kind"] == "thesis":
            theses[n.get("symbol") or "general"] = brief
        elif n["kind"] == "plan":
            plan = brief
        elif n["kind"] == "lesson":
            lessons.append(brief)
    return {"theses": sorted(theses.values(), key=lambda t: t["at"], reverse=True)[:5],
            "plan": plan, "lessons": lessons[-3:][::-1]}


def data(arena_name: Optional[str] = None, trades: Any = None,
         agent: Optional[str] = None, agent_trades: Any = None) -> Dict[str, Any]:
    """Everything the page draws for one arena (the newest if not named).
    ``trades`` is how many trades to send, newest first; ``agent`` adds that
    agent's own view (``drill``), with ``agent_trades`` of its trades."""
    wanted = str(agent or "").strip().lower()[:40]  # before the loops below reuse the name
    arenas = store.list_arenas() if store.db_path().exists() else []
    out: Dict[str, Any] = {
        "arenas": [{"name": a["name"], "title": a.get("title"),
                    "state": store.arena_state(a)} for a in arenas],
        "as_of": store.iso(store.now_ms()),
    }
    if not arenas:
        return out
    chosen = next((a for a in arenas if a["name"] == arena_name), None) or arenas[0]
    board = service.standings(chosen["name"])
    start = float(chosen["starting_balance"])

    agents = store.list_agents(chosen["id"])
    series: Dict[str, List[List[float]]] = {}
    daily: Dict[str, List[Dict[str, Any]]] = {}
    hourly: Dict[str, List[Dict[str, Any]]] = {}
    runs: Dict[str, List[Dict[str, Any]]] = {}
    last_at: Dict[str, Optional[int]] = {}
    since: Dict[str, int] = {}
    now = store.now_ms()
    positions = {agent["name"]: _positions(agent["space"]) for agent in agents}
    still_open = [(name, p) for name, rows in positions.items()
                  for p in rows if p["status"] == "open"]
    priced = marks([(p["symbol"], p["market"]) for _, p in still_open], MARK_BUDGET_S)
    open_rows = [open_position(name, p, now, priced[(p["symbol"], p["market"])])
                 for name, p in still_open]
    for agent in agents:
        rows = store.equity_series(chosen["id"], agent["id"])
        last_at[agent["name"]] = max((r["at_ms"] for r in rows), default=None)
        since[agent["name"]] = agent.get("created_ms") or chosen["starts_ms"]
        series[agent["name"]] = [[r["hour_ms"], round(r["equity"], 2)] for r in rows]
        daily[agent["name"]] = stats.period_pnl(rows, 86_400_000, start)
        hourly[agent["name"]] = stats.period_pnl(rows, 3_600_000, start)[-24:]
        runs[agent["name"]] = [
            {"started_at": store.iso(r["started_ms"]),
             "seconds": (round((r["finished_ms"] - r["started_ms"]) / 1000)
                         if r.get("finished_ms") else None),
             "tokens": (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0),
             "tool_calls": r.get("tool_calls"),
             "cost_usd": r.get("cost_usd"),
             "summary": r.get("summary"),
             "error": r.get("error")}
            for r in store.list_runs(agent["id"], 5)
        ]
    bench = store.equity_series(chosen["id"], 0)
    bench_points = [[r["hour_ms"], round(r["equity"], 2)] for r in bench]
    hours = [p[0] for pts in [*series.values(), bench_points] for p in pts[:1] + pts[-1:]]
    step = chart_step_ms(min(hours, default=None), max(hours, default=None))
    dd = {name: thin(drawdown(pts, start), step, deepest=True) for name, pts in series.items()}
    series = {name: thin(pts, step) for name, pts in series.items()}
    feed = sorted((trade_row(name, p) for name, rows in positions.items() for p in rows),
                  key=lambda t: (t["opened_ms"], t["position_id"]), reverse=True)
    limit = trades_limit(trades)
    markers, markers_total = trade_markers(feed)
    closed = {name: _closed_in_order(rows) for name, rows in positions.items()}
    # One bin width for every agent shown in %, so their spreads compare.
    pct_step = stats.nice_step([v for rows in closed.values()
                                if not any(stats.r_multiple(p) is not None for p in rows)
                                for v in _pct_values(rows)])
    results = {name: trade_results(rows, pct_step) for name, rows in closed.items()}
    bench_name = f"{str(chosen.get('benchmark') or 'BTC').replace('USDT', '')} buy & hold"
    last_at[bench_name] = max((r["at_ms"] for r in bench), default=None)
    since[bench_name] = chosen["starts_ms"]
    picked = next((a for a in agents if a["name"] == wanted), None)
    if wanted:
        out["drill"] = (agent_drill(picked, positions[picked["name"]], now,
                                    drill_limit(agent_trades)) if picked else None)
        if not picked:
            out["drill_missing"] = wanted
    out.update({
        "freshness": freshness(chosen, last_at, since),
        "paused": {"all": store.get_setting("paused-all") == "1",
                   "arena": store.get_setting(f"paused-arena-{chosen['id']}") == "1"},
        "arena": board.get("arena"),
        "leaderboard": board.get("leaderboard", []),
        # How the standings rank, when they say (rank by return otherwise).
        "ranking": board.get("ranking"),
        "benchmarks": board.get("benchmarks"),
        "reliability": board.get("reliability"),
        "runner": _runner_state(),
        "hours_recorded": board.get("hours_recorded"),
        "starting_balance": start,
        "series": series,
        "benchmark_series": thin(bench_points, step),
        "drawdown_series": dd,
        "benchmark_drawdown": thin(drawdown(bench_points, start), step, deepest=True),
        "chart_step_hours": step // _HOUR_MS,
        "daily_pnl": daily,
        "hourly_pnl": hourly,
        "trades": feed[:limit],
        "trades_total": len(feed),
        "trades_limit": limit,
        "markers": markers,
        "markers_total": markers_total,
        "results": results,
        "head_to_head": _head_to_head(chosen, {n: len(rows) for n, rows in closed.items()}),
        "open_positions": open_rows,
        "unpriced_positions": sum(1 for r in open_rows if r["mark"] is None),
        "agents": [{**service.describe_agent(a), "runs": runs[a["name"]],
                    "journal": agent_journal(a)}
                   for a in agents],
    })
    return out


def page() -> str:
    return _PAGE


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Arena</title>
<style>
  :root {
    --bg: #0b0e13; --panel: #121721; --line: #1e2633; --text: #e6e9ef;
    --muted: #8a94a7; --up: #2ecc71; --down: #ff5c5c; --accent: #f5b942;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { display: flex; align-items: center; gap: 16px; padding: 18px 24px;
           border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; letter-spacing: .02em; }
  h1 small { color: var(--muted); font-weight: 400; margin-left: 8px; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .08em;
       color: var(--muted); margin: 0 0 12px; font-weight: 600; }
  select { background: var(--panel); color: var(--text); border: 1px solid var(--line);
           border-radius: 6px; padding: 6px 10px; font: inherit; }
  .state { padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;
           background: #1d2633; color: var(--muted); }
  .state.running { background: rgba(46,204,113,.15); color: var(--up); }
  .state.finished { background: rgba(245,185,66,.15); color: var(--accent); }
  .state.stale { background: rgba(255,92,92,.18); color: var(--down); }
  .alert { border-color: rgba(255,92,92,.5); color: var(--down); }
  .warn { color: var(--accent); }
  .banner { margin: 16px 24px 0; padding: 10px 14px; border: 1px solid rgba(255,92,92,.5);
            border-radius: 10px; color: var(--down); background: rgba(255,92,92,.08); }
  .asof { margin-left: auto; color: var(--muted); font-size: 12px; }
  main { padding: 20px 24px 40px; display: grid; gap: 20px;
         grid-template-columns: repeat(12, 1fr); }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
           padding: 16px 18px; min-width: 0; }
  .w12 { grid-column: span 12; } .w8 { grid-column: span 8; } .w4 { grid-column: span 4; }
  .w6 { grid-column: span 6; } .w3 { grid-column: span 3; }
  @media (max-width: 1000px) { .w8, .w4, .w6, .w3 { grid-column: span 12; } }
  .card .label { color: var(--muted); font-size: 12px; }
  .card .value { font-size: 22px; font-weight: 650; margin-top: 4px;
                 font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { padding: 7px 8px; text-align: right; border-bottom: 1px solid var(--line);
           white-space: nowrap; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; }
  th:first-child, td:first-child { text-align: left; }
  tr.bench td { color: var(--muted); font-style: italic; }
  .up { color: var(--up); } .down { color: var(--down); }
  .key { display: inline-block; margin-right: 14px; white-space: nowrap; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
            margin-right: 7px; vertical-align: -1px; }
  .scroll { overflow-x: auto; }
  * { scrollbar-color: #2a3444 transparent; scrollbar-width: thin; }
  .note { color: var(--muted); font-size: 12px; margin-top: 10px; }
  .trade { padding: 10px 0; border-bottom: 1px solid var(--line); }
  .trade:last-child { border-bottom: 0; }
  .trade .top { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
  .trade .why { color: var(--muted); margin-top: 4px; white-space: pre-wrap; }
  .tag { font-size: 11px; padding: 1px 7px; border-radius: 4px; background: #1d2633; }
  button { background: #1d2633; color: var(--text); border: 1px solid var(--line);
           border-radius: 6px; padding: 3px 10px; font: inherit; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--muted); }
  .feed { max-height: 560px; overflow-y: auto; }
  svg text { fill: var(--muted); font-size: 11px; }
  .empty { color: var(--muted); padding: 30px 0; text-align: center; }
  .heat td { padding: 5px 6px; font-size: 12px; }
  table.board td.agent { white-space: normal; min-width: 200px; max-width: 340px; }
  .tag.up { color: var(--up); } .tag.down { color: var(--down); } .tag.warn { color: var(--accent); }
  a.name { color: var(--text); text-decoration: none; border-bottom: 1px dotted var(--muted); }
  a.name:hover { border-bottom-color: var(--text); }
  a.dl { font-size: 11px; font-weight: 500; text-transform: none; letter-spacing: 0; margin-left: 10px;
         color: var(--muted); border: 1px solid var(--line); border-radius: 4px; padding: 1px 6px;
         text-decoration: none; }
  a.dl:hover { color: var(--text); border-color: var(--muted); }
  a.back { color: var(--muted); text-decoration: none; font-size: 12px; }
  a.back:hover { color: var(--text); }
  svg g.mk { cursor: pointer; }
  .mk-detail { white-space: pre-wrap; min-height: 1.4em; }
  .hists { display: flex; flex-wrap: wrap; gap: 14px 22px; }
  .hist { flex: 1 1 240px; max-width: 380px; min-width: 0; }
  table.h2h td { white-space: normal; vertical-align: top; min-width: 110px; }
  table.h2h td .tag { white-space: nowrap; }
  .levels { color: var(--muted); font-size: 12px; margin-top: 3px; }
  /* On a phone each row becomes a card: name on top, the numbers in a grid. */
  @media (max-width: 700px) {
    table.stack thead { display: none; }
    table.stack, table.stack tbody, table.stack td { display: block; }
    table.stack tr { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px 12px;
                     padding: 10px 0; border-bottom: 1px solid var(--line); }
    table.stack td { border: 0; padding: 0; text-align: left; white-space: normal; }
    table.stack td:first-child { grid-column: 1 / -1; max-width: none; }
    table.stack td[data-label]::before { content: attr(data-label); display: block;
                                         color: var(--muted); font-size: 11px; font-style: normal; }
    table.stack td[data-label=""]::before { content: none; }
    table.stack td:empty { display: none; }
    .card .value { font-size: 18px; }
  }
</style>
</head>
<body>
<header>
  <h1 id="title">Arena</h1>
  <span id="state" class="state"></span>
  <span id="stale" class="state stale" hidden>data stale</span>
  <select id="pick" aria-label="Arena"></select>
  <select id="tz" aria-label="Time zone"><option value="utc">Times in UTC</option><option value="local">Local time</option></select>
  <span class="asof" id="asof"></span>
</header>
<div id="banner" class="banner" role="status" hidden></div>
<main id="main"><div class="panel w12 empty">Loading…</div></main>
<script>
// Relative to this page: on a hosted server it sits under a secret path.
const DATA_URL = location.pathname.replace(/\/+$/, "") + "/data";
const COLORS = ["#4ea1ff", "#f5b942", "#2ecc71", "#c77dff", "#ff7a59",
                "#22d3ee", "#e879f9", "#a3e635", "#fb7185", "#94a3b8"];
const PARAMS = new URLSearchParams(location.search);
let chosen = PARAMS.get("a");
// One agent's own view (?agent=name), or null for the whole arena.
let agentView = PARAMS.get("agent") || null;
const TRADES_DEFAULT = 100, TRADES_MAX = 5000;
let tradesWanted = Math.min(TRADES_MAX, Math.max(1, parseInt(PARAMS.get("trades"), 10) || TRADES_DEFAULT));
// How many of one agent's trades its own view asks for.
const DRILL_DEFAULT = 500;
let drillWanted = Math.min(TRADES_MAX, Math.max(1, parseInt(PARAMS.get("agent_trades"), 10) || DRILL_DEFAULT));

const fmt = (n, d = 2) => n == null ? "–" :
  Number(n).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const pct = n => n == null ? "–" : (n > 0 ? "+" : "") + fmt(n, 2) + "%";
const cls = n => n > 0 ? "up" : n < 0 ? "down" : "";
const esc = s => String(s ?? "").replace(/[&<>"']/g,
  c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
// Every time on the page is in one zone, UTC unless the visitor picks local
// time (kept in this browser), and says which: "Dec 23, 14:05 UTC".
let TZ = "utc";
try { if (localStorage.getItem("arena-tz") === "local") TZ = "local"; } catch (e) { /* private mode */ }
const zone = () => TZ === "utc" ? {timeZone: "UTC"} : {};
const zoneLabel = () => TZ === "utc" ? "UTC" : "local time";
const when = iso => iso ? new Date(iso).toLocaleString(undefined,
  {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", timeZoneName: "short", ...zone()}) : "–";
// Prices: as many decimals as the size needs, no trailing zeros, any locale.
const price = n => n == null ? "–" : Number(n).toLocaleString(undefined,
  {maximumFractionDigits: Math.abs(n) >= 1000 ? 2 : Math.abs(n) >= 1 ? 4 : 8});
// A plain number from the data, never raw text: at most two decimals.
const num = n => n == null ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: 2});
const lev = n => n == null ? "–" : num(n) + "x";
const money = n => n == null ? "–" : "$" + fmt(n);
const clock = t => new Date(t).toLocaleTimeString(undefined, {hour: "2-digit", minute: "2-digit", timeZoneName: "short", ...zone()});
const hourLabel = t => new Date(t).toLocaleString(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", ...zone()});
const dayLabel = t => new Date(t).toLocaleDateString(undefined, {month: "short", day: "numeric", timeZone: "UTC"});
const signed = (n, d = 2) => n == null ? "–" : (n > 0 ? "+" : "") + fmt(n, d);
function dur(minutes) {
  if (minutes == null) return "–";
  const m = Math.floor(minutes % 60), h = Math.floor(minutes / 60) % 24, days = Math.floor(minutes / 1440);
  return days ? days + " d " + h + " h" : h ? h + " h " + m + " min" : m + " min";
}
const axisTime = t => new Date(t).toLocaleString(undefined, {month: "short", day: "numeric", hour: "2-digit", ...zone()});
// "2 h 10 min": the time between two instants (ISO strings or epoch ms).
function ago(later, earlier) {
  const m = Math.max(0, Math.floor((new Date(later) - new Date(earlier)) / 60000));
  if (m < 60) return m + " min";
  const h = Math.floor(m / 60);
  return h < 48 ? h + " h" + (m % 60 ? " " + (m % 60) + " min" : "") : (h / 24).toFixed(1) + " days";
}

// Smallest and largest of one coordinate over many point lists. A loop on
// purpose: spreading 100k+ values into Math.min overflows the call stack.
function extent(lists, k) {
  let lo = Infinity, hi = -Infinity;
  for (const pts of lists) for (const p of pts) { const v = p[k]; if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}

function lineChart(o) {
  const W = 900, H = o.height, P = {l: 64, r: 16, t: 12, b: 28};
  const [x0, x1] = o.x;
  const lists = o.lines.map(l => l.pts).concat([o.dashed, [[x0, o.baseline]]]);
  let [y0, y1] = extent(lists, 1);
  const pad = (y1 - y0) * .08 || Math.abs(y1) * .01 || 1;
  y0 -= pad; y1 += pad;
  if (o.ceiling != null) y1 = Math.min(y1, o.ceiling);
  const X = t => P.l + (t - x0) / (x1 - x0) * (W - P.l - P.r);
  const Y = v => P.t + (1 - (v - y0) / (y1 - y0)) * (H - P.t - P.b);
  const path = pts => pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (y1 - y0) * i / 4, y = Y(v);
    g += `<line x1="${P.l}" x2="${W - P.r}" y1="${y}" y2="${y}" stroke="#1e2633"/>` +
         `<text x="${P.l - 8}" y="${y + 4}" text-anchor="end">${o.yFmt(v)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const t = x0 + (x1 - x0) * i / 4;
    g += `<text x="${X(t)}" y="${H - 8}" text-anchor="${i === 0 ? "start" : i === 4 ? "end" : "middle"}">${esc(axisTime(t))}</text>`;
  }
  g += `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(o.baseline)}" y2="${Y(o.baseline)}" stroke="#8a94a7" stroke-dasharray="2 4"/>`;
  if (o.dashed.length > 1)
    g += `<path d="${path(o.dashed)}" fill="none" stroke="#e6e9ef" stroke-width="1.5" stroke-dasharray="6 5" opacity=".7"/>`;
  for (const l of o.lines) {
    if (l.pts.length > 1) g += `<path d="${path(l.pts)}" fill="none" stroke="${l.color}" stroke-width="${o.stroke}"/>`;
    for (const p of l.pts.slice(-1)) g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3.5" fill="${l.color}"/>`;
  }
  // Trades on their agent's line: a triangle at the entry (pointing down
  // for a short), a dot at the exit, green or red by its result.
  for (const m of o.markers || []) {
    const x = X(Math.min(x1, Math.max(x0, m.t))), y = Y(Math.min(y1, Math.max(y0, m.v)));
    const shape = m.kind === "exit"
      ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="${m.fill}" stroke="${m.stroke}" stroke-width="1.5"/>`
      : `<path d="M${x.toFixed(1)},${(y + (m.down ? 6 : -6)).toFixed(1)}L${(x + 5.2).toFixed(1)},${(y + (m.down ? -3 : 3)).toFixed(1)}L${(x - 5.2).toFixed(1)},${(y + (m.down ? -3 : 3)).toFixed(1)}Z" fill="${m.stroke}" stroke="#0b0e13" stroke-width="1"/>`;
    g += `<g class="mk" data-mk="${m.i}"><title>${esc(markText(m))}</title>${shape}</g>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(o.label)}">${g}</svg>`;
}

// The value of a line at time t, between its points (its first or last
// value outside them): where a trade's mark sits on its agent's line.
function valueAt(pts, t) {
  if (!pts || !pts.length) return null;
  if (t <= pts[0][0]) return pts[0][1];
  const last = pts[pts.length - 1];
  if (t >= last[0]) return last[1];
  let lo = 0, hi = pts.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (pts[mid][0] <= t) lo = mid; else hi = mid; }
  const [ta, va] = pts[lo], [tb, vb] = pts[hi];
  return tb === ta ? vb : va + (vb - va) * (t - ta) / (tb - ta);
}

// What a trade mark says, as plain text (escaped where it is drawn).
function markText(m) {
  const side = String(m.side).toUpperCase(), at = when(new Date(m.t).toISOString());
  return m.kind === "entry"
    ? `${m.agent} · ${side} ${m.symbol} · entry ${price(m.price)} · ${at}` + (m.text ? "\n" + m.text : "")
    : `${m.agent} · ${side} ${m.symbol} closed at ${price(m.price)} · P&L ${signed(m.pnl)} · ${m.reason || "closed"} · ${at}` +
      (m.text ? "\nexit note: " + m.text : "");
}

// The marks drawn on the page, by their data-mk index; the one picked
// (clicked, tapped or pointed at) is kept across redraws.
let MARKS = [], markPicked = null;
const markKey = m => m.agent + "|" + m.id + "|" + m.kind;

function markersOn(marks, lines) {
  const byName = {};
  for (const l of lines) byName[l.name] = l;
  const out = [];
  for (const m of marks || []) {
    const l = byName[m.agent];
    const v = l ? valueAt(l.pts, m.t) : null;
    if (v == null) continue;
    out.push({...m, i: MARKS.length, v, stroke: l.color, down: m.side === "short",
              fill: m.pnl > 0 ? "#2ecc71" : m.pnl < 0 ? "#ff5c5c" : "#8a94a7"});
    MARKS.push(m);
  }
  return out;
}

function markNote(shown, total) {
  const picked = MARKS.find(m => markKey(m) === markPicked);
  return '<span class="key" style="color:#8a94a7">▲ entry (▼ short) · ● exit, green a win, red a loss</span>' +
    (total > shown ? `<div class="note">Showing ${fmt(shown, 0)} of ${fmt(total, 0)} trade marks: thinned to one per agent per stretch of time, the largest result kept.</div>` : "") +
    `<div class="note mk-detail" id="mk-detail">${picked ? esc(markText(picked)) : "Point at a mark (or tap it) to see the trade."}</div>`;
}

function showMark(i) {
  const m = MARKS[i];
  if (!m) return;
  markPicked = markKey(m);
  const box = document.getElementById("mk-detail");
  if (box) box.innerHTML = esc(markText(m));
}

function xRange(d) {
  let [x0, x1] = extent(Object.values(d.series).concat([d.benchmark_series]), 0);
  if (x0 === Infinity) return null;
  if (x0 === x1) { x0 -= 3.6e6; x1 += 3.6e6; }
  return [x0, x1];
}

function linesOf(d, byAgent) {
  const names = Object.keys(d.series);
  return Object.entries(byAgent || {}).map(([name, pts]) =>
    ({name, pts, color: COLORS[names.indexOf(name) % COLORS.length]}));
}

const swatch = (color, text) => `<span class="key"><span class="swatch" style="background:${color}"></span>${text}</span>`;

function thinNote(d) {
  return d.chart_step_hours > 1
    ? `<div class="note">Long arena: one point per ${d.chart_step_hours} h on the charts (equity shows each window's last value, drawdown its deepest).</div>` : "";
}

function chart(d) {
  const x = xRange(d);
  if (!x) return '<div class="empty">No hours recorded yet. The first point appears within a few minutes of the start.</div>';
  const lines = linesOf(d, d.series);
  const marks = d.markers || [];
  const svg = lineChart({lines, dashed: d.benchmark_series, x, baseline: d.starting_balance,
                         yFmt: v => fmt(v, 0), height: 320, stroke: 2.2, label: "Equity by hour",
                         markers: markersOn(marks, lines)});
  const legend = lines.map(l => swatch(l.color, esc(l.name))).join("") +
    '<span class="key" style="color:#8a94a7">– – BTC buy &amp; hold</span><span class="key" style="color:#8a94a7">··· start</span>' +
    `<span class="key" style="color:#8a94a7">times in ${zoneLabel()}</span>` +
    (marks.length ? markNote(marks.length, d.markers_total ?? marks.length) : "");
  return svg + `<div class="note">${legend}</div>` + thinNote(d);
}

// The equity of one agent against BTC, with its own trades marked.
function agentChart(d, name) {
  const x = xRange(d);
  if (!x) return '<div class="empty">No hours recorded yet.</div>';
  const lines = linesOf(d, {[name]: d.series[name] || []});
  const marks = d.drill.markers || [];
  const svg = lineChart({lines, dashed: d.benchmark_series, x, baseline: d.starting_balance,
                         yFmt: v => fmt(v, 0), height: 280, stroke: 2.2, label: "Equity by hour, " + name,
                         markers: markersOn(marks, lines)});
  return svg + `<div class="note">${swatch(lines[0].color, esc(name))}<span class="key" style="color:#8a94a7">– – BTC buy &amp; hold</span>` +
    `<span class="key" style="color:#8a94a7">times in ${zoneLabel()}</span>` +
    (marks.length ? markNote(marks.length, d.drill.markers_total ?? marks.length) : "") + "</div>" + thinNote(d);
}

function agentDdChart(d, name) {
  const x = xRange(d);
  const pts = (d.drawdown_series || {})[name] || [];
  if (!x || !pts.length) return '<div class="empty">Nothing recorded yet.</div>';
  const lines = linesOf(d, {[name]: pts});
  const svg = lineChart({lines, dashed: d.benchmark_drawdown || [], x, baseline: 0, ceiling: 0,
                         yFmt: v => fmt(v, 1) + "%", height: 170, stroke: 1.8, label: "Drawdown from peak, " + name});
  return svg + `<div class="note">Now ${fmt(pts[pts.length - 1][1], 1)}% · worst ${fmt(extent([pts], 1)[0], 1)}% below its own peak; BTC dashed.</div>`;
}

function ddChart(d) {
  const x = xRange(d);
  if (!x) return '<div class="empty">Nothing recorded yet.</div>';
  const lines = linesOf(d, d.drawdown_series);
  const bench = d.benchmark_drawdown || [];
  const svg = lineChart({lines, dashed: bench, x, baseline: 0, ceiling: 0, yFmt: v => fmt(v, 1) + "%",
                         height: 200, stroke: 1.8, label: "Drawdown from peak by hour"});
  const now = pts => pts.length ? pts[pts.length - 1][1] : null;
  const worst = pts => pts.length ? extent([pts], 1)[0] : null;
  const read = pts => pts.length ? ` now ${fmt(now(pts), 1)}% · worst ${fmt(worst(pts), 1)}%` : " (nothing recorded)";
  const legend = lines.map(l => swatch(l.color, esc(l.name) + read(l.pts))).join("") +
    `<span class="key" style="color:#8a94a7">– – BTC buy &amp; hold${read(bench)}</span>`;
  return svg + `<div class="note">${legend}</div><div class="note">How far each line is below its own highest value so far, in %. 0 means at a new high.</div>`;
}

// The agent's state from the standings ("running", "idle: runner off",
// "failing: <error>", ...); absent on older servers.
function statusTag(r) {
  const s = r.status || (r.retired ? "retired" : "");
  if (!s) return "";
  const kind = s === "running" ? "up" : s.startsWith("failing") ? "down"
    : s.startsWith("idle") || s === "paused" ? "warn" : "";
  return ` <span class="tag ${kind}" title="${esc(s)}">${esc(s.length > 42 ? s.slice(0, 42) + "…" : s)}</span>`;
}

const dd = v => v ? "-" + fmt(v) + "%" : "0%";

// An agent without a rank (a Claude agent that has not run yet) shows "–".
const place = r => r.rank == null ? "–" : Number(r.rank) + ".";

// A link to one agent's own view (or, with no name, back to the arena).
function agentHref(name) {
  const q = new URLSearchParams();
  if (chosen) q.set("a", chosen);
  if (name) q.set("agent", name);
  return location.pathname + (q.toString() ? "?" + q.toString() : "");
}
const agentLink = name => `<a class="name" href="${esc(agentHref(name))}" data-agent="${esc(name)}" title="Open ${esc(name)}'s own view"><b>${esc(name)}</b></a>`;
const exportLink = what => `<a class="dl" href="${esc(location.pathname.replace(/\/+$/, "") + "/export/" + what + ".csv" + (chosen ? "?a=" + encodeURIComponent(chosen) : ""))}" download title="Download every row as CSV">CSV</a>`;

// ── Head to head, after AI cost ──
const VERDICT = {"ahead": "up", "likely ahead": "up", "behind": "down", "likely behind": "down", "unclear": "warn"};

function h2hCell(c, col) {
  const label = `data-label="vs ${esc(col ? col.name : c.vs)}"`;
  if (c.self) return `<td ${label} class="self" title="${esc(c.read)}"><span class="note">–</span></td>`;
  const gap = c.gap_pct == null ? "–" : signed(c.gap_pct) + " pts";
  const ahead = c.hours_ahead_pct == null ? "" : `ahead ${fmt(c.hours_ahead_pct, 0)}% of ${fmt(c.hours, 0)} h`;
  const days = c.days_compared ? ` · ${fmt(c.days_ahead_pct, 0)}% of ${fmt(c.days_compared, 0)} day${c.days_compared === 1 ? "" : "s"}` : "";
  const p = c.p_ahead == null ? "" : ` · p ${fmt(c.p_ahead, 2)}`;
  return `<td ${label} title="${esc(c.read)}"><span class="${cls(c.gap_pct)}">${gap}</span>
    <div class="note" style="margin:2px 0 3px">${ahead}${days}${p}</div><span class="tag ${VERDICT[c.verdict] || ""}">${esc(c.verdict)}</span></td>`;
}

function h2hNote(h) {
  const m = h.minimums || {};
  return `<div class="note">After AI cost (estimated from tokens; rule bots are free). Each pair is measured from when the later of the two joined, from the starting balance as on the leaderboard. Each cell: the agent's return minus the other's, in points; the share of hours it was ahead, and of completed days (UTC) it gained more; and a verdict from day-block bootstrap resamples (p: the share above zero, completed hours). A verdict needs more than ${num(m.hours_together_more_than)} h together and ${num(m.closed_trades)} closed trades (for two Claude agents, each): "too early" until then. "ahead" or "behind" needs p beyond ${fmt(h.bar_for_strong * 100, 1)}% (the bar rises with the number of comparisons). Beta 1 moves like holding BTC, 0 not at all (hourly returns before AI cost).</div>` +
    (h.note ? `<div class="note warn">${esc(h.note)}</div>` : "");
}

function headToHead(d, only) {
  const h = d.head_to_head;
  if (!h) return '<div class="empty">Not sent by this server.</div>';
  if (h.error) return `<div class="note warn">${esc(h.error)}</div>`;
  const rows = (h.rows || []).filter(r => !only || r.agent === only);
  if (!rows.length) return `<div class="empty">${esc(only ? "Head to head is for Claude agents; this one is a rule bot." : h.note || "No Claude agents to compare yet.")}</div>`;
  const color = name => COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const head = h.columns.map(c => `<th title="${esc(c.kind)}">${esc(c.name)}</th>`).join("");
  const body = rows.map(r => `<tr><td><span class="swatch" style="background:${color(r.agent)}"></span>${agentLink(r.agent)}
      <div class="note" style="margin:2px 0 0">${fmt(r.closed_trades, 0)} closed trade${r.closed_trades === 1 ? "" : "s"} · AI ${money(r.ai_cost_usd)}</div></td>
    ${r.cells.map((c, i) => h2hCell(c, h.columns[i])).join("")}
    <td data-label="Beta to BTC" title="${esc(r.beta_note || "")}">${r.beta_to_btc == null ? '<span class="tag">too early</span>' : fmt(r.beta_to_btc)}</td>
    <td data-label="Corr. to BTC">${r.correlation_to_btc == null ? "–" : fmt(r.correlation_to_btc)}</td></tr>`).join("");
  return `<div class="scroll" data-scroll="h2h${only ? "-one" : ""}"><table class="stack h2h"><thead><tr><th>Claude agent</th>${head}
    <th title="How much its hourly return moves with BTC's">Beta to BTC</th><th title="Correlation of hourly returns with BTC">Corr. to BTC</th></tr></thead>
    <tbody>${body}</tbody></table></div>` + h2hNote(h);
}

// ── Closed-trade results ──
// A small bar chart of results: bins centred on multiples of the step,
// green above zero, red below.
function histo(res, big) {
  const bins = (res && res.bins) || [];
  if (!bins.length) return '<div class="note">No closed trades yet.</div>';
  const W = big ? 440 : 300, H = big ? 130 : 96, P = {l: 4, r: 4, t: 16, b: 18};
  let top = 1;
  for (const b of bins) if (b.count > top) top = b.count;
  const bw = (W - P.l - P.r) / bins.length, unit = res.unit === "R" ? "R" : "%";
  const label = b => (b.or_less ? "≤ " : b.or_more ? "≥ " : "") + (b.at > 0 ? "+" : "") + num(b.at) + unit;
  let g = "";
  bins.forEach((b, i) => {
    const h = (H - P.t - P.b) * b.count / top, x = P.l + i * bw, y = H - P.b - h;
    const fill = b.at > 0 ? "#2ecc71" : b.at < 0 ? "#ff5c5c" : "#8a94a7";
    g += `<g><title>${esc(label(b))}: ${b.count} trade${b.count === 1 ? "" : "s"}</title>` +
      `<rect x="${(x + 1).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, bw - 2).toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" opacity=".85"/>` +
      (b.count ? `<text x="${(x + bw / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle">${b.count}</text>` : "") + "</g>";
  });
  const zero = bins.findIndex(b => b.at === 0);
  for (const i of [...new Set([0, zero, bins.length - 1])].filter(i => i >= 0))
    g += `<text x="${(P.l + (i + .5) * bw).toFixed(1)}" y="${H - 4}" text-anchor="${i === 0 && bins.length > 1 ? "start" : i === bins.length - 1 && bins.length > 1 ? "end" : "middle"}">${esc(label(bins[i]))}</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Closed-trade results in ${unit}">${g}</svg>`;
}

function resultLine(res) {
  if (!res || !res.trades) return "No closed trades yet.";
  const u = res.unit === "R" ? "R" : "%";
  return `${fmt(res.counted, 0)} trade${res.counted === 1 ? "" : "s"} · ${fmt(res.wins, 0)} won · average ${signed(res.average)}${u} · best ${signed(res.best)}${u} · worst ${signed(res.worst)}${u}` +
    (res.left_out ? ` · ${fmt(res.left_out, 0)} with no first stop left out` : "");
}

const RESULTS_NOTE = '<div class="note">R: the net result over the risk at the first stop (a full stop-out is about -1R, fees included). Trades with no first stop are shown in % of their size instead.</div>';

function resultsPanel(d) {
  const color = name => COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const items = Object.keys(d.series).filter(n => d.results && d.results[n] && d.results[n].trades).map(n =>
    `<div class="hist">${swatch(color(n), agentLink(n))}<span class="tag">${d.results[n].unit === "R" ? "in R" : "in % of size"}</span>
      ${histo(d.results[n], false)}<div class="note" style="margin-top:2px">${resultLine(d.results[n])}</div></div>`).join("");
  return items ? `<div class="hists">${items}</div>` + RESULTS_NOTE : '<div class="empty">No closed trades yet.</div>';
}

function board(d) {
  const color = name => COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const rows = d.leaderboard.map(r => `<tr>
    <td class="agent">${place(r)} <span class="swatch" style="background:${color(r.agent)}"></span>${agentLink(r.agent)}${statusTag(r)}
      <div class="note" style="margin:2px 0 0 0">${esc(r.model || "")}${r.edge && r.edge.p_beats_buy_and_hold != null ? ` · beats BTC in ${fmt(r.edge.p_beats_buy_and_hold * 100, 0)}% of resamples: ${esc(r.edge.read)}` : ""}</div>
      ${r.joined_late_hours > 0 ? `<div class="note" style="margin:2px 0 0 0">joined ${fmt(r.joined_late_hours, 1)} h after the start; compared with BTC from then</div>` : ""}</td>
    <td data-label="Return" class="${cls(r.return_pct)}">${pct(r.return_pct)}</td>
    <td data-label="vs hold BTC" class="${cls(r.vs_buy_and_hold_pct)}">${pct(r.vs_buy_and_hold_pct)}</td>
    <td data-label="Equity">${fmt(r.equity)}</td>
    <td data-label="Max DD">${dd(r.max_drawdown_pct)}</td>
    <td data-label="Trades">${fmt(r.trades, 0)}</td><td data-label="Win">${r.win_rate_pct == null ? "–" : fmt(r.win_rate_pct, 0) + "%"}</td>
    <td data-label="PF">${r.profit_factor == null ? "–" : r.profit_factor === Infinity ? "∞" : fmt(r.profit_factor)}</td>
    <td data-label="Fees">${fmt(r.fees_paid)}</td><td data-label="Sharpe">${r.sharpe == null ? "–" : fmt(r.sharpe)}</td>
    <td data-label="Open">${fmt(r.open_positions ?? 0, 0)}</td>
    <td data-label="AI cost">${(r.model || "").startsWith("rule:") ? '<span class="tag">free</span>' : r.runs ? "$" + fmt(r.ai_cost_usd) : "–"}</td>
    <td data-label="After AI" class="${cls(r.return_after_ai_cost_pct)}">${r.runs ? pct(r.return_after_ai_cost_pct) : "–"}</td></tr>`).join("");
  const b = d.benchmarks || {}, bh = b.buy_and_hold || {};
  return `<div class="scroll" data-scroll="board"><table class="board stack"><thead><tr><th>Agent</th><th>Return</th><th>vs hold BTC</th><th>Equity</th>
    <th>Max DD</th><th>Trades</th><th>Win</th><th>PF</th><th>Fees</th><th>Sharpe</th><th>Open</th><th title="Estimated Claude API cost">AI cost</th><th title="Return after paying for the model">After AI</th></tr></thead>
    <tbody>${rows || '<tr><td colspan="13" class="empty">No agents yet.</td></tr>'}
    <tr class="bench"><td class="agent">BTC buy &amp; hold</td><td data-label="Return">${pct(bh.return_pct)}</td><td data-label="vs hold BTC">–</td>
      <td data-label="Equity">${fmt(bh.equity)}</td><td data-label="Max DD">${dd(bh.max_drawdown_pct)}</td><td colspan="8"></td></tr>
    <tr class="bench"><td class="agent">Do nothing</td><td data-label="Return">0.00%</td><td data-label="vs hold BTC">–</td>
      <td data-label="Equity">${fmt(d.starting_balance)}</td><td colspan="9"></td></tr>
    </tbody></table></div><div class="note">${d.ranking
      ? "Ranked by return after AI cost (rule bots cost nothing); Claude agents that have not run yet are not ranked."
      : "Ranked by return."}</div>${d.reliability ? `<div class="note">⚠ ${esc(d.reliability)}</div>` : ""}`;
}

function pnlTable(byAgent, label, keyFmt, key) {
  const names = Object.keys(byAgent);
  const periods = [...new Set(names.flatMap(n => byAgent[n].map(r => r.period_ms)))].sort();
  if (!periods.length) return '<div class="empty">Nothing recorded yet.</div>';
  const cell = (n, p) => { const r = byAgent[n].find(x => x.period_ms === p);
    return r ? `<td class="${cls(r.pnl)}">${r.pnl > 0 ? "+" : ""}${fmt(r.pnl)}</td>` : "<td>–</td>"; };
  return `<div class="scroll" data-scroll="pnl-${key}"><table class="heat"><thead><tr><th>${label}</th>${names.map(n => `<th>${esc(n)}</th>`).join("")}</tr></thead>
    <tbody>${periods.slice().reverse().map(p => `<tr><td>${keyFmt(p)}</td>${names.map(n => cell(n, p)).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function openPositions(d) {
  const rows = d.open_positions || [];
  if (!rows.length) return '<div class="empty">No open positions.</div>';
  const color = name => COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const hasR = rows.some(r => r.r_multiple != null);
  const room = v => v == null ? "–" : `<span class="${v < 0 ? "down" : ""}">${fmt(v)}%</span>`;
  const body = rows.map(r => `<tr>
    <td><span class="swatch" style="background:${color(r.agent)}"></span><b>${esc(r.agent)}</b></td>
    <td data-label="Coin">${esc(r.symbol)}</td><td data-label="Side">${esc(String(r.side).toUpperCase())}</td>
    <td data-label="Size">${fmt(r.notional)}</td><td data-label="Leverage">${lev(r.leverage)}</td>
    <td data-label="Entry">${price(r.entry_price)}</td>
    <td data-label="Mark">${r.mark == null ? `<span class="warn" title="${esc(r.price_error)}">no price</span>` : price(r.mark)}</td>
    <td data-label="Unrealised" class="${cls(r.unrealised_pnl)}">${signed(r.unrealised_pnl)}</td>
    <td data-label="% of margin" class="${cls(r.unrealised_pct_of_margin)}">${pct(r.unrealised_pct_of_margin)}</td>
    ${hasR ? `<td data-label="R so far" class="${cls(r.r_multiple)}">${r.r_multiple == null ? "–" : signed(r.r_multiple) + "R"}</td>` : ""}
    <td data-label="To stop">${room(r.to_stop_pct)}</td><td data-label="To target">${room(r.to_target_pct)}</td>
    <td data-label="Held">${dur(r.held_minutes)}</td></tr>`).join("");
  const priced = rows.filter(r => r.unrealised_pnl != null);
  const total = priced.reduce((s, r) => s + r.unrealised_pnl, 0);
  const unpriced = rows.length - priced.length;
  return `<div class="scroll" data-scroll="positions"><table class="stack"><thead><tr><th>Agent</th><th>Coin</th><th>Side</th><th>Size</th><th>Leverage</th>
    <th>Entry</th><th>Mark</th><th>Unrealised</th><th title="Unrealised P&amp;L as a share of the margin posted">% of margin</th>
    ${hasR ? '<th title="Move so far in units of the first stop distance">R so far</th>' : ""}
    <th title="How far the price can move before the stop is hit (negative: already crossed)">To stop</th>
    <th title="How far the price still has to move to reach the target">To target</th><th>Held</th></tr></thead>
    <tbody>${body}<tr class="bench"><td data-label="" colspan="7">Total, priced positions</td>
    <td data-label="Unrealised" class="${cls(total)}">${signed(total)}</td><td colspan="${hasR ? 5 : 4}"></td></tr></tbody></table></div>
    ${unpriced ? `<div class="note warn">${unpriced} position${unpriced > 1 ? "s" : ""} could not be priced and ${unpriced > 1 ? "are" : "is"} shown with "no price"; ${unpriced > 1 ? "they are" : "it is"} not in the total.</div>` : ""}
    <div class="note">Marks are live prices fetched for this page (reused for 30 s). Unrealised P&amp;L is an estimate at that price, before the exit fee and funding.</div>`;
}

function trades(d) {
  if (!d.trades.length) return '<div class="empty">No trades yet.</div>';
  const total = d.trades_total ?? d.trades.length, shown = d.trades.length;
  // No more than the server sends: at its cap the button would ask again
  // for the same trades and stay on "Loading…".
  const more = Math.min(200, total - shown, TRADES_MAX - shown);
  const capped = shown >= TRADES_MAX && total > shown;
  const head = `<div class="note" style="margin:0 0 6px">Showing ${capped ? "the newest " : ""}${fmt(shown, 0)} of ${fmt(total, 0)} trades, newest first${capped ? " (the most this page shows)" : ""}.${more > 0 ? ` <button type="button" class="more" data-more="${more}">Show ${fmt(more, 0)} more</button>` : ""}</div>`;
  return head + '<div class="feed" data-scroll="trades">' + d.trades.map(t => {
    const res = t.status === "closed"
      ? `<span class="${cls(t.realised_pnl)}">${signed(t.realised_pnl)}</span> <span class="tag">${esc(t.close_reason)}</span> at ${price(t.exit_price)}`
      : '<span class="tag" style="color:#4ea1ff">open</span>';
    return `<div class="trade"><div class="top"><b>${esc(t.agent)}</b>
      <span>${esc(String(t.side).toUpperCase())} ${esc(t.symbol)}</span>
      <span class="note" style="margin:0">${fmt(t.notional)} @ ${price(t.entry_price)} · ${lev(t.leverage)} · stop ${price(t.stop_loss)}${t.initial_stop != null && t.initial_stop !== t.stop_loss ? " (first " + price(t.initial_stop) + ")" : ""} · target ${price(t.take_profit)}</span>
      <span style="margin-left:auto">${res}</span></div>
      <div class="note" style="margin:2px 0 0">${when(t.opened_at)}${t.closed_at ? " → " + when(t.closed_at) : ""}</div>
      ${t.reasoning ? `<div class="why">${esc(t.reasoning)}</div>` : ""}
      ${t.status === "closed" && t.close_note ? `<div class="why"><span class="tag">exit note</span> ${esc(t.close_note)}</div>` : ""}</div>`;
  }).join("") + "</div>";
}

function agents(d) {
  return d.agents.map(a => `<div class="trade"><div class="top">${agentLink(a.name)}
    <span class="tag">${esc(a.model || "")}</span>${a.template ? `<span class="tag">${esc(a.template)}</span>` : ""}${a.effort ? `<span class="tag" title="effort: ${esc(a.effort_source || "")}">effort ${esc(a.effort)}</span>` : ""}<span class="note" style="margin:0">every ${a.runs_every_minutes} min</span></div>
    <div class="why">${esc(a.strategy)}</div>
    ${a.runs.length ? a.runs.map(r => `<div class="note">${when(r.started_at)} · ${r.seconds ?? "…"}s · ${r.tool_calls ?? 0} tools · ${fmt(r.tokens, 0)} tokens${r.cost_usd != null ? " · $" + fmt(r.cost_usd, 3) : ""}${r.error ? ` · <span class="down">${esc(r.error)}</span>` : ""}${r.summary ? `<div class="why">${esc(r.summary)}</div>` : ""}</div>`).join("")
      : '<div class="note">Not run yet.</div>'}
    ${journalHtml(a.journal, a.name)}</div>`).join("") || '<div class="empty">No agents yet.</div>';
}

function journalHtml(j, name) {
  if (!j || (!j.plan && !j.theses.length && !j.lessons.length)) return "";
  const item = (label, n) => `<div class="note"><span class="tag">${esc(label)}</span> ${when(n.at)}<div class="why">${esc(n.text)}</div></div>`;
  return `<details class="journal" data-key="journal-${esc(name)}"><summary class="note">Journal</summary>
    ${j.plan ? item("plan", j.plan) : ""}
    ${j.theses.map(t => item("thesis " + (t.symbol || ""), t)).join("")}
    ${j.lessons.map(l => item("lesson", l)).join("")}</details>`;
}

// ── One agent's own view ──
function levelsLine(t) {
  const stops = (t.levels || []).filter(l => l.kind === "stop"), targets = (t.levels || []).filter(l => l.kind === "target");
  const lv = l => `<span title="${esc(l.note || "")}">${price(l.price)}</span>`;
  if (!stops.length)  // a wallet from before stops were dated
    return `stop ${price(t.stop_loss)}${t.initial_stop != null && t.initial_stop !== t.stop_loss ? " (first " + price(t.initial_stop) + ")" : ""} · target ${price(t.take_profit)}`;
  const hidden = (t.stop_moves || 0) + 1 - stops.length;
  const path = stops.map((l, i) => (i ? lv(l) + ` <span class="note">(${esc(when(l.from))})</span>` : (stops.length > 1 || hidden > 0 ? "first " : "") + lv(l)) +
    (i === 0 && hidden > 0 ? ` → … ${fmt(hidden, 0)} more …` : "")).join(" → ");
  const tgt = targets.length ? targets.map(lv).join(" → ") : price(t.take_profit);
  return `stop: ${path}${t.stop_moves ? ` <span class="tag">moved ${fmt(t.stop_moves, 0)}×</span>` : ""} · target: ${tgt}`;
}

function drillTrades(dr) {
  if (!dr.trades.length) return '<div class="empty">No trades yet.</div>';
  const shown = dr.trades.length, total = dr.trades_total ?? shown;
  // As for the arena's trades: never more than the server will send.
  const more = Math.min(500, total - shown, TRADES_MAX - shown);
  const head = total > shown
    ? `<div class="note" style="margin:0 0 6px">Showing the newest ${fmt(shown, 0)} of ${fmt(total, 0)} trades${more > 0 ? "" : " (the most this page shows)"}; the CSV has them all.${more > 0 ? ` <button type="button" class="more" data-drill-more="${shown + more}">Show ${fmt(more, 0)} more</button>` : ""}</div>` : "";
  return head + '<div class="feed" data-scroll="drill-trades">' + dr.trades.map(t => {
    const res = t.status === "closed"
      ? `<span class="${cls(t.realised_pnl)}">${signed(t.realised_pnl)}</span>${t.r_multiple != null ? ` <span class="${cls(t.r_multiple)}">(${signed(t.r_multiple)}R)</span>` : t.pct_of_size != null ? ` <span class="note">(${signed(t.pct_of_size)}% of size)</span>` : ""} <span class="tag">${esc(t.close_reason)}</span> at ${price(t.exit_price)}`
      : '<span class="tag" style="color:#4ea1ff">open</span>';
    return `<div class="trade"><div class="top"><b>${esc(String(t.side).toUpperCase())} ${esc(t.symbol)}</b>
      <span class="note" style="margin:0">${fmt(t.notional)} @ ${price(t.entry_price)} · ${lev(t.leverage)}${t.fees ? " · fees " + fmt(t.fees) : ""}</span>
      <span style="margin-left:auto">${res}</span></div>
      <div class="note" style="margin:2px 0 0">${when(t.opened_at)}${t.closed_at ? " → " + when(t.closed_at) : ""} · held ${dur(t.held_minutes)}</div>
      <div class="levels">${levelsLine(t)}</div>
      ${t.reasoning ? `<div class="why">${esc(t.reasoning)}</div>` : ""}
      ${t.status === "closed" && t.close_note ? `<div class="why"><span class="tag">exit note</span> ${esc(t.close_note)}</div>` : ""}</div>`;
  }).join("") + "</div>";
}

function drillNumbers(s) {
  const r = (label, value) => `<tr><td>${label}</td><td>${value}</td></tr>`;
  const R = v => v == null ? "–" : signed(v) + "R";
  return `<table><tbody>
    ${r("Closed trades", fmt(s.trades, 0) + (s.trades ? ` · ${fmt(s.wins, 0)} won · ${fmt(s.losses, 0)} lost` : ""))}
    ${r("Win rate", s.win_rate_pct == null ? "–" : fmt(s.win_rate_pct, 0) + "%")}
    ${r("Profit factor", s.profit_factor == null ? "–" : fmt(s.profit_factor))}
    ${r("Average win / loss", signed(s.avg_win) + " / " + signed(s.avg_loss))}
    ${r("Best / worst trade", signed(s.best) + " / " + signed(s.worst))}
    ${r("Fees paid", money(s.fees_paid))}
    ${r("Expectancy", s.trades_in_r ? R(s.expectancy_r) + ` over ${fmt(s.trades_in_r, 0)} trade${s.trades_in_r === 1 ? "" : "s"} with a first stop` : "– (no trade with a first stop)")}
    ${r("Average win / loss in R", R(s.avg_win_r) + " / " + R(s.avg_loss_r))}
    ${r("Best / worst in R", R(s.best_r) + " / " + R(s.worst_r))}
    ${r("Longest losing streak", fmt(s.longest_losing_streak ?? 0, 0) + " trades")}
    ${r("Average time in a trade", s.avg_hold_hours == null ? "–" : fmt(s.avg_hold_hours, 1) + " h")}
  </tbody></table><div class="note">Measured from the closed trades in its wallet; P&amp;L is net of fees and funding.</div>`;
}

// Closed-trade P&L grouped by coin or by side, best first.
function pnlGroups(groups, key, label) {
  if (!groups || !groups.length) return '<div class="empty">No closed trades yet.</div>';
  const name = g => key === "side" ? esc(String(g.side).toUpperCase()) : esc(g[key]);
  return `<div class="scroll" data-scroll="drill-by-${key}"><table><thead><tr><th>${label}</th><th>Trades</th><th>Won</th><th>P&amp;L</th><th>Fees</th></tr></thead><tbody>` +
    groups.map(g => `<tr><td>${name(g)}</td><td>${fmt(g.trades, 0)}</td><td>${fmt(g.win_rate_pct, 0)}%</td>` +
      `<td class="${cls(g.pnl)}">${signed(g.pnl)}</td><td>${fmt(g.fees)}</td></tr>`).join("") + "</tbody></table></div>";
}

function drillJournal(notes) {
  if (!notes || !notes.length) return '<div class="empty">Nothing written yet.</div>';
  return '<div class="feed" data-scroll="drill-journal">' + notes.map(n =>
    `<div class="note"><span class="tag">${esc(n.kind)}${n.symbol ? " " + esc(n.symbol) : ""}</span> ${when(n.at)}<div class="why">${esc(n.text)}</div></div>`).join("") + "</div>";
}

function drillRuns(runs) {
  if (!runs || !runs.length) return '<div class="empty">Not run yet.</div>';
  return '<div class="feed" data-scroll="drill-runs">' + runs.map(r => r.skipped
    ? `<div class="note">${when(r.started_at)} · <span class="warn">skipped: ${esc(r.skipped)}${r.skip_count > 1 ? " (" + fmt(r.skip_count, 0) + " turns)" : ""}</span></div>`
    : `<div class="note">${when(r.started_at)} · ${r.seconds ?? "…"}s · ${r.tool_calls ?? 0} tools · ${fmt(r.tokens, 0)} tokens${r.cost_usd != null ? " · $" + fmt(r.cost_usd, 3) : ""}${r.answered_by ? " · answered by " + esc(r.answered_by) : ""}
      ${r.error ? `<div class="down">error: ${esc(r.error)}</div>` : ""}${r.summary ? `<div class="why">${esc(r.summary)}</div>` : ""}</div>`).join("") + "</div>";
}

function drill(d) {
  const dr = d.drill, name = dr.agent;
  const r = d.leaderboard.find(x => x.agent === name) || {};
  const color = COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const card = (label, value) => `<div class="panel card w3"><div class="label">${label}</div><div class="value">${value}</div></div>`;
  const ai = !dr.rule_bot && r.runs;
  return `<div class="panel w12"><a class="back" href="${esc(agentHref(null))}" data-agent="">← All agents</a>
      <div class="top" style="display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-top:6px">
        <span class="swatch" style="background:${color}"></span><b style="font-size:17px">${esc(name)}</b>
        <span class="tag">${esc(dr.model || "")}</span>${statusTag(r)}${dr.retired ? ' <span class="tag warn">retired</span>' : ""}
        <span class="note" style="margin:0">${dr.runs_every_minutes ? "runs every " + num(dr.runs_every_minutes) + " min · " : ""}joined ${when(dr.joined_at)}</span></div>
      ${dr.strategy ? `<div class="why">${esc(dr.strategy)}</div>` : ""}</div>
    ${card(ai ? "Return after AI cost" : "Return", `<span class="${cls(ai ? r.return_after_ai_cost_pct : r.return_pct)}">${pct(ai ? r.return_after_ai_cost_pct : r.return_pct)}</span>`)}
    ${card("vs holding BTC since it joined", `<span class="${cls(r.vs_buy_and_hold_pct)}">${pct(r.vs_buy_and_hold_pct)}</span>`)}
    ${card("Max drawdown", dd(r.max_drawdown_pct))}
    ${card(dr.rule_bot ? "AI cost" : "AI cost (estimated)", dr.rule_bot ? "free" : r.runs ? money(r.ai_cost_usd) : "–")}
    <div class="panel w12"><h2>Equity by hour ${exportLink("equity")}</h2>${agentChart(d, name)}</div>
    <div class="panel w12"><h2>Drawdown from peak</h2>${agentDdChart(d, name)}</div>
    <div class="panel w6"><h2>Numbers</h2>${drillNumbers(dr.stats)}</div>
    <div class="panel w6"><h2>Trade results</h2>${dr.results && dr.results.trades ? `<span class="tag">${dr.results.unit === "R" ? "in R" : "in % of size"}</span>` + histo(dr.results, true) + `<div class="note">${resultLine(dr.results)}</div>` + RESULTS_NOTE : '<div class="empty">No closed trades yet.</div>'}</div>
    <div class="panel w6"><h2>P&amp;L by coin</h2>${pnlGroups(dr.pnl_by_symbol, "symbol", "Coin")}</div>
    <div class="panel w6"><h2>Long vs short</h2>${pnlGroups(dr.pnl_by_side, "side", "Side")}<div class="note">Closed trades, net of fees and funding.</div></div>
    ${dr.rule_bot ? "" : `<div class="panel w12"><h2>Head to head, after AI cost</h2>${headToHead(d, name)}</div>`}
    <div class="panel w12"><h2>Trades ${exportLink("trades")}</h2>${drillTrades(dr)}</div>
    <div class="panel w6"><h2>Journal</h2>${drillJournal(dr.journal)}</div>
    <div class="panel w6"><h2>Last runs ${exportLink("runs")}</h2>${drillRuns(dr.runs)}</div>`;
}

function pausedNote(p) {
  if (!p) return "";
  if (p.arena) return ' · <span class="warn">this arena is paused: no agent runs, rule bots included</span>';
  return p.all ? ' · <span class="warn">all Claude agents are paused; rule bots still run</span>' : "";
}

// The header line: when the newest value was recorded and when the page
// last asked. Cheap, so it is redrawn even when nothing else changed.
function stamp(d) {
  const f = d.freshness || {};
  document.getElementById("asof").textContent = "Newest value " +
    (f.newest_value_at ? when(f.newest_value_at) + " (" + ago(d.as_of, f.newest_value_at) + " ago)" : "none yet") +
    " · checked " + when(d.as_of) + " · refreshes every minute";
}

let arenasShown = null;
function picker(d) {
  const pick = document.getElementById("pick");
  const key = JSON.stringify(d.arenas);
  // Rebuilt only when the list changes, and never under the user's hand.
  if (key !== arenasShown && document.activeElement !== pick) {
    pick.innerHTML = d.arenas.map(a => `<option value="${esc(a.name)}">${esc(a.title || a.name)}</option>`).join("");
    arenasShown = key;
  }
  if (d.arena) pick.value = d.arena.name;
}

function render(d) {
  picker(d);
  if (!d.arena) {
    document.getElementById("main").innerHTML = '<div class="panel w12 empty">No arena yet. Ask Claude to create one with arena_create.</div>';
    return;
  }
  chosen = d.arena.name;
  document.getElementById("title").innerHTML = esc(d.arena.title || d.arena.name) + `<small>${esc(d.arena.currency)} ${fmt(d.starting_balance, 0)} each</small>`;
  const st = document.getElementById("state"); st.textContent = d.arena.state; st.className = "state " + esc(d.arena.state);
  const f = d.freshness || {};
  const stale = document.getElementById("stale");
  stale.hidden = !f.stale; stale.title = (f.reasons || []).join("; ");
  stamp(d);
  // The leader is whoever is ranked first; nobody until someone is ranked.
  const lead = d.leaderboard.find(r => r.rank === 1), bh = (d.benchmarks || {}).buy_and_hold || {};
  const end = d.arena.ends_at ? new Date(d.arena.ends_at) : null;
  const left = end ? Math.max(0, (end - new Date(d.as_of)) / 3.6e6) : null;
  const R = d.arena.rules || {};
  const freshNote = f.stale
    ? `<div class="panel w12 alert"><b>Data stale:</b> ${esc((f.reasons || []).join("; "))}. The numbers below are the last ones recorded.</div>`
    : (f.lagging || []).length
    ? `<div class="panel w12 note warn" style="margin:0">No new value for over ${ago((f.stale_after_minutes || 15) * 60000, 0)}: ${esc(f.lagging.join(", "))}. Their numbers below are the last ones recorded.</div>`
    : "";
  const spend = d.runner && d.runner.on
    ? "Claude agents on · AI spend today " + money(d.runner.spent_today_usd) +
      (d.runner.daily_cap_usd != null ? " of " + money(d.runner.daily_cap_usd) : "") + " (estimated from tokens)" +
      (d.runner.exhausted ? ' · <span class="down">daily budget reached: runs paused until 00:00 UTC</span>' : "")
    : d.runner ? `Claude agents are off (${esc(d.runner.reason)}); rule bots still run` : "";
  MARKS = [];
  if (agentView && d.drill) {
    document.getElementById("main").innerHTML = freshNote + drill(d);
    return;
  }
  const missing = d.drill_missing
    ? `<div class="panel w12 note warn" style="margin:0">No agent named ${esc(d.drill_missing)} in this arena; showing every agent.</div>` : "";
  document.getElementById("main").innerHTML = freshNote + missing + `
    <div class="panel card w3"><div class="label">Leader</div><div class="value">${lead ? esc(lead.agent) + ` <span class="${cls(lead.return_pct)}" style="font-size:16px">${pct(lead.return_pct)}</span>` : "–"}</div></div>
    <div class="panel card w3"><div class="label">BTC buy &amp; hold</div><div class="value ${cls(bh.return_pct)}">${pct(bh.return_pct)}</div></div>
    <div class="panel card w3"><div class="label">${d.arena.state === "upcoming" ? "Starts" : "Time left"}</div><div class="value">${d.arena.state === "upcoming" ? when(d.arena.starts_at) : left == null ? "no end" : left > 48 ? fmt(left / 24, 1) + " days" : fmt(left, 1) + " h"}</div></div>
    <div class="panel card w3"><div class="label">Rules</div><div class="note" style="margin-top:6px">stop required: ${R.require_stop ? "yes" : "no"} · risk ≤ ${num(R.max_risk_pct)}% · size ≤ ${num(R.max_position_pct)}% · ≤ ${num(R.max_open)} open · day loss stop ${num(R.max_daily_loss_pct)}%${R.max_total_drawdown_pct != null ? ` · total loss stop ${num(R.max_total_drawdown_pct)}%` : ""} · lev ≤ ${lev(d.arena.max_leverage)} · fee ${num(d.arena.fee_pct_per_side)}%</div></div>
    <div class="panel w12 note" style="margin:0">${spend}${pausedNote(d.paused)}</div>
    <div class="panel w12"><h2>Equity by hour ${exportLink("equity")}</h2>${chart(d)}</div>
    <div class="panel w12"><h2>Drawdown from peak</h2>${ddChart(d)}</div>
    <div class="panel w12"><h2>Leaderboard</h2>${board(d)}</div>
    <div class="panel w12"><h2>Head to head, after AI cost</h2>${headToHead(d)}</div>
    <div class="panel w12"><h2>Open positions</h2>${openPositions(d)}</div>
    <div class="panel w12"><h2>Trade results</h2>${resultsPanel(d)}</div>
    <div class="panel w6"><h2>P&amp;L by day</h2>${pnlTable(d.daily_pnl, "Day (UTC)", dayLabel, "day")}</div>
    <div class="panel w6"><h2>P&amp;L by hour, last 24</h2>${pnlTable(d.hourly_pnl, "Hour (" + zoneLabel() + ")", hourLabel, "hour")}</div>
    <div class="panel w8"><h2>Trades ${exportLink("trades")}</h2>${trades(d)}</div>
    <div class="panel w4"><h2>Agents ${exportLink("runs")}</h2><div class="feed" data-scroll="agents">${agents(d)}</div></div>`;
}

// What redrawing would otherwise throw away: which journals are open, how
// far each scrolling box and the page are scrolled.
function saveView() {
  const open = new Set([...document.querySelectorAll("details[data-key]")].filter(e => e.open).map(e => e.dataset.key));
  const scroll = {};
  for (const e of document.querySelectorAll("[data-scroll]")) scroll[e.dataset.scroll] = [e.scrollTop, e.scrollLeft];
  return {open, scroll, y: window.scrollY};
}

function restoreView(v) {
  for (const e of document.querySelectorAll("details[data-key]")) if (v.open.has(e.dataset.key)) e.open = true;
  for (const e of document.querySelectorAll("[data-scroll]")) {
    const at = v.scroll[e.dataset.scroll];
    if (at) { e.scrollTop = at[0]; e.scrollLeft = at[1]; }
  }
  window.scrollTo(0, v.y);
}

// The page's own address carries the arena, how many trades to show and the
// agent whose view is open, so a reload or a bookmark comes back to it.
function query() {
  const q = new URLSearchParams();
  if (chosen) q.set("a", chosen);
  if (tradesWanted !== TRADES_DEFAULT) q.set("trades", tradesWanted);
  if (agentView) q.set("agent", agentView);
  if (agentView && drillWanted !== DRILL_DEFAULT) q.set("agent_trades", drillWanted);
  const s = q.toString();
  return s ? "?" + s : "";
}

let shownKey = null, drawn = false, failingSince = null, lastData = null, shownView = null;
// Which view a drawing is of: scroll positions are kept only within one.
const viewOf = d => (d.arena ? d.arena.name : "") + "|" + (agentView && d.drill ? d.drill.agent : "");

// Everything but as_of (the server's clock, new on every request): when
// that is all that changed, the page keeps what is on screen.
function dataKey(d) {
  const {as_of, ...rest} = d;
  return JSON.stringify(rest);
}

function failed(why) {
  failingSince = failingSince || new Date();
  const retry = '<button type="button" data-retry>Retry now</button>';
  if (!drawn) {
    shownKey = null;  // the panel replaced the page: the next good load draws it
    document.getElementById("main").innerHTML = `<div class="panel w12 alert"><b>The dashboard could not load:</b> ${esc(why)}.
      <div class="note">It tries again every minute. ${retry}</div></div>`;
    return;
  }
  const banner = document.getElementById("banner");
  banner.hidden = false;
  banner.innerHTML = `<b>Not refreshing:</b> ${esc(why)}, since ${esc(clock(failingSince))}. The numbers below are the last ones loaded. ${retry}`;
}

// Only the newest request may draw the page: a slow answer for the arena
// the visitor just left must not bring it back. A new request cancels the
// one in flight; a request that takes too long is cancelled too.
const LOAD_TIMEOUT_MS = 20000;
let loads = 0, inFlight = null, moreButton = null;

async function load() {
  if (inFlight) inFlight.abort();
  const mine = ++loads, ctl = new AbortController();
  inFlight = ctl;
  let late = false;
  const giveUp = setTimeout(() => { late = true; ctl.abort(); }, LOAD_TIMEOUT_MS);
  let d;
  try {
    const r = await fetch(DATA_URL + query(), {cache: "no-store", signal: ctl.signal});
    if (!r.ok) throw new Error("the server answered " + r.status);
    d = await r.json();
  } catch (e) {
    if (mine !== loads) return;  // a newer request owns the page
    return failed(late ? "the server did not answer within " + LOAD_TIMEOUT_MS / 1000 + " s"
                       : "could not get the data (" + e.message + ")");
  } finally {
    clearTimeout(giveUp);
    if (inFlight === ctl) inFlight = null;
    if (mine === loads) freeMoreButton();
  }
  if (mine !== loads) return;
  try {
    const key = dataKey(d);
    if (key !== shownKey) {
      const same = viewOf(d) === shownView;
      const view = drawn && same ? saveView() : null;
      render(d);
      if (view) restoreView(view);
      else if (drawn && !same) window.scrollTo(0, 0);
      shownKey = key; lastData = d; shownView = viewOf(d);
    } else {
      stamp(d);
    }
    drawn = true; failingSince = null;
    document.getElementById("banner").hidden = true;
  } catch (e) {
    shownKey = null;
    failed("could not draw the page (" + e.message + ")");
  }
}

// A "Show more" left on "Loading…" when its answer drew nothing new (or
// failed) is made clickable again; a redraw replaces it anyway.
function freeMoreButton() {
  if (moreButton) { moreButton.disabled = false; moreButton.textContent = moreButton.dataset.label || "Show more"; }
  moreButton = null;
}

// The minute refresh waits for a request still running rather than
// cancelling it, so a slow server is not asked again and again.
function refresh() { if (!inFlight) load(); }

let timer = null;
// No refresh while the tab is hidden; one at once when it shows again.
function schedule() {
  clearInterval(timer);
  timer = document.hidden ? null : setInterval(refresh, 60000);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); schedule(); });
const tzPick = document.getElementById("tz");
tzPick.value = TZ;
tzPick.addEventListener("change", e => {
  TZ = e.target.value === "local" ? "local" : "utc";
  try { localStorage.setItem("arena-tz", TZ); } catch (err) { /* private mode */ }
  if (lastData) { const view = saveView(); render(lastData); restoreView(view); }
});
document.getElementById("pick").addEventListener("change", e => {
  chosen = e.target.value; tradesWanted = TRADES_DEFAULT; agentView = null; drillWanted = DRILL_DEFAULT;
  history.replaceState(null, "", location.pathname + query()); load();
});
// Opening an agent's view (or going back) is a step in the browser's
// history, so Back returns to where the visitor was.
function openAgent(name) {
  agentView = name || null; markPicked = null; drillWanted = DRILL_DEFAULT;
  if (history.pushState) history.pushState(null, "", location.pathname + query());
  else history.replaceState(null, "", location.pathname + query());
  load();
}
if (window.addEventListener) window.addEventListener("popstate", () => {
  const q = new URLSearchParams(location.search);
  agentView = q.get("agent") || null;
  drillWanted = Math.min(TRADES_MAX, Math.max(1, parseInt(q.get("agent_trades"), 10) || DRILL_DEFAULT));
  if (q.get("a")) chosen = q.get("a");
  load();
});
document.addEventListener("mouseover", e => {
  const mk = e.target && e.target.closest ? e.target.closest("[data-mk]") : null;
  if (mk) showMark(Number(mk.dataset.mk));
});
document.addEventListener("click", e => {
  if (e.target.closest("[data-retry]")) { load(); return; }
  const mk = e.target.closest("[data-mk]");
  if (mk) { showMark(Number(mk.dataset.mk)); return; }
  const who = e.target.closest("[data-agent]");
  if (who) {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button === 1) return;  // a new tab: the browser's
    if (e.preventDefault) e.preventDefault();
    openAgent(who.dataset.agent);
    return;
  }
  const drillMore = e.target.closest("[data-drill-more]");
  const more = drillMore || e.target.closest("[data-more]");
  if (!more) return;
  if (drillMore) drillWanted = Math.min(TRADES_MAX, Number(drillMore.dataset.drillMore) || DRILL_DEFAULT);
  else tradesWanted = Math.min(TRADES_MAX, tradesWanted + Number(more.dataset.more));
  more.dataset.label = more.textContent;
  more.disabled = true; more.textContent = "Loading…"; moreButton = more;
  history.replaceState(null, "", location.pathname + query()); load();
});
load(); schedule();
</script>
</body>
</html>
"""

"""
The arena dashboard — one web page to watch the war.

Served by the MCP server itself at ``/arena/<key>`` (the page) and
``/arena/<key>/data`` (its numbers as JSON). The key is random and only the
owner's tools reveal it; on a hosted server the page also sits behind the
same secret path as the connector. Read-only: nothing on it trades.

The page shows, refreshed every minute while the tab is open:
  * whether the data is still coming in: the newest recorded value, and a
    red "data stale" badge when the recorder or the values have stopped;
  * every agent's equity hour by hour on one chart, with BTC buy-and-hold
    dashed and the starting balance as a line, and under it each line's
    drawdown from its own peak;
  * the leaderboard, with both benchmarks as rows so "did anyone beat
    simply holding BTC?" is answered at a glance;
  * open positions marked at live prices: unrealised P&L, room to the stop
    and the target, time in the trade (unpriced ones listed, not hidden);
  * P&L per agent per day (UTC), and per hour for the last 24 hours;
  * the trades with the agent's reasoning, newest first, with how many
    there are and a way to load more;
  * each agent's last runs (when, how long, tokens, what it said).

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


def data(arena_name: Optional[str] = None, trades: Any = None) -> Dict[str, Any]:
    """Everything the page draws for one arena (the newest if not named).
    ``trades`` is how many trades to send, newest first."""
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
    bench_name = f"{str(chosen.get('benchmark') or 'BTC').replace('USDT', '')} buy & hold"
    last_at[bench_name] = max((r["at_ms"] for r in bench), default=None)
    since[bench_name] = chosen["starts_ms"]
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
const TRADES_DEFAULT = 100, TRADES_MAX = 5000;
let tradesWanted = Math.min(TRADES_MAX, Math.max(1, parseInt(PARAMS.get("trades"), 10) || TRADES_DEFAULT));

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
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(o.label)}">${g}</svg>`;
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
  const svg = lineChart({lines, dashed: d.benchmark_series, x, baseline: d.starting_balance,
                         yFmt: v => fmt(v, 0), height: 320, stroke: 2.2, label: "Equity by hour"});
  const legend = lines.map(l => swatch(l.color, esc(l.name))).join("") +
    '<span class="key" style="color:#8a94a7">– – BTC buy &amp; hold</span><span class="key" style="color:#8a94a7">··· start</span>' +
    `<span class="key" style="color:#8a94a7">times in ${zoneLabel()}</span>`;
  return svg + `<div class="note">${legend}</div>` + thinNote(d);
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

function board(d) {
  const color = name => COLORS[Object.keys(d.series).indexOf(name) % COLORS.length];
  const rows = d.leaderboard.map(r => `<tr>
    <td class="agent">${place(r)} <span class="swatch" style="background:${color(r.agent)}"></span><b>${esc(r.agent)}</b>${statusTag(r)}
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
  return d.agents.map(a => `<div class="trade"><div class="top"><b>${esc(a.name)}</b>
    <span class="tag">${esc(a.model || "")}</span><span class="note" style="margin:0">every ${a.runs_every_minutes} min</span></div>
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
  document.getElementById("main").innerHTML = freshNote + `
    <div class="panel card w3"><div class="label">Leader</div><div class="value">${lead ? esc(lead.agent) + ` <span class="${cls(lead.return_pct)}" style="font-size:16px">${pct(lead.return_pct)}</span>` : "–"}</div></div>
    <div class="panel card w3"><div class="label">BTC buy &amp; hold</div><div class="value ${cls(bh.return_pct)}">${pct(bh.return_pct)}</div></div>
    <div class="panel card w3"><div class="label">${d.arena.state === "upcoming" ? "Starts" : "Time left"}</div><div class="value">${d.arena.state === "upcoming" ? when(d.arena.starts_at) : left == null ? "no end" : left > 48 ? fmt(left / 24, 1) + " days" : fmt(left, 1) + " h"}</div></div>
    <div class="panel card w3"><div class="label">Rules</div><div class="note" style="margin-top:6px">stop required: ${R.require_stop ? "yes" : "no"} · risk ≤ ${num(R.max_risk_pct)}% · size ≤ ${num(R.max_position_pct)}% · ≤ ${num(R.max_open)} open · day loss stop ${num(R.max_daily_loss_pct)}%${R.max_total_drawdown_pct != null ? ` · total loss stop ${num(R.max_total_drawdown_pct)}%` : ""} · lev ≤ ${lev(d.arena.max_leverage)} · fee ${num(d.arena.fee_pct_per_side)}%</div></div>
    <div class="panel w12 note" style="margin:0">${spend}${pausedNote(d.paused)}</div>
    <div class="panel w12"><h2>Equity by hour</h2>${chart(d)}</div>
    <div class="panel w12"><h2>Drawdown from peak</h2>${ddChart(d)}</div>
    <div class="panel w12"><h2>Leaderboard</h2>${board(d)}</div>
    <div class="panel w12"><h2>Open positions</h2>${openPositions(d)}</div>
    <div class="panel w6"><h2>P&amp;L by day</h2>${pnlTable(d.daily_pnl, "Day (UTC)", dayLabel, "day")}</div>
    <div class="panel w6"><h2>P&amp;L by hour, last 24</h2>${pnlTable(d.hourly_pnl, "Hour (" + zoneLabel() + ")", hourLabel, "hour")}</div>
    <div class="panel w8"><h2>Trades</h2>${trades(d)}</div>
    <div class="panel w4"><h2>Agents</h2><div class="feed" data-scroll="agents">${agents(d)}</div></div>`;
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

// The page's own address carries the arena and how many trades to show,
// so a reload or a bookmark comes back to the same view.
function query() {
  const q = new URLSearchParams();
  if (chosen) q.set("a", chosen);
  if (tradesWanted !== TRADES_DEFAULT) q.set("trades", tradesWanted);
  const s = q.toString();
  return s ? "?" + s : "";
}

let shownKey = null, drawn = false, failingSince = null, lastData = null;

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
      const view = drawn ? saveView() : null;
      render(d);
      if (view) restoreView(view);
      shownKey = key; lastData = d;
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
  chosen = e.target.value; tradesWanted = TRADES_DEFAULT;
  history.replaceState(null, "", location.pathname + query()); load();
});
document.addEventListener("click", e => {
  if (e.target.closest("[data-retry]")) { load(); return; }
  const more = e.target.closest("[data-more]");
  if (!more) return;
  tradesWanted = Math.min(TRADES_MAX, tradesWanted + Number(more.dataset.more));
  more.dataset.label = more.textContent;
  more.disabled = true; more.textContent = "Loading…"; moreButton = more;
  history.replaceState(null, "", location.pathname + query()); load();
});
load(); schedule();
</script>
</body>
</html>
"""

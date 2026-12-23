"""
Rule bots: arena agents that follow a fixed rule instead of a model.

They cost nothing to run and need no API key, so they can compete from day
one, and they answer the question that matters before paying for Claude
agents: does an agent beat a simple rule, after its API bill? A rule bot is
an agent whose model is ``rule:<name>``. It trades the arena's benchmark coin,
long only (so it is comparable to holding it), risks 1% of equity per trade,
and goes through the same tools, rules and wallet as any agent.

Each decision function reads closed candles only and returns what to do;
``run`` does it. Decisions are pure so they can be tested without a market.
The scheduler runs each bot just after its timeframe's UTC candle close.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from tradingview_mcp.core.services.indicators_calc import (
    calc_atr,
    calc_donchian,
    calc_ema,
    calc_rsi,
)

RISK_PCT = 1.0


def _last(xs: List[Optional[float]], back: int = 1) -> Optional[float]:
    return xs[-back] if len(xs) >= back else None


def ema_trend(candles: List[Dict[str, float]], in_trade: bool) -> Dict[str, Any]:
    """4h: long while EMA 20 is above EMA 50 and price holds above EMA 50;
    out when price closes under EMA 50. Stop 2 ATR, trailed."""
    closes = [c["close"] for c in candles]
    e20, e50 = calc_ema(closes, 20), calc_ema(closes, 50)
    atr = calc_atr([c["high"] for c in candles], [c["low"] for c in candles], closes, 14)
    close, f, s, a = closes[-1], _last(e20), _last(e50), _last(atr)
    if None in (f, s, a):
        return {"action": "hold", "reason": "not enough bars"}
    stop = close - 2 * a
    if in_trade:
        if close < s:
            return {"action": "exit", "reason": f"closed {close:g} under EMA 50 {s:.2f}"}
        return {"action": "trail", "stop": stop, "reason": "trend intact; trail stop to 2 ATR"}
    if f > s and close > s:
        return {"action": "long", "stop": stop,
                "reason": f"EMA 20 {f:.2f} above EMA 50 {s:.2f}, close above both"}
    return {"action": "hold", "reason": "no uptrend (EMA 20 under EMA 50 or price under EMA 50)"}


def rsi_dip(candles: List[Dict[str, float]], in_trade: bool) -> Dict[str, Any]:
    """1h: buy RSI 14 under 30, sell when it recovers above 55. Stop 2.5 ATR."""
    closes = [c["close"] for c in candles]
    rsi = calc_rsi(closes, 14)
    atr = calc_atr([c["high"] for c in candles], [c["low"] for c in candles], closes, 14)
    r, a, close = _last(rsi), _last(atr), closes[-1]
    if r is None or a is None:
        return {"action": "hold", "reason": "not enough bars"}
    if in_trade:
        if r > 55:
            return {"action": "exit", "reason": f"RSI recovered to {r:.1f}"}
        return {"action": "hold", "reason": f"RSI {r:.1f}, waiting for 55"}
    if r < 30:
        return {"action": "long", "stop": close - 2.5 * a, "reason": f"RSI {r:.1f} under 30"}
    return {"action": "hold", "reason": f"RSI {r:.1f}, no dip"}


def breakout(candles: List[Dict[str, float]], in_trade: bool) -> Dict[str, Any]:
    """4h: long on a close above the prior 20-bar high; out on a close below
    the prior 10-bar low, which is also the stop."""
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    close = candles[-1]["close"]
    if len(candles) < 22:
        return {"action": "hold", "reason": "not enough bars"}
    upper = calc_donchian(highs[:-1], lows[:-1], 20)["upper"][-1]
    lower10 = calc_donchian(highs[:-1], lows[:-1], 10)["lower"][-1]
    if in_trade:
        if close < lower10:
            return {"action": "exit", "reason": f"closed under the 10-bar low {lower10:g}"}
        return {"action": "trail", "stop": lower10, "reason": "trail stop to the 10-bar low"}
    if close > upper and lower10 < close:
        return {"action": "long", "stop": lower10,
                "reason": f"closed {close:g} above the 20-bar high {upper:g}"}
    return {"action": "hold", "reason": f"no breakout (20-bar high {upper:g})"}


BOTS: Dict[str, Dict[str, Any]] = {
    "rule:ema-trend": {"timeframe": "4h", "every_minutes": 240, "decide": ema_trend,
                       "strategy": "Rule bot. " + (ema_trend.__doc__ or "").strip()},
    "rule:rsi-dip": {"timeframe": "1h", "every_minutes": 60, "decide": rsi_dip,
                     "strategy": "Rule bot. " + (rsi_dip.__doc__ or "").strip()},
    "rule:breakout": {"timeframe": "4h", "every_minutes": 240, "decide": breakout,
                      "strategy": "Rule bot. " + (breakout.__doc__ or "").strip()},
}


def _live(symbol: str) -> float:
    from tradingview_mcp.core.services import paper_pricing as px

    return float(px.mark_price(symbol, "futures")[0])


def is_rule(model: Optional[str]) -> bool:
    return bool(model) and str(model).startswith("rule:")


def catalogue() -> List[Dict[str, Any]]:
    return [{"model": k, "runs_every_minutes": b["every_minutes"], "rule": b["strategy"]}
            for k, b in BOTS.items()]


def run(agent: Dict[str, Any], arena: Dict[str, Any],
        call_tool: Callable[[str, Dict[str, Any]], Any],
        candles_for: Optional[Callable[[str, str], List[Dict[str, float]]]] = None) -> Dict[str, Any]:
    """One decision, in the agent's space (the caller sets it). Returns
    ``{"summary", "tool_calls", "error"}``."""
    import json

    from tradingview_mcp.core.services import decision_service, paper_store

    bot = BOTS.get(agent.get("model") or "")
    if bot is None:
        return {"summary": None, "tool_calls": 0, "error": f"unknown rule bot {agent.get('model')!r}"}
    symbol = arena.get("benchmark") or "BTCUSDT"
    if candles_for is None:
        from tradingview_mcp.core.services import binance_service as bn

        def candles_for(sym: str, tf: str) -> List[Dict[str, float]]:
            return bn.fetch_candles(sym, tf, 300)[0]
    try:
        candles = candles_for(symbol, bot["timeframe"])[:-1]  # closed bars only
    except Exception as exc:  # noqa: BLE001 - a feed outage is the run's error
        return {"summary": None, "tool_calls": 0,
                "error": f"no {bot['timeframe']} candles for {symbol}: "
                         f"{type(exc).__name__}: {str(exc)[:200]}"}
    if len(candles) < 60:
        return {"summary": None, "tool_calls": 0, "error": f"only {len(candles)} closed bars"}

    paper_store.select_wallet(None)
    mine = [p for p in paper_store.list_positions(paper_store.OPEN) if p["symbol"] == symbol]
    pos = mine[0] if mine else None
    d = bot["decide"](candles, pos is not None)
    calls = 0

    def call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal calls
        calls += 1
        text, is_error = call_tool(name, args)
        try:
            out = json.loads(text)
        except (TypeError, ValueError):
            out = {"text": text}
        if is_error or (isinstance(out, dict) and out.get("error")):
            raise RuntimeError(f"{name} refused: {str(text)[:300]}")
        return out

    try:
        if d["action"] == "long" and pos is None:
            # The decision is made on the last close; the fill is at the live
            # price. Keep the stop's distance, measured from the live price.
            live = _live(symbol)
            d["stop"] = live - (candles[-1]["close"] - d["stop"])
            if d["stop"] <= 0:
                raise RuntimeError("stop distance larger than the price")
            sized = decision_service.position_size(symbol, live, d["stop"], RISK_PCT)
            if sized.get("error"):
                raise RuntimeError(f"sizing failed: {sized['error'].get('message')}")
            call("paper_trade_open", {"symbol": symbol, "side": "long",
                                      "notional": sized["notional"],
                                      "stop_loss": round(d["stop"], 8), "note": d["reason"]})
            summary = f"Opened long {symbol}: {d['reason']}; stop {d['stop']:.2f}."
        elif d["action"] == "exit" and pos is not None:
            call("paper_trade_close", {"position_id": pos["id"], "note": d["reason"]})
            summary = f"Closed {symbol}: {d['reason']}."
        elif d["action"] == "trail" and pos is not None and d.get("stop") \
                and d["stop"] > (pos.get("stop_loss") or 0) and d["stop"] < _live(symbol) * 0.998:
            call("paper_trade_modify", {"position_id": pos["id"], "stop_loss": round(d["stop"], 8),
                                        "note": d["reason"]})
            summary = f"Raised the stop on {symbol} to {d['stop']:.2f}."
        else:
            summary = f"No trade: {d['reason']}."
        return {"summary": summary, "tool_calls": calls, "error": None}
    except Exception as exc:  # noqa: BLE001 - recorded on the run
        return {"summary": None, "tool_calls": calls, "error": str(exc)[:400]}


# ── Backtest ──────────────────────────────────────────────────────────────────

_WINDOW = 300  # the live bot sees 300 bars; so does each backtest decision
_BARS_PER_DAY = {"1h": 24, "4h": 6}


def simulate(name: str, candles: List[Dict[str, float]], starting: float = 10_000.0,
             fee_pct: float = 0.05, risk_pct: float = RISK_PCT,
             max_position_pct: float = 50.0, warmup: int = 210) -> Dict[str, Any]:
    """Replay a rule bot bar by bar. Decide on bar i's close, fill at bar
    i+1's open; a stop fills at the stop, or at the open if price gapped
    through it. Fees on both sides. No funding or slippage beyond the gap."""
    from tradingview_mcp.core.arena import stats

    bot = BOTS[name]
    cash = starting
    pos: Optional[Dict[str, float]] = None
    pending: Optional[Dict[str, Any]] = None
    curve: List[float] = []
    trades: List[Dict[str, Any]] = []
    in_market = 0
    fee = fee_pct / 100

    def close_at(price: float, i: int, why: str) -> None:
        nonlocal cash, pos
        value = pos["qty"] * price
        cash += value - value * fee
        pnl = (price - pos["entry"]) * pos["qty"] - pos["fees"] - value * fee
        trades.append({"entry_date": pos["date"], "exit_date": candles[i].get("date"),
                       "entry": pos["entry"], "exit": price, "pnl": pnl,
                       "r": pnl / pos["risk"] if pos["risk"] > 0 else 0.0, "why": why})
        pos = None

    for i in range(warmup, len(candles)):
        bar = candles[i]
        if pending is not None:  # act at this bar's open on last bar's decision
            if pending["action"] == "long" and pos is None:
                entry = bar["open"]
                stop = entry - pending["distance"]
                if 0 < stop < entry:
                    equity = cash
                    qty = equity * risk_pct / 100 / (entry - stop)
                    qty = min(qty, equity * max_position_pct / 100 / entry)
                    cost = qty * entry
                    cash -= cost + cost * fee
                    pos = {"qty": qty, "entry": entry, "stop": stop, "fees": cost * fee,
                           "risk": qty * (entry - stop), "date": bar.get("date")}
            elif pending["action"] == "exit" and pos is not None:
                close_at(bar["open"], i, pending["reason"])
            pending = None
        if pos is not None and bar["low"] <= pos["stop"]:
            close_at(min(bar["open"], pos["stop"]), i, "stop")
        if pos is not None:
            in_market += 1
        window = candles[max(0, i - _WINDOW + 1):i + 1]
        d = bot["decide"](window, pos is not None)
        if d["action"] == "long" and pos is None:
            pending = {"action": "long", "distance": bar["close"] - d["stop"]}
        elif d["action"] == "exit" and pos is not None:
            pending = {"action": "exit", "reason": d["reason"]}
        elif d["action"] == "trail" and pos is not None and d.get("stop") \
                and pos["stop"] < d["stop"] < bar["close"]:
            pos["stop"] = d["stop"]
        curve.append(cash + (pos["qty"] * bar["close"] if pos else 0.0))
    if pos is not None:
        close_at(candles[-1]["close"], len(candles) - 1, "end of test")
        curve[-1] = cash

    bars = len(candles) - warmup
    first, last = candles[warmup]["open"], candles[-1]["close"]
    ts = stats.trade_stats([{"realised_pnl": t["pnl"], "fees_paid": 0.0} for t in trades])
    rs = [t["r"] for t in trades]
    return {
        "bot": name,
        "from": candles[warmup].get("date"), "to": candles[-1].get("date"),
        "bars": bars,
        "return_pct": round((curve[-1] / starting - 1) * 100, 2) if curve else 0.0,
        "buy_and_hold_pct": round((last / first - 1) * 100, 2),
        "max_drawdown_pct": round(stats.max_drawdown_pct([starting, *curve]), 2),
        "trades": len(trades),
        "win_rate_pct": ts.get("win_rate_pct"),
        "profit_factor": ts.get("profit_factor"),
        "time_in_market_pct": round(in_market / bars * 100, 1) if bars else 0.0,
        **r_stats(rs),
        "r_multiples": [round(r, 3) for r in rs],
        "last_trades": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in t.items()}
                        for t in trades[-5:]],
    }


MIN_EDGE_TRADES = 30
BASKET = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
MAX_DAYS = 730
_MAX_BARS = {"1h": 9_000, "4h": 4_500}  # about 375 and 750 days


def r_stats(rs: List[float]) -> Dict[str, Any]:
    """Average trade in R (the loss if the stop is hit = -1R) and its
    t-statistic: how many standard errors the average sits from zero."""
    n = len(rs)
    if n == 0:
        return {"avg_r": None, "t_stat": None}
    mean = sum(rs) / n
    if n < 2:
        return {"avg_r": round(mean, 3), "t_stat": None}
    var = sum((r - mean) ** 2 for r in rs) / (n - 1)
    t = mean / (var ** 0.5 / n ** 0.5) if var > 0 else None
    return {"avg_r": round(mean, 3), "t_stat": round(t, 2) if t is not None else None}


def edge_read(n: int, avg_r: Optional[float], t: Optional[float]) -> str:
    if n < MIN_EDGE_TRADES:
        return (f"{n} trade(s): too few to tell an edge from luck "
                f"(needs {MIN_EDGE_TRADES}; test more coins or more days)")
    if t is None or avg_r is None:
        return "no spread in the results to measure"
    if t >= 2:
        return (f"average trade {avg_r:+.2f}R over {n} trades, t={t:.1f}: unlikely to be "
                "luck alone in this sample, though one period and these coins only")
    if t <= -2:
        return f"average trade {avg_r:+.2f}R over {n} trades, t={t:.1f}: loses reliably here"
    return (f"average trade {avg_r:+.2f}R over {n} trades, t={t:.1f}: "
            "no clear edge either way (|t| under 2)")


def _symbols(symbol: str) -> List[str]:
    from tradingview_mcp.core.services.paper_pricing import normalise_symbol

    raw = (symbol or "BTC").strip()
    if raw.lower() == "basket":
        return list(BASKET)
    out: List[str] = []
    for part in raw.replace(";", ",").split(","):
        if part.strip():
            sym = normalise_symbol(part.strip())
            if sym not in out:
                out.append(sym)
    return out[:10]


def _read(r: Dict[str, Any]) -> str:
    if r["buy_and_hold_pct"] < -10 and r["return_pct"] > r["buy_and_hold_pct"]:
        return ("beat holding mostly by being out of a falling market "
                f"({r['time_in_market_pct']}% of the time in); not proof of an edge")
    if r["return_pct"] > max(0.0, r["buy_and_hold_pct"]):
        return "made money and beat holding over this window"
    return "did not beat holding over this window"


def backtest(symbol: str = "BTCUSDT", days: int = 90, bot: Optional[str] = None) -> Dict[str, Any]:
    """Every rule bot (or one) over the last ``days`` on one coin, a comma
    list of coins, or ``basket``. Several coins add up to more trades, which
    is what it takes to separate an edge from luck."""
    from tradingview_mcp.core.errors import ErrorCode, make_error
    from tradingview_mcp.core.services import binance_service as bn

    syms = _symbols(symbol)
    if not syms:
        return make_error(ErrorCode.INVALID_PARAMETER, "Name a coin, a comma list, or 'basket'.")
    names = [bot] if bot else list(BOTS)
    for n in names:
        if n not in BOTS:
            return make_error(ErrorCode.INVALID_PARAMETER,
                              f"No rule bot {n!r}. Rule bots: {', '.join(BOTS)}.")
    days = max(7, min(int(days or 90), MAX_DAYS))
    per_coin: Dict[str, List[Dict[str, Any]]] = {}
    notes: List[str] = []
    for sym in syms:
        cache: Dict[str, List[Dict[str, float]]] = {}
        results = []
        for n in names:
            tf = BOTS[n]["timeframe"]
            if tf not in cache:
                want = min(days * _BARS_PER_DAY[tf] + 210, _MAX_BARS[tf])
                try:
                    cache[tf] = bn.fetch_history(sym, tf, want)[0][:-1]
                except Exception as exc:  # noqa: BLE001 - one coin failing is a note
                    notes.append(f"{sym}: no {tf} candles ({str(exc)[:120]})")
                    cache[tf] = []
            candles = cache[tf]
            if len(candles) < 260:
                if candles:
                    notes.append(f"{sym} {n}: not enough history")
                continue
            tested_days = (len(candles) - 210) / _BARS_PER_DAY[tf]
            if tested_days < days - 1:
                notes.append(f"{sym} {n}: {tested_days:.0f} days of {tf} bars tested")
            r = simulate(n, candles)
            r["read"] = _read(r)
            results.append(r)
        results.sort(key=lambda r: -r["return_pct"])
        per_coin[sym] = results

    out: Dict[str, Any] = {"days": days, "notes": notes or None}
    if len(syms) == 1:
        rows = per_coin[syms[0]]
        for r in rows:
            r["edge"] = edge_read(r["trades"], r["avg_r"], r["t_stat"])
            r.pop("r_multiples", None)
        out.update({"symbol": syms[0], "results": rows})
    else:
        summary = []
        for n in names:
            rows = [r for rs in per_coin.values() for r in rs if r["bot"] == n]
            if not rows:
                continue
            rs = [x for r in rows for x in r["r_multiples"]]
            st = r_stats(rs)
            k = len(rows)
            summary.append({
                "bot": n, "coins": k, "trades": len(rs),
                "win_rate_pct": round(sum(1 for x in rs if x > 0) / len(rs) * 100, 1) if rs else None,
                **st,
                "avg_return_pct": round(sum(r["return_pct"] for r in rows) / k, 2),
                "avg_buy_and_hold_pct": round(sum(r["buy_and_hold_pct"] for r in rows) / k, 2),
                "worst_drawdown_pct": max(r["max_drawdown_pct"] for r in rows),
                "beat_holding_on": sum(1 for r in rows if r["return_pct"] > r["buy_and_hold_pct"]),
                "edge": edge_read(len(rs), st["avg_r"], st["t_stat"]),
            })
        summary.sort(key=lambda x: -(x["avg_r"] if x["avg_r"] is not None else -99))
        compact = {sym: [{k2: r[k2] for k2 in ("bot", "return_pct", "buy_and_hold_pct",
                                                "max_drawdown_pct", "trades", "win_rate_pct",
                                                "avg_r", "time_in_market_pct")}
                         for r in rs] for sym, rs in per_coin.items()}
        out.update({"symbols": syms, "summary": summary, "per_coin": compact})
    out["assumptions"] = (
        "Long only, 1% risk per trade capped at 50% of equity, 0.05% fee per side, "
        "fills at the next bar's open, stops at the stop or the gap. No funding, no "
        "slippage beyond gaps. R: a trade that hits its stop is about -1R. The t-statistic "
        "treats trades as independent, which they are not quite. The past is one sample: "
        "a rule that won here can lose next month.")
    return out

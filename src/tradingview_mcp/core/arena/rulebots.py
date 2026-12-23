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
    candles = candles_for(symbol, bot["timeframe"])[:-1]  # closed bars only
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
            call("paper_trade_modify", {"position_id": pos["id"], "stop_loss": round(d["stop"], 8)})
            summary = f"Raised the stop on {symbol} to {d['stop']:.2f}."
        else:
            summary = f"No trade: {d['reason']}."
        return {"summary": summary, "tool_calls": calls, "error": None}
    except Exception as exc:  # noqa: BLE001 - recorded on the run
        return {"summary": None, "tool_calls": calls, "error": str(exc)[:400]}

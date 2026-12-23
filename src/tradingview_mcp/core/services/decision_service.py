"""
Decision tools: the order book, the market regime, and position sizing.

Three questions an agent should answer before every trade, each in one call:

  order_book       Who is waiting where? Depth on each side near the price,
                   the imbalance, the biggest walls and the spread.
  market_regime    What kind of market is this, per timeframe? Trending,
                   ranging or choppy, and how volatile against its own past.
                   A trend strategy in a range bleeds; a range strategy in a
                   trend gets run over. This comes first.
  position_size    How big, for this entry and this stop, so that being wrong
                   costs exactly the risk budget? Fits the arena's rules when
                   called from an agent's link, so the trade is not refused.

They describe; they do not advise. Public Binance data only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from tradingview_mcp.core.errors import ErrorCode, make_error
from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services.indicators_calc import calc_atr, calc_bollinger, calc_ema


def _symbol(symbol: str) -> str:
    from tradingview_mcp.core.services.paper_pricing import normalise_symbol

    return normalise_symbol(symbol)


def _r(x: Optional[float], digits: int = 2) -> Optional[float]:
    return None if x is None else round(x, digits)


# ── Order book ────────────────────────────────────────────────────────────────

_BANDS = (0.1, 0.25, 0.5, 1.0, 2.0)  # percent from mid


def order_book(symbol: str, market: str = "futures") -> dict:
    market = (market or "futures").lower()
    if market not in ("futures", "spot"):
        return make_error(ErrorCode.INVALID_PARAMETER, "market is futures or spot")
    sym = _symbol(symbol)
    def load(book_market: str):
        book = bn.get_depth(sym, book_market, 1000 if book_market == "futures" else 5000)
        b = [(float(p), float(q)) for p, q in book.get("bids", [])]
        a = [(float(p), float(q)) for p, q in book.get("asks", [])]
        if not b or not a:
            return None
        m = (b[0][0] + a[0][0]) / 2
        return b, a, m, min((m - b[-1][0]) / m * 100, (a[-1][0] - m) / m * 100)

    try:
        loaded = load(market)
    except bn.BinanceUnavailable as exc:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          f"order book for {sym} unavailable: {exc}", retryable=True)
    if not loaded:
        return make_error(ErrorCode.NO_DATA, f"empty order book for {sym} on {market}")
    depth_from = market
    if market == "futures" and loaded[3] < 1.0:
        # The futures book serves 1000 levels at most, which on a fine tick
        # covers a fraction of a percent. Spot serves 5000; the two books sit
        # within a few basis points of each other, so spot fills in depth.
        try:
            deeper = load("spot")
            if deeper and deeper[3] > loaded[3]:
                depth_from = "spot (deeper book; futures shown only to "\
                             f"{loaded[3]:.2f}%)"
                spot_loaded = deeper
            else:
                spot_loaded = None
        except bn.BinanceUnavailable:
            spot_loaded = None
    else:
        spot_loaded = None
    bids, asks, mid, _ = loaded
    best_bid, best_ask = bids[0][0], asks[0][0]
    d_bids, d_asks, d_mid, reach = spot_loaded or loaded

    bands = []
    for pct in _BANDS:
        if pct > reach + 1e-9:
            break  # the fetched book does not reach this far on both sides
        lo, hi = d_mid * (1 - pct / 100), d_mid * (1 + pct / 100)
        bid_usd = sum(p * q for p, q in d_bids if p >= lo)
        ask_usd = sum(p * q for p, q in d_asks if p <= hi)
        total = bid_usd + ask_usd
        bands.append({
            "within_pct": pct,
            "bids_usd": round(bid_usd),
            "asks_usd": round(ask_usd),
            # +1 all bids, -1 all asks
            "imbalance": round((bid_usd - ask_usd) / total, 3) if total else None,
        })

    def walls(side: List[tuple], n: int = 3) -> List[dict]:
        near = [(p, q) for p, q in side if abs(p - d_mid) / d_mid * 100 <= 2.0]
        if not near:
            return []
        total = sum(p * q for p, q in near) or 1.0
        top = sorted(near, key=lambda x: x[0] * x[1], reverse=True)[:n]
        return [{"price": p, "usd": round(p * q),
                 "distance_pct": round((p - d_mid) / d_mid * 100, 3),
                 "share_of_side_pct": round(p * q / total * 100, 1)} for p, q in top]

    # Read the imbalance at the widest band up to 0.5%: closer is noise from
    # market makers re-quoting, farther is orders nobody expects to fill.
    near_bands = [b for b in bands if b["within_pct"] <= 0.5]
    lead = near_bands[-1] if near_bands else (bands[0] if bands else None)
    imb = lead["imbalance"] if lead else None
    if imb is None:
        read = "book too thin to read"
    elif imb >= 0.3:
        read = "bids clearly heavier than asks near the price"
    elif imb <= -0.3:
        read = "asks clearly heavier than bids near the price"
    elif imb >= 0.15:
        read = "leaning to bids near the price"
    elif imb <= -0.15:
        read = "leaning to asks near the price"
    else:
        read = "roughly balanced near the price"

    return {
        "symbol": sym, "market": market,
        "best_bid": best_bid, "best_ask": best_ask, "mid": mid,
        "spread_pct": round((best_ask - best_bid) / mid * 100, 4),
        "depth": bands,
        "depth_from": depth_from,
        "imbalance_read_at_pct": lead["within_pct"] if lead else None,
        "bid_walls": walls(d_bids),
        "ask_walls": walls(d_asks),
        "read": read,
        "caveats": [
            "A snapshot: walls get pulled (spoofing) and big orders hide "
            "(icebergs). Weigh it with price action, not alone.",
            "Only resting limit orders are shown; market orders do not appear.",
        ],
    }


# ── Regime ────────────────────────────────────────────────────────────────────

def _adx(highs: List[float], lows: List[float], closes: List[float],
         period: int = 14) -> List[Optional[float]]:
    """Wilder's ADX: trend strength regardless of direction."""
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    if n < period * 2 + 1:
        return out
    tr, pdm, ndm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        up, down = highs[i] - highs[i - 1], lows[i - 1] - lows[i]
        pdm[i] = up if up > down and up > 0 else 0.0
        ndm[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]),
                    abs(lows[i] - closes[i - 1]))
    atr = sum(tr[1:period + 1])
    p, m = sum(pdm[1:period + 1]), sum(ndm[1:period + 1])
    dx: List[Optional[float]] = [None] * n
    for i in range(period, n):
        if i > period:
            atr = atr - atr / period + tr[i]
            p = p - p / period + pdm[i]
            m = m - m / period + ndm[i]
        pdi = 100 * p / atr if atr else 0.0
        ndi = 100 * m / atr if atr else 0.0
        dx[i] = 100 * abs(pdi - ndi) / (pdi + ndi) if pdi + ndi else 0.0
    first = period * 2
    adx = sum(d for d in dx[period:first] if d is not None) / period
    out[first - 1] = adx
    for i in range(first, n):
        adx = (adx * (period - 1) + (dx[i] or 0.0)) / period
        out[i] = adx
    return out


def _percentile(values: List[float], current: float) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if len(clean) < 20:
        return None
    return round(sum(1 for v in clean if v <= current) / len(clean) * 100)


def _regime_one(symbol: str, timeframe: str) -> dict:
    candles, source = bn.fetch_candles(symbol, timeframe, 300)
    candles = candles[:-1]  # drop the forming bar: regimes are read on closes
    if len(candles) < 210:
        return {"timeframe": timeframe, "error": f"only {len(candles)} closed bars"}
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    price = closes[-1]
    e20, e50, e200 = (calc_ema(closes, n) for n in (20, 50, 200))
    atr = calc_atr(highs, lows, closes, 14)
    adx = _adx(highs, lows, closes, 14)
    bb = calc_bollinger(closes, 20, 2.0)
    upper, lower = bb["upper"], bb["lower"]

    atr_pct = [a / c * 100 if a else None for a, c in zip(atr, closes)]
    width = [(u - lo) / c * 100 if u is not None and lo is not None else None
             for u, lo, c in zip(upper, lower, closes)]
    slope50 = (e50[-1] - e50[-11]) / e50[-11] * 100 if e50[-11] else None
    a = adx[-1]

    stacked_up = price > e20[-1] > e50[-1] > e200[-1]
    stacked_down = price < e20[-1] < e50[-1] < e200[-1]
    atr_pctile = _percentile(atr_pct[-200:], atr_pct[-1])
    width_pctile = _percentile(width[-200:], width[-1])

    if a is not None and a >= 25 and stacked_up:
        label = "trending up"
    elif a is not None and a >= 25 and stacked_down:
        label = "trending down"
    elif a is not None and a < 20:
        label = "ranging"
    elif a is not None and a >= 25:
        label = "strong moves, mixed direction"
    else:
        label = "weak trend, transitioning"
    if width_pctile is not None and width_pctile <= 10:
        label += " (volatility squeeze: compressed, a large move often follows)"

    # The last 50 closed bars' extremes, a plain reference for range edges.
    recent_high, recent_low = max(highs[-50:]), min(lows[-50:])
    return {
        "timeframe": timeframe,
        "regime": label,
        "adx": _r(a, 1),
        "ema_alignment": ("bullish stack" if stacked_up else
                          "bearish stack" if stacked_down else "mixed"),
        "price_vs_ema200_pct": _r((price - e200[-1]) / e200[-1] * 100),
        "ema50_slope_10_bars_pct": _r(slope50),
        "atr": _r(atr[-1], 8),
        "atr_pct_of_price": _r(atr_pct[-1]),
        "atr_percentile_200": atr_pctile,
        "bollinger_width_percentile_200": width_pctile,
        "range_50_bars": {"high": recent_high, "low": recent_low,
                          "position_pct": _r((price - recent_low) /
                                             (recent_high - recent_low) * 100
                                             if recent_high > recent_low else None, 0)},
        "source": source,
    }


def market_regime(symbol: str, timeframes: Optional[List[str]] = None) -> dict:
    sym = _symbol(symbol)
    frames = timeframes or ["1h", "4h", "1d"]
    bad = [t for t in frames if bn.kline_interval_for(t) is None]
    if bad:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"unknown timeframe(s): {', '.join(bad)}")
    rows, errors = [], {}
    for tf in frames[:5]:
        try:
            row = _regime_one(sym, tf)
        except bn.BinanceUnavailable as exc:
            errors[tf] = str(exc)[:160]
            continue
        (errors.__setitem__(tf, row["error"]) if "error" in row else rows.append(row))
    if not rows:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          f"no timeframe could be read for {sym}",
                          retryable=True, details=errors)
    labels = [r["regime"].split(" (")[0] for r in rows]
    if all(lb == "trending up" for lb in labels):
        agreement = "all timeframes trending up"
    elif all(lb == "trending down" for lb in labels):
        agreement = "all timeframes trending down"
    elif all(lb == "ranging" for lb in labels):
        agreement = "all timeframes ranging"
    else:
        agreement = "timeframes disagree: " + ", ".join(
            f"{r['timeframe']} {lb}" for r, lb in zip(rows, labels))
    return {
        "symbol": sym,
        "timeframes": rows,
        "agreement": agreement,
        "unavailable": errors or None,
        "how_to_read": (
            "ADX >= 25 is a trend, < 20 a range. Percentiles compare the "
            "current volatility with the last 200 bars: high means wide "
            "stops are needed, low means a squeeze. Stops tighter than about "
            "one ATR tend to be hit by noise."
        ),
    }


# ── Position sizing ───────────────────────────────────────────────────────────

def position_size(symbol: str, entry: Optional[float], stop: float,
                  risk_pct: Optional[float] = None,
                  risk_amount: Optional[float] = None,
                  take_profit: Optional[float] = None,
                  leverage: float = 1.0) -> dict:
    """Notional so that a fill at ``stop`` loses the risk budget.

    Equity is the paper wallet's (in an arena, the agent's). With neither
    risk given, uses the arena's maximum, else 1%.
    """
    from tradingview_mcp.core.arena import rules
    from tradingview_mcp.core.services import paper_store

    sym = _symbol(symbol)
    if entry is None:
        try:
            from tradingview_mcp.core.services import paper_pricing as px
            entry = float(px.mark_price(sym, "futures")[0])
        except Exception as exc:  # noqa: BLE001
            return make_error(ErrorCode.UPSTREAM_ERROR,
                              f"no price for {sym}: {exc}; pass entry", retryable=True)
    if entry <= 0 or stop <= 0 or entry == stop:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "entry and stop must be positive and different")
    side = "long" if stop < entry else "short"
    stop_pct = abs(entry - stop) / entry * 100

    paper_store.select_wallet(None)
    wallet = paper_store.get_wallet()
    if not wallet:
        return make_error(ErrorCode.NO_DATA,
                          "no paper wallet: create one with paper_wallet_reset")
    equity = rules.wallet_equity() or float(wallet["cash"])
    fee_pct = float(wallet.get("fee_pct") or 0.0)

    agent, arena = rules.current()
    arena_rules = arena["rules"] if arena else None
    if risk_amount is None:
        if risk_pct is None:
            risk_pct = float(arena_rules["max_risk_pct"]) if arena_rules else 1.0
        risk_amount = equity * risk_pct / 100
    elif risk_pct is None:
        risk_pct = risk_amount / equity * 100
    if risk_amount <= 0:
        return make_error(ErrorCode.INVALID_PARAMETER, "risk must be positive")

    # Round-trip fees count as part of the loss when the stop fills.
    loss_per_notional = stop_pct / 100 + 2 * fee_pct / 100
    notional = risk_amount / loss_per_notional
    capped_by = None
    if arena_rules:
        max_risk_notional = equity * arena_rules["max_risk_pct"] / 100 / (stop_pct / 100)
        if notional > max_risk_notional:
            notional, capped_by = max_risk_notional, "arena max_risk_pct"
        cap = equity * arena_rules["max_position_pct"] / 100
        if notional > cap:
            notional, capped_by = cap, "arena max_position_pct"
    max_lev = float(arena["max_leverage"]) if arena else float(wallet.get("max_leverage") or 1)
    leverage = max(1.0, min(float(leverage or 1.0), max_lev))
    margin = notional / leverage
    # Opening needs the margin plus the entry fee in cash.
    entry_fee = notional * fee_pct / 100
    if margin + entry_fee > float(wallet["cash"]):
        notional = float(wallet["cash"]) / (1 / leverage + fee_pct / 100) * 0.999
        capped_by = "available cash (margin plus entry fee)"
        margin = notional / leverage
    notional = math.floor(notional * 100) / 100

    out: Dict[str, Any] = {
        "symbol": sym, "side": side, "entry": entry, "stop": stop,
        "stop_distance_pct": round(stop_pct, 3),
        "equity": round(equity, 2),
        "risk_pct": round(risk_pct, 3),
        "notional": notional,
        "quantity": round(notional / entry, 8),
        "leverage": leverage,
        "margin": round(margin, 2),
        "loss_at_stop_incl_fees": round(notional * loss_per_notional, 2),
        "capped_by": capped_by,
    }
    if take_profit:
        reward = abs(take_profit - entry) / entry
        if (side == "long") != (take_profit > entry):
            out["take_profit_warning"] = "take_profit is on the wrong side of entry"
        else:
            gain = notional * (reward - 2 * fee_pct / 100)
            out["reward_to_risk"] = round(gain / out["loss_at_stop_incl_fees"], 2)
            out["gain_at_target_incl_fees"] = round(gain, 2)
            out["break_even_win_rate_pct"] = round(
                100 / (1 + out["reward_to_risk"]), 1) if out["reward_to_risk"] > 0 else None
    out["use"] = (f"paper_trade_open symbol={sym} side={side} notional={notional} "
                  f"leverage={leverage} stop_loss={stop}"
                  + (f" take_profit={take_profit}" if take_profit else ""))
    return out


# ── Everything about one coin, before a trade ────────────────────────────────

def _positioning_brief(symbol: str) -> dict:
    from tradingview_mcp.core.services.positioning_service import analyze_positioning

    p = analyze_positioning(symbol, "4h", 30)
    if not isinstance(p, dict) or p.get("error"):
        raise RuntimeError((p or {}).get("error", {}).get("message", "no positioning data"))
    funding = p.get("funding") or {}
    crowd = p.get("crowd") or {}
    a = p.get("assessment") or {}
    return {
        "funding_pct_per_day": funding.get("pct_per_day"),
        "funding_payer": funding.get("payer"),
        "crowd_long_pct": crowd.get("long_pct"),
        "top_traders_long_pct": (p.get("top_traders") or {}).get("long_pct"),
        "open_interest_change_pct": (p.get("open_interest") or {}).get("change_pct"),
        "oi_price_read": (p.get("oi_price_read") or {}).get("meaning"),
        "taker_flow": (p.get("taker_flow") or {}).get("reading"),
        "crowding": a.get("crowding"),
        "squeeze_risk": a.get("squeeze_risk"),
        "squeeze_reasoning": a.get("squeeze_reasoning"),
    }


def _book_brief(symbol: str) -> dict:
    b = order_book(symbol, "futures")
    if b.get("error"):
        raise RuntimeError(b["error"].get("message", "no order book"))
    at = b.get("imbalance_read_at_pct")
    lead = next((x for x in b.get("depth") or [] if x.get("within_pct") == at), None)
    return {
        "mid": b.get("mid"),
        "spread_pct": b.get("spread_pct"),
        "imbalance": lead.get("imbalance") if lead else None,
        "imbalance_within_pct": at,
        "imbalance_read": b.get("read"),
        "biggest_bid_wall": (b.get("bid_walls") or [None])[0],
        "biggest_ask_wall": (b.get("ask_walls") or [None])[0],
    }


def _my_book(symbol: str) -> dict:
    """The caller's own position and orders on this coin, if any."""
    from tradingview_mcp.core.services import paper_store

    paper_store.select_wallet(None)
    if paper_store.get_wallet() is None:
        return {"wallet": None}
    mine = [p for p in paper_store.list_positions(paper_store.OPEN) if p["symbol"] == symbol]
    out: Dict[str, Any] = {"open_positions": [
        {"id": p["id"], "side": p["side"], "entry_price": p["entry_price"],
         "notional": _r(p["notional"]), "stop_loss": p["stop_loss"],
         "take_profit": p["take_profit"], "note": p.get("note")} for p in mine]}
    try:
        orders = [o for o in paper_store.list_orders(paper_store.PENDING) if o["symbol"] == symbol]
        out["open_orders"] = [{"id": o["id"], "side": o["side"], "type": o.get("order_type"),
                               "price": o.get("limit_price")}
                              for o in orders]
    except Exception:  # noqa: BLE001 - orders are a nice-to-have here
        pass
    return out


def _macro_brief() -> dict:
    from tradingview_mcp.core.services import calendar_service

    cal = calendar_service.upcoming(48, "High", ["USD"])
    if cal.get("error"):
        raise RuntimeError(cal["error"].get("message", "calendar unavailable"))
    return {"next_high_impact_usd": cal.get("next"), "warning": cal.get("warning")}


def trade_context(symbol: str, side: Optional[str] = None) -> dict:
    """Regime on three timeframes, the order book, perp positioning and the
    caller's own exposure on one coin, gathered at once, plus the checks a
    trade on ``side`` should pass. Facts and checks, not a recommendation."""
    import concurrent.futures as cf
    import contextvars

    sym = _symbol(symbol)
    side = (side or "").lower() or None
    if side not in (None, "long", "short"):
        return make_error(ErrorCode.INVALID_PARAMETER, "side is 'long' or 'short'.")

    jobs = {
        "regime": lambda: market_regime(sym, ["1h", "4h", "1d"]),
        "order_book": lambda: _book_brief(sym),
        "positioning": lambda: _positioning_brief(sym),
        "mine": lambda: _my_book(sym),
        "macro": lambda: _macro_brief(),
    }
    results: Dict[str, Any] = {}
    unavailable: Dict[str, str] = {}
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(contextvars.copy_context().run, fn): name
                   for name, fn in jobs.items()}
        for fut in cf.as_completed(futures):
            name = futures[fut]
            try:
                results[name] = fut.result()
            except Exception as exc:  # noqa: BLE001 - each section stands alone
                unavailable[name] = f"{type(exc).__name__}: {exc}"[:200]

    regime = results.get("regime") or {}
    frames = {f["timeframe"]: f for f in regime.get("timeframes") or []}
    out: Dict[str, Any] = {
        "symbol": sym,
        "price": (results.get("order_book") or {}).get("mid"),
        "regime": {tf: {k: f.get(k) for k in ("regime", "adx", "ema_alignment",
                                               "atr_pct_of_price", "atr_percentile_200",
                                               "bollinger_width_percentile_200")}
                         | {"range_position_pct": (f.get("range_50_bars") or {}).get("position_pct")}
                   for tf, f in frames.items()},
        "regime_agreement": regime.get("agreement"),
        "order_book": results.get("order_book"),
        "positioning": results.get("positioning"),
        "your_exposure": results.get("mine"),
        "macro": results.get("macro"),
    }
    f4 = frames.get("4h") or {}
    if f4.get("atr") and out["price"]:
        out["stop_guide"] = {
            "atr_4h": _r(f4["atr"], 6),
            "one_atr_pct": _r(f4["atr"] / out["price"] * 100),
            "note": "Stops tighter than about one 4h ATR tend to be hit by noise.",
        }

    if side:
        checks = []

        def check(name: str, ok: Optional[bool], detail: str) -> None:
            checks.append({"check": name,
                           "result": "pass" if ok else ("unknown" if ok is None else "against"),
                           "detail": detail})

        want = "up" if side == "long" else "down"
        for tf in ("4h", "1d"):
            r = (frames.get(tf) or {}).get("regime")
            if r is None:
                check(f"{tf} trend", None, "no data")
            else:
                check(f"{tf} trend", f"trending {want}" in r or r.startswith("ranging"),
                      f"{tf} is {r}")
        pos = results.get("positioning") or {}
        crowd = pos.get("crowding") or ""
        if crowd:
            against = (side == "long" and "LONG" in crowd) or (side == "short" and "SHORT" in crowd)
            check("crowd", not against, f"positioning reads {crowd}"
                  + (": you would be joining the crowded side" if against else ""))
        payer = pos.get("funding_payer") or ""
        if payer:
            pays = (side == "long" and payer.startswith("longs")) or \
                   (side == "short" and payer.startswith("shorts"))
            check("funding", not pays,
                  f"{payer}, {pos.get('funding_pct_per_day')}% per day"
                  + (" (a cost to hold this side)" if pays else " (paid to hold this side)"))
        book = results.get("order_book") or {}
        imb = book.get("imbalance")
        if isinstance(imb, (int, float)):
            leaning = imb if side == "long" else -imb
            check("order book", leaning > -0.15,
                  f"imbalance {imb:+.2f} near the price ({book.get('imbalance_read', '')})")
        rng = (frames.get("1h") or {}).get("range_50_bars", {}).get("position_pct")
        if rng is not None:
            stretched = (side == "long" and rng > 90) or (side == "short" and rng < 10)
            check("entry location", not stretched,
                  f"price is at {rng:.0f}% of its 50-bar 1h range"
                  + (": chasing an extended move" if stretched else ""))
        nxt = (results.get("macro") or {}).get("next_high_impact_usd")
        if nxt is not None:
            soon = 0 <= nxt["in_hours"] <= 6
            check("macro calendar", not soon,
                  f"{nxt['title']} in {nxt['in_hours']} h"
                  + (": a release this close can run a tight stop either way" if soon else ""))
        out["checks_for"] = side
        out["checks"] = checks
        out["checks_against"] = sum(1 for c in checks if c["result"] == "against")

    out["unavailable"] = unavailable or None
    out["as_of"] = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).isoformat(timespec="seconds")
    out["how_to_use"] = ("Checks are facts about the market against the side you "
                         "named, not a verdict. Size with position_size; every "
                         "trade still needs a stop.")
    return out

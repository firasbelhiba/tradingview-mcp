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
                   called from an agent's link, so the trade is not refused,
                   and says what every stop filling together would cost.

trade_context gathers all of it for one coin, with the higher-timeframe
levels where liquidity rests and a checklist for a side.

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
    return _dmi(highs, lows, closes, period)[0]


def _dmi(highs: List[float], lows: List[float], closes: List[float],
         period: int = 14) -> tuple:
    """Wilder's ADX with +DI and -DI: how strong, and which side pushes.

    Returns three lists ``(adx, plus_di, minus_di)`` aligned with the bars.
    """
    n = len(closes)
    out: List[Optional[float]] = [None] * n
    pdi_out: List[Optional[float]] = [None] * n
    ndi_out: List[Optional[float]] = [None] * n
    if n < period * 2 + 1:
        return out, pdi_out, ndi_out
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
        pdi_out[i], ndi_out[i] = pdi, ndi
        dx[i] = 100 * abs(pdi - ndi) / (pdi + ndi) if pdi + ndi else 0.0
    first = period * 2
    adx = sum(d for d in dx[period:first] if d is not None) / period
    out[first - 1] = adx
    for i in range(first, n):
        adx = (adx * (period - 1) + (dx[i] or 0.0)) / period
        out[i] = adx
    return out, pdi_out, ndi_out


def trend_direction(plus_di: Optional[float], minus_di: Optional[float],
                    ema50_slope_pct: Optional[float],
                    price_vs_ema200_pct: Optional[float]) -> Optional[str]:
    """Which way a timeframe points, from three votes.

    +DI against -DI (who pushes), the EMA50's slope (where the average goes)
    and price against the EMA200 (which side of the long average). All three
    agree: "up" or "down". Two of three: "leaning up" or "leaning down".
    The ADX label alone has no direction, so a bear bounce with ADX 30 read
    "mixed" and counted against a short.
    """
    votes = []
    if plus_di is not None and minus_di is not None and plus_di != minus_di:
        votes.append(1 if plus_di > minus_di else -1)
    if ema50_slope_pct:
        votes.append(1 if ema50_slope_pct > 0 else -1)
    if price_vs_ema200_pct:
        votes.append(1 if price_vs_ema200_pct > 0 else -1)
    if not votes:
        return None
    score = sum(votes)
    if len(votes) == 3 and abs(score) == 3:
        return "up" if score > 0 else "down"
    if score > 0:
        return "leaning up"
    if score < 0:
        return "leaning down"
    return "mixed"


_TF_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
          "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
          "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000,
          "1d": 86_400_000, "3d": 259_200_000, "1w": 604_800_000}
_STALE_SLACK_MS = 120_000


def _bar_ms(timeframe: str) -> Optional[int]:
    # Binance's own spelling first: "1M" is a month there, not a minute,
    # and months have no fixed length, so they get no staleness check.
    return _TF_MS.get(bn.kline_interval_for(timeframe) or "")


def _last_closed(candles: List[dict], timeframe: str) -> tuple:
    """``(close_time_iso, stale)`` of the last closed bar, from its own
    timestamp. Stale when a newer bar should already have closed: the
    Binance client serves a cached copy for up to 30 minutes on errors."""
    import time as _time
    from datetime import datetime, timezone

    step = _bar_ms(timeframe)
    open_ms = candles[-1].get("open_ms") if candles else None
    if not step or open_ms is None:
        return None, False
    close_ms = int(open_ms) + step
    stale = _time.time() * 1000 > close_ms + step + _STALE_SLACK_MS
    return (datetime.fromtimestamp(close_ms / 1000, timezone.utc)
            .isoformat(timespec="minutes"), stale)


def _percentile(values: List[float], current: float) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if len(clean) < 20:
        return None
    return round(sum(1 for v in clean if v <= current) / len(clean) * 100)


def _regime_one(symbol: str, timeframe: str,
                keep: Optional[Dict[str, List[dict]]] = None) -> dict:
    """One timeframe's regime. ``keep`` collects the raw candles (forming
    bar included) per timeframe for callers that read levels from them."""
    candles, source = bn.fetch_candles(symbol, timeframe, 300)
    if keep is not None:
        keep[timeframe] = candles
    candles = candles[:-1]  # drop the forming bar: regimes are read on closes
    if len(candles) < 210:
        return {"timeframe": timeframe, "error": f"only {len(candles)} closed bars"}
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    price = closes[-1]
    e20, e50, e200 = (calc_ema(closes, n) for n in (20, 50, 200))
    atr = calc_atr(highs, lows, closes, 14)
    adx, pdi, ndi = _dmi(highs, lows, closes, 14)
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
    vs200 = (price - e200[-1]) / e200[-1] * 100
    closed_at, stale = _last_closed(candles, timeframe)
    row = {
        "timeframe": timeframe,
        "regime": label,
        "direction": trend_direction(pdi[-1], ndi[-1], slope50, vs200),
        "adx": _r(a, 1),
        "plus_di": _r(pdi[-1], 1),
        "minus_di": _r(ndi[-1], 1),
        "ema_alignment": ("bullish stack" if stacked_up else
                          "bearish stack" if stacked_down else "mixed"),
        "price_vs_ema200_pct": _r(vs200),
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
    if closed_at:
        row["last_closed_bar_utc"] = closed_at
    if stale:
        row["stale"] = True
    return row


def market_regime(symbol: str, timeframes: Optional[List[str]] = None,
                  levels: bool = False) -> dict:
    """Regime per timeframe. With ``levels``, also the higher-timeframe
    support and resistance read from the same 1d and 4h candles."""
    sym = _symbol(symbol)
    frames = timeframes or ["1h", "4h", "1d"]
    bad = [t for t in frames if bn.kline_interval_for(t) is None]
    if bad:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"unknown timeframe(s): {', '.join(bad)}")
    rows, errors = [], {}
    kept: Optional[Dict[str, List[dict]]] = {} if levels else None
    for tf in frames[:5]:
        try:
            row = _regime_one(sym, tf, kept)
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
    out = {
        "symbol": sym,
        "timeframes": rows,
        "agreement": agreement,
        "unavailable": errors or None,
        "how_to_read": (
            "ADX >= 25 is a trend, < 20 a range; direction is +DI vs -DI, "
            "the EMA50 slope and price vs the EMA200. Percentiles compare the "
            "current volatility with the last 200 bars: high means wide "
            "stops are needed, low means a squeeze. Stops tighter than about "
            "one ATR tend to be hit by noise."
        ),
    }
    if kept is not None:
        # Levels come from 1d and 4h whatever timeframes were asked for.
        for tf in ("1d", "4h"):
            if tf not in kept:
                try:
                    kept[tf] = bn.fetch_candles(sym, tf, 300)[0]
                except Exception:  # noqa: BLE001 - levels from what there is
                    pass
        atr4 = (next((r.get("atr") for r in rows if r["timeframe"] == "4h"), None)
                or _atr_4h(sym))
        out["levels"] = htf_levels(kept.get("1d"), kept.get("4h"), atr4)
    return out


# ── Higher-timeframe levels ──────────────────────────────────────────────────

_LEVELS_SHOWN = 8


def _bar_time(c: dict):
    """A candle's open time as a UTC datetime, or None if it has none."""
    from datetime import datetime, timezone

    if c.get("open_ms") is not None:
        return datetime.fromtimestamp(int(c["open_ms"]) / 1000, timezone.utc)
    stamp = c.get("date")
    if isinstance(stamp, str):
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def swing_points(candles: List[dict], n: int = 2, keep: int = 3) -> tuple:
    """Fractal swing highs and lows on closed bars: a high above the ``n``
    bars on each side (a 5-bar pivot at n=2). The last ``keep`` of each,
    oldest first, as ``(highs, lows)``."""
    highs: List[float] = []
    lows: List[float] = []
    for i in range(n, len(candles) - n):
        h, lo = candles[i]["high"], candles[i]["low"]
        left, right = candles[i - n:i], candles[i + 1:i + n + 1]
        if all(h > c["high"] for c in left) and all(h >= c["high"] for c in right):
            highs.append(h)
        if all(lo < c["low"] for c in left) and all(lo <= c["low"] for c in right):
            lows.append(lo)
    return highs[-keep:], lows[-keep:]


def htf_levels(daily: Optional[List[dict]], h4: Optional[List[dict]],
               atr_4h: Optional[float]) -> Optional[dict]:
    """Where liquidity rests: prior day and week high/low, the week's and
    month's opens, and the last swing pivots on 1d and 4h.

    ``daily`` and ``h4`` are raw candles, forming bar last. Each level gives
    its distance from the price in 4h ATRs (negative below). Returns the
    nearest support and resistance and the closest few levels.
    """
    from datetime import timedelta

    src = daily or h4
    if not src or len(src) < 2:
        return None
    price = src[-1]["close"]
    cands: List[tuple] = []
    if daily and len(daily) >= 3:
        closed = daily[:-1]
        cands += [(closed[-1]["high"], "prior day high"),
                  (closed[-1]["low"], "prior day low")]
        today = _bar_time(daily[-1])
        if today is not None:
            monday = (today - timedelta(days=today.weekday())).date()
            prior = [c for c in closed if (t := _bar_time(c)) is not None
                     and monday - timedelta(days=7) <= t.date() < monday]
            if len(prior) >= 5:
                cands += [(max(c["high"] for c in prior), "prior week high"),
                          (min(c["low"] for c in prior), "prior week low")]
            week = [c for c in daily if (t := _bar_time(c)) is not None and t.date() >= monday]
            if week:
                cands.append((week[0]["open"], "week open"))
            month = [c for c in daily if (t := _bar_time(c)) is not None
                     and (t.year, t.month) == (today.year, today.month)]
            if month:
                cands.append((month[0]["open"], "month open"))
        sh, sl = swing_points(closed)
        cands += [(p, "1d swing high") for p in sh] + [(p, "1d swing low") for p in sl]
    if h4 and len(h4) >= 6:
        sh, sl = swing_points(h4[:-1])
        cands += [(p, "4h swing high") for p in sh] + [(p, "4h swing low") for p in sl]
    if not cands:
        return None

    # Levels within a sliver of each other are one level with two names.
    merge = 0.15 * atr_4h if atr_4h else price * 0.0005
    merged: List[list] = []
    for p, tag in sorted(cands, key=lambda x: abs(x[0] - price)):
        twin = next((m for m in merged if abs(m[0] - p) <= merge), None)
        if twin is None:
            merged.append([p, tag])
        elif tag not in twin[1]:
            twin[1] += f", {tag}"

    def item(p: float, tag: str) -> dict:
        away = (p - price) / atr_4h if atr_4h else None
        return {"price": p, "what": tag,
                "atr_4h": None if away is None else round(away, 1)}

    below = [m for m in merged if m[0] < price]
    above = [m for m in merged if m[0] > price]
    return {
        "nearest_support": item(*max(below, key=lambda m: m[0])) if below else None,
        "nearest_resistance": item(*min(above, key=lambda m: m[0])) if above else None,
        "nearby": [item(p, t) for p, t in merged[:_LEVELS_SHOWN]],
    }


# ── Open risk across the wallet ───────────────────────────────────────────────

_DEFAULT_RISK_PCT = 1.0
# All stops filling together should not lose more than this. In an arena it
# is the arena's daily-loss line; elsewhere the same 6% default.
_OPEN_RISK_LIMIT_PCT = 6.0
_BETA_BARS = 180          # 4h bars: 30 days
_BETA_TTL_S = 3600.0
# A failed read is retried soon: one Binance blip must not hide exposure
# for an hour.
_BETA_FAIL_TTL_S = 300.0
_MACRO_WARN_H = 6
_beta_cache: Dict[str, tuple] = {}


def _beta_to_btc(symbol: str) -> Optional[float]:
    """Slope of the coin's 4h returns on BTC's over 30 days, cached an hour
    (an unknown beta only five minutes).

    BTC, ETH and SOL move as one trade most of the time (r near 0.9), so a
    position's BTC-equivalent size is its notional times this beta."""
    import time as _time

    if symbol == "BTCUSDT":
        return 1.0
    hit = _beta_cache.get(symbol)
    if hit and _time.time() - hit[0] < (_BETA_TTL_S if hit[1] is not None
                                         else _BETA_FAIL_TTL_S):
        return hit[1]
    beta = None
    try:
        coin, _ = bn.fetch_candles(symbol, "4h", _BETA_BARS + 2)
        btc, _ = bn.fetch_candles("BTCUSDT", "4h", _BETA_BARS + 2)

        def returns(cs: List[dict]) -> Dict[Any, float]:
            cs = cs[:-1]
            return {cur.get("open_ms", i): (cur["close"] - prev["close"]) / prev["close"]
                    for i, (prev, cur) in enumerate(zip(cs, cs[1:])) if prev["close"]}

        a, b = returns(coin), returns(btc)
        shared = [k for k in a if k in b]
        if len(shared) >= 30:
            xs, ys = [b[k] for k in shared], [a[k] for k in shared]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            var = sum((x - mx) ** 2 for x in xs)
            if var > 0:
                beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    except Exception:  # noqa: BLE001 - exposure is reported as unknown
        beta = None
    _beta_cache[symbol] = (_time.time(), beta)
    return beta


def open_risk(equity: float, limit_pct: float = _OPEN_RISK_LIMIT_PCT) -> dict:
    """Risk to stops and BTC-beta exposure across the current wallet.

    Risk is what every open position would lose from its live mark if its
    stop filled, plus each resting order's loss at its stop if it filled
    (fees aside). A stop already past the entry in profit counts as zero.
    Exposure is the signed notional times each coin's beta to BTC.
    """
    from tradingview_mcp.core.services import paper_pricing as px
    from tradingview_mcp.core.services import paper_store

    risk = exposure = 0.0
    no_stop: List[str] = []
    beta_unknown: List[str] = []
    positions = paper_store.list_positions(paper_store.OPEN)
    for p in positions:
        sign = 1.0 if p["side"] == "long" else -1.0
        try:
            mark = float(px.mark_price(p["symbol"], p["market"])[0])
        except Exception:  # noqa: BLE001 - fall back to the entry
            mark = float(p["entry_price"])
        if p.get("stop_loss"):
            risk += max(0.0, (mark - float(p["stop_loss"])) * sign * float(p["quantity"]))
        else:
            no_stop.append(p["symbol"])
        beta = _beta_to_btc(p["symbol"])
        if beta is None:
            beta_unknown.append(p["symbol"])
        else:
            exposure += sign * float(p["quantity"]) * mark * beta
    orders = []
    try:
        orders = paper_store.list_orders(paper_store.PENDING)
    except Exception:  # noqa: BLE001 - orders are optional here
        pass
    for o in orders:
        price = float(o.get("limit_price") or 0)
        if price > 0 and o.get("stop_loss"):
            sign = 1.0 if o["side"] == "long" else -1.0
            risk += max(0.0, (price - float(o["stop_loss"])) * sign * float(o["notional"]) / price)
    exposure_pct = round(exposure / equity * 100, 1) if equity else None
    out: Dict[str, Any] = {
        "open_risk_pct": round(risk / equity * 100, 2) if equity else None,
        # Unknown, not zero, when any position's beta could not be read.
        "btc_beta_exposure_pct": None if beta_unknown else exposure_pct,
        "positions": len(positions),
        "resting_orders": len(orders),
        "limit_pct": limit_pct,
    }
    if no_stop:
        out["no_stop"] = no_stop
    if beta_unknown:
        out["beta_unknown"] = beta_unknown
        out["btc_beta_exposure_known_pct"] = exposure_pct
        out["beta_note"] = (f"BTC-beta exposure is unknown: {', '.join(beta_unknown)} "
                            "could not be measured against BTC (too little Binance 4h "
                            "history, or Binance unreachable). The known part covers "
                            "the other positions only.")
    return out


def _atr_4h(symbol: str) -> Optional[float]:
    """The 4h Wilder ATR on Binance closed bars, as market_regime reads it."""
    try:
        candles, _ = bn.fetch_candles(symbol, "4h", 300)
    except Exception:  # noqa: BLE001 - the check is skipped
        return None
    closed = candles[:-1]
    if len(closed) < 15:
        return None
    return calc_atr([c["high"] for c in closed], [c["low"] for c in closed],
                    [c["close"] for c in closed], 14)[-1]


def _macro_within(hours: float) -> Optional[dict]:
    """The next high-impact USD release if it is within ``hours``."""
    from tradingview_mcp.core.services import calendar_service

    try:
        cal = calendar_service.upcoming(hours, "High", ["USD"])
    except Exception:  # noqa: BLE001 - the check is skipped
        return None
    nxt = (cal or {}).get("next") if isinstance(cal, dict) and not cal.get("error") else None
    return nxt if nxt and 0 <= nxt.get("in_hours", hours + 1) <= hours else None


# ── Position sizing ───────────────────────────────────────────────────────────

def position_size(symbol: str, entry: Optional[float], stop: float,
                  risk_pct: Optional[float] = None,
                  risk_amount: Optional[float] = None,
                  take_profit: Optional[float] = None,
                  leverage: float = 1.0) -> dict:
    """Notional so that a fill at ``stop`` loses the risk budget.

    Equity is the paper wallet's (in an arena, the agent's). With neither
    risk given, 1%, or half the arena's maximum when that is lower: five
    positions at the maximum on coins that move together are one big bet.
    Reports the wallet's open risk to stops and BTC-beta exposure before and
    after this trade, and warns past the limit, on a stop inside one 4h ATR,
    or with a high-impact USD release within 6 hours.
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
    risk_basis = None
    if risk_amount is None:
        if risk_pct is None:
            risk_pct = _DEFAULT_RISK_PCT
            risk_basis = "default 1%"
            if arena_rules and arena_rules.get("max_risk_pct"):
                half = float(arena_rules["max_risk_pct"]) / 2
                if half < risk_pct:
                    risk_pct, risk_basis = half, "default: half the arena's maximum"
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
    if risk_basis:
        out["risk_pct_basis"] = risk_basis
    warnings: List[str] = []
    atr4 = _atr_4h(sym)
    if atr4:
        out["stop_atr_4h"] = round(abs(entry - stop) / atr4, 2)
        if out["stop_atr_4h"] < 1:
            warnings.append(f"The stop is {out['stop_atr_4h']} of one 4h ATR away; "
                            "stops inside one ATR tend to be hit by noise.")
    soon = _macro_within(_MACRO_WARN_H)
    if soon:
        warnings.append(f"{soon.get('title', 'A high-impact USD release')} in "
                        f"{soon.get('in_hours')} h: a release this close can run a "
                        "tight stop either way.")
    limit = float((arena_rules or {}).get("max_daily_loss_pct") or _OPEN_RISK_LIMIT_PCT)
    try:
        book = open_risk(equity, limit)
    except Exception:  # noqa: BLE001 - sizing stands without it
        book = None
    if book and book.get("open_risk_pct") is not None:
        this_risk = out["loss_at_stop_incl_fees"] / equity * 100
        beta = _beta_to_btc(sym)
        after = round(book["open_risk_pct"] + this_risk, 2)
        book["after_this_trade_pct"] = after
        if beta is not None and book.get("btc_beta_exposure_pct") is not None:
            sign = 1.0 if side == "long" else -1.0
            book["after_this_trade_btc_beta_pct"] = round(
                book["btc_beta_exposure_pct"] + sign * notional * beta / equity * 100, 1)
        out["portfolio"] = book
        if after > limit:
            line = "the arena's daily-loss line" if arena_rules else "the limit"
            warnings.append(
                f"If every stop filled together you would lose {after}% of "
                f"equity, past {line} of {limit:g}%. Size down or close "
                "something first.")
    if warnings:
        out["warning"] = " ".join(warnings)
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
    out = {
        "funding_pct_per_day": funding.get("pct_per_day"),
        "funding_pct_per_8h": funding.get("pct_per_8h"),
        "funding_vs_baseline": funding.get("vs_baseline"),
        "funding_percentile_30d": funding.get("percentile_30d"),
        # What the percentile really covers: under 30 days on a young listing.
        "funding_percentile_span_days": funding.get("percentile_span_days"),
        "funding_payer": funding.get("payer"),
        "basis_pct": p.get("basis_pct"),
        "crowd_long_pct": crowd.get("long_pct"),
        "top_traders_long_pct": (p.get("top_traders") or {}).get("long_pct"),
        # OI change beside the price change over the same 4h, 24h and 72h.
        "oi_deltas": (p.get("open_interest") or {}).get("deltas"),
        "oi_price_read": (p.get("oi_price_read") or {}).get("meaning"),
        "taker_flow": (p.get("taker_flow") or {}).get("reading"),
        "crowding": a.get("crowding"),
        "squeeze_risk": a.get("squeeze_risk"),
        "squeeze_reasoning": a.get("squeeze_reasoning"),
    }
    if p.get("stale"):
        out["stale"] = True
        out["data_age_s"] = p.get("data_age_s")
    return out


def _book_brief(symbol: str) -> dict:
    b = order_book(symbol, "futures")
    if b.get("error"):
        raise RuntimeError(b["error"].get("message", "no order book"))
    at = b.get("imbalance_read_at_pct")
    depth = b.get("depth") or []
    lead = next((x for x in depth if x.get("within_pct") == at), None)
    one = next((x for x in depth if x.get("within_pct") == 1.0), None)
    return {
        "mid": b.get("mid"),
        "spread_pct": b.get("spread_pct"),
        # Futures, or spot when futures does not reach 1% (said here).
        "depth_from": b.get("depth_from"),
        "imbalance": lead.get("imbalance") if lead else None,
        "imbalance_within_pct": at,
        "imbalance_1pct": one.get("imbalance") if one else None,
        "imbalance_read": b.get("read"),
        "biggest_bid_wall": (b.get("bid_walls") or [None])[0],
        "biggest_ask_wall": (b.get("ask_walls") or [None])[0],
    }


def _my_book(symbol: str) -> dict:
    """The caller's own position and orders on this coin, if any, and the
    wallet's open risk to stops and BTC-beta exposure across every coin."""
    from tradingview_mcp.core.arena import rules
    from tradingview_mcp.core.services import paper_store

    paper_store.select_wallet(None)
    wallet = paper_store.get_wallet()
    if wallet is None:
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
    try:
        _, arena = rules.current()
        limit = float(((arena or {}).get("rules") or {}).get("max_daily_loss_pct")
                      or _OPEN_RISK_LIMIT_PCT)
        equity = rules.wallet_equity() or float(wallet["cash"])
        out["open_risk"] = open_risk(equity, limit)
    except Exception:  # noqa: BLE001 - the per-coin view stands without it
        pass
    return out


def _macro_brief() -> dict:
    from datetime import datetime, timedelta, timezone

    from tradingview_mcp.core.services import calendar_service

    horizon = 48
    cal = calendar_service.upcoming(horizon, "High", ["USD"])
    if cal.get("error"):
        raise RuntimeError(cal["error"].get("message", "calendar unavailable"))
    out: Dict[str, Any] = {"next_high_impact_usd": cal.get("next"),
                           "warning": cal.get("warning")}
    # A release in the last two hours: the move it caused may still be running.
    recent = [e for e in cal.get("events") or [] if -2 <= e.get("in_hours", 99) < 0]
    if recent:
        out["just_released"] = {"title": recent[-1]["title"],
                                "hours_ago": abs(recent[-1]["in_hours"])}
    # The feed publishes a week at a time; over a weekend next week's file is
    # often missing, and "nothing found" must not read as "nothing scheduled".
    covers = cal.get("covers_until_utc")
    out["covers_until_utc"] = covers
    try:
        end = datetime.fromisoformat(covers) if covers else None
        if end is not None and end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        short = end is None or end < datetime.now(timezone.utc) + timedelta(hours=horizon)
    except (TypeError, ValueError):
        short = True
    if short:
        out["coverage_short"] = True
    if cal.get("stale"):
        out["stale"] = True
    return out


_RANGE_EDGE_PCT = 33  # a range trade fits from the lower (long) or upper (short) third


def _trend_check(tf: str, frame: dict, side: str) -> tuple:
    """``(result, detail)`` for one timeframe's trend against ``side``.

    Graded by direction (+DI/-DI, EMA50 slope, price vs EMA200), not by the
    ADX label alone: "transitioning" and "mixed" used to count against both
    sides. A range suits a trade only from the edge that fits it."""
    want, other = ("up", "down") if side == "long" else ("down", "up")
    regime = frame.get("regime")
    if regime is None:
        return "unknown", "no data"
    direction = frame.get("direction")
    if regime.startswith("ranging"):
        rng = (frame.get("range_50_bars") or {}).get("position_pct")
        if rng is None:
            return "neutral", f"{tf} is ranging"
        fits = rng <= _RANGE_EDGE_PCT if side == "long" else rng >= 100 - _RANGE_EDGE_PCT
        edge = "lower" if side == "long" else "upper"
        return ("pass" if fits else "neutral",
                f"{tf} is ranging, price at {rng:.0f}% of its 50-bar range"
                + (f": the {edge} third suits a {side}" if fits
                   else f"; a {side} fits from the {edge} third"))
    if direction:
        bits = [f"{tf} is {regime}, direction {direction}"]
        if frame.get("plus_di") is not None:
            bits.append(f"+DI {frame['plus_di']} / -DI {frame['minus_di']}")
        if frame.get("price_vs_ema200_pct") is not None:
            bits.append(f"{frame['price_vs_ema200_pct']:+}% vs EMA200")
        detail = ", ".join(bits)
        if want in direction:
            return "pass", detail + f": with a {side}"
        if other in direction:
            return "against", detail + f": against a {side}"
        return "neutral", detail
    # No direction fields (an older or partial row): fall back to the label.
    if f"trending {want}" in regime:
        return "pass", f"{tf} is {regime}"
    if f"trending {other}" in regime:
        return "against", f"{tf} is {regime}"
    return "neutral", f"{tf} is {regime}"


def trade_context(symbol: str, side: Optional[str] = None) -> dict:
    """Regime on three timeframes, the order book, perp positioning, the
    higher-timeframe levels and the caller's own exposure on one coin,
    gathered at once, plus the checks a trade on ``side`` should pass.
    Facts and checks, not a recommendation."""
    import concurrent.futures as cf
    import contextvars

    from tradingview_mcp.core.services.positioning_service import funding_cost_grade

    sym = _symbol(symbol)
    side = (side or "").lower() or None
    if side not in (None, "long", "short"):
        return make_error(ErrorCode.INVALID_PARAMETER, "side is 'long' or 'short'.")

    jobs = {
        "regime": lambda: market_regime(sym, ["1h", "4h", "1d"], levels=True),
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
        "regime": {tf: {k: f.get(k) for k in ("regime", "direction", "adx",
                                               "ema_alignment", "price_vs_ema200_pct",
                                               "ema50_slope_10_bars_pct",
                                               "atr_pct_of_price", "atr_percentile_200",
                                               "bollinger_width_percentile_200")}
                         | {"range_position_pct": (f.get("range_50_bars") or {}).get("position_pct")}
                   for tf, f in frames.items()},
        "regime_agreement": regime.get("agreement"),
        "levels": regime.get("levels"),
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
    stale = [f"{tf} candles" for tf, f in frames.items() if f.get("stale")]
    if (results.get("positioning") or {}).get("stale"):
        stale.append("positioning")
    if (results.get("macro") or {}).get("stale"):
        stale.append("macro calendar")
    if stale:
        out["stale_data"] = stale

    if side:
        checks = []

        def check(name: str, result: str, detail: str) -> None:
            checks.append({"check": name, "result": result, "detail": detail})

        for tf in ("4h", "1d"):
            check(f"{tf} trend", *_trend_check(tf, frames.get(tf) or {}, side))
        pos = results.get("positioning") or {}
        crowd = pos.get("crowding") or ""
        if crowd:
            against = (side == "long" and "LONG" in crowd) or (side == "short" and "SHORT" in crowd)
            check("crowd", "against" if against else "pass", f"positioning reads {crowd}"
                  + (": you would be joining the crowded side" if against else ""))
        per_8h = pos.get("funding_pct_per_8h")
        if per_8h is None and pos.get("funding_pct_per_day") is not None:
            per_8h = pos["funding_pct_per_day"] / 3
        if per_8h is not None:
            pctile = pos.get("funding_percentile_30d")
            payer = funding_cost_grade(per_8h, pctile)
            mine = "longs" if side == "long" else "shorts"
            span = pos.get("funding_percentile_span_days")
            days = f"{span:g} days" if span else "30 days"
            detail = (f"{per_8h:+.4f}% per 8h"
                      + (f", {pctile}th percentile of {days}" if pctile is not None else "")
                      + "; the exchange baseline is +0.0100%")
            if payer is None:
                check("funding", "neutral", detail + ": near baseline, no real cost either side")
            elif payer == mine:
                check("funding", "against", detail + ": a real cost to hold this side")
            else:
                check("funding", "pass", detail + ": the other side pays to hold")
        book = results.get("order_book") or {}
        reads = [v for v in (book.get("imbalance"), book.get("imbalance_1pct"))
                 if isinstance(v, (int, float))]
        if reads:
            leaning = [v if side == "long" else -v for v in reads]
            heavy = [x <= -0.15 for x in leaning]
            result = "against" if all(heavy) else "neutral" if any(heavy) else "pass"
            shown = f"imbalance {book['imbalance']:+.2f} within {book.get('imbalance_within_pct')}%" \
                if isinstance(book.get("imbalance"), (int, float)) else "imbalance"
            if isinstance(book.get("imbalance_1pct"), (int, float)):
                shown += f", {book['imbalance_1pct']:+.2f} within 1%"
            src = book.get("depth_from")
            check("order book", result, shown + (f" ({src} book)" if src else "")
                  + (": the near and wider book disagree" if result == "neutral" else ""))
        rng = (frames.get("1h") or {}).get("range_50_bars", {}).get("position_pct")
        if rng is not None:
            stretched = (side == "long" and rng > 90) or (side == "short" and rng < 10)
            check("entry location", "against" if stretched else "pass",
                  f"price is at {rng:.0f}% of its 50-bar 1h range"
                  + (": chasing an extended move" if stretched else ""))
        macro = results.get("macro")
        if macro is not None:
            nxt = macro.get("next_high_impact_usd")
            just = macro.get("just_released")
            if nxt is not None and 0 <= nxt["in_hours"] <= 6:
                check("macro calendar", "against", f"{nxt['title']} in {nxt['in_hours']} h: "
                      "a release this close can run a tight stop either way")
            elif just:
                check("macro calendar", "against", f"{just['title']} released "
                      f"{just['hours_ago']} h ago: the volatility after it may still be running")
            elif nxt is not None:
                check("macro calendar", "pass", f"{nxt['title']} in {nxt['in_hours']} h")
            elif macro.get("coverage_short"):
                check("macro calendar", "unknown", "the calendar covers only until "
                      f"{macro.get('covers_until_utc') or 'an unknown date'}: releases after "
                      "that are not known yet")
            else:
                check("macro calendar", "pass", "no high-impact USD release in the next 48 h")
        out["checks_for"] = side
        out["checks"] = checks
        out["checks_against"] = sum(1 for c in checks if c["result"] == "against")

    out["unavailable"] = unavailable or None
    out["as_of"] = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).isoformat(timespec="seconds")
    out["how_to_use"] = ("Checks are facts about the market against the side you "
                         "named, not a verdict: pass, against, neutral or unknown. "
                         "Size with position_size; every trade still needs a stop.")
    return out

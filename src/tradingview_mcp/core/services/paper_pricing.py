"""
Paper Pricing — real prices and honest fills for the simulated wallet.

The point of a practice wallet is to learn something transferable, so the
simulation has to be hard where the market is hard. Three decisions carry
most of that weight:

1. **Stops and targets settle against bar highs and lows, not against the
   price at the moment you happen to look.** A naive simulator only triggers
   a stop if the viewer checks while price is through it, which quietly
   deletes every stop-out that price recovered from — the most expensive
   lesson a beginner needs. Here, settling a position fetches the bars since
   it was last checked and asks whether the low (long) or high (short) ever
   reached the level — the level in force when each bar opened, so a stop
   moved today is never tested against yesterday's prices.

2. **When one bar contains both the stop and the target, the stop wins.**
   The bar does not record which came first, and assuming the favourable one
   would inflate every result. Ambiguous fills are counted and reported.

3. **Costs are charged.** Taker fees on entry and exit, and for futures the
   real funding payments over the holding period, read from Binance's funding
   history rather than guessed. A levered position held for days costs money
   to hold, and a simulator that ignores that teaches a strategy that does
   not exist.

Slippage is NOT modelled: fills land exactly on the level. Real stops slip,
especially in the cascades these tools are good at spotting, so a simulated
result is a best case on exit quality. Every result says so.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core.services import binance_service as bn

LONG = "long"
SHORT = "short"

# Finest kline interval whose per-request ceiling still spans the window.
# A coarser bar hides the order of events inside it, so the settler reports
# which resolution it used.
_INTERVAL_SPAN_MS = (
    ("1m", 60_000),
    ("5m", 300_000),
    ("15m", 900_000),
    ("1h", 3_600_000),
    ("4h", 14_400_000),
    ("1d", 86_400_000),
)
# Bars per request. Binance futures serves 1500; spot stops at 1000 whatever
# is asked, so asking spot for 1500 silently lost the oldest third of the
# window.
_MAX_BARS = 1500
_MAX_BARS_BY_MARKET = {"spot": 1000, "futures": _MAX_BARS}
# Up to this many requests of 1m bars before falling back to a coarser
# interval. Each position and order keeps a cursor, so a window this long
# only happens after an outage; normally a settle reads a few minutes.
_FINE_PAGES = 4
# Request sizes. Asking for exactly the bars needed made a new cache key on
# every settle tick (the count grew by one a minute), and the kline cache
# keeps every key; a few fixed sizes let ticks share one.
_LIMIT_STEPS = (100, 500)


def page_size(market: str) -> int:
    """Bars one kline request can return on this book."""
    return _MAX_BARS_BY_MARKET.get("spot" if market == "spot" else "futures",
                                   _MAX_BARS)


def interval_ms(interval: str) -> int:
    """Length of one bar of ``interval`` in milliseconds (1m if unknown)."""
    for name, step in _INTERVAL_SPAN_MS:
        if name == interval:
            return step
    return 60_000


def _request_size(needed: int, cap: int) -> int:
    for size in _LIMIT_STEPS:
        if needed <= size:
            return min(size, cap)
    return cap


class PriceUnavailable(RuntimeError):
    """No live price could be read for this instrument."""


def _f(value: Any) -> Optional[float]:
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def normalise_symbol(symbol: str) -> str:
    """The Binance pair a wallet symbol refers to. BTC means BTCUSDT."""
    from tradingview_mcp.core.utils.validators import crypto_pair

    return crypto_pair(symbol, "BINANCE")


def mark_price(symbol: str, market: str) -> Tuple[float, str]:
    """Live price for ``symbol``, plus the source that supplied it.

    Futures use Binance's own mark price — the number the exchange liquidates
    against — rather than the last trade, so a simulated liquidation triggers
    on the same input a real one would.

    Never a price from minutes ago (``stale_ok=False``): while Binance is
    paused or out of reach this raises ``BinanceUnavailable``, which callers
    report as a failure to retry, not as an unknown symbol.
    """
    sym = normalise_symbol(symbol)
    unreachable: Optional[Exception] = None
    if market == "futures":
        try:
            price = _f((bn.get_premium_index(sym, stale_ok=False) or {}).get("markPrice"))
            if price:
                return price, "Binance futures mark price"
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "transient", False):
                unreachable = exc
    for mkt, label in (("futures", "Binance futures last close"),
                       ("spot", "Binance spot last close")):
        if market == "spot" and mkt == "futures":
            continue  # a spot order should not be priced off the perp
        try:
            candles = bn.get_klines(sym, "1m", 2, mkt, stale_ok=False)
            if candles:
                price = candles[-1].get("close")
                if price:
                    return float(price), label
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "transient", False):
                unreachable = exc
            continue
    if unreachable is not None:
        raise unreachable
    raise PriceUnavailable(
        f"No live price for {sym} on {market}. Check the symbol lists on "
        "Binance (spot or perpetual)."
    )


def pick_interval(span_ms: int, market: str = "futures") -> Tuple[str, int]:
    """The finest interval that covers ``span_ms`` within one request."""
    cap = page_size(market)
    for name, step in _INTERVAL_SPAN_MS:
        if span_ms <= step * cap:
            return name, step
    return _INTERVAL_SPAN_MS[-1]


def bars_since(symbol: str, since_ms: int, market: str,
               now_ms: Optional[int] = None) -> Tuple[List[dict], str]:
    """Bars covering ``since_ms`` to now, with the interval used.

    Every bar that closes after ``since_ms`` is returned, so the one forming
    at that moment is included; the caller decides which part of it counts.
    1m bars are used whenever a few requests can cover the window (paging
    back from now); longer windows fall back to the finest interval one
    request covers. The newest bar is still forming and says so
    (``complete: False``).
    """
    import time as _time

    sym = normalise_symbol(symbol)
    end = now_ms if now_ms is not None else int(_time.time() * 1000)
    span = max(0, end - since_ms)
    bn_market = "spot" if market == "spot" else "futures"
    cap = page_size(bn_market)
    if span <= 60_000 * cap * _FINE_PAGES:
        interval, step = "1m", 60_000
        pages = _FINE_PAGES
    else:
        interval, step = pick_interval(span, bn_market)
        pages = 1
    needed = max(2, int(span // step) + 2)
    asked = _request_size(needed, cap)
    candles = bn.get_klines(sym, interval, asked, bn_market)
    page = candles
    for _ in range(pages - 1):
        if not page or len(page) < asked:
            break  # a short page: the listing starts there
        oldest = candles[0].get("open_ms")
        if oldest is None or oldest <= since_ms:
            break  # the window is covered
        missing = int((oldest - since_ms) // step) + 1
        asked = _request_size(missing, cap)
        page = bn.get_klines(sym, interval, asked, bn_market, end_ms=int(oldest) - 1)
        # An older page's last bar is marked forming by get_klines, but only
        # the newest bar of all is.
        older = [dict(c, complete=True) for c in page
                 if c.get("open_ms") is not None and c["open_ms"] < oldest]
        if not older:
            break
        candles = older + candles
    kept = [
        c for c in candles
        if c.get("open_ms") is not None and c["open_ms"] + step > since_ms
    ]
    return kept, interval


def funding_cost(symbol: str, side: str, notional: float,
                 opened_ms: int, closed_ms: int) -> Tuple[float, int]:
    """Funding paid (positive) or received (negative) over the holding period.

    Read from the real funding history rather than extrapolated from the
    current rate: funding moves, and a position held through a flip would
    otherwise be charged a cost it never paid. A long pays when the rate is
    positive; a short receives it.

    Returns ``(cost, payments_counted)``.
    """
    try:
        history = bn.get_funding_history(normalise_symbol(symbol), 100) or []
    except Exception:  # noqa: BLE001
        return 0.0, 0
    direction = 1.0 if side == LONG else -1.0
    total, counted = 0.0, 0
    for row in history:
        stamp = _f(row.get("fundingTime"))
        rate = _f(row.get("fundingRate"))
        if stamp is None or rate is None:
            continue
        if opened_ms <= stamp <= closed_ms:
            total += rate * notional * direction
            counted += 1
    return total, counted


def liquidation_price(side: str, entry: float, leverage: float) -> Optional[float]:
    """Price at which the position's loss equals its margin.

    A simplification, and a stated one: real exchanges liquidate earlier,
    at a maintenance margin that varies with position size and tier. This
    returns the zero-margin point, so a simulated position survives slightly
    longer than a real one would.
    """
    if not entry or not leverage or leverage <= 0:
        return None
    move = entry / leverage
    return entry - move if side == LONG else entry + move


def check_bar(bar: dict, side: str, stop_loss: Optional[float],
              take_profit: Optional[float],
              liquidation: Optional[float]) -> Optional[dict]:
    """Which exit, if any, one bar reached.

    The order of events inside a bar is unknown, so the unfavourable level
    is taken first: a stop beats a target. A stop and the liquidation price
    sit on the same side, though, and price passes the nearer one first: the
    stop fills unless the liquidation price is nearer, or the bar opened
    already through it.
    """
    high, low = bar.get("high"), bar.get("low")
    if high is None or low is None:
        return None
    long = side == LONG
    hit_liq = (
        liquidation is not None
        and ((long and low <= liquidation) or (not long and high >= liquidation))
    )
    hit_stop = (
        stop_loss is not None
        and ((long and low <= stop_loss) or (not long and high >= stop_loss))
    )
    hit_tp = (
        take_profit is not None
        and ((long and high >= take_profit) or (not long and low <= take_profit))
    )
    if hit_liq and hit_stop:
        opened = bar.get("open")
        liq_nearer = (liquidation >= stop_loss) if long else (liquidation <= stop_loss)
        gapped = opened is not None and (
            (long and opened <= liquidation) or (not long and opened >= liquidation)
        )
        if not liq_nearer and not gapped:
            hit_liq = False
    if hit_liq:
        return {"reason": "liquidated", "price": liquidation, "bar": bar,
                "ambiguous": bool(hit_tp)}
    if hit_stop:
        return {"reason": "stop_loss", "price": stop_loss, "bar": bar,
                "ambiguous": bool(hit_tp)}
    if hit_tp:
        return {"reason": "take_profit", "price": take_profit, "bar": bar,
                "ambiguous": False}
    return None


def scan_bars_for_exit(
    bars: List[dict],
    side: str,
    stop_loss: Optional[float],
    take_profit: Optional[float],
    liquidation: Optional[float],
) -> Optional[dict]:
    """First bar in which an exit level was reached, and which level it was.

    Levels here are fixed for every bar; the settler uses ``scan_dated``,
    which checks each bar against the level in force when it opened. Within
    a bar see ``check_bar``: ambiguous cases go against the trade, which is
    the right direction for a tool meant to teach.
    """
    for bar in bars:
        hit = check_bar(bar, side, stop_loss, take_profit, liquidation)
        if hit:
            return hit
    return None


def level_in_force(levels: List[dict], kind: str, at_ms: int) -> Optional[float]:
    """The ``kind`` level that applied to a bar opening at ``at_ms``.

    ``levels`` are dated rows (``kind``, ``price``, ``effective_ms``), oldest
    first; the latest one that took effect at or before the bar opened wins.
    None when no such level had been set yet.
    """
    price = None
    for row in levels:
        if row.get("kind") != kind:
            continue
        if row["effective_ms"] > at_ms:
            break
        price = row.get("price")
    return price


def scan_dated(bars: List[dict], side: str, levels: List[dict],
               liquidation: Optional[float], liquidation_from_ms: int,
               step_ms: int, settled_through_ms: Optional[int] = None,
               now_ms: Optional[int] = None) -> Tuple[Optional[dict], Optional[int]]:
    """Scan bars against levels that changed over time.

    Each bar is checked only against the stop and target in force when it
    opened, and against liquidation only once the position existed: a level
    set at 12:00:30 starts with the 12:01 bar, never with prices from before
    it existed. Bars that closed at or before ``settled_through_ms`` were
    checked by an earlier settle and are skipped.

    Returns ``(hit, settled_through)``: the first exit reached, or None, and
    the close time of the last complete bar checked (None if there was
    none). A bar still forming is checked but never counted as settled, so
    the rest of it is checked again next time.
    """
    import time as _time

    now = now_ms if now_ms is not None else int(_time.time() * 1000)
    rows = sorted(levels, key=lambda r: (r["effective_ms"], r.get("id") or 0))
    through: Optional[int] = None
    still_forming = False
    for bar in sorted((b for b in bars if b.get("open_ms") is not None),
                      key=lambda b: b["open_ms"]):
        opened = int(bar["open_ms"])
        closes = opened + step_ms
        if settled_through_ms is not None and closes <= settled_through_ms:
            continue
        hit = check_bar(
            bar, side,
            level_in_force(rows, "stop_loss", opened),
            level_in_force(rows, "take_profit", opened),
            liquidation if opened >= liquidation_from_ms else None,
        )
        if hit:
            return hit, through
        if bar.get("complete", True) is False or closes > now:
            still_forming = True
        if not still_forming:
            through = closes
    return None, through


def scan_bars_for_fill(bars: List[dict], side: str,
                       limit_price: float) -> Optional[dict]:
    """First bar in which a resting limit order would have been reached.

    A buy rests below the market and is reached when a bar's low trades down
    to it; a sell rests above and is reached when a bar's high trades up.

    Note the asymmetry with ``scan_bars_for_exit``. Treating a touch as a
    fill makes a STOP pessimistic — it counts you out of trades that
    recovered. The same rule makes a LIMIT optimistic: in a real book you sit
    behind the orders already resting at that price, and a level that is
    merely tagged often fills nobody. Every result that uses this says so.
    """
    for bar in bars:
        high, low = bar.get("high"), bar.get("low")
        if high is None or low is None:
            continue
        reached = (low <= limit_price) if side == LONG else (high >= limit_price)
        if reached:
            return {"price": limit_price, "bar": bar}
    return None


def position_pnl(side: str, entry: float, exit_price: float,
                 quantity: float) -> float:
    """PnL in quote currency. Quantity is in base units, so leverage is
    already expressed in the size rather than applied again here."""
    move = (exit_price - entry) if side == LONG else (entry - exit_price)
    return move * quantity

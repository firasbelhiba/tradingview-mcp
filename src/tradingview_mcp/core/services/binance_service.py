"""
Binance Service — positioning feeds and OHLC candles.

Two jobs, both over Binance's public API with no key:

  * **Positioning** (futures only): funding, open interest, the long/short
    splits and taker flow. TradingView's scanner cannot supply these —
    ``funding_rate`` and ``open_interest`` come back null even for perp
    tickers like ``BINANCE:BTCUSDT.P`` that otherwise resolve.
  * **Candles**: native OHLC klines at every interval this server supports,
    from the futures book first and the spot book second.

Measured against TradingView's 4h bars, Binance klines land within 0.01-0.05%
where the old Yahoo path was 0.10-0.11% out, and they need no resampling.
Coverage is the trade-off: of KuCoin's 1,006 symbols only 326 (32%) list on
Binance at all, so callers keep a fallback for the long tail.

No API key: every endpoint used here is public and unauthenticated.

Resilience mirrors the TradingView layer rather than reinventing it: a short
fresh cache, bounded retries with jittered backoff, a stale-while-error
fallback so a blip serves the last good answer instead of failing, and the
proxy opener the rest of the package already uses when a direct call is
blocked.

The cache is bounded. The server runs for weeks, and every settle of an open
paper position used to add a new entry of up to 1,500 klines (about a
megabyte) that nothing ever removed. Now an entry older than the stale window
is dropped whenever one is added, and past a cap on entries or rows the least
recently used go first. History pages (``endTime`` requests) are not cached
at all: each is read once by a backtest and never again.

Binance answers 429 when a client runs hot and 418 when it bans the IP for
having ignored the 429s. Either one now stops every call from this module
until the time its ``Retry-After`` header gives (a short default when it has
none): the stale cache answers meanwhile, or the call fails at once. A call
already waiting to retry checks again before it goes out, so none slips
through. Calls also pause until the next minute when the used weight Binance
reports gets close to its limit, so the 429 should not come at all; that
pause only holds back calls that can make do with an older answer. A price
to fill a paper trade at is never served stale (``stale_ok=False``): that
pause does not hold it back, and while Binance refuses it fails, so the
caller can try again.

Environment:
  TRADINGVIEW_MCP_BINANCE_CACHE_TTL   default 60    (seconds, fresh cache)
  TRADINGVIEW_MCP_BINANCE_STALE_TTL   default 1800  (30 min, fallback cache)
  TRADINGVIEW_MCP_BINANCE_RETRIES     default 2
  TRADINGVIEW_MCP_BINANCE_CACHE_ROWS  default 40000 (rows kept across entries)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core.errors import ErrorCode, make_error

_BASE = "https://fapi.binance.com"      # USD-M futures
_SPOT_BASE = "https://api.binance.com"  # spot
_UA = "tradingview-mcp/0.9.0 positioning"
_TIMEOUT = 15

# Candle intervals. Every timeframe this server supports maps to a NATIVE
# Binance interval, so candles need no resampling — unlike the Yahoo path,
# which serves 1h and 1d only and had to build 4h bars itself.
_KLINE_INTERVAL = {
    # 1m and 3m matter even though no tool exposes them as a timeframe: the
    # paper-trading settler picks the finest interval that covers a position's
    # age, so a position opened seconds ago asks for 1m bars. Leaving them out
    # made every freshly opened position unsettleable until it aged past 25
    # hours, and broke the spot price fallback, which reads 1m klines.
    "1m": "1m", "3m": "3m",
    "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "2h": "2h",
    "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1d", "1D": "1d", "3d": "3d", "1w": "1w", "1W": "1w", "1M": "1M",
}
_MAX_KLINES = 1500  # Binance's per-request ceiling

# Binance's data endpoints accept their own period vocabulary. Our timeframe
# strings differ in case ("1D" vs "1d"), and the sub-5m intervals this server
# supports have no equivalent, so they round up to the nearest available.
_PERIOD_MAP = {
    "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "2h": "2h",
    "4h": "4h", "6h": "6h", "12h": "12h", "1d": "1d", "1D": "1d",
    "1W": "1d", "1M": "1d",
}

# Funding is quoted per funding interval, not per day. Binance pays most
# perps every 8 hours but some every 4, and the interval is not published on
# the premiumIndex response — it is inferred from the funding history's
# timestamps so the annualised figure is right for the symbol in hand.
_DEFAULT_FUNDING_INTERVAL_H = 8.0

# Interpretation thresholds live in positioning_service, which owns the
# verdicts. This module only fetches.

# Insertion order doubles as recency: a hit moves its entry to the end, so the
# front holds the least recently used and is what goes first past a cap.
_cache: "OrderedDict[Tuple, Tuple[float, Any]]" = OrderedDict()
_cache_lock = Lock()
_CACHE_MAX_ENTRIES = 512
# Rows stand in for size: one kline row costs about 750 bytes once parsed, so
# the default 40,000 is roughly 30 MB at worst, on a container with 400 MiB.
_CACHE_MAX_ROWS = 40_000


def _ttl(name: str, default: str) -> float:
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except ValueError:
        return float(default)


def _max_rows() -> int:
    try:
        return max(1, int(os.environ.get("TRADINGVIEW_MCP_BINANCE_CACHE_ROWS",
                                         _CACHE_MAX_ROWS)))
    except ValueError:
        return _CACHE_MAX_ROWS


def _rows(value: Any) -> int:
    """How many rows an answer holds: klines, symbols, tickers, book levels."""
    if isinstance(value, (list, tuple)):
        return max(1, len(value))
    if isinstance(value, dict):
        return max(1, sum(len(v) for v in value.values() if isinstance(v, list)))
    return 1


def _cache_get(key: Tuple, allow_stale: bool = False) -> Optional[Any]:
    fresh = _ttl("TRADINGVIEW_MCP_BINANCE_CACHE_TTL", "60")
    stale = _ttl("TRADINGVIEW_MCP_BINANCE_STALE_TTL", "1800")
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
    if not hit:
        return None
    ts, value = hit
    age = time.time() - ts
    if age <= fresh:
        return value
    if allow_stale and age <= stale:
        return value
    return None


def _cache_put(key: Tuple, value: Any) -> None:
    """Store an answer, then trim: first what is too old to be served even
    stale, then the least recently used until both caps hold."""
    now = time.time()
    keep_for = max(_ttl("TRADINGVIEW_MCP_BINANCE_CACHE_TTL", "60"),
                   _ttl("TRADINGVIEW_MCP_BINANCE_STALE_TTL", "1800"))
    max_rows = _max_rows()
    with _cache_lock:
        for old in [k for k, (ts, _) in _cache.items() if now - ts > keep_for]:
            del _cache[old]
        _cache[key] = (now, value)
        _cache.move_to_end(key)
        rows = sum(_rows(v) for _, v in _cache.values())
        # The entry just stored always stays, even when it alone is over.
        while len(_cache) > 1 and (len(_cache) > _CACHE_MAX_ENTRIES
                                   or rows > max_rows):
            _, (_, dropped) = _cache.popitem(last=False)
            rows -= _rows(dropped)


class BinanceUnavailable(RuntimeError):
    """Binance could not be reached, or answered with an error status.

    ``transient`` is True when trying again later may work: a pause, the
    network, a 5xx. It is False when Binance refused the request itself
    (a 4xx such as an unknown symbol)."""

    def __init__(self, message: str, transient: bool = True):
        super().__init__(message)
        self.transient = transient


def _is_transient(exc: Optional[BaseException]) -> bool:
    """False only for a refusal of the request itself (4xx, not 418/429)."""
    if isinstance(exc, urllib.error.HTTPError):
        return not (400 <= exc.code < 500 and exc.code not in (418, 429))
    return True


# ── Rate limits ───────────────────────────────────────────────────────────────
# One pause for the whole module: Binance limits by IP, so after a 429 every
# further call from this process makes it worse, whoever makes it.

_block_lock = Lock()
_blocked_until = 0.0          # Binance refused (429/418): no call goes out before this
_block_reason = ""
# Weight near the limit: until this, only calls that cannot use an older
# answer go out (Binance has refused nothing yet).
_soft_until = 0.0
_soft_reason = ""
_COOL_DOWN_S = {429: 60.0, 418: 120.0}   # when Retry-After is missing
_MAX_COOL_DOWN_S = 3 * 86_400.0          # Binance bans last 2 minutes to 3 days
_WEIGHT_LIMIT = {_BASE: 2400, _SPOT_BASE: 6000}   # request weight per minute
_WEIGHT_PAUSE_AT = 0.9
_last_weight: Dict[str, int] = {}


def _say(line: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"{stamp} [binance] {line}", file=sys.stderr, flush=True)


def _block(seconds: float, reason: str, hard: bool = True) -> None:
    """Pause calls to Binance for ``seconds``. ``hard``: Binance refused, so
    nothing goes out. Not hard: only calls that may be served an older
    answer wait."""
    global _blocked_until, _block_reason, _soft_until, _soft_reason
    seconds = max(1.0, min(float(seconds), _MAX_COOL_DOWN_S))
    until = time.time() + seconds
    with _block_lock:
        if hard:
            if until <= _blocked_until:
                return
            _blocked_until, _block_reason = until, reason
        else:
            if until <= max(_soft_until, _blocked_until):
                return
            _soft_until, _soft_reason = until, reason
    _say(f"{reason}: no calls to Binance for {seconds:.0f} s" if hard else
         f"{reason}: calls that can use an older answer wait {seconds:.0f} s")


def _wait_for(stale_ok: bool) -> Tuple[float, str]:
    """Seconds a call must wait before it may go out, and why; 0 if now.

    A call that may not be served stale (a price to fill at, the order book)
    waits only while Binance refuses; the weight pause does not hold it."""
    now = time.time()
    with _block_lock:
        hard = _blocked_until - now
        soft = (_soft_until - now) if stale_ok else 0.0
        if hard <= 0 and soft <= 0:
            return 0.0, ""
        return max(hard, soft), (_block_reason if hard > 0 else _soft_reason)


def blocked_for() -> float:
    """Seconds left before every call to Binance is allowed again; 0 when
    none waits."""
    now = time.time()
    with _block_lock:
        return max(0.0, _blocked_until - now, _soft_until - now)


def _retry_after(headers: Any, code: int) -> float:
    raw = None
    try:
        raw = headers.get("Retry-After") if headers is not None else None
    except Exception:  # noqa: BLE001 - a header we cannot read is a missing one
        raw = None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        seconds = 0.0
    return seconds if seconds > 0 else _COOL_DOWN_S.get(code, 60.0)


def _note_weight(base: str, resp: Any) -> None:
    """Pause until the next minute when the weight used nears the limit."""
    try:
        used = int(resp.headers.get("X-MBX-USED-WEIGHT-1M"))
    except Exception:  # noqa: BLE001 - absent or odd: nothing to act on
        return
    _last_weight[base] = used
    limit = _WEIGHT_LIMIT.get(base)
    if limit and used >= limit * _WEIGHT_PAUSE_AT:
        # Not a refusal: answers that can be a little old come from the
        # cache until the minute turns, which leaves the rest of the weight
        # for prices that must be fresh.
        _block(61.0 - time.time() % 60.0,
               f"used weight {used} of {limit} this minute", hard=False)


def cache_stats() -> Dict[str, Any]:
    """What the cache and the rate limiter hold now, for a status report."""
    with _cache_lock:
        entries = len(_cache)
        rows = sum(_rows(v) for _, v in _cache.values())
    wait, reason = _wait_for(stale_ok=True)
    return {
        "entries": entries,
        "rows": rows,
        "max_entries": _CACHE_MAX_ENTRIES,
        "max_rows": _max_rows(),
        "paused_for_s": round(wait) if wait else 0,
        "pause_reason": reason or None,
        # True while Binance itself refuses: then even fresh prices fail.
        "refused": _wait_for(stale_ok=False)[0] > 0,
        "last_used_weight": dict(_last_weight),
    }


def _fetch(path: str, params: Optional[Dict[str, Any]] = None,
           base: Optional[str] = None, stale_ok: bool = True,
           cache: bool = True) -> Any:
    """GET a public endpoint, with cache, retries and a stale fallback.

    ``base`` selects the futures host (default) or the spot host; it is part
    of the cache key, so the same path on both books cannot collide.
    ``cache=False`` neither reads nor stores the answer: for one-off reads,
    like history pages, that would only crowd out what is read again.
    ``stale_ok=False`` never serves an older answer, and is not held back
    by the weight pause, only by a refusal from Binance (429/418).
    """
    base = base or _BASE
    query = "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
    url = f"{base}{path}" + (f"?{query}" if query else "")
    key = ("binance", base, path, query)

    if cache:
        cached = _cache_get(key)
        if cached is not None:
            return cached

    def stale_or(message: str, cause: Optional[BaseException] = None,
                 transient: bool = True) -> Any:
        # Serve the last good answer rather than failing outright: positioning
        # from a few minutes ago still beats nothing.
        stale = _cache_get(key, allow_stale=True) if (stale_ok and cache) else None
        if stale is not None:
            return stale
        raise BinanceUnavailable(message, transient=transient) from cause

    try:
        retries = max(0, int(os.environ.get("TRADINGVIEW_MCP_BINANCE_RETRIES", "2")))
    except ValueError:
        retries = 2

    last_exc: Optional[BaseException] = None
    for attempt in range(retries + 1):
        if attempt:
            # Jittered backoff for blips. A 429 or 418 never gets here: it
            # stops the loop and pauses the whole module instead.
            time.sleep(min(8.0, 1.0 * (2 ** (attempt - 1))) * (0.8 + 0.4 * random.random()))
        for opener in _openers():
            # Checked before every request, not once: another call may have
            # been refused while this one slept between retries.
            wait, reason = _wait_for(stale_ok)
            if wait:
                return stale_or(f"{path}: calls to Binance are paused ({reason}); "
                                f"they resume in {wait:.0f} s")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": _UA})
                with opener(req, timeout=_TIMEOUT) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    _note_weight(base, resp)
                if cache:
                    _cache_put(key, payload)
                return payload
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (418, 429):
                    _block(_retry_after(exc.headers, exc.code), f"HTTP {exc.code}")
                    return stale_or(f"{path}: Binance asked this server to slow "
                                    f"down (HTTP {exc.code}); calls resume in "
                                    f"{_wait_for(False)[0]:.0f} s", exc)
            except Exception as exc:  # noqa: BLE001 - retried below
                last_exc = exc

    return stale_or(f"{path} failed: {last_exc}", last_exc,
                    transient=_is_transient(last_exc))


def _openers():
    """Direct first, then the package's proxy opener if one is configured."""
    yield urllib.request.urlopen
    try:
        from tradingview_mcp.core.services.proxy_manager import (
            build_opener_with_proxy,
            is_proxy_configured,
        )
        if is_proxy_configured():
            yield build_opener_with_proxy(_UA).open
    except Exception:
        return


# ── Symbol resolution ─────────────────────────────────────────────────────────

def binance_period_for(period: str) -> Optional[str]:
    """Translate one of this server's timeframes to Binance's vocabulary.

    Returns None when there is no equivalent, so callers can report the
    supported set rather than silently sampling a different interval.
    """
    if not period:
        return None
    return _PERIOD_MAP.get(period) or _PERIOD_MAP.get(period.lower())


def supported_periods() -> List[str]:
    return sorted(set(_PERIOD_MAP))


def perpetual_symbols() -> List[str]:
    """Every PERPETUAL contract symbol listed on Binance futures."""
    key = ("binance", "perp-universe")
    cached = _cache_get(key, allow_stale=True)
    if cached is not None:
        return cached
    info = _fetch("/fapi/v1/exchangeInfo")
    syms = sorted(
        s["symbol"] for s in info.get("symbols", [])
        if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
    )
    _cache_put(key, syms)
    return syms


def perp_symbol_for(symbol: str) -> str:
    """Map a pair symbol to its Binance perpetual symbol.

    USDT pairs map straight through (``BTCUSDT`` spot and perp share a name).
    An exchange prefix is stripped. Nothing is invented: whether the result
    actually lists as a perp is checked by the caller against
    ``perpetual_symbols()``, because most pairs have no perpetual market.
    """
    from tradingview_mcp.core.utils.validators import crypto_pair

    # A coin's bare name means its USDT pair: BTC is BTCUSDT here too.
    return crypto_pair(symbol, "BINANCE")


# ── Candles ───────────────────────────────────────────────────────────────────

def kline_interval_for(timeframe: str) -> Optional[str]:
    """Translate one of this server's timeframes to a Binance kline interval."""
    if not timeframe:
        return None
    return _KLINE_INTERVAL.get(timeframe) or _KLINE_INTERVAL.get(timeframe.lower())


def kline_timeframes() -> List[str]:
    return sorted(set(_KLINE_INTERVAL))


def _request_limit(limit: int) -> int:
    """The ``limit`` to ask Binance for: the top of the limit's weight band.

    Binance futures charges klines by band (under 100 bars: 1, under 500: 2,
    up to 1000: 5, above: 10), so asking for the top of the band costs the
    same weight. It also gives one cache key per band instead of one per bar
    count: the paper-trading settler asks for one bar more each minute a
    position stays open, and used to leave a new entry behind every pass.
    """
    if limit < 100:
        return limit
    if limit < 500:
        return 499
    if limit <= 1000:
        return 1000
    return _MAX_KLINES


def spot_symbols() -> List[str]:
    """Every spot symbol currently TRADING on Binance."""
    key = ("binance", "spot-universe")
    cached = _cache_get(key, allow_stale=True)
    if cached is not None:
        return cached
    info = _fetch("/api/v3/exchangeInfo", base=_SPOT_BASE)
    syms = sorted(
        s["symbol"] for s in info.get("symbols", [])
        if s.get("status") == "TRADING"
    )
    _cache_put(key, syms)
    return syms


def get_klines(symbol: str, timeframe: str = "4h", limit: int = 500,
               market: str = "futures", end_ms: Optional[int] = None,
               stale_ok: bool = True) -> List[dict]:
    """Native OHLC candles for ``symbol``.

    Returns oldest-first dicts shaped like the rest of the package's candles
    (``date``/``open``/``high``/``low``/``close``/``volume``), so the
    indicator helpers take them unchanged.

    The final candle is the one still forming — deliberate, since the scans
    want the current bar — and carries ``complete: False``.

    ``stale_ok=False`` for a price to trade at: never an answer older than
    the fresh cache (see ``_fetch``).
    """
    interval = kline_interval_for(timeframe)
    if not interval:
        raise ValueError(
            f"timeframe {timeframe!r} has no Binance kline interval; "
            f"supported: {', '.join(kline_timeframes())}"
        )
    base, path = (
        (_SPOT_BASE, "/api/v3/klines") if market == "spot" else (_BASE, "/fapi/v1/klines")
    )
    limit = max(2, min(int(limit), _MAX_KLINES))
    params: Dict[str, Any] = {"symbol": symbol, "interval": interval,
                              "limit": _request_limit(limit)}
    if end_ms is not None:
        params["endTime"] = int(end_ms)
    # A history page (endTime) is read once by a backtest: caching it only
    # pushed out what is read again, at up to a megabyte a page.
    raw = _fetch(path, params, base=base, cache=end_ms is None, stale_ok=stale_ok)
    if not isinstance(raw, list):
        raise BinanceUnavailable(f"unexpected klines payload for {symbol}")
    # The request may have asked for more (see _request_limit); the newest
    # ``limit`` bars are exactly what a request for ``limit`` would return.
    raw = raw[-limit:]

    out: List[dict] = []
    for i, k in enumerate(raw):
        try:
            open_ms = int(k[0])
            out.append({
                "date": time.strftime(
                    "%Y-%m-%d %H:%M", time.gmtime(open_ms / 1000.0)
                ),
                # Kept alongside the formatted date because the paper-trading
                # settler compares bar times against a position's open
                # timestamp, and the "%Y-%m-%d %H:%M" string has already lost
                # the precision that comparison needs.
                "open_ms": open_ms,
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "complete": i < len(raw) - 1,
            })
        except (IndexError, TypeError, ValueError):
            continue
    return out


def fetch_candles(symbol: str, timeframe: str = "4h",
                  limit: int = 500) -> Tuple[List[dict], str]:
    """Candles for ``symbol`` from the futures book, else the spot book.

    Futures first because it tracks TradingView's reference most closely
    (measured at 0.01-0.02% versus 0.01-0.06% for spot), and because more of
    the liquid universe lists there. Returns ``(candles, source_label)``;
    raises ``BinanceUnavailable`` when the symbol is on neither book, which is
    the caller's cue to fall back to another provider.
    """
    attempts = []
    try:
        if symbol in set(perpetual_symbols()):
            attempts.append(("futures", "Binance USD-M futures klines"))
    except Exception:
        pass
    try:
        if symbol in set(spot_symbols()):
            attempts.append(("spot", "Binance spot klines"))
    except Exception:
        pass

    last: Optional[BaseException] = None
    for market, label in attempts:
        try:
            candles = get_klines(symbol, timeframe, limit, market)
            if candles:
                return candles, label
        except Exception as exc:  # noqa: BLE001 - try the next book
            last = exc

    raise BinanceUnavailable(
        f"{symbol} is not listed on Binance futures or spot"
        + (f" ({last})" if last else "")
    )


def fetch_history(symbol: str, timeframe: str, bars: int,
                  max_bars: int = 20_000) -> Tuple[List[dict], str]:
    """More candles than one request allows: pages back in time.

    Same books and order as ``fetch_candles`` (oldest first, the last bar
    still forming). Stops early when the coin's listing is reached, so the
    result can be shorter than asked.
    """
    bars = max(2, min(int(bars), max_bars))
    candles, label = fetch_candles(symbol, timeframe, min(bars, _MAX_KLINES))
    market = "spot" if "spot" in label else "futures"
    while len(candles) < bars and candles:
        oldest = candles[0].get("open_ms")
        if oldest is None:
            break
        page = get_klines(symbol, timeframe, min(bars - len(candles), _MAX_KLINES),
                          market, end_ms=int(oldest) - 1)
        page = [dict(c, complete=True) for c in page if c.get("open_ms", oldest) < oldest]
        if not page:
            break
        candles = page + candles
    return candles, label


# ── Raw reads ─────────────────────────────────────────────────────────────────

def get_premium_index(symbol: str, stale_ok: bool = True) -> dict:
    """Mark price and funding. ``stale_ok=False`` for a price to trade at."""
    return _fetch("/fapi/v1/premiumIndex", {"symbol": symbol}, stale_ok=stale_ok)


def get_open_interest(symbol: str) -> dict:
    return _fetch("/fapi/v1/openInterest", {"symbol": symbol})


def get_open_interest_history(symbol: str, period: str = "4h", limit: int = 30) -> list:
    return _fetch(
        "/futures/data/openInterestHist",
        {"symbol": symbol, "period": period, "limit": limit},
    )


def get_funding_history(symbol: str, limit: int = 10) -> list:
    return _fetch("/fapi/v1/fundingRate", {"symbol": symbol, "limit": limit})


def get_global_long_short(symbol: str, period: str = "4h", limit: int = 1) -> list:
    return _fetch(
        "/futures/data/globalLongShortAccountRatio",
        {"symbol": symbol, "period": period, "limit": limit},
    )


def get_top_trader_positions(symbol: str, period: str = "4h", limit: int = 1) -> list:
    return _fetch(
        "/futures/data/topLongShortPositionRatio",
        {"symbol": symbol, "period": period, "limit": limit},
    )


def get_taker_flow(symbol: str, period: str = "4h", limit: int = 1) -> list:
    return _fetch(
        "/futures/data/takerlongshortRatio",
        {"symbol": symbol, "period": period, "limit": limit},
    )


def get_depth(symbol: str, market: str = "futures", limit: int = 500) -> dict:
    """The order book. Never served stale: a book from minutes ago is wrong."""
    if market == "spot":
        return _fetch("/api/v3/depth", {"symbol": symbol, "limit": limit},
                      base=_SPOT_BASE, stale_ok=False)
    return _fetch("/fapi/v1/depth", {"symbol": symbol, "limit": limit},
                  stale_ok=False)


def get_ticker_24h(symbol: str) -> dict:
    return _fetch("/fapi/v1/ticker/24hr", {"symbol": symbol})


# ── Bulk reads (no symbol parameter = the whole board, one request) ───────────

def get_premium_index_all() -> list:
    """Funding and mark price for every perpetual, in ONE request (~945)."""
    payload = _fetch("/fapi/v1/premiumIndex")
    return payload if isinstance(payload, list) else [payload]


def get_ticker_24h_all() -> list:
    """24h change and quote volume for every symbol, in ONE request (~804)."""
    payload = _fetch("/fapi/v1/ticker/24hr")
    return payload if isinstance(payload, list) else [payload]


def funding_intervals() -> Dict[str, float]:
    """Funding interval in hours per symbol.

    ``/fapi/v1/fundingInfo`` lists only symbols with NON-DEFAULT settings, and
    that turns out to be most of the board: 820 of ~945 perps settle every 4
    hours, not 8. Annualising everything at 8h would therefore halve the real
    cost of carry for the majority of symbols. Anything absent from the list
    uses the 8h default.
    """
    key = ("binance", "funding-intervals")
    cached = _cache_get(key)
    if cached is not None:
        return cached
    out: Dict[str, float] = {}
    try:
        for row in _fetch("/fapi/v1/fundingInfo") or []:
            hours = row.get("fundingIntervalHours")
            if row.get("symbol") and hours:
                out[row["symbol"]] = float(hours)
    except Exception:
        return {}  # callers fall back to the 8h default
    _cache_put(key, out)
    return out


# ── Helpers ───────────────────────────────────────────────────────────────────

def _f(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def infer_funding_interval_hours(history: List[dict]) -> float:
    """Hours between funding payments, read from the history's timestamps.

    Binance pays most perps every 8 hours and some every 4, and the interval
    is not on the premiumIndex response. Annualising with a hardcoded 8 would
    understate a 4-hour symbol's cost by half, so it is measured instead.
    """
    stamps = sorted(
        t for t in (_f(h.get("fundingTime")) for h in history or []) if t
    )
    if len(stamps) < 2:
        return _DEFAULT_FUNDING_INTERVAL_H
    gaps = [(b - a) / 3_600_000.0 for a, b in zip(stamps, stamps[1:]) if b > a]
    if not gaps:
        return _DEFAULT_FUNDING_INTERVAL_H
    gaps.sort()
    median_gap = gaps[len(gaps) // 2]
    # Snap to the intervals Binance actually uses; a clock skew or a missed
    # payment shouldn't produce a 7.4-hour "interval".
    return min((1.0, 2.0, 4.0, 8.0), key=lambda cand: abs(cand - median_gap))

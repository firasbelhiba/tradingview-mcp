"""
Derivatives and on-chain context from free, keyless public sources.

Four compact reads, each built for an agent that pays per token: a one-line
``read``, the numbers behind it, ``as_of``, a status per source, and
``unavailable_sources`` naming any feed that failed (a failed feed is never
reported as a zero).

  * ``options_snapshot``: Deribit's public API. DVOL (Deribit's 30-day
    implied-volatility index) with its 7d/30d change and 1-year percentile,
    open interest by expiry, put/call ratio, max pain and the move priced into
    the nearest major expiry, and a 25-delta skew estimated from mark IVs.
  * ``stablecoin_flows``: DefiLlama's stablecoins API. USD stablecoin supply,
    its 1d/7d/30d change, the issuers that moved, and supply per chain.
  * ``btc_dominance_trend``: CoinGecko's free ``/global`` and ``/coins/markets``
    (no key) for dominance, Binance spot klines (via binance_service, read
    only) for ETH/BTC and SOL/BTC.
  * ``chain_activity``: mempool.space's public API for Bitcoin fees, backlog
    and the next difficulty adjustment.

Every endpoint is documented and served to anonymous clients. Requests carry
a generic User-Agent, a short timeout, and go through one bounded cache: a
fresh window per source, a stale copy served (and flagged) for up to
``_STALE_S`` past that window while a source is failing, and a per-host pause
after an error or a 429 so a struggling source is not hammered. Parsed results are cached, never the raw payloads: Deribit's
USDC option book alone is 1.7 MB of JSON.

Each number is labelled measured or estimated in the result's ``basis``.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from tradingview_mcp.core.errors import ErrorCode, make_error
from tradingview_mcp.core.services import binance_service

_UA = "tradingview-mcp/1.0 (+https://github.com/firasbelhiba/tradingview-mcp)"
_TIMEOUT = 10

_DERIBIT = "https://www.deribit.com/api/v2/public"
_LLAMA_STABLES = "https://stablecoins.llama.fi/stablecoins?includePrices=true"
_CG = "https://api.coingecko.com/api/v3"
_MEMPOOL = "https://mempool.space/api"

# How long an answer is fresh, per source (seconds).
_TTL = {
    "deribit_book": 120.0,
    "deribit_dvol": 300.0,
    "deribit_hv": 600.0,
    "llama": 1800.0,
    "cg": 600.0,
    "mempool": 60.0,
}
_STALE_S = 1800.0          # a failed source may be answered this long past its fresh window
_ERROR_BACKOFF_S = 60.0    # pause a host this long after an error
_RATE_BACKOFF_S = 300.0    # and this long after a 429/418/403 with no Retry-After
_MAX_BACKOFF_S = 3600.0
_CACHE_MAX = 32

_cache: "OrderedDict[Tuple, Tuple[float, Any]]" = OrderedDict()
_backoff: Dict[Any, Tuple[float, str]] = {}   # host or cache key -> (until, why)
_lock = threading.Lock()


class SourceError(RuntimeError):
    """A feed that could not be read, with a short reason for the caller."""


def _http_get(url: str) -> Any:
    """GET ``url`` and parse JSON. The only function here that touches the
    network, so tests replace it."""
    req = urllib.request.Request(
        url, headers={"User-Agent": _UA, "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - fixed https hosts
        return json.loads(resp.read().decode("utf-8"))


def _retry_after(exc: urllib.error.HTTPError) -> float:
    try:
        value = float((exc.headers or {}).get("Retry-After") or 0)
    except (TypeError, ValueError):
        value = 0.0
    return min(_MAX_BACKOFF_S, value if value > 0 else _RATE_BACKOFF_S)


def reset_cache() -> None:
    """Forget every cached answer and pause (tests, and a manual refresh)."""
    with _lock:
        _cache.clear()
        _backoff.clear()


def _fetch(key: Tuple, url: str, ttl: float,
           parse: Callable[[Any], Any] = lambda x: x,
           now: Optional[float] = None) -> Tuple[Any, Optional[float]]:
    """``(parsed, stale_age_s)``: a fresh answer has ``stale_age_s`` None.

    Raises :class:`SourceError` when the source failed and no copy is left
    inside the stale window, which runs ``_STALE_S`` past the end of the
    fresh one (the age reported is still counted from the fetch).
    """
    now = time.time() if now is None else now
    # A rate limit pauses the whole host; any other failure pauses only the
    # endpoint that failed, so one broken URL does not silence its neighbours.
    host = urllib.parse.urlparse(url).netloc
    with _lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] <= ttl:
            _cache.move_to_end(key)
            return hit[1], None
        # The pauses as they stand before sending: a success lifts only these,
        # never one an overlapping request set while this one was in flight.
        host_pause, key_pause = _backoff.get(host), _backoff.get(key)
        retry_at, why = max(host_pause or (0.0, ""), key_pause or (0.0, ""))

    def stale_or_raise(reason: str) -> Tuple[Any, Optional[float]]:
        if hit is not None and now - hit[0] <= ttl + _STALE_S:
            return hit[1], now - hit[0]
        raise SourceError(reason)

    if now < retry_at:
        return stale_or_raise(f"{why}; paused {retry_at - now:.0f}s more")
    try:
        parsed = parse(_http_get(url))
    except urllib.error.HTTPError as exc:
        rate = exc.code in (403, 418, 429)
        reason = f"HTTP {exc.code}"
        with _lock:
            if rate:
                until = now + _retry_after(exc)
                # Keep the later of two overlapping rate limits.
                if until > _backoff.get(host, (0.0, ""))[0]:
                    _backoff[host] = (until, reason)
            else:
                _backoff[key] = (now + _ERROR_BACKOFF_S, reason)
        return stale_or_raise(reason)
    except Exception as exc:  # noqa: BLE001 - timeouts, DNS, bad JSON, schema change
        reason = f"{type(exc).__name__}: {str(exc)[:80]}".rstrip(": ")
        with _lock:
            _backoff[key] = (now + _ERROR_BACKOFF_S, reason)
        return stale_or_raise(reason)
    with _lock:
        _cache[key] = (now, parsed)
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
        if _backoff.get(key) is key_pause:
            _backoff.pop(key, None)
        if _backoff.get(host) is host_pause:
            _backoff.pop(host, None)
        while len(_backoff) > _CACHE_MAX:   # bounded like the cache
            _backoff.pop(next(iter(_backoff)))
    return parsed, None


def _attempt(fn: Callable[[], Any]) -> Any:
    """``fn()``, or the exception it raised (the shape ``_gather`` returns)."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - reported per source
        return exc


def _gather(jobs: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
    """Run independent fetches side by side; each value is a result or the
    exception it raised. Worst-case latency is one timeout, not the sum."""
    out: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                out[name] = fut.result()
            except Exception as exc:  # noqa: BLE001 - reported per source
                out[name] = exc
    return out


class _Sources:
    """Per-source status, and the list of what failed."""

    def __init__(self) -> None:
        self.status: Dict[str, str] = {}
        self.unavailable: List[str] = []

    def take(self, name: str, result: Any) -> Any:
        """The parsed value, or None after recording why it is missing."""
        if isinstance(result, BaseException):
            reason = str(result) or type(result).__name__
            self.status[name] = f"failed: {reason}"
            self.unavailable.append(f"{name}: {reason}")
            return None
        value, stale = result
        self.status[name] = "ok" if stale is None else f"stale ({stale / 60:.0f} min old)"
        return value

    def fail(self, name: str, reason: str) -> None:
        self.status[name] = f"failed: {reason}"
        self.unavailable.append(f"{name}: {reason}")

    def envelope(self) -> Dict[str, Any]:
        return {"sources": self.status, "unavailable_sources": self.unavailable}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def _f(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _num(x: Optional[float]) -> Any:
    """1.0 -> 1, so a whole number does not cost a decimal in the output."""
    return int(x) if x is not None and x == int(x) else x


def _pct(now: Optional[float], then: Optional[float]) -> Optional[float]:
    if now is None or not then:
        return None
    return round((now / then - 1.0) * 100.0, 2)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Options (Deribit)
# ═══════════════════════════════════════════════════════════════════════════

_MONTHS = {m: i for i, m in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
     "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), start=1)}
_EXPIRY_RE = re.compile(r"^(\d{1,2})([A-Z]{3})(\d{2})$")

# currency -> (book currency on Deribit, instrument prefix, has DVOL)
_OPTION_BOOKS = {
    "BTC": ("BTC", "BTC-", True),
    "ETH": ("ETH", "ETH-", True),
    # Deribit lists SOL options only on its USDC-settled (linear) book.
    "SOL": ("USDC", "SOL_USDC-", False),
}
_MAJOR_SHARE = 0.10       # an expiry holding >= 10% of all OI counts as major
_MIN_HOURS_AHEAD = 12.0   # an expiry this close is settling, not "upcoming"


def _parse_instrument(name: str) -> Optional[Tuple[float, float, bool]]:
    """``BTC-25DEC26-74000-P`` -> (expiry_ts, strike, is_call).

    Deribit settles options at 08:00 UTC; ``d`` stands for a decimal point in
    small strikes (``XRP_USDC-...-0d5-C``).
    """
    parts = str(name).split("-")
    if len(parts) != 4 or parts[3] not in ("C", "P"):
        return None
    m = _EXPIRY_RE.match(parts[1])
    if not m or m.group(2) not in _MONTHS:
        return None
    try:
        expiry = datetime(2000 + int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)),
                          8, 0, tzinfo=timezone.utc).timestamp()
        strike = float(parts[2].replace("d", "."))
    except ValueError:
        return None
    return expiry, strike, parts[3] == "C"


def _parse_book(prefix: str) -> Callable[[Any], Dict[str, Any]]:
    """Keep only what the snapshot uses: (expiry, strike, is_call, oi,
    mark_iv, underlying) per option, plus the index price."""

    def parse(payload: Any) -> Dict[str, Any]:
        rows = (payload or {}).get("result")
        if not isinstance(rows, list):
            raise ValueError("no result list in book summary")
        out: List[Tuple[float, float, bool, float, Optional[float], Optional[float]]] = []
        index = None
        for r in rows:
            name = str(r.get("instrument_name") or "")
            if not name.startswith(prefix):
                continue
            inst = _parse_instrument(name)
            if inst is None:
                continue
            oi = _f(r.get("open_interest")) or 0.0
            iv = _f(r.get("mark_iv"))
            und = _f(r.get("underlying_price"))
            if index is None:
                index = _f(r.get("estimated_delivery_price"))
            out.append((inst[0], inst[1], inst[2], oi, iv if iv and iv > 0 else None, und))
        if not out:
            raise ValueError("no options in book summary")
        return {"rows": out, "index": index}

    return parse


def _parse_dvol(payload: Any) -> List[Tuple[float, float]]:
    data = ((payload or {}).get("result") or {}).get("data")
    if not isinstance(data, list):
        raise ValueError("no DVOL data")
    out = []
    for row in data:
        try:
            out.append((float(row[0]) / 1000.0, float(row[4])))
        except (TypeError, ValueError, IndexError):
            continue
    if not out:
        raise ValueError("DVOL history empty")
    return sorted(out)


def _parse_hv(payload: Any) -> float:
    data = (payload or {}).get("result")
    if not isinstance(data, list) or not data:
        raise ValueError("no historical volatility")
    value = _f(sorted(data, key=lambda r: r[0])[-1][1])
    if value is None:
        raise ValueError("historical volatility unreadable")
    return value


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _delta(forward: float, strike: float, iv_pct: float, years: float,
           is_call: bool) -> Optional[float]:
    """Black-76 delta with no discounting (Deribit's rates are ~0)."""
    if forward <= 0 or strike <= 0 or iv_pct <= 0 or years <= 0:
        return None
    sigma = iv_pct / 100.0
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * years) / (sigma * math.sqrt(years))
    n = _norm_cdf(d1)
    return n if is_call else n - 1.0


def _iv_at_delta(points: List[Tuple[float, float]], target: float) -> Optional[float]:
    """Linear interpolation of IV at |delta| == target; None outside the range."""
    pts = sorted(points)
    for (d0, v0), (d1, v1) in zip(pts, pts[1:]):
        if d0 <= target <= d1:
            if d1 == d0:
                return v0
            return v0 + (v1 - v0) * (target - d0) / (d1 - d0)
    return None


def _skew_25d(rows: List[tuple], forward: float, years: float) -> Optional[Dict[str, float]]:
    """25-delta put IV minus 25-delta call IV, from out-of-the-money marks."""
    calls, puts = [], []
    for _exp, strike, is_call, _oi, iv, _und in rows:
        if iv is None:
            continue
        if is_call and strike >= forward:
            d = _delta(forward, strike, iv, years, True)
            if d is not None:
                calls.append((d, iv))
        elif not is_call and strike <= forward:
            d = _delta(forward, strike, iv, years, False)
            if d is not None:
                puts.append((-d, iv))
    call_iv = _iv_at_delta(calls, 0.25)
    put_iv = _iv_at_delta(puts, 0.25)
    if call_iv is None or put_iv is None:
        return None
    return {"put_iv": round(put_iv, 1), "call_iv": round(call_iv, 1),
            "put_minus_call": round(put_iv - call_iv, 1)}


def _max_pain(rows: List[tuple]) -> Optional[float]:
    """The settlement strike at which option holders' payout is smallest."""
    strikes = sorted({r[1] for r in rows})
    best, best_pain = None, None
    for s in strikes:
        pain = 0.0
        for _exp, k, is_call, oi, _iv, _und in rows:
            if oi <= 0:
                continue
            pain += oi * (max(0.0, s - k) if is_call else max(0.0, k - s))
        if best_pain is None or pain < best_pain:
            best, best_pain = s, pain
    return best


def _atm_iv(rows: List[tuple], forward: float) -> Optional[float]:
    with_iv = [r for r in rows if r[4] is not None]
    if not with_iv:
        return None
    nearest = min({r[1] for r in with_iv}, key=lambda k: abs(k - forward))
    ivs = [r[4] for r in with_iv if r[1] == nearest]
    return sum(ivs) / len(ivs)


def _forward(rows: List[tuple], fallback: Optional[float]) -> Optional[float]:
    unds = sorted(r[5] for r in rows if r[5])
    return unds[len(unds) // 2] if unds else fallback


def _dvol_block(series: List[Tuple[float, float]]) -> Dict[str, Any]:
    last_ts, now_v = series[-1]

    def back(days: float) -> Optional[float]:
        target = last_ts - days * 86400.0
        older = [s for s in series if s[0] <= target + 3600.0]
        if not older or target - older[-1][0] > 3 * 86400.0:
            return None
        return older[-1][1]

    year = [v for ts, v in series if ts >= last_ts - 365 * 86400.0]
    out: Dict[str, Any] = {"now": round(now_v, 1)}
    for label, days in (("chg_7d", 7), ("chg_30d", 30)):
        then = back(days)
        out[label] = round(now_v - then, 1) if then is not None else None
    if len(year) >= 30:
        out["pct_1y"] = round(100.0 * sum(1 for v in year if v <= now_v) / len(year))
        out["range_1y"] = [round(min(year), 1), round(max(year), 1)]
        if len(year) < 330:   # say so when the "1y" percentile is a shorter window
            out["history_days"] = len(year)
    return out


def _date(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _weekday(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%a")


def _money(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:,.2f}"


def options_snapshot(currency: str = "BTC", now: Optional[float] = None) -> dict:
    """Deribit options positioning for BTC, ETH or SOL. See module docstring."""
    cur = (currency or "BTC").strip().upper()
    if cur.endswith("USDT") and cur[:-4] in _OPTION_BOOKS:
        cur = cur[:-4]
    if cur not in _OPTION_BOOKS:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"currency must be one of {', '.join(_OPTION_BOOKS)}; "
                          f"Deribit lists no options for {currency!r}.",
                          retryable=False)
    book_cur, prefix, has_dvol = _OPTION_BOOKS[cur]
    now = time.time() if now is None else now
    now_ms = int(now * 1000)
    jobs: Dict[str, Callable[[], Any]] = {
        "book": lambda: _fetch(
            ("deribit_book", cur),
            f"{_DERIBIT}/get_book_summary_by_currency?currency={book_cur}&kind=option",
            _TTL["deribit_book"], _parse_book(prefix), now),
    }
    if has_dvol:
        jobs["dvol"] = lambda: _fetch(
            ("deribit_dvol", cur),
            f"{_DERIBIT}/get_volatility_index_data?currency={cur}"
            f"&start_timestamp={now_ms - 370 * 86_400_000}&end_timestamp={now_ms}"
            f"&resolution=1D",
            _TTL["deribit_dvol"], _parse_dvol, now)
        jobs["hv"] = lambda: _fetch(
            ("deribit_hv", cur),
            f"{_DERIBIT}/get_historical_volatility?currency={cur}",
            _TTL["deribit_hv"], _parse_hv, now)
    got = _gather(jobs)
    src = _Sources()
    book = src.take("deribit book", got["book"])
    dvol = src.take("deribit DVOL", got["dvol"]) if has_dvol else None
    rv = src.take("deribit realized vol", got["hv"]) if has_dvol else None
    if not has_dvol:
        src.status["deribit DVOL"] = "not published for this currency"

    if book is None and dvol is None:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          f"Deribit unavailable for {cur} options: "
                          + "; ".join(src.unavailable),
                          retryable=True, unavailable_sources=src.unavailable)

    out: Dict[str, Any] = {"currency": cur, "read": ""}
    reads: List[str] = []
    dvol_out = None
    if dvol:
        dvol_out = _dvol_block(dvol)
        if rv is not None:
            dvol_out["realized_vol"] = round(rv, 1)
            dvol_out["iv_minus_rv"] = round(dvol_out["now"] - rv, 1)
    out["dvol"] = dvol_out   # None when unpublished or failed; sources say which

    if book:
        rows = [r for r in book["rows"] if r[0] > now]
        index = book.get("index")
        by_exp: Dict[float, List[tuple]] = {}
        for r in rows:
            by_exp.setdefault(r[0], []).append(r)
        total_oi = sum(r[3] for r in rows)
        call_oi = sum(r[3] for r in rows if r[2])
        put_oi = total_oi - call_oi
        out["index_price"] = round(index, 2) if index else None
        if not index:
            src.fail("deribit index", "no index price in book rows" if any(r[5] for r in rows)
                     else "no index or underlying price in book rows")
        out["open_interest"] = {
            "calls": round(call_oi), "puts": round(put_oi),
            "put_call": round(put_oi / call_oi, 2) if call_oi else None,
            "notional_usd_b": round(total_oi * index / 1e9, 2) if index else None,
            "unit": cur,
        }
        expiries = []
        for exp in sorted(by_exp):
            ers = by_exp[exp]
            oi = sum(r[3] for r in ers)
            if oi <= 0:
                continue
            c = sum(r[3] for r in ers if r[2])
            expiries.append({"exp": exp, "rows": ers, "oi": oi, "calls": c, "puts": oi - c})
        # Daily expiries holding a sliver of OI are noise for a swing decision.
        listed = [e for e in expiries if total_oi and e["oi"] / total_oi >= 0.01][:4]
        out["next_expiries"] = [{
            "date": _date(e["exp"]),
            "days": round((e["exp"] - now) / 86400.0, 1),
            "oi": round(e["oi"]),
            "oi_share_pct": round(100.0 * e["oi"] / total_oi, 1),
            "put_call": round(e["puts"] / e["calls"], 2) if e["calls"] else None,
        } for e in listed]

        ahead = [e for e in expiries if (e["exp"] - now) / 3600.0 >= _MIN_HOURS_AHEAD]
        major = next((e for e in ahead if total_oi and e["oi"] / total_oi >= _MAJOR_SHARE),
                     max(ahead, key=lambda e: e["oi"]) if ahead else None)
        if major:
            days = (major["exp"] - now) / 86400.0
            fwd = _forward(major["rows"], index)
            atm = _atm_iv(major["rows"], fwd) if fwd else None
            mp = _max_pain(major["rows"])
            block: Dict[str, Any] = {
                "date": _date(major["exp"]), "weekday": _weekday(major["exp"]),
                "days": round(days, 1),
                "oi_share_pct": round(100.0 * major["oi"] / total_oi, 1) if total_oi else None,
                "put_call": round(major["puts"] / major["calls"], 2) if major["calls"] else None,
                "atm_iv": round(atm, 1) if atm else None,
            }
            if atm and fwd:
                move = atm / 100.0 * math.sqrt(days / 365.0)
                block["implied_move_pct"] = round(move * 100.0, 1)
                block["implied_move_usd"] = (round(move * fwd) if fwd >= 100
                                             else round(move * fwd, 2))
            spot = index or fwd
            far = False
            if mp is not None:
                block["max_pain"] = int(mp) if mp == int(mp) else mp
                if spot:
                    block["max_pain_vs_spot_pct"] = _pct(mp, spot)
                    # Max pain well beyond the 1-sigma move is old OI parked
                    # at stale strikes, not a level price is drawn to.
                    move_pct = block.get("implied_move_pct")
                    far = bool(move_pct) and abs(block["max_pain_vs_spot_pct"]) > 2 * move_pct
                    if far:
                        block["max_pain_note"] = ("far outside the priced move: legacy "
                                                  "open interest, not a magnet")
            out["major_expiry"] = block
            if "implied_move_pct" in block:
                reads.append(
                    f"{cur} options price a ~{block['implied_move_pct']}% "
                    f"(±${_money(block['implied_move_usd'])}) 1-sigma move into "
                    f"{block['weekday']} {block['date']} expiry ({block['days']}d, "
                    f"{block['oi_share_pct']}% of OI)")
            if mp is not None:
                ref = "index" if index else "underlying"
                if not spot:   # sources name the missing index
                    reads.append(f"max pain {_money(mp)}")
                elif far:
                    reads.append(f"max pain {_money(mp)} vs {ref} {_money(spot)} "
                                 f"(far outside the priced move, not a magnet)")
                else:
                    reads.append(f"max pain {_money(mp)} vs {ref} {_money(spot)}")

        # 25-delta skew on the expiry nearest a 30-day tenor.
        tenor = [e for e in expiries if 5.0 <= (e["exp"] - now) / 86400.0 <= 75.0]
        skew = None
        skew_why = "no expiry 5-75 days out with 25-delta marks on both sides"
        if tenor:
            pick = min(tenor, key=lambda e: abs((e["exp"] - now) / 86400.0 - 30.0))
            fwd = _forward(pick["rows"], index)
            if fwd:
                skew = _skew_25d(pick["rows"], fwd, (pick["exp"] - now) / (365.0 * 86400.0))
                if skew:
                    skew["expiry"] = _date(pick["exp"])
            else:
                skew_why = "no index or underlying price to set the strikes against"
        if skew:
            out["skew_25d"] = skew
            s = skew["put_minus_call"]
            tilt = ("puts richer: downside hedging" if s >= 2 else
                    "calls richer: upside chasing" if s <= -2 else "balanced")
            reads.append(f"25d skew {s:+} vol pts ({tilt})")
        else:
            out["skew_25d"] = None
            out["skew_note"] = f"not computable: {skew_why}"
        if out["open_interest"]["put_call"] is not None:
            reads.append(f"P/C OI {out['open_interest']['put_call']}")

    if dvol_out:
        bits = [f"DVOL {dvol_out['now']}"]
        extra = []
        if dvol_out.get("chg_7d") is not None:
            extra.append(f"{dvol_out['chg_7d']:+} 7d")
        if dvol_out.get("pct_1y") is not None:
            extra.append(f"1y percentile {dvol_out['pct_1y']}")
        if extra:
            bits.append("(" + ", ".join(extra) + ")")
        if dvol_out.get("iv_minus_rv") is not None:
            gap = dvol_out["iv_minus_rv"]
            bits.append("rich vs realized" if gap >= 10 else
                        "cheap vs realized" if gap <= -5 else "near realized")
        reads.insert(1 if reads else 0, " ".join(bits))

    out["read"] = "; ".join(reads) + "." if reads else "Partial data only; see unavailable_sources."
    out["as_of"] = _iso(now)
    out.update(src.envelope())
    out["basis"] = {
        "measured": "DVOL, realized vol, OI, mark IVs",
        "estimated": "implied move (ATM IV x sqrt t), max pain, 25d skew (Black-76), USD notional",
    }
    out["note"] = ("Deribit only (largest crypto options venue, not the whole "
                   "market). OI in coins; expiries settle 08:00 UTC.")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 2. Stablecoin supply (DefiLlama)
# ═══════════════════════════════════════════════════════════════════════════

_FIELDS = (("now", "circulating"), ("d1", "circulatingPrevDay"),
           ("d7", "circulatingPrevWeek"), ("d30", "circulatingPrevMonth"))
_CHAIN_FIELDS = (("now", "current"), ("d7", "circulatingPrevWeek"),
                 ("d30", "circulatingPrevMonth"))
_BOGUS_USD = 1e12   # no stablecoin is near a trillion; a value past it is a feed glitch
_MOVER_FLOOR_USD = 100e6
_FLAT_PCT = 0.5


def _usd(block: Any) -> Optional[float]:
    """The USD amount, or None when the feed has none (or a glitch): a coin
    with no supply on record for a day was not at zero that day."""
    v = _f((block or {}).get("peggedUSD")) if isinstance(block, dict) else None
    return v if v is not None and 0 <= v < _BOGUS_USD else None


def _parse_stables(payload: Any) -> Dict[str, Any]:
    assets = (payload or {}).get("peggedAssets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("no peggedAssets in stablecoins payload")
    coins: List[Dict[str, Any]] = []
    # Per chain: supply now, and per horizon the (now, then) sums over the
    # coins that report that horizon, so a newcomer is not read as minting.
    chains: Dict[str, Dict[str, float]] = {}
    for a in assets:
        if a.get("pegType") != "peggedUSD":
            continue
        row: Dict[str, Any] = {k: _usd(a.get(f)) for k, f in _FIELDS}
        if row["now"] is None:
            continue
        row["sym"] = str(a.get("symbol") or a.get("name") or "?")
        coins.append(row)
        for chain, vals in (a.get("chainCirculating") or {}).items():
            cur = _usd(vals.get("current")) if isinstance(vals, dict) else None
            if cur is None:
                continue
            agg = chains.setdefault(str(chain), {"now": 0.0, "d7_now": 0.0, "d7": 0.0,
                                                 "d30_now": 0.0, "d30": 0.0})
            agg["now"] += cur
            for k, f in _CHAIN_FIELDS[1:]:
                then = _usd(vals.get(f))
                if then is not None:
                    agg[k] += then
                    agg[f"{k}_now"] += cur
    if not coins:
        raise ValueError("no USD-pegged stablecoins in payload")
    return {"coins": coins, "chains": chains}


def _b(x: float) -> float:
    return round(x / 1e9, 2)


_MAX_UNCOUNTED_SHARE = 0.15   # above this share missing, a horizon gives no trend


def _span(coins: List[Dict[str, Any]], k: str) -> Tuple[float, float]:
    """``(supply now, supply then)`` over the coins that report horizon ``k``."""
    have = [c for c in coins if c[k] is not None]
    return sum(c["now"] for c in have), sum(c[k] for c in have)


def stablecoin_flows(now: Optional[float] = None) -> dict:
    """USD stablecoin supply and its change, from DefiLlama (no key)."""
    now = time.time() if now is None else now
    src = _Sources()
    data = src.take("defillama", _attempt(lambda: _fetch(
        ("llama", "stables"), _LLAMA_STABLES, _TTL["llama"], _parse_stables, now)))
    if data is None:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          "DefiLlama stablecoins unavailable: " + "; ".join(src.unavailable),
                          retryable=True, unavailable_sources=src.unavailable)
    coins = data["coins"]
    total = sum(c["now"] for c in coins)
    # Each horizon compares like with like: only coins with a supply on record
    # that day enter both sums; the rest is new supply, reported as uncounted.
    span = {k: _span(coins, k) for k in ("d1", "d7", "d30")}
    move = {k: n - t if t else None for k, (n, t) in span.items()}
    uncounted = {label: _b(total - span[k][0])
                 for k, label in (("d1", "1d"), ("d7", "7d"), ("d30", "30d"))
                 if _b(total - span[k][0]) > 0}
    # A horizon that leaves out much of today's supply (no record that far
    # back, or a glitched one) says nothing reliable about the whole.
    def _covered(k: str) -> bool:
        return total > 0 and span[k][0] / total >= 1.0 - _MAX_UNCOUNTED_SHARE
    chg7 = _pct(*span["d7"]) if _covered("d7") else None
    chg30 = _pct(*span["d30"]) if _covered("d30") else None
    if not _covered("d7"):
        move["d7"] = None
    if not _covered("d30"):
        move["d30"] = None
    trend = ("unknown" if chg7 is None else "rising" if chg7 > _FLAT_PCT
             else "falling" if chg7 < -_FLAT_PCT else "flat")

    def coin_row(c: Dict[str, Any]) -> Dict[str, Any]:
        return {"sym": c["sym"], "supply_b": _b(c["now"]),
                "chg_7d_b": _b(c["now"] - c["d7"]) if c["d7"] else None,
                "chg_30d_b": _b(c["now"] - c["d30"]) if c["d30"] else None}

    ranked = sorted(coins, key=lambda c: -c["now"])
    largest = ranked[:2]
    # Movers beyond the two largest, which are reported in full anyway.
    movable = [c for c in ranked[2:] if c["now"] >= _MOVER_FLOOR_USD and (c["d7"] or 0) > 0]
    by_move = sorted(movable, key=lambda c: c["now"] - c["d7"])
    up = {c["sym"]: _b(c["now"] - c["d7"]) for c in reversed(by_move[-3:]) if c["now"] > c["d7"]}
    down = {c["sym"]: _b(c["now"] - c["d7"]) for c in by_move[:3] if c["now"] < c["d7"]}
    chains = sorted(data["chains"].items(), key=lambda kv: -kv[1]["now"])[:6]

    def signed_b(x: float) -> str:
        return f"{'+' if x >= 0 else '-'}${abs(x) / 1e9:.1f}B"

    words = {"rising": "Dry powder rising (net minting)",
             "falling": "Dry powder falling (net redemptions)",
             "flat": "Dry powder flat", "unknown": "Trend unknown"}[trend]
    read = (f"{words}: USD stablecoin supply ${total / 1e9:.1f}B, "
            f"{chg7:+.2f}% 7d ({signed_b(move['d7'])})"
            if chg7 is not None else f"{words}: supply ${total / 1e9:.1f}B")
    if chg30 is not None:
        read += f", {chg30:+.2f}% 30d"
    # Name the issuer that moved most in the direction of the trend.
    deltas = [(c["sym"], c["now"] - c["d7"]) for c in ranked if (c["d7"] or 0) > 0]
    lead = (min(deltas, key=lambda d: d[1]) if trend == "falling" else
            max(deltas, key=lambda d: d[1]) if trend == "rising" else None) if deltas else None
    if lead and (lead[1] < 0 if trend == "falling" else lead[1] > 0):
        read += f"; {lead[0]} {signed_b(lead[1])} 7d leads"
    change: Dict[str, Any] = {
        "1d_b": _b(move["d1"]) if move["d1"] is not None else None,
        "7d_b": _b(move["d7"]) if move["d7"] is not None else None,
        "7d_pct": chg7,
        "30d_b": _b(move["d30"]) if move["d30"] is not None else None,
        "30d_pct": chg30,
    }
    if uncounted:   # supply with no usable record that far back (new or glitched)
        change["uncounted_usd_b"] = uncounted
        thin = [h for h, k in (("7d", "d7"), ("30d", "d30")) if not _covered(k)]
        if thin:
            change["note"] = (f"{' and '.join(thin)} change left out: over "
                              f"{int(_MAX_UNCOUNTED_SHARE * 100)}% of supply has no record "
                              "that far back")
    return {
        "read": read + ".",
        "trend_7d": trend,
        "total_supply_usd_b": _b(total),
        "change": change,
        "largest": [coin_row(c) for c in largest],
        "movers_7d_b": {"up": up, "down": down},
        "chains": [{"chain": name, "supply_b": _b(v["now"]),
                    "chg_7d_pct": _pct(v["d7_now"], v["d7"]),
                    "chg_30d_pct": _pct(v["d30_now"], v["d30"])} for name, v in chains],
        "as_of": _iso(now),
        **src.envelope(),
        "basis": {"measured": "circulating supply per issuer and chain (DefiLlama)",
                  "estimated": "none; units of USD-pegged coins counted at $1"},
        "note": ("Supply is minted minus redeemed, a slow proxy for buying power; "
                 "it does not show exchange inflows. USD-pegged coins only."),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. BTC dominance and rotation (CoinGecko + Binance pairs)
# ═══════════════════════════════════════════════════════════════════════════

_NOT_ALTS = frozenset({
    "wbtc", "weth", "steth", "wsteth", "weeth", "cbbtc", "reth", "wbeth",
    "jitosol", "msol", "bnsol", "lbtc", "solvbtc", "xaut", "paxg", "figr_heloc",
})
_PAIRS = ("ETHBTC", "SOLBTC")
_BREADTH_N = 50


def _parse_global(payload: Any) -> Dict[str, Any]:
    data = (payload or {}).get("data") or {}
    pct = data.get("market_cap_percentage") or {}
    btc = _f(pct.get("btc"))
    if btc is None:
        raise ValueError("no BTC dominance in /global")
    return {"btc": btc, "eth": _f(pct.get("eth")),
            "usdt": _f(pct.get("usdt")) or 0.0, "usdc": _f(pct.get("usdc")) or 0.0,
            "total_usd": _f((data.get("total_market_cap") or {}).get("usd")),
            "chg_24h": _f(data.get("market_cap_change_percentage_24h_usd"))}


def _parse_markets(payload: Any) -> List[Dict[str, Any]]:
    if not isinstance(payload, list) or not payload:
        raise ValueError("no coins in /coins/markets")
    out = []
    for c in payload:
        mcap = _f(c.get("market_cap"))
        if not mcap:
            continue
        out.append({"sym": str(c.get("symbol") or "").lower(), "mcap": mcap,
                    "r7": _f(c.get("price_change_percentage_7d_in_currency")),
                    "r30": _f(c.get("price_change_percentage_30d_in_currency"))})
    if not any(c["sym"] == "btc" for c in out):
        raise ValueError("BTC missing from /coins/markets")
    return out


def _is_alt(c: Dict[str, Any]) -> bool:
    s = c["sym"]
    if s == "btc" or s in _NOT_ALTS or "usd" in s:
        return False
    if s != "eth" and (s.endswith("btc") or s.endswith("eth")):
        return False       # wrapped or staked BTC/ETH
    r7, r30 = c["r7"], c["r30"]
    if r7 is not None and r30 is not None and abs(r7) < 0.5 and abs(r30) < 3:
        return False       # pegged coins and tokenised funds
    return True


def _dominance_then(coins: List[Dict[str, Any]], dom_now: float, key: str) -> Optional[float]:
    """BTC dominance ``key`` days ago, estimated from price changes.

    btc_then = btc_now / (1 + r_btc); the whole market is taken to have moved
    like the top coins (``total_then = total_now * top_then / top_now``).
    Supply changes are ignored.
    """
    btc = next(c for c in coins if c["sym"] == "btc")
    if btc[key] is None or btc[key] <= -100:
        return None
    top_now = sum(c["mcap"] for c in coins)
    top_then = sum(c["mcap"] / (1 + (c[key] or 0.0) / 100.0)
                   for c in coins if (c[key] or 0.0) > -100)
    if top_then <= 0:
        return None
    return dom_now * top_now / ((1 + btc[key] / 100.0) * top_then)


def _pair_trend(candles: List[dict]) -> Dict[str, Any]:
    closes = [c["close"] for c in candles if c.get("close")]
    if len(closes) < 8:
        raise ValueError("too few daily candles")
    last = closes[-1]
    out: Dict[str, Any] = {"last": last, "chg_7d_pct": _pct(last, closes[-8])}
    out["chg_30d_pct"] = _pct(last, closes[-31]) if len(closes) >= 31 else None
    if len(closes) >= 20:
        sma = sum(closes[-20:]) / 20.0
        out["vs_sma20"] = "above" if last > sma else "below"
    return out


# Per horizon: (dominance pts, pair %) a move must reach to count as a signal.
_ROTATION_THRESHOLDS = {"7d": (0.5, 3.0), "30d": (1.0, 5.0)}


def _rotation_score(dom: Optional[Dict[str, Any]], pairs: Dict[str, Any],
                    breadth: Optional[Dict[str, Any]], horizon: str) -> Tuple[int, int]:
    """``(score, signals_available)``: +1 per alt-side signal, -1 per BTC-side."""
    dom_min, pair_min = _ROTATION_THRESHOLDS[horizon]
    score, n = 0, 0
    d = (dom or {}).get(f"chg_{horizon}_pts_est")
    if d is not None:
        n += 1
        if abs(d) >= dom_min:
            score += 1 if d < 0 else -1
    for p in pairs.values():
        c = p.get(f"chg_{horizon}_pct")
        if c is not None:
            n += 1
            if abs(c) >= pair_min:
                score += 1 if c > 0 else -1
    beat = (breadth or {}).get(f"beat_btc_{horizon}")
    if beat is not None and breadth["top_n"]:
        n += 1
        share = beat / breadth["top_n"]
        if share >= 0.6 or share <= 0.4:
            score += 1 if share >= 0.6 else -1
    return score, n


def btc_dominance_trend(now: Optional[float] = None) -> dict:
    """Dominance, ETH/BTC and SOL/BTC, alt breadth, and a rotation read."""
    now = time.time() if now is None else now
    jobs: Dict[str, Callable[[], Any]] = {
        "global": lambda: _fetch(("cg", "global"), f"{_CG}/global", _TTL["cg"],
                                 _parse_global, now),
        "markets": lambda: _fetch(
            ("cg", "markets"),
            f"{_CG}/coins/markets?vs_currency=usd&order=market_cap_desc&per_page=100"
            f"&page=1&price_change_percentage=7d,30d",
            _TTL["cg"], _parse_markets, now),
    }
    for pair in _PAIRS:
        jobs[pair] = (lambda p=pair: (_pair_trend(
            binance_service.get_klines(p, "1d", 32, market="spot")), None))
    got = _gather(jobs)
    src = _Sources()
    glob = src.take("coingecko global", got["global"])
    markets = src.take("coingecko markets", got["markets"])
    pairs: Dict[str, Any] = {}
    for pair in _PAIRS:
        value = src.take(f"binance {pair}", got[pair])
        if value is not None:
            pairs[pair] = value
    if glob is None and not pairs and markets is None:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          "CoinGecko and Binance both unavailable: "
                          + "; ".join(src.unavailable),
                          retryable=True, unavailable_sources=src.unavailable)

    out: Dict[str, Any] = {"read": "", "rotation": "mixed"}
    dom = None
    if glob is not None:
        dom = {"btc_pct": round(glob["btc"], 2),
               "eth_pct": round(glob["eth"], 2) if glob["eth"] is not None else None,
               "btc_ex_usdt_usdc_pct": round(
                   100.0 * glob["btc"] / (100.0 - glob["usdt"] - glob["usdc"]), 2),
               "total_mcap_usd_t": round(glob["total_usd"] / 1e12, 3)
               if glob["total_usd"] else None,
               "mcap_chg_24h_pct": round(glob["chg_24h"], 2)
               if glob["chg_24h"] is not None else None}
        if markets:
            for label, key in (("chg_7d_pts_est", "r7"), ("chg_30d_pts_est", "r30")):
                then = _dominance_then(markets, glob["btc"], key)
                dom[label] = round(glob["btc"] - then, 2) if then is not None else None
    out["dominance"] = dom
    out["pairs"] = pairs or None

    breadth = None
    if markets:
        btc = next(c for c in markets if c["sym"] == "btc")
        alts = [c for c in sorted(markets, key=lambda c: -c["mcap"]) if _is_alt(c)][:_BREADTH_N]
        breadth = {"top_n": len(alts),
                   "btc_7d_pct": round(btc["r7"], 2) if btc["r7"] is not None else None,
                   "btc_30d_pct": round(btc["r30"], 2) if btc["r30"] is not None else None}
        for label, key in (("beat_btc_7d", "r7"), ("beat_btc_30d", "r30")):
            rated = [c for c in alts if c[key] is not None]
            breadth[label] = (sum(1 for c in rated if c[key] > (btc[key] or 0.0))
                              if rated and btc[key] is not None else None)
    out["alt_breadth"] = breadth
    if dom is None:
        # Name what the read stands on, from the inputs that actually answered
        # (at least one did, or this is an error envelope above).
        counted = breadth and (breadth.get("beat_btc_7d") is not None
                               or breadth.get("beat_btc_30d") is not None)
        used = [f"{p[:3]}/BTC" for p in pairs] + (["alt breadth"] if counted else [])
        used_txt = ("nothing usable" if not used else used[0] if len(used) == 1
                    else ", ".join(used[:-1]) + " and " + used[-1])
        out["dominance_note"] = ("BTC dominance unavailable (CoinGecko /global failed); "
                                 + (f"read uses {used_txt} only" if used
                                    else "no input gave a usable reading"))

    s30, n30 = _rotation_score(dom, pairs, breadth, "30d")
    s7, n7 = _rotation_score(dom, pairs, breadth, "7d")
    if s30 >= 2:
        out["rotation"] = "alts_gaining"
        b30 = (breadth or {}).get("beat_btc_30d")
        if b30 is not None and breadth["top_n"] and b30 / breadth["top_n"] >= 0.75 and s7 >= 0:
            out["rotation"] = "alt_season"
    elif s30 <= -2:
        out["rotation"] = "btc_season"
    week = "alts" if s7 >= 2 else "btc" if s7 <= -2 else "neutral"
    out["week_7d"] = week
    out["score"] = {"30d": f"{s30:+d}/{n30}", "7d": f"{s7:+d}/{n7}"}

    words = {"alts_gaining": "Alts gaining on BTC over 30d",
             "btc_season": "BTC season over 30d (BTC outperforming)",
             "alt_season": "Alt season (75%+ of top alts beat BTC over 30d)",
             "mixed": "No clear 30d rotation"}[out["rotation"]]
    week_words = {"alts": "alts lead", "btc": "BTC leads", "neutral": "no clear lead"}[week]
    parts = []
    if dom:
        d = f"BTC dominance {dom['btc_pct']}%"
        moves = [f"{dom[k]:+} pts {w}" for k, w in (("chg_7d_pts_est", "7d"),
                                                     ("chg_30d_pts_est", "30d"))
                 if dom.get(k) is not None]
        if moves:
            d += f" ({', '.join(moves)} est.)"
        parts.append(d)
    for pair, p in pairs.items():
        bits = [f"{p[k]:+}% {w}" for k, w in (("chg_7d_pct", "7d"), ("chg_30d_pct", "30d"))
                if p.get(k) is not None]
        parts.append(f"{pair[:3]}/BTC " + ", ".join(bits))
    if breadth and breadth.get("beat_btc_30d") is not None:
        parts.append(f"{breadth['beat_btc_30d']}/{breadth['top_n']} top alts beat BTC 30d, "
                     f"{breadth['beat_btc_7d']}/{breadth['top_n']} 7d")
    out["read"] = (f"{words} ({s30:+d}/{n30}); 7d: {week_words} ({s7:+d}/{n7})."
                   + (" " + "; ".join(parts) + "." if parts else ""))
    out["as_of"] = _iso(now)
    out.update(src.envelope())
    out["basis"] = {
        "measured": "dominance now, coin returns (CoinGecko); pair closes (Binance spot)",
        "estimated": "dominance 7d/30d ago (top-100 returns, supply held constant)",
    }
    out["note"] = ("Each signal scores +1 alts / -1 BTC: dominance (0.5 pts 7d, 1 pt 30d), "
                   "ETH/BTC and SOL/BTC (3% 7d, 5% 30d), share of top alts beating BTC "
                   "(60%/40%). 30d score >= +2 or <= -2 decides; alt season uses the "
                   "75% rule on 30d, not the usual 90d.")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 4. Chain activity (mempool.space, Bitcoin only)
# ═══════════════════════════════════════════════════════════════════════════

_CHAINS = ("bitcoin",)


def _parse_fees(payload: Any) -> Dict[str, float]:
    keys = ("fastestFee", "halfHourFee", "hourFee", "economyFee", "minimumFee")
    if not isinstance(payload, dict) or _f(payload.get("fastestFee")) is None:
        raise ValueError("no recommended fees")
    return {k: _f(payload.get(k)) for k in keys}


def _parse_mempool(payload: Any) -> Dict[str, float]:
    if not isinstance(payload, dict) or _f(payload.get("vsize")) is None:
        raise ValueError("no mempool size")
    return {"count": _f(payload.get("count")), "vsize": _f(payload.get("vsize")),
            "total_fee": _f(payload.get("total_fee"))}


def _parse_difficulty(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict) or _f(payload.get("difficultyChange")) is None:
        raise ValueError("no difficulty adjustment")
    return {k: payload.get(k) for k in (
        "progressPercent", "difficultyChange", "estimatedRetargetDate",
        "remainingBlocks", "previousRetarget", "timeAvg", "nextRetargetHeight")}


def _congestion(fastest: float) -> str:
    if fastest <= 3:
        return "quiet"
    if fastest <= 15:
        return "normal"
    if fastest <= 50:
        return "busy"
    return "congested"


def chain_activity(chain: str = "bitcoin", now: Optional[float] = None) -> dict:
    """Bitcoin fees, mempool backlog and the next difficulty adjustment."""
    name = (chain or "bitcoin").strip().lower()
    if name in ("btc", "bitcoin"):
        name = "bitcoin"
    if name not in _CHAINS:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"chain must be one of {', '.join(_CHAINS)}; got {chain!r}.",
                          retryable=False)
    now = time.time() if now is None else now
    ttl = _TTL["mempool"]
    got = _gather({
        "fees": lambda: _fetch(("mempool", "fees"), f"{_MEMPOOL}/v1/fees/recommended",
                               ttl, _parse_fees, now),
        "mempool": lambda: _fetch(("mempool", "mempool"), f"{_MEMPOOL}/mempool",
                                  ttl, _parse_mempool, now),
        "difficulty": lambda: _fetch(("mempool", "difficulty"),
                                     f"{_MEMPOOL}/v1/difficulty-adjustment",
                                     ttl * 5, _parse_difficulty, now),
    })
    src = _Sources()
    fees = src.take("mempool.space fees", got["fees"])
    pool = src.take("mempool.space mempool", got["mempool"])
    diff = src.take("mempool.space difficulty", got["difficulty"])
    if fees is None and pool is None and diff is None:
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          "mempool.space unavailable: " + "; ".join(src.unavailable),
                          retryable=True, unavailable_sources=src.unavailable)

    out: Dict[str, Any] = {"chain": "bitcoin", "read": "", "congestion": None}
    parts: List[str] = []
    if fees:
        out["fees_sat_vb"] = {label: _num(fees[k]) for label, k in (
            ("fastest", "fastestFee"), ("half_hour", "halfHourFee"), ("hour", "hourFee"),
            ("economy", "economyFee"), ("minimum", "minimumFee"))}
        out["congestion"] = _congestion(fees["fastestFee"])
        parts.append(f"next-block fee {fees['fastestFee']:g} sat/vB")
    if pool:
        # A field the feed left out is None here and stays out of the read; it
        # is never a zero (an empty mempool, a real 0, still reads as 0).
        vmb = pool["vsize"] / 1e6
        count = pool["count"]
        out["mempool"] = {"tx_count": int(count) if count is not None else None,
                          "vsize_mb": round(vmb, 1),
                          "blocks_to_clear": math.ceil(vmb),
                          "total_fee_btc": round(pool["total_fee"] / 1e8, 3)
                          if pool["total_fee"] is not None else None}
        tx = f"{int(count):,} tx / " if count is not None else ""
        parts.append(f"{tx}{vmb:.1f} vMB waiting (~{math.ceil(vmb)} blocks)")
    if diff:
        def rounded(field: str, digits: int) -> Optional[float]:
            v = _f(diff.get(field))
            return round(v, digits) if v is not None else None

        avg_ms = _f(diff.get("timeAvg"))
        rem = _f(diff.get("remainingBlocks"))
        eta = _f(diff.get("estimatedRetargetDate"))
        out["difficulty"] = {
            "progress_pct": rounded("progressPercent", 1),
            "est_change_pct": rounded("difficultyChange", 2),   # required by the parser
            "remaining_blocks": int(rem) if rem is not None else None,
            "eta_utc": _iso(eta / 1000.0) if eta else None,
            "avg_block_min": round(avg_ms / 60000.0, 2) if avg_ms else None,
            "prev_change_pct": rounded("previousRetarget", 2),
        }
        nrh = _f(diff.get("nextRetargetHeight"))
        if nrh is not None and rem is not None:
            out["tip_height"] = int(nrh - rem)
        chg = out["difficulty"]["est_change_pct"]
        pace = ("hashrate falling (blocks slow)" if chg <= -2 else
                "hashrate rising (blocks fast)" if chg >= 2 else "hashrate steady")
        when = f" in {int(rem)} blocks" if rem is not None else ""
        parts.append(f"difficulty {chg:+}% est.{when}; {pace}")
    label = (out["congestion"] or "unknown").capitalize()
    out["read"] = f"{label}: " + "; ".join(parts) + "."
    out["as_of"] = _iso(now)
    out.update(src.envelope())
    out["basis"] = {"measured": "fees, mempool size, block times (mempool.space)",
                    "estimated": "next difficulty change, blocks_to_clear (1 vMB per block)"}
    out["note"] = ("Fees and backlog show on-chain demand right now; they say "
                   "little about price direction on their own.")
    return out

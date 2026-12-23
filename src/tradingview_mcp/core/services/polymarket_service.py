"""
Polymarket prediction-market odds, read-only and keyless.

Three reads over Polymarket's public APIs, which serve anonymous clients and
need no key or account:

  * Gamma (gamma-api.polymarket.com): markets, events and search, with each
    market's best bid and ask, last trade, 24h and 7d price change, volume,
    liquidity and end date.
  * Data API v2 (data-api.polymarket.com/v2/prices-history): a token's price
    history. The older CLOB host's /prices-history answers 410 Gone and
    points here.

A Polymarket price is a crowd's bet, not a forecast. Each market pays 1 USDC
per share if its outcome happens, so a share trading at 0.62 is read as a
62% chance - but only as far as money backs it. Plenty of listed markets
hold a few dollars, and their prices are noise: every market here carries a
``quality`` grade from its resting liquidity and traded volume, and the
read-outs skip thin ones.

Implied probability follows Polymarket's own display rule: the midpoint of
the best bid and ask (a missing bid counts as 0, a missing ask as 1), or the
last trade when the spread is wider than 10 cents. That is measured. The
crypto price distribution (median, 80% range) is estimated from those
prices: the ladder of "above $X" markets is made monotonic, then read off
by linear interpolation between listed strikes.

Requests are few and cached: answers are kept 2 to 15 minutes in a bounded
cache, and an older copy (up to 30 minutes) is served, marked stale, while a
host is failing. After a 429 a host is left alone for the time its
Retry-After header asks (30 s to 15 min). After two failures in a row it is
left alone for 30 s, longer while it keeps failing (up to 5 min); a single
odd answer pauses nothing, so one bad query cannot blank every other read.
Answers are checked for shape: a changed schema reads as missing data,
reported in ``unavailable_sources``, never as zeros.
"""
from __future__ import annotations

import gzip
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from tradingview_mcp.core.errors import ErrorCode, make_error

_GAMMA = "https://gamma-api.polymarket.com"
_DATA = "https://data-api.polymarket.com"
_UA = "tradingview-mcp/1.0 (+https://github.com/firasbelhiba/tradingview-mcp)"
_TIMEOUT = 12

# Fresh for this long, then refetched; kept up to _STALE_OK_S to stand in
# while a host fails. Odds on daily crypto ladders move by the minute, macro
# markets by the hour.
_TTL_S = {"search": 300.0, "events": 300.0, "market": 120.0, "history": 900.0}
_STALE_OK_S = 1800.0
_CACHE_MAX_ENTRIES = 64
_BACKOFF_ERROR_S = 30.0
_BACKOFF_429_MIN_S = 30.0
_BACKOFF_429_MAX_S = 900.0

# A market below either floor is thin: its price is a few people's opinion.
_THIN_LIQ_USD = 5_000.0
_THIN_VOL_USD = 10_000.0
# Below these it is light: indicative, not something to lean on.
_LIGHT_LIQ_USD = 25_000.0
_LIGHT_VOL24_USD = 1_000.0
_WIDE_SPREAD = 0.10
_MACRO_MIN_LIQ_USD = 10_000.0

# Ladders that end sooner than this are all but settled.
_MIN_HORIZON_S = 2 * 3600.0
_WEEK_HORIZON_S = 8 * 86_400.0

_ASSETS = {
    "BTC": {"above": "btc-multi-strikes-weekly", "range": "bitcoin-neg-risk-weekly",
            "touch": "bitcoin-hit-price-weekly", "perp": "BTCUSDT"},
    "ETH": {"above": "ethereum-multi-strikes-weekly", "range": "ethereum-neg-risk-weekly",
            "touch": "ethereum-hit-price-weekly", "perp": "ETHUSDT"},
    "SOL": {"above": "solana-multi-strikes-weekly", "range": "solana-neg-risk-weekly",
            "touch": "solana-hit-price-weekly", "perp": "SOLUSDT"},
}

# What moves crypto, found by search and kept only past sanity filters
# (open, end date ahead, enough liquidity, title on topic).
_FED_TITLE = re.compile(r"\bfed(?:eral reserve)?\b.*\bdecision in\b", re.I)
_CRYPTO_WORDS = (r"\b(?:bitcoin|btc|ether(?:eum)?|eth|solana|sol|xrp|doge(?:coin)?|"
                 r"litecoin|ltc|cardano|ada|avax|crypto|altcoin)s?\b")
# (category, search queries, patterns the title must ALL match, pattern that rules it out)
_MACRO = (
    ("recession", ("recession",),
     (re.compile(r"\b(?:us|u\.s\.|united states)\b.*\brecession\b", re.I),), None),
    ("etf", ("crypto ETF approval",),
     (re.compile(_CRYPTO_WORDS, re.I), re.compile(r"\betfs?\b", re.I),
      re.compile(r"approv|launch|list|deadline|decision|\bsec\b", re.I)),
     re.compile(r"\bflows?\b|\bup or down\b|\bcloses? (?:above|below)\b", re.I)),
    ("regulation", ("clarity act", "crypto market structure", "bitcoin reserve"),
     (re.compile(r"clarity act|market structure|crypto\b.*\b(?:bill|law|legislation|regulat)"
                 r"|bitcoin reserve|stablecoin (?:bill|act|law)|genius act", re.I),),
     re.compile(r"\b(?:which|how many) senators\b", re.I)),
)
_MACRO_KEEP = 3

_NOTE = ("Odds are crowd prices (what traders pay for a share that pays 1 USDC "
         "if it happens), not forecasts. Thin markets mislead: quality 'thin' "
         "means too little money for the price to mean anything.")
_UNITS = "probabilities in %, changes in percentage points (pp), money in USD"


class PolymarketUnavailable(Exception):
    """A Polymarket host did not answer usefully."""

    def __init__(self, message: str, retryable: bool = True, rate_limited: bool = False,
                 retry_after: Optional[float] = None):
        super().__init__(message)
        self.retryable = retryable
        self.rate_limited = rate_limited
        self.retry_after = retry_after


# ── HTTP: one request, polite ─────────────────────────────────────────────────

_lock = threading.Lock()
_cache: "OrderedDict[Tuple, Tuple[float, Any]]" = OrderedDict()
# host -> (calls resume at, because of a 429); host -> consecutive failures
_retry_at: Dict[str, Tuple[float, bool]] = {}
_fails: Dict[str, int] = {}


def _reset() -> None:
    """Forget every cached answer and backoff (tests, and a manual reset)."""
    with _lock:
        _cache.clear()
        _retry_at.clear()
        _fails.clear()


def _open(url: str) -> Any:
    """GET ``url`` and decode its JSON. The only function that touches the network."""
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA, "Accept": "application/json", "Accept-Encoding": "gzip",
    })
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 - fixed https hosts
        body = resp.read()
        if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
            body = gzip.decompress(body)
    return json.loads(body.decode("utf-8"))


def _retry_after(headers: Any) -> float:
    try:
        wait = float((headers or {}).get("Retry-After") or 60)
    except (TypeError, ValueError):
        wait = 60.0
    return min(_BACKOFF_429_MAX_S, max(_BACKOFF_429_MIN_S, wait))


def _failed(host: str) -> None:
    """A second failure in a row pauses the host; one odd answer does not."""
    with _lock:
        _fails[host] = _fails.get(host, 0) + 1
        if _fails[host] >= 2:
            pause = min(300.0, _BACKOFF_ERROR_S * (_fails[host] - 1))
            _retry_at[host] = (time.time() + pause, False)


def _fetch(base: str, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """One GET to a Polymarket host, honouring and setting that host's backoff."""
    query = urllib.parse.urlencode(params or {}, doseq=True)
    url = f"{base}{path}" + (f"?{query}" if query else "")
    host = urllib.parse.urlsplit(base).netloc
    with _lock:
        until, limited = _retry_at.get(host, (0.0, False))
    wait = until - time.time()
    if wait > 0:
        raise PolymarketUnavailable(
            f"{host} {'rate-limited this server' if limited else 'failed twice running'}; "
            f"calls resume in {wait:.0f} s", rate_limited=limited, retry_after=round(wait))
    try:
        payload = _open(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            pause = _retry_after(exc.headers)
            with _lock:
                _retry_at[host] = (time.time() + pause, True)
            raise PolymarketUnavailable(
                f"{host} rate-limited this server (HTTP 429); pausing {pause:.0f} s",
                rate_limited=True, retry_after=pause) from exc
        if exc.code >= 500 or exc.code in (403, 408):
            _failed(host)
            raise PolymarketUnavailable(f"{host} answered HTTP {exc.code}") from exc
        raise PolymarketUnavailable(f"{host} refused the request (HTTP {exc.code})",
                                    retryable=False) from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError,
            ValueError, EOFError, zlib.error) as exc:
        # A body cut off mid-read (IncompleteRead) or a truncated or corrupt
        # gzip stream (EOFError, zlib.error) is a network glitch like any
        # other: count it, and let the cache serve its last good copy.
        _failed(host)
        raise PolymarketUnavailable(
            f"{host} unreachable or unreadable: {type(exc).__name__}: {str(exc)[:100]}"
        ) from exc
    with _lock:
        _fails[host] = 0
    return payload


def _cached(key: Tuple, ttl: float, produce: Callable[[], Any],
            now: Optional[float] = None) -> Tuple[Any, Optional[float]]:
    """``produce()`` through the cache. Returns (value, age in s if stale else None).

    Only normalised, compact values are stored - never raw payloads, which run
    to half a megabyte for a busy event."""
    now = now if now is not None else time.time()
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
    if hit is not None and now - hit[0] < ttl:
        return hit[1], None
    try:
        value = produce()
    except PolymarketUnavailable:
        if hit is not None and now - hit[0] < _STALE_OK_S:
            return hit[1], now - hit[0]
        raise
    with _lock:
        _cache[key] = (now, value)
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)
    return value, None


# ── Normalising Gamma's markets ───────────────────────────────────────────────

def _f(value: Any) -> Optional[float]:
    try:
        out = None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN is missing


def _jlist(value: Any) -> list:
    """Gamma sends some lists as JSON strings ("[\\"Yes\\", \\"No\\"]")."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        try:
            got = json.loads(value)
            return got if isinstance(got, list) else []
        except ValueError:
            return []
    return []


def _when(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _implied(bid: Optional[float], ask: Optional[float], last: Optional[float],
             listed: Optional[float]) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """(probability of the first outcome, basis, spread) by Polymarket's display rule."""
    if bid is not None or ask is not None:
        b = bid if bid is not None else 0.0
        a = ask if ask is not None else 1.0
        if 0.0 <= b <= a <= 1.0:
            spread = a - b
            if spread <= _WIDE_SPREAD + 1e-9:
                return (a + b) / 2.0, "mid", spread
            if last is not None and 0.0 <= last <= 1.0:
                return last, "last_trade", spread
            if listed is not None:
                return listed, "listed", spread
            return (a + b) / 2.0, "mid", spread
    if last is not None and 0.0 <= last <= 1.0:
        return last, "last_trade", None
    if listed is not None:
        return listed, "listed", None
    return None, None, None


def _market(m: dict, event: Optional[dict] = None) -> Optional[dict]:
    """A Gamma market reduced to what the tools use. None if it is not one."""
    if not isinstance(m, dict) or not (m.get("slug") or m.get("id")):
        return None
    outcomes = [str(o) for o in _jlist(m.get("outcomes"))] or ["Yes", "No"]
    listed = [_f(x) for x in _jlist(m.get("outcomePrices"))]
    p, basis, spread = _implied(_f(m.get("bestBid")), _f(m.get("bestAsk")),
                                _f(m.get("lastTradePrice")), listed[0] if listed else None)
    ev = event or ((m.get("events") or [None])[0] if isinstance(m.get("events"), list) else None)
    ev = ev if isinstance(ev, dict) else {}
    return {
        "id": str(m.get("id") or ""),
        "slug": m.get("slug") or "",
        "question": (m.get("question") or "").strip(),
        "label": (m.get("groupItemTitle") or "").strip(),
        "outcomes": outcomes,
        "p": p,
        "basis": basis,
        "spread": spread,
        "chg_1d": _f(m.get("oneDayPriceChange")),
        "chg_1w": _f(m.get("oneWeekPriceChange")),
        "vol24": _f(m.get("volume24hr")),
        "vol": _f(m.get("volumeNum")) if m.get("volumeNum") is not None else _f(m.get("volume")),
        "liq": _f(m.get("liquidityNum")) if m.get("liquidityNum") is not None
        else _f(m.get("liquidity")),
        "end": _when(m.get("endDate")) or _when(ev.get("endDate")),
        "closed": bool(m.get("closed")),
        "active": m.get("active") is not False,
        "accepting": m.get("acceptingOrders") is not False,
        "tokens": [str(t) for t in _jlist(m.get("clobTokenIds"))],
        "event_slug": ev.get("slug") or "",
        "event_title": (ev.get("title") or "").strip(),
        "rules": (m.get("description") or "").strip()[:300],
    }


def _event(e: dict) -> Optional[dict]:
    if not isinstance(e, dict) or not e.get("slug"):
        return None
    head = {"slug": e.get("slug"), "title": (e.get("title") or "").strip()}
    markets = [mk for mk in (_market(m, head) for m in (e.get("markets") or [])) if mk]
    return {
        "slug": e["slug"],
        "title": head["title"],
        "end": _when(e.get("endDate")),
        "closed": bool(e.get("closed")),
        "active": e.get("active") is not False,
        "liq": _f(e.get("liquidity")),
        "vol24": _f(e.get("volume24hr")),
        "series": e.get("seriesSlug") or "",
        "markets": markets,
    }


def _events_payload(payload: Any) -> List[dict]:
    if not isinstance(payload, list):
        raise PolymarketUnavailable("Gamma /events answered in an unexpected shape",
                                    retryable=False)
    return [ev for ev in (_event(e) for e in payload) if ev]


def _quality(mk: dict) -> str:
    liq, vol, vol24 = mk.get("liq") or 0.0, mk.get("vol") or 0.0, mk.get("vol24") or 0.0
    if liq < _THIN_LIQ_USD or vol < _THIN_VOL_USD:
        return "thin"
    if liq < _LIGHT_LIQ_USD or vol24 < _LIGHT_VOL24_USD:
        return "light"
    return "ok"


def _open_now(mk: dict, now_dt: datetime) -> bool:
    return (mk["active"] and not mk["closed"] and mk["accepting"]
            and (mk["end"] is None or mk["end"] > now_dt))


def _pct(p: Optional[float]) -> Optional[float]:
    return None if p is None else round(p * 100.0, 1)


def _usd(x: Optional[float]) -> Optional[int]:
    return None if x is None else int(round(x))


def _date(dt: Optional[datetime]) -> Optional[str]:
    return dt.strftime("%Y-%m-%d") if dt else None


def _row(mk: dict) -> dict:
    """A market as the tools return it."""
    outs = mk["outcomes"]
    probs: Dict[str, Optional[float]] = {}
    if mk["p"] is not None and len(outs) == 2:
        first = _pct(mk["p"])
        probs = {outs[0]: first, outs[1]: round(100.0 - first, 1)}
    elif outs:
        probs = {outs[0]: _pct(mk["p"])}
    return {
        "question": mk["question"],
        "outcomes": probs,
        "price_basis": mk["basis"],
        "change_24h_pp": _pct(mk["chg_1d"]),
        "change_7d_pp": _pct(mk["chg_1w"]),
        "volume_24h_usd": _usd(mk["vol24"]),
        "volume_usd": _usd(mk["vol"]),
        "liquidity_usd": _usd(mk["liq"]),
        "end_date": _date(mk["end"]),
        "slug": mk["slug"],
        "event_slug": mk["event_slug"] or None,
        "quality": _quality(mk),
    }


def _brief(mk: dict) -> dict:
    """A binary market in one short line of numbers (for the macro block)."""
    first = mk["outcomes"][0] if mk["outcomes"] else "Yes"
    out = {"question": mk["question"], "yes_pct": _pct(mk["p"]),
           "change_24h_pp": _pct(mk["chg_1d"]), "change_7d_pp": _pct(mk["chg_1w"]),
           "liquidity_usd": _usd(mk["liq"]), "volume_24h_usd": _usd(mk["vol24"]),
           "end_date": _date(mk["end"]), "quality": _quality(mk), "slug": mk["slug"]}
    if first.lower() != "yes":
        out["outcome"] = first
    return out


def _now(now: Optional[float]) -> Tuple[float, datetime]:
    t = now if now is not None else time.time()
    return t, datetime.fromtimestamp(t, timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def _status(stale_age: Optional[float]) -> str:
    return "ok" if stale_age is None else f"stale: cached copy {stale_age / 60:.0f} min old"


def _envelope_for(exc: PolymarketUnavailable, what: str) -> dict:
    code = ErrorCode.UPSTREAM_RATE_LIMIT if exc.rate_limited else ErrorCode.UPSTREAM_ERROR
    extra: Dict[str, Any] = {"unavailable_sources": ["polymarket"]}
    if exc.retry_after:
        extra["retry_after_s"] = exc.retry_after
    return make_error(code, f"{what}: {exc}", retryable=exc.retryable, **extra)


# ── Fetches (normalised and cached) ───────────────────────────────────────────

def _search_events(query: str, active_only: bool, per_type: int,
                   now: Optional[float] = None) -> Tuple[List[dict], Optional[float]]:
    params: Dict[str, Any] = {"q": query, "limit_per_type": per_type,
                              "search_tags": "false", "search_profiles": "false"}
    if active_only:
        params["events_status"] = "active"

    def produce() -> List[dict]:
        payload = _fetch(_GAMMA, "/public-search", params)
        if not isinstance(payload, dict):
            raise PolymarketUnavailable("Gamma /public-search answered in an unexpected shape",
                                        retryable=False)
        return [ev for ev in (_event(e) for e in (payload.get("events") or [])) if ev]

    key = ("search", query.strip().lower(), bool(active_only), per_type)
    return _cached(key, _TTL_S["search"], produce, now)


def _series_events(slugs: Tuple[str, ...], now: float,
                   limit: int = 8) -> Tuple[List[dict], Optional[float]]:
    # The key leaves the time out, so an older copy can stand in while Gamma
    # fails; the exact horizon is applied to whatever comes back.
    floor = int(now // 300 * 300)
    end_min = datetime.fromtimestamp(floor, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {"series_slug": list(slugs), "closed": "false", "end_date_min": end_min,
              "order": "endDate", "ascending": "true", "limit": limit}

    def produce() -> List[dict]:
        return _events_payload(_fetch(_GAMMA, "/events", params))

    return _cached(("series", slugs, limit), _TTL_S["events"], produce, now)


def _lookup_markets(field: str, value: str,
                    now: Optional[float] = None) -> Tuple[List[dict], Optional[float]]:
    def produce() -> List[dict]:
        payload = _fetch(_GAMMA, "/markets", {field: value})
        if not isinstance(payload, list):
            raise PolymarketUnavailable("Gamma /markets answered in an unexpected shape",
                                        retryable=False)
        return [mk for mk in (_market(m) for m in payload) if mk]

    return _cached(("markets", field, value), _TTL_S["market"], produce, now)


def _lookup_event(slug: str, now: Optional[float] = None) -> Tuple[List[dict], Optional[float]]:
    def produce() -> List[dict]:
        return _events_payload(_fetch(_GAMMA, "/events", {"slug": slug}))

    return _cached(("event", slug), _TTL_S["market"], produce, now)


def _history(token: str, days: int, now: float) -> Tuple[List[Tuple[int, float]], Optional[float]]:
    """A token's daily price points, as (timestamp, price), oldest first.

    A daily bucket stamped 00:00 UTC on day D holds the price at the START of
    D, which is D-1's close (checked against hourly buckets). Without ``end``
    the API also swaps today's 00:00 bucket for the live price, so the last
    full day's close never shows; ending the window at today's 00:00 makes
    the final point that close, stamped 23:59. ``end`` is refused past 15
    days and with ``interval``, so a longer window adds a one-day request
    for yesterday's close."""
    day = 86_400
    today0 = int(now // day * day)
    tail = {"token_id": token, "start": today0 - day, "end": today0, "bucket_seconds": day}
    if days <= 15:
        requests = [dict(tail, start=int((now - days * day) // day * day))]
    else:
        requests = [{"token_id": token, "interval": "1m", "bucket_seconds": day}, tail]

    def produce() -> List[Tuple[int, float]]:
        points: Dict[int, float] = {}  # by timestamp; the bounded tail wins a tie
        for params in requests:
            payload = _fetch(_DATA, "/v2/prices-history", params)
            rows = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise PolymarketUnavailable("prices-history answered in an unexpected shape",
                                            retryable=False)
            for r in rows:
                ts, price = _f((r or {}).get("timestamp")), _f((r or {}).get("price"))
                if ts is not None and price is not None and 0.0 <= price <= 1.0:
                    points[int(ts)] = price
        return sorted(points.items())

    # Keyed by the UTC day too: an answer cached before midnight lacks the
    # close of the day that has just ended.
    return _cached(("history", token, days, today0), _TTL_S["history"], produce, now)


# ── 1. Search ─────────────────────────────────────────────────────────────────

def search(query: str, active_only: bool = True, limit: int = 10,
           now: Optional[float] = None) -> dict:
    """Markets matching ``query``, with implied odds, changes, volume and liquidity."""
    query = (query or "").strip()
    if not query or len(query) > 100:
        return make_error(ErrorCode.INVALID_PARAMETER, "query must be 1-100 characters.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 25:
        return make_error(ErrorCode.INVALID_PARAMETER, f"limit must be 1-25, got {limit!r}")
    t, now_dt = _now(now)
    try:
        events, stale = _search_events(query, active_only, 10, t)
    except PolymarketUnavailable as exc:
        return _envelope_for(exc, "Polymarket search unavailable")

    per_event = max(1, min(5, limit))
    picked: List[dict] = []
    more_in_events = 0
    for ev in events:
        mks = [mk for mk in ev["markets"] if not active_only or _open_now(mk, now_dt)]
        mks.sort(key=lambda mk: -(mk["vol24"] or 0.0))
        more_in_events += max(0, len(mks) - per_event)
        picked.extend(mks[:per_event])
    rows = [_row(mk) for mk in picked]
    # Thin ones last: a two-dollar market must never top the list.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["quality"] == "thin")
    rows = [rows[i] for i in order]
    omitted = max(0, len(rows) - limit) + more_in_events
    rows = rows[:limit]
    thin = sum(1 for r in rows if r["quality"] == "thin")

    solid = [r for r in rows if r["quality"] != "thin"]
    if not rows:
        read = (f"No {'open ' if active_only else ''}Polymarket market matches '{query}'.")
    elif not solid:
        read = (f"{len(rows)} market(s) for '{query}', all thin: too little money behind "
                "them to read as a signal.")
    else:
        top = max(solid, key=lambda r: r["volume_24h_usd"] or 0)
        name, pct = next(iter(top["outcomes"].items()), ("?", None))
        chg = top["change_24h_pp"]
        read = (f"{len(rows)} market(s) for '{query}'. Most traded today: "
                f"{top['question']} {name} {pct}%"
                + (f" ({chg:+.1f} pp 24h)" if chg is not None else "")
                + (f"; {thin} thin, listed last" if thin else "") + ".")
    return {
        "read": read,
        "query": query,
        "markets": rows,
        "omitted": omitted or None,
        "thin_markets": thin,
        "units": _UNITS,
        "price_basis_note": ("mid = midpoint of best bid/ask; last_trade = used when the "
                             "spread is over 10 cents; both measured."),
        "as_of": _iso(now_dt),
        "sources": {"polymarket_search": _status(stale)},
        "unavailable_sources": [],
        "source": "Polymarket Gamma API, public, no key",
        "note": _NOTE,
    }


# ── 2. Crypto odds ────────────────────────────────────────────────────────────

def _number(text: str) -> Optional[float]:
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?(?![A-Za-z])", text or "")
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    mult = {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1.0)
    return value * mult


def _monotone_down(values: List[float], weights: List[float]) -> List[float]:
    """Closest non-increasing sequence (pool adjacent violators, weighted)."""
    blocks: List[List[float]] = []  # [weighted sum, weight, count]
    for v, w in zip(values, weights):
        blocks.append([v * w, w, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, ww, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += ww
            blocks[-1][2] += c
    out: List[float] = []
    for s, w, c in blocks:
        out.extend([s / w] * int(c))
    return out


def _quantile(points: List[Tuple[float, float]], target: float) -> Any:
    """Price where P(above) crosses ``target``; '<K' or '>K' beyond the ladder."""
    if not points:
        return None
    if points[0][1] < target:
        return f"<{points[0][0]:g}"
    if points[-1][1] > target:
        return f">{points[-1][0]:g}"
    for (k1, p1), (k2, p2) in zip(points, points[1:]):
        if p1 >= target >= p2:
            if p1 - p2 < 1e-12:
                return _round_price((k1 + k2) / 2.0)
            return _round_price(k1 + (p1 - target) / (p1 - p2) * (k2 - k1))
    return None


def _round_price(x: float) -> Any:
    """A price at a sensible precision, as an int when it is whole."""
    if x >= 1000:
        return int(round(x))
    x = round(x, 1) if x >= 10 else round(x, 3)
    return int(x) if float(x).is_integer() else x


def _ladder_from_above(ev: dict) -> Tuple[List[Tuple[float, float]], List[dict], int]:
    """(cleaned [(strike, P(above))], markets used, strikes moved by cleaning)."""
    raw = []
    for mk in ev["markets"]:
        if mk["p"] is None:
            continue
        k = _number(mk["label"]) or _number(re.sub(r"^.*?\$", "", mk["question"]))
        if k is not None:
            raw.append((k, mk["p"], max(mk["liq"] or 0.0, 100.0), mk))
    raw.sort(key=lambda r: r[0])
    if len(raw) < 2:
        return [], [r[3] for r in raw], 0
    cleaned = _monotone_down([r[1] for r in raw], [r[2] for r in raw])
    moved = sum(1 for r, c in zip(raw, cleaned) if abs(r[1] - c) > 0.001)
    return [(r[0], c) for r, c in zip(raw, cleaned)], [r[3] for r in raw], moved


def _bucket(label: str) -> Optional[Tuple[Optional[float], Optional[float]]]:
    text = (label or "").replace("$", "").strip()
    if text.startswith("<"):
        hi = _number(text)
        return (None, hi) if hi is not None else None
    if text.startswith(">"):
        lo = _number(text)
        return (lo, None) if lo is not None else None
    m = re.match(r"([\d,\.]+\s*[kK]?)\s*-\s*([\d,\.]+\s*[kK]?)", text)
    if m:
        lo, hi = _number(m.group(1)), _number(m.group(2))
        if lo is not None and hi is not None:
            return lo, hi
    return None


def _ladder_from_range(ev: dict) -> Tuple[List[Tuple[float, float]], List[dict], Optional[float]]:
    """Price buckets turned into [(boundary, P(above))]; also their raw sum."""
    buckets = []
    for mk in ev["markets"]:
        b = _bucket(mk["label"])
        if b is not None and mk["p"] is not None:
            buckets.append((b[0], b[1], mk["p"], mk))
    total = sum(b[2] for b in buckets)
    if len(buckets) < 3 or total <= 0:
        return [], [b[3] for b in buckets], None
    bounds = sorted({b[0] for b in buckets if b[0] is not None})
    points = [(k, sum(b[2] for b in buckets if b[0] is not None and b[0] >= k) / total)
              for k in bounds]
    return points, [b[3] for b in buckets], total


def _spot(perp: str) -> Optional[float]:
    from tradingview_mcp.core.services import binance_service as bn

    return _f((bn.get_premium_index(perp) or {}).get("markPrice"))


def _expiry_view(ev: dict, kind: str, now_dt: datetime, spot: Optional[float]) -> Optional[dict]:
    if kind == "above":
        points, used, moved = _ladder_from_above(ev)
        raw_sum = None
    else:
        points, used, raw_sum = _ladder_from_range(ev)
        moved = 0
    if len(points) < 2:
        return None
    liq = sum(mk["liq"] or 0.0 for mk in used)
    vol24 = sum(mk["vol24"] or 0.0 for mk in used)
    grade = "thin" if liq < 10_000 else "light" if liq < 50_000 or vol24 < 2_000 else "ok"
    median = _quantile(points, 0.5)
    # The informative part of the ladder, plus one settled strike either side.
    shown = [i for i, (_, p) in enumerate(points) if 0.02 <= p <= 0.98]
    lo = max(0, (shown[0] - 1) if shown else 0)
    hi = min(len(points), (shown[-1] + 2) if shown else len(points))
    hours = (ev["end"] - now_dt).total_seconds() / 3600 if ev["end"] else None
    out = {
        "expiry": _iso(ev["end"]) if ev["end"] else None,
        "in_hours": round(hours, 1) if hours is not None else None,
        "from": "above-strike ladder" if kind == "above" else "price-range buckets",
        "median": median,
        "range_80": [_quantile(points, 0.9), _quantile(points, 0.1)],
        "p_above": [[_round_price(k), _pct(p)] for k, p in points[lo:hi]],
        "liquidity_usd": _usd(liq),
        "volume_24h_usd": _usd(vol24),
        "quality": grade,
        "event_slug": ev["slug"],
    }
    if isinstance(median, (int, float)) and spot:
        out["median_vs_spot_pct"] = round((median / spot - 1.0) * 100.0, 2)
    if moved:
        out["monotonic_fixes"] = moved
    if raw_sum is not None and abs(raw_sum - 1.0) > 0.03:
        out["buckets_summed_pct"] = _pct(raw_sum)
    return out


def _pick_expiries(events: List[dict], t: float) -> List[dict]:
    live = [ev for ev in events if ev["end"] and ev["end"].timestamp() - t >= _MIN_HORIZON_S
            and not ev["closed"]]
    live.sort(key=lambda ev: ev["end"])
    if not live:
        return []
    week = [ev for ev in live if ev["end"].timestamp() - t <= _WEEK_HORIZON_S]
    far = week[-1] if week else live[-1]
    return [live[0]] if far is live[0] else [live[0], far]


def _touch_view(ev: dict, now_dt: datetime) -> Optional[dict]:
    up, down, touched_up, touched_down = [], [], [], []
    for mk in ev["markets"]:
        level = _number(mk["label"]) or _number(re.sub(r"^.*?\$", "", mk["question"]))
        if level is None or mk["p"] is None:
            continue
        text = f"{mk['label']} {mk['question']}".lower()
        rising = "↑" in mk["label"] or bool(re.search(r"\b(reach|hit|above)\b", text))
        falling = "↓" in mk["label"] or bool(re.search(r"\b(dip|fall|below|drop)\b", text))
        if rising == falling:
            continue
        if mk["closed"]:
            if mk["p"] >= 0.99:
                (touched_up if rising else touched_down).append(level)
            continue
        (up if rising else down).append((level, mk["p"]))
    if not up and not down:
        return None
    up.sort(key=lambda r: r[0])
    down.sort(key=lambda r: -r[0])
    out = {
        "ends": _iso(ev["end"]) if ev["end"] else None,
        "up": [[_round_price(k), _pct(p)] for k, p in up[:3]],
        "down": [[_round_price(k), _pct(p)] for k, p in down[:3]],
        "event_slug": ev["slug"],
    }
    if touched_up:
        out["touched_up_to"] = _round_price(max(touched_up))
    if touched_down:
        out["touched_down_to"] = _round_price(min(touched_down))
    return out


def _fed_view(events: List[dict], now_dt: datetime) -> Optional[dict]:
    cands = [ev for ev in events if _FED_TITLE.search(ev["title"]) and not ev["closed"]
             and ev["end"] and ev["end"] > now_dt and (ev["liq"] or 0.0) >= _MACRO_MIN_LIQ_USD]
    if not cands:
        return None
    ev = min(cands, key=lambda e: e["end"])
    mks = [mk for mk in ev["markets"] if _open_now(mk, now_dt) and mk["p"] is not None]
    mks.sort(key=lambda mk: -mk["p"])
    if not mks:
        return None
    return {
        "event": ev["title"],
        "resolves": _date(ev["end"]),
        "in_days": round((ev["end"] - now_dt).total_seconds() / 86_400, 1),
        "outcomes": [{"outcome": mk["label"] or mk["question"], "pct": _pct(mk["p"]),
                      "change_24h_pp": _pct(mk["chg_1d"]), "change_7d_pp": _pct(mk["chg_1w"])}
                     for mk in mks[:4]],
        "liquidity_usd": _usd(ev["liq"]),
        "volume_24h_usd": _usd(ev["vol24"]),
        "quality": _quality({"liq": ev["liq"], "vol": sum(mk["vol"] or 0 for mk in ev["markets"]),
                             "vol24": ev["vol24"]}),
        "event_slug": ev["slug"],
    }


def _macro_rows(events: List[dict], musts: Tuple[Any, ...], exclude_re: Any,
                now_dt: datetime) -> List[dict]:
    seen, rows = set(), []
    for ev in events:
        if ev["slug"] in seen or ev["closed"]:
            continue
        seen.add(ev["slug"])
        open_mks = [mk for mk in ev["markets"] if _open_now(mk, now_dt)]
        if len(open_mks) != 1:  # a single yes/no question, not a ladder of sub-markets
            continue
        mk = open_mks[0]
        text = f"{ev['title']} {mk['question']}"
        if not all(rx.search(text) for rx in musts) or (exclude_re and exclude_re.search(text)):
            continue
        if (mk["liq"] or 0.0) < _MACRO_MIN_LIQ_USD or mk["p"] is None:
            continue
        rows.append(mk)
    rows.sort(key=lambda mk: -(mk["liq"] or 0.0))
    return [_brief(mk) for mk in rows[:_MACRO_KEEP]]


def _fmt_price(x: Any) -> str:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{x / 1000:.1f}k" if x >= 10_000 else f"{x:g}"
    return str(x)


def crypto_odds(now: Optional[float] = None) -> dict:
    """BTC/ETH/SOL implied price distributions and the macro markets that move crypto."""
    t, now_dt = _now(now)
    sources: Dict[str, str] = {}
    jobs: Dict[str, Callable[[], Any]] = {}
    for asset, cfg in _ASSETS.items():
        jobs[f"{asset} above-strikes"] = (lambda c=cfg: _series_events((c["above"],), t))
        jobs[f"binance mark {asset}"] = (lambda c=cfg: (_spot(c["perp"]), None))
    jobs["touch ladders"] = lambda: _series_events(
        tuple(c["touch"] for c in _ASSETS.values()), t, limit=9)
    jobs["search: fed decision"] = lambda: _search_events("fed decision", True, 10, t)
    for cat, queries, _, _ in _MACRO:
        for q in queries:
            jobs[f"search: {q}"] = (lambda q=q: _search_events(q, True, 10, t))

    results: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                value, stale = fut.result()
                results[name] = value
                sources[name] = _status(stale)
                if value is None:
                    sources[name] = "failed: no price in the answer"
            except Exception as exc:  # noqa: BLE001 - one dead feed never sinks the rest
                results[name] = None
                sources[name] = f"failed: {str(exc)[:120]}"

    assets: Dict[str, Any] = {}
    touch_events = results.get("touch ladders") or []
    for asset, cfg in _ASSETS.items():
        spot = results.get(f"binance mark {asset}")
        expiries = []
        for ev in _pick_expiries(results.get(f"{asset} above-strikes") or [], t):
            view = _expiry_view(ev, "above", now_dt, spot)
            if view:
                expiries.append(view)
        if not expiries:
            name = f"{asset} price-ranges"
            try:
                evs, stale = _series_events((cfg["range"],), t)
                sources[name] = _status(stale)
                for ev in _pick_expiries(evs, t):
                    view = _expiry_view(ev, "range", now_dt, spot)
                    if view:
                        expiries.append(view)
            except Exception as exc:  # noqa: BLE001
                sources[name] = f"failed: {str(exc)[:120]}"
        touch = None
        mine = [ev for ev in touch_events if ev["series"] == cfg["touch"]]
        for ev in _pick_expiries(mine, t)[:1]:
            touch = _touch_view(ev, now_dt)
        assets[asset] = {
            "spot": _round_price(spot) if spot else None,
            "expiries": expiries or None,
            "touch_this_week": touch,
        }
        if not expiries:
            assets[asset]["missing"] = "no open price ladder with usable prices"

    fed = _fed_view(results.get("search: fed decision") or [], now_dt)
    macro: Dict[str, Any] = {"fed_next_meeting": fed}
    for cat, queries, musts, exclude_re in _MACRO:
        pool_events: List[dict] = []
        for q in queries:
            pool_events.extend(results.get(f"search: {q}") or [])
        macro[cat] = _macro_rows(pool_events, musts, exclude_re, now_dt)

    unavailable = sorted(n for n, s in sources.items() if s.startswith("failed"))
    have_assets = any(a["expiries"] for a in assets.values())
    have_macro = fed is not None or any(macro[c] for c, *_ in _MACRO)
    if not have_assets and not have_macro and all(
            sources.get(n, "").startswith("failed") for n in jobs if "binance" not in n):
        return make_error(ErrorCode.UPSTREAM_ERROR,
                          "Polymarket unavailable: every odds source failed.",
                          retryable=True, unavailable_sources=unavailable)

    bits = []
    for asset, a in assets.items():
        if not a["expiries"]:
            continue
        e0 = a["expiries"][0]
        lo, hi = e0["range_80"]
        day = (e0["expiry"] or "")[5:10]
        bit = (f"{asset} {day}: median {_fmt_price(e0['median'])}"
               + (f" (spot {_fmt_price(a['spot'])})" if a["spot"] else "")
               + f", 80% {_fmt_price(lo)}-{_fmt_price(hi)}")
        if e0["quality"] == "thin":
            bit += " [thin]"
        bits.append(bit)
    if fed:
        lead = fed["outcomes"][0]
        bits.append(f"Fed {fed['resolves']}: {lead['outcome']} {lead['pct']}%")
    recession = macro.get("recession") or []
    if recession:
        # The longest horizon says most about the cycle; one settling this
        # month is nearly decided already.
        row = max(recession, key=lambda r: r["end_date"] or "")
        bits.append(f"{row['question']} {row['yes_pct']}%")
    if unavailable:
        bits.append(f"{len(unavailable)} source(s) unavailable")
    return {
        "read": "; ".join(bits) + "." if bits else "No usable Polymarket odds right now.",
        "assets": assets,
        "macro": macro,
        "units": _UNITS + "; prices in USD",
        "method": ("p_above: P(price above strike at expiry), from each market's mid "
                   "(measured), made monotonic across strikes. median and range_80 "
                   "(10th-90th percentile) are estimated by linear interpolation between "
                   "listed strikes; '<K' or '>K' means beyond the listed ones. "
                   "touch_this_week: P(price trades at the level before the week ends), "
                   "a different question from where it closes. spot: Binance perp mark."),
        "as_of": _iso(now_dt),
        "sources": sources,
        "unavailable_sources": unavailable,
        "source": "Polymarket Gamma API (public, no key); spot from Binance",
        "note": _NOTE,
    }


# ── 3. One market ─────────────────────────────────────────────────────────────

def _parse_ref(ref: str) -> Tuple[Optional[str], Optional[str], str]:
    """(event slug from a URL, market slug from a URL, bare reference)."""
    text = ref.strip()
    if "polymarket.com" in text:
        path = urllib.parse.urlsplit(text if "://" in text else "https://" + text).path
        parts = [p for p in path.split("/") if p]
        if "event" in parts:
            i = parts.index("event")
            ev = parts[i + 1] if len(parts) > i + 1 else None
            mk = parts[i + 2] if len(parts) > i + 2 else None
            return ev, mk, mk or ev or text
        if "market" in parts:
            i = parts.index("market")
            mk = parts[i + 1] if len(parts) > i + 1 else None
            return None, mk, mk or text
    return None, None, text


def _history_view(points: List[Tuple[int, float]], days: int, t: float,
                  current: Optional[float] = None) -> Optional[dict]:
    """The probability at each UTC day's close over the window, then today's
    live price; each move is dated by the day it happened.

    A point is the close of the day its timestamp minus one second falls in:
    a bucket stamped 00:00 on D is D-1's close, and the 23:59 point that ends
    the window is yesterday's. ``days`` moves are kept, from the close
    ``days`` days back to now."""
    today = datetime.fromtimestamp(t, timezone.utc).date()
    first = today - timedelta(days=days)
    by_day: "OrderedDict[str, float]" = OrderedDict()
    for ts, price in points:  # oldest first, so a later stamp for the same day wins
        day = datetime.fromtimestamp(ts - 1, timezone.utc).date()
        if first <= day < today:
            by_day[day.isoformat()] = price
    if not by_day:
        return None
    live = [p for ts, p in points if datetime.fromtimestamp(ts - 1, timezone.utc).date() == today]
    basis = "probability at each UTC day's close"
    if current is not None or live:
        by_day[today.isoformat()] = current if current is not None else live[-1]
        basis += "; the last entry is today's live price"
    series = list(by_day.items())
    moves = [{"date": d2, "change_pp": round((p2 - p1) * 100.0, 1)}
             for (_, p1), (d2, p2) in zip(series, series[1:])]
    moves = [m for m in moves if abs(m["change_pp"]) >= 0.1]
    moves.sort(key=lambda m: -abs(m["change_pp"]))
    prices = [p for _, p in series]
    return {
        "basis": basis,
        "daily_pct": [[d, _pct(p)] for d, p in series],
        "net_change_pp": round((prices[-1] - prices[0]) * 100.0, 1),
        "high_pct": _pct(max(prices)),
        "low_pct": _pct(min(prices)),
        "biggest_moves": moves[:3],
    }


def market(slug_or_id: str, history_days: int = 7, now: Optional[float] = None) -> dict:
    """One market's odds with its probability at each UTC day's close over
    ``history_days`` days, then today's live price, and the biggest daily moves."""
    ref = (slug_or_id or "").strip()
    if not ref or len(ref) > 300:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "slug_or_id must be a market slug, numeric id, condition id or "
                          "polymarket.com link.")
    if isinstance(history_days, bool) or not isinstance(history_days, int) \
            or not 1 <= history_days <= 30:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"history_days must be 1-30, got {history_days!r}")
    t, now_dt = _now(now)
    url_event, url_market, bare = _parse_ref(ref)
    sources: Dict[str, str] = {}
    found: List[dict] = []
    event: Optional[dict] = None
    field, value = None, None
    if url_market:
        field, value = "slug", url_market
    elif re.fullmatch(r"\d{1,12}", bare):
        field, value = "id", bare
    elif re.fullmatch(r"0x[0-9a-fA-F]{64}", bare):
        field, value = "condition_ids", bare.lower()
    elif not url_event:
        field, value = "slug", bare
    try:
        if field:
            found, stale = _lookup_markets(field, value, t)
            sources["polymarket_market"] = _status(stale)
        if not found and field in (None, "slug"):
            evs, stale = _lookup_event(url_event or bare, t)
            sources["polymarket_event"] = _status(stale)
            if evs:
                event = evs[0]
                if len(event["markets"]) == 1:
                    found = event["markets"]
    except PolymarketUnavailable as exc:
        return _envelope_for(exc, "Polymarket lookup unavailable")

    if not found and event is None:
        return make_error(ErrorCode.NO_DATA,
                          f"No Polymarket market or event matches '{ref}'. Use polymarket_search "
                          "to find a slug.", retryable=False)
    if not found:
        return _event_view(event, now_dt, sources)

    mk = found[0]
    out: Dict[str, Any] = {"market": _row(mk)}
    out["market"].update({
        "spread": round(mk["spread"], 3) if mk["spread"] is not None else None,
        "open": _open_now(mk, now_dt),
        "rules": mk["rules"] or None,
        "url": (f"https://polymarket.com/event/{mk['event_slug']}" if mk["event_slug"]
                else None),
    })
    unavailable: List[str] = []
    history = None
    if mk["tokens"]:
        try:
            points, stale = _history(mk["tokens"][0], history_days, t)
            sources["polymarket_price_history"] = _status(stale)
            history = _history_view(points, history_days, t, mk["p"])
            if history is None:
                sources["polymarket_price_history"] = "empty: no trades in the window"
        except PolymarketUnavailable as exc:
            sources["polymarket_price_history"] = f"failed: {exc}"
            unavailable.append("polymarket_price_history")
    else:
        sources["polymarket_price_history"] = "skipped: the market lists no token"
    if history:
        history["of"] = mk["outcomes"][0] if mk["outcomes"] else "Yes"
    out["history"] = history

    row = out["market"]
    name, pct = next(iter(row["outcomes"].items()), ("?", None))
    read = f"{mk['question']} {name} {pct}%"
    if history and history["net_change_pp"] is not None:
        read += f", {history['net_change_pp']:+.1f} pp over {history_days} d"
    elif row["change_7d_pp"] is not None:
        read += f", {row['change_7d_pp']:+.1f} pp over 7 d"
    if row["quality"] == "thin":
        read += ". THIN market: too little money to read as a signal"
    elif row["quality"] == "light":
        read += ". Light market: indicative only"
    if not out["market"]["open"]:
        read += ". Not trading (closed or past its end date)"
    out.update({
        "read": read + ".",
        "units": _UNITS,
        "as_of": _iso(now_dt),
        "sources": sources,
        "unavailable_sources": unavailable,
        "source": "Polymarket Gamma API and Data API price history, public, no key",
        "note": _NOTE,
    })
    return out


def _event_view(event: dict, now_dt: datetime, sources: Dict[str, str]) -> dict:
    mks = sorted(event["markets"], key=lambda mk: (not _open_now(mk, now_dt), -(mk["p"] or 0.0)))
    rows = []
    for mk in mks[:15]:
        first = mk["outcomes"][0] if mk["outcomes"] else "Yes"
        rows.append({
            "outcome": mk["label"] or mk["question"],
            "pct": _pct(mk["p"]),
            "of": first if first.lower() != "yes" else None,
            "change_24h_pp": _pct(mk["chg_1d"]),
            "change_7d_pp": _pct(mk["chg_1w"]),
            "volume_24h_usd": _usd(mk["vol24"]),
            "liquidity_usd": _usd(mk["liq"]),
            "open": _open_now(mk, now_dt),
            "quality": _quality(mk),
            "slug": mk["slug"],
        })
    lead = next((r for r in rows if r["quality"] != "thin" and r["open"]), None)
    read = f"{event['title']}: {len(event['markets'])} markets"
    if lead:
        read += f"; highest: {lead['outcome']} {lead['pct']}%"
    return {
        "read": read + ". Pass one market's slug for its daily history.",
        "event": {"title": event["title"], "slug": event["slug"],
                  "end_date": _date(event["end"]), "liquidity_usd": _usd(event["liq"]),
                  "volume_24h_usd": _usd(event["vol24"])},
        "markets": rows,
        "omitted": max(0, len(mks) - 15) or None,
        "units": _UNITS,
        "as_of": _iso(now_dt),
        "sources": sources,
        "unavailable_sources": [],
        "source": "Polymarket Gamma API, public, no key",
        "note": _NOTE,
    }

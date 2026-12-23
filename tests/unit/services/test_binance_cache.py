"""The Binance client's cache and rate-limit back-off. Offline.

What matters:
  * the cache cannot grow without limit on a server that runs for weeks:
    old entries go when new ones come, and past a cap the least recently
    used go first;
  * history pages are never cached, and settle ticks share one cache key;
  * a 429 or 418 pauses every call for as long as Binance asked, serving
    stale answers meanwhile, and is never retried into a ban, even by a call
    that was already waiting to retry;
  * a price to fill a paper trade at is never an old one: the weight pause
    does not hold it back, and while Binance refuses it fails, to be retried.
"""
import json
import time
import urllib.error

import pytest

from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import paper_pricing as px


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for var in ("TRADINGVIEW_MCP_BINANCE_CACHE_TTL", "TRADINGVIEW_MCP_BINANCE_STALE_TTL",
                "TRADINGVIEW_MCP_BINANCE_CACHE_ROWS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_BINANCE_RETRIES", "2")
    monkeypatch.setattr(bn.time, "sleep", lambda s: None)
    # Only the direct opener: a proxy configured on this machine must not
    # turn one fake call into two.
    monkeypatch.setattr(bn, "_openers", lambda: iter([bn.urllib.request.urlopen]))

    def reset():
        bn._cache.clear()
        bn._blocked_until = 0.0
        bn._block_reason = ""
        bn._soft_until = 0.0
        bn._soft_reason = ""
        bn._last_weight.clear()

    reset()
    yield
    reset()


class _Resp:
    def __init__(self, payload, headers=None):
        self._body = json.dumps(payload).encode()
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _kline(open_ms, price=100.0):
    return [open_ms, str(price), str(price + 1), str(price - 1), str(price),
            "10", open_ms + 59_999, "1000", 5, "5", "500", "0"]


def _klines_server(monkeypatch, calls, newest_ms=10_000 * 60_000):
    """Answers klines requests like Binance: the newest ``limit`` bars up to
    endTime (or now), one a minute."""
    def urlopen(req, timeout=None):
        url = req.full_url
        calls.append(url)
        query = dict(p.split("=") for p in url.split("?", 1)[1].split("&"))
        limit = int(query["limit"])
        end = int(query.get("endTime", newest_ms))
        last = end - end % 60_000
        first = max(0, last - (limit - 1) * 60_000)
        return _Resp([_kline(t) for t in range(first, last + 1, 60_000)])

    monkeypatch.setattr(bn.urllib.request, "urlopen", urlopen)


def _http_error(code, headers=None):
    return urllib.error.HTTPError("https://fapi.binance.com/x", code, "refused",
                                  headers or {}, None)


# ── Bounded ───────────────────────────────────────────────────────────────────

def test_the_cache_stays_bounded_after_thousands_of_distinct_keys():
    for i in range(5000):
        bn._cache_put(("k", i), {"n": i})
    assert len(bn._cache) <= bn._CACHE_MAX_ENTRIES
    assert ("k", 4999) in bn._cache, "the newest is kept"
    assert ("k", 0) not in bn._cache, "the oldest went first"


def test_kline_sized_answers_are_held_to_the_row_budget():
    page = [_kline(t) for t in range(1500)]
    for i in range(200):
        bn._cache_put(("klines", i), page)
    assert bn.cache_stats()["rows"] <= bn._CACHE_MAX_ROWS
    assert len(bn._cache) == bn._CACHE_MAX_ROWS // 1500


def test_the_row_budget_can_be_set(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_BINANCE_CACHE_ROWS", "3000")
    for i in range(10):
        bn._cache_put(("klines", i), [0] * 1000)
    assert len(bn._cache) == 3


def test_an_entry_older_than_the_stale_window_goes_when_another_comes():
    bn._cache_put(("old",), [1, 2, 3])
    ts, value = bn._cache[("old",)]
    bn._cache[("old",)] = (ts - 1801, value)
    bn._cache_put(("new",), [4])
    assert ("old",) not in bn._cache
    assert ("new",) in bn._cache


def test_a_stale_window_shorter_than_the_fresh_one_keeps_fresh_entries(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_BINANCE_STALE_TTL", "0")
    bn._cache_put(("a",), 1)
    bn._cache_put(("b",), 2)
    assert bn._cache_get(("a",)) == 1, "still inside the 60 s fresh window"


def test_what_was_read_recently_outlives_what_was_not(monkeypatch):
    monkeypatch.setattr(bn, "_CACHE_MAX_ENTRIES", 3)
    for name in ("a", "b", "c"):
        bn._cache_put((name,), name)
    assert bn._cache_get(("a",)) == "a"     # a is now the most recent
    bn._cache_put(("d",), "d")
    assert ("b",) not in bn._cache, "b was the least recently used"
    assert set(bn._cache) == {("a",), ("c",), ("d",)}


def test_one_answer_bigger_than_the_budget_is_still_kept(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_BINANCE_CACHE_ROWS", "10")
    bn._cache_put(("big",), list(range(50)))
    assert bn._cache_get(("big",)) == list(range(50))


# ── Klines ────────────────────────────────────────────────────────────────────

def test_settles_of_an_ageing_position_leave_few_big_entries(monkeypatch):
    calls = []
    _klines_server(monkeypatch, calls)
    # The settler asks for one bar more each minute a position stays open:
    # every count from 2 to the 1,500 ceiling, 1,499 settles.
    for needed in range(2, 1501):
        bars = bn.get_klines("BTCUSDT", "1m", needed)
        assert len(bars) == needed
    big = [k for k in bn._cache if "limit=" in k[3]
           and int(k[3].split("limit=")[1].split("&")[0]) >= 100]
    assert len(big) == 3, "one entry per weight band, not one per bar count"
    assert len(bn._cache) <= 98 + 3, "under 100 bars an entry is small"
    assert bn.cache_stats()["rows"] <= bn._CACHE_MAX_ROWS


def test_requests_ask_for_the_top_of_their_weight_band():
    assert bn._request_limit(2) == 2
    assert bn._request_limit(99) == 99
    assert bn._request_limit(100) == 499
    assert bn._request_limit(499) == 499
    assert bn._request_limit(500) == 1000
    assert bn._request_limit(1000) == 1000
    assert bn._request_limit(1001) == 1500
    assert bn._request_limit(1500) == 1500


def test_neighbouring_bar_counts_share_one_request_and_one_entry(monkeypatch):
    calls = []
    _klines_server(monkeypatch, calls)
    a = bn.get_klines("BTCUSDT", "5m", 150)
    b = bn.get_klines("BTCUSDT", "5m", 151)
    assert len(a) == 150 and len(b) == 151
    assert len(calls) == 1, "the second came from the cache"
    assert "limit=499" in calls[0]
    assert len(bn._cache) == 1
    assert a[-1]["complete"] is False and a[0]["complete"] is True
    assert a == b[1:], "the newest bars, exactly as a request for 150 returns"


def test_history_pages_are_not_cached(monkeypatch):
    calls = []
    _klines_server(monkeypatch, calls)
    bn.get_klines("BTCUSDT", "1h", 1500, end_ms=5_000 * 60_000)
    bn.get_klines("BTCUSDT", "1h", 1500, end_ms=5_000 * 60_000)
    assert len(calls) == 2, "read twice: never served from the cache"
    assert len(bn._cache) == 0


def test_a_long_history_leaves_only_its_first_page_in_the_cache(monkeypatch):
    calls = []
    _klines_server(monkeypatch, calls)
    monkeypatch.setattr(bn, "perpetual_symbols", lambda: ["BTCUSDT"])
    monkeypatch.setattr(bn, "spot_symbols", lambda: [])
    candles, label = bn.fetch_history("BTCUSDT", "1m", 6000)
    assert len(candles) == 6000
    assert "futures" in label
    assert len(calls) == 4
    assert len(bn._cache) == 1


# ── Rate limits ───────────────────────────────────────────────────────────────

def test_a_429_pauses_every_call_for_as_long_as_binance_asked(monkeypatch):
    calls = []

    def refused(req, timeout=None):
        calls.append(req.full_url)
        raise _http_error(429, {"Retry-After": "30"})

    monkeypatch.setattr(bn.urllib.request, "urlopen", refused)
    with pytest.raises(bn.BinanceUnavailable) as err:
        bn._fetch("/fapi/v1/test", {"symbol": "BTCUSDT"})
    assert "slow down" in str(err.value)
    assert len(calls) == 1, "a 429 is never retried"
    assert 28 <= bn.blocked_for() <= 30

    with pytest.raises(bn.BinanceUnavailable):
        bn._fetch("/fapi/v1/other", {"symbol": "ETHUSDT"})
    assert len(calls) == 1, "nothing else goes out while paused"
    assert bn.cache_stats()["pause_reason"] == "HTTP 429"


def test_a_ban_without_retry_after_uses_the_default_cool_down(monkeypatch):
    def banned(req, timeout=None):
        raise _http_error(418)

    monkeypatch.setattr(bn.urllib.request, "urlopen", banned)
    with pytest.raises(bn.BinanceUnavailable):
        bn._fetch("/fapi/v1/test")
    assert 118 <= bn.blocked_for() <= 120


def test_while_paused_the_stale_answer_is_served(monkeypatch):
    key = ("binance", bn._BASE, "/fapi/v1/test", "symbol=BTCUSDT")
    bn._cache_put(key, {"stale": True})
    ts, value = bn._cache[key]
    bn._cache[key] = (ts - 300, value)
    calls = []

    def refused(req, timeout=None):
        calls.append(1)
        raise _http_error(429, {"Retry-After": "10"})

    monkeypatch.setattr(bn.urllib.request, "urlopen", refused)
    assert bn._fetch("/fapi/v1/test", {"symbol": "BTCUSDT"}) == {"stale": True}
    assert bn._fetch("/fapi/v1/test", {"symbol": "BTCUSDT"}) == {"stale": True}
    assert len(calls) == 1


def test_calls_resume_once_the_pause_is_over(monkeypatch):
    bn._block(30, "HTTP 429")
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp({"ok": 1}))
    with pytest.raises(bn.BinanceUnavailable):
        bn._fetch("/fapi/v1/test")
    bn._blocked_until = time.time() - 1
    assert bn._fetch("/fapi/v1/test") == {"ok": 1}


def test_an_absurd_retry_after_is_capped():
    bn._block(10 ** 9, "HTTP 418")
    assert bn.blocked_for() <= bn._MAX_COOL_DOWN_S


def test_other_errors_are_still_retried(monkeypatch):
    calls = []

    def flaky(req, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise _http_error(502)
        return _Resp({"ok": 1})

    monkeypatch.setattr(bn.urllib.request, "urlopen", flaky)
    assert bn._fetch("/fapi/v1/test") == {"ok": 1}
    assert len(calls) == 3
    assert bn.blocked_for() == 0


def test_weight_near_the_limit_pauses_until_the_next_minute(monkeypatch):
    monkeypatch.setattr(
        bn.urllib.request, "urlopen",
        lambda req, timeout=None: _Resp({"ok": 1}, {"X-MBX-USED-WEIGHT-1M": "2300"}))
    assert bn._fetch("/fapi/v1/test") == {"ok": 1}, "this answer is still used"
    assert 0 < bn.blocked_for() <= 61
    assert bn.cache_stats()["last_used_weight"] == {bn._BASE: 2300}


def test_ordinary_weight_does_not_pause(monkeypatch):
    monkeypatch.setattr(
        bn.urllib.request, "urlopen",
        lambda req, timeout=None: _Resp({"ok": 1}, {"X-MBX-USED-WEIGHT-1M": "40"}))
    bn._fetch("/fapi/v1/test")
    assert bn.blocked_for() == 0


def test_a_weight_pause_never_shortens_a_refusal(monkeypatch):
    calls = []
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: calls.append(1) or _Resp({"ok": 1}))
    bn._block(50, "used weight 2200 of 2400 this minute", hard=False)
    bn._block(10, "HTTP 429")
    with pytest.raises(bn.BinanceUnavailable) as err:
        bn._fetch("/fapi/v1/depth", {"symbol": "BTCUSDT"}, stale_ok=False)
    assert "HTTP 429" in str(err.value)
    assert calls == [], "a refusal holds back every call, fresh or not"


def test_a_call_waiting_to_retry_does_not_go_out_once_another_was_refused(monkeypatch):
    sent = []

    def times_out(req, timeout=None):
        sent.append(bn.blocked_for() > 0)
        raise urllib.error.URLError("timed out")

    def sleep_while_another_call_gets_a_429(seconds):
        bn._block(60, "HTTP 429")

    monkeypatch.setattr(bn.urllib.request, "urlopen", times_out)
    monkeypatch.setattr(bn.time, "sleep", sleep_while_another_call_gets_a_429)
    with pytest.raises(bn.BinanceUnavailable) as err:
        bn._fetch("/fapi/v1/premiumIndex", {"symbol": "BTCUSDT"})
    assert sent == [False], "the retries never go out after the 429"
    assert "resume in" in str(err.value)


def test_a_retry_that_finds_a_pause_serves_the_stale_answer(monkeypatch):
    key = ("binance", bn._BASE, "/fapi/v1/test", "")
    bn._cache_put(key, {"stale": True})
    ts, value = bn._cache[key]
    bn._cache[key] = (ts - 300, value)
    sent = []

    def times_out(req, timeout=None):
        sent.append(1)
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(bn.urllib.request, "urlopen", times_out)
    monkeypatch.setattr(bn.time, "sleep", lambda s: bn._block(60, "HTTP 418"))
    assert bn._fetch("/fapi/v1/test") == {"stale": True}
    assert sent == [1]


def test_refusals_of_the_request_itself_are_not_worth_retrying(monkeypatch):
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(_http_error(400)))
    with pytest.raises(bn.BinanceUnavailable) as err:
        bn._fetch("/fapi/v1/premiumIndex", {"symbol": "NOPEUSDT"})
    assert err.value.transient is False

    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(_http_error(502)))
    with pytest.raises(bn.BinanceUnavailable) as err:
        bn._fetch("/fapi/v1/premiumIndex", {"symbol": "BTCUSDT"})
    assert err.value.transient is True


# ── A price to fill at is never an old one ────────────────────────────────────

_MARK_KEY = ("binance", bn._BASE, "/fapi/v1/premiumIndex", "symbol=BTCUSDT")


def _stale_mark(price="50000", age_s=1200):
    """BTC's mark price as read ``age_s`` ago: past the fresh window, still
    inside the stale one."""
    with bn._cache_lock:
        bn._cache[_MARK_KEY] = (time.time() - age_s,
                                {"symbol": "BTCUSDT", "markPrice": price})


def test_the_weight_pause_never_fills_a_trade_at_an_old_price(monkeypatch):
    calls = []

    def binance(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if "premiumIndex" in url:
            return _Resp({"symbol": "BTCUSDT", "markPrice": "51000"},
                         {"X-MBX-USED-WEIGHT-1M": "2205"})
        # A heavy history page brings the minute's weight near the limit.
        # Binance has refused nothing.
        return _Resp([_kline(0)] * 1500, {"X-MBX-USED-WEIGHT-1M": "2200"})

    monkeypatch.setattr(bn.urllib.request, "urlopen", binance)
    _stale_mark("50000")
    bn.get_klines("ETHUSDT", "1h", 1500, end_ms=1_700_000_000_000)
    assert bn.blocked_for() > 0, "the weight pause is on"

    price, source = px.mark_price("BTC", "futures")
    assert price == 51000.0, "the price now, not the one cached 20 minutes ago"
    assert source == "Binance futures mark price"
    assert sum("premiumIndex" in u for u in calls) == 1


def test_the_weight_pause_still_answers_scans_from_the_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: calls.append(1) or _Resp({"x": 1}))
    _stale_mark("50000")
    bn._block(30, "used weight 2200 of 2400 this minute", hard=False)
    assert bn.get_premium_index("BTCUSDT")["markPrice"] == "50000"
    assert calls == [], "funding for a scan may be minutes old: nothing is sent"
    assert bn.cache_stats()["refused"] is False


def test_while_binance_refuses_a_fill_price_fails_instead_of_going_stale(monkeypatch):
    calls = []
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: calls.append(1) or _Resp({}))
    _stale_mark("50000")
    bn._block(45, "HTTP 429")
    with pytest.raises(bn.BinanceUnavailable) as err:
        px.mark_price("BTC", "futures")
    assert err.value.transient, "a failure to retry, not an unknown symbol"
    assert "resume in" in str(err.value)
    assert calls == [], "nothing goes out while Binance refuses"
    assert bn.cache_stats()["refused"] is True


def test_an_unknown_symbol_is_still_reported_as_one(monkeypatch):
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(_http_error(400)))
    with pytest.raises(px.PriceUnavailable):
        px.mark_price("NOPE", "futures")


def test_opening_a_trade_while_binance_refuses_says_to_try_again(monkeypatch, tmp_path):
    from tradingview_mcp.core.services import paper_store as store
    from tradingview_mcp.core.services import paper_trading_service as svc

    monkeypatch.setenv("TRADINGVIEW_MCP_PAPER_DB", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setattr(bn.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp({}))
    store._initialised.clear()
    try:
        svc.reset_wallet(10000.0)
        _stale_mark("50000")
        bn._block(45, "HTTP 429")
        out = svc.open_trade("BTC", "long", 100.0)
        assert store.list_positions(store.OPEN) == [], "nothing was filled"
    finally:
        store._initialised.clear()
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert out["error"]["retryable"] is True
    assert "resume in" in out["error"]["message"]

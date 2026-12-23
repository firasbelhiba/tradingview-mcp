"""Derivatives and on-chain reads, offline.

Every feed is faked with payloads shaped like the live ones (Deribit, DefiLlama,
CoinGecko, mempool.space, Binance klines), so these tests need no network and
run in well under a second. What matters:

  * the numbers: max pain, implied move, skew sign, DVOL change and
    percentile, dominance estimate, supply totals;
  * a failed feed is named in ``unavailable_sources`` and never reported as
    a zero;
  * the cache answers inside its window, serves a flagged stale copy while a
    source fails, pauses a host after a 429, and stays bounded;
  * the outputs stay compact, because agents pay for every token.
"""
import asyncio
import json
import math
import urllib.error
from datetime import datetime, timezone

import pytest

from tradingview_mcp.core.services import binance_service
from tradingview_mcp.core.services import derivs_onchain_service as svc

NOW = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc).timestamp()
DAY = 86400.0
MAX_CHARS = 1700   # "about 1.5k": a little headroom for longer symbol names
_REAL_HTTP_GET = svc._http_get


class FakeNet:
    """Answers by URL substring; records every URL asked for."""

    def __init__(self):
        self.routes = {}
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        for needle, answer in self.routes.items():
            if needle in url:
                if isinstance(answer, BaseException):
                    raise answer
                return answer(url) if callable(answer) else answer
        raise OSError(f"network disabled in unit tests: {url}")

    def count(self, needle):
        return sum(1 for u in self.calls if needle in u)


@pytest.fixture(autouse=True)
def net(monkeypatch):
    svc.reset_cache()
    fake = FakeNet()
    monkeypatch.setattr(svc, "_http_get", fake)

    def no_binance(*args, **kwargs):
        raise RuntimeError("binance disabled in unit tests")

    monkeypatch.setattr(binance_service, "get_klines", no_binance)
    yield fake
    svc.reset_cache()


def _size(out):
    return len(json.dumps(out, separators=(",", ":")))


def _http_error(code, retry_after=None):
    headers = {"Retry-After": str(retry_after)} if retry_after else {}
    return urllib.error.HTTPError("https://x", code, "err", headers, None)


# ── Deribit fixtures ──────────────────────────────────────────────────────────

def _row(name, oi, iv, und, index=46300.0):
    """One get_book_summary_by_currency row, as Deribit sends it."""
    return {"instrument_name": name, "open_interest": oi, "mark_iv": iv,
            "underlying_price": und, "estimated_delivery_price": index,
            "bid_price": 0.01, "ask_price": 0.011, "volume": 1.0,
            "mark_price": 0.0105, "base_currency": name.split("-")[0].split("_")[0],
            "creation_timestamp": int(NOW * 1000)}


def _btc_book():
    rows = [
        # A daily expiry holding a sliver of OI: settles in 17h, not "major".
        _row("BTC-24DEC26-46000-C", 2.0, 48.0, 46290.0),
        _row("BTC-24DEC26-46000-P", 2.0, 48.0, 46290.0),
        # The big Friday expiry. Heavy put OI at 52000 (in the money after a
        # fall) pulls max pain above spot, as on the live book.
        _row("BTC-25DEC26-46000-C", 20.0, 50.0, 46300.0),
        _row("BTC-25DEC26-46000-P", 20.0, 50.0, 46300.0),
        _row("BTC-25DEC26-48000-C", 100.0, 52.0, 46300.0),
        _row("BTC-25DEC26-52000-C", 50.0, 58.0, 46300.0),
        _row("BTC-25DEC26-40000-P", 60.0, 70.0, 46300.0),
        _row("BTC-25DEC26-44000-P", 80.0, 58.0, 46300.0),
        _row("BTC-25DEC26-52000-P", 200.0, 55.0, 46300.0),
        # An expired line the book still carries must be ignored.
        _row("BTC-20DEC26-46000-C", 999.0, 50.0, 46300.0),
        # A malformed name must be skipped, not crash the parse.
        _row("BTC-PERPETUAL", 5.0, None, 46300.0),
    ]
    # The ~37-day expiry carries a put skew: IV rises as strikes fall.
    fwd = 46500.0
    for k in range(30000, 72000, 2000):
        put_iv = 55.0 + 15.0 * max(0.0, (fwd - k) / fwd) * 4
        call_iv = 55.0
        rows.append(_row(f"BTC-29JAN27-{k}-C", 10.0, call_iv, fwd))
        rows.append(_row(f"BTC-29JAN27-{k}-P", 10.0, put_iv, fwd))
    rows.append(_row("BTC-26MAR27-50000-C", 40.0, 60.0, 47000.0))
    return {"jsonrpc": "2.0", "result": rows}


def _dvol_payload():
    """366 daily candles, 30.0 rising 0.1 a day, with three days overridden."""
    first = NOW - (NOW % DAY) - 365 * DAY
    closes = [round(30.0 + 0.1 * i, 1) for i in range(366)]
    closes[-31], closes[-8], closes[-1] = 70.0, 50.0, 60.0
    data = [[int((first + i * DAY) * 1000), c, c + 1, c - 1, c] for i, c in enumerate(closes)]
    return {"jsonrpc": "2.0", "result": {"data": data, "continuation": None}}


_HV = {"jsonrpc": "2.0", "result": [[int((NOW - 7200) * 1000), 55.0],
                                    [int((NOW - 3600) * 1000), 48.0]]}


def _deribit(net, book=None, dvol=None, hv=None):
    net.routes["get_book_summary_by_currency"] = book if book is not None else _btc_book()
    net.routes["get_volatility_index_data"] = dvol if dvol is not None else _dvol_payload()
    net.routes["get_historical_volatility"] = hv if hv is not None else _HV


# ── Options: the pieces ───────────────────────────────────────────────────────

def test_instrument_names_parse_including_linear_books_and_decimal_strikes():
    exp, strike, is_call = svc._parse_instrument("BTC-25DEC26-74000-P")
    assert datetime.fromtimestamp(exp, timezone.utc) == datetime(2026, 12, 25, 8, tzinfo=timezone.utc)
    assert (strike, is_call) == (74000.0, False)
    assert svc._parse_instrument("SOL_USDC-29JAN27-36-C")[1:] == (36.0, True)
    assert svc._parse_instrument("XRP_USDC-29JAN27-0d5-C")[1] == 0.5
    for bad in ("BTC-PERPETUAL", "BTC-25XYZ26-1-C", "BTC-25DEC26-abc-C", "BTC-25DEC26-1-X"):
        assert svc._parse_instrument(bad) is None


def test_black76_delta_and_interpolation_behave():
    atm = svc._delta(100.0, 100.0, 50.0, 30 / 365, True)
    assert 0.5 < atm < 0.53, "ATM forward call delta sits just above one half"
    put = svc._delta(100.0, 100.0, 50.0, 30 / 365, False)
    assert math.isclose(atm - put, 1.0)
    assert svc._delta(100.0, 0.0, 50.0, 0.1, True) is None
    assert svc._iv_at_delta([(0.2, 60.0), (0.3, 50.0)], 0.25) == pytest.approx(55.0)
    assert svc._iv_at_delta([(0.3, 60.0), (0.4, 50.0)], 0.25) is None


def test_dvol_change_and_percentile():
    block = svc._dvol_block(svc._parse_dvol(_dvol_payload()))
    assert block["now"] == 60.0
    assert block["chg_7d"] == 10.0 and block["chg_30d"] == -10.0
    # 301 of the ramp's values are <= 60, plus the two overrides now <= 60.
    assert block["pct_1y"] == round(100 * 303 / 366)
    assert block["range_1y"] == [30.0, 70.0]
    assert "history_days" not in block, "a full year needs no caveat"


# ── Options: the snapshot ─────────────────────────────────────────────────────

def test_btc_snapshot_numbers(net):
    _deribit(net)
    out = svc.options_snapshot("BTC", now=NOW)
    assert "error" not in out, out
    maj = out["major_expiry"]
    assert maj["date"] == "2026-12-25" and maj["weekday"] == "Fri"
    assert maj["max_pain"] == 52000, "ITM put OI pulls max pain above spot"
    assert maj["atm_iv"] == 50.0
    days = (datetime(2026, 12, 25, 8, tzinfo=timezone.utc).timestamp() - NOW) / DAY
    move = 0.50 * math.sqrt(days / 365)
    assert maj["implied_move_pct"] == round(move * 100, 1)
    assert maj["implied_move_usd"] == round(move * 46300.0)
    assert maj["put_call"] == round(360 / 170, 2)
    # The 17-hour daily expiry is under 1% of OI: not listed, not major.
    assert [e["date"] for e in out["next_expiries"]] == ["2026-12-25", "2027-01-29", "2027-03-26"]
    assert all(e["date"] != "2026-12-20" for e in out["next_expiries"]), "expired lines dropped"
    skew = out["skew_25d"]
    assert skew["expiry"] == "2027-01-29"
    assert skew["put_iv"] > skew["call_iv"] and skew["put_minus_call"] >= 2
    assert "downside hedging" in out["read"]
    assert out["dvol"]["now"] == 60.0 and out["dvol"]["realized_vol"] == 48.0
    assert out["dvol"]["iv_minus_rv"] == 12.0 and "rich vs realized" in out["read"]
    assert out["read"].startswith("BTC options price a ~")
    assert out["unavailable_sources"] == []
    assert set(out["sources"].values()) == {"ok"}
    assert "estimated" in out["basis"] and "measured" in out["basis"]
    assert out["as_of"].startswith("2026-12-23T15:00")
    assert _size(out) <= MAX_CHARS


def test_a_symmetric_smile_reads_as_balanced(net):
    rows = [r for r in _btc_book()["result"] if "29JAN27" not in r["instrument_name"]]
    for k in range(30000, 72000, 2000):
        rows.append(_row(f"BTC-29JAN27-{k}-C", 10.0, 55.0, 46500.0))
        rows.append(_row(f"BTC-29JAN27-{k}-P", 10.0, 55.0, 46500.0))
    _deribit(net, book={"result": rows})
    out = svc.options_snapshot("BTC", now=NOW)
    assert abs(out["skew_25d"]["put_minus_call"]) < 2 and "balanced" in out["read"]


def test_no_30_day_expiry_means_no_skew_and_says_why(net):
    rows = [r for r in _btc_book()["result"] if "29JAN27" not in r["instrument_name"]
            and "26MAR27" not in r["instrument_name"]]
    _deribit(net, book={"result": rows})
    out = svc.options_snapshot("BTC", now=NOW)
    assert out["skew_25d"] is None and "not computable" in out["skew_note"]


def test_sol_comes_from_the_usdc_book_and_has_no_dvol(net):
    rows = [_row("SOL_USDC-25DEC26-58-C", 500.0, 70.0, 58.1, index=58.1),
            _row("SOL_USDC-25DEC26-58-P", 400.0, 72.0, 58.1, index=58.1),
            _row("SOL_USDC-25DEC26-70-P", 900.0, 90.0, 58.1, index=58.1),
            # Another coin on the same linear book must not leak in.
            _row("BTC_USDC-25DEC26-46000-C", 99999.0, 50.0, 46300.0)]
    net.routes["currency=USDC&kind=option"] = {"result": rows}
    out = svc.options_snapshot("sol", now=NOW)
    assert out["currency"] == "SOL" and out["index_price"] == 58.1
    assert out["open_interest"]["calls"] == 500 and out["open_interest"]["puts"] == 1300
    assert out["dvol"] is None
    assert out["sources"]["deribit DVOL"] == "not published for this currency"
    assert net.count("get_volatility_index_data") == 0, "no request for a DVOL that does not exist"
    assert out["unavailable_sources"] == []


def test_currency_is_validated_and_a_usdt_pair_is_accepted(net):
    out = svc.options_snapshot("DOGE", now=NOW)
    assert out["error"]["code"] == "INVALID_PARAMETER" and not net.calls
    _deribit(net)
    assert svc.options_snapshot("btcusdt", now=NOW)["currency"] == "BTC"


def test_a_dead_dvol_feed_is_named_not_zeroed(net):
    _deribit(net, dvol=OSError("connection reset"))
    out = svc.options_snapshot("BTC", now=NOW)
    assert out["dvol"] is None
    assert any(s.startswith("deribit DVOL: OSError") for s in out["unavailable_sources"])
    assert out["sources"]["deribit DVOL"].startswith("failed")
    assert out["major_expiry"]["max_pain"] == 52000, "the book still answers"
    assert "DVOL" not in out["read"]


def test_a_dead_book_still_reports_dvol(net):
    _deribit(net, book=_http_error(502))
    out = svc.options_snapshot("ETH", now=NOW)
    assert "open_interest" not in out and out["read"].startswith("DVOL 60.0")
    assert out["unavailable_sources"] == ["deribit book: HTTP 502"]


def test_deribit_down_entirely_is_an_error_envelope(net):
    _deribit(net, book=OSError("down"), dvol=OSError("down"), hv=OSError("down"))
    out = svc.options_snapshot("BTC", now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR" and out["error"]["retryable"] is True
    assert len(out["error"]["unavailable_sources"]) == 3


def test_a_schema_change_fails_loudly_per_source(net):
    _deribit(net, book={"result": {"unexpected": "shape"}})
    out = svc.options_snapshot("BTC", now=NOW)
    assert any("deribit book: ValueError" in s for s in out["unavailable_sources"])


def test_a_book_with_no_index_or_underlying_still_gives_max_pain(net):
    rows = []
    for r in _btc_book()["result"]:
        r = dict(r)
        del r["estimated_delivery_price"], r["underlying_price"]
        rows.append(r)
    _deribit(net, book={"result": rows})
    out = svc.options_snapshot("BTC", now=NOW)
    assert "error" not in out, out
    maj = out["major_expiry"]
    assert maj["max_pain"] == 52000, "max pain needs only strikes and OI"
    assert "max_pain_vs_spot_pct" not in maj and "implied_move_pct" not in maj
    assert out["index_price"] is None and out["open_interest"]["notional_usd_b"] is None
    assert "max pain 52,000" in out["read"] and "vs index" not in out["read"]
    assert out["dvol"]["now"] == 60.0 and out["dvol"]["realized_vol"] == 48.0
    assert "DVOL 60.0" in out["read"]
    assert any(s.startswith("deribit index") for s in out["unavailable_sources"])
    assert "no index" in out["skew_note"], "the skew is missing for want of a price"


def test_max_pain_far_outside_the_priced_move_is_flagged(net):
    _deribit(net)
    out = svc.options_snapshot("BTC", now=NOW)
    maj = out["major_expiry"]
    # 52,000 is +12.3% from 46,300 while the expiry prices a ~3.4% move.
    assert abs(maj["max_pain_vs_spot_pct"]) > 2 * maj["implied_move_pct"]
    assert maj["max_pain_note"] == ("far outside the priced move: legacy open "
                                    "interest, not a magnet")
    assert "max pain 52,000 vs index 46,300 (far outside the priced move" in out["read"]
    assert _size(out) <= MAX_CHARS


def test_max_pain_inside_the_priced_move_has_no_caveat(net):
    rows = [r for r in _btc_book()["result"] if r["instrument_name"] != "BTC-25DEC26-52000-P"]
    _deribit(net, book={"result": rows})
    out = svc.options_snapshot("BTC", now=NOW)
    maj = out["major_expiry"]
    assert maj["max_pain"] == 46000
    assert abs(maj["max_pain_vs_spot_pct"]) <= 2 * maj["implied_move_pct"]
    assert "max_pain_note" not in maj and "priced move" not in out["read"]


# ── The cache and the pauses ──────────────────────────────────────────────────

def test_answers_are_cached_inside_their_window(net):
    _deribit(net)
    svc.options_snapshot("BTC", now=NOW)
    svc.options_snapshot("BTC", now=NOW + 60)
    assert net.count("get_book_summary") == 1
    svc.options_snapshot("BTC", now=NOW + 200)
    assert net.count("get_book_summary") == 2, "the 120 s book window has passed"


def test_a_failing_source_is_answered_from_a_flagged_stale_copy(net):
    _deribit(net)
    svc.options_snapshot("BTC", now=NOW)
    net.routes["get_book_summary_by_currency"] = OSError("timed out")
    out = svc.options_snapshot("BTC", now=NOW + 180)
    assert out["sources"]["deribit book"] == "stale (3 min old)"
    assert out["major_expiry"]["max_pain"] == 52000
    assert out["unavailable_sources"] == []


def test_a_stale_copy_has_an_age_limit(net):
    net.routes["example.test"] = OSError("down")
    # The stale window opens when the fresh one (60 s here) closes.
    svc._cache[("k",)] = (NOW - 60 - svc._STALE_S - 1, "old")
    with pytest.raises(svc.SourceError, match="OSError: down"):
        svc._fetch(("k",), "https://example.test/a", 60, now=NOW)
    assert net.count("example.test") == 1, "it tried the source before giving up"


def test_the_stale_window_starts_where_the_fresh_one_ends(net):
    """A source whose fresh window is as long as _STALE_S (DefiLlama) must
    still have a stale copy to fall back on once that window has passed."""
    ttl = svc._STALE_S
    net.routes["example.test"] = {"v": 1}
    svc._fetch(("k",), "https://example.test/a", ttl, now=NOW)
    net.routes["example.test"] = OSError("down")
    value, stale = svc._fetch(("k",), "https://example.test/a", ttl, now=NOW + ttl + 600)
    assert value == {"v": 1} and stale == ttl + 600, "age is counted from the fetch"
    with pytest.raises(svc.SourceError):
        svc._fetch(("k",), "https://example.test/a", ttl,
                   now=NOW + ttl + svc._STALE_S + 120)


def test_a_429_pauses_the_whole_host_for_its_retry_after(net):
    net.routes["fees/recommended"] = _http_error(429, retry_after=120)
    net.routes["api/mempool"] = {"count": 10, "vsize": 1_000_000, "total_fee": 5000}
    net.routes["difficulty-adjustment"] = {"difficultyChange": 1.0, "timeAvg": 600000}
    svc._fetch(("mempool", "mempool"), "https://mempool.space/api/mempool", 60, now=NOW)
    with pytest.raises(svc.SourceError, match="HTTP 429"):
        svc._fetch(("mempool", "fees"), "https://mempool.space/api/v1/fees/recommended",
                   60, now=NOW)
    before = len(net.calls)
    # Another endpoint on the same host, past its own cache window: paused too.
    with pytest.raises(svc.SourceError, match="paused"):
        svc._fetch(("mempool", "difficulty"),
                   "https://mempool.space/api/v1/difficulty-adjustment", 60, now=NOW + 100)
    assert len(net.calls) == before, "nothing sent while the host is paused"
    svc._fetch(("mempool", "difficulty"),
               "https://mempool.space/api/v1/difficulty-adjustment", 60, now=NOW + 121)
    assert len(net.calls) == before + 1, "Retry-After honoured, then back to normal"


def test_an_overlapping_success_does_not_lift_a_429_pause(net):
    """Request A is in flight when request B, to the same host, gets a 429.
    A then returns 200: B's Retry-After must still hold."""

    def ok_after_a_neighbour_is_rate_limited(url):
        with pytest.raises(svc.SourceError, match="HTTP 429"):
            svc._fetch(("b",), "https://same.test/b", 60, now=NOW)
        return {"ok": True}

    net.routes["/a"] = ok_after_a_neighbour_is_rate_limited
    net.routes["/b"] = _http_error(429, retry_after=120)
    net.routes["/c"] = {"ok": True}
    assert svc._fetch(("a",), "https://same.test/a", 60, now=NOW)[0] == {"ok": True}
    before = len(net.calls)
    with pytest.raises(svc.SourceError, match="HTTP 429; paused 60s more"):
        svc._fetch(("c",), "https://same.test/c", 60, now=NOW + 60)
    assert len(net.calls) == before, "nothing sent while the host is paused"
    assert svc._fetch(("c",), "https://same.test/c", 60, now=NOW + 121)[0] == {"ok": True}


def test_an_overlapping_429_does_not_shorten_a_longer_pause(net):
    def short_429_after_a_long_one(url):
        with pytest.raises(svc.SourceError):
            svc._fetch(("b",), "https://same.test/b", 60, now=NOW)
        raise _http_error(429, retry_after=30)

    net.routes["/a"] = short_429_after_a_long_one
    net.routes["/b"] = _http_error(429, retry_after=600)
    net.routes["/c"] = {"ok": True}
    with pytest.raises(svc.SourceError, match="HTTP 429"):
        svc._fetch(("a",), "https://same.test/a", 60, now=NOW)
    with pytest.raises(svc.SourceError, match="paused"):
        svc._fetch(("c",), "https://same.test/c", 60, now=NOW + 120)
    assert net.count("/c") == 0


def test_an_ordinary_error_pauses_only_that_endpoint(net):
    net.routes["/a"] = OSError("broken")
    net.routes["/b"] = {"ok": True}
    with pytest.raises(svc.SourceError):
        svc._fetch(("a",), "https://same.test/a", 60, now=NOW)
    assert svc._fetch(("b",), "https://same.test/b", 60, now=NOW + 1)[0] == {"ok": True}
    with pytest.raises(svc.SourceError, match="paused"):
        svc._fetch(("a",), "https://same.test/a", 60, now=NOW + 2)
    assert net.count("/a") == 1


def test_the_cache_is_bounded(net):
    net.routes["example.test"] = {"x": 1}
    for i in range(svc._CACHE_MAX + 10):
        svc._fetch(("k", i), f"https://example.test/{i}", 60, now=NOW)
    assert len(svc._cache) == svc._CACHE_MAX
    assert ("k", 0) not in svc._cache and ("k", svc._CACHE_MAX + 9) in svc._cache


def test_requests_carry_a_generic_user_agent_and_a_short_timeout(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": 1}'

    def fake_urlopen(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        seen["timeout"] = timeout
        return Resp()

    # The real _http_get (captured before the fixture faked it), with only
    # urlopen faked underneath.
    monkeypatch.setattr(svc.urllib.request, "urlopen", fake_urlopen)
    assert _REAL_HTTP_GET("https://example.test/") == {"ok": 1}
    assert seen["ua"].startswith("tradingview-mcp/1.0 (+https://github.com/")
    assert seen["timeout"] <= 15


# ── Stablecoins ───────────────────────────────────────────────────────────────

def _asset(sym, now, d1, d7, d30, peg="peggedUSD", chains=None):
    def usd(v):
        return {peg: v}

    return {"id": sym, "name": sym, "symbol": sym, "pegType": peg,
            "circulating": usd(now), "circulatingPrevDay": usd(d1),
            "circulatingPrevWeek": usd(d7), "circulatingPrevMonth": usd(d30),
            "chainCirculating": chains or {}, "price": 1.0}


def _chain(now, d7, d30):
    return {"current": {"peggedUSD": now}, "circulatingPrevDay": {"peggedUSD": now},
            "circulatingPrevWeek": {"peggedUSD": d7}, "circulatingPrevMonth": {"peggedUSD": d30}}


def _stables():
    B = 1e9
    return {"peggedAssets": [
        _asset("USDT", 170 * B, 170.2 * B, 175 * B, 178 * B,
               chains={"Tron": _chain(90 * B, 93 * B, 95 * B),
                       "Ethereum": _chain(80 * B, 82 * B, 83 * B)}),
        _asset("USDC", 70 * B, 70 * B, 69 * B, 68 * B,
               chains={"Ethereum": _chain(50 * B, 49 * B, 48 * B),
                       "Solana": _chain(20 * B, 20 * B, 20 * B)}),
        _asset("USDe", 5 * B, 5 * B, 4.6 * B, 4.5 * B),
        _asset("TINY", 50e6, 50e6, 10e6, 5e6),             # below the mover floor
        _asset("EURC", 300e6, 300e6, 100e6, 100e6, peg="peggedEUR"),  # not USD
        _asset("GLITCH", 5e15, 5e15, 5e15, 5e15),          # a feed glitch
    ], "chains": []}


def test_supply_totals_trend_and_movers(net):
    net.routes["stablecoins.llama.fi"] = _stables()
    out = svc.stablecoin_flows(now=NOW)
    assert "error" not in out, out
    # USDT + USDC + USDe + TINY; the EUR coin and the glitch are out.
    assert out["total_supply_usd_b"] == round((170 + 70 + 5 + 0.05), 2)
    assert out["change"]["7d_b"] == round((245.05 - (175 + 69 + 4.6 + 0.01)), 2)
    assert out["trend_7d"] == "falling"
    assert out["read"].startswith("Dry powder falling (net redemptions)")
    assert "USDT -$5.0B 7d leads" in out["read"]
    assert [c["sym"] for c in out["largest"]] == ["USDT", "USDC"]
    assert out["movers_7d_b"] == {"up": {"USDe": 0.4}, "down": {}}, \
        "the two largest are not repeated, and dust is not a mover"
    chains = {c["chain"]: c for c in out["chains"]}
    assert chains["Ethereum"]["supply_b"] == 130.0
    assert chains["Tron"]["chg_7d_pct"] == round((90 / 93 - 1) * 100, 2)
    assert out["unavailable_sources"] == [] and out["sources"] == {"defillama": "ok"}
    assert _size(out) <= MAX_CHARS


def test_rising_supply_reads_as_minting(net):
    payload = _stables()
    payload["peggedAssets"][0] = _asset("USDT", 180e9, 179e9, 170e9, 165e9)
    net.routes["stablecoins.llama.fi"] = payload
    out = svc.stablecoin_flows(now=NOW)
    assert out["trend_7d"] == "rising" and "net minting" in out["read"]
    assert "USDT +$10.0B 7d leads" in out["read"]


def test_defillama_down_is_an_error_envelope(net):
    net.routes["stablecoins.llama.fi"] = _http_error(503)
    out = svc.stablecoin_flows(now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert out["error"]["unavailable_sources"] == ["defillama: HTTP 503"]


def test_defillama_is_served_stale_past_its_fresh_window(net):
    net.routes["stablecoins.llama.fi"] = _stables()
    fresh = svc.stablecoin_flows(now=NOW)
    net.routes["stablecoins.llama.fi"] = _http_error(503)
    out = svc.stablecoin_flows(now=NOW + svc._TTL["llama"] + 600)
    assert "error" not in out, out
    assert out["sources"] == {"defillama": "stale (40 min old)"}
    assert out["total_supply_usd_b"] == fresh["total_supply_usd_b"]
    assert out["unavailable_sources"] == []


def test_a_coin_with_no_history_is_not_counted_as_minted_from_zero(net):
    """A coin listed this week has no circulatingPrevWeek: it is new supply
    with no history, not $3B minted from nothing in seven days."""
    payload = _stables()
    new = _asset("NEWUSD", 3e9, 3e9, 0, 0,
                 chains={"Ethereum": {"current": {"peggedUSD": 3e9}}})
    del new["circulatingPrevWeek"]
    new["circulatingPrevMonth"] = {}
    payload["peggedAssets"].append(new)
    net.routes["stablecoins.llama.fi"] = payload
    out = svc.stablecoin_flows(now=NOW)
    assert out["total_supply_usd_b"] == round(245.05 + 3, 2), "it is in the supply"
    # USDT + USDC + USDe + TINY, now against a week ago; NEWUSD sits out.
    assert out["change"]["7d_b"] == round(245.05 - 248.61, 2)
    assert out["change"]["7d_pct"] == round((245.05 / 248.61 - 1) * 100, 2)
    assert out["change"]["1d_b"] == round(248.05 - 248.25, 2), "it has a 1d history"
    assert out["change"]["uncounted_usd_b"] == {"7d": 3.0, "30d": 3.0}
    assert out["trend_7d"] == "falling", "not dragged to flat by a listing"
    eth = {c["chain"]: c for c in out["chains"]}["Ethereum"]
    assert eth["supply_b"] == 133.0
    assert eth["chg_7d_pct"] == round((130 / 131 - 1) * 100, 2)


def test_a_big_issuer_missing_its_history_leaves_the_trend_unknown(net):
    """If USDT's week-ago figure is missing, the rest cannot speak for the
    whole: no confident 'rising' from the small coins that remain."""
    payload = _stables()
    usdt = next(a for a in payload["peggedAssets"] if a["symbol"] == "USDT")
    del usdt["circulatingPrevWeek"]
    net.routes["stablecoins.llama.fi"] = payload
    out = svc.stablecoin_flows(now=NOW)
    assert out["trend_7d"] == "unknown", out["read"]
    assert out["change"]["7d_pct"] is None and out["change"]["7d_b"] is None
    assert "7d change left out" in out["change"]["note"]
    assert out["read"].startswith("Trend unknown"), out["read"]


# ── Dominance and rotation ────────────────────────────────────────────────────

def _coin(sym, mcap, r7, r30):
    return {"id": sym, "symbol": sym, "name": sym.upper(), "market_cap": mcap,
            "current_price": 1.0, "price_change_percentage_7d_in_currency": r7,
            "price_change_percentage_30d_in_currency": r30}


def _global(btc=50.0):
    return {"data": {"market_cap_percentage": {"btc": btc, "eth": 12.0, "usdt": 8.0, "usdc": 2.0},
                     "total_market_cap": {"usd": 2.0e12},
                     "market_cap_change_percentage_24h_usd": -1.234}}


def _markets(btc7, btc30, alt7, alt30):
    coins = [_coin("btc", 500.0, btc7, btc30), _coin("usdt", 100.0, 0.0, -0.02)]
    coins += [_coin(s, 40.0, alt7, alt30) for s in
              ("eth", "sol", "xrp", "bnb", "ada", "doge", "link", "avax", "dot", "ltc")]
    # None of these is an alt: wrapped/staked BTC and ETH, gold, a stablecoin,
    # a tokenised fund that never moves.
    coins += [_coin("wbtc", 30.0, btc7, btc30), _coin("steth", 30.0, alt7, alt30),
              _coin("xaut", 5.0, -1.7, -2.2), _coin("usd1", 5.0, 0.0, 0.0),
              _coin("buidl", 5.0, 0.0, 0.1)]
    return coins


def _candles(last, chg7, chg30):
    closes = [last] * 32
    closes[-31] = last / (1 + chg30 / 100)
    closes[-8] = last / (1 + chg7 / 100)
    return [{"close": c, "date": f"d{i}"} for i, c in enumerate(closes)]


def _pairs(monkeypatch, eth=(5.0, 10.0), sol=(4.0, 8.0), fail=()):
    def klines(symbol, timeframe, limit, market="futures", **kw):
        assert (timeframe, market) == ("1d", "spot"), "read-only daily spot candles"
        if symbol in fail:
            raise RuntimeError("binance timeout")
        c7, c30 = eth if symbol == "ETHBTC" else sol
        return _candles(0.03 if symbol == "ETHBTC" else 0.0012, c7, c30)

    monkeypatch.setattr(binance_service, "get_klines", klines)


def test_dominance_estimate_follows_from_returns():
    coins = [{"sym": "btc", "mcap": 500.0, "r7": 10.0, "r30": -20.0},
             {"sym": "eth", "mcap": 200.0, "r7": 0.0, "r30": 0.0},
             {"sym": "usdt", "mcap": 300.0, "r7": 0.0, "r30": 0.0}]
    # BTC up 10% while the rest held: dominance was lower a week ago.
    assert svc._dominance_then(coins, 50.0, "r7") == pytest.approx(50 * 1000 / 1050)
    # BTC down 20% over the month: dominance was higher.
    assert svc._dominance_then(coins, 50.0, "r30") == pytest.approx(50 * 1000 / 900)


def test_alts_leading_on_both_horizons_is_alt_season(net, monkeypatch):
    net.routes["coingecko.com/api/v3/global"] = _global()
    net.routes["coins/markets"] = _markets(btc7=0.0, btc30=-20.0, alt7=2.0, alt30=-5.0)
    _pairs(monkeypatch)
    out = svc.btc_dominance_trend(now=NOW)
    assert "error" not in out, out
    assert out["rotation"] == "alt_season" and out["week_7d"] == "alts"
    assert out["score"] == {"30d": "+4/4", "7d": "+3/4"}
    b = out["alt_breadth"]
    assert b["top_n"] == 10, "wrapped coins, gold, stables and funds are not alts"
    assert b["beat_btc_30d"] == 10 and b["beat_btc_7d"] == 10
    assert out["dominance"]["btc_pct"] == 50.0
    assert out["dominance"]["btc_ex_usdt_usdc_pct"] == round(100 * 50 / 90, 2)
    assert out["dominance"]["chg_30d_pts_est"] < -1
    assert out["pairs"]["ETHBTC"]["chg_7d_pct"] == 5.0
    assert out["pairs"]["ETHBTC"]["chg_30d_pct"] == 10.0
    assert out["read"].startswith("Alt season")
    assert out["unavailable_sources"] == []
    assert "estimated" in out["basis"]
    assert _size(out) <= MAX_CHARS


def test_btc_outperforming_on_both_horizons_is_btc_season(net, monkeypatch):
    net.routes["coingecko.com/api/v3/global"] = _global()
    net.routes["coins/markets"] = _markets(btc7=5.0, btc30=10.0, alt7=-3.0, alt30=-10.0)
    _pairs(monkeypatch, eth=(-5.0, -10.0), sol=(-4.0, -8.0))
    out = svc.btc_dominance_trend(now=NOW)
    assert out["rotation"] == "btc_season" and out["week_7d"] == "btc"
    assert out["read"].startswith("BTC season over 30d")


def test_a_30d_alt_lead_that_btc_is_taking_back_is_not_alt_season(net, monkeypatch):
    """Measured live in December 2026: 42/50 alts beat BTC over 30d while BTC
    led the week. Calling that alt season would be wrong."""
    net.routes["coingecko.com/api/v3/global"] = _global()
    net.routes["coins/markets"] = _markets(btc7=6.0, btc30=-27.0, alt7=1.0, alt30=-15.0)
    _pairs(monkeypatch, eth=(-4.0, 15.0), sol=(-3.5, 7.0))
    out = svc.btc_dominance_trend(now=NOW)
    assert out["rotation"] == "alts_gaining", out["score"]
    assert out["week_7d"] == "btc"
    assert "7d: BTC leads" in out["read"]


def test_coingecko_down_reads_from_the_pairs_and_says_so(net, monkeypatch):
    net.routes["coingecko.com"] = _http_error(429, retry_after=60)
    _pairs(monkeypatch)
    out = svc.btc_dominance_trend(now=NOW)
    assert out["dominance"] is None and "unavailable" in out["dominance_note"]
    assert out["alt_breadth"] is None
    assert {s.split(":")[0] for s in out["unavailable_sources"]} == {
        "coingecko global", "coingecko markets"}
    assert out["score"]["30d"] == "+2/2", "scored on the signals that exist"
    assert "ETH/BTC" in out["read"] and "dominance" not in out["read"]


@pytest.mark.parametrize("fail,uses,not_uses", [
    ((), "ETH/BTC, SOL/BTC and alt breadth", "pairs only"),
    (("SOLBTC",), "ETH/BTC and alt breadth", "SOL/BTC"),
    (("ETHBTC", "SOLBTC"), "alt breadth only", "ETH/BTC"),
])
def test_the_dominance_note_names_the_inputs_actually_used(net, monkeypatch, fail, uses,
                                                          not_uses):
    net.routes["coingecko.com/api/v3/global"] = _http_error(502)
    net.routes["coins/markets"] = _markets(0.0, -20.0, 2.0, -5.0)
    _pairs(monkeypatch, fail=fail)
    out = svc.btc_dominance_trend(now=NOW)
    assert out["dominance"] is None and out["alt_breadth"]["top_n"] == 10
    note = out["dominance_note"]
    assert note.startswith("BTC dominance unavailable") and uses in note, note
    assert not_uses not in note and "CoinGecko down" not in note


def test_one_pair_failing_is_named(net, monkeypatch):
    net.routes["coingecko.com/api/v3/global"] = _global()
    net.routes["coins/markets"] = _markets(0.0, -20.0, 2.0, -5.0)
    _pairs(monkeypatch, fail=("SOLBTC",))
    out = svc.btc_dominance_trend(now=NOW)
    assert "SOLBTC" not in out["pairs"]
    assert out["unavailable_sources"] == ["binance SOLBTC: binance timeout"]


def test_everything_down_is_an_error_envelope(net):
    net.routes["coingecko.com"] = OSError("down")
    out = svc.btc_dominance_trend(now=NOW)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert len(out["error"]["unavailable_sources"]) == 4


# ── Chain activity ────────────────────────────────────────────────────────────

_FEES = {"fastestFee": 1, "halfHourFee": 1, "hourFee": 1, "economyFee": 1, "minimumFee": 1}
_POOL = {"count": 89981, "vsize": 39908766, "total_fee": 6091927,
         "fee_histogram": [[3.8, 68502], [2.2, 50006]]}
_DIFF = {"progressPercent": 76.587, "difficultyChange": -5.3938, "estimatedRetargetDate":
         1798339192168, "remainingBlocks": 472, "remainingTime": 299540168,
         "previousRetarget": -7.1768, "previousTime": 1797059800, "nextRetargetHeight": 981792,
         "timeAvg": 634619, "adjustedTimeAvg": 634619, "timeOffset": 0}


def _mempool(net, fees=None, pool=None, diff=None):
    net.routes["fees/recommended"] = fees if fees is not None else _FEES
    net.routes["mempool.space/api/mempool"] = pool if pool is not None else _POOL
    net.routes["difficulty-adjustment"] = diff if diff is not None else _DIFF


def test_bitcoin_load(net):
    _mempool(net)
    out = svc.chain_activity("bitcoin", now=NOW)
    assert out["congestion"] == "quiet"
    assert out["fees_sat_vb"]["fastest"] == 1
    assert out["mempool"] == {"tx_count": 89981, "vsize_mb": 39.9, "blocks_to_clear": 40,
                              "total_fee_btc": 0.061}
    assert out["tip_height"] == 981792 - 472
    d = out["difficulty"]
    assert d["est_change_pct"] == -5.39 and d["avg_block_min"] == 10.58
    assert d["eta_utc"].startswith("2026-12-27")
    assert out["read"].startswith("Quiet: next-block fee 1 sat/vB")
    assert "hashrate falling" in out["read"]
    assert out["unavailable_sources"] == []
    assert _size(out) <= MAX_CHARS


@pytest.mark.parametrize("fee,label", [(3, "quiet"), (10, "normal"), (30, "busy"),
                                       (80, "congested")])
def test_congestion_thresholds(net, fee, label):
    _mempool(net, fees=dict(_FEES, fastestFee=fee))
    assert svc.chain_activity("btc", now=NOW)["congestion"] == label


def test_only_bitcoin_is_served(net):
    out = svc.chain_activity("ethereum", now=NOW)
    assert out["error"]["code"] == "INVALID_PARAMETER" and not net.calls


def test_a_missing_mempool_feed_is_named(net):
    _mempool(net, pool=OSError("reset"))
    out = svc.chain_activity(now=NOW)
    assert "mempool" not in out and out["congestion"] == "quiet"
    assert out["unavailable_sources"] == ["mempool.space mempool: OSError: reset"]


def test_missing_fields_are_none_and_left_out_of_the_read_not_zero(net):
    _mempool(net, pool={"vsize": 2_500_000},
             diff={"difficultyChange": 1.2, "timeAvg": 600000})
    out = svc.chain_activity(now=NOW)
    assert out["mempool"]["tx_count"] is None and out["mempool"]["total_fee_btc"] is None
    d = out["difficulty"]
    assert d["progress_pct"] is None and d["prev_change_pct"] is None
    assert d["remaining_blocks"] is None and d["eta_utc"] is None
    assert d["est_change_pct"] == 1.2 and d["avg_block_min"] == 10.0
    assert "tip_height" not in out
    assert "0 tx" not in out["read"] and "None" not in out["read"], out["read"]
    assert "2.5 vMB waiting (~3 blocks)" in out["read"]
    assert "difficulty +1.2% est.; hashrate steady" in out["read"]


def test_an_empty_mempool_counts_zero_transactions(net):
    _mempool(net, pool={"count": 0, "vsize": 0, "total_fee": 0})
    out = svc.chain_activity(now=NOW)
    assert out["mempool"]["tx_count"] == 0 and "0 tx / 0.0 vMB" in out["read"]


# ── The MCP surface ───────────────────────────────────────────────────────────

_TOOLS = ("options_snapshot", "stablecoin_flows", "btc_dominance_trend", "chain_activity")


def test_tools_are_registered_read_only_and_kept_in_the_crypto_set():
    from tradingview_mcp import sdk, server

    tools = {t.name: t for t in server.mcp._tool_manager.list_tools()}
    for name in _TOOLS:
        ann = tools[name].annotations
        assert sdk.field(ann, "readOnlyHint") is True
        assert sdk.field(ann, "openWorldHint") is True
        assert sdk.field(ann, "destructiveHint") is False
    assert not set(_TOOLS) & server.hidden_tools("crypto", False, list(tools))


def test_a_tool_call_end_to_end(net):
    from tradingview_mcp import sdk, server

    _mempool(net)
    out = json.loads(sdk.result_text(asyncio.run(server.mcp.call_tool("chain_activity", {}))))
    assert out["chain"] == "bitcoin" and out["read"].startswith("Quiet")

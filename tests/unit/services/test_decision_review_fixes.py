"""Fixes from the review of the decision-tools changes. Offline: every
Binance read is faked.

Pinned here: the funding interval is read from the latest settlements, not
the whole 200-row history (a perp that moved from 8h to 4h read as 8h for
weeks, halving its cost); the 30-day percentile puts each past rate per 8h
by its own gap; an OI "4h" change on daily history was really a 24h one;
an unknown beta read as zero BTC exposure and stuck for an hour; 'SOL/USDT'
in a backtest became the pair 'SOL/USDT'; the squeeze scan called baseline
funding LONGS_PAYING while positioning called it NEUTRAL; and the
market_regime tool could not ask for levels.
"""
import asyncio
import inspect
import time

import pytest

from tradingview_mcp.core.services import backtest_service as bt
from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import decision_service as d
from tradingview_mcp.core.services import positioning_scan_service as scan
from tradingview_mcp.core.services import positioning_service as ps

H = 3_600_000
DAY = 24 * H


@pytest.fixture(autouse=True)
def _clear_caches():
    bn._cache.clear()
    d._beta_cache.clear()
    yield
    bn._cache.clear()
    d._beta_cache.clear()


def _feeds(monkeypatch, history, *, funding, oi_hist=None):
    """Fake every positioning read. ``history`` is the full settled list,
    oldest first; the fake honours the requested limit like Binance."""
    now = history[-1]["fundingTime"] if history else int(time.time() * 1000)
    asked = []

    def fund(symbol, limit):
        asked.append(limit)
        return history[-limit:]

    monkeypatch.setattr(bn, "perpetual_symbols", lambda: ["XYZUSDT"])
    monkeypatch.setattr(bn, "get_premium_index", lambda s: {
        "markPrice": "1.0", "indexPrice": "1.0", "lastFundingRate": str(funding),
        "time": now})
    monkeypatch.setattr(bn, "get_open_interest", lambda s: {"openInterest": "100", "time": now})
    monkeypatch.setattr(bn, "get_open_interest_history", lambda s, p, n: oi_hist or [])
    monkeypatch.setattr(bn, "get_funding_history", fund)
    monkeypatch.setattr(bn, "get_global_long_short", lambda *a: [])
    monkeypatch.setattr(bn, "get_top_trader_positions", lambda *a: [])
    monkeypatch.setattr(bn, "get_taker_flow", lambda *a: [])
    monkeypatch.setattr(bn, "get_ticker_24h", lambda s: {"priceChangePercent": "1"})
    return asked


def _schedule(*legs, end=1_766_000_000_000):
    """Settlement times for consecutive legs of ``(count, interval_h, rate)``,
    oldest leg first, the last settlement at ``end``."""
    rows, t = [], end
    for count, interval_h, rate in reversed(legs):
        for _ in range(count):
            rows.append({"fundingTime": t, "fundingRate": str(rate)})
            t -= interval_h * H
    return rows[::-1]


# ── funding-interval-regression ───────────────────────────────────────────────

def test_a_switch_from_8h_to_4h_reads_the_new_schedule(monkeypatch):
    # The review's case: 4h settlements for the last 10 days, 8h before;
    # 0.016% per 4h is 0.032% per 8h, a real cost to longs. Over the whole
    # 200-row history the median gap is still 8h.
    hist = _schedule((400, 8, 0.0001), (60, 4, 0.0001))
    assert bn.infer_funding_interval_hours(hist[-200:]) == 8.0
    _feeds(monkeypatch, hist, funding=0.00016)
    f = ps.analyze_positioning("XYZ", "4h", 30)["funding"]
    assert f["interval_hours"] == 4.0
    assert f["pct_per_8h"] == pytest.approx(0.032)
    assert f["pct_per_day"] == pytest.approx(0.096)
    assert ps.funding_cost_grade(f["pct_per_8h"], f["percentile_30d"]) == "longs"


def test_a_switch_back_to_8h_reads_8h_soon(monkeypatch):
    hist = _schedule((300, 4, 0.0001), (6, 8, 0.0001))
    _feeds(monkeypatch, hist, funding=0.0001)
    out = ps.analyze_positioning("XYZ", "4h", 30)
    assert out["funding"]["interval_hours"] == 8.0
    assert out["assessment"]["funding"] == "NEUTRAL"


def test_one_missed_settlement_does_not_change_the_interval(monkeypatch):
    hist = _schedule((100, 4, 0.0001))
    del hist[-3]  # one 8h gap among the latest 4h ones
    _feeds(monkeypatch, hist, funding=0.0001)
    assert ps.analyze_positioning("XYZ", "4h", 30)["funding"]["interval_hours"] == 4.0


def test_the_percentile_puts_each_past_rate_per_8h(monkeypatch):
    # 0.012% per 8h on the old 8h schedule, 0.010% per 8h (0.005% per 4h)
    # since the switch. Now 0.007% per 4h = 0.014% per 8h: above every
    # past rate. Compared raw, the old 0.012% rows would sit above it.
    hist = _schedule((120, 8, 0.00012), (60, 4, 0.00005))
    _feeds(monkeypatch, hist, funding=0.00007)
    f = ps.analyze_positioning("XYZ", "4h", 30)["funding"]
    assert f["percentile_30d"] == 100
    assert f["percentile_span_days"] == pytest.approx(30.0, abs=0.4)
    # 10 days at 4h (60) and 20 days at 8h (60), give or take the edge row.
    assert 119 <= f["percentile_points"] <= 122


def test_a_1h_coin_reads_a_full_month(monkeypatch):
    # 200 settlements at 1h are only 8 days: the read is repeated at the
    # endpoint's maximum so the percentile spans 30 days.
    hist = _schedule((1000, 1, 0.0000125))
    asked = _feeds(monkeypatch, hist, funding=0.0000125)
    f = ps.analyze_positioning("XYZ", "4h", 30)["funding"]
    assert asked == [200, 1000]
    assert f["interval_hours"] == 1.0
    assert f["pct_per_8h"] == pytest.approx(0.01)
    assert f["percentile_span_days"] == pytest.approx(30.0)
    assert f["percentile_points"] == 721


def test_a_young_listing_reports_the_span_it_has(monkeypatch):
    hist = _schedule((45, 8, 0.0001))  # 15 days
    asked = _feeds(monkeypatch, hist, funding=0.0001)
    f = ps.analyze_positioning("XYZ", "4h", 30)["funding"]
    assert asked == [200]  # not a full page: nothing more to fetch
    assert f["percentile_span_days"] == pytest.approx(14.7)
    assert f["percentile_points"] == 45


@pytest.mark.parametrize("span,phrase", [(14.7, "of 14.7 days"), (30.0, "of 30 days"),
                                         (None, "of 30 days")])
def test_the_funding_check_names_the_span_it_compared(monkeypatch, span, phrase):
    monkeypatch.setattr(d, "market_regime", lambda s, tfs=None, **k: {"timeframes": []})
    monkeypatch.setattr(d, "_book_brief", lambda s: {"mid": 100.0})
    monkeypatch.setattr(d, "_positioning_brief", lambda s: {
        "funding_pct_per_8h": 0.02, "funding_percentile_30d": 85,
        "funding_percentile_span_days": span})
    monkeypatch.setattr(d, "_macro_brief", lambda: {})
    check = next(c for c in d.trade_context("btc", "long")["checks"] if c["check"] == "funding")
    assert f"85th percentile {phrase}" in check["detail"]


# ── oi-delta-span-mislabel ────────────────────────────────────────────────────

def _oi(step_ms, n, growth=1.1, price=100.0, start=1_766_000_000_000):
    return [{"timestamp": start + i * step_ms, "sumOpenInterest": 1000 * growth ** i,
             "sumOpenInterestValue": 1000 * growth ** i * price} for i in range(n)]


def test_daily_history_has_no_4h_change():
    deltas = ps._oi_deltas(_oi(DAY, 10), 0.0)
    assert "4h" not in deltas
    assert deltas["24h"]["oi_pct"] == pytest.approx(10.0)
    assert deltas["72h"]["oi_pct"] == pytest.approx(33.1)


@pytest.mark.parametrize("step_h,spans", [
    (12, {"24h", "72h"}), (6, {"24h", "72h"}), (4, {"4h", "24h", "72h"}),
    (1, {"4h", "24h", "72h"}),
])
def test_a_span_is_kept_only_when_the_history_reaches_it_closely(step_h, spans):
    assert set(ps._oi_deltas(_oi(step_h * H, 100, growth=1.0), 0.0)) == spans


def test_positioning_on_1d_reports_no_4h_change(monkeypatch):
    hist = _schedule((100, 8, 0.0001))
    _feeds(monkeypatch, hist, funding=0.0001, oi_hist=_oi(DAY, 30))
    deltas = ps.analyze_positioning("XYZ", "1d", 30)["open_interest"]["deltas"]
    assert set(deltas) == {"24h", "72h"}


# ── funding-screener-disagrees ────────────────────────────────────────────────

@pytest.mark.parametrize("per_8h,state", [
    (0.01, "NEUTRAL"), (0.014, "NEUTRAL"), (0.02, "LONGS_PAYING"),
    (0.05, "EXPENSIVE_LONGS"), (-0.005, "NEUTRAL"), (-0.01, "SHORTS_PAYING"),
    (None, "NEUTRAL"),
])
def test_funding_state_is_graded_per_8h_against_the_baseline(per_8h, state):
    assert ps.funding_state(per_8h) == state


def _board(monkeypatch, rates, intervals):
    monkeypatch.setattr(bn, "get_premium_index_all", lambda: [
        {"symbol": s, "lastFundingRate": str(r), "markPrice": "100"} for s, r in rates.items()])
    monkeypatch.setattr(bn, "get_ticker_24h_all", lambda: [
        {"symbol": s, "priceChangePercent": "-5", "quoteVolume": "1e9"} for s in rates])
    monkeypatch.setattr(bn, "funding_intervals", lambda: intervals)
    monkeypatch.setattr(scan, "_detail", lambda s, p: (s, {
        "crowd_long": 0.8, "crowd_ratio": 4.0, "top_long": 0.7, "oi_change_pct": 0.0}))


def test_the_squeeze_scan_agrees_with_positioning_on_baseline_funding(monkeypatch):
    # BASE: 0.01% per 8h, the exchange baseline. FOURH: 0.01% per 4h, which
    # is 0.02% per 8h. ONEH: 0.0125% per 1h, which is 0.10% per 8h.
    _board(monkeypatch, {"BASE": 0.0001, "FOURH": 0.0001, "ONEH": 0.000125},
           {"FOURH": 4.0, "ONEH": 1.0})
    out = scan.scan_squeeze_risk(limit=5, min_quote_volume_usd=None)
    states = {g["symbol"]: g["funding_state"] for g in out["ranked"]}
    assert states == {"BASE": "NEUTRAL", "FOURH": "LONGS_PAYING", "ONEH": "EXPENSIVE_LONGS"}
    assert out["thresholds"]["funding_baseline_pct_per_8h"] == ps._FUNDING_BASELINE_PCT
    base = next(g for g in out["ranked"] if g["symbol"] == "BASE")
    assert "longs are paying funding to hold" not in base["factors"]


# ── beta-exposure-unknown-reads-zero ──────────────────────────────────────────

class _Store:
    OPEN, PENDING = "open", "pending"

    def __init__(self, positions):
        self._positions = positions

    def list_positions(self, status):
        return self._positions

    def list_orders(self, status):
        return []


def _wallet(monkeypatch, positions):
    from tradingview_mcp.core.services import paper_pricing, paper_store
    store = _Store(positions)
    monkeypatch.setattr(paper_store, "list_positions", store.list_positions)
    monkeypatch.setattr(paper_store, "list_orders", store.list_orders)
    monkeypatch.setattr(paper_pricing, "mark_price",
                        lambda s, m: (2000.0 if s.startswith("ETH") else 100.0,))


def _pos(symbol, qty, stop):
    return {"symbol": symbol, "market": "futures", "side": "long", "quantity": qty,
            "entry_price": 2000.0 if symbol.startswith("ETH") else 100.0,
            "stop_loss": stop}


def test_unknown_beta_is_not_reported_as_zero_exposure(monkeypatch):
    # The review's case: one ETH long, Binance unreachable. Exposure read
    # 0.0, and position_size then added this trade to "no exposure".
    _wallet(monkeypatch, [_pos("ETHUSDT", 1.0, 1900.0)])
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: None)
    book = d.open_risk(10_000.0)
    assert book["btc_beta_exposure_pct"] is None
    assert book["beta_unknown"] == ["ETHUSDT"]
    assert book["btc_beta_exposure_known_pct"] == 0.0
    assert "unknown" in book["beta_note"]
    assert book["open_risk_pct"] == pytest.approx(1.0)  # risk is still measured


def test_a_partly_known_book_reports_the_known_part_apart(monkeypatch):
    _wallet(monkeypatch, [_pos("ETHUSDT", 2.0, 1900.0), _pos("NEWUSDT", 10.0, 90.0)])
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 0.9 if s == "ETHUSDT" else None)
    book = d.open_risk(10_000.0)
    assert book["btc_beta_exposure_pct"] is None
    assert book["btc_beta_exposure_known_pct"] == pytest.approx(36.0)
    assert book["beta_unknown"] == ["NEWUSDT"]


def test_a_fully_known_book_has_no_unknown_fields(monkeypatch):
    _wallet(monkeypatch, [_pos("ETHUSDT", 2.0, 1900.0)])
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 0.9)
    book = d.open_risk(10_000.0)
    assert book["btc_beta_exposure_pct"] == pytest.approx(36.0)
    assert "beta_unknown" not in book and "btc_beta_exposure_known_pct" not in book


def _candles(n, step=4 * H, start=1_766_000_000_000, wiggle=1.0):
    return [{"open_ms": start + i * step,
             "close": 100.0 + wiggle * ((i * 7) % 11 - 5)} for i in range(n)]


def test_a_failed_beta_is_retried_after_minutes_not_an_hour(monkeypatch):
    calls = {"n": 0, "up": False}

    def fetch(symbol, interval, bars):
        calls["n"] += 1
        if not calls["up"]:
            raise bn.BinanceUnavailable("down")
        return _candles(bars), "Binance"

    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(bn, "fetch_candles", fetch)
    monkeypatch.setattr(time, "time", lambda: clock["t"])
    assert d._beta_to_btc("ETHUSDT") is None
    clock["t"] += 60  # a minute later: still the cached failure
    assert d._beta_to_btc("ETHUSDT") is None and calls["n"] == 1
    calls["up"] = True
    clock["t"] += d._BETA_FAIL_TTL_S  # past the short TTL: read again
    assert d._beta_to_btc("ETHUSDT") == pytest.approx(1.0)
    n = calls["n"]
    clock["t"] += d._BETA_FAIL_TTL_S  # a known beta keeps for the hour
    assert d._beta_to_btc("ETHUSDT") == pytest.approx(1.0) and calls["n"] == n


# ── backtest-slash-pair-not-normalised ────────────────────────────────────────

@pytest.mark.parametrize("symbol,pair", [
    ("SOL/USDT", "SOLUSDT"), ("btc_usdt", "BTCUSDT"), ("eth/usd", "ETHUSDT"),
    ("BTC/USDC", "BTCUSDT"), ("NOTALISTEDCOIN/USDT", "NOTALISTEDCOINUSDT"),
])
def test_slash_and_underscore_pairs_resolve_to_the_coin(symbol, pair):
    inst = bt.resolve_instrument(symbol)
    assert inst["kind"] == "crypto" and inst["pair"] == pair
    assert "/" not in inst["base"] and "_" not in inst["base"]


def test_a_slash_stock_class_reads_as_yahoos_dash_form():
    assert bt.resolve_instrument("BRK/B") == {
        "kind": "yahoo", "ticker": "BRK-B", "label": "BRK-B (Yahoo ticker)"}


# ── market-regime-levels-not-exposed ──────────────────────────────────────────

def test_the_market_regime_tool_passes_levels_through(monkeypatch):
    from tradingview_mcp import server

    seen = {}

    def fake(symbol, timeframes=None, levels=False):
        seen.update(symbol=symbol, timeframes=timeframes, levels=levels)
        return {"symbol": symbol, "levels": {"nearest_support": None} if levels else None}

    monkeypatch.setattr(d, "market_regime", fake)
    tool = getattr(server.market_regime, "fn", server.market_regime)
    assert "levels" in inspect.signature(tool).parameters
    out = asyncio.run(tool("BTC", ["4h"], True))
    assert seen == {"symbol": "BTC", "timeframes": ["4h"], "levels": True}
    assert out["levels"] == {"nearest_support": None}
    asyncio.run(tool("BTC"))
    assert seen["levels"] is False


def _bars(n, step, start=1_766_000_000_000):
    out = []
    for i in range(n):
        c = 100.0 + 5.0 * ((i % 24) - 12) / 12
        out.append({"open_ms": start + i * step, "open": c - 0.2, "high": c + 1.0,
                    "low": c - 1.0, "close": c, "volume": 10.0})
    return out


def test_levels_come_from_1d_and_4h_whatever_timeframes_were_asked(monkeypatch):
    asked = []

    def fetch(symbol, tf, bars):
        asked.append(tf)
        step = {"1h": H, "4h": 4 * H, "1d": DAY}[tf]
        return _bars(bars, step), "Binance"

    monkeypatch.setattr(bn, "fetch_candles", fetch)
    out = d.market_regime("BTC", ["1h"], levels=True)
    assert out["levels"] is not None and out["levels"]["nearby"]
    assert {"1d", "4h"} <= set(asked)

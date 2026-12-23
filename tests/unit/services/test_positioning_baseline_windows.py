"""Funding graded against the baseline and the coin's own month, basis,
matched-window OI deltas and data age. Offline: every Binance read is faked.

The bugs pinned here: 0.01%/8h (Binance's default interest, what a quiet
market pays) was labelled LONGS_PAYING; the OI/price read paired a five-day
OI change with a 24h price change and called a 1% OI rise "fresh longs".
"""
import time

import pytest

from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import positioning_service as svc

H = 3_600_000


@pytest.fixture(autouse=True)
def _clear_cache():
    bn._cache.clear()
    yield
    bn._cache.clear()


def _feeds(monkeypatch, *, funding=0.0001, interval_h=8, fund_hist=None,
           oi_hist=None, price_change=1.0, premium_extra=None, crowd_long=0.6):
    premium = {"markPrice": "70000", "indexPrice": "70035",
               "lastFundingRate": str(funding), "nextFundingTime": 0}
    premium.update(premium_extra or {})
    monkeypatch.setattr(bn, "perpetual_symbols", lambda: ["BTCUSDT"])
    monkeypatch.setattr(bn, "get_premium_index", lambda s: premium)
    monkeypatch.setattr(bn, "get_open_interest", lambda s: {"openInterest": "1000"})
    monkeypatch.setattr(bn, "get_open_interest_history", lambda s, p, n: oi_hist or [
        {"sumOpenInterest": "100", "timestamp": 0}, {"sumOpenInterest": "100", "timestamp": 4 * H}])
    monkeypatch.setattr(bn, "get_funding_history", lambda s, n: fund_hist if fund_hist is not None else [
        {"fundingRate": str(funding), "fundingTime": interval_h * H * i} for i in range(1, 5)])
    ratio = str(crowd_long / (1 - crowd_long))
    monkeypatch.setattr(bn, "get_global_long_short", lambda s, p, n: [
        {"longShortRatio": ratio, "longAccount": str(crowd_long)}])
    monkeypatch.setattr(bn, "get_top_trader_positions", lambda s, p, n: [
        {"longShortRatio": ratio, "longAccount": str(crowd_long)}])
    monkeypatch.setattr(bn, "get_taker_flow", lambda s, p, n: [{"buySellRatio": "1.0"}])
    monkeypatch.setattr(bn, "get_ticker_24h", lambda s: {"priceChangePercent": str(price_change)})


# ── Funding ───────────────────────────────────────────────────────────────────

def test_baseline_funding_is_neutral_not_longs_paying(monkeypatch):
    _feeds(monkeypatch, funding=0.0001)
    out = svc.analyze_positioning("BTCUSDT")
    assert out["assessment"]["funding"] == "NEUTRAL"
    assert out["funding"]["vs_baseline"].startswith("at the exchange baseline")
    assert not any("longs pay" in r for r in out["assessment"]["reasons"])
    assert out["funding"]["pct_per_8h"] == pytest.approx(0.01)


def test_funding_is_graded_per_8h_whatever_the_schedule(monkeypatch):
    # 0.01% every 4h is 0.02% per 8h: twice the baseline.
    _feeds(monkeypatch, funding=0.0001, interval_h=4)
    out = svc.analyze_positioning("BTCUSDT")
    assert out["funding"]["pct_per_8h"] == pytest.approx(0.02)
    assert out["assessment"]["funding"] == "LONGS_PAYING"


def test_funding_percentile_against_the_coins_own_month(monkeypatch):
    # 90 settled rates (30 days at 8h) from 0.000 to 0.0089%; now 0.0085%.
    hist = [{"fundingRate": str(i / 1_000_000), "fundingTime": 8 * H * i} for i in range(90)]
    _feeds(monkeypatch, funding=0.000085, fund_hist=hist)
    f = svc.analyze_positioning("BTCUSDT")["funding"]
    assert f["percentile_points"] == 90
    assert f["percentile_30d"] == 96
    assert f["vs_baseline"].startswith("at the exchange baseline")


def test_short_history_gives_no_percentile(monkeypatch):
    _feeds(monkeypatch)
    assert svc.analyze_positioning("BTCUSDT")["funding"]["percentile_30d"] is None


@pytest.mark.parametrize("per_8h,pctile,expected", [
    (0.01, None, None),        # the baseline favours nobody
    (0.0075, 95, None),        # below baseline, even if high for the coin
    (0.02, 50, None),          # above baseline, ordinary for the coin
    (0.02, 85, "longs"),       # above baseline and top fifth of the month
    (0.03, None, "longs"),     # 3x baseline
    (-0.005, 50, None),        # slightly negative
    (-0.005, 10, "shorts"),    # negative and bottom fifth
    (-0.01, None, "shorts"),
    (None, 90, None),
])
def test_funding_cost_grade(per_8h, pctile, expected):
    assert svc.funding_cost_grade(per_8h, pctile) == expected


# ── Basis ─────────────────────────────────────────────────────────────────────

def test_basis_is_perp_versus_index(monkeypatch):
    _feeds(monkeypatch)  # mark 70000, index 70035
    out = svc.analyze_positioning("BTCUSDT")
    assert out["basis_pct"] == pytest.approx(-0.05, abs=1e-4)


# ── Matched-window OI ─────────────────────────────────────────────────────────

def _hist(points):
    """(hours, oi, price) -> OI history rows with the value column."""
    return [{"timestamp": h * H, "sumOpenInterest": str(oi),
             "sumOpenInterestValue": str(oi * px)} for h, oi, px in points]


def test_oi_deltas_pair_oi_and_price_over_the_same_span(monkeypatch):
    rows = _hist([(0, 100, 50), (48, 104, 52), (68, 105, 51), (72, 110, 55)])
    _feeds(monkeypatch, oi_hist=rows, price_change=-9.0)
    deltas = svc.analyze_positioning("BTCUSDT")["open_interest"]["deltas"]
    assert deltas["4h"] == {"oi_pct": pytest.approx(4.76, abs=0.01),
                            "price_pct": pytest.approx(7.84, abs=0.01)}
    assert deltas["24h"]["oi_pct"] == pytest.approx(5.77, abs=0.01)
    assert deltas["24h"]["price_pct"] == pytest.approx(5.77, abs=0.01)  # not the ticker's -9
    assert deltas["72h"] == {"oi_pct": 10.0, "price_pct": 10.0}


def test_a_small_oi_rise_is_not_fresh_longs(monkeypatch):
    # The live case: OI +1.14% with price up read "fresh longs, trend
    # supported". Under the 24h threshold it is no clear signal.
    rows = _hist([(0, 100, 100), (24, 101.14, 102)])
    _feeds(monkeypatch, oi_hist=rows)
    read = svc.analyze_positioning("BTCUSDT")["oi_price_read"]
    assert read["state"] == "no_clear_signal" and read["window"] == "24h"


def test_the_read_uses_24h_not_the_five_day_window(monkeypatch):
    # OI built 8% over five days (the window state says BUILDING) but fell
    # 4% in the last 24h while price rose: covering, not new buying.
    rows = _hist([(0, 100, 100), (96, 112.5, 100), (120, 108, 103)])
    _feeds(monkeypatch, oi_hist=rows, price_change=3.0)
    out = svc.analyze_positioning("BTCUSDT")
    assert out["open_interest"]["state"] == "BUILDING"
    assert out["oi_price_read"]["state"] == "short_covering"
    assert out["oi_price_read"]["oi_pct"] == pytest.approx(-4.0)


def test_no_matched_window_means_no_read(monkeypatch):
    rows = [{"sumOpenInterest": "100"}, {"sumOpenInterest": "120"}]  # no timestamps
    _feeds(monkeypatch, oi_hist=rows)
    out = svc.analyze_positioning("BTCUSDT")
    assert out["oi_price_read"] is None and out["open_interest"]["deltas"] is None


# ── Data age ──────────────────────────────────────────────────────────────────

def test_fresh_data_has_an_age_and_no_flag(monkeypatch):
    _feeds(monkeypatch, premium_extra={"time": int(time.time() * 1000) - 5_000})
    out = svc.analyze_positioning("BTCUSDT")
    assert 0 <= out["data_age_s"] <= 60 and "stale" not in out


def test_a_cached_copy_from_an_outage_is_flagged_stale(monkeypatch):
    _feeds(monkeypatch, premium_extra={"time": int(time.time() * 1000) - 20 * 60_000})
    out = svc.analyze_positioning("BTCUSDT")
    assert out["stale"] is True and out["data_age_s"] >= 1199

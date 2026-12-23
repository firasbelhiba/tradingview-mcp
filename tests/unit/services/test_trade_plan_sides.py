"""crypto_trade_plan: the stop floor, short plans, one ATR source and the
closed-bar volume. Offline: TradingView and Binance are faked."""
import pytest

from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import crypto_analysis_service as svc
from tradingview_mcp.core.services import decision_service as ds
from tradingview_mcp.core.services.indicators import compute_trade_setup
from tradingview_mcp.core.services.indicators_calc import calc_atr


# ── The stop floor ────────────────────────────────────────────────────────────

def test_a_support_just_under_the_entry_no_longer_makes_a_tight_stop():
    """The live BTC 4h shape: pullback entry at the EMA20 with the lower
    Bollinger band a sliver below. The old rule took the tighter stop, 1.2%
    away against a 2.1% ATR, and graded R:R 'Strong' because of it."""
    ind = {"close": 46900.0, "ATR": 997.0, "EMA20": 46349.27, "BB.lower": 46290.0,
           "EMA50": 47800.0, "Pivot.M.Classic.R1": 48500.0, "Pivot.M.Classic.R2": 49500.0}
    setup = compute_trade_setup(ind)
    pullback = setup["scenarios"]["pullback"]
    assert pullback["stop_loss"] == pytest.approx(46349.27 - 997.0, abs=0.01)
    assert pullback["stop_atr"] == pytest.approx(1.0, abs=0.01)
    assert pullback["stop_basis"] == "1 ATR floor"
    assert "0.6 ATR" in pullback["stop_note"]
    for sc in setup["scenarios"].values():
        assert sc["stop_atr"] >= 1.0 - 1e-9
    # Graded after the floor: (48500 - 46349) / 997 = 2.2, "Good". The old
    # 558-point stop made it 3.9 and "Strong".
    assert setup["risk_reward"]["to_target_2"] == pytest.approx(2.2, abs=0.05)
    assert setup["risk_reward"]["quality"] == "Good"


def test_a_structure_stop_wider_than_one_atr_is_kept():
    ind = {"close": 100.0, "ATR": 2.0, "EMA20": 99.0, "Pivot.M.Classic.S1": 96.5,
           "Pivot.M.Classic.R1": 106.0}
    pullback = compute_trade_setup(ind)["scenarios"]["pullback"]
    assert pullback["stop_loss"] == 95.5      # 0.5 ATR under 96.5
    assert pullback["stop_basis"].startswith("structure")
    assert "stop_note" not in pullback


def test_no_level_within_three_atr_means_one_and_a_half():
    ind = {"close": 100.0, "ATR": 1.0, "EMA20": 99.0, "Pivot.M.Classic.S1": 90.0}
    pullback = compute_trade_setup(ind)["scenarios"]["pullback"]
    assert pullback["stop_loss"] == 97.5
    assert pullback["stop_basis"].startswith("1.5 ATR")


def test_extra_levels_join_the_support_and_resistance():
    ind = {"close": 100.0, "ATR": 2.0, "EMA20": 99.0}
    setup = compute_trade_setup(ind, extra_levels=[96.0, 104.0, 110.0])
    assert 96.0 in setup["supports"] and setup["resistances"][:2] == [104.0, 110.0]
    assert setup["scenarios"]["breakout"]["entry"] == 104.0
    assert setup["scenarios"]["pullback"]["targets"]["target_1"] == 104.0


# ── Short plans ───────────────────────────────────────────────────────────────

_BEAR = {  # ETH-like: below every average
    "close": 1600.0, "ATR": 50.0, "EMA20": 1650.0, "EMA50": 1694.0, "EMA200": 2059.0,
    "Pivot.M.Classic.S1": 1550.0, "Pivot.M.Classic.S2": 1500.0,
    "Pivot.M.Classic.R1": 1700.0, "P.SAR": 1720.0,
}


def _assert_short(sc):
    entry, stop = sc["entry"], sc["stop_loss"]
    t1, t2 = sc["targets"]["target_1"], sc["targets"]["target_2"]
    assert stop > entry > t1 > t2 > 0
    assert sc["risk_reward"]["to_target_1"] == pytest.approx((entry - t1) / (stop - entry), abs=0.05)
    assert sc["side"] == "short" and sc["stop_atr"] >= 1.0 - 1e-9


def test_short_scenarios_mirror_the_long_ones():
    setup = compute_trade_setup(_BEAR, side="short")
    assert setup["side"] == "short" and setup["primary_scenario"] == "pullback"
    assert set(setup["entry_points"]) == {"breakdown_entry", "pullback_entry"}
    pullback, breakdown = setup["scenarios"]["pullback"], setup["scenarios"]["breakdown"]
    for sc in (pullback, breakdown):
        _assert_short(sc)
    # A bounce into the EMA20; stop 0.5 ATR over the EMA50 just above it.
    assert pullback["entry"] == 1650.0 and pullback["stop_loss"] == 1719.0
    assert pullback["targets"] == {"target_1": 1550.0, "target_2": 1500.0}
    # Through the nearest support; the EMA20 overhead is its structure.
    assert breakdown["entry"] == 1550.0 and breakdown["stop_loss"] == 1675.0
    assert breakdown["targets"]["target_1"] == 1500.0
    assert setup["stop_loss"] == pullback["stop_loss"]


def test_the_sar_above_price_is_resistance_only_for_a_short():
    ind = {"close": 100.0, "ATR": 2.0, "P.SAR": 101.5, "Pivot.M.Classic.R1": 108.0}
    assert compute_trade_setup(ind, side="short")["resistances"] == [101.5, 108.0]
    assert compute_trade_setup(ind)["resistances"] == [108.0]


def test_a_long_setup_keeps_its_old_shape():
    setup = compute_trade_setup({"close": 10.0, "ATR": 0.2, "EMA20": 9.9,
                                 "Pivot.M.Classic.R1": 10.5})
    assert setup["side"] == "long"
    assert set(setup["entry_points"]) == {"breakout_entry", "pullback_entry"}


def test_an_unknown_side_builds_nothing():
    assert compute_trade_setup(_BEAR, side="sideways") is None


# ── The plan tool ─────────────────────────────────────────────────────────────

class _A:
    def __init__(self, ind):
        self.indicators = ind


def _tv(monkeypatch, ind):
    seen = {}

    def fake(screener, interval, symbols):
        seen["symbol"] = symbols[0]
        return {symbols[0]: _A(dict(ind))}
    monkeypatch.setattr(svc, "resilient_get_multiple_analysis", fake)
    return seen


def test_plan_defaults_to_binance_and_reads_its_candles(monkeypatch):
    seen = _tv(monkeypatch, {**_BEAR, "ATR": 80.0, svc.RELATIVE_VOLUME: 0.1})
    asked = {}

    def ctx(symbol, timeframe):
        asked["args"] = (symbol, timeframe)
        return {"atr": 50.0, "direction_1d": "down", "volume_ratio": 0.93, "levels": [1580.0]}
    monkeypatch.setattr(svc, "_binance_plan_context", ctx)
    out = svc.generate_crypto_trade_plan("ETH")
    assert seen["symbol"] == "BINANCE:ETHUSDT" and asked["args"] == ("BINANCE:ETHUSDT", "4h")
    assert out["side"] == "short" and "1d direction down" in out["side_reason"]
    assert out["trade_setup"]["side"] == "short"
    assert out["context"]["atr"] == 50.0 and out["context"]["atr_source"].startswith("Binance 4h")
    # The forming bar read 0.1 on TradingView; the last closed bar is normal.
    assert out["context"]["volume_ratio"] == 0.93
    assert out["context"]["volume_bar"] == "last closed 4h bar (Binance)"
    assert 1580.0 in out["trade_setup"]["supports"]
    assert "swing pivots" in out["levels_from"]


def test_plan_side_can_be_forced(monkeypatch):
    _tv(monkeypatch, _BEAR)
    monkeypatch.setattr(svc, "_binance_plan_context",
                        lambda s, t: {"atr": 50.0, "direction_1d": "down"})
    out = svc.generate_crypto_trade_plan("ETH", side="long")
    assert out["side"] == "long" and out["side_reason"] == "as asked"
    assert out["trade_setup"]["side"] == "long"


def test_plan_off_binance_uses_tradingview_and_says_so(monkeypatch):
    _tv(monkeypatch, {**_BEAR, svc.RELATIVE_VOLUME: 0.12})
    called = []
    monkeypatch.setattr(svc, "_binance_plan_context", lambda s, t: called.append(s))
    out = svc.generate_crypto_trade_plan("ETHUSDT", "KUCOIN", "4h")
    assert called == []  # no Binance ATR on a KuCoin plan's pivots
    assert out["side"] == "short" and "TradingView" in out["side_reason"]
    assert out["context"]["atr_source"] == "TradingView screener"
    assert out["context"]["volume_bar"].startswith("current bar, may be forming")


def test_plan_falls_back_when_binance_fails(monkeypatch):
    _tv(monkeypatch, _BEAR)

    def broken(symbol, timeframe):
        raise RuntimeError("down")
    monkeypatch.setattr(svc, "_binance_plan_context", broken)
    out = svc.generate_crypto_trade_plan("ETH")
    assert out["context"]["atr"] == 50.0 and out["context"]["atr_source"] == "TradingView screener"


def test_plan_rejects_an_unknown_side_before_any_fetch(monkeypatch):
    def boom(*a):
        raise AssertionError("fetched")
    monkeypatch.setattr(svc, "resilient_get_multiple_analysis", boom)
    out = svc.generate_crypto_trade_plan("BTC", side="up")
    assert out["error"]["code"] == "INVALID_PARAMETER"


def test_plan_sizes_a_short_from_its_own_stop(monkeypatch):
    _tv(monkeypatch, _BEAR)
    monkeypatch.setattr(svc, "_binance_plan_context", lambda s, t: None)
    out = svc.generate_crypto_trade_plan("ETH", side="short", account_size=10_000.0)
    setup, sizing = out["trade_setup"], out["position_sizing"]
    assert sizing["stop_distance"] == pytest.approx(
        setup["stop_loss"] - setup["risk_reward"]["measured_from_entry"])


# ── Binance context ───────────────────────────────────────────────────────────

def _candles(n, step, *, vol=100.0, last_closed_vol=None, forming_vol=1.0, drift=1.0):
    out = []
    for i in range(n):
        c = 100.0 * drift ** i + (i % 5)
        out.append({"open_ms": 1_700_000_000_000 + i * step, "open": c - 0.5,
                    "high": c + 1.5, "low": c - 1.5, "close": c, "volume": vol})
    if last_closed_vol is not None:
        out[-2]["volume"] = last_closed_vol
    out[-1]["volume"] = forming_vol
    return out


def test_binance_context_reads_closed_bars(monkeypatch):
    h4 = _candles(300, 14_400_000, last_closed_vol=200.0)
    d1 = _candles(300, 86_400_000, drift=0.995)
    monkeypatch.setattr(bn, "fetch_candles",
                        lambda s, tf, limit: (h4 if tf == "4h" else d1, "Binance futures"))
    out = svc._binance_plan_context("BINANCE:ETHUSDT", "4h")
    closed = h4[:-1]
    want = calc_atr([c["high"] for c in closed], [c["low"] for c in closed],
                    [c["close"] for c in closed], 14)[-1]
    assert out["symbol"] == "ETHUSDT" and out["atr"] == pytest.approx(want)
    # The same ATR market_regime reports: one source across the tools.
    assert ds._regime_one("ETHUSDT", "4h")["atr"] == pytest.approx(want, rel=1e-6)
    assert out["volume_ratio"] == pytest.approx(2.0)   # not the forming bar's 0.01
    assert out["direction_1d"] in ("down", "leaning down")
    assert out["levels"]


def test_binance_context_maps_tradingview_timeframes(monkeypatch):
    asked = []

    def fake(s, tf, limit):
        asked.append(tf)
        return _candles(300, 86_400_000), "test"
    monkeypatch.setattr(bn, "fetch_candles", fake)
    assert svc._binance_plan_context("BTC", "1D")["atr"]
    assert sorted(set(asked)) == ["1d", "4h"]


def test_binance_context_off_binance_is_none(monkeypatch):
    def gone(s, tf, limit):
        raise bn.BinanceUnavailable("not listed")
    monkeypatch.setattr(bn, "fetch_candles", gone)
    assert svc._binance_plan_context("KUCOIN:XYZUSDT", "4h") is None


def test_screener_volume_says_it_is_the_current_bar():
    from tradingview_mcp.core.services.indicators import extract_extended_indicators

    out = extract_extended_indicators({"close": 10.0, "open": 9.9, "high": 10.1, "low": 9.8,
                                       "volume": 5.0, svc.RELATIVE_VOLUME: 0.1})
    assert out["volume"]["signal"] == "Very Low"
    assert out["volume"]["bar"] == "current, may still be forming"

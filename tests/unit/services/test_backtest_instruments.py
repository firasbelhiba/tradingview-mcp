"""Backtests read a coin's name as the coin, from Binance, and say which
instrument they tested. Offline: Binance and Yahoo are faked.

Before: symbol='ETH' backtested a Yahoo fund near $24 at 252 bars a year,
and 'BTCUSDT' failed with a bare-string 404.
"""
import pytest

from tradingview_mcp.core.services import backtest_service as bt
from tradingview_mcp.core.services import binance_service as bn

DAY = 86_400_000


@pytest.mark.parametrize("symbol,pair", [
    ("ETH", "ETHUSDT"), ("btc", "BTCUSDT"), ("BTCUSDT", "BTCUSDT"), ("BTCUSD", "BTCUSDT"),
    ("BTC-USD", "BTCUSDT"), ("eth-usdt", "ETHUSDT"), ("BINANCE:SOLUSDT", "SOLUSDT"),
    ("KUCOIN:SOL", "SOLUSDT"), ("SOL/USDT", "SOLUSDT"), ("btc_usdt", "BTCUSDT"),
])
def test_coin_names_resolve_to_the_coin(symbol, pair):
    inst = bt.resolve_instrument(symbol)
    assert inst["kind"] == "crypto" and inst["pair"] == pair
    assert inst["label"] == f"{pair} (crypto)"


@pytest.mark.parametrize("symbol,ticker", [
    ("AAPL", "AAPL"), ("THYAO.IS", "THYAO.IS"), ("^GSPC", "^GSPC"), ("EURUSD=X", "EURUSD=X"),
    ("BRK-B", "BRK-B"), ("NYSE:T", "T"), ("NASDAQ:LINK", "LINK"),
])
def test_stock_tickers_pass_through(symbol, ticker):
    inst = bt.resolve_instrument(symbol)
    assert inst == {"kind": "yahoo", "ticker": ticker, "label": f"{ticker} (Yahoo ticker)"}


def test_a_coin_that_shares_a_stock_ticker_says_how_to_get_the_stock():
    inst = bt.resolve_instrument("LINK")
    assert inst["pair"] == "LINKUSDT"
    assert "NASDAQ:LINK" in inst["note"]


def _binance_bars(n, step=DAY, start=1_766_000_000_000):
    out = []
    for i in range(n):
        c = 2000.0 + 30.0 * ((i % 20) - 10)
        out.append({"date": bn_date(start + i * step), "open_ms": start + i * step,
                    "open": c - 5, "high": c + 20, "low": c - 20, "close": c,
                    "volume": 10.0, "complete": i < n - 1})
    return out


def bn_date(ms):
    import time
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ms / 1000))


@pytest.fixture
def fake_binance(monkeypatch):
    asked = {}

    def history(symbol, timeframe, bars, max_bars=20_000):
        asked.update(symbol=symbol, timeframe=timeframe, bars=bars)
        step = DAY if timeframe == "1d" else 3_600_000
        return _binance_bars(bars, step), "Binance USD-M futures klines"
    monkeypatch.setattr(bn, "fetch_history", history)

    def no_yahoo(*a, **k):
        raise AssertionError("Yahoo must not be asked for a Binance coin")
    monkeypatch.setattr(bt, "_fetch_ohlcv", no_yahoo)
    return asked


def test_backtest_on_a_coin_name_uses_binance_closed_bars(fake_binance):
    out = bt.run_backtest("ETH", "rsi", period="3mo")
    assert fake_binance == {"symbol": "ETHUSDT", "timeframe": "1d", "bars": 92}
    assert out["instrument"] == "ETHUSDT (crypto)"
    assert out["candles_analyzed"] == 91  # the forming bar dropped
    assert len(out["date_to"]) == 10       # a daily date, no time
    assert out["sharpe_periods_per_year"] == 365
    assert out["data_source"] == "Binance USD-M futures klines, closed bars"


def test_hourly_crypto_annualises_over_every_hour(fake_binance):
    out = bt.run_backtest("BTCUSDT", "rsi", period="1mo", interval="1h")
    assert fake_binance["bars"] == 30 * 24 + 1
    assert out["sharpe_periods_per_year"] == 8760


def test_compare_and_walk_forward_echo_the_instrument(fake_binance):
    cmp_out = bt.compare_strategies("sol", period="1y")
    assert cmp_out["instrument"] == "SOLUSDT (crypto)"
    assert cmp_out["data_source"].startswith("Binance")
    wf = bt.walk_forward_backtest("BTC-USD", "rsi", period="2y", n_splits=2)
    assert wf["instrument"] == "BTCUSDT (crypto)" and wf["data_source"].startswith("Binance")


def test_a_coin_off_binance_falls_back_to_yahoo_usd(monkeypatch):
    def gone(*a, **k):
        raise bn.BinanceUnavailable("not listed")
    monkeypatch.setattr(bn, "fetch_history", gone)
    seen = {}

    def yahoo(symbol, period, interval="1d"):
        seen["symbol"] = symbol
        return [{"date": f"2026-01-{i % 28 + 1:02d}", "open": 1.0, "high": 1.1,
                 "low": 0.9, "close": 1.0 + (i % 7) / 100, "volume": 1} for i in range(120)]
    monkeypatch.setattr(bt, "_fetch_ohlcv", yahoo)
    out = bt.run_backtest("ETH", "rsi", period="6mo")
    assert seen["symbol"] == "ETH-USD" and out["data_source"] == "Yahoo Finance"


def test_a_stock_still_reads_yahoo_at_252_bars(monkeypatch):
    seen = {}

    def yahoo(symbol, period, interval="1d"):
        seen["symbol"] = symbol
        return [{"date": f"2026-01-{i % 28 + 1:02d}", "open": 10.0, "high": 11.0,
                 "low": 9.0, "close": 10.0 + (i % 9) / 10, "volume": 1} for i in range(120)]
    monkeypatch.setattr(bt, "_fetch_ohlcv", yahoo)
    real = bt._calc_metrics

    def spy(*a, **k):
        seen["ppy"] = k.get("periods_per_year")
        return real(*a, **k)
    monkeypatch.setattr(bt, "_calc_metrics", spy)
    out = bt.run_backtest("AAPL", "rsi", period="6mo")
    assert seen["symbol"] == "AAPL" and out["instrument"] == "AAPL (Yahoo ticker)"
    assert seen["ppy"] is None  # the US-market default of 252 applies
    assert "instrument_note" not in out


def test_a_failed_fetch_is_an_envelope_with_a_hint(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("HTTP Error 404")
    monkeypatch.setattr(bt, "_fetch_ohlcv", broken)
    for fn, args in ((bt.run_backtest, ("ZZZZ", "rsi")), (bt.compare_strategies, ("ZZZZ",)),
                     (bt.walk_forward_backtest, ("ZZZZ", "rsi"))):
        out = fn(*args)
        assert out["error"]["code"] == "SYMBOL_NOT_FOUND"
        assert "ZZZZ (Yahoo ticker)" in out["error"]["message"]
        assert "BTC" in out["error"]["hint"]

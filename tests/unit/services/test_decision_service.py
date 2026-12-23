"""Order book, regime and sizing. Offline: Binance is faked."""
import contextvars
import math

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import service as arena_service
from tradingview_mcp.core.arena import store as arena_store
from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import decision_service as d
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("TRADINGVIEW_MCP_PAPER_DB", raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, arena_store):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))

    def offline(*a, **k):
        raise bn.BinanceUnavailable("offline in tests")
    # Sizing reads the 4h ATR and betas from Binance; tests that need
    # candles fake them on top of this.
    monkeypatch.setattr(bn, "fetch_candles", offline)
    yield
    for mod in (paper_store, arena_store):
        mod._initialised.clear()


def _book(mid=100.0, levels=400, step=0.01, bid_qty=1.0, ask_qty=1.0):
    return {
        "bids": [[f"{mid - step * (i + 0.5):.4f}", str(bid_qty)] for i in range(levels)],
        "asks": [[f"{mid + step * (i + 0.5):.4f}", str(ask_qty)] for i in range(levels)],
    }


# ── Order book ────────────────────────────────────────────────────────────────

def test_a_balanced_book_reads_balanced(monkeypatch):
    monkeypatch.setattr(bn, "get_depth", lambda s, m, limit: _book())
    out = d.order_book("btc", "spot")
    assert out["symbol"] == "BTCUSDT" and out["read"] == "roughly balanced near the price"
    assert all(abs(b["imbalance"]) <= 0.011 for b in out["depth"])  # far bids are cheaper coins
    assert [b["within_pct"] for b in out["depth"]] == [0.1, 0.25, 0.5, 1.0, 2.0]


def test_heavy_bids_and_walls(monkeypatch):
    book = _book(bid_qty=3.0)
    book["asks"][50][1] = "500"  # a wall 0.505% above
    monkeypatch.setattr(bn, "get_depth", lambda s, m, limit: book)
    out = d.order_book("ETH", "spot")
    assert out["read"].startswith("bids clearly heavier")
    wall = out["ask_walls"][0]
    assert wall["distance_pct"] == pytest.approx(0.505, abs=0.01)
    assert wall["share_of_side_pct"] > 40


def test_a_shallow_futures_book_borrows_spot_depth(monkeypatch):
    shallow, deep = _book(levels=20), _book(levels=400)
    monkeypatch.setattr(bn, "get_depth",
                        lambda s, m, limit: shallow if m == "futures" else deep)
    out = d.order_book("BTC")
    assert out["depth_from"].startswith("spot")
    assert out["depth"][-1]["within_pct"] == 2.0


def test_order_book_failures_are_plain(monkeypatch):
    def down(*a, **k):
        raise bn.BinanceUnavailable("timeout")
    monkeypatch.setattr(bn, "get_depth", down)
    assert d.order_book("BTC")["error"]["code"] == "UPSTREAM_ERROR"
    assert d.order_book("BTC", "options")["error"]["code"] == "INVALID_PARAMETER"


def test_a_book_is_never_served_stale(monkeypatch):
    calls = []

    def fake_fetch(path, params=None, base=None, stale_ok=True):
        calls.append(stale_ok)
        return {"bids": [], "asks": []}
    monkeypatch.setattr(bn, "_fetch", fake_fetch)
    bn.get_depth("BTCUSDT", "futures")
    bn.get_depth("BTCUSDT", "spot")
    assert calls == [False, False]


# ── Regime ────────────────────────────────────────────────────────────────────

def _candles(fn, n=300):
    out = []
    for i in range(n):
        c = fn(i)
        out.append({"date": i, "open": c, "high": c * 1.004, "low": c * 0.996,
                    "close": c, "volume": 1.0})
    return out


def test_a_steady_climb_is_trending_up(monkeypatch):
    monkeypatch.setattr(bn, "fetch_candles",
                        lambda s, tf, limit: (_candles(lambda i: 100 * 1.01 ** i), "test"))
    out = d.market_regime("SOL", ["4h"])
    row = out["timeframes"][0]
    assert row["regime"].startswith("trending up")
    assert row["ema_alignment"] == "bullish stack"
    assert out["agreement"] == "all timeframes trending up"


def test_a_sideways_market_is_ranging(monkeypatch):
    monkeypatch.setattr(bn, "fetch_candles", lambda s, tf, limit: (
        _candles(lambda i: 100 + 3 * math.sin(i / 1.5)), "test"))
    row = d.market_regime("SOL", ["1h"])["timeframes"][0]
    assert row["regime"].startswith("ranging")
    assert 0 <= row["range_50_bars"]["position_pct"] <= 100


def test_regime_rejects_unknown_timeframes_and_short_history(monkeypatch):
    assert d.market_regime("BTC", ["7m"])["error"]["code"] == "INVALID_PARAMETER"
    monkeypatch.setattr(bn, "fetch_candles",
                        lambda s, tf, limit: (_candles(lambda i: 100, 50), "test"))
    out = d.market_regime("BTC", ["1d"])
    assert out["error"]["code"] == "UPSTREAM_ERROR"


# ── Sizing ────────────────────────────────────────────────────────────────────

def test_sizing_loses_exactly_the_budget_at_the_stop():
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0, take_profit=110.0)
    assert out["side"] == "long"
    assert out["notional"] == pytest.approx(2000.0)  # 5% stop, 100 at risk
    assert out["loss_at_stop_incl_fees"] == pytest.approx(100.0)
    assert out["reward_to_risk"] == pytest.approx(2.0)
    assert out["break_even_win_rate_pct"] == pytest.approx(33.3)
    assert "paper_trade_open" in out["use"]


def test_fees_shrink_the_size():
    paper_store.reset_wallet(10_000.0, "USDT", 0.1, 10.0)
    out = d.position_size("BTC", 100.0, 105.0, risk_pct=1.0)
    assert out["side"] == "short"
    assert out["notional"] < 2000.0
    assert out["loss_at_stop_incl_fees"] == pytest.approx(100.0, abs=0.05)


def test_sizing_needs_a_wallet_and_a_sane_stop():
    assert d.position_size("BTC", 100.0, 95.0)["error"]["code"] == "NO_DATA"
    paper_store.reset_wallet(1000.0, "USDT", 0.0, 10.0)
    assert d.position_size("BTC", 100.0, 100.0)["error"]["code"] == "INVALID_PARAMETER"


def test_in_an_arena_the_size_fits_the_rules_and_opens():
    arena_service.create_arena("war", starting_balance=10_000)
    arena_service.add_agent("war", "bot", "trend")
    agent = arena_store.agent_by_name(arena_store.get_arena("war")["id"], "bot")

    def run():
        spaces.CURRENT.set(agent["space"])
        size = d.position_size("BTC", None, 99.0, risk_pct=10.0)  # asks too much
        opened = svc.open_trade("BTCUSDT", size["side"], size["notional"],
                                leverage=size["leverage"], stop_loss=99.0)
        return size, opened
    size, opened = contextvars.Context().run(run)
    assert size["capped_by"] in ("arena max_risk_pct", "arena max_position_pct")
    assert size["notional"] <= 5_000.0  # max_position 50%
    assert "error" not in opened, opened


# ── trade_context ─────────────────────────────────────────────────────────────

def _frame(tf, regime, pos=50.0):
    return {"timeframe": tf, "regime": regime, "adx": 30, "ema_alignment": "x",
            "atr": 900.0, "atr_pct_of_price": 2.0, "atr_percentile_200": 50,
            "bollinger_width_percentile_200": 50,
            "range_50_bars": {"high": 1, "low": 0, "position_pct": pos}}


def test_trade_context_checks_a_long_against_the_market(monkeypatch, tmp_path):
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(d, "market_regime", lambda s, tfs=None, **k: {
        "timeframes": [_frame("1h", "trending up", 95), _frame("4h", "trending up"),
                       _frame("1d", "trending down")], "agreement": "mixed"})
    monkeypatch.setattr(d, "_book_brief", lambda s: {"mid": 45_000.0, "imbalance": -0.4,
                                                     "imbalance_read": "asks heavier"})
    monkeypatch.setattr(d, "_positioning_brief", lambda s: {
        "crowding": "CROWDED_LONG", "funding_payer": "longs pay shorts",
        "funding_pct_per_day": 0.03})
    monkeypatch.setattr(d, "_macro_brief", lambda: {"next_high_impact_usd": None})
    out = d.trade_context("btc", "long")
    got = {c["check"]: c["result"] for c in out["checks"]}
    # 0.03% a day is the exchange's 0.01%/8h baseline: neutral, not a cost.
    assert got == {"4h trend": "pass", "1d trend": "against", "crowd": "against",
                   "funding": "neutral", "order book": "against", "entry location": "against",
                   "macro calendar": "pass"}
    assert out["checks_against"] == 4 and out["stop_guide"]["one_atr_pct"] == 2.0
    assert out["your_exposure"] == {"wallet": None} and out["unavailable"] is None

    short = d.trade_context("btc", "short")
    assert {c["check"]: c["result"] for c in short["checks"]}["crowd"] == "pass"


def test_trade_context_survives_a_dead_feed(monkeypatch, tmp_path):
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(d, "market_regime", lambda s, tfs=None, **k: {"timeframes": []})
    monkeypatch.setattr(d, "_book_brief", lambda s: {"mid": 1.0})

    def dead(s):
        raise RuntimeError("binance down")
    monkeypatch.setattr(d, "_positioning_brief", dead)
    monkeypatch.setattr(d, "_macro_brief", dead)
    out = d.trade_context("sol")
    assert "binance down" in out["unavailable"]["positioning"]
    assert "checks" not in out
    assert "error" in d.trade_context("sol", "sideways")


def test_trade_context_flags_a_release_in_the_next_hours(monkeypatch, tmp_path):
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(d, "market_regime", lambda s, tfs=None, **k: {"timeframes": []})
    monkeypatch.setattr(d, "_book_brief", lambda s: {"mid": 1.0})
    monkeypatch.setattr(d, "_positioning_brief", lambda s: {})
    monkeypatch.setattr(d, "_macro_brief", lambda: {"next_high_impact_usd": {
        "title": "CPI m/m", "in_hours": 2.0}, "warning": "CPI soon"})
    out = d.trade_context("btc", "short")
    macro = [c for c in out["checks"] if c["check"] == "macro calendar"][0]
    assert macro["result"] == "against" and "CPI m/m in 2.0 h" in macro["detail"]
    assert out["macro"]["warning"] == "CPI soon"

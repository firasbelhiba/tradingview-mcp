"""trade_context, market_regime and position_size fixes. Offline: Binance,
the calendar and prices are faked.

Pinned here: the trend check has a direction; funding at the exchange
baseline is neutral; the book check names its source and reads two bands;
the macro check says when the calendar does not reach the horizon; stale
candles are flagged; higher-timeframe levels; open risk across the wallet
and a default risk below the arena maximum.
"""
import contextvars
import math
import time

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import service as arena_service
from tradingview_mcp.core.arena import store as arena_store
from tradingview_mcp.core.services import binance_service as bn
from tradingview_mcp.core.services import calendar_service
from tradingview_mcp.core.services import decision_service as d
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc

DAY = 86_400_000
H4 = 14_400_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("TRADINGVIEW_MCP_PAPER_DB", raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, arena_store):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since", lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))

    def offline(*a, **k):
        raise bn.BinanceUnavailable("offline in tests")
    # Sizing reads the 4h ATR and betas from Binance; tests that need
    # candles fake them on top of this.
    monkeypatch.setattr(bn, "fetch_candles", offline)
    d._beta_cache.clear()
    yield
    d._beta_cache.clear()
    for mod in (paper_store, arena_store):
        mod._initialised.clear()


# ── Direction ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pdi,ndi,slope,vs200,expected", [
    (30, 15, 1.2, 8.0, "up"),
    (12, 28, -6.15, -23.08, "down"),    # the ETH bear case that read "mixed"
    (25, 18, -0.4, 3.0, "leaning up"),
    (14, 27, 0.5, -31.8, "leaning down"),
    (None, None, 1.0, -1.0, "mixed"),
    (None, None, None, None, None),
])
def test_trend_direction_votes(pdi, ndi, slope, vs200, expected):
    assert d.trend_direction(pdi, ndi, slope, vs200) == expected


def _row(regime, direction=None, pos=50.0, **extra):
    return {"regime": regime, "direction": direction,
            "range_50_bars": {"position_pct": pos}, **extra}


@pytest.mark.parametrize("frame,side,expected", [
    # A bear bounce with ADX 30: "mixed" by label, down by direction.
    (_row("strong moves, mixed direction", "down"), "short", "pass"),
    (_row("strong moves, mixed direction", "down"), "long", "against"),
    (_row("weak trend, transitioning", "leaning up"), "long", "pass"),
    (_row("weak trend, transitioning", "leaning up"), "short", "against"),
    (_row("weak trend, transitioning", "mixed"), "long", "neutral"),
    (_row("weak trend, transitioning", "mixed"), "short", "neutral"),
    # A range fits a trade only from the edge that suits it.
    (_row("ranging", "up", pos=20), "long", "pass"),
    (_row("ranging", "up", pos=20), "short", "neutral"),
    (_row("ranging", "down", pos=80), "short", "pass"),
    (_row("ranging", "down", pos=50), "long", "neutral"),
    ({}, "long", "unknown"),
])
def test_trend_check_grades_by_direction(frame, side, expected):
    assert d._trend_check("4h", frame, side)[0] == expected


def test_regime_rows_carry_direction_and_dmi(monkeypatch):
    def candles(fn, n=300):
        return [{"date": i, "open": fn(i), "high": fn(i) * 1.004, "low": fn(i) * 0.996,
                 "close": fn(i), "volume": 1.0} for i in range(n)]
    monkeypatch.setattr(bn, "fetch_candles", lambda s, tf, limit: (
        candles(lambda i: 100 * 1.01 ** i) if tf == "4h" else candles(lambda i: 100 * 0.99 ** i),
        "test"))
    rows = {r["timeframe"]: r for r in d.market_regime("SOL", ["4h", "1d"])["timeframes"]}
    assert rows["4h"]["direction"] == "up" and rows["4h"]["plus_di"] > rows["4h"]["minus_di"]
    assert rows["1d"]["direction"] == "down"
    assert "levels" not in d.market_regime("SOL", ["4h"])


# ── Stale candles ─────────────────────────────────────────────────────────────

def _dated(n, step, end_ms, fn=lambda i: 100 + math.sin(i / 3) * 5):
    start = end_ms - (n - 1) * step
    return [{"open_ms": start + i * step, "open": fn(i), "high": fn(i) + 1,
             "low": fn(i) - 1, "close": fn(i), "volume": 1.0} for i in range(n)]


def test_last_closed_bar_is_reported_and_stale_copies_are_flagged():
    now = int(time.time() * 1000)
    fresh = _dated(10, 3_600_000, now - now % 3_600_000)[:-1]
    when, stale = d._last_closed(fresh, "1h")
    assert when and not stale
    old = _dated(10, 3_600_000, now - now % 3_600_000 - 3 * 3_600_000)[:-1]
    assert d._last_closed(old, "1h")[1] is True
    assert d._last_closed([{"close": 1}], "1h") == (None, False)


def test_regime_flags_a_stale_timeframe(monkeypatch):
    now = int(time.time() * 1000)
    stale_end = now - now % 3_600_000 - 5 * 3_600_000
    monkeypatch.setattr(bn, "fetch_candles", lambda s, tf, limit: (
        _dated(300, 3_600_000, stale_end), "test"))
    row = d.market_regime("BTC", ["1h"])["timeframes"][0]
    assert row["stale"] is True and row["last_closed_bar_utc"]


# ── Levels ────────────────────────────────────────────────────────────────────

def test_swing_points_are_five_bar_pivots():
    highs = [1, 2, 5, 2, 1, 1, 3, 7, 3, 1, 1]
    cs = [{"high": h, "low": h - 0.5} for h in highs]
    sh, sl = d.swing_points(cs)
    assert sh == [5, 7]
    assert sl == [0.5]  # the flat lows: only the first qualifies on the left side


def test_htf_levels_from_daily_and_4h():
    # Today is Wednesday 2026-12-30 (UTC); 40 daily bars end today, cycling
    # through 100..106 so each week holds one 107 high and one 99 low.
    today = 1_798_588_800_000
    closes = [100 + (i % 7) for i in range(40)]
    daily = [{"open_ms": today - (39 - i) * DAY, "open": c - 0.5, "high": c + 1,
              "low": c - 1, "close": c, "volume": 1.0} for i, c in enumerate(closes)]
    daily[-1]["close"] = 103.2  # the live price
    h4 = _dated(60, H4, today, fn=lambda i: 103 + math.sin(i / 2) * 2)
    out = d.htf_levels(daily, h4, atr_4h=1.0)
    by_name = {x["what"]: x for x in out["nearby"]}
    assert by_name["prior day high"]["price"] == 104   # Tuesday
    assert by_name["prior day low"]["price"] == 102
    assert by_name["week open"]["price"] == 101.5      # Monday's open
    assert by_name["month open"]["price"] == 102.5     # 1 December's open
    # Mon 21 - Sun 27, which also hold the last daily swing pivots.
    assert by_name["prior week high, 1d swing high"]["price"] == 107
    assert by_name["prior week low, 1d swing low"]["price"] == 99
    assert any(n.startswith("4h swing") for n in by_name)
    assert out["nearest_support"] == {"price": 102.5, "what": "month open", "atr_4h": -0.7}
    assert out["nearest_resistance"] == {"price": 104, "what": "prior day high", "atr_4h": 0.8}
    assert len(out["nearby"]) <= d._LEVELS_SHOWN


def test_htf_levels_need_candles():
    assert d.htf_levels(None, None, 1.0) is None
    # Undated candles still give the prior day and swings, not weeks.
    undated = [{"open": 1, "high": 2 + (i % 3), "low": 0.5, "close": 1.5} for i in range(10)]
    out = d.htf_levels(undated, None, None)
    names = {x["what"] for x in out["nearby"]}
    assert any(n.startswith("prior day high") for n in names)
    assert not any("week" in n or "month" in n for n in names)


def test_market_regime_with_levels(monkeypatch):
    now = int(time.time() * 1000)
    def fake(s, tf, limit):
        step = DAY if tf == "1d" else H4 if tf == "4h" else 3_600_000
        return _dated(300, step, now - now % step), "test"
    monkeypatch.setattr(bn, "fetch_candles", fake)
    out = d.market_regime("BTC", ["1h", "4h", "1d"], levels=True)
    assert out["levels"]["nearby"]
    assert out["levels"]["nearest_support"] or out["levels"]["nearest_resistance"]


# ── trade_context checks ──────────────────────────────────────────────────────

def _context(monkeypatch, *, positioning=None, book=None, macro=None, frames=None, levels=None):
    frames = frames or []
    monkeypatch.setattr(d, "market_regime", lambda s, tfs=None, **k: {
        "timeframes": frames, "agreement": "x", **({"levels": levels} if levels else {})})
    monkeypatch.setattr(d, "_book_brief", lambda s: book or {"mid": 100.0})
    monkeypatch.setattr(d, "_positioning_brief", lambda s: positioning or {})
    monkeypatch.setattr(d, "_macro_brief", lambda: macro if macro is not None else {})


def _checks(out):
    return {c["check"]: c["result"] for c in out["checks"]}


@pytest.mark.parametrize("per_8h,pctile,long_result,short_result", [
    (0.01, 50, "neutral", "neutral"),     # baseline: no built-in short bias
    (0.0075, None, "neutral", "neutral"),
    (0.04, None, "against", "pass"),
    (0.02, 90, "against", "pass"),
    (-0.02, None, "pass", "against"),
])
def test_funding_check_against_the_baseline(monkeypatch, per_8h, pctile, long_result, short_result):
    _context(monkeypatch, positioning={"funding_pct_per_8h": per_8h,
                                       "funding_percentile_30d": pctile})
    assert _checks(d.trade_context("btc", "long"))["funding"] == long_result
    assert _checks(d.trade_context("btc", "short"))["funding"] == short_result


def test_book_check_reads_two_bands_and_names_the_source(monkeypatch):
    # The live BTC shape: -0.10 at 0.5% but +0.14 at 1%, spot depth.
    _context(monkeypatch, book={"mid": 100.0, "imbalance": -0.097, "imbalance_within_pct": 0.5,
                                "imbalance_1pct": 0.142, "depth_from": "spot (deeper book)"})
    long = [c for c in d.trade_context("btc", "long")["checks"] if c["check"] == "order book"][0]
    assert long["result"] == "pass" and "spot" in long["detail"] and "+0.14 within 1%" in long["detail"]
    _context(monkeypatch, book={"mid": 100.0, "imbalance": -0.25, "imbalance_1pct": 0.2})
    assert _checks(d.trade_context("btc", "long"))["order book"] == "neutral"
    _context(monkeypatch, book={"mid": 100.0, "imbalance": -0.25, "imbalance_1pct": -0.3})
    assert _checks(d.trade_context("btc", "long"))["order book"] == "against"
    assert _checks(d.trade_context("btc", "short"))["order book"] == "pass"


def test_book_brief_keeps_depth_from_and_the_1pct_band(monkeypatch):
    def book(mid=100.0, levels=400, step=0.01):
        return {"bids": [[f"{mid - step * (i + 0.5):.4f}", "1"] for i in range(levels)],
                "asks": [[f"{mid + step * (i + 0.5):.4f}", "1"] for i in range(levels)]}
    shallow, deep = book(levels=20), book(levels=400)
    monkeypatch.setattr(bn, "get_depth", lambda s, m, limit: shallow if m == "futures" else deep)
    brief = d._book_brief("BTC")
    assert brief["depth_from"].startswith("spot") and brief["imbalance_1pct"] is not None


@pytest.mark.parametrize("macro,result,phrase", [
    ({"next_high_impact_usd": None, "coverage_short": True,
      "covers_until_utc": "2026-12-25T13:00+00:00"}, "unknown", "covers only until 2026-12-25"),
    ({"next_high_impact_usd": None}, "pass", "no high-impact"),
    ({"next_high_impact_usd": {"title": "CPI", "in_hours": 10.0}}, "pass", "CPI in 10.0 h"),
    ({"next_high_impact_usd": None, "just_released": {"title": "PCE", "hours_ago": 0.5}},
     "against", "PCE released 0.5 h ago"),
])
def test_macro_check_knows_its_coverage(monkeypatch, macro, result, phrase):
    _context(monkeypatch, macro=macro)
    c = [x for x in d.trade_context("btc", "long")["checks"] if x["check"] == "macro calendar"][0]
    assert c["result"] == result and phrase in c["detail"]


def test_macro_brief_reports_coverage_and_recent_releases(monkeypatch):
    monkeypatch.setattr(calendar_service, "upcoming", lambda h, imp, c: {
        "events": [{"title": "PCE", "in_hours": -1.2}], "next": None, "warning": None,
        "covers_until_utc": "2020-01-01T00:00+00:00"})
    out = d._macro_brief()
    assert out["coverage_short"] is True and out["covers_until_utc"].startswith("2020")
    assert out["just_released"] == {"title": "PCE", "hours_ago": 1.2}


def test_trade_context_keeps_direction_levels_and_stale_flags(monkeypatch):
    frame = {"timeframe": "1h", "regime": "ranging", "direction": "down",
             "price_vs_ema200_pct": -4.0, "ema50_slope_10_bars_pct": -0.5,
             "range_50_bars": {"position_pct": 40}, "stale": True}
    levels = {"nearest_support": {"price": 95.0, "what": "prior day low", "atr_4h": -1.2}}
    _context(monkeypatch, frames=[frame], levels=levels, positioning={"stale": True})
    out = d.trade_context("btc")
    assert out["regime"]["1h"]["direction"] == "down"
    assert out["regime"]["1h"]["price_vs_ema200_pct"] == -4.0
    assert out["levels"] == levels
    assert out["stale_data"] == ["1h candles", "positioning"]


# ── Sizing and open risk ──────────────────────────────────────────────────────

def test_default_risk_is_one_percent_outside_an_arena():
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    out = d.position_size("BTC", 100.0, 95.0)
    assert out["risk_pct"] == 1.0 and out["risk_pct_basis"] == "default 1%"
    assert out["portfolio"]["open_risk_pct"] == 0.0
    assert out["portfolio"]["after_this_trade_pct"] == pytest.approx(1.0)


def _arena_agent(rules=None):
    arena_service.create_arena("war", starting_balance=10_000, rules=rules)
    arena_service.add_agent("war", "bot", "trend")
    return arena_store.agent_by_name(arena_store.get_arena("war")["id"], "bot")


def test_default_risk_stays_below_the_arena_maximum():
    agent = _arena_agent({"max_risk_pct": 1.0})

    def run():
        spaces.CURRENT.set(agent["space"])
        return d.position_size("BTC", None, 95.0)
    out = contextvars.Context().run(run)
    assert out["risk_pct"] == 0.5 and "half the arena" in out["risk_pct_basis"]


def test_default_risk_with_the_default_rules_is_one_percent_not_two():
    agent = _arena_agent()

    def run():
        spaces.CURRENT.set(agent["space"])
        return d.position_size("BTC", None, 95.0)
    out = contextvars.Context().run(run)
    assert out["risk_pct"] == 1.0
    assert out["portfolio"]["limit_pct"] == 6.0  # the arena's daily-loss line


def test_open_risk_and_beta_exposure_across_the_wallet(monkeypatch):
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: {"BTCUSDT": 1.0, "ETHUSDT": 0.9}.get(s))
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    assert "error" not in svc.open_trade("ETHUSDT", "long", 4_000.0, stop_loss=95.0)
    assert "error" not in svc.open_trade("SOLUSDT", "short", 1_000.0, stop_loss=110.0)
    book = d.open_risk(10_000.0)
    # ETH: 40 units x 5 = 200; SOL: 10 units x 10 = 100 -> 3% of 10,000.
    assert book["open_risk_pct"] == pytest.approx(3.0)
    # SOL's beta is unknown, so the total is too: not 36% as if SOL were 0.
    assert book["btc_beta_exposure_pct"] is None
    assert book["btc_beta_exposure_known_pct"] == pytest.approx(36.0)  # 4000 x 0.9
    assert book["beta_unknown"] == ["SOLUSDT"] and book["positions"] == 2

    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)
    p = out["portfolio"]
    assert p["after_this_trade_pct"] == pytest.approx(4.0)
    assert "after_this_trade_btc_beta_pct" not in p
    assert "warning" not in out

    # With every beta known: 4000 x 0.9 - 1000 x 1.2 = 24%, then + 2000 x 1.0.
    monkeypatch.setattr(d, "_beta_to_btc",
                        lambda s: {"BTCUSDT": 1.0, "ETHUSDT": 0.9, "SOLUSDT": 1.2}.get(s))
    p = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)["portfolio"]
    assert p["btc_beta_exposure_pct"] == pytest.approx(24.0)
    assert p["after_this_trade_btc_beta_pct"] == pytest.approx(44.0)


def test_sizing_warns_past_the_open_risk_limit(monkeypatch):
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 1.0)
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    for sym in ("ETHUSDT", "SOLUSDT", "BNBUSDT"):
        assert "error" not in svc.open_trade(sym, "long", 4_000.0, leverage=5.0, stop_loss=95.0)
    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)
    assert out["portfolio"]["after_this_trade_pct"] == pytest.approx(7.0)
    assert "past the limit of 6%" in out["warning"]


def test_a_mark_past_the_stop_adds_no_risk(monkeypatch):
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 1.0)
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    svc.open_trade("ETHUSDT", "long", 1_000.0, stop_loss=90.0)
    monkeypatch.setattr(svc.px, "mark_price", lambda s, m: (80.0, "test"))
    assert d.open_risk(10_000.0)["open_risk_pct"] == 0.0


def test_beta_is_measured_on_aligned_4h_returns_and_cached(monkeypatch):
    calls = []

    def fake(sym, tf, limit):
        calls.append(sym)
        rng = __import__("random").Random(7)
        rets = [rng.uniform(-0.02, 0.02) for _ in range(limit - 1)]
        k = 1.0 if sym == "BTCUSDT" else 2.0   # the coin moves twice as far
        closes = [100.0]
        for r in rets:
            closes.append(closes[-1] * (1 + k * r))
        return [{"open_ms": i * H4, "close": c} for i, c in enumerate(closes)], "test"
    monkeypatch.setattr(bn, "fetch_candles", fake)
    beta = d._beta_to_btc("ETHUSDT")
    assert beta == pytest.approx(2.0, rel=1e-6)
    assert d._beta_to_btc("ETHUSDT") == beta and calls.count("ETHUSDT") == 1
    assert d._beta_to_btc("BTCUSDT") == 1.0


def test_trade_context_shows_open_risk_with_a_wallet(monkeypatch):
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 1.0)
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    svc.open_trade("ETHUSDT", "long", 2_000.0, stop_loss=95.0)
    _context(monkeypatch)
    mine = d.trade_context("eth")["your_exposure"]
    assert mine["open_positions"] and mine["open_risk"]["open_risk_pct"] == pytest.approx(1.0)


def test_bar_length_uses_binance_spelling():
    assert d._bar_ms("1D") == DAY and d._bar_ms("4h") == H4
    assert d._bar_ms("1M") is None  # a month, not a minute


# ── Sizing warnings: a stop inside noise, a release about to land ────────────

def test_sizing_warns_on_a_stop_inside_one_4h_atr(monkeypatch):
    monkeypatch.setattr(d, "_atr_4h", lambda s: 10.0)
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)
    assert out["stop_atr_4h"] == 0.5
    assert "0.5 of one 4h ATR" in out["warning"]
    monkeypatch.setattr(d, "_atr_4h", lambda s: 4.0)
    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)
    assert out["stop_atr_4h"] == 1.25 and "warning" not in out


def test_sizing_warns_on_a_release_within_six_hours(monkeypatch):
    monkeypatch.setattr(d, "_macro_within", lambda h: {"title": "Core PCE", "in_hours": 0.8})
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    out = d.position_size("BTC", 100.0, 95.0, risk_pct=1.0)
    assert "Core PCE in 0.8 h" in out["warning"]


def test_macro_within_reads_the_calendar(monkeypatch):
    nxt = {"title": "CPI", "in_hours": 3.0}
    monkeypatch.setattr(calendar_service, "upcoming", lambda h, imp, c: {"next": nxt})
    assert d._macro_within(6) == nxt
    monkeypatch.setattr(calendar_service, "upcoming",
                        lambda h, imp, c: {"next": {"title": "CPI", "in_hours": 9.0}})
    assert d._macro_within(6) is None
    monkeypatch.setattr(calendar_service, "upcoming",
                        lambda h, imp, c: {"error": {"message": "down"}})
    assert d._macro_within(6) is None


def test_atr_4h_is_the_closed_bar_wilder_atr(monkeypatch):
    now = int(time.time() * 1000)
    bars = _dated(300, H4, now - now % H4)
    monkeypatch.setattr(bn, "fetch_candles", lambda s, tf, limit: (bars, "test"))
    from tradingview_mcp.core.services.indicators_calc import calc_atr
    closed = bars[:-1]
    want = calc_atr([c["high"] for c in closed], [c["low"] for c in closed],
                    [c["close"] for c in closed], 14)[-1]
    assert d._atr_4h("BTCUSDT") == pytest.approx(want)
    assert d.market_regime("BTC", ["4h"])["timeframes"][0]["atr"] == pytest.approx(want, rel=1e-6)


def test_open_risk_counts_a_resting_order_as_if_filled(monkeypatch):
    monkeypatch.setattr(d, "_beta_to_btc", lambda s: 1.0)
    paper_store.reset_wallet(10_000.0, "USDT", 0.0, 10.0)
    placed = orders.place_order("ETHUSDT", "long", 900.0, limit_price=90.0, stop_loss=85.0)
    assert "error" not in placed, placed
    book = d.open_risk(10_000.0)
    # 10 units filled at 90, stopped at 85: 50, 0.5% of equity.
    assert book["resting_orders"] == 1 and book["open_risk_pct"] == pytest.approx(0.5)
    assert book["btc_beta_exposure_pct"] == 0.0  # not filled, no exposure yet

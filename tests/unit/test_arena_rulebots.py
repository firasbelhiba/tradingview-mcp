"""Rule bots: free baseline agents that follow a fixed rule. Offline."""
import contextvars
import math

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, rulebots, runner, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc

PRICE = {"v": 100.0}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_AGENTS", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, store, journal):
        mod._initialised.clear()
    PRICE["v"] = 100.0
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (PRICE["v"], "test"))
        monkeypatch.setattr(mod, "bars_since", lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    yield
    for mod in (paper_store, store, journal):
        mod._initialised.clear()


def _candles(closes, spread=0.5):
    return [{"open": c, "high": c + spread, "low": c - spread, "close": c} for c in closes]


# ── Decisions ─────────────────────────────────────────────────────────────────

def test_ema_trend_buys_an_uptrend_and_leaves_when_it_breaks():
    up = _candles([50 + i * 0.5 for i in range(120)])
    d = rulebots.ema_trend(up, in_trade=False)
    assert d["action"] == "long" and d["stop"] < up[-1]["close"]
    assert rulebots.ema_trend(up, in_trade=True)["action"] == "trail"
    crash = _candles([50 + i * 0.5 for i in range(120)] + [60.0])
    assert rulebots.ema_trend(crash, in_trade=True)["action"] == "exit"
    down = _candles([110 - i * 0.5 for i in range(120)])
    assert rulebots.ema_trend(down, in_trade=False)["action"] == "hold"


def test_rsi_dip_buys_a_selloff_and_sells_the_recovery():
    selloff = _candles([100 - i for i in range(40)])
    assert rulebots.rsi_dip(selloff, in_trade=False)["action"] == "long"
    bounce = _candles([100 - i for i in range(40)] + [61 + 3 * i for i in range(15)])
    assert rulebots.rsi_dip(bounce, in_trade=True)["action"] == "exit"


def test_breakout_needs_a_close_above_the_prior_high():
    flat = [100 + math.sin(i) for i in range(60)]
    assert rulebots.breakout(_candles(flat), in_trade=False)["action"] == "hold"
    d = rulebots.breakout(_candles(flat + [105.0]), in_trade=False)
    assert d["action"] == "long" and d["stop"] < 105


# ── In an arena ───────────────────────────────────────────────────────────────

def _bot(model="rule:ema-trend"):
    service.create_arena("war", starting_balance=10_000)
    out = service.add_agent("war", "trend-rule", model=model)
    assert "agent" in out, out
    arena = store.get_arena("war")
    return store.agent_by_name(arena["id"], "trend-rule"), arena


def _positions(space):
    def read():
        spaces.CURRENT.set(space)
        paper_store.select_wallet(None)
        return paper_store.list_positions(paper_store.OPEN)
    return contextvars.Context().run(read)


def test_a_rule_bot_trades_its_own_wallet_with_no_key(monkeypatch):
    agent, arena = _bot()
    assert agent["model"] == "rule:ema-trend" and agent["every_minutes"] == 240
    assert agent["strategy"].startswith("Rule bot.")
    up = _candles([50 + i * 0.5 for i in range(120)] + [0])  # last bar is forming
    monkeypatch.setattr(rulebots, "run", lambda a, ar, ct, candles_for=None:
                        rulebots.__dict__["_real_run"](a, ar, ct, lambda s, tf: up))
    out = runner.run_agent(agent, arena)
    assert out["error"] is None, out
    assert out["estimated_cost_usd"] == 0.0 and out["summary"].startswith("Opened long BTCUSDT")
    opened = _positions(agent["space"])
    assert len(opened) == 1 and opened[0]["stop_loss"] < 100
    # 1% risk: the loss at the stop is about 100 on 10,000.
    loss = opened[0]["notional"] * (100 - opened[0]["stop_loss"]) / 100
    assert 80 < loss <= 101
    assert paper_store.get_wallet() is None, "the owner's wallet is untouched"

    # Run now works for a rule bot with the Claude runner off.
    assert "run" in service.run_agent_now("war", "trend-rule")


def test_the_scheduler_runs_rule_bots_even_over_budget(monkeypatch):
    agent, arena = _bot()
    service.add_agent("war", "claude", "trend", "claude-opus-5-6")
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "1")
    run = store.start_run(store.agent_by_name(arena["id"], "claude")["id"], "m")
    store.finish_run(run, cost_usd=2.0)
    names = [a["name"] for a, _ in runner.due_agents()]
    assert names == ["trend-rule"]


def test_unknown_rule_bots_are_refused_and_listed():
    service.create_arena("war")
    assert "error" in service.add_agent("war", "x", model="rule:martingale")
    listed = [b["model"] for b in service.strategy_templates()["rule_bots"]]
    assert listed == ["rule:ema-trend", "rule:rsi-dip", "rule:breakout"]


rulebots._real_run = rulebots.run


# ── Backtest ──────────────────────────────────────────────────────────────────

def _dated(closes, spread=0.5):
    out = _candles(closes, spread)
    for i, c in enumerate(out):
        c["date"] = f"bar{i}"
    return out


def test_a_steady_uptrend_is_ridden_and_fees_are_paid():
    closes = [50 + i * 0.25 for i in range(500)]
    r = rulebots.simulate("rule:ema-trend", _dated(closes))
    assert r["return_pct"] > 0 and r["trades"] >= 1
    assert r["buy_and_hold_pct"] > r["return_pct"], "1% risk sizing holds less than all-in"
    no_fee = rulebots.simulate("rule:ema-trend", _dated(closes), fee_pct=0.0)
    assert no_fee["return_pct"] > r["return_pct"]


def test_a_gap_through_the_stop_fills_at_the_open():
    closes = [50 + i * 0.25 for i in range(300)]
    candles = _dated(closes)
    crash = {"open": 20.0, "high": 20.5, "low": 19.5, "close": 20.0, "date": "crash"}
    r = rulebots.simulate("rule:ema-trend", candles + [crash])
    last = r["last_trades"][-1]
    assert last["why"] == "stop" and last["exit"] == 20.0


def test_backtest_validates_and_explains(monkeypatch):
    from tradingview_mcp.core.services import binance_service as bn

    closes = [100 - i * 0.05 + math.sin(i / 3) for i in range(1500)]
    monkeypatch.setattr(bn, "fetch_candles", lambda s, tf, n: (_dated(closes[:n]), "test"))
    out = rulebots.backtest("btc", 60)
    assert out["symbol"] == "BTCUSDT" and len(out["results"]) == 3
    assert all("read" in r for r in out["results"])
    assert "error" in rulebots.backtest("btc", 60, "rule:nope")

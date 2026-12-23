"""Arena rules that hang on the wallet's money. Offline: prices are faked.

  * ``max_total_drawdown_pct`` stops new trades once equity is that far
    below the starting balance; an arena whose rules lack the key (every
    arena created before the rule) keeps trading as it agreed to;
  * a wallet with a position that cannot be priced opens nothing, because
    every limit is a share of an equity that is then unknown.
"""
import contextvars

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, rules, service, store
from tradingview_mcp.core.services import paper_pricing as px
from tradingview_mcp.core.services import paper_store as wallet_store
from tradingview_mcp.core.services import paper_trading_service as svc

PRICE = {"value": 100.0}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_TELEGRAM_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()
    PRICE["value"] = 100.0
    monkeypatch.setattr(px, "mark_price", lambda s, m: (PRICE["value"], "test"))
    monkeypatch.setattr(px, "bars_since", lambda s, ms, m, now_ms=None: ([], "1m"))
    monkeypatch.setattr(px, "funding_cost", lambda *a, **k: (0.0, 0))


def as_space(space, fn, *args, **kwargs):
    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


def _agent(rules_patch=None):
    assert "created" in service.create_arena("war")
    arena = store.get_arena("war")
    if rules_patch is not None:
        store.update_arena(arena["id"], rules={**arena["rules"], **rules_patch})
    assert "agent" in service.add_agent("war", "bot", "trend following on BTC")
    return store.agent_by_name(arena["id"], "bot")


def agent_open(agent, **kw):
    params = dict(symbol="BTCUSDT", side="long", notional=1000.0,
                  market="futures", leverage=1.0, stop_loss=95.0)
    params.update(kw)
    return as_space(agent["space"], svc.open_trade, **params)


def test_new_trades_stop_below_the_total_drawdown_floor(monkeypatch):
    agent = _agent({"max_total_drawdown_pct": 25})
    monkeypatch.setattr(rules, "day_start_equity", lambda a, ar: 7_400.0)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 7_400.0)  # 26% down
    out = agent_open(agent)
    assert out["error"]["rule"] == "max_total_drawdown"
    assert out["error"]["floor"] == pytest.approx(7_500.0)
    assert as_space(agent["space"], wallet_store.list_positions) == []


def test_above_the_floor_trading_goes_on(monkeypatch):
    agent = _agent({"max_total_drawdown_pct": 25})
    monkeypatch.setattr(rules, "day_start_equity", lambda a, ar: 7_600.0)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 7_600.0)  # 24% down
    out = agent_open(agent, notional=500.0)
    assert "error" not in out, out


def test_an_arena_without_the_rule_keeps_trading(monkeypatch):
    agent = _agent()
    arena = store.get_arena("war")
    old_rules = {k: v for k, v in arena["rules"].items()
                 if k != "max_total_drawdown_pct"}
    store.update_arena(arena["id"], rules=old_rules)
    monkeypatch.setattr(rules, "day_start_equity", lambda a, ar: 6_000.0)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 6_000.0)  # 40% down
    out = agent_open(agent, notional=200.0)
    assert out.get("error", {}).get("rule") != "max_total_drawdown", out


def test_the_floor_also_stops_resting_orders(monkeypatch):
    from tradingview_mcp.core.services import paper_orders as orders

    agent = _agent({"max_total_drawdown_pct": 10})
    monkeypatch.setattr(rules, "day_start_equity", lambda a, ar: 8_900.0)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 8_900.0)
    out = as_space(agent["space"], orders.place_order, "BTCUSDT", "long",
                   1000.0, 98.0, stop_loss=95.0)
    assert out["error"]["rule"] == "max_total_drawdown"


def test_nothing_opens_while_a_position_cannot_be_priced(monkeypatch):
    agent = _agent()
    assert "opened" in agent_open(agent, notional=500.0)

    def btc_down(symbol, market):
        if symbol == "BTCUSDT":
            raise RuntimeError("no price")
        return 100.0, "test"

    monkeypatch.setattr(px, "mark_price", btc_down)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 10_000.0)
    out = agent_open(agent, symbol="ETHUSDT", notional=500.0)
    assert out["error"]["rule"] == "unpriced"
    assert out["error"]["retryable"] is True
    assert out["error"]["unpriced"][0]["symbol"] == "BTCUSDT"

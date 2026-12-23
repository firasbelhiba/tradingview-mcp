"""The arena part of the morning summary: each agent's last 24 hours and
one health line. Offline: prices are faked, nothing is sent.

What matters: per agent, the equity change the recorder measured, trades
opened and closed, and the AI cost of its runs (an estimate, said so); one
line on whether the recorder and runner keep time and what the AI spent
yesterday; and the summary is still cut at whole sections.
"""
import contextvars

import pytest

from tradingview_mcp.core import daily_summary as ds
from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as wallet_store
from tradingview_mcp.core.services import paper_trading_service as svc

HOUR = 3_600_000
DAY = 24 * HOUR


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_TELEGRAM_TOKEN", "TRADINGVIEW_MCP_AGENTS",
                "TRADINGVIEW_MCP_AGENT_DAILY_USD", "TRADINGVIEW_MCP_TIMEZONE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ds, "_market_line", lambda: None)
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * HOUR)
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since", lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    for mod in (store, journal, wallet_store):
        mod._initialised.clear()
    yield tmp_path
    for mod in (store, journal, wallet_store):
        mod._initialised.clear()


def as_space(space, fn, *args, **kwargs):
    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


def _war():
    out = service.create_arena("war", starting_balance=10_000, title="December war")
    assert "created" in out, out
    arena = store.get_arena("war")
    now = store.now_ms()
    store.set_setting("heartbeat-recorder", str(now))
    store.set_setting("heartbeat-runner", str(now))
    store.record_equity(arena["id"], 0, now, 10_100, price=101)
    return arena


def _agent(name="bot", **kw):
    out = service.add_agent("war", name, "trend following on BTC", **kw)
    assert "agent" in out, out
    return store.agent_by_name(store.get_arena("war")["id"], name)


def _open(agent):
    out = as_space(agent["space"], svc.open_trade, symbol="BTCUSDT", side="long",
                   notional=1000.0, market="futures", leverage=1.0, stop_loss=95.0)
    assert "error" not in out, out
    return out


def _run(agent, cost, started_ms=None):
    run = store.start_run(agent["id"], agent.get("model"))
    store.finish_run(run, cost_usd=cost)
    if started_ms is not None:
        with store._connect() as conn:
            conn.execute("UPDATE runs SET started_ms = ? WHERE id = ?", (started_ms, run))


def test_each_agent_gets_its_last_24_hours():
    arena = _war()
    bot = _agent()
    now = store.now_ms()
    store.record_equity(arena["id"], bot["id"], now - 25 * HOUR, 10_000)
    store.record_equity(arena["id"], bot["id"], now, 10_300)
    _open(bot)
    _run(bot, 0.42)
    text = ds.build(remember=False)
    assert "1. bot +3.00%" in text
    assert "   24 h: +300.00 USDT (+3.0%) · 1 opened, 0 closed · AI $0.42" in text
    assert "BTC buy & hold +1.00% · ranks are after AI cost" in text


def test_the_change_is_against_the_value_24_hours_ago():
    arena = _war()
    bot = _agent()
    now = store.now_ms()
    store.record_equity(arena["id"], bot["id"], now - 30 * HOUR, 9_000)
    store.record_equity(arena["id"], bot["id"], now - 25 * HOUR, 10_500)
    store.record_equity(arena["id"], bot["id"], now - 2 * HOUR, 9_900)
    store.record_equity(arena["id"], bot["id"], now, 10_290)
    lines = ds._arena_block(arena, "running", now)
    assert "   24 h: -210.00 USDT (-2.0%) · 0 opened, 0 closed · AI $0.00" in lines


def test_a_young_agent_is_measured_from_the_start():
    arena = _war()
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 9_950)
    assert "24 h: -50.00 USDT (-0.5%)" in ds.build(remember=False)


def test_closed_trades_and_a_rule_bot_without_ai_cost():
    arena = _war()
    bot = _agent("ema", model="rule:ema-trend")
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_000)
    opened = _open(bot)
    position_id = opened["opened"]["position_id"]
    closed = as_space(bot["space"], svc.close_trade, position_id, "test")
    assert "error" not in closed, closed
    text = ds.build(remember=False)
    assert "24 h: 0.00 USDT (0.0%) · 1 opened, 1 closed" in text
    line = next(l for l in text.splitlines() if "1 opened, 1 closed" in l)
    assert "AI $" not in line, "a rule bot costs nothing"


def test_the_health_line_says_all_is_on_time_and_what_ai_spent():
    arena = _war()
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_000)
    now = store.now_ms()
    today = now - now % DAY
    _run(bot, 1.25, started_ms=today - HOUR)
    _run(bot, 0.30)   # today: not yesterday
    text = ds.build(remember=False)
    assert ("🩺 recorder and runner on time · Claude agents off · AI spend "
            "yesterday $1.25 of $10.00 cap (estimated)") in text


def test_the_health_line_flags_a_late_recorder_and_pauses():
    arena = _war()
    _agent()
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 40 * 60_000))
    service.pause("war")
    line = ds._health_line()
    assert line.startswith("🩺 ⚠️ recorder late (last pass 40 min ago)")
    assert "paused: war" in line
    assert arena["name"] == "war"


def test_rule_bots_alone_do_not_mention_claude_or_ai_spend():
    arena = _war()
    bot = _agent("ema", model="rule:ema-trend")
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_000)
    assert ds._health_line() == "🩺 recorder and runner on time"


def test_no_health_line_without_an_arena():
    svc.reset_wallet(1000.0, "USDT", 0.0, 20.0)
    assert "🩺" not in ds.build(remember=False)


def test_a_friend_gets_neither_the_arena_nor_its_health():
    arena = _war()
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_000)
    spaces.add("friend")
    text = as_space("friend", ds.build, remember=False)
    assert "⚔️" not in text and "🩺" not in text


def test_a_long_summary_is_still_cut_at_whole_sections(monkeypatch):
    arena = _war()
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_300)
    svc.reset_wallet(1000.0, "USDT", 0.0, 20.0)
    monkeypatch.setattr(ds, "_wallet_block", lambda name: (
        [f"💼 Wallet {name}"] + [f"• line {i} " + "x" * 40 for i in range(200)], 1000.0))
    text = ds.build(remember=False)
    assert len(text) <= 3500
    assert "24 h: +300.00 USDT" in text and "🩺 recorder and runner on time" in text
    assert "💼" not in text, "the wallet section goes whole, not cut mid-way"
    assert "1 more section(s) cut" in text
    assert text.endswith(ds._FOOTER)


def test_a_broken_recap_costs_its_line_not_the_standing(monkeypatch):
    arena = _war()
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_300)

    def broken(*a, **k):
        raise RuntimeError("wallet locked")

    monkeypatch.setattr(service, "_all_positions", broken)
    text = ds.build(remember=False)
    assert "1. bot +3.00%" in text and "24 h:" not in text

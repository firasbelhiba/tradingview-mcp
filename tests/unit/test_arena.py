"""The arena. Offline: prices are faked.

What matters most:
  * an agent cannot get around the rules: no stop, too much risk, too big,
    too much leverage, too many trades, a bad day, a reset, another wallet,
    trading before the start or after the end;
  * the owner's and friends' wallets are untouched by any of it;
  * only the owner can create or change an arena;
  * the numbers are right: equity per hour, buy-and-hold, ranking, drawdown.
"""
import contextvars
import math

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, recorder, rules, service, stats, store
from tradingview_mcp.core.services import paper_orders as orders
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
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (PRICE["value"], "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    yield tmp_path
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()


def as_space(space, fn, *args, **kwargs):
    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


def _arena(name="war", **kw):
    out = service.create_arena(name, **kw)
    assert "created" in out, out
    return out


def _agent(arena="war", name="bot"):
    out = service.add_agent(arena, name, "trend following on BTC")
    assert "agent" in out, out
    return store.agent_by_name(store.get_arena(arena)["id"], name)


def agent_open(agent, **kw):
    params = dict(symbol="BTCUSDT", side="long", notional=1000.0,
                  market="futures", leverage=1.0, stop_loss=95.0)
    params.update(kw)
    return as_space(agent["space"], svc.open_trade, **params)


# ── Creating ──────────────────────────────────────────────────────────────────

def test_an_arena_is_created_with_default_rules():
    out = _arena(starting_balance=5000, days=3)
    created = out["created"]
    assert created["state"] == "running"
    assert created["starting_balance"] == 5000
    assert created["rules"]["require_stop"] is True
    assert created["rules"]["max_risk_pct"] == 2.0


def test_only_the_owner_can_create_or_change_an_arena():
    spaces.add("friend")
    out = as_space("friend", service.create_arena, "sneaky")
    assert out["error"]["code"] == "INVALID_PARAMETER"
    _arena()
    assert "error" in as_space("friend", service.add_agent, "war", "x", "s")
    assert "error" in as_space("friend", service.stop_arena, "war")


def test_bad_names_and_duplicates_are_refused():
    assert "error" in service.create_arena("Bad Name!")
    _arena()
    assert "error" in service.create_arena("war")
    assert "error" in service.create_arena("x", rules={"cheat": 1})


def test_an_agent_gets_its_own_space_and_funded_wallet():
    _arena(starting_balance=2500)
    out = service.add_agent("war", "bot", "mean reversion")
    assert out["link_suffix"].startswith("/u/") and out["link_suffix"].endswith("/mcp")
    agent = store.agent_by_name(store.get_arena("war")["id"], "bot")
    wallet = as_space(agent["space"], wallet_store.get_wallet)
    assert wallet["starting_balance"] == 2500 and wallet["cash"] == 2500
    assert wallet_store.get_wallet() is None, "the owner's wallet is not touched"


def test_an_agent_needs_a_strategy_and_a_unique_name():
    _arena()
    assert "error" in service.add_agent("war", "bot", "  ")
    _agent()
    assert "error" in service.add_agent("war", "bot", "again")


# ── Rules an agent cannot get around ──────────────────────────────────────────

def test_a_trade_within_the_rules_opens():
    _arena()
    out = agent_open(_agent())
    assert "error" not in out, out


def test_every_trade_needs_a_stop():
    _arena()
    out = agent_open(_agent(), stop_loss=None)
    assert out["error"]["code"] == "ARENA_RULE"
    assert out["error"]["rule"] == "require_stop"


def test_risk_at_the_stop_is_capped_and_the_fix_is_given():
    _arena()  # 10,000 balance, 2% risk = 200
    out = agent_open(_agent(), notional=5000.0, stop_loss=90.0)  # 10% stop -> 500
    err = out["error"]
    assert err["rule"] == "max_risk"
    assert err["max_notional_for_this_stop"] == pytest.approx(2000.0)


def test_position_size_is_capped():
    _arena()  # 50% of 10,000
    out = agent_open(_agent(), notional=6000.0, stop_loss=99.9)
    assert out["error"]["rule"] == "max_position"


def test_leverage_is_capped():
    _arena(max_leverage=3)
    out = agent_open(_agent(), leverage=5.0)
    assert "error" in out, "refused, by the arena or by the wallet's own maximum"
    assert "3" in out["error"]["message"]


def test_open_trades_are_capped():
    _arena(rules={"max_open": 2})
    agent = _agent()
    assert "error" not in agent_open(agent, notional=500.0)
    assert "error" not in agent_open(agent, notional=500.0)
    assert agent_open(agent, notional=500.0)["error"]["rule"] == "max_open"


def test_orders_follow_the_same_rules():
    _arena()
    agent = _agent()
    out = as_space(agent["space"], orders.place_order, "BTCUSDT", "long",
                   1000.0, 90.0)
    assert out["error"]["rule"] == "require_stop"
    ok = as_space(agent["space"], orders.place_order, "BTCUSDT", "long",
                  1000.0, 90.0, stop_loss=85.0)
    assert "error" not in ok, ok


def test_a_bad_day_stops_new_trades(monkeypatch):
    _arena()
    agent = _agent()
    arena = store.get_arena("war")
    store.record_equity(arena["id"], agent["id"], store.now_ms(), 10_000.0)
    monkeypatch.setattr(rules, "wallet_equity", lambda: 9_300.0)  # -7%
    out = agent_open(agent)
    assert out["error"]["rule"] == "max_daily_loss"


def test_an_agent_cannot_reset_or_use_another_wallet():
    _arena()
    agent = _agent()
    out = as_space(agent["space"], svc.reset_wallet, 1_000_000.0,
                   confirm_wipe=True)
    assert out["error"]["rule"] == "no_reset"
    out = as_space(agent["space"], svc.wallet_status, wallet="secret")
    assert out["error"]["rule"] == "one_wallet"


def test_no_trading_before_the_start_or_after_the_end():
    _arena("later", starts_in_minutes=60)
    early = _agent("later")
    assert agent_open(early)["error"]["rule"] == "not_started"
    _arena("done")
    late = _agent("done")
    service.stop_arena("done")
    assert agent_open(late)["error"]["rule"] == "finished"


def test_a_retired_agent_opens_nothing():
    _arena()
    agent = _agent()
    service.retire_agent("war", "bot")
    assert agent_open(agent)["error"]["rule"] == "retired"


def test_the_owner_and_friends_are_untouched():
    _arena()
    _agent()
    svc.reset_wallet(1000.0, "USDT", 0.0, 20.0)
    out = svc.open_trade("BTCUSDT", "long", 900.0, market="spot")  # no stop
    assert "error" not in out, "the owner trades without arena rules"
    spaces.add("friend")
    as_space("friend", svc.reset_wallet, 1000.0, "USDT", 0.0, 20.0)
    out = as_space("friend", svc.open_trade, "BTCUSDT", "long", 900.0,
                   market="spot")
    assert "error" not in out


# ── Recording and standings ───────────────────────────────────────────────────

def test_the_recorder_writes_agents_and_buy_and_hold():
    _arena(starting_balance=10_000)
    agent = _agent()
    arena = store.get_arena("war")
    recorder.record_arena(arena)
    PRICE["value"] = 110.0
    recorder.record_arena(store.get_arena("war"), store.now_ms() + 3_600_000)
    bench = store.equity_series(arena["id"], 0)
    assert [round(r["equity"]) for r in bench] == [10_000, 11_000]
    mine = store.equity_series(arena["id"], agent["id"])
    assert len(mine) == 2 and mine[-1]["equity"] == pytest.approx(10_000)


def test_the_current_hour_is_rewritten_not_duplicated():
    _arena()
    agent = _agent()
    arena = store.get_arena("war")
    now = store.now_ms()
    hour = now - now % 3_600_000
    store.record_equity(arena["id"], agent["id"], hour + 60_000, 10_000)
    store.record_equity(arena["id"], agent["id"], hour + 120_000, 10_050)
    series = store.equity_series(arena["id"], agent["id"])
    assert len(series) == 1 and series[0]["equity"] == 10_050


def test_standings_rank_by_return_against_buy_and_hold():
    _arena(starting_balance=10_000)
    winner, loser = _agent(name="winner"), _agent(name="loser")
    for a in (winner, loser):  # a Claude agent is ranked once it has run
        store.finish_run(store.start_run(a["id"], "m"))
    arena = store.get_arena("war")
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 10_500, price=105)
    store.record_equity(arena["id"], winner["id"], now, 11_000)
    store.record_equity(arena["id"], loser["id"], now, 9_000)
    board = service.standings("war")
    rows = board["leaderboard"]
    assert [r["agent"] for r in rows] == ["winner", "loser"]
    assert rows[0]["rank"] == 1 and rows[0]["return_pct"] == 10.0
    assert rows[0]["vs_buy_and_hold_pct"] == 5.0
    assert rows[1]["max_drawdown_pct"] == 10.0
    assert board["benchmarks"]["buy_and_hold"]["return_pct"] == 5.0
    assert board["reliability"], "a few hours is not a verdict"


def test_trades_show_each_agents_reasoning():
    _arena()
    agent = _agent()
    agent_open(agent, note="breakout above the range high")
    out = service.trades("war")
    assert out["trades"][0]["agent"] == "bot"
    assert out["trades"][0]["reasoning"] == "breakout above the range high"


def test_a_finished_arena_is_recorded_once_more_then_rests():
    _arena()
    _agent()
    service.stop_arena("war")
    arena = store.get_arena("war")
    assert recorder._needs_ticking(arena, store.now_ms() + 60_000) is False


def test_an_agent_sees_its_own_standing():
    _arena()
    agent = _agent()
    store.finish_run(store.start_run(agent["id"], "m"))
    out = as_space(agent["space"], service.my_standing)
    assert out["you_are"] == "bot"
    assert out["arena"]["rules"]["require_stop"] is True
    assert out["your_standing"]["rank"] == 1
    assert service.my_standing()["error"]["code"] == "NO_DATA"


# ── Stats ─────────────────────────────────────────────────────────────────────

def test_drawdown_is_the_worst_fall_from_a_peak():
    assert stats.max_drawdown_pct([100, 120, 90, 130, 117]) == pytest.approx(25.0)
    assert stats.max_drawdown_pct([100, 101, 102]) == 0.0


def test_period_changes_add_up_to_the_total():
    series = [{"hour_ms": h * 3_600_000, "equity": e}
              for h, e in enumerate([10_100, 10_050, 10_300, 9_900])]
    hourly = stats.period_pnl(series, 3_600_000, 10_000)
    assert sum(r["pnl"] for r in hourly) == pytest.approx(-100)
    daily = stats.period_pnl(series, 86_400_000, 10_000)
    assert len(daily) == 1 and daily[0]["pnl"] == pytest.approx(-100)


def test_trade_stats():
    out = stats.trade_stats([
        {"realised_pnl": 100, "entry_fee": 1, "exit_fee": 1},
        {"realised_pnl": -50, "entry_fee": 1, "exit_fee": 1},
        {"realised_pnl": 50, "entry_fee": 1, "exit_fee": 1},
    ])
    assert out["trades"] == 3 and out["win_rate_pct"] == pytest.approx(66.7)
    assert out["profit_factor"] == 3.0 and out["fees_paid"] == 6.0


def test_sharpe_waits_for_enough_data():
    assert stats.sharpe([100 + i for i in range(10)]) is None
    values = [100 * (1.001 if i % 2 else 0.9995) ** i for i in range(100)]
    assert stats.sharpe(values) is not None


# ── Journal ───────────────────────────────────────────────────────────────────

def test_the_journal_is_kept_in_order_and_private():
    journal.write("BTC holds 95k, long bias", "thesis", "btc")
    journal.write("wait for a retest", "plan")
    out = journal.read()
    assert [n["kind"] for n in out["notes"]] == ["thesis", "plan"]
    assert journal.read(symbol="BTCUSDT")["count"] == 1
    spaces.add("other")
    assert as_space("other", journal.read)["count"] == 0


def test_the_journal_refuses_bad_input():
    assert "error" in journal.write("", "note")
    assert "error" in journal.write("x", "diary")


# ── Morning summary ───────────────────────────────────────────────────────────

def test_the_owners_morning_summary_carries_the_leaderboard(monkeypatch):
    from tradingview_mcp.core import daily_summary

    monkeypatch.setattr(daily_summary, "_market_line", lambda: None)
    _arena(starting_balance=10_000, title="December war")
    bot = _agent()
    arena = store.get_arena("war")
    store.record_equity(arena["id"], 0, store.now_ms(), 10_100, price=101)
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_300)
    run = store.start_run(bot["id"], "m")
    store.finish_run(run, error="stopped: max_tokens")
    text = daily_summary.build(remember=False)
    assert "⚔️ December war" in text
    assert "1. bot +3.00% (+2.00% vs BTC)" in text
    assert "BTC buy & hold +1.00%" in text
    assert "1 agent run(s)" in text

    spaces.add("friend")
    assert "⚔️" not in as_space("friend", daily_summary.build, remember=False)


# ── Skill or luck ─────────────────────────────────────────────────────────────

def _series(fn, hours=200):
    return [{"hour_ms": h * 3_600_000, "equity": fn(h)} for h in range(hours)]


def test_a_steady_edge_is_called_strong_and_noise_is_not():
    import random

    rng = random.Random(1)
    bench_vals = [10_000.0]
    for _ in range(199):
        bench_vals.append(bench_vals[-1] * (1 + rng.gauss(0, 0.004)))
    bench = _series(lambda h: bench_vals[h])
    winner = _series(lambda h: bench_vals[h] * 1.0015 ** h)  # +0.15%/h over BTC
    out = stats.edge(winner, bench, competitors=3)
    assert out["p_beats_buy_and_hold"] > 0.99
    assert out["read"] == "strong evidence it beats holding BTC"

    rng2 = random.Random(2)
    noisy_vals = [10_000.0]
    for _ in range(199):
        noisy_vals.append(noisy_vals[-1] * (1 + rng2.gauss(0, 0.004)))
    noise = _series(lambda h: noisy_vals[h])
    read = stats.edge(noise, bench, competitors=3)["read"]
    assert "strong evidence it beats" not in read


def test_edge_waits_for_enough_hours():
    short = _series(lambda h: 10_000 + h, hours=50)
    assert stats.edge(short, short)["read"].startswith("needs more than 72 hours")


def test_more_competitors_raise_the_bar():
    import random

    rng = random.Random(3)
    bench_vals = [10_000.0]
    for _ in range(149):
        bench_vals.append(bench_vals[-1] * (1 + rng.gauss(0, 0.004)))
    bench = _series(lambda h: bench_vals[h], 150)
    mild = _series(lambda h: bench_vals[h] * 1.0003 ** h * (1 + 0.003 * math.sin(h)), 150)
    one = stats.edge(mild, bench, competitors=1)
    many = stats.edge(mild, bench, competitors=20)
    assert many["bar_for_strong"] > one["bar_for_strong"]


def test_probabilistic_sharpe_is_a_probability():
    up = [0.001 + 0.002 * ((-1) ** i) for i in range(100)]
    p = stats.probabilistic_sharpe(up)
    assert 0.5 < p <= 1.0
    assert stats.probabilistic_sharpe(up[:10]) is None


# ── Templates ─────────────────────────────────────────────────────────────────

def test_an_agent_can_start_from_a_template():
    from tradingview_mcp.core.arena import templates

    _arena()
    out = service.add_agent("war", "swing", template="firas-swing",
                            strategy="Only trade during European hours.")
    assert "agent" in out, out
    agent = store.agent_by_name(store.get_arena("war")["id"], "swing")
    assert agent["strategy"].startswith(str(templates.TEMPLATES["firas-swing"]["strategy"]))
    assert agent["strategy"].endswith("Also: Only trade during European hours.")
    assert agent["every_minutes"] == 120
    assert "error" in service.add_agent("war", "x", template="moonshot")
    names = [t["template"] for t in service.strategy_templates()["templates"]]
    assert {"trend", "range", "breakout", "positioning", "rotation", "firas-swing"} == set(names)


def test_the_morning_summary_lists_todays_releases(monkeypatch):
    from tradingview_mcp.core import daily_summary
    from tradingview_mcp.core.services import calendar_service

    monkeypatch.setattr(daily_summary, "_market_line", lambda: None)
    monkeypatch.setenv("TRADINGVIEW_MCP_TIMEZONE", "Europe/Paris")
    monkeypatch.setattr(calendar_service, "upcoming", lambda *a, **k: {"events": [
        {"title": "Core PCE Price Index m/m", "at_utc": "2026-12-23T13:30+00:00",
         "in_hours": 4.5, "forecast": "0.2%", "previous": "0.3%"}]})
    text = daily_summary.build(remember=False)
    assert "📅 Market-moving releases" in text
    assert "Core PCE Price Index m/m (forecast 0.2%, previous 0.3%)" in text


# ── Closing report ────────────────────────────────────────────────────────────

def test_the_owner_gets_one_closing_report(monkeypatch):
    from tradingview_mcp.core import notify
    from tradingview_mcp.core.arena import recorder

    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "test")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "1")
    _arena(starting_balance=10_000, title="December war")
    bot = _agent()
    arena = store.get_arena("war")
    store.record_equity(arena["id"], 0, store.now_ms() - 3_600_000, 10_000, price=100)
    store.record_equity(arena["id"], bot["id"], store.now_ms() - 3_600_000, 10_200)
    run = store.start_run(bot["id"], "m")
    store.finish_run(run, cost_usd=12.5)
    service.stop_arena("war")
    recorder.tick()  # a later tick must not send it again
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 1
    t = texts[0]
    assert t.startswith("🏁 December war is over")
    assert "1. bot" in t and "after $12.50 of AI" in t and "BTC buy & hold" in t


def test_a_few_lucky_trades_are_not_called_skill():
    import random

    rng = random.Random(1)
    vals = [10_000.0]
    for _ in range(199):
        vals.append(vals[-1] * (1 + rng.gauss(0, 0.004)))
    bench = _series(lambda h: vals[h])
    winner = _series(lambda h: vals[h] * 1.0015 ** h)
    few = stats.edge(winner, bench, competitors=3, trades=3)
    assert few["read"].startswith("ahead of holding BTC so far, but on 3 closed trade(s)")
    # "Beats BTC in 99% of resamples" next to three trades reads as a verdict.
    assert few["p_beats_buy_and_hold"] is None and few["p_sharpe_above_zero"] is None
    assert "10 closed trades" in few["withheld"]
    enough = stats.edge(winner, bench, competitors=3, trades=12)
    assert enough["read"].startswith("strong")
    assert enough["p_beats_buy_and_hold"] > 0.99 and "withheld" not in enough


# ── Review fixes ──────────────────────────────────────────────────────────────

def test_the_day_starts_at_the_last_value_before_midnight(monkeypatch):
    _arena()
    agent = _agent()
    arena = store.get_arena("war")
    now = store.now_ms()
    midnight = now - now % 86_400_000
    store.record_equity(arena["id"], agent["id"], midnight - 3_600_000, 10_000.0)
    # Today's first hour is rewritten every tick: it follows the loss down.
    store.record_equity(arena["id"], agent["id"], midnight + 60_000, 9_300.0)
    assert rules.day_start_equity(agent, arena) == 10_000.0
    monkeypatch.setattr(rules, "wallet_equity", lambda: 9_300.0)  # -7% today
    assert agent_open(agent)["error"]["rule"] == "max_daily_loss"


def test_a_stop_cannot_be_moved_past_the_risk_limit():
    _arena()
    agent = _agent()
    opened = agent_open(agent, notional=4_000.0, stop_loss=98.0)  # 0.8% risk
    pid = opened["opened"]["position_id"]
    wide = as_space(agent["space"], svc.modify_trade, pid, stop_loss=1.0)
    assert wide["error"]["rule"] == "max_risk", wide
    assert wide["error"]["furthest_stop"] == pytest.approx(95.0, abs=0.01)
    assert "error" not in as_space(agent["space"], svc.modify_trade, pid, stop_loss=96.0)
    assert "error" not in as_space(agent["space"], svc.modify_trade, pid, stop_loss=99.0)


def test_agent_space_names_never_collide():
    _arena("a-b", days=3)
    _arena("a", days=3)
    one = service.add_agent("a-b", "c", "x")
    two = service.add_agent("a", "b-c", "x")
    assert "agent" in one and "agent" in two, (one, two)
    _arena("december-war-26", days=3)
    for name in ("trend-follower1", "trend-follower2"):
        assert "agent" in service.add_agent("december-war-26", name, "x")
    names = [a["space"] for a in store.list_agents(store.get_arena("december-war-26")["id"])]
    assert len(set(names)) == 2 and all(len(n) <= 32 for n in names)


def test_an_unknown_model_still_counts_against_the_budget():
    from tradingview_mcp.core.arena import pricing

    _arena()
    out = service.add_agent("war", "odd", "x", model="claude-made-up-9")
    assert "model_warning" in out
    known = pricing.cost_usd("claude-opus-5-6", 1_000_000, 0)
    assert pricing.cost_usd("claude-made-up-9", 1_000_000, 0) >= known > 0


def test_a_zero_budget_means_no_claude_runs(monkeypatch):
    from tradingview_mcp.core.arena import runner

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "0")
    assert runner.daily_budget_usd() == 0.0
    assert runner.budget()["exhausted"] is True
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "off")
    assert runner.daily_budget_usd() is None


def test_each_closed_trade_is_reported_once_even_if_stamped_early():
    from tradingview_mcp.core.arena import runner

    _arena()
    agent = _agent()
    pid = agent_open(agent)["opened"]["position_id"]
    as_space(agent["space"], svc.close_trade, pid)
    rows = as_space(agent["space"], wallet_store.list_positions, None)
    closed = [p for p in rows if p["status"] != wallet_store.OPEN]
    assert [p["id"] for p in runner.take_unseen(agent["id"], "brief", closed)] == [pid]
    assert runner.take_unseen(agent["id"], "brief", closed) == []
    assert len(runner.take_unseen(agent["id"], "telegram", closed)) == 1, "own list"


def test_a_manual_run_waits_for_the_one_in_progress(monkeypatch):
    from tradingview_mcp.core.arena import runner

    _arena()
    agent = _agent()
    store.start_run(agent["id"], agent["model"])
    monkeypatch.setattr(runner, "enabled", lambda: (True, ""))
    out = service.run_agent_now("war", "bot")
    assert "middle of a run" in out["error"]["message"]


def test_the_final_values_are_recorded_once():
    _arena(days=1)
    arena = store.get_arena("war")
    end = store.arena_end_ms(arena)
    assert recorder._needs_ticking(arena, end + 60_000) is True
    recorder.mark_final(arena, end + 60 * 60_000)
    assert recorder._needs_ticking(arena, end + 120 * 60_000) is False
    assert store.get_setting(f"final-late-{arena['id']}") == "60"

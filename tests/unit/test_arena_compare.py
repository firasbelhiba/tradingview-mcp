"""Head to head after AI cost, results in R, and their histograms. Offline.

What matters: a Claude agent is judged against the free rule bots, BTC and
doing nothing after paying for its model, only on the hours both were
recorded; "too early" is said under the same minimums as the edge read;
and a gross win eaten by the AI bill is called a loss.
"""
import asyncio
import json
import math
import random

import pytest

from tradingview_mcp.core.arena import service, stats, store
from tradingview_mcp.core.services import paper_store as wallet_store

H = 3_600_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("TRADINGVIEW_MCP_PAPER_DB", raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (wallet_store, store):
        mod._initialised.clear()
    stats._BOOT_CACHE.clear()
    yield
    for mod in (wallet_store, store):
        mod._initialised.clear()


def _walk(seed, hours, sd=0.004, drift=0.0, start=10_000.0):
    rng = random.Random(seed)
    vals = [start]
    for _ in range(hours - 1):
        vals.append(vals[-1] * (1 + rng.gauss(drift, sd)))
    return vals


def _arena(agents, bench, hours, start_hour=None):
    """An arena with recorded hours: ``agents`` maps name to (model, values,
    first hour index); ``bench`` is BTC buy-and-hold's values. As the
    recorder writes them: the arena starts at the first hour, an agent at
    index 0 was there from the start, a later one joined 30 s into its first
    hour, and each hour's value is taken a minute in."""
    service.create_arena("war", starting_balance=10_000)
    arena = store.get_arena("war")
    first = start_hour if start_hour is not None else (store.now_ms() // H - hours) * H
    rows = [(arena["id"], 0, first + i * H, first + i * H + 60_000, v)
            for i, v in enumerate(bench)]
    ids = {}
    joins = []
    for name, (model, values, offset) in agents.items():
        service.add_agent("war", name, "test", model)
        agent = store.agent_by_name(arena["id"], name)
        joins.append((first + offset * H + (30_000 if offset else 0), agent["id"]))
        rows += [(arena["id"], agent["id"], first + (offset + i) * H,
                  first + (offset + i) * H + 60_000, v) for i, v in enumerate(values)]
    with store._connect() as conn:
        conn.executemany("INSERT INTO equity (arena_id, agent_id, hour_ms, at_ms, equity) "
                         "VALUES (?, ?, ?, ?, ?)", rows)
        conn.execute("UPDATE arenas SET starts_ms = ? WHERE id = ?", (first, arena["id"]))
        conn.executemany("UPDATE agents SET created_ms = ? WHERE id = ?", joins)
    arena = store.get_arena("war")
    for name in agents:
        ids[name] = store.agent_by_name(arena["id"], name)
    return arena, ids, first


def _cell(out, agent, vs):
    row = next(r for r in out["rows"] if r["agent"] == agent)
    return next(c for c in row["cells"] if c["vs"] == vs)


# ── Head to head ──────────────────────────────────────────────────────────────

def test_a_steady_edge_after_cost_is_called_ahead_of_the_rule_bot_btc_and_nothing():
    btc = _walk(1, 200)
    bot = _walk(2, 200, sd=0.002)
    opus = [v * 1.0015 ** i for i, v in enumerate(btc)]
    _arena({"opus": ("claude-opus-5-6", opus, 0), "ema": ("rule:ema-trend", bot, 0)}, btc, 200)
    out = stats.head_to_head("war", trade_counts={"opus": 12})
    json.dumps(out, allow_nan=False)
    assert [c["name"] for c in out["columns"]] == ["ema", "BTC buy & hold", "Do nothing"]
    assert [r["agent"] for r in out["rows"]] == ["opus"], "rule bots are columns, not rows"
    for vs in ("ema", "BTC buy & hold", "Do nothing"):
        cell = _cell(out, "opus", vs)
        assert cell["hours"] == 200
        assert cell["verdict"] == "ahead", (vs, cell)
        assert cell["gap_pct"] > 0 and cell["p_ahead"] >= out["bar_for_strong"]
    # Every hour but the first, where both still stood at the start.
    assert _cell(out, "opus", "BTC buy & hold")["hours_ahead_pct"] == 99.5
    assert _cell(out, "opus", "BTC buy & hold")["days_ahead_pct"] == 100.0
    assert "beats holding BTC after AI cost" in _cell(out, "opus", "BTC buy & hold")["read"]
    assert out["bar_for_strong"] == pytest.approx(1 - 0.05 / 3, abs=1e-4)
    assert out["minimums"] == {"hours_together_more_than": 72, "closed_trades": 10}


def test_noise_is_not_called_a_win_or_a_loss():
    btc = _walk(3, 200)
    _arena({"opus": ("claude-opus-5-6", _walk(4, 200), 0),
            "ema": ("rule:ema-trend", _walk(5, 200), 0)}, btc, 200)
    out = stats.head_to_head("war", trade_counts={"opus": 30})
    assert _cell(out, "opus", "ema")["verdict"] not in ("ahead", "behind")


def test_the_ai_bill_can_turn_a_gross_win_into_a_loss():
    bot = _walk(6, 200, sd=0.002)
    opus = [v * 1.0002 ** i for i, v in enumerate(bot)]  # about +4% over the bot, gross
    arena, ids, first = _arena({"opus": ("claude-opus-5-6", opus, 0),
                                "ema": ("rule:ema-trend", bot, 0)}, _walk(7, 200), 200)
    with store._connect() as conn:  # $5 a run, every hour: about -10% of the balance
        conn.executemany("INSERT INTO runs (agent_id, started_ms, finished_ms, cost_usd) "
                         "VALUES (?, ?, ?, 5.0)",
                         [(ids["opus"]["id"], first + i * H + 1_000, first + i * H + 2_000)
                          for i in range(200)])
    out = stats.head_to_head("war", trade_counts={"opus": 40})
    cell = _cell(out, "opus", "ema")
    assert cell["gap_pct"] < 0 and cell["verdict"] == "behind", cell
    assert "does worse than ema after AI cost" in cell["read"]
    assert _cell(out, "opus", "Do nothing")["agent_return_pct"] < 0
    row = out["rows"][0]
    assert row["ai_cost_usd"] == 1000.0
    # Beta and correlation are about market exposure: measured before the bill.
    assert row["correlation_to_btc"] is not None


def test_under_72_hours_together_it_is_too_early_but_the_gap_is_shown():
    btc = _walk(8, 50)
    _arena({"opus": ("claude-opus-5-6", [v * 1.002 ** i for i, v in enumerate(btc)], 0)},
           btc, 50)
    out = stats.head_to_head("war", trade_counts={"opus": 40})
    cell = _cell(out, "opus", "BTC buy & hold")
    assert cell["verdict"] == "too early" and cell["p_ahead"] is None
    assert "50 h together, needs more than 72" in cell["read"]
    assert cell["gap_pct"] > 0 and cell["hours_ahead_pct"] > 90, "measured even when early"
    row = out["rows"][0]
    assert row["beta_to_btc"] is None and "needs more than 72" in row["beta_note"]


def test_under_ten_closed_trades_the_probability_is_withheld():
    btc = _walk(9, 200)
    _arena({"opus": ("claude-opus-5-6", [v * 1.0015 ** i for i, v in enumerate(btc)], 0)},
           btc, 200)
    out = stats.head_to_head("war", trade_counts={"opus": 3})
    cell = _cell(out, "opus", "BTC buy & hold")
    assert cell["verdict"] == "too early" and cell["p_ahead"] is None
    assert cell["read"] == "too early: 3 closed trade(s), needs 10"
    assert cell["gap_pct"] > 0


def test_the_trade_count_is_read_from_the_wallet_when_not_given():
    btc = _walk(10, 100)
    _arena({"opus": ("claude-opus-5-6", btc, 0)}, btc, 100)
    out = stats.head_to_head("war")
    assert out["rows"][0]["closed_trades"] == 0
    assert _cell(out, "opus", "Do nothing")["read"].startswith("too early: 0 closed trade(s)")


def test_only_the_hours_both_were_recorded_are_compared():
    btc = _walk(11, 200)
    late = _walk(12, 100, sd=0.002)  # the rule bot joined 100 hours in
    arena, ids, first = _arena({"opus": ("claude-opus-5-6", btc, 0),
                                "ema": ("rule:ema-trend", late, 100)}, btc, 200)
    cell = _cell(stats.head_to_head("war", trade_counts={"opus": 20}), "opus", "ema")
    assert cell["hours"] == 100
    assert cell["from"] == store.iso(first + 100 * H + 30_000), "from the bot's join"
    # The agent from its value when the bot joined (the hour before), the bot
    # from the starting balance: its own first hour counts.
    assert cell["agent_return_pct"] == pytest.approx((btc[-1] / btc[99] - 1) * 100, abs=0.01)
    assert cell["opponent_return_pct"] == pytest.approx((late[-1] / 10_000 - 1) * 100, abs=0.01)


def _runs(agent_id, first, costs):
    """One run per (hour index, cost), started 30 s into that hour."""
    with store._connect() as conn:
        conn.executemany("INSERT INTO runs (agent_id, started_ms, finished_ms, cost_usd) "
                         "VALUES (?, ?, ?, ?)",
                         [(agent_id, first + i * H + 30_000, first + i * H + 40_000, c)
                          for i, c in costs])


@pytest.mark.parametrize("first_loss, first_run, expected", [
    # Then +0.9 an hour and a $0.60 run an hour for 120 hours, so by hand:
    # (-first loss - first run + 119 x 0.3) / 10,000.
    (40.0, 1.20, -0.055),   # 0.4% lost in the first hour, a $1.20 first run
    (300.0, 20.0, -2.843),  # 3% lost in the first hour, a $20 first run
])
def test_the_first_hour_and_first_run_count_as_on_the_leaderboard(first_loss, first_run,
                                                                   expected):
    """Regression: each cell was measured from the agent's first recorded
    hour, which already held its first-hour loss and first run. An agent
    that lost money after AI cost was called ahead of doing nothing."""
    opus = [10_000 - first_loss + 0.9 * i for i in range(120)]
    arena, ids, first = _arena({"opus": ("claude-opus-5-6", opus, 0),
                                "ema": ("rule:ema-trend", [10_000.0] * 120, 0)},
                               [10_000.0] * 120, 120)
    _runs(ids["opus"]["id"], first, [(0, first_run)] + [(i, 0.60) for i in range(1, 120)])
    board = next(r for r in service.standings("war")["leaderboard"] if r["agent"] == "opus")
    out = stats.head_to_head("war", trade_counts={"opus": 12})
    nothing = _cell(out, "opus", "Do nothing")
    assert nothing["agent_return_pct"] == pytest.approx(expected, abs=0.006)
    assert nothing["agent_return_pct"] == pytest.approx(board["return_after_ai_cost_pct"],
                                                        abs=0.011)
    assert nothing["gap_pct"] < 0 and nothing["verdict"] not in ("ahead", "likely ahead"), nothing
    assert nothing["hours_ahead_pct"] == 0.0, "never above the starting balance after cost"
    assert nothing["from"] == store.iso(first), "from its join, here the arena's start"
    flat_bot = _cell(out, "opus", "ema")
    assert flat_bot["gap_pct"] == nothing["gap_pct"] and flat_bot["verdict"] == nothing["verdict"]


def test_btc_is_measured_from_the_agents_join_as_on_the_leaderboard():
    btc = [10_000 * 1.001 ** i for i in range(150)]
    late = [10_000.0 + i for i in range(100)]  # joined 50 hours in
    _arena({"opus": ("claude-opus-5-6", late, 50)}, btc, 150)
    board = next(r for r in service.standings("war")["leaderboard"] if r["agent"] == "opus")
    cell = _cell(stats.head_to_head("war", trade_counts={"opus": 12}), "opus", "BTC buy & hold")
    # BTC from its last value before the join (hour 49), like the leaderboard.
    assert cell["opponent_return_pct"] == pytest.approx((btc[-1] / btc[49] - 1) * 100, abs=0.01)
    assert cell["opponent_return_pct"] == pytest.approx(board["benchmark_return_pct"], abs=0.011)
    assert cell["agent_return_pct"] == pytest.approx(board["return_after_ai_cost_pct"], abs=0.011)


def test_a_late_agent_is_compared_with_a_rule_bot_from_its_own_join():
    bot = [10_000.0 + 10 * i for i in range(150)]
    late = [9_990.0] * 100  # joined 50 h in and lost 10 at once
    _arena({"opus": ("claude-opus-5-6", late, 50), "ema": ("rule:ema-trend", bot, 0)},
           [10_000.0] * 150, 150)
    cell = _cell(stats.head_to_head("war", trade_counts={"opus": 12}), "opus", "ema")
    assert cell["agent_return_pct"] == -0.1, "from the starting balance"
    # The bot from where it stood when the agent joined: its hour-49 value.
    assert cell["opponent_return_pct"] == pytest.approx((bot[-1] / bot[49] - 1) * 100, abs=0.01)


# ── Claude agents against each other ──────────────────────────────────────────

def test_two_claude_agents_are_compared_with_each_other_after_cost():
    btc = _walk(21, 200)
    sonnet = _walk(22, 200, sd=0.002)
    opus = [v * 1.002 ** i for i, v in enumerate(sonnet)]  # a steady edge, gross
    arena, ids, first = _arena({"opus": ("claude-opus-5-6", opus, 0),
                                "sonnet": ("claude-sonnet-5-6", sonnet, 0),
                                "ema": ("rule:ema-trend", _walk(23, 200, sd=0.002), 0)},
                               btc, 200)
    _runs(ids["opus"]["id"], first, [(i, 1.0) for i in range(200)])  # about 2%: less than its edge
    out = stats.head_to_head("war", trade_counts={"opus": 20, "sonnet": 20})
    json.dumps(out, allow_nan=False)
    assert [(c["name"], c["kind"]) for c in out["columns"]] == [
        ("opus", "claude agent"), ("sonnet", "claude agent"), ("ema", "rule bot"),
        ("BTC buy & hold", "benchmark"), ("Do nothing", "benchmark")]
    assert [r["agent"] for r in out["rows"]] == ["opus", "sonnet"]
    own = _cell(out, "opus", "opus")
    assert own["self"] is True and own["verdict"] is None and "gap_pct" not in own
    win, loss = _cell(out, "opus", "sonnet"), _cell(out, "sonnet", "opus")
    assert win["verdict"] == "ahead" and "beats sonnet after AI cost" in win["read"], win
    assert loss["verdict"] == "behind" and "does worse than opus after AI cost" in loss["read"]
    assert win["gap_pct"] == -loss["gap_pct"] > 0, "the same pair read from either side"
    assert win["agent_return_pct"] < (opus[-1] / 10_000 - 1) * 100, "after its AI bill"
    assert win["correlation"] is not None and win["days_compared"] >= 7
    # 2 agents x (1 bot + BTC + nothing) + one pair of agents = 7 comparisons.
    assert out["bar_for_strong"] == pytest.approx(1 - 0.05 / 7, abs=1e-4)


def test_a_pair_of_agents_waits_for_the_thinner_record():
    a, b = _walk(24, 100), _walk(25, 100)
    _arena({"opus": ("claude-opus-5-6", a, 0), "sonnet": ("claude-sonnet-5-6", b, 0)},
           _walk(26, 100), 100)
    out = stats.head_to_head("war", trade_counts={"opus": 30, "sonnet": 4})
    for agent, vs in (("opus", "sonnet"), ("sonnet", "opus")):
        cell = _cell(out, agent, vs)
        assert cell["verdict"] == "too early" and cell["p_ahead"] is None
    assert _cell(out, "opus", "sonnet")["read"] == "too early: sonnet has 4 closed trade(s), needs 10"
    assert _cell(out, "sonnet", "opus")["read"] == "too early: 4 closed trade(s), needs 10"
    assert _cell(out, "opus", "Do nothing")["verdict"] != "too early", "its own record is enough"


def test_days_ahead_counts_completed_utc_days_from_the_start():
    day = 24 * H
    hours = [day * 10 + i * H for i in range(72)]  # three whole days
    a = [100.0] + [100.0 + i for i in range(1, 73)]           # up every day
    b = [100.0] + [100.0] * 24 + [130.0] * 24 + [130.0] * 24  # one big day
    assert stats._days_ahead(hours, a, b, now_ms=day * 13) == (3, 2)
    assert stats._days_ahead(hours, a, b, now_ms=day * 13 - 1) == (2, 1), "today is left out"
    assert stats._days_ahead([], [100.0], [100.0], now_ms=day * 13) == (0, 0)


def test_beta_and_correlation_to_btc():
    btc = _walk(13, 150)
    levered = [10_000.0]
    for a, b in zip(btc, btc[1:]):
        levered.append(levered[-1] * (1 + 2 * (b / a - 1)))
    _arena({"opus": ("claude-opus-5-6", levered, 0),
            "flat": ("claude-haiku-5-5", [10_000.0] * 150, 0)}, btc, 150)
    out = stats.head_to_head("war", trade_counts={"opus": 20, "flat": 0})
    rows = {r["agent"]: r for r in out["rows"]}
    assert rows["opus"]["beta_to_btc"] == pytest.approx(2.0, abs=0.01)
    assert rows["opus"]["correlation_to_btc"] == pytest.approx(1.0, abs=0.01)
    assert rows["flat"]["beta_to_btc"] == 0.0 and rows["flat"]["correlation_to_btc"] is None
    assert _cell(out, "flat", "Do nothing")["correlation"] is None


def test_an_arena_without_claude_agents_or_rule_bots_says_so():
    btc = _walk(14, 10)
    _arena({"ema": ("rule:ema-trend", btc, 0)}, btc, 10)
    out = stats.head_to_head("war")
    assert out["rows"] == [] and "No Claude agents" in out["note"]
    store._initialised.clear()


def test_without_rule_bots_the_benchmarks_remain():
    btc = _walk(15, 10)
    _arena({"opus": ("claude-opus-5-6", btc, 0)}, btc, 10)
    out = stats.head_to_head("war", trade_counts={"opus": 0})
    assert [c["name"] for c in out["columns"]] == ["BTC buy & hold", "Do nothing"]
    assert "No rule bots" in out["note"]


def test_an_unknown_arena_is_an_error():
    assert stats.head_to_head("nope")["error"]["code"] == "RECORD_NOT_FOUND"
    service.create_arena("war")
    assert stats.head_to_head("other")["error"]["code"] == "RECORD_NOT_FOUND"


def test_the_tool_answers_through_the_server():
    from tradingview_mcp import sdk, server

    btc = _walk(16, 20)
    _arena({"opus": ("claude-opus-5-6", btc, 0), "ema": ("rule:ema-trend", btc, 0)}, btc, 20)
    tool = next(t for t in server.mcp._tool_manager.list_tools()
                if t.name == "arena_head_to_head")
    assert sdk.field(tool.annotations, "readOnlyHint") is True
    out = json.loads(sdk.result_text(asyncio.run(
        server.mcp.call_tool("arena_head_to_head", {"arena": "war"}))))
    assert out["rows"][0]["agent"] == "opus" and out["as_of"] and out["display_hint"]


# ── The pieces ────────────────────────────────────────────────────────────────

def test_after_cost_takes_off_every_run_started_by_each_hour():
    series = [{"hour_ms": 0, "at_ms": 100, "equity": 1000.0},
              {"hour_ms": H, "at_ms": H + 100, "equity": 1010.0}]
    runs = [{"started_ms": 50, "cost_usd": 1.5}, {"started_ms": H + 50, "cost_usd": 2.0},
            {"started_ms": H + 500, "cost_usd": 9.0}, {"started_ms": 60, "cost_usd": None}]
    out = stats.after_cost(series, runs)
    assert [r["equity"] for r in out] == [998.5, 1006.5]
    assert [r["ai_cost"] for r in out] == [1.5, 3.5]
    assert [r["equity_before_cost"] for r in out] == [1000.0, 1010.0]


def test_the_quick_bootstrap_reads_the_obvious_cases_and_is_cached():
    assert stats.block_bootstrap_beats([0.001] * 100) == 1.0
    assert stats.block_bootstrap_beats([-0.001] * 100) == 0.0
    assert stats.block_bootstrap_beats([0.0] * 100) == 0.0, "flat is not above zero"
    assert stats.block_bootstrap_beats([0.5]) is None
    noisy = [math.sin(i) * 0.01 for i in range(200)]
    first = stats.block_bootstrap_beats(noisy)
    assert 0 < first < 1 and stats.block_bootstrap_beats(noisy) == first
    assert stats.block_bootstrap_beats([0.0001] * 8_760) == 1.0, "a year of hours"


def test_r_multiple_needs_a_first_stop():
    long = {"entry_price": 100.0, "initial_stop": 95.0, "quantity": 10.0, "realised_pnl": 40.0}
    assert stats.r_multiple(long) == pytest.approx(0.8)
    short = {**long, "initial_stop": 104.0, "realised_pnl": -44.0}
    assert stats.r_multiple(short) == pytest.approx(-1.1)
    assert stats.r_multiple({**long, "initial_stop": None}) is None
    assert stats.r_multiple({**long, "initial_stop": 100.0}) is None, "no risk, no R"
    assert stats.r_multiple({**long, "realised_pnl": None}) is None, "still open"
    assert stats.pct_of_notional({"notional": 1000.0, "realised_pnl": -25.0}) == -2.5


def test_r_stats_and_the_losing_streak():
    out = stats.r_stats([2.0, -1.0, -1.0, 0.5])
    assert out == {"trades_in_r": 4, "expectancy_r": 0.12, "avg_win_r": 1.25,
                   "avg_loss_r": -1.0, "best_r": 2.0, "worst_r": -1.0}
    assert stats.r_stats([])["expectancy_r"] is None
    assert stats.losing_streak([5, -1, 0, -2, 3, -1]) == 3
    assert stats.losing_streak([]) == 0


def test_the_histogram_centres_bins_and_keeps_outliers_in_the_end_bins():
    bins = stats.histogram([-1.05, -0.98, 0.1, 2.4, 9.0, -7.0], 0.5, -3, 5)
    by_at = {b["at"]: b for b in bins}
    assert by_at[-1.0]["count"] == 2, "a stop-out lands in the -1 bin, fees and all"
    assert by_at[0.0]["count"] == 1 and by_at[0.0]["wins"] == 1
    assert by_at[2.5]["count"] == 1
    assert bins[0]["at"] == -3.0 and bins[0]["or_less"] and bins[0]["count"] == 1
    assert bins[-1]["at"] == 5.0 and bins[-1]["or_more"] and bins[-1]["count"] == 1
    assert len(bins) == 17 and sum(b["count"] for b in bins) == 6
    assert stats.histogram([], 0.5) == []
    assert stats.histogram([7.0, 8.0], 0.5, -3, 5) == [
        {"at": 5.0, "count": 2, "wins": 2, "or_more": True}], "all past the top"


def test_the_step_suits_the_spread():
    assert stats.nice_step([-2.0, -1.0, 0.5, 1.0, 3.0]) == 0.5
    assert stats.nice_step([-40.0, 60.0]) == 10.0
    assert stats.nice_step([]) == 1.0


def test_a_rounded_beta_is_never_negative_zero():
    assert str(stats._r2(-0.0001)) == "0.0" and stats._r2(None) is None
    assert stats._r2(-0.126) == -0.13

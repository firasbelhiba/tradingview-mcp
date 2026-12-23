"""Arena core: fair windows, ranking after AI cost, status, pause, cost. Offline.

What matters:
  * an agent added to a running arena is compared with BTC from when it
    joined, not from the arena's start, and adding it late needs force;
  * the rank, the skill-or-luck read and the closing winner are after AI
    cost, and a Claude agent that neither ran nor traded has no rank;
  * every row says what the agent is doing (idle, paused, failing...), and
    only the owner reads a failing run's error;
  * the owner can pause and resume, reversibly, through the agreed settings;
  * the owner hears what a Claude agent will cost before it runs;
  * the recorder leaves a heartbeat, and a late one is called stale.
"""
import contextvars
import json
import random

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, recorder, runner, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as wallet_store
from tradingview_mcp.core.services import paper_trading_service as svc

PRICE = {"value": 100.0}
HOUR = 3_600_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_TELEGRAM_TOKEN",
                "TRADINGVIEW_MCP_AGENTS", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "TRADINGVIEW_MCP_PUBLIC_URL", "TRADINGVIEW_MCP_AGENT_DAILY_USD",
                "TRADINGVIEW_MCP_AGENT_DAILY_RUNS", "TRADINGVIEW_MCP_BUILD_SHA",
                "TRADINGVIEW_MCP_ARENA_TICK_MINUTES"):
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
    service._EDGE_CACHE.clear()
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
    return store.get_arena(name)


def _agent(arena="war", name="bot", **kw):
    out = service.add_agent(arena, name, kw.pop("strategy", "trend on BTC"), **kw)
    assert "agent" in out, out
    return store.agent_by_name(store.get_arena(arena)["id"], name)


def _ran(agent, cost=0.0, error=None, at_ms=None):
    run = store.start_run(agent["id"], agent.get("model"))
    fields = {"cost_usd": cost, "error": error}
    if at_ms is not None:
        fields.update(started_ms=at_ms, finished_ms=at_ms + 60_000)
    store.finish_run(run, **fields)


def _runner(monkeypatch, on=True, exhausted=False):
    monkeypatch.setattr(runner, "enabled", lambda: (on, "on" if on else "switched off"))
    real = runner.budget
    monkeypatch.setattr(runner, "budget",
                        lambda now_ms=None: {**real(now_ms), "exhausted": exhausted})


def _row(board, name):
    return next(r for r in board["leaderboard"] if r["agent"] == name)


def _started_hours_ago(arena, hours, *agents):
    """Move an arena's start (and the given agents' entry) into the past."""
    then = store.now_ms() - int(hours * HOUR)
    store.update_arena(arena["id"], starts_ms=then)
    for a in agents:
        store.update_agent(a["id"], created_ms=then)
    return then


# ── A late joiner races its own window ────────────────────────────────────────

def test_adding_to_an_arena_running_for_hours_needs_force():
    arena = _arena()
    _started_hours_ago(arena, 5)
    out = service.add_agent("war", "late", "trend")
    assert out["error"]["needs_force"] is True
    assert out["error"]["started_hours_ago"] == pytest.approx(5.0, abs=0.1)
    assert "force=true" in out["error"]["message"]
    assert store.agent_by_name(arena["id"], "late") is None, "nothing was made"
    added = service.add_agent("war", "late", "trend", force=True)
    assert added["joined_late_hours"] == pytest.approx(5.0, abs=0.1)
    assert "measured from now" in added["late_note"]


def test_agents_added_just_after_the_start_need_no_force():
    _arena()
    out = service.add_agent("war", "quick", "trend")
    assert "agent" in out and "joined_late_hours" not in out


def test_a_late_joiner_is_compared_with_btc_from_when_it_joined():
    arena = _arena(starting_balance=10_000)
    early = _agent(name="early")
    then = _started_hours_ago(arena, 10, early)
    store.record_equity(arena["id"], 0, then, 10_000, price=100)
    store.update_arena(arena["id"], benchmark_start=100.0)
    PRICE["value"] = 110.0  # BTC is up 10% before the late agent arrives
    late = service.add_agent("war", "late", "trend", force=True)
    assert "agent" in late, late
    late_agent = store.agent_by_name(arena["id"], "late")
    assert float(store.get_setting(f"join-price-{late_agent['id']}")) == 110.0
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 11_000, price=110)
    for a in (early, late_agent):  # both flat on their own money
        store.record_equity(arena["id"], a["id"], now, 10_000)
        _ran(a)
    board = service.standings("war")
    e, l = _row(board, "early"), _row(board, "late")
    assert e["vs_buy_and_hold_pct"] == -10.0 and e["benchmark_return_pct"] == 10.0
    assert l["vs_buy_and_hold_pct"] == 0.0, "BTC did not move after it joined"
    assert l["benchmark_return_pct"] == 0.0
    assert l["joined_late_hours"] == pytest.approx(10.0, abs=0.1)
    assert e["joined_late_hours"] == 0


def test_without_a_kept_price_the_last_recorded_hour_before_the_join_is_used():
    arena = _arena(starting_balance=10_000)
    then = _started_hours_ago(arena, 10)
    store.update_arena(arena["id"], benchmark_start=100.0)
    store.record_equity(arena["id"], 0, then, 10_000, price=100)
    store.record_equity(arena["id"], 0, then + 5 * HOUR, 10_500, price=105)
    late = service.add_agent("war", "late", "trend", force=True)
    agent = store.agent_by_name(arena["id"], "late")
    store.set_setting(f"join-price-{agent['id']}", "")  # as if the price failed
    store.record_equity(arena["id"], 0, store.now_ms(), 11_550, price=115.5)
    store.record_equity(arena["id"], agent["id"], store.now_ms(), 10_000)
    row = _row(service.standings("war"), "late")
    assert "agent" in late
    assert row["benchmark_return_pct"] == 10.0  # 10,500 -> 11,550
    assert row["vs_buy_and_hold_pct"] == -10.0


def test_a_forced_late_join_keeps_the_price_before_the_recorder_has_a_start():
    # The feed was down since the start: no start price yet when it joins.
    arena = _arena(starting_balance=10_000)
    _started_hours_ago(arena, 6)
    assert store.get_arena("war")["benchmark_start"] is None
    PRICE["value"] = 150.0
    assert "agent" in service.add_agent("war", "late", "trend", force=True)
    late = store.agent_by_name(arena["id"], "late")
    assert float(store.get_setting(f"join-price-{late['id']}")) == 150.0
    # The recorder later takes the start price from the bar at the start.
    store.update_arena(arena["id"], benchmark_start=100.0)
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 15_000, price=150)
    store.record_equity(arena["id"], late["id"], now, 10_000)
    row = _row(service.standings("war"), "late")
    assert row["benchmark_return_pct"] == 0.0, "BTC did not move after it joined"
    assert row["vs_buy_and_hold_pct"] == 0.0


def test_with_no_price_at_the_join_and_nothing_before_it_the_first_hour_after_is_used(monkeypatch):
    arena = _arena(starting_balance=10_000)
    _started_hours_ago(arena, 6)
    monkeypatch.setattr(recorder, "_benchmark_price", lambda symbol: None)  # feed down
    assert "agent" in service.add_agent("war", "late", "trend", force=True)
    late = store.agent_by_name(arena["id"], "late")
    assert store.get_setting(f"join-price-{late['id']}") is None
    # The feed comes back: start price from the bar at the start, BTC now 150.
    store.update_arena(arena["id"], benchmark_start=100.0)
    store.record_equity(arena["id"], 0, store.now_ms() + 60_000, 15_000, price=150)
    store.record_equity(arena["id"], late["id"], store.now_ms() + 60_000, 10_000)
    row = _row(service.standings("war"), "late")
    assert row["benchmark_return_pct"] == 0.0, "not BTC's whole move since the start"


def test_the_benchmark_starts_at_the_price_when_the_arena_started(monkeypatch):
    arena = _arena(starting_balance=10_000)
    starts = arena["starts_ms"]
    bar = {"open_ms": starts - 30_000, "open": 95.0, "close": 96.0}
    monkeypatch.setattr(svc.px, "bars_since",
                        lambda s, since, m, now_ms=None: ([bar], "1m"))
    PRICE["value"] = 100.0
    recorder.record_arena(arena, starts + 5 * 60_000)  # first tick 5 min late
    assert store.get_arena("war")["benchmark_start"] == 95.0
    bench = store.equity_series(arena["id"], 0)
    assert bench[-1]["equity"] == pytest.approx(10_000 * 100 / 95)


def test_a_prompt_first_tick_takes_the_live_price(monkeypatch):
    arena = _arena()
    called = []
    monkeypatch.setattr(svc.px, "bars_since",
                        lambda *a, **k: called.append(1) or ([], "1m"))
    recorder.record_arena(arena, arena["starts_ms"] + 20_000)
    assert store.get_arena("war")["benchmark_start"] == 100.0 and not called


# ── Ranked after AI cost ──────────────────────────────────────────────────────

def test_the_rank_is_after_ai_cost_and_a_claude_agent_that_never_ran_has_none(monkeypatch):
    _runner(monkeypatch, on=False)
    arena = _arena(starting_balance=10_000)
    pricey, cheap, idle = (_agent(name=n) for n in ("pricey", "cheap", "idle"))
    free = _agent(name="free", model="rule:ema-trend", strategy=None)
    now = store.now_ms()
    store.record_equity(arena["id"], pricey["id"], now, 10_300)  # +3%, $500 of AI
    store.record_equity(arena["id"], cheap["id"], now, 10_100)   # +1%, free run
    store.record_equity(arena["id"], idle["id"], now, 10_000)
    store.record_equity(arena["id"], free["id"], now, 10_050)    # never ran: still ranked
    _ran(pricey, cost=500.0)
    _ran(cheap, cost=0.0)
    board = service.standings("war")
    order = [(r["agent"], r["rank"]) for r in board["leaderboard"]]
    assert order == [("cheap", 1), ("free", 2), ("pricey", 3), ("idle", None)]
    assert _row(board, "pricey")["return_after_ai_cost_pct"] == -2.0
    assert _row(board, "idle")["status"] == "idle: runner off"
    assert "after AI cost" in board["ranking"]


def test_a_claude_agent_driven_by_hand_that_trades_is_ranked_and_running(monkeypatch):
    # The runner is off, so add_agent says to drive the agent through its
    # link. Doing that gives no runner runs, but it is in the race.
    _runner(monkeypatch, on=False)
    arena = _arena(starting_balance=10_000)
    hand = _agent(name="hand")
    _agent(name="idle", model="rule:ema-trend", strategy=None)
    opened = as_space(hand["space"], svc.open_trade, "BTCUSDT", "long", 3000.0,
                      market="futures", leverage=1.0, stop_loss=95.0)
    assert "error" not in opened, opened
    PRICE["value"] = 120.0
    closed = as_space(hand["space"], svc.close_trade, opened["opened"]["position_id"])
    assert "error" not in closed, closed
    recorder.record_arena(store.get_arena("war"))
    board = service.standings("war")
    h, i = _row(board, "hand"), _row(board, "idle")
    assert h["trades"] == 1 and h["return_pct"] > 5 and h["runs"] == 0
    assert h["rank"] == 1 and i["rank"] == 2
    assert h["status"] == "running", "driven through its link, not idle"
    assert board["leaderboard"][0]["agent"] == "hand"
    mine = as_space(hand["space"], service.my_standing)["your_standing"]
    assert mine["rank"] == 1
    text = service.final_report(store.get_arena("war"))
    assert "1. hand" in text and "– hand" not in text


def test_a_hand_driven_agent_with_an_open_position_counts_as_active(monkeypatch):
    _runner(monkeypatch, on=True, exhausted=True)  # the budget plays no part
    arena = _arena(starting_balance=10_000)
    hand = _agent(name="hand")
    still = _agent(name="still")
    now = store.now_ms()
    store.record_equity(arena["id"], hand["id"], now, 10_000, open_count=1)
    store.record_equity(arena["id"], still["id"], now, 10_000)
    board = service.standings("war")
    assert _row(board, "hand")["status"] == "running" and _row(board, "hand")["rank"] == 1
    assert _row(board, "still")["status"] == "idle: budget spent"
    assert _row(board, "still")["rank"] is None


def _noisy_bench(hours, seed=1):
    rng = random.Random(seed)
    vals = [10_000.0]
    for _ in range(hours - 1):
        vals.append(vals[-1] * (1 + rng.gauss(0, 0.004)))
    return vals


def test_the_skill_read_is_given_before_and_after_ai_cost(monkeypatch):
    _runner(monkeypatch, on=True)
    arena = _arena(starting_balance=10_000)
    agent = _agent()
    base = store.now_ms() - 120 * HOUR
    base -= base % HOUR
    bench = _noisy_bench(120)
    for h in range(120):
        at = base + h * HOUR + 60_000
        store.record_equity(arena["id"], 0, at, bench[h], price=100)
        store.record_equity(arena["id"], agent["id"], at, bench[h] * 1.001 ** h)
        _ran(agent, cost=20.0, at_ms=base + h * HOUR)  # 0.2% an hour of AI
    row = _row(service.standings("war"), "bot")
    assert row["edge"]["read"].startswith("ahead of holding BTC")
    assert row["edge_after_ai_cost"]["read"].startswith("behind holding BTC")
    assert row["edge"]["p_beats_buy_and_hold"] is None, "withheld under 10 trades"


def test_the_after_cost_series_subtracts_each_run_by_its_hour():
    series = [{"hour_ms": h * HOUR, "at_ms": h * HOUR + 1000, "equity": 100.0}
              for h in range(3)]
    runs = [{"started_ms": HOUR + 10, "cost_usd": 2.0},
            {"started_ms": 10, "cost_usd": 1.0},
            {"started_ms": 9 * HOUR, "cost_usd": 50.0}]  # after the last hour
    out = service._after_cost_series(series, runs)
    assert [r["equity"] for r in out] == [99.0, 97.0, 97.0]


def test_the_closing_report_names_the_winner_after_ai_cost(monkeypatch):
    _runner(monkeypatch, on=False)
    arena = _arena(starting_balance=10_000, title="December war")
    rich, net, never = (_agent(name=n) for n in ("rich", "net", "never"))
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 10_000, price=100)
    store.record_equity(arena["id"], rich["id"], now, 10_400)
    store.record_equity(arena["id"], net["id"], now, 10_200)
    _ran(rich, cost=300.0)  # +4% before AI, +1% after
    _ran(net, cost=0.0)     # +2% either way
    text = service.final_report(store.get_arena("war"))
    assert "1. net" in text and "2. rich" in text
    assert "– never" in text, "an agent that never ran is listed without a rank"
    assert "Winner after AI cost: net," in text
    assert "2 of 2 ranked agents beat holding BTC after AI cost." in text
    assert "1 Claude agent never ran or traded and is not ranked." in text


def test_the_closing_report_does_not_count_idle_agents_as_beating_btc(monkeypatch):
    # BTC falls 10%: two Claude agents that never ran sit at 0%, which is
    # not beating BTC, it is sitting out.
    _runner(monkeypatch, on=False)
    arena = _arena(starting_balance=10_000)
    a, b = _agent(name="cl1"), _agent(name="cl2")
    free = _agent(name="free", model="rule:rsi-dip", strategy=None)
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 9_000, price=90)
    for agent in (a, b):
        store.record_equity(arena["id"], agent["id"], now, 10_000)
    store.record_equity(arena["id"], free["id"], now, 9_500)
    text = service.final_report(store.get_arena("war"))
    assert "1 of 1 ranked agents beat holding BTC after AI cost." in text
    assert "3 of 3" not in text
    assert "2 Claude agents never ran or traded and are not ranked." in text


def test_the_closing_report_with_nobody_ranked_compares_nobody(monkeypatch):
    _runner(monkeypatch, on=False)
    arena = _arena(starting_balance=10_000)
    bot = _agent()
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 9_000, price=90)
    store.record_equity(arena["id"], bot["id"], now, 10_000)
    text = service.final_report(store.get_arena("war"))
    assert "No agent ran or traded, so none is compared with BTC." in text
    assert "beat holding BTC" not in text


# ── What each agent is doing ──────────────────────────────────────────────────

def test_each_row_says_what_the_agent_is_doing(monkeypatch):
    arena = _arena()
    names = ("fresh", "busy", "broken", "gone", "free")
    agents = {n: _agent(name=n, **({"model": "rule:rsi-dip", "strategy": None}
                                   if n == "free" else {})) for n in names}
    _ran(agents["busy"])
    _ran(agents["broken"], error="APIStatusError: overloaded\nretry later")
    service.retire_agent("war", "gone")

    def status():
        return {r["agent"]: r["status"] for r in service.standings("war")["leaderboard"]}

    _runner(monkeypatch, on=True)
    s = status()
    assert s["fresh"] == "never run" and s["busy"] == "running"
    assert s["broken"] == "failing: APIStatusError: overloaded retry later"
    assert s["gone"] == "retired" and s["free"] == "never run"

    _runner(monkeypatch, on=False)
    assert status()["busy"] == "idle: runner off"
    assert status()["free"] == "never run", "rule bots need no runner switch"

    _runner(monkeypatch, on=True, exhausted=True)
    assert status()["busy"] == "idle: budget spent"

    _runner(monkeypatch, on=True)
    service.pause("all")
    s = status()
    assert s["busy"] == "paused" and s["free"] == "never run", "rule bots keep running"
    service.resume("all")
    service.pause("war")
    assert status()["free"] == "paused", "an arena pause stops rule bots too"
    service.resume("war")
    assert status()["busy"] == "running"

    service.stop_arena("war")
    assert status()["busy"] == "idle: arena over"


def test_only_the_owner_reads_a_failing_runs_error(monkeypatch):
    # standings has no owner check: a friend's link and every rival agent
    # read it, and a run's error can name an auth or billing problem.
    _runner(monkeypatch, on=True)
    _arena()
    broken = _agent(name="broken")
    rival = _agent(name="rival")
    _ran(broken, error="AuthenticationError: Error code: 401 - invalid x-api-key")
    spaces.add("friend")

    def status_seen_by(space):
        board = as_space(space, service.standings, "war")
        return _row(board, "broken")["status"]

    assert status_seen_by(None).startswith("failing: AuthenticationError")
    assert status_seen_by("friend") == "failing"
    assert status_seen_by(rival["space"]) == "failing"
    mine = as_space(broken["space"], service.my_standing)["your_standing"]
    assert mine["status"] == "failing" and "401" not in json.dumps(mine)
    assert service.agent_detail("war", "broken")["status"].startswith("failing: Auth")


def test_a_run_that_never_finished_reads_as_failing(monkeypatch):
    _runner(monkeypatch, on=True)
    _arena()
    agent = _agent()
    run = store.start_run(agent["id"], "m")
    store.finish_run(run, finished_ms=None, started_ms=store.now_ms() - 2 * HOUR)
    assert service.standings("war")["leaderboard"][0]["status"] == \
        "failing: last run never finished"


# ── Pause and resume ──────────────────────────────────────────────────────────

def test_pause_and_resume_write_the_agreed_settings():
    arena = _arena()
    _agent()
    out = service.pause("war")
    assert out["paused"] == "war" and out["agents"] == ["bot"]
    assert store.get_setting(f"paused-arena-{arena['id']}") == "1"
    assert service.arena_paused(arena["id"]) is True
    assert service.describe_arena(store.get_arena("war"))["paused"] is True
    assert service.resume("war")["resumed"] == "war"
    assert store.get_setting(f"paused-arena-{arena['id']}") == ""
    assert service.arena_paused(arena["id"]) is False

    assert "every Claude agent" in service.pause("all")["paused"]
    assert store.get_setting("paused-all") == "1" and service.paused_all()
    assert service.list_arenas()["agent_runner"]["claude_agents_paused"] is True
    assert "still_paused" in service.resume("war")
    service.resume("ALL")
    assert store.get_setting("paused-all") == "" and not service.paused_all()


def test_only_the_owner_pauses_and_a_bad_name_is_refused():
    _arena()
    spaces.add("friend")
    assert as_space("friend", service.pause, "war")["error"]["code"] == "INVALID_PARAMETER"
    assert as_space("friend", service.resume, "all")["error"]["code"] == "INVALID_PARAMETER"
    assert service.pause("nope")["error"]["code"] == "RECORD_NOT_FOUND"
    assert "kept for arena_pause" in service.create_arena("all")["error"]["message"]


def test_an_agent_added_to_a_paused_arena_is_told_it_will_not_run(monkeypatch):
    _runner(monkeypatch, on=True)
    _arena()
    service.pause("war")
    out = service.add_agent("war", "free", None, model="rule:breakout")
    assert out["will_not_run"]["to_turn_on"] == "arena_resume with arena='war'"


# ── The total drawdown rule ───────────────────────────────────────────────────

def test_new_arenas_carry_a_25_percent_total_drawdown_rule():
    created = service.create_arena("war")["created"]
    assert created["rules"]["max_total_drawdown_pct"] == 25.0
    assert store.get_arena("war")["rules"]["max_total_drawdown_pct"] == 25.0
    custom = service.create_arena("tight", rules={"max_total_drawdown_pct": 10})
    assert custom["created"]["rules"]["max_total_drawdown_pct"] == 10.0
    off = service.create_arena("loose", rules={"max_total_drawdown_pct": 0})
    assert off["created"]["rules"]["max_total_drawdown_pct"] is None
    assert "error" in service.create_arena("bad", rules={"max_total_drawdown_pct": 150})


@pytest.mark.parametrize("value", [0.5, 0.01, -1, 100.5, True, False, "lots",
                                   float("nan")])
def test_the_drawdown_rule_is_1_to_100_or_0_and_never_a_yes_no(value):
    out = service.create_arena("bad", rules={"max_total_drawdown_pct": value})
    assert out["error"]["code"] == "INVALID_PARAMETER", out
    assert "1 to 100, or 0 to turn it off" in out["error"]["message"]
    assert store.get_arena("bad") is None


@pytest.mark.parametrize("value, stored", [(1, 1.0), (100, 100.0), ("12.5", 12.5),
                                           (0, None), (None, None)])
def test_the_drawdown_rule_bounds_are_inclusive(value, stored):
    out = service.create_arena("ok", rules={"max_total_drawdown_pct": value})
    assert out["created"]["rules"]["max_total_drawdown_pct"] == stored


def test_an_old_arena_without_the_rule_shows_it_off():
    arena = _arena()
    rules = dict(arena["rules"])
    rules.pop("max_total_drawdown_pct")
    store.update_arena(arena["id"], rules=rules)
    shown = service.describe_arena(store.get_arena("war"))["rules"]
    assert shown["max_total_drawdown_pct"] is None
    assert shown["max_risk_pct"] == 2.0


# ── Links the owner can click ─────────────────────────────────────────────────

def test_a_public_address_turns_paths_into_links(monkeypatch):
    out = service.create_arena("war")
    assert "dashboard_url" not in out and "TRADINGVIEW_MCP_PUBLIC_URL" in out["dashboard_note"]
    monkeypatch.setenv("TRADINGVIEW_MCP_PUBLIC_URL", "https://mcp.example.com/base/mcp/")
    link = service.dashboard_link()
    assert link["dashboard_url"] == f"https://mcp.example.com/base/arena/{store.dashboard_key()}"
    assert link["dashboard_path"] == f"/arena/{store.dashboard_key()}"
    added = service.add_agent("war", "bot", "trend")
    assert added["agent_link"] == "https://mcp.example.com/base" + added["link_suffix"]
    monkeypatch.setenv("TRADINGVIEW_MCP_PUBLIC_URL", "mcp.example.com")
    assert service.public_url() == "https://mcp.example.com"


# ── Before a Claude agent runs: will it, and what will it cost? ───────────────

def test_a_claude_agent_added_while_the_runner_is_off_says_it_will_not_run():
    _arena()
    out = service.add_agent("war", "bot", "trend")
    assert "TRADINGVIEW_MCP_AGENTS" in out["will_not_run"]["reason"]
    assert "ANTHROPIC_API_KEY" in out["will_not_run"]["to_turn_on"]
    assert "rule bots" in out["will_not_run"]["meanwhile"].lower()
    rule = service.add_agent("war", "free", None, model="rule:ema-trend")
    assert "will_not_run" not in rule and "cost_estimate" not in rule


def test_paused_claude_agents_are_said_to_be_paused(monkeypatch):
    _runner(monkeypatch, on=True)
    _arena()
    service.pause("all")
    out = service.add_agent("war", "bot", "trend")
    assert out["will_not_run"]["to_turn_on"] == "arena_resume with arena='all'"


def test_the_cost_preview_is_an_estimate_against_the_daily_cap(monkeypatch):
    from tradingview_mcp.core.arena import pricing

    _arena()
    out = service.add_agent("war", "bot", "trend", model="claude-opus-5-6",
                            every_minutes=60)
    est = out["cost_estimate"]
    per_run = pricing.cost_usd("claude-opus-5-6", **service._ASSUMED_RUN_TOKENS)
    assert est["usd_per_run"] == round(per_run, 3)
    assert est["runs_per_day"] == 24.0
    assert est["usd_per_day"] == round(per_run * 24, 2)
    assert est["daily_cap_usd"] == 10.0 and "guess" in est["basis"]
    assert est["fits_daily_cap"] is (per_run * 24 <= 10.0)

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "1")
    out = service.add_agent("war", "second", "trend", model="claude-opus-5-6",
                            every_minutes=60)
    est = out["cost_estimate"]
    assert est["fits_daily_cap"] is False
    assert est["all_claude_agents_usd_per_day"] == pytest.approx(2 * per_run * 24, abs=0.02)
    assert "00:00 UTC" in est["warning"] and "claude-haiku-5-5" in est["warning"]


def test_the_cost_preview_uses_real_runs_once_there_are_some():
    _arena()
    agent = _agent(model="claude-sonnet-5-6")
    for cost in (0.10, 0.20, 0.30):
        _ran(agent, cost=cost)
    est = service.cost_estimate("claude-sonnet-5-6", 120)
    assert est["usd_per_run"] == pytest.approx(0.2)
    assert est["runs_per_day"] == 12.0 and "average of 3 past runs" in est["basis"]


def test_the_daily_run_cap_bounds_the_preview(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_RUNS", "10")
    assert service.cost_estimate("claude-haiku-5-5", 5)["runs_per_day"] == 10.0


# ── One agent in detail ───────────────────────────────────────────────────────

def test_the_owner_can_look_inside_one_agent(monkeypatch):
    _runner(monkeypatch, on=True)
    _arena()
    agent = _agent()
    opened = as_space(agent["space"], svc.open_trade, "BTCUSDT", "long", 1000.0,
                      market="futures", leverage=1.0, stop_loss=95.0, note="higher low")
    assert "error" not in opened, opened
    as_space(agent["space"], journal.write, "buy the retest of 100", "plan")
    as_space(agent["space"], journal.write, "BTC holds 95", "thesis", "BTC")
    _ran(agent, cost=0.4)
    _ran(agent, error="stopped: max_tokens")
    PRICE["value"] = 102.0
    out = service.agent_detail("war", "bot")
    assert out["status"] == "failing: stopped: max_tokens"
    assert out["runs_total"] == 2 and out["failed_runs_shown"] == 1
    assert out["recent_runs"][0]["error"] == "stopped: max_tokens"
    pos = out["open_positions"][0]
    assert pos["symbol"] == "BTCUSDT" and pos["reasoning"] == "higher low"
    assert pos["mark"] == 102.0 and pos["unrealised_pnl"] > 0
    assert out["journal"]["plan"]["text"] == "buy the retest of 100"
    assert out["journal"]["theses"][0]["symbol"] == "BTCUSDT"
    assert out["standing"]["agent"] == "bot" and out["recent_trades"][0]["reasoning"] == "higher low"
    json.dumps(out, allow_nan=False)


def test_agent_detail_is_owner_only_and_names_the_agents():
    _arena()
    _agent()
    spaces.add("friend")
    assert as_space("friend", service.agent_detail, "war", "bot")["error"]["code"] == \
        "INVALID_PARAMETER"
    missing = service.agent_detail("war", "ghost")
    assert "Agents: bot." in missing["error"]["message"]
    assert service.agent_detail("nope", "bot")["error"]["code"] == "RECORD_NOT_FOUND"


def test_trades_carry_the_initial_stop_and_close_note_when_the_wallet_has_them(monkeypatch):
    _arena()
    _agent()
    row = {"id": 1, "symbol": "BTCUSDT", "side": "long", "market": "futures",
           "leverage": 1.0, "notional": 1000.0, "entry_price": 100.0,
           "stop_loss": 98.0, "take_profit": None, "status": "closed",
           "opened_at": "x", "opened_ms": 1, "initial_stop": 95.0,
           "close_note": "target reached early"}
    monkeypatch.setattr(service, "_all_positions", lambda space: [row])
    t = service.trades("war")["trades"][0]
    assert t["initial_stop"] == 95.0 and t["close_note"] == "target reached early"
    monkeypatch.setattr(service, "_all_positions",
                        lambda space: [{k: v for k, v in row.items()
                                        if k not in ("initial_stop", "close_note")}])
    assert "initial_stop" not in service.trades("war")["trades"][0]


# ── Heartbeats ────────────────────────────────────────────────────────────────

def test_the_recorder_beats_on_every_pass_without_making_an_arena_file(tmp_path):
    assert recorder.tick() == {"arenas": 0}
    assert not (tmp_path / "arena").exists()
    _arena()
    recorder.tick()
    beat = int(store.get_setting("heartbeat-recorder"))
    assert abs(beat - store.now_ms()) < 60_000


def test_a_late_heartbeat_is_stale_only_while_an_arena_runs(monkeypatch):
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * HOUR)
    _arena()
    now = store.now_ms()
    store.set_setting("heartbeat-recorder", str(now - 60_000))
    store.set_setting("heartbeat-runner", str(now - 2 * HOUR))
    beats = service.heartbeat_state()
    assert beats["recorder"]["stale"] is False and beats["runner"]["stale"] is True
    block = service.standings("war")["heartbeats"]
    assert block["stale"] is True and block["runner"] is not None
    assert "agents are not being run" in block["note"]
    service.stop_arena("war")
    assert service.heartbeat_state()["runner"]["stale"] is False, "nothing to run"


def test_a_fresh_restart_is_not_called_stale(monkeypatch):
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms())
    _arena()
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 5 * HOUR))
    assert service.heartbeat_state()["recorder"]["stale"] is False


def test_a_missing_heartbeat_counts_as_stale_once_running_a_while(monkeypatch):
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * HOUR)
    _arena()
    beats = service.heartbeat_state()
    assert beats["recorder"]["stale"] is True and beats["recorder"]["at"] is None


def test_the_dashboard_draws_an_unranked_agent_without_a_number():
    # Rows without a rank carry rank null: "${r.rank}." printed "null.".
    from tradingview_mcp.core.arena import dashboard

    page = dashboard.page()
    assert "${r.rank}." not in page
    assert 'const place = r => r.rank == null ? "–" : Number(r.rank) + ".";' in page
    # The Leader card is the agent ranked first, never an unranked one.
    assert "d.leaderboard.find(r => r.rank === 1)" in page
    assert "const lead = d.leaderboard[0]" not in page


def test_the_morning_summary_lists_an_unranked_agent_without_a_rank(monkeypatch):
    from tradingview_mcp.core import daily_summary

    monkeypatch.setattr(daily_summary, "_market_line", lambda: None)
    arena = _arena(title="December war")
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 10_000)
    text = daily_summary.build(remember=False)
    assert "– bot +0.00%" in text and "None." not in text

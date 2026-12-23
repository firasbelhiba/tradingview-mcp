"""The agent runner's operations: pacing, schedule, pauses, recovery, the
run transcript, the request, wind-down, pricing per call, failure messages
and preflight. Offline: Claude is a scripted fake.
"""
import contextvars
import json
import time
from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from tradingview_mcp.core import notify, spaces
from tradingview_mcp.core.arena import journal, pricing, rulebots, runner, service, store, templates
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc

DAY = 86_400_000
MIN = 60_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_AGENTS",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "TRADINGVIEW_MCP_AGENT_DAILY_USD", "TRADINGVIEW_MCP_AGENT_EFFORT",
                "TRADINGVIEW_MCP_AGENT_MAX_TURNS", "TRADINGVIEW_MCP_AGENT_MAX_TOKENS",
                "TRADINGVIEW_MCP_AGENT_RUN_MINUTES", "TRADINGVIEW_MCP_AGENT_EXTRA_MODELS",
                "TRADINGVIEW_MCP_AGENT_DAILY_RUNS", "TRADINGVIEW_MCP_ARENA_TELEGRAM",
                "TRADINGVIEW_MCP_TELEGRAM_TOKEN", "TRADINGVIEW_MCP_TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, store, journal, notify):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    runner._last_prune["ms"] = 0
    yield
    for mod in (paper_store, store, journal, notify):
        mod._initialised.clear()


def _telegram(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "test")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "1")


def _text(t):
    return NS(type="text", text=t)


def _use(i, name, **inp):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=inp)


def _usage(inp=1000, out=100, read=0, write=0, hour=None, iterations=None):
    return NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=read,
              cache_creation_input_tokens=write,
              cache_creation=None if hour is None else NS(ephemeral_1h_input_tokens=hour,
                                                          ephemeral_5m_input_tokens=write - hour),
              iterations=iterations)


def _resp(stop, *blocks, usage=None, model=None, **extra):
    return NS(stop_reason=stop, content=list(blocks), usage=usage or _usage(),
              model=model, **extra)


class FakeClaude:
    """Plays back responses (the last one again once the others are used),
    keeps every request, and counts tokens for free."""

    def __init__(self, *responses, counted=15_000, on_call=None):
        self.responses = list(responses)
        self.requests = []
        self.counts = []
        self.counted = counted
        self.on_call = on_call
        self.beta = NS(messages=NS(create=self._create, count_tokens=self._count))

    def _create(self, **params):
        self.requests.append(params)
        if self.on_call:
            self.on_call(len(self.requests))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, BaseException):
            raise item
        return item

    def _count(self, **params):
        self.counts.append(params)
        return NS(input_tokens=self.counted)


def _http(status, rid="req_test"):
    request = httpx.Request("POST", "https://mcp.example.com/v1/messages")
    return httpx.Response(status, headers={"request-id": rid}, request=request)


def _auth_error():
    return anthropic.AuthenticationError("invalid key", response=_http(401), body=None)


def _sdk_error(status, kind, message, rid):
    """An API error built by the SDK itself from an error response, so its
    text carries the body, request id included, as a real one does."""
    from anthropic import _base_client
    http = getattr(_base_client, "httpx2", None) or _base_client.httpx
    body = {"type": "error", "error": {"type": kind, "message": message}, "request_id": rid}
    request = http.Request("POST", "https://mcp.example.com/v1/messages")
    response = http.Response(status, headers={"request-id": rid}, request=request,
                             content=json.dumps(body).encode())
    client = anthropic.Anthropic(api_key="test", base_url="https://mcp.example.com")
    return client._make_status_error_from_response(response)


def _clock(monkeypatch, at):
    clock = {"now": at}
    monkeypatch.setattr(store, "now_ms", lambda: clock["now"])
    return clock


def _arena(model=None, name="bot", every=None):
    service.create_arena("war", starting_balance=10_000)
    service.add_agent("war", name, "Trend following on BTC 4h.", model, every)
    arena = store.get_arena("war")
    return store.agent_by_name(arena["id"], name), arena


def _in(space, fn):
    def run():
        spaces.CURRENT.set(space)
        paper_store.select_wallet(None)
        return fn()
    return contextvars.Context().run(run)


def _tomorrow(hours, minutes=0):
    return (time.time_ns() // 1_000_000 // DAY + 1) * DAY + (hours * 60 + minutes) * MIN


# ── Pacing ────────────────────────────────────────────────────────────────────

def test_a_turn_over_the_pace_is_skipped_and_recorded_once(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(6, 5))
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "10")
    agent, arena = _arena()
    service.add_agent("war", "spender", "x")
    spender = store.agent_by_name(arena["id"], "spender")
    service.retire_agent("war", "spender")
    store.finish_run(store.start_run(spender["id"], "m"), cost_usd=6.0)

    fake = FakeClaude(_resp("end_turn", _text("done")))
    assert runner.tick(on=True, client=fake) == {"ran": 0, "skipped": 1}
    skipped = store.last_run(agent["id"], include_skipped=True)
    assert skipped["skipped"] == "budget pacing" and fake.requests == []
    assert "$6.00 spent by 06:05 UTC" in skipped["summary"]
    assert "estimate" in skipped["summary"], "no run measured yet: the yardstick"
    assert store.last_run(agent["id"]) is None, "a skip is not a run"

    clock["now"] += 30 * MIN  # 06:35
    assert runner.tick(on=True, client=fake) == {"ran": 0, "skipped": 0}, \
        "retried at the next hourly slot"
    clock["now"] += 31 * MIN  # 07:06
    runner.tick(on=True, client=fake)
    rows = store.list_runs(agent["id"])
    assert len(rows) == 1 and rows[0]["skip_count"] == 2, "a streak stays one row"
    assert store.run_cost(agent["id"])["runs"] == 0

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "100")
    clock["now"] += 61 * MIN
    assert runner.tick(on=True, client=fake)["ran"] == 1
    assert store.last_run(agent["id"])["summary"] == "done"


def test_the_pace_allows_the_days_share_plus_one_run(monkeypatch):
    _clock(monkeypatch, _tomorrow(12))
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "10")
    agent, arena = _arena()
    assert runner.pacing(agent) is None
    other = store.start_run(agent["id"], "claude-opus-5-6")
    store.finish_run(other, cost_usd=5.5)  # half the day, half the cap, plus...
    assert runner.pacing(agent) is None, "...room for one more run like it"
    store.finish_run(store.start_run(agent["id"], "claude-opus-5-6"), cost_usd=5.5)
    why = runner.pacing(agent)
    assert why and "measured" in why and "$5.00 by now" in why
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "off")
    assert runner.pacing(agent) is None


def test_rule_bots_are_never_paced(monkeypatch):
    _clock(monkeypatch, _tomorrow(1))
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "1")
    agent, arena = _arena()
    service.add_agent("war", "trend-rule", model="rule:ema-trend")
    bot = store.agent_by_name(arena["id"], "trend-rule")
    service.add_agent("war", "spender", "x")
    service.retire_agent("war", "spender")
    spender = store.agent_by_name(arena["id"], "spender")
    store.finish_run(store.start_run(spender["id"], "m"), cost_usd=0.9)  # over the pace
    assert runner.pacing(bot) is None and runner.pacing(agent)
    monkeypatch.setattr(rulebots, "run", lambda a, ar, ct, candles_for=None:
                        {"summary": "held", "error": None, "tool_calls": 0})
    fake = FakeClaude(_resp("end_turn", _text("done")))
    assert runner.tick(on=True, client=fake) == {"ran": 1, "skipped": 1}
    assert store.last_run(bot["id"])["summary"] == "held" and fake.requests == []


def test_typical_run_cost_is_a_labelled_estimate():
    opus = runner.typical_run_cost("claude-opus-5-6")
    assert 0.2 < opus < 0.8
    assert runner.typical_run_cost("claude-haiku-5-5") < opus / 10
    assert runner.expected_run_cost({"id": None, "model": "claude-opus-5-6"}) == (opus, "estimate")


# ── Schedule ──────────────────────────────────────────────────────────────────

def test_whole_hour_intervals_run_just_after_the_candle_close(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(5, 10))
    agent, arena = _arena(every=240)
    assert [a["name"] for a, _ in runner.due_agents()] == ["bot"]
    store.finish_run(store.start_run(agent["id"], "m"))  # ran at 05:10
    day = clock["now"] - (5 * 60 + 10) * MIN
    assert runner.due_agents(day + (8 * 60 + 1) * MIN) == [], "the 08:00 close is not in yet"
    assert len(runner.due_agents(day + (8 * 60 + 2) * MIN)) == 1, "just after it"
    assert "every 4 hours, just after each 4h candle closes" in runner.system_prompt(arena, agent)


def test_other_intervals_keep_the_gap_since_the_last_start(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(5, 10))
    agent, arena = _arena(every=45)
    store.finish_run(store.start_run(agent["id"], "m"))
    assert runner.due_agents(clock["now"] + 44 * MIN) == []
    assert len(runner.due_agents(clock["now"] + 45 * MIN)) == 1
    assert "every 45 minutes" in runner.system_prompt(arena, agent)


def test_a_skipped_agent_is_due_at_the_next_slot_with_the_last_winner(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(5, 2))
    winner, arena = _arena(name="winner", every=60)
    service.add_agent("war", "waiter", "Trend following on BTC 1h.", None, 60)
    waiter = store.agent_by_name(arena["id"], "waiter")
    store.finish_run(store.start_run(winner["id"], "m"))  # won the 05:02 slot...
    clock["now"] += 3 * MIN
    store.skip_run(waiter["id"], "m", runner._SKIP_PACING, "x")  # ...waiter passed over at 05:05
    hour = 60 * MIN
    assert runner.due_agents(clock["now"] + 30 * MIN) == []
    assert runner.due_agents(clock["now"] + hour - 4 * MIN) == [], "06:01: the close is not in"
    due = [a["name"] for a, _ in runner.due_agents(clock["now"] + hour - 3 * MIN)]
    assert due == ["waiter", "winner"], "06:02: both, the least recently run first"


def test_a_skipped_four_hour_agent_is_retried_at_the_next_hourly_slot(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(0, 2))
    agent, arena = _arena(every=240)
    store.finish_run(store.start_run(agent["id"], "m"))  # ran at 00:02
    clock["now"] += 4 * 60 * MIN + 3 * MIN  # 04:05, passed over
    store.skip_run(agent["id"], "m", runner._SKIP_PACING, "x")
    assert runner.due_agents(clock["now"] + 56 * MIN) == [], "05:01"
    assert len(runner.due_agents(clock["now"] + 57 * MIN)) == 1, "05:02, not 08:02"


def test_a_tight_budget_rotates_between_hourly_agents(monkeypatch):
    """Three hourly agents, a budget for about 1.3 runs an hour, runs that
    take 3 minutes, for half a day. A skip used to be held one hour from
    the skip, so the hold ended just after the next slot, when only the
    last winner was due: one agent took nearly every run ([11, 3, 3])."""
    start = _tomorrow(0)
    first = start + 2 * MIN
    clock = _clock(monkeypatch, first)
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "0.19")  # a fake run is $0.006
    service.create_arena("war", starting_balance=10_000)
    for name in ("aa", "bb", "cc"):
        service.add_agent("war", name, "Trend following on BTC 1h.", None, 60)
    arena = store.get_arena("war")
    ids = [store.agent_by_name(arena["id"], n)["id"] for n in ("aa", "bb", "cc")]

    def three_minutes(_n):
        clock["now"] += 3 * MIN

    fake = FakeClaude(_resp("end_turn", _text("done")), on_call=three_minutes)
    # A pass every 15 minutes from :02 (the loop passes every minute; the
    # passes in between change nothing here, and SQLite writes are slow).
    step = 15 * MIN
    while clock["now"] < start + DAY // 2:
        runner.tick(on=True, client=fake)
        clock["now"] = first + ((clock["now"] - first) // step + 1) * step
    counts = [store.run_cost(i)["runs"] for i in ids]
    assert sum(counts) >= 12, counts
    assert min(counts) * 2 >= max(counts), f"runs per agent over 12 hours: {counts}"
    assert store.total_cost_since(start) <= 0.19 / 2 + 0.006


def test_the_pause_settings_are_honoured(monkeypatch):
    _clock(monkeypatch, _tomorrow(3))
    agent, arena = _arena()
    service.add_agent("war", "trend-rule", model="rule:ema-trend")
    names = lambda: sorted(a["name"] for a, _ in runner.due_agents())  # noqa: E731
    assert names() == ["bot", "trend-rule"]
    store.set_setting("paused-all", "1")
    assert names() == ["trend-rule"], "pause-all stops Claude agents only"
    store.set_setting("paused-all", "")
    store.set_setting(f"paused-arena-{arena['id']}", "1")
    assert names() == [], "an arena's pause stops its rule bots too"
    store.set_setting(f"paused-arena-{arena['id']}", "")
    assert names() == ["bot", "trend-rule"]


def test_each_pass_writes_the_heartbeat_and_prunes_old_steps(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(3))
    agent, arena = _arena()
    store.set_setting("paused-all", "1")
    run = store.start_run(agent["id"], "m")
    store.finish_run(run)
    store.add_step(run, "model", at_ms=clock["now"] - 91 * DAY, stop_reason="end_turn")
    store.add_step(run, "model", at_ms=clock["now"] - DAY, stop_reason="end_turn")
    runner.tick(on=True, client=FakeClaude(_resp("end_turn", _text("x"))))
    assert store.get_setting("heartbeat-runner") == str(clock["now"])
    assert len(store.run_steps(run)) == 1, "kept 90 days"


def test_the_heartbeat_keeps_beating_during_a_long_run(monkeypatch):
    """One xhigh run of three 11-minute calls outlasts the 30-minute stale
    limit; the loop's heartbeat is written after each call and tool round."""
    clock = _clock(monkeypatch, _tomorrow(0, 2))
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EFFORT", "xhigh")
    agent, arena = _arena(every=60)
    monkeypatch.setattr(runner, "call_tool", lambda name, args: ("{}", False))
    ages = []

    def eleven_minutes(_n):
        clock["now"] += 11 * MIN
        ages.append((clock["now"] - int(store.get_setting("heartbeat-runner"))) // MIN)

    replies = lambda: (_resp("tool_use", _use(1, "fear_greed")),  # noqa: E731
                       _resp("tool_use", _use(2, "fear_greed")),
                       _resp("end_turn", _text("done")))
    runner.tick(on=True, client=FakeClaude(*replies(), on_call=eleven_minutes))
    assert store.last_run(agent["id"])["error"] is None
    assert ages == [11, 11, 11], "never older than one call"

    # An owner's "run now" is not the loop: it leaves the heartbeat alone.
    store.set_setting("heartbeat-runner", "1")
    runner.run_agent(agent, arena, client=FakeClaude(*replies()))
    assert store.get_setting("heartbeat-runner") == "1"


def test_runs_cut_off_by_a_restart_are_closed_and_keep_their_cost(monkeypatch):
    clock = _clock(monkeypatch, _tomorrow(3))
    agent, arena = _arena()
    old = store.start_run(agent["id"], "claude-opus-5-6")
    store.update_run(old, cost_usd=0.12, input_tokens=5000)
    clock["now"] += runner._orphan_window_ms() + MIN
    fresh = store.start_run(agent["id"], "claude-opus-5-6")
    assert runner.recover_interrupted() == 1
    rows = {r["id"]: r for r in store.list_runs(agent["id"])}
    assert rows[old]["error"].startswith("interrupted") and rows[old]["cost_usd"] == 0.12
    assert rows[old]["finished_ms"] and rows[fresh]["finished_ms"] is None
    assert runner.running_now(agent["id"]), "the fresh one still blocks"


# ── One run ───────────────────────────────────────────────────────────────────

def test_cost_so_far_is_recorded_after_each_model_call():
    agent, arena = _arena()
    seen = {}

    def peek(n):
        if n == 2:
            seen.update(store.last_run(agent["id"]))
    fake = FakeClaude(_resp("tool_use", _use(1, "fear_greed")),
                      _resp("end_turn", _text("ok")), on_call=peek)
    runner.run_agent(agent, arena, client=fake)
    assert seen["finished_ms"] is None and seen["cost_usd"] > 0
    assert seen["input_tokens"] == 1000 and seen["answered_by"] == "claude-opus-5-6"


def test_every_model_call_and_tool_call_is_a_step(monkeypatch):
    agent, arena = _arena()
    monkeypatch.setattr(runner, "call_tool", lambda n, a: ("x" * 2000, False))
    out = runner.run_agent(agent, arena, client=FakeClaude(
        _resp("tool_use", _use(1, "market_regime", symbol="BTCUSDT"), model="claude-opus-5-6"),
        _resp("end_turn", _text("Nothing fits."))))
    steps = store.run_steps(out["run_id"])
    assert [s["kind"] for s in steps] == ["model", "tool", "model"]
    first, tool, last = steps
    assert first["stop_reason"] == "tool_use" and first["model"] == "claude-opus-5-6"
    assert first["input_tokens"] == 1000 and first["cost_usd"] > 0
    assert tool["name"] == "market_regime" and tool["tool_input"] == '{"symbol": "BTCUSDT"}'
    assert tool["is_error"] is False and len(tool["result"]) == 500 and tool["seconds"] >= 0
    assert last["stop_reason"] == "end_turn" and last["text"] == "Nothing fits."


def test_a_failed_call_is_a_step_with_its_request_id():
    agent, arena = _arena()
    out = runner.run_agent(agent, arena, client=FakeClaude(
        anthropic.InternalServerError("overloaded", response=_http(500, "req_bad"), body=None)))
    step = store.run_steps(out["run_id"])[0]
    assert step["stop_reason"] == "error" and step["request_id"] == "req_bad"


def test_requests_are_streamed_when_the_client_can():
    agent, arena = _arena()
    sent = []

    class Stream:
        request_id = "req_streamed"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return _resp("end_turn", _text("ok"))

    def stream(**params):
        sent.append(params)
        return Stream()

    def create(**params):
        raise AssertionError("not streamed")
    client = NS(beta=NS(messages=NS(stream=stream, create=create)))
    out = runner.run_agent(agent, arena, client=client)
    assert out["error"] is None and len(sent) == 1
    assert store.run_steps(out["run_id"])[0]["request_id"] == "req_streamed"


def test_max_tokens_follows_effort_and_xhigh_is_mapped_where_missing(monkeypatch):
    assert [runner.max_tokens_for(e) for e in ("low", "medium", "high", "xhigh", "max")] == \
        [16_000, 32_000, 32_000, 64_000, 64_000]
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EFFORT", "xhigh")
    agent, arena = _arena("claude-sonnet-4-6")
    fake = FakeClaude(_resp("end_turn", _text("ok")))
    runner.run_agent(agent, arena, client=fake)
    req = fake.requests[0]
    assert req["output_config"] == {"effort": "high"} and req["max_tokens"] == 32_000
    assert req["thinking"] == {"type": "adaptive"} and "fallbacks" not in req


def test_the_cache_is_marked_for_an_hour_on_the_shared_prefix():
    tools = [{"name": "a", "input_schema": {}}, {"name": "b", "input_schema": {}}]
    hourly = runner.request_params("claude-opus-5-6", "sys", tools, [], every_minutes=60)
    assert hourly["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in hourly["tools"][0] and "cache_control" not in tools[-1]
    assert hourly["system"] == "sys", "an hourly agent's prompt would not outlive the cache"
    assert hourly["cache_control"] == {"type": "ephemeral"}
    fast = runner.request_params("claude-opus-5-6", "sys", tools, [], every_minutes=15)
    assert fast["system"] == [{"type": "text", "text": "sys",
                               "cache_control": {"type": "ephemeral", "ttl": "1h"}}]


def test_unsupported_models_are_refused_without_a_call(monkeypatch):
    agent, arena = _arena("claude-haiku-4-5")
    fake = FakeClaude(_resp("end_turn", _text("ok")))
    out = runner.run_agent(agent, arena, client=fake)
    assert "not one this runner works with" in out["error"] and fake.requests == []
    assert "claude-opus-5-6" in out["error"]
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EXTRA_MODELS", "claude-haiku-4-5")
    assert runner.run_agent(agent, arena, client=fake)["error"] is None


def test_the_brief_is_marked_seen_only_once_the_model_has_read_it():
    agent, arena = _arena()
    runner.run_agent(agent, arena, client=FakeClaude(
        _resp("tool_use", _use(1, "paper_trade_open", symbol="BTCUSDT", side="long",
                               notional=1000, stop_loss=95)),
        _resp("end_turn", _text("opened"))))
    _in(agent["space"], lambda: svc.close_trade(
        paper_store.list_positions(paper_store.OPEN)[0]["id"]))

    runner.run_agent(agent, arena, client=FakeClaude(RuntimeError("network down")))
    fake = FakeClaude(_resp("end_turn", _text("noted")))
    runner.run_agent(agent, arena, client=fake)
    assert "Closed since your last run:" in fake.requests[0]["messages"][0]["content"]
    again = FakeClaude(_resp("end_turn", _text("quiet")))
    runner.run_agent(agent, arena, client=again)
    assert "Closed since" not in again.requests[0]["messages"][0]["content"]


# ── Stops ─────────────────────────────────────────────────────────────────────

def test_only_tool_calls_after_a_fallback_run_and_go_back(monkeypatch):
    agent, arena = _arena()
    ran = []
    monkeypatch.setattr(runner, "call_tool", lambda n, a: (ran.append(n) or "{}", False))
    thinking = NS(type="thinking", thinking="", signature="s")
    fallback = NS(type="fallback", to="claude-opus-4-8", trigger="refusal")
    fake = FakeClaude(
        _resp("tool_use", thinking, _use(1, "paper_trade_open", symbol="BTCUSDT"),
              _text("Partial."), fallback, _use(2, "fear_greed")),
        _resp("end_turn", _text("ok")))
    runner.run_agent(agent, arena, client=fake)
    assert ran == ["fear_greed"]
    echoed = fake.requests[1]["messages"][1]["content"]
    assert [b.type for b in echoed] == ["text", "fallback", "tool_use"]


def test_a_refusal_runs_nothing_and_says_why(monkeypatch):
    agent, arena = _arena()
    ran = []
    monkeypatch.setattr(runner, "call_tool", lambda n, a: (ran.append(n) or "{}", False))
    out = runner.run_agent(agent, arena, client=FakeClaude(
        _resp("refusal", _use(1, "fear_greed"), stop_details=NS(category="cyber"))))
    assert out["error"] == "stopped: refusal (cyber)" and ran == []


def test_a_schema_failure_is_retried_once():
    agent, arena = _arena()
    fake = FakeClaude(_resp("schema_enforcement_failed", _use(1, "fear_greed")),
                      _resp("end_turn", _text("ok")))
    out = runner.run_agent(agent, arena, client=fake)
    assert out["error"] is None and len(fake.requests) == 2 and out["tool_calls"] == 0
    twice = FakeClaude(_resp("schema_enforcement_failed"))
    assert runner.run_agent(agent, arena, client=twice)["error"] == \
        "stopped: schema_enforcement_failed"


# ── Wind-down ─────────────────────────────────────────────────────────────────

def test_the_last_turn_is_for_the_journal_not_new_trades(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_MAX_TURNS", "2")
    agent, arena = _arena()
    fake = FakeClaude(
        _resp("tool_use", _use(1, "fear_greed")),
        _resp("tool_use", _use(2, "paper_trade_open", symbol="BTCUSDT", side="long",
                               notional=1000, stop_loss=95),
              _use(3, "journal_write", text="Out of turns; plan unchanged.", kind="plan")))
    out = runner.run_agent(agent, arena, client=fake)
    assert out["error"] == "stopped: 2 model calls without finishing"
    messages = fake.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "system",
                                             "assistant", "user"]
    assert messages[3]["content"].startswith("This app received the following")
    assert "limit of 2 model calls" in messages[3]["content"]
    refused, wrote = messages[5]["content"]
    assert refused["is_error"] and "no new trades" in refused["content"]
    assert _in(agent["space"], lambda: paper_store.list_positions(paper_store.OPEN)) == []
    assert _in(agent["space"], journal.read)["count"] == 1


def test_models_without_system_messages_get_the_note_in_the_turn(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_MAX_TURNS", "2")
    agent, arena = _arena("claude-sonnet-4-6")
    fake = FakeClaude(_resp("tool_use", _use(1, "fear_greed")),
                      _resp("end_turn", _text("Journal written.")))
    monkeypatch.setattr(runner, "call_tool", lambda n, a: ("{}", False))
    out = runner.run_agent(agent, arena, client=fake)
    messages = fake.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[2]["content"][0]["type"] == "tool_result"
    assert "last turn" in messages[2]["content"][-1]["text"]
    assert out["error"] is None and "[Wrapped up early" in out["summary"]


def test_the_token_budget_and_the_clock_also_wind_a_run_down(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_MAX_TOKENS", "20000")
    monkeypatch.setattr(runner, "call_tool", lambda n, a: ("{}", False))
    agent, arena = _arena()
    fake = FakeClaude(_resp("tool_use", _use(1, "fear_greed"), usage=_usage(17_000, 100)),
                      _resp("end_turn", _text("done")))
    out = runner.run_agent(agent, arena, client=fake)
    assert "budget of 20,000 tokens" in fake.requests[1]["messages"][3]["content"]
    assert out["error"] is None

    monkeypatch.delenv("TRADINGVIEW_MCP_AGENT_MAX_TOKENS")
    clock = {"t": 0.0}
    monkeypatch.setattr(runner, "time", NS(monotonic=lambda: clock["t"], gmtime=time.gmtime,
                                           strftime=time.strftime, sleep=time.sleep))

    def later(n):
        clock["t"] += 800  # 80% of the 15-minute limit is 720 seconds
    fake = FakeClaude(_resp("tool_use", _use(1, "fear_greed")),
                      _resp("tool_use", _use(2, "fear_greed")), on_call=later)
    out = runner.run_agent(agent, arena, client=fake)
    assert "time limit of 15 minutes" in fake.requests[1]["messages"][3]["content"]
    assert out["error"] == "stopped: run time limit of 15 minutes reached"
    assert len(fake.requests) == 2


# ── Pricing per call ──────────────────────────────────────────────────────────

def test_a_call_is_priced_at_the_model_that_answered():
    agent, arena = _arena()
    out = runner.run_agent(agent, arena, client=FakeClaude(
        _resp("end_turn", _text("ok"), usage=_usage(1000, 100), model="claude-opus-4-8")))
    assert out["estimated_cost_usd"] == pytest.approx((1000 * 5 + 100 * 25) / 1e6)
    assert out["answered_by"] == ["claude-opus-4-8"]


def test_a_fallback_is_priced_per_attempt():
    agent, arena = _arena()
    iterations = [
        NS(type="message", model="claude-opus-5-6", input_tokens=1000, output_tokens=100,
           cache_read_input_tokens=0, cache_creation_input_tokens=0, cache_creation=None),
        NS(type="fallback_message", model="claude-opus-4-8", input_tokens=1000,
           output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0,
           cache_creation=None),
    ]
    out = runner.run_agent(agent, arena, client=FakeClaude(_resp(
        "end_turn", _text("ok"), usage=_usage(1000, 200, iterations=iterations),
        model="claude-opus-4-8")))
    expected = (1000 * 4 + 100 * 20) / 1e6 + (1000 * 5 + 200 * 25) / 1e6
    assert out["estimated_cost_usd"] == pytest.approx(expected)
    assert out["input_tokens"] == 2000 and out["output_tokens"] == 300
    assert store.last_run(agent["id"])["answered_by"] == "claude-opus-5-6,claude-opus-4-8"


def test_hour_long_cache_writes_cost_double():
    agent, arena = _arena()
    out = runner.run_agent(agent, arena, client=FakeClaude(_resp(
        "end_turn", _text("ok"), usage=_usage(0, 0, write=10_000, hour=6_000))))
    assert out["estimated_cost_usd"] == pytest.approx((6_000 * 4 * 2 + 4_000 * 4 * 1.25) / 1e6)
    assert pricing.cost_usd("claude-opus-5-6", 0, 0, 0, 0, 10_000) == pytest.approx(0.08)


def test_haiku_costs_more_past_100k_prompt_tokens(monkeypatch):
    short = pricing.cost_usd("claude-haiku-5-5", 50_000, 1_000)
    assert short == pytest.approx((50_000 * 0.10 + 1_000 * 0.50) / 1e6)
    long = pricing.cost_usd("claude-haiku-5-5", 150_000, 1_000)
    assert long == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)
    # The tier counts the whole prompt, cached parts included.
    mixed = pricing.cost_usd("claude-haiku-5-5", 1_000, 0, 120_000)
    assert mixed == pytest.approx((1_000 * 0.50 + 120_000 * 0.05) / 1e6)
    monkeypatch.setenv("TRADINGVIEW_MCP_PRICE_CLAUDE_HAIKU_5_5", "1,2,0.1")
    assert pricing.cost_usd("claude-haiku-5-5", 150_000, 0) == pytest.approx(0.15)


# ── Telling the owner ─────────────────────────────────────────────────────────

def test_a_repeated_failure_is_told_once_then_every_six_hours():
    t = 1_000 * DAY
    assert runner.failure_note(7, None, t) is None
    first = runner.failure_note(7, "RateLimitError: 429 for request 123", t)
    assert first.startswith("⚠️ run ended early")
    assert runner.failure_note(7, "RateLimitError: 429 for request 456", t + MIN) is None
    later = runner.failure_note(7, "RateLimitError: 429 for request 789", t + 6 * 60 * MIN)
    assert later.startswith("⚠️ still failing, 3 runs since")
    assert runner.failure_note(7, "RateLimitError: 429 for request 1", t + 6 * 60 * MIN + MIN) is None
    other = runner.failure_note(7, "stopped: max_tokens", t + 7 * 60 * MIN)
    assert other.startswith("⚠️ run ended early: stopped: max_tokens"), "a new error is told"
    assert runner.failure_note(7, None, t + 8 * 60 * MIN) == "✅ recovered after 1 failed run"
    assert runner.failure_note(7, None, t + 9 * 60 * MIN) is None


def test_failing_runs_send_one_message_not_one_each(monkeypatch):
    _telegram(monkeypatch)
    agent, arena = _arena()
    for _ in range(3):
        runner.run_agent(agent, arena, client=FakeClaude(RuntimeError("network down 42")))
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 1 and "run ended early" in texts[0]
    runner.run_agent(agent, arena, client=FakeClaude(_resp("end_turn", _text("ok"))))
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 2 and "recovered after 3 failed runs" in texts[1]


@pytest.mark.parametrize("status,kind,message,expected", [
    (529, "overloaded_error", "Overloaded", "OverloadedError 529: Overloaded"),
    (400, "invalid_request_error", "role 'system' is not supported on this model",
     "BadRequestError 400: role 'system' is not supported on this model"),
])
def test_an_api_error_with_a_new_request_id_each_time_is_told_once(monkeypatch, status, kind,
                                                                   message, expected):
    _telegram(monkeypatch)
    agent, arena = _arena()
    rids = ("req_011CVaaaBBBccc", "req_011CVxyzQRStuv", "req_011CVmnoPQRwxy")
    for rid in rids:
        out = runner.run_agent(agent, arena, client=FakeClaude(_sdk_error(status, kind, message, rid)))
        assert out["error"] == expected, "class, status and message; no body"
        assert store.run_steps(out["run_id"])[0]["request_id"] == rid, "the id stays on the step"
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 1, f"{len(texts)} messages for one failure"
    assert expected in texts[0] and "req_" not in texts[0]
    runner.run_agent(agent, arena, client=FakeClaude(_resp("end_turn", _text("ok"))))
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 2 and "recovered after 3 failed runs" in texts[1]


def test_ids_and_addresses_do_not_make_a_failure_look_new():
    t = 1_000 * DAY
    first = "RuntimeError: <Conn object at 0x7f3a2b9c10> lost (req_011CVaaaBBBccc)"
    assert runner.failure_note(8, first, t).startswith("⚠️ run ended early")
    for again in ("RuntimeError: <Conn object at 0x1d2e3f4a50> lost (req_011CVxyzQRStuv)",
                  "RuntimeError: <Conn object at 0xabc> lost (msg_01XyZabcDEF)",
                  "RuntimeError: <Conn object at 0x1> lost (123e4567-e89b-12d3-a456-426614174000)",
                  "RuntimeError: <Conn object at 0x2> lost (k3J9xQ2mZ8vL1pR7wT)"):
        assert runner.failure_note(8, again, t + MIN) is None, again
    assert runner.failure_note(8, "RuntimeError: <Conn object at 0x3> refused", t + MIN), \
        "different words are a different failure"


def test_sdk_built_credit_errors_still_pause_the_claude_agents(monkeypatch):
    _telegram(monkeypatch)
    agent, arena = _arena()
    for rid in ("req_011CVaaaBBBccc", "req_011CVxyzQRStuv", "req_011CVmnoPQRwxy"):
        runner.run_agent(agent, arena, client=FakeClaude(_sdk_error(
            400, "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API.", rid)))
    assert store.get_setting("paused-all") == "1"
    assert "out of credits" in store.get_setting("paused-all-reason")
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 2, "one failure message and one pause message"


def test_three_account_errors_in_a_row_pause_the_claude_agents(monkeypatch):
    _telegram(monkeypatch)
    agent, arena = _arena()
    service.add_agent("war", "trend-rule", model="rule:ema-trend")
    broken = FakeClaude(_auth_error())
    runner.run_agent(agent, arena, client=broken)
    runner.run_agent(agent, arena, client=broken)
    runner.run_agent(agent, arena, client=FakeClaude(_resp("end_turn", _text("ok"))))
    runner.run_agent(agent, arena, client=broken)
    assert store.get_setting("paused-all") != "1", "a reply in between resets the count"
    runner.run_agent(agent, arena, client=broken)
    runner.run_agent(agent, arena, client=broken)
    assert store.get_setting("paused-all") == "1"
    assert "refused" in store.get_setting("paused-all-reason")
    paused = [m["text"] for m in notify.pending() if "paused" in m["text"]]
    assert len(paused) == 1 and "Rule bots keep running" in paused[0]
    runner.run_agent(agent, arena, client=broken)
    runner.run_agent(agent, arena, client=broken)
    runner.run_agent(agent, arena, client=broken)
    assert len([m for m in notify.pending() if "paused" in m["text"]]) == 1
    assert [a["name"] for a, _ in runner.due_agents()] == ["trend-rule"]


def test_other_errors_do_not_trip_the_breaker():
    agent, arena = _arena()
    for _ in range(4):
        runner.run_agent(agent, arena, client=FakeClaude(RuntimeError("network down")))
    assert store.get_setting("paused-all") in (None, "")


def test_the_budget_alerts_once_at_80_and_once_at_100(monkeypatch):
    _telegram(monkeypatch)
    clock = _clock(monkeypatch, _tomorrow(10))
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "10")
    agent, arena = _arena()
    store.finish_run(store.start_run(agent["id"], "m"), cost_usd=7.0)
    runner._budget_alert()
    assert notify.pending() == []
    store.finish_run(store.start_run(agent["id"], "m"), cost_usd=1.5)
    runner._budget_alert()
    runner._budget_alert()
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 1 and "80%" in texts[0] and "estimated" in texts[0]
    store.finish_run(store.start_run(agent["id"], "m"), cost_usd=2.0)
    runner._budget_alert()
    runner._budget_alert()
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 2 and "paused until 00:00 UTC" in texts[1]
    assert "Rule bots keep running" in texts[1]

    clock["now"] += DAY  # a new day starts quiet
    store.finish_run(store.start_run(agent["id"], "m"), cost_usd=10.0)
    runner._budget_alert()
    assert len(notify.pending()) == 3


# ── Preflight ─────────────────────────────────────────────────────────────────

def test_preflight_without_a_key_says_so_and_sends_nothing(monkeypatch):
    lines = []
    monkeypatch.setattr(runner, "_client", lambda: pytest.fail("no client without a key"))
    report = runner.preflight(out=lines.append)
    assert report["exit"] == 2 and not report["ok"]
    assert any("ANTHROPIC_API_KEY" in line and "nothing was sent" in line for line in lines)
    assert any("sample agent" in line for line in lines)
    assert runner.main(["preflight"]) == 2


def test_preflight_counts_the_exact_request_for_free():
    agent, arena = _arena()
    fake = FakeClaude(_resp("end_turn", _text("OK")), counted=14_000)
    lines = []
    report = runner.preflight("war/bot", client=fake, out=lines.append)
    assert report["ok"] and report["exit"] == 0 and report["input_tokens"] == 14_000
    sent = fake.counts[0]
    assert sent["model"] == "claude-opus-5-6" and sent["thinking"] == {"type": "adaptive"}
    assert sent["betas"] == [runner._FALLBACK_BETA] and sent["tools"]
    assert "fallbacks" not in sent and "max_tokens" not in sent
    assert fake.requests == [], "nothing billed without --live"
    assert report["per_run_usd"] == runner.typical_run_cost("claude-opus-5-6", 14_000)
    text = "\n".join(lines)
    assert "14,000 input tokens (measured" in text and "estimate" in text
    assert "Per day: 24 runs" in text and "Preflight passed." in text


def test_preflight_live_makes_one_tiny_call():
    agent, arena = _arena()
    fake = FakeClaude(_resp("end_turn", _text("OK"), usage=_usage(900, 3),
                            model="claude-opus-5-6"))
    report = runner.preflight("bot", live=True, client=fake, out=lambda line: None)
    assert report["ok"] and len(fake.requests) == 1
    req = fake.requests[0]
    assert req["tool_choice"] == {"type": "none"} and req["output_config"] == {"effort": "low"}
    assert req["max_tokens"] <= 4096 and req["fallbacks"] == "default"
    assert report["live"]["stop_reason"] == "end_turn"
    assert report["live"]["answered_by"] == "claude-opus-5-6"
    assert store.last_run(agent["id"]) is None, "preflight is not a run"


def test_preflight_reports_a_refused_count_with_its_request_id():
    agent, arena = _arena()

    def refuse(**params):
        raise anthropic.NotFoundError("model not found", response=_http(404, "req_nf"), body=None)
    client = NS(beta=NS(messages=NS(count_tokens=refuse)))
    lines = []
    report = runner.preflight(client=client, out=lines.append)
    assert not report["ok"] and report["exit"] == 1
    assert "404" in report["problems"][0] and "req_nf" in report["problems"][0]


def test_preflight_names_problems_before_sending(monkeypatch):
    agent, arena = _arena("claude-haiku-4-5")
    service.add_agent("war", "trend-rule", model="rule:ema-trend")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(runner, "_client", lambda: pytest.fail("not sent"))
    assert "not one this runner works with" in runner.preflight("bot", out=lambda l: None)["problems"][0]
    assert runner.preflight("trend-rule", out=lambda l: None)["rule_bot"] is True
    assert runner.main(["preflight", "--agent", "nobody"]) == 1


# ── Templates and rule bots ───────────────────────────────────────────────────

def test_templates_run_as_often_as_the_candles_they_decide_on():
    every = {k: t["every_minutes"] for k, t in templates.TEMPLATES.items()}
    assert every["trend"] == 240 and every["breakout"] == 240 and every["rotation"] == 240
    assert every["range"] == 60 and every["positioning"] == 60 and every["firas-swing"] == 120
    for row in templates.catalogue():
        assert row["why_this_interval"], row["template"]
    assert all(runner._aligned(m) for m in every.values())


def test_a_rule_bot_with_no_candles_fails_cleanly():
    service.create_arena("war")
    service.add_agent("war", "trend-rule", model="rule:ema-trend")
    arena = store.get_arena("war")
    bot = store.agent_by_name(arena["id"], "trend-rule")

    def down(symbol, tf):
        raise RuntimeError("feed down")
    out = rulebots.run(bot, arena, lambda n, a: ("{}", False), candles_for=down)
    assert out["error"] == "no 4h candles for BTCUSDT: RuntimeError: feed down"
    assert out["tool_calls"] == 0

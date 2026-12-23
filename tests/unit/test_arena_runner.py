"""The agent runner. Offline: Claude is a scripted fake, prices are faked.

What matters: a run trades only its own wallet, the arena's rules still
refuse, tools outside the agent's list are refused, every run is recorded
(tokens, tool calls, summary, errors), it is off unless the owner turns it
on, and the schedule respects each agent's interval and the daily cap.
"""
import contextvars
from types import SimpleNamespace as NS

import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, runner, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_AGENTS",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, store, journal):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    yield
    for mod in (paper_store, store, journal):
        mod._initialised.clear()


def _text(t):
    return NS(type="text", text=t)


def _use(i, name, **inp):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=inp)


def _resp(stop, *blocks, tokens=(1000, 100)):
    return NS(stop_reason=stop, content=list(blocks),
              usage=NS(input_tokens=tokens[0], output_tokens=tokens[1],
                       cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeClaude:
    """Plays back responses (the last one again once the others are used)
    and keeps every request it was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def _arena_and_agent(model=None):
    service.create_arena("war", starting_balance=10_000)
    service.add_agent("war", "bot", "Trend following on BTC 4h.", model)
    arena = store.get_arena("war")
    return store.agent_by_name(arena["id"], "bot"), arena


def _in(space, fn):
    def run():
        spaces.CURRENT.set(space)
        paper_store.select_wallet(None)
        return fn()
    return contextvars.Context().run(run)


def test_a_run_trades_its_own_wallet_and_is_recorded():
    agent, arena = _arena_and_agent()
    fake = FakeClaude(
        _resp("tool_use", _text("Checking."), _use(1, "arena_my_standing")),
        _resp("tool_use",
              _use(2, "paper_trade_open", symbol="BTCUSDT", side="long",
                   notional=1000, stop_loss=95, note="4h higher low"),
              _use(3, "journal_write", text="Long BTC, wrong below 95",
                   kind="thesis", symbol="BTCUSDT")),
        _resp("end_turn", _text("Opened a small BTC long with a stop at 95.")),
    )
    out = runner.run_agent(agent, arena, client=fake)
    assert out["error"] is None and out["tool_calls"] == 3
    assert out["summary"].startswith("Opened a small BTC long")

    positions = _in(agent["space"], lambda: paper_store.list_positions(paper_store.OPEN))
    assert len(positions) == 1 and positions[0]["note"] == "4h higher low"
    assert _in(agent["space"], journal.read)["count"] == 1
    assert paper_store.get_wallet() is None, "the owner's wallet is untouched"

    run = store.last_run(agent["id"])
    assert run["tool_calls"] == 3 and run["input_tokens"] == 3000
    assert run["output_tokens"] == 300 and run["finished_ms"]

    # The results went back as one user turn per round, after the assistant
    # turn exactly as returned.
    second = fake.requests[2]["messages"]
    assert second[1]["role"] == "assistant" and second[2]["role"] == "user"
    assert [r["tool_use_id"] for r in second[4]["content"]] == ["tu_2", "tu_3"]


def test_the_arena_rules_still_refuse_and_say_why():
    agent, arena = _arena_and_agent()
    fake = FakeClaude(
        _resp("tool_use", _use(1, "paper_trade_open", symbol="BTCUSDT",
                               side="long", notional=1000)),  # no stop
        _resp("end_turn", _text("Refused; will add a stop next time.")),
    )
    runner.run_agent(agent, arena, client=fake)
    result = fake.requests[1]["messages"][2]["content"][0]
    assert result["is_error"] is True and "ARENA_RULE" in result["content"]
    assert _in(agent["space"], lambda: paper_store.list_positions(paper_store.OPEN)) == []


def test_tools_outside_the_list_are_refused():
    agent, arena = _arena_and_agent()
    fake = FakeClaude(
        _resp("tool_use", _use(1, "paper_wallet_reset", starting_balance=1e9,
                               confirm_wipe=True)),
        _resp("end_turn", _text("ok")),
    )
    runner.run_agent(agent, arena, client=fake)
    result = fake.requests[1]["messages"][2]["content"][0]
    assert result["is_error"] and "not available" in result["content"]
    names = {t["name"] for t in fake.requests[0]["tools"]}
    assert "paper_wallet_reset" not in names and "arena_create" not in names
    assert {"paper_trade_open", "position_size", "market_regime"} <= names


def test_an_early_stop_runs_no_pending_calls_and_is_recorded():
    agent, arena = _arena_and_agent()
    fake = FakeClaude(_resp("max_tokens", _use(1, "paper_trade_open",
                                               symbol="BTCUSDT", side="long",
                                               notional=1000, stop_loss=95)))
    out = runner.run_agent(agent, arena, client=fake)
    assert out["error"] == "stopped: max_tokens"
    assert _in(agent["space"], lambda: paper_store.list_positions(paper_store.OPEN)) == []
    # One more turn to wrap up; the cut-off reply is not sent back.
    assert len(fake.requests) == 2
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["user", "system"]


def test_a_crash_is_recorded_not_raised():
    agent, arena = _arena_and_agent()

    class Broken(FakeClaude):
        def _create(self, **params):
            raise RuntimeError("network down")
    out = runner.run_agent(agent, arena, client=Broken())
    assert "network down" in out["error"]
    assert store.last_run(agent["id"])["error"].startswith("RuntimeError")


def test_the_turn_limit_ends_a_run(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_MAX_TURNS", "2")
    agent, arena = _arena_and_agent()
    fake = FakeClaude(*[_resp("tool_use", _use(i, "fear_greed")) for i in range(2)])
    monkeypatch.setattr(runner, "call_tool", lambda n, a: ("{}", False))
    out = runner.run_agent(agent, arena, client=fake)
    assert out["error"] == "stopped: 2 model calls without finishing"


def test_request_shape_fallbacks_caching_and_effort(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EFFORT", "high")
    agent, arena = _arena_and_agent()
    fake = FakeClaude(_resp("end_turn", _text("Nothing to do.")))
    runner.run_agent(agent, arena, client=fake)
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-6"
    assert req["fallbacks"] == "default" and req["betas"] == [runner._FALLBACK_BETA]
    assert req["cache_control"] == {"type": "ephemeral"}
    assert req["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert req["output_config"] == {"effort": "high"} and req["max_tokens"] == 32_000
    assert req["thinking"] == {"type": "adaptive"} and "tool_choice" not in req
    assert "Trend following on BTC 4h." in req["system"]
    assert "UTC" in req["messages"][0]["content"], "the time is in the turn"
    assert "UTC" not in req["system"], "the system prompt stays cacheable"


def test_haiku_gets_no_fallbacks():
    service.create_arena("war")
    service.add_agent("war", "quick", "scalps", "claude-haiku-5-5")
    arena = store.get_arena("war")
    agent = store.agent_by_name(arena["id"], "quick")
    fake = FakeClaude(_resp("end_turn", _text("ok")))
    runner.run_agent(agent, arena, client=fake)
    assert "fallbacks" not in fake.requests[0]


# ── Switch and schedule ───────────────────────────────────────────────────────

def test_off_unless_the_owner_turns_it_on(monkeypatch):
    assert runner.enabled()[0] is False
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENTS", "on")
    assert runner.enabled() == (False, "no Anthropic credential on the server")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert runner.enabled() == (True, "on")
    assert runner.start is not None


def test_run_now_is_owner_only_and_needs_the_switch():
    _arena_and_agent()
    out = service.run_agent_now("war", "bot")
    assert out["error"]["code"] == "DEPENDENCY_MISSING"
    assert "TRADINGVIEW_MCP_AGENTS" in out["error"]["message"]

    def friend():
        spaces.CURRENT.set("friend")
        return service.run_agent_now("war", "bot")
    assert "error" in contextvars.Context().run(friend)
    assert service.list_arenas()["agent_runner"]["on"] is False


def test_the_schedule_respects_interval_retirement_and_daily_cap(monkeypatch):
    day = (store.now_ms() // 86_400_000 + 1) * 86_400_000
    now = day + (13 * 60 + 31) * 60_000  # 13:31 UTC
    monkeypatch.setattr(store, "now_ms", lambda: now)
    agent, arena = _arena_and_agent()
    assert [a["name"] for a, _ in runner.due_agents(now)] == ["bot"]

    run = store.start_run(agent["id"], "m")
    store.finish_run(run)
    minute = 60_000
    assert runner.due_agents(day + (14 * 60 + 1) * minute) == [], "waits for the 14:00 close"
    assert len(runner.due_agents(day + (14 * 60 + 3) * minute)) == 1, "just after it"

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_RUNS", "1")
    assert runner.due_agents(day + (14 * 60 + 3) * minute) == []

    monkeypatch.delenv("TRADINGVIEW_MCP_AGENT_DAILY_RUNS")
    service.retire_agent("war", "bot")
    assert runner.due_agents(day + (14 * 60 + 3) * minute) == []


def test_an_unfinished_run_blocks_a_second_one_until_it_looks_crashed():
    service.create_arena("war")
    service.add_agent("war", "fast", "scalps", None, 5)
    agent = store.agent_by_name(store.get_arena("war")["id"], "fast")
    store.start_run(agent["id"], "m")  # started, never finished
    now = store.now_ms()
    window = runner._orphan_window_ms()  # the run time limit and one slow call
    assert runner.due_agents(now + window - 60_000) == [], "still running"
    assert len(runner.due_agents(now + window + 60_000)) == 1, "cut off: try again"


# ── Cost ──────────────────────────────────────────────────────────────────────

def test_a_run_is_priced_and_standings_net_it_out():
    from tradingview_mcp.core.arena import pricing

    agent, arena = _arena_and_agent()  # claude-opus-5-6: 4 / 20 / 0.20
    resp = _resp("end_turn", _text("Nothing to do."), tokens=(10_000, 2_000))
    resp.usage.cache_read_input_tokens = 100_000
    resp.usage.cache_creation_input_tokens = 8_000
    out = runner.run_agent(agent, arena, client=FakeClaude(resp))
    expected = (10_000 * 4 + 2_000 * 20 + 100_000 * 0.20 + 8_000 * 4 * 1.25) / 1e6
    assert out["estimated_cost_usd"] == pytest.approx(expected)
    assert pricing.cost_usd("unknown-model", 1_000_000, 0) == pytest.approx(10.0), "highest list price"

    store.record_equity(arena["id"], agent["id"], store.now_ms(), 10_100)
    row = service.standings("war")["leaderboard"][0]
    assert row["runs"] == 1 and row["ai_cost_usd"] == round(expected, 2)
    assert row["pnl_after_ai_cost"] == pytest.approx(100 - expected, abs=0.01)


def test_prices_can_be_overridden(monkeypatch):
    from tradingview_mcp.core.arena import pricing

    monkeypatch.setenv("TRADINGVIEW_MCP_PRICE_CLAUDE_OPUS_5_6", "1,2,0.1")
    assert pricing.cost_usd("claude-opus-5-6", 1_000_000, 1_000_000) == 3.0


# ── Telling the owner ─────────────────────────────────────────────────────────

def test_the_owner_hears_about_each_runs_trades(monkeypatch):
    from tradingview_mcp.core import notify

    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "test")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "1")
    agent, arena = _arena_and_agent()
    fake = FakeClaude(
        _resp("tool_use", _use(1, "paper_trade_open", symbol="BTCUSDT", side="long",
                               notional=1000, stop_loss=95, note="higher low")),
        _resp("end_turn", _text("done")),
    )
    runner.run_agent(agent, arena, client=fake)
    texts = [m["text"] for m in notify.pending()]
    assert len(texts) == 1
    assert texts[0].startswith("⚔️ bot · war")
    assert "🟢 long BTCUSDT $1,000" in texts[0] and "higher low" in texts[0]

    quiet = FakeClaude(_resp("end_turn", _text("nothing to do")))
    runner.run_agent(agent, arena, client=quiet)
    assert len(notify.pending()) == 1, "a run with no trade sends nothing"


def test_errors_only_and_off(monkeypatch):
    from tradingview_mcp.core import notify

    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "test")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "1")
    monkeypatch.setenv("TRADINGVIEW_MCP_ARENA_TELEGRAM", "errors")
    agent, arena = _arena_and_agent()
    runner.run_agent(agent, arena, client=FakeClaude(
        _resp("tool_use", _use(1, "paper_trade_open", symbol="BTCUSDT", side="long",
                               notional=1000, stop_loss=95)),
        _resp("end_turn", _text("ok"))))
    assert notify.pending() == []
    runner.run_agent(agent, arena, client=FakeClaude(_resp("max_tokens", _text("…"))))
    assert "run ended early" in notify.pending()[0]["text"]

    monkeypatch.setenv("TRADINGVIEW_MCP_ARENA_TELEGRAM", "off")
    runner.run_agent(agent, arena, client=FakeClaude(_resp("max_tokens", _text("…"))))
    assert len(notify.pending()) == 1


# ── Budget and brief ──────────────────────────────────────────────────────────

def test_the_daily_budget_stops_the_schedule_and_run_now(monkeypatch):
    agent, arena = _arena_and_agent()
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "1")
    assert runner.due_agents() != []
    run = store.start_run(agent["id"], "m")
    store.finish_run(run, cost_usd=1.5)
    b = runner.budget()
    assert b["exhausted"] and b["spent_today_usd"] == 1.5 and b["left_today_usd"] == 0
    assert runner.due_agents(store.now_ms() + 61 * 60_000) == [] or \
        (store.now_ms() + 61 * 60_000) // 86_400_000 != store.now_ms() // 86_400_000

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENTS", "on")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    out = service.run_agent_now("war", "bot")
    assert "budget is spent" in out["error"]["message"]

    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "off")
    assert runner.budget()["exhausted"] is False and runner.daily_budget_usd() is None


def test_the_next_run_starts_with_what_closed_while_away():
    agent, arena = _arena_and_agent()
    runner.run_agent(agent, arena, client=FakeClaude(
        _resp("tool_use", _use(1, "paper_trade_open", symbol="BTCUSDT", side="long",
                               notional=1000, stop_loss=95, note="breakout")),
        _resp("end_turn", _text("opened"))))

    def close():
        spaces.CURRENT.set(agent["space"])
        paper_store.select_wallet(None)
        pid = paper_store.list_positions(paper_store.OPEN)[0]["id"]
        return svc.close_trade(pid)
    contextvars.Context().run(close)

    fake = FakeClaude(_resp("end_turn", _text("noted")))
    runner.run_agent(agent, arena, client=fake)
    first = fake.requests[0]["messages"][0]["content"]
    assert "Closed since your last run:" in first and "long BTCUSDT" in first
    assert "Your reason then: breakout" in first and "no open positions" in first

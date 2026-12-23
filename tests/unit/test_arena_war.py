"""Setting up and reading an AI trading war: template and effort per agent,
one-call setup, a run's steps, running an agent from one's own Claude plan,
and the equity series in the standings. Offline: prices and Claude are fakes.
"""
import contextvars
import json
import sqlite3
from types import SimpleNamespace as NS

import pytest

from tradingview_mcp.core import notify, spaces
from tradingview_mcp.core.arena import journal, runner, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store
from tradingview_mcp.core.services import paper_trading_service as svc

HOUR = 3_600_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_AGENTS",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "TRADINGVIEW_MCP_AGENT_DAILY_USD", "TRADINGVIEW_MCP_AGENT_EFFORT",
                "TRADINGVIEW_MCP_AGENT_EXTRA_MODELS", "TRADINGVIEW_MCP_AGENT_DAILY_RUNS",
                "TRADINGVIEW_MCP_ARENA_TELEGRAM", "TRADINGVIEW_MCP_TELEGRAM_TOKEN",
                "TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "TRADINGVIEW_MCP_PUBLIC_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (paper_store, store, journal, notify):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    yield tmp_path
    for mod in (paper_store, store, journal, notify):
        mod._initialised.clear()


def _as(space, fn, *args, **kwargs):
    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


def _text(t):
    return NS(type="text", text=t)


def _use(i, name, **inp):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=inp)


def _resp(stop, *blocks, model=None):
    usage = NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
               cache_creation_input_tokens=0, cache_creation=None, iterations=None)
    return NS(stop_reason=stop, content=list(blocks), usage=usage, model=model)


class FakeClaude:
    """Plays back responses (the last one again once the others are used)
    and keeps every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.counts = []
        self.beta = NS(messages=NS(create=self._create, count_tokens=self._count))

    def _create(self, **params):
        self.requests.append(params)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def _count(self, **params):
        self.counts.append(params)
        return NS(input_tokens=15_000)


def _war(**kw):
    out = service.create_arena("war", **kw)
    assert "created" in out, out
    return store.get_arena("war")


def _agent(name):
    return store.agent_by_name(store.get_arena("war")["id"], name)


# ── Template and effort per agent ─────────────────────────────────────────────

def test_the_template_and_effort_are_kept_and_shown_everywhere():
    _war()
    out = service.add_agent("war", "trend-sonnet", model="claude-sonnet-5-6",
                            template="Trend", effort="HIGH")
    assert out["agent"]["template"] == "trend"
    assert out["agent"]["effort"] == "high" and out["agent"]["effort_source"] == "agent"
    row = _agent("trend-sonnet")
    assert row["template"] == "trend" and row["effort"] == "high"
    board = service.standings("war")["leaderboard"][0]
    assert board["template"] == "trend" and board["effort"] == "high"
    detail = service.agent_detail("war", "trend-sonnet")["agent"]
    assert detail["template"] == "trend" and detail["effort"] == "high"
    listed = service.list_arenas()["arenas"][0]["agents"][0]
    assert listed["template"] == "trend" and listed["effort"] == "high"


def test_no_effort_means_the_server_default_and_says_so(monkeypatch):
    _war()
    service.add_agent("war", "bot", "Trend following on BTC.")
    assert _agent("bot")["effort"] is None and _agent("bot")["template"] is None
    shown = service.describe_agent(_agent("bot"))
    assert shown["effort"] == "medium" and shown["effort_source"] == "server default"
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EFFORT", "low")
    assert service.describe_agent(_agent("bot"))["effort"] == "low"
    assert service.standings("war")["leaderboard"][0]["effort"] == "low"


def test_an_unknown_effort_is_refused_and_nothing_is_made():
    _war()
    out = service.add_agent("war", "bot", "x", effort="extreme")
    assert out["error"]["code"] == "INVALID_PARAMETER" and "low, medium" in out["error"]["message"]
    assert _agent("bot") is None
    assert not any(e.get("name", "").startswith("ar-war")
                   for e in spaces.read_registry()["spaces"].values())


def test_a_rule_bot_has_no_effort_or_template():
    _war()
    out = service.add_agent("war", "ema", model="rule:ema-trend", effort="max")
    assert out["agent"]["effort"] is None and out["agent"]["template"] is None
    assert _agent("ema")["effort"] is None
    assert service.standings("war")["leaderboard"][0]["effort"] is None


def test_xhigh_shows_as_the_high_it_becomes_on_a_model_without_it():
    _war()
    service.add_agent("war", "old", "x", model="claude-sonnet-4-6", effort="xhigh")
    assert _agent("old")["effort"] == "xhigh", "stored as asked"
    assert service.describe_agent(_agent("old"))["effort"] == "high", "shown as sent"


def test_the_runner_sends_each_agents_own_effort_and_sizes_its_reply(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_EFFORT", "high")
    arena = _war()
    service.add_agent("war", "deep", "x", effort="max")
    service.add_agent("war", "plain", "x")
    service.add_agent("war", "quick", "x", effort="low")
    sent = {}
    for name in ("deep", "plain", "quick"):
        fake = FakeClaude(_resp("end_turn", _text("ok")))
        runner.run_agent(_agent(name), arena, client=fake)
        sent[name] = fake.requests[0]
    assert sent["deep"]["output_config"] == {"effort": "max"}
    assert sent["deep"]["max_tokens"] == 64_000
    assert sent["plain"]["output_config"] == {"effort": "high"}, "the server default"
    assert sent["plain"]["max_tokens"] == 32_000
    assert sent["quick"]["output_config"] == {"effort": "low"}
    assert sent["quick"]["max_tokens"] == 16_000


def test_preflight_checks_the_agents_own_effort():
    _war()
    service.add_agent("war", "quick", "x", effort="low")
    fake = FakeClaude(_resp("end_turn", _text("OK")))
    lines = []
    report = runner.preflight("war/quick", client=fake, out=lines.append)
    assert report["ok"], report
    assert fake.counts[0]["output_config"] == {"effort": "low"}
    assert "effort low" in lines[0]


def test_an_older_database_gains_the_columns_with_nulls(tmp_path):
    path = store.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE agents (id INTEGER PRIMARY KEY AUTOINCREMENT,
            arena_id INTEGER NOT NULL, name TEXT NOT NULL, space TEXT NOT NULL UNIQUE,
            model TEXT, strategy TEXT, every_minutes INTEGER NOT NULL DEFAULT 60,
            created_ms INTEGER NOT NULL, retired_ms INTEGER, UNIQUE(arena_id, name));
        INSERT INTO agents (arena_id, name, space, model, strategy, created_ms)
            VALUES (1, 'veteran', 'ar-old-veteran', 'claude-opus-5-6', 'x', 1);
        """)
    conn.commit()
    conn.close()
    store._initialised.clear()
    old = store.agent_by_space("ar-old-veteran")
    assert old["template"] is None and old["effort"] is None
    shown = service.describe_agent(old)
    assert shown["effort"] == "medium" and shown["effort_source"] == "server default"


# ── One-call setup ────────────────────────────────────────────────────────────

def _no_arena_left():
    assert store.get_arena("war") is None
    assert not any(e.get("name", "").startswith("ar-")
                   for e in spaces.read_registry()["spaces"].values())


def test_quickstart_enters_the_default_roster_and_rule_bots_before_the_start():
    out = service.quickstart("war")
    assert "error" not in out, out
    arena = store.get_arena("war")
    assert out["created"]["state"] == "upcoming"
    assert [a["name"] for a in out["claude_agents"]] == [
        "trend-opus", "breakout-opus", "rotation-opus", "trend-sonnet"]
    assert [a["model"] for a in out["claude_agents"]] == [
        "claude-opus-5-6"] * 3 + ["claude-sonnet-5-6"]
    assert all(a["effort"] == "medium" for a in out["claude_agents"])
    assert [a["template"] for a in out["claude_agents"]] == [
        "trend", "breakout", "rotation", "trend"]
    assert [b["name"] for b in out["rule_bots"]] == [
        "rule-ema-trend", "rule-rsi-dip", "rule-breakout"]
    everyone = store.list_agents(arena["id"])
    assert len(everyone) == 7
    assert all(a["created_ms"] < arena["starts_ms"] for a in everyone), "nobody joins late"
    assert all(_agent(a["name"])["effort"] == "medium" for a in out["claude_agents"])
    wallet = _as(_agent("trend-opus")["space"], paper_store.get_wallet)
    assert wallet["cash"] == 10_000
    assert out["dashboard_path"].startswith("/arena/")
    assert all(a["link_suffix"].startswith("/u/") and "agent_link" not in a
               for a in out["claude_agents"])
    cost = out["cost"]
    assert 0 < cost["this_arena_usd_per_day"] <= 10 and cost["fits_daily_cap"] is True
    assert cost["daily_cap_usd"] == 10.0 and "Estimate" in cost["basis"]
    assert all(b["usd_per_day_estimate"] == 0.0 for b in out["rule_bots"])
    assert any("runner is off" in w for w in out["warnings"])
    assert out["runner"]["on"] is False


def test_quickstart_gives_full_links_when_the_server_knows_its_address(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_PUBLIC_URL", "https://mcp.example.com/mcp")
    out = service.quickstart("war", agents=[{"template": "range"}], include_rule_bots=False)
    assert out["dashboard_url"].startswith("https://mcp.example.com/arena/")
    row = out["claude_agents"][0]
    assert row["agent_link"] == "https://mcp.example.com" + row["link_suffix"]
    assert out["rule_bots"] == []


def test_quickstart_takes_a_roster_and_names_each_agent():
    out = service.quickstart("war", days=3, starting_balance=2500, include_rule_bots=False,
                             starts_in_minutes=30, max_total_drawdown_pct=0, agents=[
                                 {"template": "range", "model": "claude-haiku-5-5",
                                  "effort": "low"},
                                 {"template": "range", "model": "claude-haiku-5-5"},
                                 {"name": "mine", "strategy": "Only BTC longs on dips.",
                                  "every_minutes": 120},
                                 {"template": "firas-swing", "model": "claude-sonnet-5-6",
                                  "effort": "XHIGH", "strategy": "Also watch ETH."}])
    assert "error" not in out, out
    names = [a["name"] for a in out["claude_agents"]]
    assert names == ["range-haiku", "range-haiku-2", "mine", "firas-sw-sonnet"]
    assert _agent("range-haiku")["effort"] == "low"
    assert _agent("range-haiku-2")["effort"] is None, "omitted: the server default"
    assert _agent("mine")["every_minutes"] == 120 and _agent("mine")["template"] is None
    swing = _agent("firas-sw-sonnet")
    assert swing["effort"] == "xhigh" and swing["strategy"].endswith("Also: Also watch ETH.")
    arena = store.get_arena("war")
    assert arena["starting_balance"] == 2500
    assert arena["rules"]["max_total_drawdown_pct"] is None, "0 turns it off"
    assert arena["starts_ms"] - store.now_ms() > 25 * 60_000


@pytest.mark.parametrize("entry, words", [
    ({"template": "scalper"}, "no template 'scalper'"),
    ({"template": "trend", "model": "gpt-9"}, "not one this runner works with"),
    ({"template": "trend", "effort": "turbo"}, "no effort level 'turbo'"),
    ({"template": "trend", "colour": "red"}, "unknown fields colour"),
    ({"template": "trend", "model": "rule:ema-trend"}, "include_rule_bots"),
    ({"model": "claude-opus-5-6"}, "needs a template"),
    ({"template": "trend", "name": "Bad Name"}, "1-15 characters"),
    ({"template": "trend", "name": "rule-rsi-dip"}, "used twice"),
    ({"template": "trend", "every_minutes": "often"}, "every_minutes"),
    ("trend", "must be an object"),
])
def test_quickstart_creates_nothing_when_an_entry_is_wrong(entry, words):
    out = service.quickstart("war", agents=[{"template": "trend"}, entry])
    assert out["error"]["code"] == "INVALID_PARAMETER", out
    assert words in out["error"]["message"] and "Nothing was created" in out["error"]["message"]
    _no_arena_left()


def test_quickstart_refuses_a_name_used_twice_and_bad_arena_settings():
    out = service.quickstart("war", agents=[{"template": "trend", "name": "a"},
                                            {"template": "range", "name": "a"}])
    assert "used twice" in out["error"]["message"]
    for kwargs in ({"starts_in_minutes": 0}, {"days": 999}, {"starting_balance": 5},
                   {"max_total_drawdown_pct": 300}):
        out = service.quickstart("war", **kwargs)
        assert out["error"]["code"] == "INVALID_PARAMETER", kwargs
        assert "Nothing was created" in out["error"]["message"]
    assert "error" in service.quickstart("Bad Name")
    assert "error" in service.quickstart("war", agents=[], include_rule_bots=False)
    assert "error" in service.quickstart("war", agents=[{"template": "trend"}] * 13)
    _no_arena_left()
    service.create_arena("war")
    assert "already exists" in service.quickstart("war")["error"]["message"]


def test_quickstart_warns_over_the_cap_and_counts_the_other_arenas(monkeypatch):
    service.create_arena("old")
    service.add_agent("old", "busy", "x", every_minutes=60)
    monkeypatch.setenv("TRADINGVIEW_MCP_AGENT_DAILY_USD", "2")
    out = service.quickstart("war", include_rule_bots=False)
    cost = out["cost"]
    assert cost["other_arenas_usd_per_day"] > 0
    assert cost["all_claude_agents_usd_per_day"] == pytest.approx(
        cost["this_arena_usd_per_day"] + cost["other_arenas_usd_per_day"], abs=0.02)
    assert cost["fits_daily_cap"] is False
    assert any(w.startswith("Over the daily cap") for w in out["warnings"])
    assert len(out["claude_agents"]) == 4, "a warning, not a refusal"


def test_quickstart_does_not_warn_about_a_runner_that_is_on(monkeypatch):
    monkeypatch.setattr(runner, "enabled", lambda: (True, "on"))
    out = service.quickstart("war")
    assert out["runner"]["on"] is True
    assert not any("runner is off" in w for w in out["warnings"])
    only_bots = service.quickstart("bots", agents=[])
    assert [b["name"] for b in only_bots["rule_bots"]][0] == "rule-ema-trend"
    assert only_bots["claude_agents"] == [] and only_bots["cost"]["this_arena_usd_per_day"] == 0


def test_a_quickstart_that_fails_part_way_is_undone(monkeypatch):
    real = service.add_agent
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return real(*args, **kwargs)
    monkeypatch.setattr(service, "add_agent", flaky)
    out = service.quickstart("war")
    assert out["error"]["code"] == "INTERNAL_ERROR"
    assert "undone" in out["error"]["message"] and "disk full" in out["error"]["message"]
    _no_arena_left()
    monkeypatch.setattr(service, "add_agent", real)
    assert "error" not in service.quickstart("war"), "the name is free again"


def test_only_the_owner_can_quickstart():
    spaces.add("friend")
    out = _as("friend", service.quickstart, "war")
    assert out["error"]["code"] == "INVALID_PARAMETER" and "owner" in out["error"]["message"]
    _no_arena_left()


def test_the_quickstart_tool_takes_a_list_of_agents():
    import asyncio

    from tradingview_mcp import sdk, server

    out = asyncio.run(server.mcp.call_tool("arena_quickstart", {
        "name": "viaapi", "include_rule_bots": False,
        "agents": [{"template": "trend", "model": "claude-sonnet-5-6", "effort": "high"}]}))
    body = json.loads(sdk.result_text(out))
    assert body["claude_agents"][0]["name"] == "trend-sonnet"
    assert body["claude_agents"][0]["effort"] == "high"


# ── One run, step by step ─────────────────────────────────────────────────────

def _one_run(monkeypatch, tool_out=("x" * 2000, False)):
    arena = _war()
    service.add_agent("war", "bot", "Trend following on BTC 4h.")
    monkeypatch.setattr(runner, "call_tool", lambda n, a: tool_out)
    fake = FakeClaude(
        _resp("tool_use", _text("Checking the regime first."),
              _use(1, "market_regime", symbol="BTCUSDT"), model="claude-opus-5-6"),
        _resp("end_turn", _text("Nothing fits. " * 80), model="claude-opus-5-6"))
    return runner.run_agent(_agent("bot"), arena, client=fake)


def test_run_detail_shows_each_model_and_tool_call_compactly(monkeypatch):
    ran = _one_run(monkeypatch)
    out = service.run_detail("war", "bot")
    assert out["run"]["run_id"] == ran["run_id"] and out["detail"] == "compact"
    assert [s["kind"] for s in out["steps"]] == ["model", "tool", "model"]
    first, tool, last = out["steps"]
    assert first["stop_reason"] == "tool_use" and first["model"] == "claude-opus-5-6"
    assert first["input_tokens"] == 1000 and first["cost_usd"] > 0
    assert first["text"] == "Checking the regime first." and "request_id" not in first
    assert tool["name"] == "market_regime" and tool["input"] == '{"symbol": "BTCUSDT"}'
    assert tool["is_error"] is False and tool["seconds"] >= 0
    assert len(tool["result"]) == 160 and tool["result"].endswith("...")
    assert last["stop_reason"] == "end_turn" and len(last["text"]) <= 160
    run = out["run"]
    assert run["model_calls"] == 2 and run["tool_calls"] == 1 and run["tool_errors"] == 0
    assert run["answered_by"] == ["claude-opus-5-6"] and run["cost_usd"] > 0
    assert len(run["summary"]) <= 600 and run["error"] is None
    assert out["recent_runs"][0]["run_id"] == ran["run_id"] and "full_note" in out


def test_run_detail_full_gives_the_kept_texts_and_inputs(monkeypatch):
    _one_run(monkeypatch)
    out = service.run_detail("war", "bot", full=True)
    first, tool, last = out["steps"]
    assert tool["input"] == {"symbol": "BTCUSDT"} and len(tool["result"]) == 500
    assert "request_id" in first and "cache_read_tokens" in first
    assert len(out["run"]["summary"]) > 600 and "full_note" not in out


def test_run_detail_picks_a_run_by_id_and_refuses_strangers(monkeypatch):
    first = _one_run(monkeypatch)
    fake = FakeClaude(_resp("end_turn", _text("Second run, flat.")))
    second = runner.run_agent(_agent("bot"), store.get_arena("war"), client=fake)
    assert service.run_detail("war", "bot")["run"]["run_id"] == second["run_id"]
    for ref in (first["run_id"], str(first["run_id"]), f"#{first['run_id']}"):
        assert service.run_detail("war", "bot", ref)["run"]["run_id"] == first["run_id"]
    service.add_agent("war", "other", "x")
    assert service.run_detail("war", "other", first["run_id"])["error"]["code"] == \
        "RECORD_NOT_FOUND", "another agent's run"
    assert service.run_detail("war", "bot", 99_999)["error"]["code"] == "RECORD_NOT_FOUND"
    bad = service.run_detail("war", "bot", "yesterday")
    assert bad["error"]["code"] == "INVALID_PARAMETER" and bad["error"]["recent_runs"]
    assert service.run_detail("war", "other")["error"]["code"] == "NO_DATA"
    assert service.run_detail("war", "ghost")["error"]["code"] == "RECORD_NOT_FOUND"
    assert service.run_detail("nope", "bot")["error"]["code"] == "RECORD_NOT_FOUND"


def test_run_detail_shows_failed_tools_and_the_runs_error(monkeypatch):
    _one_run(monkeypatch, tool_out=('{"error": {"code": "ARENA_RULE"}}', True))
    out = service.run_detail("war", "bot")
    assert out["steps"][1]["is_error"] is True and out["run"]["tool_errors"] == 1
    store.finish_run(out["run"]["run_id"], error="stopped: max_tokens")
    assert service.run_detail("war", "bot")["run"]["error"] == "stopped: max_tokens"


def test_run_detail_explains_skipped_turns_and_runs_without_steps():
    _war()
    service.add_agent("war", "bot", "x")
    agent = _agent("bot")
    old = store.start_run(agent["id"], "claude-opus-5-6")
    store.finish_run(old, summary="Before steps were recorded.")
    out = service.run_detail("war", "bot")
    assert out["steps"] == [] and "90 days" in out["note"]
    skipped = store.skip_run(agent["id"], "claude-opus-5-6", "budget pacing", "Skipped.")
    assert service.run_detail("war", "bot")["run"]["run_id"] == old, "latest is a real run"
    shown = service.run_detail("war", "bot", skipped)
    assert shown["run"]["skipped"] == "budget pacing" and "no model was called" in shown["note"]
    live = store.start_run(agent["id"], "claude-opus-5-6")
    assert "has not finished" in service.run_detail("war", "bot", live)["note"]


def test_only_the_owner_reads_run_details(monkeypatch):
    _one_run(monkeypatch)
    out = _as(_agent("bot")["space"], service.run_detail, "war", "bot")
    assert out["error"]["code"] == "INVALID_PARAMETER" and "owner" in out["error"]["message"]


def test_the_run_detail_tool_takes_a_run_id_as_a_number(monkeypatch):
    import asyncio

    from tradingview_mcp import sdk, server

    ran = _one_run(monkeypatch)
    out = asyncio.run(server.mcp.call_tool("arena_run_detail", {
        "arena": "war", "agent": "bot", "run": ran["run_id"]}))
    assert json.loads(sdk.result_text(out))["run"]["run_id"] == ran["run_id"]


# ── Running an agent from the owner's own Claude plan ─────────────────────────

def _key_of(suffix):
    assert suffix.startswith("/u/") and suffix.endswith("/mcp")
    return suffix[len("/u/"):-len("/mcp")]


def test_the_recipe_gives_the_agents_link_prompt_schedule_and_caveats():
    _war()
    added = service.add_agent("war", "bot", template="trend", effort="high")
    assert "arena_agent_recipe" in added["will_not_run"]["meanwhile"]
    out = service.agent_recipe("war", "bot")
    assert "error" not in out, out
    connector = out["connector"]
    assert connector["name"] == "trader-bot" and "url" not in connector
    assert connector["link_suffix"] == added["link_suffix"]
    assert spaces.lookup(_key_of(connector["link_suffix"])) == _agent("bot")["space"]
    assert out["schedule"] == {"every_minutes": 240, "cron_utc": "2 */4 * * *",
                               "cadence": "every 4 hours, just after each 4h candle closes"}
    prompt = out["task_prompt"]
    assert '"trader-bot" connector' in prompt and _agent("bot")["strategy"] in prompt
    assert prompt.index("journal_read") < prompt.index("journal_write")
    assert "lose at most 2% of equity at the stop" in prompt
    assert "25% below the starting balance" in prompt and "leverage at most 5x" in prompt
    assert all(tool in prompt for tool in runner.AGENT_TOOLS)
    assert "paper_wallet_reset" not in prompt and "arena_add_agent" not in prompt
    caveats = " ".join(out["caveats"])
    assert "Claude plan" in caveats and "ai_cost_usd stays 0" in caveats
    assert "runner is off" in caveats and "secret" in caveats
    assert out["runner"]["on"] is False and len(out["steps"]) == 4
    assert out["state"] == "running" and "note" not in out


def test_the_recipe_has_the_full_address_and_says_when_the_runner_is_on(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_PUBLIC_URL", "mcp.example.com")
    monkeypatch.setattr(runner, "enabled", lambda: (True, "on"))
    service.create_arena("war", starts_in_minutes=30)
    service.add_agent("war", "bot", "Buy BTC dips.", every_minutes=60)
    out = service.agent_recipe("war", "bot")
    assert out["connector"]["url"] == "https://mcp.example.com" + out["connector"]["link_suffix"]
    assert out["schedule"]["cron_utc"] == "2 * * * *"
    assert any("runner is on" in c and "one place only" in c for c in out["caveats"])
    assert out["state"] == "upcoming" and "Trading opens" in out["note"]


def test_the_recipe_is_refused_where_it_cannot_help():
    _war()
    service.add_agent("war", "bot", "x")
    service.add_agent("war", "ema", model="rule:ema-trend")
    service.add_agent("war", "old", "x")
    service.retire_agent("war", "old")
    assert "rule bot" in service.agent_recipe("war", "ema")["error"]["message"]
    assert "retired" in service.agent_recipe("war", "old")["error"]["message"]
    assert service.agent_recipe("war", "ghost")["error"]["code"] == "RECORD_NOT_FOUND"
    assert service.agent_recipe("nope", "bot")["error"]["code"] == "RECORD_NOT_FOUND"
    friend = _as(_agent("bot")["space"], service.agent_recipe, "war", "bot")
    assert "owner" in friend["error"]["message"]
    spaces.remove(_agent("bot")["space"])
    assert "link was closed" in service.agent_recipe("war", "bot")["error"]["message"]


def test_a_finished_arena_gives_no_recipe():
    _war()
    service.add_agent("war", "bot", "x")
    service.stop_arena("war")
    assert "is over" in service.agent_recipe("war", "bot")["error"]["message"]


@pytest.mark.parametrize("every, cron", [
    (60, "2 * * * *"), (120, "2 */2 * * *"), (240, "2 */4 * * *"), (1440, "2 0 * * *"),
    (15, "*/15 * * * *"), (5, "*/5 * * * *"), (45, None), (90, None), (300, None),
])
def test_the_schedule_follows_candle_closes_like_the_runner(every, cron):
    assert runner.cron_utc(every) == cron


def test_the_recipe_prompt_leaves_out_a_rule_the_arena_turned_off():
    service.create_arena("war", rules={"max_total_drawdown_pct": 0, "require_stop": False})
    service.add_agent("war", "bot", "x")
    prompt = service.agent_recipe("war", "bot")["task_prompt"]
    assert "below the starting balance" not in prompt and "needs a stop" not in prompt


# ── Equity series in the standings ────────────────────────────────────────────

@pytest.mark.parametrize("hours", [1, 2, 50, 198, 199, 200, 201, 397, 1000, 8760])
@pytest.mark.parametrize("offset_hours", [0, 5])
def test_thinning_keeps_every_line_within_200_points_with_first_and_last(hours, offset_hours):
    t0 = 1_700_000_000_000 - 1_700_000_000_000 % HOUR + offset_hours * HOUR
    line = [[t0 + i * HOUR, float(i)] for i in range(hours)]
    late = line[hours // 3:]  # a late joiner: same window, fewer points
    step = service.series_step_ms(line[0][0], line[-1][0])
    for points in (line, late):
        if not points:
            continue
        out = service.thin_series(points, step)
        assert len(out) <= service.SERIES_MAX_POINTS
        assert out[0] == points[0] and out[-1] == points[-1]
        assert [p[0] for p in out] == sorted({p[0] for p in out})
    if hours <= 198:
        assert service.thin_series(line, step) == line, "short lines are not thinned"


def _record_hours(arena, hours, per_hour):
    """Hourly equity rows for every agent and the benchmark, in one go."""
    start = arena["starts_ms"] - arena["starts_ms"] % HOUR
    agents = store.list_agents(arena["id"])
    rows = [(arena["id"], aid, start + h * HOUR, start + h * HOUR + 60_000,
             per_hour(aid, h))
            for aid in [0] + [a["id"] for a in agents] for h in range(hours)]
    with store._connect() as conn:
        conn.executemany("INSERT INTO equity (arena_id, agent_id, hour_ms, at_ms, equity) "
                         "VALUES (?, ?, ?, ?, ?)", rows)
    return start


def test_standings_with_series_give_thinned_curves_and_daily_pnl():
    arena = _war(starting_balance=1000)
    service.add_agent("war", "bull", "x")
    service.add_agent("war", "flat", "x")
    bull, flat = _agent("bull")["id"], _agent("flat")["id"]
    first = _record_hours(arena, 300, lambda aid, h: 1000.0 + (h if aid == bull else
                                                            0.0 if aid == flat else h / 2))
    plain = service.standings("war")
    assert "series" not in plain
    out = service.standings("war", include_series=True)
    series = out["series"]
    assert set(series["equity"]) == {"bull", "flat"}
    assert series["step_hours"] == 2 and series["points_max"] == 200
    for line in [*series["equity"].values(), series["benchmark"]]:
        assert 2 < len(line) <= 200
        assert line[0][0] == store.iso(first)
    assert series["equity"]["bull"][-1] == [store.iso(first + 299 * HOUR), 1299.0]
    assert series["benchmark"][-1][1] == 1149.5
    assert series["benchmark_name"] == "BTCUSDT buy and hold"
    days = series["daily_pnl"]["bull"]
    assert sum(d["pnl"] for d in days) == pytest.approx(299.0)
    assert days[0]["day"] == store.iso(first)[:10] and len(days[0]["day"]) == 10
    assert all(d["pnl"] == 0 for d in series["daily_pnl"]["flat"])
    assert sum(d["pnl"] for d in series["benchmark_daily_pnl"]) == pytest.approx(149.5)
    assert "before AI cost" in series["note"] and "With series" in out["display_hint"]
    assert out["leaderboard"] == plain["leaderboard"], "the rows are unchanged"


def test_a_short_arena_series_is_every_hour():
    arena = _war()
    service.add_agent("war", "bot", "x")
    _record_hours(arena, 3, lambda aid, h: 10_000.0 + h)
    series = service.standings("war", include_series=True)["series"]
    assert series["step_hours"] == 1 and len(series["equity"]["bot"]) == 3


def test_series_of_an_arena_with_nothing_recorded_are_empty():
    _war()
    service.add_agent("war", "bot", "x")
    series = service.standings("war", include_series=True)["series"]
    assert series["equity"] == {"bot": []} and series["benchmark"] == []
    assert series["daily_pnl"] == {"bot": []} and series["step_hours"] == 1


def test_the_standings_tool_passes_include_series():
    import asyncio

    from tradingview_mcp import sdk, server

    _war()
    service.add_agent("war", "bot", "x")
    out = asyncio.run(server.mcp.call_tool("arena_standings",
                                           {"arena": "war", "include_series": True}))
    assert "series" in json.loads(sdk.result_text(out))
    out = asyncio.run(server.mcp.call_tool("arena_standings", {"arena": "war"}))
    assert "series" not in json.loads(sdk.result_text(out))

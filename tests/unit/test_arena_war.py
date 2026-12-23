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

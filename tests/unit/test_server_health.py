"""The server's own health: /health, server_status, the access log. Offline.

What matters:
  * /health always answers 200, and says "degraded" with the reason when the
    arena recorder or runner stopped making passes (and never the details);
  * server_status gives the owner the build, uptime, memory, disk and loops;
  * an address carrying a secret key never reaches the access log;
  * the new arena parameters and tools are on the MCP surface.
"""
import json
import logging

import httpx
import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import journal, recorder, service, store
from tradingview_mcp.core.services import paper_store as wallet_store

HOUR = 3_600_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_AGENTS",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "TRADINGVIEW_MCP_PUBLIC_URL", "TRADINGVIEW_MCP_BUILD_SHA"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()
    # An agent added to a running arena keeps BTC's price: never the live feed.
    monkeypatch.setattr(recorder, "_benchmark_price", lambda symbol: 100.0)
    yield tmp_path
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()


def as_space(space, fn, *args, **kwargs):
    import contextvars

    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


def _arena(name="war"):
    assert "created" in service.create_arena(name)
    return store.get_arena(name)


def _agent(arena="war", name="bot"):
    assert "agent" in service.add_agent(arena, name, "trend on BTC")


# ── The MCP surface ───────────────────────────────────────────────────────────

def test_the_tool_passes_the_drawdown_rule_and_force():
    import asyncio

    from tradingview_mcp import server

    props = {t.name: t.parameters["properties"]
             for t in server.mcp._tool_manager.list_tools()}
    assert "max_total_drawdown_pct" in props["arena_create"]
    assert props["arena_add_agent"]["force"]["default"] is False
    for name in ("arena_pause", "arena_resume", "arena_agent", "server_status"):
        assert name in props, name
    out = asyncio.run(server.mcp.call_tool(
        "arena_create", {"name": "viaapi", "max_total_drawdown_pct": 12}))
    from tradingview_mcp import sdk
    assert json.loads(sdk.result_text(out))["created"]["rules"]["max_total_drawdown_pct"] == 12.0


def test_the_tool_refuses_a_yes_no_drawdown_rule():
    # Lax number parsing reads true as 1.0: a 1% halt on every agent.
    import asyncio

    from tradingview_mcp import sdk, server

    schema = next(t.parameters for t in server.mcp._tool_manager.list_tools()
                  if t.name == "arena_create")["properties"]["max_total_drawdown_pct"]
    assert "number" in json.dumps(schema) and "boolean" not in json.dumps(schema)
    with pytest.raises(Exception) as refused:
        asyncio.run(server.mcp.call_tool(
            "arena_create", {"name": "yesno", "max_total_drawdown_pct": True}))
    assert "not true or false" in str(refused.value)
    assert store.get_arena("yesno") is None
    out = asyncio.run(server.mcp.call_tool(
        "arena_create", {"name": "zero", "max_total_drawdown_pct": 0}))
    assert json.loads(sdk.result_text(out))["created"]["rules"]["max_total_drawdown_pct"] is None


# ── /health ───────────────────────────────────────────────────────────────────

async def _get(path):
    from tradingview_mcp import sdk, server

    app = sdk.http_app(server.mcp, host="127.0.0.1", stateless=True, security=None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
        return await c.get(path)


@pytest.mark.asyncio
async def test_health_reports_the_build_and_a_stall_but_stays_200(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_BUILD_SHA", "abc1234")
    ok = await _get("/health")
    assert ok.status_code == 200
    assert ok.json()["status"] == "ok" and ok.json()["build"] == "abc1234"

    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * HOUR)
    _arena()
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 5 * HOUR))
    store.set_setting("heartbeat-runner", str(store.now_ms()))
    bad = await _get("/health")
    assert bad.status_code == 200, "the deploy rolls back only on no answer"
    body = bad.json()
    assert body["status"] == "degraded"
    assert body["heartbeats"]["recorder"]["stale"] is True
    assert body["problems"] == ["arena recorder has not made a pass in time"]


def test_health_survives_an_unreadable_arena_store(monkeypatch):
    from tradingview_mcp import server

    def boom(*a, **k):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(service, "heartbeat_state", boom)
    out = server.health_report()
    assert out["status"] == "degraded" and "RuntimeError" in out["problems"][0]
    assert "disk gone" not in json.dumps(out), "no details on a public endpoint"


# ── server_status ─────────────────────────────────────────────────────────────

def test_server_status_is_for_the_owner(monkeypatch):
    from tradingview_mcp import server

    monkeypatch.setenv("TRADINGVIEW_MCP_BUILD_SHA", "abc1234")
    _arena()
    _agent()
    out = server.server_status_report()
    assert out["build"] == "abc1234" and out["uptime_hours"] >= 0
    assert out["arenas"] == {"total": 1, "running": ["war"], "agents_in_running_arenas": 1}
    assert out["agent_runner"]["on"] is False and "budget" in out["agent_runner"]
    assert set(out["heartbeats"]) == {"recorder", "runner"}
    assert out["disk_where_data_is_kept"]["free_gb"] > 0
    assert "rss_mb" in out["memory"]
    assert isinstance(out["market_data_cache_entries"], int)
    json.dumps(out, allow_nan=False)
    spaces.add("friend")
    assert as_space("friend", server.server_status_report)["error"]["code"] == \
        "INVALID_PARAMETER"


def test_server_status_without_a_build_says_so():
    from tradingview_mcp import server

    assert "not set" in server.server_status_report()["build"]


# ── The access log ────────────────────────────────────────────────────────────

def _access(path):
    return logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1,
                             '%s - "%s %s HTTP/%s" %d',
                             ("1.2.3.4:5", "GET", path, "1.1", 200), None)


def test_addresses_carrying_a_key_never_reach_the_access_log():
    from tradingview_mcp import server

    f = server.SecretPathLogFilter()
    assert f.filter(_access("/arena/SECRETKEY/data?a=war")) is False
    assert f.filter(_access("/arena/SECRETKEY")) is False
    assert f.filter(_access("/u/SECRETKEY/mcp")) is False
    assert f.filter(_access("/mcp")) is True
    assert f.filter(_access("/health")) is True


def test_the_filter_is_attached_once():
    from tradingview_mcp import server

    logger = logging.getLogger("uvicorn.access")
    before = list(logger.filters)
    try:
        server.quiet_secret_paths()
        server.quiet_secret_paths()
        mine = [f for f in logger.filters if isinstance(f, server.SecretPathLogFilter)]
        assert len(mine) == 1
    finally:
        logger.filters[:] = before

"""Every tool an arena agent may call must exist on the server, and none of
them may be one that changes arena settings or another wallet."""
import asyncio

from tradingview_mcp import server
from tradingview_mcp.core.arena import runner


def _names():
    return {t.name for t in asyncio.run(server.mcp.list_tools())}


def test_every_agent_tool_is_registered():
    missing = [t for t in runner.AGENT_TOOLS if t not in _names()]
    assert not missing, missing


def test_the_new_context_tools_are_offered_to_agents():
    for name in ("polymarket_crypto_odds", "social_sentiment", "crypto_headlines",
                 "options_snapshot", "stablecoin_flows", "btc_dominance_trend"):
        assert name in runner.AGENT_TOOLS, name


def test_no_owner_or_admin_tool_is_offered_to_agents():
    banned = {"arena_create", "arena_quickstart", "arena_add_agent", "arena_stop",
              "arena_pause", "arena_resume", "arena_retire_agent", "arena_run_agent",
              "arena_run_detail", "arena_agent_recipe", "paper_wallet_reset",
              "paper_copy_trader", "server_status", "alert_create"}
    assert not banned & set(runner.AGENT_TOOLS)

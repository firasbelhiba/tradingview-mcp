"""The arena dashboard. Offline.

What matters: the page and its data answer only with the right key (any
other address looks like nothing is there), the data is valid JSON even with
no losses yet, and it carries everything the page draws.
"""
import contextvars
import json

import httpx
import pytest

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import dashboard, journal, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as wallet_store
from tradingview_mcp.core.services import paper_trading_service as svc


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("TRADINGVIEW_MCP_PAPER_DB", raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    yield
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()


def _war():
    service.create_arena("war", starting_balance=10_000, title="December war")
    service.add_agent("war", "alpha", "trend")
    service.add_agent("war", "beta", "mean reversion")
    arena = store.get_arena("war")
    alpha = store.agent_by_name(arena["id"], "alpha")
    now = store.now_ms()
    for h, (a, b, bench) in enumerate([(10_000, 10_000, 10_000),
                                       (10_200, 9_900, 10_100)]):
        at = now - (1 - h) * 3_600_000
        store.record_equity(arena["id"], alpha["id"], at, a)
        store.record_equity(arena["id"], alpha["id"] + 1, at, b)
        store.record_equity(arena["id"], 0, at, bench, price=100 + h)

    def trade():
        spaces.CURRENT.set(alpha["space"])
        svc.open_trade("BTCUSDT", "long", 1000.0, stop_loss=95.0,
                       note="higher low on the 4h")
    contextvars.Context().run(trade)
    run = store.start_run(alpha["id"], "claude-sonnet-5-6")
    store.finish_run(run, input_tokens=1000, output_tokens=200, tool_calls=4,
                     summary="opened a long")
    return arena


async def _get(path):
    from tradingview_mcp import sdk, server

    app = sdk.http_app(server.mcp, host="127.0.0.1", stateless=True,
                       security=None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://127.0.0.1") as client:
        return await client.get(path)


def test_the_key_is_required():
    assert dashboard.key_ok("anything") is False, "no arena store yet"
    _war()
    key = store.dashboard_key()
    assert dashboard.key_ok(key) is True
    assert dashboard.key_ok(key[:-1] + ("y" if key[-1] == "x" else "x")) is False
    assert store.dashboard_key() == key, "made once, then stable"


def test_the_data_carries_everything_the_page_draws():
    _war()
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)  # what the web response requires
    assert d["arena"]["title"] == "December war"
    assert [r["agent"] for r in d["leaderboard"]] == ["alpha", "beta"]
    assert len(d["series"]["alpha"]) == 2 and len(d["benchmark_series"]) == 2
    assert d["daily_pnl"]["alpha"][-1]["pnl"] == pytest.approx(200)
    assert d["trades"][0]["reasoning"] == "higher low on the 4h"
    alpha = next(a for a in d["agents"] if a["name"] == "alpha")
    assert alpha["runs"][0]["tokens"] == 1200


def test_no_arena_is_said_plainly():
    assert dashboard.data()["arenas"] == []


def test_the_owner_tools_reveal_the_address():
    out = service.create_arena("war")
    assert out["dashboard_path"] == f"/arena/{store.dashboard_key()}"
    assert service.list_arenas()["dashboard_path"] == out["dashboard_path"]

    def as_friend():
        spaces.CURRENT.set("friend")
        return service.list_arenas()
    assert "dashboard_path" not in contextvars.Context().run(as_friend)


@pytest.mark.asyncio
async def test_the_page_and_data_are_served_with_the_key():
    _war()
    key = store.dashboard_key()
    page = await _get(f"/arena/{key}")
    assert page.status_code == 200 and "<title>Arena</title>" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    data = await _get(f"/arena/{key}/data?a=war")
    assert data.status_code == 200 and data.json()["arena"]["name"] == "war"


@pytest.mark.asyncio
async def test_a_wrong_key_looks_like_nothing_is_there():
    _war()
    assert (await _get("/arena/wrong")).status_code == 404
    assert (await _get("/arena/wrong/data")).status_code == 404


@pytest.mark.asyncio
async def test_a_non_ascii_key_is_a_404_not_a_500():
    _war()
    assert dashboard.key_ok("é") is False
    assert dashboard.key_ok(store.dashboard_key() + "é") is False
    assert (await _get("/arena/%C3%A9")).status_code == 404
    assert (await _get("/arena/%C3%A9/data")).status_code == 404


def test_the_dashboard_says_whether_agents_run_and_what_they_spent():
    service.create_arena("war")
    out = dashboard.data("war")
    assert out["runner"]["on"] is False and "TRADINGVIEW_MCP_AGENTS" in out["runner"]["reason"]
    assert out["runner"]["spent_today_usd"] == 0 and out["runner"]["daily_cap_usd"] == 10.0
    assert "AI spend today" in dashboard.page()


def test_the_dashboard_shows_what_each_agent_wrote_in_its_journal():
    _war()
    alpha = store.agent_by_name(store.get_arena("war")["id"], "alpha")
    for kind, sym, text in [("thesis", "BTC", "old view"),
                            ("thesis", "BTC", "4h uptrend holds above 47k"),
                            ("plan", None, "<script>alert(1)</script> wait for a retest"),
                            ("lesson", None, "stop was too tight"),
                            ("note", None, "not shown")]:
        service.in_space(alpha["space"], journal.write, text, kind, sym)
    agents = {a["name"]: a for a in dashboard.data("war")["agents"]}
    j = agents["alpha"]["journal"]
    assert [t["text"] for t in j["theses"]] == ["4h uptrend holds above 47k"]
    assert j["plan"]["text"].endswith("wait for a retest")
    assert [l["text"] for l in j["lessons"]] == ["stop was too tight"]
    assert agents["beta"]["journal"] == {"theses": [], "plan": None, "lessons": []}
    page = dashboard.page()
    assert "journalHtml" in page and "esc(n.text)" in page, "agent text is escaped"

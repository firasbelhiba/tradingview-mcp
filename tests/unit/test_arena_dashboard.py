"""The arena dashboard. Offline.

What matters: the page and its data answer only with the right key (any
other address looks like nothing is there), the data is valid JSON even with
no losses yet, and it carries everything the page draws.
"""
import contextvars
import json
import re
import shutil
import subprocess
import threading
import time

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
    monkeypatch.delenv("TRADINGVIEW_MCP_ARENA_TICK_MINUTES", raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for mod in (wallet_store, store, journal):
        mod._initialised.clear()
    dashboard._marks.clear()
    dashboard._inflight.clear()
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


# ── Is the data still being recorded? ─────────────────────────────────────────

def _running_since(hours):
    service.create_arena("war", starting_balance=10_000)
    service.add_agent("war", "alpha", "trend")
    service.add_agent("war", "beta", "range")
    arena = store.get_arena("war")
    store.update_arena(arena["id"], starts_ms=store.now_ms() - int(hours * 3_600_000))
    for agent in store.list_agents(arena["id"]):
        store.update_agent(agent["id"], created_ms=store.now_ms() - int(hours * 3_600_000))
    return store.get_arena("war")


def _record(arena, name_or_zero, minutes_ago, equity=10_000):
    agent_id = (0 if name_or_zero == 0
                else store.agent_by_name(arena["id"], name_or_zero)["id"])
    store.record_equity(arena["id"], agent_id,
                        store.now_ms() - int(minutes_ago * 60_000), equity)


def test_fresh_data_is_not_called_stale():
    arena = _running_since(5)
    for who in ("alpha", "beta", 0):
        _record(arena, who, 3)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 60_000))
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is False and f["reasons"] == [] and f["lagging"] == []
    assert f["newest_value_at"] is not None and f["recorder_ran_at"] is not None


def test_a_silent_recorder_makes_the_data_stale():
    arena = _running_since(5)
    for who in ("alpha", "beta", 0):
        _record(arena, who, 3)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 40 * 60_000))
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is True
    assert "recorder last ran 40 min ago" in f["reasons"][0]


def test_an_old_newest_value_makes_the_data_stale():
    arena = _running_since(5)
    for who in ("alpha", "beta", 0):
        _record(arena, who, 150)
    f = dashboard.data("war")["freshness"]  # no heartbeat stored: old server
    assert f["stale"] is True
    assert f["reasons"] == ["the newest value is 2 h 30 min old"]


def test_a_running_arena_with_nothing_recorded_after_hours_is_stale():
    _running_since(3)
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is True and "nothing recorded" in f["reasons"][0]
    assert f["newest_value_at"] is None


def test_one_frozen_series_is_named_without_calling_everything_stale():
    arena = _running_since(5)
    _record(arena, "alpha", 3)
    _record(arena, "beta", 200)
    f = dashboard.data("war")["freshness"]  # the BTC price never came in
    assert f["stale"] is False
    assert f["lagging"] == ["beta", "BTC buy & hold"]


def test_values_that_stop_while_the_recorder_still_beats_are_stale_after_a_few_ticks():
    """The price feed fails, the recorder thread lives: its heartbeat stays
    fresh but no new values come in. A few ticks (15 min at the default 5),
    not 2 h, before the page says so."""
    arena = _running_since(10)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 60_000))
    for who in ("alpha", "beta", 0):
        _record(arena, who, 20)
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is True and f["reasons"] == ["the newest value is 20 min old"]
    assert f["lagging"] == ["alpha", "beta", "BTC buy & hold"]
    assert f["stale_after_minutes"] == 15
    for who in ("alpha", "beta", 0):
        _record(arena, who, 10)
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is False and f["lagging"] == []


def test_a_flat_agent_still_recorded_does_not_hide_the_frozen_ones():
    arena = _running_since(10)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 60_000))
    _record(arena, "alpha", 2)   # flat: valued without a price
    _record(arena, "beta", 25)   # holds a coin the feed cannot price
    _record(arena, 0, 25)
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is False
    assert f["lagging"] == ["beta", "BTC buy & hold"]


def test_the_value_limit_follows_the_recorder_tick(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_ARENA_TICK_MINUTES", "60")
    arena = _running_since(10)
    for who in ("alpha", "beta", 0):
        _record(arena, who, 100)
    f = dashboard.data("war")["freshness"]
    assert f["stale_after_minutes"] == 180 and f["stale"] is False and f["lagging"] == []
    assert dashboard.stale_after_ms(1) == 15 * 60_000, "never under 15 min"


def test_a_new_arena_gets_its_grace_before_nothing_recorded_is_stale():
    _running_since(1)
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is False and f["reasons"] == []


def test_a_finished_arena_is_never_stale():
    arena = _running_since(30)
    for who in ("alpha", "beta", 0):
        _record(arena, who, 600)
    store.update_arena(arena["id"], stopped_ms=store.now_ms() - 590 * 60_000)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 600 * 60_000))
    f = dashboard.data("war")["freshness"]
    assert f["stale"] is False and f["lagging"] == []


def test_the_page_shows_the_stale_badge_and_the_newest_value():
    page = dashboard.page()
    assert 'id="stale"' in page and "data stale" in page
    assert "Newest value" in page and "f.reasons" in page
    assert "over 2 h" not in page and "f.stale_after_minutes" in page


def test_paused_flags_reach_the_page():
    _running_since(1)
    arena = store.get_arena("war")
    assert dashboard.data("war")["paused"] == {"all": False, "arena": False}
    store.set_setting("paused-all", "1")
    store.set_setting(f"paused-arena-{arena['id']}", "1")
    assert dashboard.data("war")["paused"] == {"all": True, "arena": True}
    store.set_setting("paused-all", "")
    assert dashboard.data("war")["paused"]["all"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_script_parses(tmp_path):
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    path = tmp_path / "page.js"
    path.write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ── Open positions at live prices ─────────────────────────────────────────────

def _marks_at(monkeypatch, prices, calls=None):
    """Live prices by symbol; a missing symbol has no price."""
    def mark(symbol, market):
        if calls is not None:
            calls.append(symbol)
        if symbol not in prices:
            raise RuntimeError(f"no price for {symbol}")
        return prices[symbol], "test"
    monkeypatch.setattr(svc.px, "mark_price", mark)


def test_open_positions_are_marked_with_unrealised_pnl_and_room_to_stop(monkeypatch):
    _war()
    _marks_at(monkeypatch, {"BTCUSDT": 110.0})
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)
    [row] = d["open_positions"]
    assert row["agent"] == "alpha" and row["symbol"] == "BTCUSDT" and row["side"] == "long"
    assert row["entry_price"] == pytest.approx(100.0) and row["mark"] == 110.0
    qty = row["notional"] / row["entry_price"]
    assert row["unrealised_pnl"] == pytest.approx(10 * qty, abs=0.01)
    assert row["unrealised_pct_of_margin"] == pytest.approx(
        10 * qty / row["margin"] * 100, abs=0.01)
    assert row["to_stop_pct"] == pytest.approx((110 - 95) / 110 * 100, abs=0.01)
    assert row["to_target_pct"] is None and row["held_minutes"] == 0
    assert d["unpriced_positions"] == 0


def test_a_short_is_measured_from_its_own_side():
    p = {"id": 7, "symbol": "ETHUSDT", "side": "short", "market": "futures",
         "notional": 200.0, "leverage": 2.0, "margin": 100.0, "quantity": 2.0,
         "entry_price": 100.0, "stop_loss": 105.0, "take_profit": 80.0,
         "initial_stop": 105.0, "opened_at": "x", "opened_ms": 0}
    row = dashboard.open_position("beta", p, 90 * 60_000, (90.0, None))
    assert row["unrealised_pnl"] == pytest.approx(20.0)
    assert row["unrealised_pct_of_margin"] == pytest.approx(20.0)
    assert row["to_stop_pct"] == pytest.approx(16.67)
    assert row["to_target_pct"] == pytest.approx(11.11)
    assert row["r_multiple"] == pytest.approx(2.0)
    assert row["held_minutes"] == 90


def test_a_position_past_its_stop_shows_negative_room():
    p = {"id": 1, "symbol": "BTCUSDT", "side": "long", "market": "spot",
         "notional": 100.0, "leverage": 1.0, "margin": 100.0, "quantity": 1.0,
         "entry_price": 100.0, "stop_loss": 95.0, "take_profit": None,
         "opened_at": "x", "opened_ms": 0}
    row = dashboard.open_position("a", p, 0, (90.0, None))
    assert row["to_stop_pct"] < 0 and row["r_multiple"] is None
    unpriced = dashboard.open_position("a", p, 0, (None, "no live price: down"))
    assert unpriced["mark"] is None and unpriced["price_error"] == "no live price: down"
    assert unpriced["unrealised_pnl"] is None and unpriced["to_stop_pct"] is None


def test_a_position_without_a_price_is_listed_not_hidden(monkeypatch):
    _war()
    _marks_at(monkeypatch, {})
    d = dashboard.data("war")
    [row] = d["open_positions"]
    assert row["mark"] is None and row["unrealised_pnl"] is None
    assert "no live price" in row["price_error"]
    assert d["unpriced_positions"] == 1
    assert d["leaderboard"], "the rest of the page still loads"


def test_marks_are_cached_briefly_and_failures_too(monkeypatch):
    _war()
    calls = []
    _marks_at(monkeypatch, {"BTCUSDT": 101.0}, calls)
    dashboard.data("war")
    dashboard.data("war")
    assert calls.count("BTCUSDT") == 1, "the second refresh reuses the mark"
    dashboard._marks.clear()
    _marks_at(monkeypatch, {}, calls)
    dashboard.data("war")
    dashboard.data("war")
    assert calls.count("BTCUSDT") == 2, "a failure is not retried on every refresh"


def test_marks_expire(monkeypatch):
    _war()
    calls = []
    _marks_at(monkeypatch, {"BTCUSDT": 101.0}, calls)
    monkeypatch.setattr(dashboard, "MARK_TTL_S", -1.0)
    dashboard.data("war")
    dashboard.data("war")
    assert calls.count("BTCUSDT") == 2


def _wait_for_fetches(timeout=5.0):
    end = time.monotonic() + timeout
    while dashboard._inflight and time.monotonic() < end:
        time.sleep(0.01)
    assert not dashboard._inflight, "a price fetch never finished"


def test_one_hung_price_fetch_cannot_hold_the_page_past_its_budget(monkeypatch):
    """The feed is down and one fetch hangs (the real one retries for up to
    minutes): the page still answers within its budget, says the position
    was not priced this time, and starts no second fetch on the next
    refresh. When the hung fetch ends, its price serves the next refresh."""
    _war()
    release = threading.Event()
    calls = []

    def hung(symbol, market):
        calls.append(symbol)
        release.wait(20)
        return 123.0, "test"
    monkeypatch.setattr(svc.px, "mark_price", hung)
    monkeypatch.setattr(dashboard, "MARK_BUDGET_S", 0.3)
    try:
        started = time.monotonic()
        [row] = dashboard.data("war")["open_positions"]
        assert time.monotonic() - started < 5, "the page did not wait for the hung fetch"
        assert row["mark"] is None and row["price_error"] == dashboard.SLOW_FEED
        [row] = dashboard.data("war")["open_positions"]
        assert row["mark"] is None and calls == ["BTCUSDT"], "one fetch per coin at a time"
    finally:
        release.set()
    _wait_for_fetches()
    [row] = dashboard.data("war")["open_positions"]
    assert row["mark"] == 123.0 and calls == ["BTCUSDT"], "the late price was kept"


def test_marks_for_different_coins_are_fetched_at_the_same_time(monkeypatch):
    calls = []

    def slow(symbol, market):
        calls.append(symbol)
        time.sleep(0.5)
        return 50.0, "test"
    monkeypatch.setattr(svc.px, "mark_price", slow)
    keys = [(s, "futures") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")]
    started = time.monotonic()
    out = dashboard.marks(keys + keys[:1], 3.0)
    took = time.monotonic() - started
    assert all(out[k] == (50.0, None) for k in keys)
    assert sorted(calls) == sorted(s for s, _ in keys), "each coin once"
    assert took < 1.6, f"one after the other would take 2 s; took {took:.2f} s"


def test_no_more_than_a_few_fetches_run_at_once(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(svc.px, "mark_price", lambda s, m: (release.wait(20), (1.0, "t"))[1])
    monkeypatch.setattr(dashboard, "MARK_THREADS", 2)
    keys = [(f"C{i}USDT", "spot") for i in range(4)]
    try:
        out = dashboard.marks(keys, 0.1)
        assert len(dashboard._inflight) == 2
        assert all(v == (None, dashboard.SLOW_FEED) for v in out.values())
    finally:
        release.set()
    _wait_for_fetches()


def test_the_page_has_the_open_positions_panel():
    page = dashboard.page()
    assert "Open positions" in page and "function openPositions" in page
    assert "no price" in page and "esc(r.price_error)" in page


# ── The trade feed ────────────────────────────────────────────────────────────

def _more_trades(arena, symbols):
    alpha = store.agent_by_name(arena["id"], "alpha")

    def trade():
        spaces.CURRENT.set(alpha["space"])
        for sym in symbols:
            out = svc.open_trade(sym, "long", 500.0, stop_loss=95.0, note=f"why {sym}")
            assert "error" not in out, out
    contextvars.Context().run(trade)


def test_the_feed_says_how_many_trades_there_are_and_can_send_more():
    arena = _war()
    _more_trades(arena, ["ETHUSDT", "SOLUSDT"])
    d = dashboard.data("war")
    assert d["trades_total"] == 3 and d["trades_limit"] == 100 and len(d["trades"]) == 3
    few = dashboard.data("war", trades="2")
    assert few["trades_total"] == 3 and len(few["trades"]) == 2
    assert [t["symbol"] for t in few["trades"]] == ["SOLUSDT", "ETHUSDT"], "newest first"


def test_the_trades_parameter_is_bounded():
    assert dashboard.trades_limit(None) == dashboard.TRADES_SHOWN
    assert dashboard.trades_limit("lots") == dashboard.TRADES_SHOWN
    assert dashboard.trades_limit("0") == 1
    assert dashboard.trades_limit("999999") == dashboard.TRADES_MAX
    assert dashboard.trades_limit(300) == 300


def _position(**extra):
    base = {"id": 3, "symbol": "BTCUSDT", "side": "long", "market": "futures",
            "leverage": 2.0, "notional": 1000.0, "entry_price": 100.0,
            "stop_loss": 99.0, "take_profit": 110.0, "status": "closed",
            "exit_price": 99.0, "close_reason": "manual", "realised_pnl": -10.0,
            "opened_at": "2026-12-20T10:00:00+00:00", "opened_ms": 1,
            "closed_at": "2026-12-20T12:00:00+00:00", "closed_ms": 2, "note": "why"}
    return {**base, **extra}


def test_a_closed_trade_carries_its_exit_note_when_the_wallet_has_one():
    row = dashboard.trade_row("alpha", _position(close_note="trend broke on the 1h",
                                                 initial_stop=95.0))
    assert row["close_note"] == "trend broke on the 1h" and row["initial_stop"] == 95.0
    assert row["closed_ms"] == 2
    old = dashboard.trade_row("alpha", _position())  # a wallet from before the column
    assert old["close_note"] is None and old["initial_stop"] is None


def test_long_reasoning_is_cut_for_the_page():
    row = dashboard.trade_row("alpha", _position(note="x" * 5000))
    assert len(row["reasoning"]) == dashboard.REASONING_MAX + 1
    assert row["reasoning"].endswith("…")


def test_the_page_shows_counts_more_and_exit_notes():
    page = dashboard.page()
    assert "${fmt(shown, 0)} of ${fmt(total, 0)} trades" in page
    assert "data-more" in page and "esc(t.close_note)" in page
    assert f"TRADES_MAX = {dashboard.TRADES_MAX};" in page, "the page knows the server's cap"
    assert '.replace(/\\.?0+$/' not in page, "prices are not trimmed with a regex"


@pytest.mark.asyncio
async def test_the_data_route_passes_the_trades_count():
    arena = _war()
    _more_trades(arena, ["ETHUSDT"])
    key = store.dashboard_key()
    out = (await _get(f"/arena/{key}/data?a=war&trades=1")).json()
    assert len(out["trades"]) == 1 and out["trades_total"] == 2


# ── Charts: drawdown, and long arenas ─────────────────────────────────────────

def test_drawdown_is_the_fall_from_the_running_peak():
    pts = [[1, 10_100.0], [2, 9_999.0], [3, 10_200.0], [4, 9_180.0]]
    assert dashboard.drawdown(pts, 10_000.0) == [[1, 0.0], [2, -1.0], [3, 0.0], [4, -10.0]]
    assert dashboard.drawdown([[1, 9_000.0]], 10_000.0) == [[1, -10.0]], "peak starts at the balance"


def test_short_series_are_sent_whole():
    h = 3_600_000
    assert dashboard.chart_step_ms(0, 500 * h) == h
    pts = [[i * h, float(i)] for i in range(500)]
    assert dashboard.thin(pts, h) is pts


def test_a_year_of_hours_is_thinned_to_about_600_points_keeping_the_extremes():
    h = 3_600_000
    n = 8_761
    step = dashboard.chart_step_ms(0, (n - 1) * h)
    assert step % h == 0 and step > h
    pts = [[i * h, 10_000.0 + (i % 50)] for i in range(n)]
    pts[4_321][1] = 5_000.0  # one deep hour in the middle
    thinned = dashboard.thin(pts, step)
    assert len(thinned) <= dashboard.MAX_POINTS + 2
    assert thinned[0] == pts[0] and thinned[-1] == pts[-1]
    dd = dashboard.thin(dashboard.drawdown(pts, 10_000.0), step, deepest=True)
    assert len(dd) <= dashboard.MAX_POINTS + 2
    assert min(v for _, v in dd) == min(v for _, v in dashboard.drawdown(pts, 10_000.0))


def test_a_long_arena_sends_thinned_aligned_series_and_drawdowns():
    service.create_arena("war", starting_balance=10_000, days=None)
    service.add_agent("war", "alpha", "trend")
    arena = store.get_arena("war")
    alpha = store.agent_by_name(arena["id"], "alpha")
    h = 3_600_000
    first = (store.now_ms() // h - 1999) * h
    rows = []
    for i in range(2000):
        rows.append((arena["id"], alpha["id"], first + i * h, first + i * h,
                     9_000.0 if i == 1234 else 10_000.0 + i))
        rows.append((arena["id"], 0, first + i * h, first + i * h, 10_000.0 - i))
    with store._connect() as conn:  # one transaction: 4,000 rows
        conn.executemany("INSERT INTO equity (arena_id, agent_id, hour_ms, at_ms, equity) "
                         "VALUES (?, ?, ?, ?, ?)", rows)
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)
    assert d["chart_step_hours"] == 4
    assert len(d["series"]["alpha"]) <= dashboard.MAX_POINTS + 2
    assert len(d["benchmark_series"]) <= dashboard.MAX_POINTS + 2
    assert d["series"]["alpha"][-1] == [first + 1999 * h, 11_999.0]
    assert min(v for _, v in d["drawdown_series"]["alpha"]) == pytest.approx(
        (9_000 / 11_233 - 1) * 100, abs=0.01), "the one deep hour survives thinning"
    assert d["benchmark_drawdown"][-1][1] == pytest.approx((8_001 / 10_000 - 1) * 100, abs=0.01)
    assert d["daily_pnl"]["alpha"], "the P&L tables still use every hour"


def test_the_chart_finds_its_range_with_a_loop_not_a_spread():
    page = dashboard.page()
    assert "Math.min(..." not in page and "Math.max(..." not in page
    assert "function extent" in page and "function ddChart" in page
    assert "Drawdown from peak" in page


# ── Leaderboard ───────────────────────────────────────────────────────────────

def test_return_and_vs_btc_come_right_after_the_name():
    page = dashboard.page()
    assert "<th>Agent</th><th>Return</th><th>vs hold BTC</th><th>Equity</th>" in page
    assert "table.board td.agent { white-space: normal" in page, "the edge read wraps"


def test_on_a_phone_each_agent_becomes_a_card():
    page = dashboard.page()
    assert "@media (max-width: 700px)" in page
    assert 'table class="board stack"' in page and "attr(data-label)" in page
    assert 'data-label="vs hold BTC"' in page


def test_status_and_late_join_from_the_standings_reach_the_page(monkeypatch):
    _war()
    real = service.standings

    def with_status(name):
        out = real(name)
        out["leaderboard"][0].update(status="failing: <b>overloaded</b>", joined_late_hours=26.5)
        out["leaderboard"][1].update(status="idle: runner off", joined_late_hours=0)
        out["heartbeats"] = {"recorder": None, "runner": None, "stale": False}
        return out
    monkeypatch.setattr(service, "standings", with_status)
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)
    assert d["leaderboard"][0]["status"] == "failing: <b>overloaded</b>"
    assert d["leaderboard"][0]["joined_late_hours"] == 26.5
    page = dashboard.page()
    assert "statusTag(r)" in page and "esc(s.length > 42" in page, "the status is escaped"
    assert "r.joined_late_hours > 0" in page


def test_standings_without_the_new_fields_still_work(monkeypatch):
    _war()
    real = service.standings

    def as_before(name):  # rows as servers sent them before status existed
        out = real(name)
        for row in out["leaderboard"]:
            for key in ("status", "joined_late_hours"):
                row.pop(key, None)
        out.pop("heartbeats", None)
        out.pop("ranking", None)
        return out
    monkeypatch.setattr(service, "standings", as_before)
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)
    assert [r["agent"] for r in d["leaderboard"]] == ["alpha", "beta"]
    assert 'r.status || (r.retired ? "retired" : "")' in dashboard.page()
    assert d["ranking"] is None


def _unranked(monkeypatch, ranks):
    """Standings as the arena-core package sends them: an agent that has not
    run yet has rank None, and the result says how it ranks."""
    real = service.standings

    def standings(name):
        out = real(name)
        for row, rank in zip(out["leaderboard"], ranks):
            row.update(rank=rank, status="never run" if rank is None else "running")
        out["ranking"] = "Ranked by return after AI cost (rule bots cost nothing)."
        return out
    monkeypatch.setattr(service, "standings", standings)


def test_the_ranking_rule_reaches_the_page(monkeypatch):
    _war()
    _unranked(monkeypatch, [None, None])
    d = dashboard.data("war")
    assert d["ranking"].startswith("Ranked by return after AI cost")
    assert [r["rank"] for r in d["leaderboard"]] == [None, None]



# ── The page itself, run in node against real data ───────────────────────────

_HARNESS = r"""
const fs = require("fs");
const responses = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const els = {};
const el = id => els[id] || (els[id] = {id, innerHTML: "", textContent: "", hidden: id === "banner" || id === "stale",
  title: "", className: "", value: "", addEventListener() {}});
const listeners = {};
globalThis.document = {getElementById: el, hidden: false, activeElement: null,
  addEventListener(type, fn) { listeners[type] = fn; }, querySelectorAll() { return []; }};
globalThis.window = globalThis; globalThis.scrollY = 0; globalThis.scrollTo = () => {};
globalThis.location = {pathname: "/arena/k", search: ""};
globalThis.history = {replaceState() {}};
let calls = 0, timers = 0;
globalThis.fetch = async url => {
  const r = responses[Math.min(calls++, responses.length - 1)];
  if (r.fail) throw new Error(r.fail);
  return {ok: r.status === 200, status: r.status, json: async () => r.body};
};
globalThis.setInterval = () => ++timers; globalThis.clearInterval = () => {};
const tick = () => new Promise(r => setTimeout(r, 0));
const snap = () => ({main: el("main").innerHTML, banner: el("banner").hidden ? null : el("banner").innerHTML,
                     asof: el("asof").textContent, stale: !el("stale").hidden, timers});
const out = [];
/*PAGE*/
(async () => {
  await tick(); out.push(snap());
  for (let i = 1; i < responses.length; i++) {
    els.main.innerHTML = "UNTOUCHED";
    await load(); out.push(snap());
  }
  document.hidden = true; listeners.visibilitychange(); out.push(snap());
  console.log(JSON.stringify(out));
})();
"""


def _run_page(tmp_path, responses):
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    (tmp_path / "responses.json").write_text(json.dumps(responses), encoding="utf-8")
    (tmp_path / "run.js").write_text(_HARNESS.replace("/*PAGE*/", script), encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "run.js"), str(tmp_path / "responses.json")],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _busy_war(monkeypatch):
    arena = _war()
    _more_trades(arena, ["ETHUSDT"])
    _marks_at(monkeypatch, {"BTCUSDT": 104.0})  # ETH has no price
    alpha = store.agent_by_name(arena["id"], "alpha")
    service.in_space(alpha["space"], journal.write, "<img src=x onerror=alert(1)> plan", "plan")
    return arena


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@needs_node
def test_the_page_draws_real_data_without_gaps(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war", trades=1)
    [first, hidden] = _run_page(tmp_path, [{"status": 200, "body": d}])
    html = first["main"]
    for part in ("Leaderboard", "Open positions", "Drawdown from peak", "no price",
                 "Showing 1 of 2 trades", "Show 1 more", "Trades"):
        assert part in html, part
    assert "undefined" not in html and "NaN" not in html
    assert "<img src=x" not in html and "&lt;img src=x" in html, "agent text is escaped"
    assert first["banner"] is None and "Newest value" in first["asof"]
    assert first["timers"] == 1 and hidden["timers"] == 1, "no new timer while hidden"


@needs_node
def test_the_page_skips_redrawing_when_only_the_clock_changed(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    later = {**d, "as_of": "2030-01-01T00:00:00+00:00"}
    changed = {**d, "trades_total": d["trades_total"] + 1}
    [_, same, redrawn, _] = _run_page(tmp_path, [{"status": 200, "body": d},
                                                 {"status": 200, "body": later},
                                                 {"status": 200, "body": changed}])
    assert same["main"] == "UNTOUCHED", "nothing changed but the clock: no redraw"
    assert "2030" in same["asof"] or "checked" in same["asof"]
    assert redrawn["main"] != "UNTOUCHED"


@needs_node
def test_a_failed_first_load_says_so_with_a_retry(tmp_path):
    [first, _] = _run_page(tmp_path, [{"status": 500, "body": None}])
    assert "could not load" in first["main"] and "Retry now" in first["main"]
    assert "500" in first["main"] and "Loading" not in first["main"]


@needs_node
def test_a_failed_refresh_keeps_the_last_data_and_says_since_when(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    [ok, broken, back, _] = _run_page(tmp_path, [{"status": 200, "body": d},
                                                 {"fail": "network down"},
                                                 {"status": 200, "body": d}])
    assert "Leaderboard" in ok["main"]
    assert broken["main"] == "UNTOUCHED", "the last good numbers stay"
    assert "Not refreshing" in broken["banner"] and "network down" in broken["banner"]
    assert "Retry now" in broken["banner"]
    assert back["banner"] is None


@needs_node
def test_a_drawing_error_is_shown_not_swallowed(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    d["leaderboard"] = None  # a field the page cannot draw
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    assert "could not draw the page" in first["main"]


@needs_node
def test_the_stale_badge_lights_up(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    d["freshness"] = {**d["freshness"], "stale": True,
                      "reasons": ["the newest value is 3 h old"]}
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    assert first["stale"] is True and "Data stale" in first["main"]
    assert "3 h old" in first["main"]


@needs_node
def test_a_long_arena_with_many_agents_draws(tmp_path, monkeypatch):
    service.create_arena("war", starting_balance=10_000, days=None)
    arena = store.get_arena("war")
    h = 3_600_000
    first = (store.now_ms() // h - 8_760) * h
    rows = []
    for k in range(15):
        service.add_agent("war", f"a{k}", "trend")
        agent = store.agent_by_name(arena["id"], f"a{k}")
        rows += [(arena["id"], agent["id"], first + i * h, first + i * h, 10_000.0 + k + i % 97)
                 for i in range(8_761)]
    with store._connect() as conn:
        conn.executemany("INSERT INTO equity (arena_id, agent_id, hour_ms, at_ms, equity) "
                         "VALUES (?, ?, ?, ?, ?)", rows)
    d = dashboard.data("war")
    assert all(len(v) <= dashboard.MAX_POINTS + 2 for v in d["series"].values())
    [page, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    assert "<svg" in page["main"] and "could not" not in page["main"]


# ── Times say their zone ──────────────────────────────────────────────────────

def test_every_time_on_the_page_says_its_zone():
    page = dashboard.page()
    assert 'id="tz"' in page and "localStorage" in page, "UTC or local, remembered"
    assert 'timeZoneName: "short"' in page
    assert '"Hour (" + zoneLabel() + ")"' in page and '"Day (UTC)"' in page
    assert "times in ${zoneLabel()}" in page, "the chart axis is labelled"
    assert "toLocaleTimeString(undefined, {hour: \"2-digit\", minute: \"2-digit\"})" not in page


@needs_node
def test_the_drawn_page_labels_times_in_utc_by_default(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": dashboard.data("war")}])
    assert "UTC" in first["asof"]
    assert "Hour (UTC)" in first["main"] and "times in UTC" in first["main"]


@needs_node
def test_after_a_failed_first_load_the_next_good_one_draws(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    [failed, good, _] = _run_page(tmp_path, [{"status": 503, "body": None},
                                             {"status": 200, "body": d}])
    assert "could not load" in failed["main"]
    assert "Leaderboard" in good["main"] and good["banner"] is None


# ── Unranked agents on the board ──────────────────────────────────────────────

def _leader_card(html):
    m = re.search(r'Leader</div><div class="value">(.*?)</div></div>', html, re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)).strip()


@needs_node
def test_agents_that_have_not_run_show_no_rank_and_no_leader(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    _unranked(monkeypatch, [None, None])
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": dashboard.data("war")}])
    html = first["main"]
    assert "0." not in re.findall(r'<td class="agent">(\S+) ', html)
    assert re.findall(r'<td class="agent">(\S+) <span class="swatch"', html) == ["–", "–"]
    assert _leader_card(html) == "–", "nobody leads before anyone is ranked"
    assert "Ranked by return after AI cost" in html and "not ranked" in html


@needs_node
def test_the_leader_card_names_the_agent_ranked_first(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    _unranked(monkeypatch, [None, 1])  # alpha listed first but not ranked
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": dashboard.data("war")}])
    assert _leader_card(first["main"]).startswith("beta")
    assert re.findall(r'<td class="agent">(\S+) <span class="swatch"', first["main"]) == ["–", "1."]


@needs_node
def test_without_a_ranking_rule_the_board_says_it_ranks_by_return(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = {**dashboard.data("war"), "ranking": None}  # standings from before the rule
    d["leaderboard"] = [{**r, "rank": i} for i, r in enumerate(d["leaderboard"], 1)]
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    assert "Ranked by return." in first["main"] and _leader_card(first["main"]).startswith("alpha")


# ── The page under slow and out-of-order answers ─────────────────────────────

_ASYNC_HARNESS = r"""
const fs = require("fs");
const bodies = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const els = {};
const el = id => els[id] || (els[id] = {id, innerHTML: "", textContent: "", hidden: id === "banner" || id === "stale",
  title: "", className: "", value: "", listeners: {}, addEventListener(t, fn) { this.listeners[t] = fn; }});
const docListeners = {};
globalThis.document = {getElementById: el, hidden: false, activeElement: null,
  addEventListener(t, fn) { docListeners[t] = fn; }, querySelectorAll() { return []; }};
globalThis.window = globalThis; globalThis.scrollY = 0; globalThis.scrollTo = () => {};
globalThis.location = {pathname: "/arena/k", search: ""};
globalThis.history = {replaceState() {}};
let everyMinute = null;
globalThis.setInterval = fn => { everyMinute = fn; return 1; }; globalThis.clearInterval = () => {};
// The page's long timers (the request timeout) are run by hand, not waited for.
const realSetTimeout = setTimeout, realClearTimeout = clearTimeout, later = [];
globalThis.setTimeout = (fn, ms) => ms >= 1000 ? (later.push({fn, ms}), -later.length) : realSetTimeout(fn, ms);
globalThis.clearTimeout = t => { if (typeof t === "number" && t < 0) later[-t - 1] = null; else realClearTimeout(t); };
// fetch answers only when the scenario says so. honourAbort = false plays a
// browser whose answer was already on its way when the request was cancelled.
const pending = [];
let honourAbort = true;
globalThis.fetch = (url, opts = {}) => new Promise((resolve, reject) => {
  const req = {url, signal: opts.signal, resolve, reject};
  if (opts.signal) opts.signal.addEventListener("abort", () => {
    if (honourAbort) reject(Object.assign(new Error("The operation was aborted."), {name: "AbortError"}));
  });
  pending.push(req);
});
const answer = (i, name) => pending[i].resolve({ok: true, status: 200, json: async () => bodies[name]});
const fail = (i, why) => pending[i].reject(new Error(why));
const tick = () => new Promise(r => realSetTimeout(r, 0));
const clickMore = btn => docListeners.click({target: {closest: sel => sel === "[data-more]" ? btn : null}});
const out = {};
/*PAGE*/
(async () => {
  await tick();
/*SCENARIO*/
  console.log(JSON.stringify(out));
})();
"""


def _run_scenario(tmp_path, bodies, scenario):
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    (tmp_path / "bodies.json").write_text(json.dumps(bodies), encoding="utf-8")
    js = _ASYNC_HARNESS.replace("/*PAGE*/", script).replace("/*SCENARIO*/", scenario)
    (tmp_path / "scenario.js").write_text(js, encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "scenario.js"), str(tmp_path / "bodies.json")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _two_arenas(monkeypatch):
    _busy_war(monkeypatch)
    one = dashboard.data("war")
    arenas = [{"name": "one", "title": "One", "state": "running"},
              {"name": "two", "title": "Two", "state": "running"}]
    one = {**one, "arenas": arenas, "arena": {**one["arena"], "name": "one", "title": "One"}}
    two = {**one, "arena": {**one["arena"], "name": "two", "title": "Two"}}
    return {"one": one, "two": two}


_PICK_TWO_WHILE_ONE_IS_SLOW = """
  answer(0, "one"); await tick();
  load();                                                   // a refresh for "one", slow
  els.pick.listeners.change({target: {value: "two"}});      // the visitor picks "two"
  out.cancelled = pending[1].signal.aborted;
  answer(2, "two"); await tick();
  out.after_two = els.title.innerHTML;
  answer(1, "one"); await tick();                           // the slow answer lands last
  out.after_late_one = els.title.innerHTML;
  out.banner = els.banner.hidden ? null : els.banner.innerHTML;
  everyMinute(); await tick();
  out.next = pending[pending.length - 1].url;
"""


@needs_node
@pytest.mark.parametrize("honour_abort", [True, False])
def test_a_late_answer_for_the_arena_just_left_does_not_bring_it_back(
        tmp_path, monkeypatch, honour_abort):
    flag = "" if honour_abort else "honourAbort = false;"
    out = _run_scenario(tmp_path, _two_arenas(monkeypatch), flag + _PICK_TWO_WHILE_ONE_IS_SLOW)
    assert out["cancelled"] is True, "picking an arena cancels the request in flight"
    assert out["after_two"].startswith("Two")
    assert out["after_late_one"].startswith("Two"), "the older answer is dropped"
    assert out["banner"] is None, "a cancelled request is not an error"
    assert out["next"].endswith("?a=two")


@needs_node
def test_a_late_answer_does_not_undo_show_more(tmp_path, monkeypatch):
    bodies = _two_arenas(monkeypatch)
    bodies["more"] = {**bodies["one"], "trades_limit": 300, "trades_total": 999}
    out = _run_scenario(tmp_path, bodies, """
  answer(0, "one"); await tick();
  load();                                                   // a refresh, slow
  honourAbort = false;
  clickMore({disabled: false, textContent: "Show 200 more", dataset: {more: "200"}});
  out.asked = pending[2].url;
  answer(2, "more"); await tick();
  answer(1, "one"); await tick();                           // the refresh lands last
  out.shown = els.main.innerHTML.match(/Showing [^<]*/)[0];
  everyMinute(); await tick();
  out.next = pending[pending.length - 1].url;
""")
    assert out["asked"].endswith("trades=300") and out["next"].endswith("trades=300")
    assert "of 999 trades" in out["shown"], "the older answer did not redraw the page"


@needs_node
def test_the_minute_refresh_waits_for_a_request_still_running(tmp_path, monkeypatch):
    out = _run_scenario(tmp_path, _two_arenas(monkeypatch), """
  answer(0, "one"); await tick();
  everyMinute(); everyMinute(); everyMinute();
  out.while_busy = pending.length;
  answer(1, "one"); await tick();
  everyMinute();
  out.after = pending.length;
  docListeners.visibilitychange();
  out.shown_while_busy = pending.length;
""")
    assert out["while_busy"] == 2, "no pile-up behind a slow request"
    assert out["after"] == 3 and out["shown_while_busy"] == 3


@needs_node
def test_a_request_that_hangs_is_given_up_after_20_s(tmp_path, monkeypatch):
    out = _run_scenario(tmp_path, _two_arenas(monkeypatch), """
  answer(0, "one"); await tick();
  out.cleared = later.filter(Boolean).length;
  everyMinute();
  const giveUp = later.filter(Boolean);
  out.timeouts = giveUp.map(t => t.ms);
  giveUp.forEach(t => t.fn()); await tick();
  out.cancelled = pending[1].signal.aborted;
  out.banner = els.banner.hidden ? null : els.banner.innerHTML;
  everyMinute();
  out.retried = pending.length;
""")
    assert out["cleared"] == 0, "an answered request leaves no timer behind"
    assert out["timeouts"] == [20000] and out["cancelled"] is True
    assert "did not answer within 20 s" in out["banner"]
    assert out["retried"] == 3, "the next minute asks again"


def _with_trades(body, shown, total):
    return {**body, "trades": [body["trades"][0]] * shown, "trades_total": total,
            "trades_limit": shown}


@needs_node
def test_show_more_stops_at_the_most_the_server_sends(tmp_path, monkeypatch):
    one = _two_arenas(monkeypatch)["one"]
    bodies = {"capped": _with_trades(one, dashboard.TRADES_MAX, 6000),
              "near": _with_trades(one, dashboard.TRADES_MAX - 100, 6000)}
    out = _run_scenario(tmp_path, bodies, """
  answer(0, "capped"); await tick();
  out.capped = els.main.innerHTML.match(/Showing[^<]*(<button[^>]*>[^<]*<\\/button>)?/)[0];
  load(); answer(1, "near"); await tick();
  out.near = els.main.innerHTML.match(/Showing[^<]*(<button[^>]*>[^<]*<\\/button>)?/)[0];
""")
    assert "data-more" not in out["capped"], "no button that would ask for the same trades"
    assert out["capped"].startswith("Showing the newest ") and "the most this page shows" in out["capped"]
    assert 'data-more="100"' in out["near"], "only up to the cap"


@needs_node
def test_a_show_more_that_fails_can_be_clicked_again(tmp_path, monkeypatch):
    out = _run_scenario(tmp_path, _two_arenas(monkeypatch), """
  answer(0, "one"); await tick();
  const btn = {disabled: false, textContent: "Show 1 more", dataset: {more: "1"}};
  clickMore(btn);
  out.during = {disabled: btn.disabled, text: btn.textContent};
  fail(1, "network down"); await tick();
  out.after = {disabled: btn.disabled, text: btn.textContent};
  out.banner = els.banner.hidden ? null : els.banner.innerHTML;
""")
    assert out["during"] == {"disabled": True, "text": "Loading…"}
    assert out["after"] == {"disabled": False, "text": "Show 1 more"}
    assert "network down" in out["banner"]


@needs_node
def test_the_lagging_note_gives_the_real_limit(tmp_path, monkeypatch):
    _busy_war(monkeypatch)
    d = dashboard.data("war")
    d["freshness"] = {**d["freshness"], "stale": False, "lagging": ["beta"],
                      "stale_after_minutes": 15}
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    assert "No new value for over 15 min: beta" in first["main"]


# ── Head to head, trade marks, results, one agent's view, CSV ─────────────────

def _traded_war(monkeypatch):
    """_war() plus a rule bot, and alpha's long closed at a profit after its
    stop was moved, with an exit note an agent could have written to harm."""
    arena = _war()
    service.add_agent("war", "ema", model="rule:ema-trend")
    ema = store.agent_by_name(arena["id"], "ema")
    for h in range(2):
        store.record_equity(arena["id"], ema["id"],
                            store.now_ms() - (1 - h) * 3_600_000, 10_000 + 10 * h)
    alpha = store.agent_by_name(arena["id"], "alpha")

    def trade():
        spaces.CURRENT.set(alpha["space"])
        [pos] = wallet_store.list_positions(wallet_store.OPEN)
        moved = svc.modify_trade(pos["id"], stop_loss=98.0, note="trail <b>up</b>")
        assert "error" not in moved, moved
        _marks_at(monkeypatch, {"BTCUSDT": 104.0})
        closed = svc.close_trade(pos["id"], note="=HYPERLINK(\"x\") <img src=x onerror=alert(1)>")
        assert "error" not in closed, closed
        return pos["id"]
    pid = contextvars.Context().run(trade)
    service.in_space(alpha["space"], journal.write, "<script>x</script> lesson: wait", "lesson")
    run = store.start_run(alpha["id"], "claude-sonnet-5-6")
    store.finish_run(run, error="overloaded <b>529</b>", input_tokens=10, output_tokens=5)
    return arena, pid


def test_the_data_carries_head_to_head_without_its_clock(monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war")
    json.dumps(d, allow_nan=False)
    h = d["head_to_head"]
    assert [c["name"] for c in h["columns"]] == ["alpha", "beta", "ema", "BTC buy & hold",
                                                 "Do nothing"], "each other too"
    assert [r["agent"] for r in h["rows"]] == ["alpha", "beta"], "the rule bot is a column"
    assert h["rows"][0]["closed_trades"] == 1, "counted from the wallets the page read"
    assert [c.get("self") for c in h["rows"][0]["cells"]] == [True, None, None, None, None]
    assert all(c["verdict"] == "too early" for r in h["rows"] for c in r["cells"]
               if not c.get("self"))
    assert "as_of" not in h and "display_hint" not in h, "the page redraws only on new data"


def test_a_failing_comparison_does_not_break_the_page(monkeypatch):
    _war()

    def boom(*a, **k):
        raise RuntimeError("bad")
    monkeypatch.setattr(dashboard.stats, "head_to_head", boom)
    d = dashboard.data("war")
    assert d["head_to_head"] == {"error": "could not compare the agents this time (RuntimeError)"}
    assert d["leaderboard"]


def test_each_trade_is_marked_at_its_entry_and_exit(monkeypatch):
    _, pid = _traded_war(monkeypatch)
    d = dashboard.data("war")
    marks = [m for m in d["markers"] if m["id"] == pid]
    assert [m["kind"] for m in marks] == ["entry", "exit"]
    entry, exit_ = marks
    assert entry["agent"] == "alpha" and entry["side"] == "long" and entry["symbol"] == "BTCUSDT"
    assert entry["text"] == "higher low on the 4h"
    assert exit_["price"] == pytest.approx(104.0, rel=0.01) and exit_["pnl"] > 0
    assert exit_["reason"] == "manual" and exit_["text"].startswith("=HYPERLINK")
    assert exit_["t"] >= entry["t"] and d["markers_total"] == 2


def test_too_many_marks_are_thinned_keeping_the_largest_results():
    h = 3_600_000
    feed = [{"agent": "a", "position_id": i, "symbol": "BTCUSDT", "side": "long",
             "status": "closed", "entry_price": 100.0, "exit_price": 101.0,
             "close_reason": "take_profit", "close_note": None, "reasoning": "x" * 500,
             "realised_pnl": 5000.0 if i == 333 else float(i % 7),
             "opened_ms": i * h, "closed_ms": i * h + 1} for i in range(600)]
    marks, total = dashboard.trade_markers(feed, limit=50)
    assert total == 1200 and len(marks) <= 50
    assert any(m["id"] == 333 and m["kind"] == "exit" for m in marks), "the big win stays"
    assert [m["t"] for m in marks] == sorted(m["t"] for m in marks)
    assert len(marks[0]["text"]) == dashboard.MARKER_TEXT + 1, "long reasoning is cut"
    few, n = dashboard.trade_markers(feed[:3])
    assert n == 6 and len(few) == 6, "nothing thinned under the limit"


def test_results_are_in_r_with_a_first_stop_and_in_percent_without():
    def pos(pnl, stop=95.0, i=1):
        return {"id": i, "status": "closed", "entry_price": 100.0, "initial_stop": stop,
                "quantity": 10.0, "notional": 1000.0, "realised_pnl": pnl, "closed_ms": i}
    r = dashboard.trade_results([pos(-52.0), pos(100.0, i=2), pos(10.0, stop=None, i=3)])
    assert r["unit"] == "R" and r["counted"] == 2 and r["left_out"] == 1
    assert r["average"] == pytest.approx((2.0 - 1.04) / 2, abs=0.01)
    assert {b["at"]: b["count"] for b in r["bins"]}[-1.0] == 1
    p = dashboard.trade_results([pos(-30.0, stop=None), pos(55.0, stop=None, i=2)])
    assert p["unit"] == "%" and p["counted"] == 2 and p["left_out"] == 0
    assert p["best"] == 5.5 and p["worst"] == -3.0
    empty = dashboard.trade_results([])
    assert empty["trades"] == 0 and empty["bins"] == [] and empty["average"] is None


def test_the_overview_carries_each_agents_results(monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war")
    assert d["results"]["alpha"]["unit"] == "R" and d["results"]["alpha"]["counted"] == 1
    assert d["results"]["beta"]["trades"] == 0


def test_the_agent_view_has_its_trades_stop_moves_r_journal_and_runs(monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war", agent="Alpha ")
    json.dumps(d, allow_nan=False)
    dr = d["drill"]
    assert dr["agent"] == "alpha" and dr["rule_bot"] is False and dr["strategy"] == "trend"
    [t] = dr["trades"]
    assert t["initial_stop"] == 95.0 and t["stop_loss"] == 98.0 and t["stop_moves"] == 1
    stops = [lv for lv in t["levels"] if lv["kind"] == "stop"]
    assert [lv["price"] for lv in stops] == [95.0, 98.0]
    assert stops[1]["note"] == "trail <b>up</b>" and stops[1]["from"]
    assert t["r_multiple"] > 0 and t["close_reason"] == "manual" and t["close_note"]
    assert dr["stats"]["trades_in_r"] == 1 and dr["stats"]["expectancy_r"] == t["r_multiple"]
    assert dr["stats"]["longest_losing_streak"] == 0
    assert dr["results"]["unit"] == "R"
    assert [m["kind"] for m in dr["markers"]] == ["entry", "exit"]
    assert dr["journal"][0]["kind"] == "lesson"
    assert dr["runs"][0]["error"] == "overloaded <b>529</b>"
    assert "drill" not in dashboard.data("war"), "only when an agent is asked for"


def test_a_trailed_stop_shows_its_first_and_latest_levels():
    levels = [{"kind": "stop_loss", "price": 90.0 + i, "effective_ms": i * 1000, "note": None}
              for i in range(30)]
    rows = dashboard._level_rows(levels, "stop_loss")
    assert len(rows) == dashboard.LEVELS_KEPT
    assert rows[0]["price"] == 90.0 and rows[-1]["price"] == 119.0


def test_an_unknown_agent_falls_back_to_the_arena(monkeypatch):
    _war()
    d = dashboard.data("war", agent="<script>")
    assert d["drill"] is None and d["drill_missing"] == "<script>"
    assert d["leaderboard"]


@pytest.mark.asyncio
async def test_the_data_route_passes_the_agent():
    _war()
    key = store.dashboard_key()
    out = (await _get(f"/arena/{key}/data?a=war&agent=alpha")).json()
    assert out["drill"]["agent"] == "alpha"


@pytest.mark.asyncio
async def test_the_csv_downloads_need_the_key_and_carry_every_row(monkeypatch):
    import csv
    import io

    _traded_war(monkeypatch)
    key = store.dashboard_key()
    assert (await _get("/arena/wrong/export/trades.csv?a=war")).status_code == 404
    assert (await _get(f"/arena/{key}/export/secrets.csv?a=war")).status_code == 404
    assert (await _get(f"/arena/{key}/export/trades?a=war")).status_code == 404
    got = await _get(f"/arena/{key}/export/trades.csv?a=war")
    assert got.status_code == 200 and got.headers["content-type"].startswith("text/csv")
    assert got.headers["content-disposition"] == 'attachment; filename="war-trades.csv"'
    assert got.headers["cache-control"] == "no-store"
    rows = list(csv.DictReader(io.StringIO(got.content.decode("utf-8-sig"))))
    [row] = rows
    assert row["agent"] == "alpha" and row["initial_stop"] == "95.0" and row["stop_loss"] == "98.0"
    assert row["reasoning"] == "higher low on the 4h" and float(row["r_multiple"]) > 0
    assert row["close_note"].startswith("'=HYPERLINK"), "no formula reaches the spreadsheet"
    eq = await _get(f"/arena/{key}/export/equity.csv?a=war")
    assert eq.headers["content-disposition"] == 'attachment; filename="war-equity.csv"'
    hours = list(csv.DictReader(io.StringIO(eq.content.decode("utf-8-sig"))))
    series = {r["series"] for r in hours}
    assert series == {"alpha", "beta", "ema", "BTC buy & hold"}
    kinds = {r["series"]: r["kind"] for r in hours}
    assert kinds["ema"] == "rule bot" and kinds["alpha"] == "claude agent"
    assert kinds["BTC buy & hold"] == "benchmark"
    assert len(hours) == 8 and all(r["hour_utc"].endswith("+00:00") for r in hours)


def test_a_csv_cell_never_starts_a_formula():
    assert dashboard._cell("=1+1") == "'=1+1" and dashboard._cell("@SUM(A1)") == "'@SUM(A1)"
    assert dashboard._cell("-2") == "'-2" and dashboard._cell("+x") == "'+x"
    assert dashboard._cell("plain") == "plain" and dashboard._cell(-2.5) == -2.5
    assert dashboard.export_csv("war", "trades.csv") is None, "no arena store yet"


def test_the_page_has_the_new_panels_and_escapes_agent_text():
    page = dashboard.page()
    for part in ("function headToHead", "Head to head, after AI cost", "function resultsPanel",
                 "function drill(", "function markersOn", "exportLink(\"trades\")",
                 "exportLink(\"equity\")", "data-agent", "?agent=", "popstate"):
        assert part in page, part
    assert "esc(markText(m))" in page and "esc(c.read)" in page and "esc(l.note" in page
    assert "esc(r.error)" in page and "esc(n.text)" in page and "esc(t.close_note)" in page


@needs_node
def test_the_page_draws_head_to_head_marks_results_and_downloads(tmp_path, monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war")
    [first, _] = _run_page(tmp_path, [{"status": 200, "body": d}])
    html = first["main"]
    for part in ("Head to head, after AI cost", "too early", "Beta to BTC", "Trade results",
                 'class="mk"', "▲ entry", "/arena/k/export/trades.csv?a=war",
                 "/arena/k/export/equity.csv?a=war", 'data-agent="alpha"', "in R"):
        assert part in html, part
    assert "undefined" not in html and "NaN" not in html
    assert "<img src=x" not in html and "&lt;img src=x" in html, "exit notes are escaped"


_AGENT_VIEW = 'search: "?a=war&agent=alpha"'


def _run_agent_page(tmp_path, responses):
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    (tmp_path / "responses.json").write_text(json.dumps(responses), encoding="utf-8")
    harness = _HARNESS.replace('search: ""', _AGENT_VIEW).replace("/*PAGE*/", script)
    (tmp_path / "run.js").write_text(harness, encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "run.js"), str(tmp_path / "responses.json")],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_the_agent_view_draws_with_its_stop_moves_journal_and_errors(tmp_path, monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war", agent="alpha")
    [first, _] = _run_agent_page(tmp_path, [{"status": 200, "body": d}])
    html = first["main"]
    for part in ("← All agents", "Numbers", "Trade results", "Journal", "Last runs",
                 "Head to head, after AI cost", "first ", "moved 1×", "Expectancy",
                 "R)", "exit note", 'class="mk"'):
        assert part in html, part
    assert "Leaderboard" not in html, "the agent's view, not the arena's"
    assert "undefined" not in html and "NaN" not in html
    for raw in ("<img src=x", "<script>x", "<b>529", "<b>up"):
        assert raw not in html, raw
    assert "overloaded &lt;b&gt;529" in html


@needs_node
def test_a_rule_bot_view_has_no_head_to_head(tmp_path, monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war", agent="ema")
    _AGENT = _HARNESS.replace('search: ""', 'search: "?agent=ema"')
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    (tmp_path / "responses.json").write_text(json.dumps([{"status": 200, "body": d}]), encoding="utf-8")
    (tmp_path / "run.js").write_text(_AGENT.replace("/*PAGE*/", script), encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "run.js"), str(tmp_path / "responses.json")],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    html = json.loads(done.stdout)[0]["main"]
    assert "← All agents" in html and "free" in html
    assert "Head to head" not in html and "No trades yet." in html


@needs_node
def test_an_unknown_agent_shows_the_arena_with_a_note(tmp_path, monkeypatch):
    _war()
    d = dashboard.data("war", agent="ghost")
    [first, _] = _run_agent_page(tmp_path, [{"status": 200, "body": d}])
    assert "No agent named ghost in this arena" in first["main"]
    assert "Leaderboard" in first["main"]


@needs_node
def test_clicking_an_agent_opens_its_view_and_picking_an_arena_leaves_it(tmp_path, monkeypatch):
    bodies = _two_arenas(monkeypatch)
    out = _run_scenario(tmp_path, bodies, """
  answer(0, "one"); await tick();
  const link = {dataset: {agent: "alpha"}};
  docListeners.click({target: {closest: sel => sel === "[data-agent]" ? link : null},
                      preventDefault() { out.prevented = true; }});
  out.asked = pending[1].url;
  answer(1, "one"); await tick();
  els.pick.listeners.change({target: {value: "two"}});
  out.after_pick = pending[2].url;
  const tab = {dataset: {agent: "beta"}};
  docListeners.click({target: {closest: sel => sel === "[data-agent]" ? tab : null}, ctrlKey: true});
  out.new_tab_requests = pending.length;
""")
    assert out["prevented"] is True and out["asked"].endswith("agent=alpha")
    assert "agent=" not in out["after_pick"], "another arena starts on its overview"
    assert out["new_tab_requests"] == 3, "a ctrl-click is left to the browser"


# ── The agent view's P&L by coin and side, its paged trades, runs.csv ─────────

def test_pnl_by_coin_and_by_side_best_first():
    closed = [
        {"symbol": "BTCUSDT", "side": "long", "realised_pnl": 40.0, "entry_fee": 0.5,
         "exit_fee": 0.5},
        {"symbol": "ETHUSDT", "side": "short", "realised_pnl": -25.0, "entry_fee": 0.2,
         "exit_fee": 0.3},
        {"symbol": "BTCUSDT", "side": "short", "realised_pnl": -10.0, "entry_fee": 0.1,
         "exit_fee": 0.1},
    ]
    assert dashboard.pnl_by(closed, "symbol") == [
        {"symbol": "BTCUSDT", "trades": 2, "wins": 1, "pnl": 30.0, "fees": 1.2,
         "win_rate_pct": 50.0},
        {"symbol": "ETHUSDT", "trades": 1, "wins": 0, "pnl": -25.0, "fees": 0.5,
         "win_rate_pct": 0.0}]
    sides = dashboard.pnl_by(closed, "side")
    assert [(s["side"], s["pnl"], s["trades"]) for s in sides] == [("long", 40.0, 1),
                                                                  ("short", -35.0, 2)]
    assert dashboard.pnl_by([], "symbol") == []


def _paged_war(monkeypatch):
    """_traded_war() plus two open longs for alpha, so it has three trades."""
    arena, pid = _traded_war(monkeypatch)
    _marks_at(monkeypatch, {"BTCUSDT": 104.0, "ETHUSDT": 100.0, "SOLUSDT": 100.0})
    _more_trades(arena, ["ETHUSDT", "SOLUSDT"])
    return arena, pid


def test_the_agent_view_pages_its_trades_and_splits_its_pnl(monkeypatch):
    _paged_war(monkeypatch)
    dr = dashboard.data("war", agent="alpha", agent_trades="2")["drill"]
    assert dr["trades_total"] == 3 and dr["trades_limit"] == 2
    assert [t["symbol"] for t in dr["trades"]] == ["SOLUSDT", "ETHUSDT"], "newest first"
    [coin] = dr["pnl_by_symbol"]  # closed trades only
    assert coin["symbol"] == "BTCUSDT" and coin["trades"] == 1 and coin["pnl"] > 0
    assert [(s["side"], s["wins"]) for s in dr["pnl_by_side"]] == [("long", 1)]
    full = dashboard.data("war", agent="alpha")["drill"]
    assert full["trades_limit"] == dashboard.DRILL_TRADES and len(full["trades"]) == 3
    assert dashboard.drill_limit(None) == dashboard.DRILL_TRADES == 500
    assert dashboard.drill_limit("lots") == 500 and dashboard.drill_limit("0") == 1
    assert dashboard.drill_limit("999999") == dashboard.TRADES_MAX


@pytest.mark.asyncio
async def test_the_runs_csv_has_every_run_behind_the_key(monkeypatch):
    import csv
    import io

    arena, _ = _traded_war(monkeypatch)
    alpha = store.agent_by_name(arena["id"], "alpha")
    run = store.start_run(alpha["id"], "claude-sonnet-5-6")
    store.finish_run(run, summary="=cmd|' /C calc'!A0", input_tokens=7, output_tokens=3,
                     cost_usd=0.25)
    key = store.dashboard_key()
    assert (await _get("/arena/wrong/export/runs.csv?a=war")).status_code == 404
    got = await _get(f"/arena/{key}/export/runs.csv?a=war")
    assert got.status_code == 200 and got.headers["content-type"].startswith("text/csv")
    assert got.headers["content-disposition"] == 'attachment; filename="war-runs.csv"'
    assert got.headers["cache-control"] == "no-store"
    rows = list(csv.DictReader(io.StringIO(got.content.decode("utf-8-sig"))))
    assert len(rows) == 3 and {r["agent"] for r in rows} == {"alpha"}
    assert [int(r["run_id"]) for r in rows] == sorted(int(r["run_id"]) for r in rows)
    assert rows[0]["summary"] == "opened a long" and rows[0]["input_tokens"] == "1000"
    assert rows[0]["tool_calls"] == "4" and rows[0]["started_at"].endswith("+00:00")
    assert rows[1]["error"] == "overloaded <b>529</b>"
    assert rows[2]["summary"].startswith("'=cmd"), "no formula reaches the spreadsheet"
    assert rows[2]["cost_usd"] == "0.25" and rows[2]["agent_model"]
    data = await _get(f"/arena/{key}/data?a=war&agent=alpha&agent_trades=1")
    assert data.json()["drill"]["trades_limit"] == 1, "the route passes agent_trades"


@needs_node
def test_the_matrix_draws_each_agents_own_cell_as_a_dash_and_its_days(tmp_path, monkeypatch):
    _traded_war(monkeypatch)
    d = dashboard.data("war")
    cell = d["head_to_head"]["rows"][0]["cells"][1]  # alpha against beta
    assert cell["vs"] == "beta"
    cell.update(days_compared=3, days_ahead_pct=66.7)
    html = _run_page(tmp_path, [{"status": 200, "body": d}])[0]["main"]
    assert '<td data-label="vs alpha" class="self"' in html
    assert "67% of 3 days" in html and "/arena/k/export/runs.csv?a=war" in html
    assert "undefined" not in html and "NaN" not in html


@needs_node
def test_the_agent_view_draws_pnl_by_coin_and_side_and_offers_more_trades(tmp_path,
                                                                          monkeypatch):
    _paged_war(monkeypatch)
    d = dashboard.data("war", agent="alpha", agent_trades="1")
    html = _run_agent_page(tmp_path, [{"status": 200, "body": d}])[0]["main"]
    for part in ("P&amp;L by coin", "Long vs short", "BTCUSDT", "LONG",
                 "Showing the newest 1 of 3 trades", 'data-drill-more="3"', "Show 2 more",
                 "/arena/k/export/runs.csv?a=war"):
        assert part in html, part
    assert "undefined" not in html and "NaN" not in html


@needs_node
def test_show_more_on_the_agent_view_asks_for_more_of_its_trades(tmp_path, monkeypatch):
    bodies = _two_arenas(monkeypatch)
    script = re.search(r"<script>(.*)</script>", dashboard.page(), re.S).group(1)
    (tmp_path / "bodies.json").write_text(json.dumps(bodies), encoding="utf-8")
    js = (_ASYNC_HARNESS.replace('search: ""', 'search: "?a=one&agent=alpha"')
          .replace("/*PAGE*/", script).replace("/*SCENARIO*/", """
  answer(0, "one"); await tick();
  const btn = {dataset: {drillMore: "1000"}, textContent: "Show 500 more"};
  docListeners.click({target: {closest: sel => sel === "[data-drill-more]" ? btn : null}});
  out.more = pending[1].url; out.loading = btn.textContent;
  answer(1, "one"); await tick();
  const back = {dataset: {agent: ""}};
  docListeners.click({target: {closest: sel => sel === "[data-agent]" ? back : null},
                      preventDefault() {}});
  out.back = pending[2].url;
"""))
    (tmp_path / "scenario.js").write_text(js, encoding="utf-8")
    done = subprocess.run(["node", str(tmp_path / "scenario.js"), str(tmp_path / "bodies.json")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["more"].endswith("?a=one&agent=alpha&agent_trades=1000"), out["more"]
    assert out["loading"] == "Loading…"
    assert "agent" not in out["back"], "the arena's view starts without the agent's paging"

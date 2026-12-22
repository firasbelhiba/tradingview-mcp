"""The morning summary. Offline: market data is faked, nothing is sent.

What matters: it goes out once a day, at the person's morning and not in
their evening; it shows every wallet, trade, order and alert with how far
each is from its level; a missing market feed costs a line, not the message.
"""
from datetime import datetime, timezone

import pytest

from tradingview_mcp.core import daily_summary as ds
from tradingview_mcp.core import notify, spaces
from tradingview_mcp.core.services import alert_service, alert_store
from tradingview_mcp.core.services import binance_service
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as store
from tradingview_mcp.core.services import paper_trading_service as svc
from tradingview_mcp.core.services import sentiment_index_service


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "TRADINGVIEW_MCP_TIMEZONE",
                "TRADINGVIEW_MCP_WATCH_MINUTES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "111")
    for mod in (store, alert_store, notify):
        mod._initialised.clear()
    yield tmp_path
    for mod in (store, alert_store, notify):
        mod._initialised.clear()


@pytest.fixture
def sent(monkeypatch):
    box = []
    monkeypatch.setattr(notify, "send_message",
                        lambda chat, text, bot_token=None: box.append((chat, text)))
    return box


@pytest.fixture
def market(monkeypatch):
    """BTC at 100, up 2.5%; Fear & Greed 20. Every price read says 100."""
    monkeypatch.setattr(binance_service, "get_ticker_24h", lambda s: {
        "lastPrice": "100.0", "priceChangePercent": "2.5"})
    monkeypatch.setattr(sentiment_index_service, "get_fear_greed", lambda d: {
        "current": {"value": 20, "classification": "Extreme Fear"}})
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since",
                            lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))


def _utc(hour, minute=0):
    return datetime(2026, 12, 23, hour, minute, tzinfo=timezone.utc)


# ── When ──────────────────────────────────────────────────────────────────────

def test_it_is_due_from_eight_for_three_hours():
    assert ds.due(_utc(7, 59)) is None
    assert ds.due(_utc(8, 0)) == "2026-12-23"
    assert ds.due(_utc(10, 59)) == "2026-12-23"
    assert ds.due(_utc(11, 0)) is None, "not delivered in the evening"


def test_the_time_can_be_changed_or_turned_off(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "06:30")
    assert ds.due(_utc(6, 30)) == "2026-12-23"
    monkeypatch.setenv("TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "off")
    assert ds.due(_utc(8, 0)) is None


def test_it_is_the_persons_morning_not_the_servers(monkeypatch):
    pytest.importorskip("zoneinfo")
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo("Europe/Paris")
    except Exception:
        pytest.skip("no time zone database on this machine")
    monkeypatch.setenv("TRADINGVIEW_MCP_TIMEZONE", "Europe/Paris")
    assert ds.due(_utc(7, 0)) == "2026-12-23", "08:00 in Paris is 07:00 UTC in winter"
    assert ds.due(_utc(6, 59)) is None


def test_an_unknown_time_zone_falls_back_to_utc(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_TIMEZONE", "Mars/Olympus")
    assert ds.zone() is timezone.utc


# ── What it says ──────────────────────────────────────────────────────────────

def test_it_shows_trades_orders_and_alerts_with_distances(market):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    svc.open_trade("BTCUSDT", "long", 1000.0, market="spot",
                   stop_loss=90.0, take_profit=120.0)
    orders.place_order("ETHUSDT", "long", 500.0, 95.0)
    alert_service.create_alert("BTCUSDT", "price", "above", 110.0,
                               exchange="BINANCE")
    alert_store.record_check(1, 100.0)

    text = ds.build()
    assert text.startswith("☀️ Morning summary")
    assert "BTC 100 (+2.5% 24h)" in text and "Fear & Greed 20" in text
    assert "Wallet: 10,000.00 USDT" in text
    assert "BTCUSDT long from 100, now 100" in text
    assert "stop 90 (10.0% away)" in text and "target 120 (20.0% away)" in text
    assert "ETHUSDT long limit 95 (5.0% away)" in text
    assert "BTCUSDT price above 110: now 100, 10.0% away" in text
    assert "since yesterday" not in text, "nothing to compare on the first day"


def test_the_second_day_shows_the_change(market, monkeypatch):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    ds.build()
    monkeypatch.setattr(ds, "_previous_equity", lambda w: 9900.0)
    assert "+100.00 USDT since yesterday" in ds.build()


def test_a_preview_does_not_move_the_baseline(market):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    ds.build(remember=False)
    assert ds._previous_equity("main") is None
    ds.build()
    assert ds._previous_equity("main") == 10000.0


def test_every_wallet_is_listed_by_name(market):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    svc.reset_wallet(500.0, "USDT", 0.0, 20.0, wallet="swing")
    text = ds.build()
    assert "Wallet: 10,000.00" in text and "Wallet swing: 500.00" in text
    assert text.count("No open trades or orders.") == 2


def test_no_wallet_is_said_plainly(market):
    assert "No paper wallet yet." in ds.build()


def test_a_dead_market_feed_costs_one_line(market, monkeypatch):
    def down(symbol):
        raise ConnectionError("binance unreachable")

    monkeypatch.setattr(binance_service, "get_ticker_24h", down)
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    text = ds.build()
    assert "BTC " not in text and "Fear & Greed 20" in text
    assert "Wallet: 10,000.00" in text


# ── Once a day ────────────────────────────────────────────────────────────────

def test_it_is_queued_once_a_day(market, sent):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    assert ds.maybe_queue(_utc(8, 5)) is True
    assert ds.maybe_queue(_utc(8, 10)) is False
    assert notify.flush() == {"sent": 1, "failed": 0}
    assert ds.maybe_queue(_utc(9, 0)) is False, "not again after it was sent"
    assert sent[0][0] == "111" and "Morning summary" in sent[0][1]


def test_nothing_is_queued_outside_the_window(market):
    assert ds.maybe_queue(_utc(14, 0)) is False


def test_nothing_is_queued_without_a_chat(market, monkeypatch):
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID")
    assert ds.maybe_queue(_utc(8, 5)) is False


def test_the_watcher_sends_it_with_everything_else(market, sent, monkeypatch):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    monkeypatch.setattr(ds, "due", lambda now=None: "2026-12-23")
    notify.watch_once()
    notify.watch_once()
    summaries = [t for _, t in sent if "Morning summary" in t]
    assert len(summaries) == 1


def test_a_friend_gets_their_own_summary(market, sent, monkeypatch):
    spaces.add("alice")
    notify._set_chat("alice", "222")
    monkeypatch.setattr(ds, "due", lambda now=None: "2026-12-23")

    import contextvars

    def alice_wallet():
        spaces.CURRENT.set("alice")
        svc.reset_wallet(777.0, "USDT", 0.0, 20.0)

    contextvars.Context().run(alice_wallet)
    notify.watch_once()
    by_chat = {chat: text for chat, text in sent}
    assert "777.00" in by_chat["222"]
    assert "777.00" not in by_chat["111"], "the owner never sees a friend's wallet"


def test_the_command_line_previews_without_sending(market, sent, capsys):
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    assert notify.main(["summary", "--dry"]) == 0
    assert "Morning summary" in capsys.readouterr().out
    assert sent == []
    assert notify.main(["summary"]) == 0
    assert len(sent) == 1

"""Telegram notifications. Offline: nothing here reaches Telegram.

What matters most:
  * an event is messaged once, whoever decided it (watcher or a tool call),
    even when two settlements race;
  * nothing is collected for someone who has no chat, so linking a chat
    later does not deliver a flood of old news;
  * a friend's messages go to the friend's chat, never the owner's;
  * a position or order can be paid out once, however many settle it.
"""
import contextvars

import pytest

from tradingview_mcp.core import notify, spaces
from tradingview_mcp.core.services import alert_service, alert_store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as store
from tradingview_mcp.core.services import paper_trading_service as svc


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_TELEGRAM_TOKEN", "TRADINGVIEW_MCP_TELEGRAM_CHAT_ID",
                "TRADINGVIEW_MCP_WATCH_MINUTES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    # The morning summary has its own tests; left live here, it adds a
    # message to every check made after 08:00 Paris.
    from tradingview_mcp.core import daily_summary
    monkeypatch.setattr(daily_summary, "maybe_queue", lambda *a, **k: False)
    store._initialised.clear()
    alert_store._initialised.clear()
    notify._initialised.clear()
    yield tmp_path
    store._initialised.clear()
    alert_store._initialised.clear()
    notify._initialised.clear()


@pytest.fixture
def sent(monkeypatch):
    """Telegram on for the owner, with sends captured instead of made."""
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "111")
    box = []
    monkeypatch.setattr(notify, "send_message",
                        lambda chat, text, bot_token=None: box.append((chat, text)))
    return box


def _bar(high, low, open_ms):
    return {"high": high, "low": low, "open": (high + low) / 2,
            "close": (high + low) / 2, "open_ms": open_ms}


def _market(monkeypatch, price, bars):
    def fake_bars(symbol, since_ms, market, now_ms=None):
        return [b for b in bars if b["open_ms"] >= since_ms], "1m"

    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (price, "test"))
        monkeypatch.setattr(mod, "bars_since", fake_bars)
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))


# ── Off by default ────────────────────────────────────────────────────────────

def test_nothing_is_queued_without_a_token(_isolated):
    assert notify.record("k", "hello") is False
    assert not (_isolated / "outbox.sqlite3").exists()
    assert notify.status()["telegram"] == "off"


def test_the_watcher_does_not_start_without_a_token():
    assert notify.start_watcher(first_delay=0) is None


def test_a_token_without_an_owner_chat_queues_nothing(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "123:abc")
    assert notify.record("k", "hello") is False


# ── The outbox ────────────────────────────────────────────────────────────────

def test_one_key_is_one_message(sent):
    assert notify.record("position:main:1:closed", "first") is True
    assert notify.record("position:main:1:closed", "again") is False
    assert notify.flush() == {"sent": 1, "failed": 0}
    assert sent == [("111", "first")]
    assert notify.flush() == {"sent": 0, "failed": 0}, "sent once, not again"


def test_a_failed_send_is_retried_on_the_next_pass(monkeypatch, sent):
    notify.record("k", "hello")
    calls = {"n": 0}

    def flaky(chat, text, bot_token=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise notify.SendFailed("HTTP 502: bad gateway")
        sent.append((chat, text))

    monkeypatch.setattr(notify, "send_message", flaky)
    assert notify.flush() == {"sent": 0, "failed": 1}
    assert notify.flush() == {"sent": 1, "failed": 0}
    assert sent == [("111", "hello")]


def test_a_permanent_refusal_stops_retrying(monkeypatch, sent):
    notify.record("a", "one")
    notify.record("b", "two")

    def blocked(chat, text, bot_token=None):
        raise notify.SendFailed("HTTP 403: bot was blocked", permanent=True)

    monkeypatch.setattr(notify, "send_message", blocked)
    assert notify.flush()["failed"] == 1, "stops at the first permanent refusal"
    rows = notify.pending()
    assert [r["key"] for r in rows] == ["b"], "a is given up, b waits"


def test_a_long_note_is_cut_to_what_telegram_accepts(sent):
    notify.record("k", "x" * 10_000)
    notify.flush()
    assert len(sent[0][1]) <= 4096


# ── Friends ───────────────────────────────────────────────────────────────────

def test_a_friend_without_a_chat_collects_nothing(sent):
    spaces.add("alice")

    def in_alice():
        spaces.CURRENT.set("alice")
        return notify.record("k", "for alice")

    assert contextvars.Context().run(in_alice) is False


def test_a_friends_messages_go_to_the_friends_chat(sent, _isolated):
    spaces.add("alice")
    assert notify._set_chat("alice", "222")
    assert notify.listening_spaces() == [None, "alice"]

    def in_alice():
        spaces.CURRENT.set("alice")
        notify.record("k", "for alice")
        return notify.flush()

    contextvars.Context().run(in_alice)
    assert sent == [("222", "for alice")]
    assert (_isolated / "spaces" / "alice" / "outbox.sqlite3").exists()
    assert notify.flush() == {"sent": 0, "failed": 0}, "the owner's outbox is apart"


def test_unlinking_stops_a_friends_messages(sent):
    spaces.add("alice")
    notify._set_chat("alice", "222")
    notify._set_chat("alice", None)
    assert notify.listening_spaces() == [None]


def test_the_command_line_links_only_an_existing_space(sent, capsys):
    assert notify.main(["link", "bob", "333"]) == 1
    spaces.add("bob")
    assert notify.main(["link", "bob", "333"]) == 0
    assert notify.chat_for("bob") == "333"
    assert notify.main(["link", "bob", "not-a-number"]) == 2


# ── Paid out once ─────────────────────────────────────────────────────────────

def test_a_position_closes_once(monkeypatch):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    opened = svc.open_trade("BTCUSDT", "long", 1000.0, market="spot",
                            stop_loss=90.0)
    pid = opened["opened"]["position_id"]
    assert store.close_position(pid, 90.0, -100.0, "stop_loss", 0.0, 0.0) is True
    assert store.close_position(pid, 95.0, -50.0, "manual", 0.0, 0.0) is False
    assert store.get_position(pid)["exit_price"] == 90.0, "the first close stands"


def test_an_order_resolves_once(monkeypatch):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 90.0)["placed"]["order_id"]
    assert store.resolve_order(oid, store.FILLED, "x") is True
    assert store.resolve_order(oid, store.CANCELLED, "y") is False
    assert store.get_order(oid)["status"] == store.FILLED


def test_cancelling_an_order_that_just_filled_is_refused(monkeypatch):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 90.0)["placed"]["order_id"]
    cash_before = store.get_wallet()["cash"]
    real = store.get_order

    def stale(order_id):  # read before the fill, resolved after
        row = dict(real(order_id))
        store.resolve_order(order_id, store.FILLED, "filled meanwhile")
        row["status"] = store.PENDING
        return row

    monkeypatch.setattr(store, "get_order", stale)
    out = orders.cancel_order(oid)
    monkeypatch.setattr(store, "get_order", real)
    assert "error" in out
    assert store.get_wallet()["cash"] == cash_before, "no margin handed back twice"


# ── Whole passes ──────────────────────────────────────────────────────────────

def test_a_stop_hit_between_checks_is_messaged_once(monkeypatch, sent):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    svc.open_trade("BTCUSDT", "long", 1000.0, market="spot", stop_loss=90.0)
    position = store.list_positions(store.OPEN)[0]
    _market(monkeypatch, 88.0,
            [_bar(95.0, 89.0, position["opened_ms"] + 60_000)])

    assert notify.watch_once() == {"sent": 1, "failed": 0}
    chat, text = sent[0]
    assert chat == "111"
    assert "BTCUSDT long hit its stop at 90" in text
    assert "-100.00 USDT" in text

    svc.wallet_status()  # a person reading the wallet afterwards
    assert notify.watch_once() == {"sent": 0, "failed": 0}
    assert len(sent) == 1


def test_a_stop_found_by_a_persons_read_is_still_messaged(monkeypatch, sent):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    svc.open_trade("BTCUSDT", "long", 1000.0, market="spot", take_profit=110.0)
    position = store.list_positions(store.OPEN)[0]
    _market(monkeypatch, 111.0,
            [_bar(112.0, 101.0, position["opened_ms"] + 60_000)])

    svc.wallet_status()  # the person got there before the watcher
    notify.watch_once()
    assert len(sent) == 1 and "hit its target at 110" in sent[0][1]
    assert "+100.00 USDT" in sent[0][1]


def test_a_second_wallet_is_watched_and_named(monkeypatch, sent):
    _market(monkeypatch, 100.0, [])
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0, wallet="swing")
    svc.open_trade("ETHUSDT", "short", 500.0, market="futures", stop_loss=105.0,
                   wallet="swing")
    store.select_wallet("swing")
    position = store.list_positions(store.OPEN)[0]
    store.select_wallet(None)
    _market(monkeypatch, 106.0,
            [_bar(107.0, 101.0, position["opened_ms"] + 60_000)])

    notify.watch_once()
    assert len(sent) == 1
    assert "[swing]" in sent[0][1] and "ETHUSDT short hit its stop" in sent[0][1]


def test_a_fired_alert_is_messaged_with_its_note(monkeypatch, sent):
    alert_service.create_alert("BTCUSDT", "price", "below", 72000.0,
                               exchange="BINANCE", note="support broken")

    def values(alerts):
        return {a["id"]: 71400.0 for a in alerts}, {}

    monkeypatch.setattr(alert_service, "_fetch_scanner_values", values)
    notify.watch_once()
    assert len(sent) == 1
    text = sent[0][1]
    assert "71,400" in text and "support broken" in text
    assert "below 72,000" in text, "the level reads like a price"
    assert "now off" in text
    notify.watch_once()
    assert len(sent) == 1, "a one-shot alert is not messaged again"


def test_alert_check_says_whether_push_is_on(monkeypatch, sent):
    alert_service.create_alert("BTCUSDT", "price", "above", 1e9, exchange="BINANCE")
    monkeypatch.setattr(alert_service, "_fetch_scanner_values",
                        lambda alerts: ({a["id"]: 1.0 for a in alerts}, {}))
    out = alert_service.check_alerts()
    assert out["push"] == {"telegram": "on", "checked_every_minutes": 5.0}


def test_one_broken_space_does_not_stop_the_others(monkeypatch, sent):
    spaces.add("alice")
    notify._set_chat("alice", "222")
    seen = []

    def watch(space):
        seen.append(space)
        if space is None:
            raise RuntimeError("owner's data is broken")
        return {"sent": 1, "failed": 0}

    monkeypatch.setattr(notify, "_watch_space", watch)
    assert notify.watch_once() == {"sent": 1, "failed": 0}
    assert seen == [None, "alice"]


def test_the_schedule_recipe_says_no_scheduler_is_needed(sent):
    from tradingview_mcp.core.services.onboarding_service import (
        alert_schedule_recipe,
    )

    out = alert_schedule_recipe(15)
    assert "not_needed" in out and "Telegram" in out["not_needed"]


def test_messages_read_well():
    assert notify._px(72000.0) == "72,000"
    assert notify._px(71400.5) == "71,400.50"
    assert notify._px(2.5) == "2.5"
    assert notify._px(0.000012345) == "0.000012345", "no scientific notation"
    assert notify._money(-12.5, "USDT") == "-12.50 USDT"
    assert notify._money(3, "USDT") == "+3.00 USDT"

"""Regression tests for the paper wallet's money bugs. Offline.

Each test replays a price path through a fake market: 1m bars built from
minute prices, served through the real ``bars_since`` (paging, request
sizes, the bar still forming), with the clock under the test's control.
The scenarios are the ones an audit reproduced against the wallet:

  * a stop or target moved later was tested against every bar since entry;
  * cancel and modify did not settle first, so a fill or a stop-out that
    had already happened could be undone;
  * realised P&L left the entry fee out;
  * a reset kept resting orders, and cancelling one afterwards made money;
  * the bar forming at entry or fill was scanned whole;
  * an order could fill after it expired;
  * spot asked for more bars than spot serves;
  * liquidation beat a nearer stop;
  * two parallel opens both passed the cash check.
"""
import sqlite3
import threading
import time

import pytest

from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_pricing as px
from tradingview_mcp.core.services import paper_store as store
from tradingview_mcp.core.services import paper_trading_service as svc

MIN = 60_000
HOUR = 3_600_000
T0 = 1_800_000_000_000  # on a minute and an hour boundary
STEP = {"1m": MIN, "5m": 5 * MIN, "15m": 15 * MIN, "1h": HOUR, "4h": 4 * HOUR,
        "1d": 24 * HOUR}


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_PAPER_DB", str(tmp_path / "paper.sqlite3"))
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", raising=False)
    store._initialised.clear()
    yield
    store._initialised.clear()


class Market:
    """Minute prices in, Binance-shaped klines out, at any interval."""

    def __init__(self):
        self.minutes = {}
        self.calls = []
        self.now = T0

    def bar(self, at, o, h, l, c):
        self.minutes[at // MIN * MIN] = (o, h, l, c)

    def flat(self, start, end, price):
        for t in range(start // MIN * MIN, end, MIN):
            self.minutes[t] = (price, price, price, price)

    def price(self):
        known = [t for t in self.minutes if t <= self.now]
        return self.minutes[max(known)][3]

    def klines(self, symbol, timeframe, limit=500, market="futures", end_ms=None):
        step = STEP[timeframe]
        cap = 1000 if market == "spot" else 1500
        self.calls.append({"interval": timeframe, "limit": int(limit),
                           "market": market, "end_ms": end_ms})
        limit = min(max(2, int(limit)), cap)  # what the exchange serves
        edge = self.now if end_ms is None else min(self.now, end_ms)
        last = edge // step * step
        out = []
        for k in range(limit - 1, -1, -1):
            start = last - k * step
            parts = [self.minutes[m] for m in range(start, start + step, MIN)
                     if m in self.minutes and m <= self.now]
            if not parts:
                continue
            out.append({
                "open_ms": start, "open": parts[0][0],
                "high": max(p[1] for p in parts), "low": min(p[2] for p in parts),
                "close": parts[-1][3], "complete": start + step <= self.now,
            })
        return out


@pytest.fixture
def market(monkeypatch):
    m = Market()
    real_bars_since = px.bars_since
    monkeypatch.setattr(store, "now_ms", lambda: m.now)
    monkeypatch.setattr(px, "bars_since",
                        lambda s, since, mk, now_ms=None:
                        real_bars_since(s, since, mk, now_ms=m.now))
    monkeypatch.setattr(px.bn, "get_klines", m.klines)
    monkeypatch.setattr(px, "mark_price", lambda s, mk: (m.price(), "test"))
    monkeypatch.setattr(px, "funding_cost", lambda *a, **k: (0.0, 0))
    return m


def _wallet(fee=0.0, balance=10_000.0):
    svc.reset_wallet(balance, "USDT", fee, 20.0)


def _position(pid):
    return store.get_position(pid)


# ── Dated levels: a moved level never meets the past ──────────────────────────

def test_a_trailed_stop_is_not_tested_against_lows_from_before_it(market):
    """s1: long at 100, stop 96; dip to 99, rise to 106, trail to 102.

    The old settler checked 102 against the 99 low since entry and booked
    an exit at 102 before the stop existed, with price at 106.
    """
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.bar(T0 + MIN, 100.0, 100.0, 99.0, 99.0)
    for i, price in enumerate((100, 101, 102, 103, 104, 105, 106, 106, 106)):
        market.flat(T0 + (2 + i) * MIN, T0 + (3 + i) * MIN, float(price))
    market.now = T0 + 10 * MIN + 30_000

    out = svc.modify_trade(pid, stop_loss=102.0)
    assert out["modified"]["stop_loss"] == 102.0
    assert svc.wallet_status()["open_count"] == 1, "102 was never traded after it was set"

    # Later price does come back to 102: that is a real stop-out.
    market.bar(T0 + 12 * MIN, 106.0, 106.0, 101.5, 103.0)
    market.flat(T0 + 13 * MIN, T0 + 14 * MIN, 103.0)
    market.now = T0 + 13 * MIN + 10_000
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "stop_loss" and fill["exit_price"] == 102.0
    closed = _position(pid)
    assert closed["closed_ms"] == T0 + 12 * MIN
    assert closed["closed_ms"] >= closed["opened_ms"]
    assert fill["realised_pnl"] == pytest.approx(20.0)


def test_a_lowered_target_ignores_highs_from_before_it(market):
    """s5: target 110, past high 108, target lowered to 105 at 101."""
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=90.0, take_profit=110.0)["opened"]["position_id"]
    market.bar(T0 + MIN, 100.0, 108.0, 100.0, 104.0)
    market.flat(T0 + 2 * MIN, T0 + 6 * MIN, 101.0)
    market.now = T0 + 5 * MIN + 30_000

    assert "modified" in svc.modify_trade(pid, take_profit=105.0)
    assert svc.wallet_status()["open_count"] == 1, "the 108 high came before 105 existed"

    market.bar(T0 + 7 * MIN, 101.0, 105.5, 101.0, 105.0)
    market.flat(T0 + 8 * MIN, T0 + 9 * MIN, 105.0)
    market.now = T0 + 8 * MIN + 10_000
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "take_profit" and fill["exit_price"] == 105.0
    assert _position(pid)["closed_ms"] == T0 + 7 * MIN


def test_the_entry_bar_before_the_entry_does_not_count(market):
    """A wick to 95 in the minute the trade opened, before it opened."""
    _wallet()
    market.bar(T0, 100.0, 100.0, 95.0, 100.0)
    market.now = T0 + 40_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.flat(T0 + MIN, T0 + 3 * MIN, 100.0)
    market.now = T0 + 2 * MIN + 30_000
    assert svc.wallet_status()["open_count"] == 1
    assert _position(pid)["status"] == store.OPEN


def test_an_old_position_is_not_stopped_by_a_dip_before_it_opened(market):
    """s3 B: a 16-day-old position settles on 1h bars; the entry hour holds
    a dip from forty minutes before the entry."""
    _wallet()
    market.flat(T0 - HOUR, T0 + 16 * 24 * HOUR + MIN, 100.0)
    market.bar(T0 + 10 * MIN, 100.0, 100.0, 98.5, 100.0)
    market.now = T0 + 50 * MIN
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=98.6)["opened"]["position_id"]
    market.now = T0 + 16 * 24 * HOUR
    status = svc.wallet_status()
    assert market.calls[-1]["interval"] == "1h", "a coarse bar is in play"
    assert status["open_count"] == 1
    assert _position(pid)["status"] == store.OPEN


def test_a_settled_window_is_not_read_again(market):
    """The cursor: bars already checked are never re-scanned, so a settle
    reads minutes, not the whole life of the position."""
    _wallet()
    market.flat(T0, T0 + 10 * MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.now = T0 + 5 * MIN + 10_000
    svc.wallet_status()
    assert _position(pid)["settled_through_ms"] == T0 + 5 * MIN
    # History cannot change, so a bar already settled is never checked again.
    market.bar(T0 + 2 * MIN, 100.0, 100.0, 90.0, 100.0)
    market.now = T0 + 6 * MIN + 10_000
    svc.wallet_status()
    assert _position(pid)["status"] == store.OPEN
    assert _position(pid)["settled_through_ms"] == T0 + 6 * MIN


# ── Settle before cancel and modify ───────────────────────────────────────────

def test_a_stop_already_hit_cannot_be_moved_away(market):
    """s2 A: stop 96 crossed while nobody looked; price back at 99."""
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.bar(T0 + MIN, 100.0, 100.0, 95.0, 97.0)
    market.flat(T0 + 2 * MIN, T0 + 5 * MIN, 99.0)
    market.now = T0 + 4 * MIN + 30_000

    out = svc.modify_trade(pid, stop_loss=94.0)
    assert out["error"]["code"] == "INVALID_PARAMETER"
    assert "already closed" in out["error"]["message"]
    assert out["error"]["closed_by_settlement"]["reason"] == "stop_loss"
    closed = _position(pid)
    assert closed["status"] == store.CLOSED and closed["exit_price"] == 96.0


def test_an_order_that_filled_and_stopped_cannot_be_cancelled(market):
    """s2 B: buy 95 with stop 93; price went to 92 and back to 97."""
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0,
                             stop_loss=93.0)["placed"]["order_id"]
    market.bar(T0 + MIN, 100.0, 100.0, 92.0, 94.0)
    market.flat(T0 + 2 * MIN, T0 + 4 * MIN, 97.0)
    market.now = T0 + 3 * MIN + 30_000

    out = orders.cancel_order(oid)
    assert out["error"]["status"] == store.FILLED
    assert out["error"]["position_id"]
    loss = (95.0 - 93.0) * 1000.0 / 95.0
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0 - loss)
    assert store.list_positions(store.CLOSED)[0]["close_reason"] == "stop_loss"


def test_modify_is_refused_when_the_bars_cannot_be_read(market, monkeypatch):
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]

    def down(*a, **k):
        raise RuntimeError("klines unavailable")

    monkeypatch.setattr(px, "bars_since", down)
    out = svc.modify_trade(pid, stop_loss=97.0)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert out["error"]["retryable"] is True
    assert _position(pid)["stop_loss"] == 96.0, "nothing changed"


def test_cancel_is_refused_when_the_bars_cannot_be_read(market, monkeypatch):
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0)["placed"]["order_id"]

    def down(*a, **k):
        raise RuntimeError("klines unavailable")

    monkeypatch.setattr(px, "bars_since", down)
    out = orders.cancel_order(oid)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert store.get_order(oid)["status"] == store.PENDING
    assert store.get_wallet()["cash"] == pytest.approx(9_000.0)


def _dead_feed(monkeypatch, *symbols):
    """From now on these symbols' bars cannot be read (a delisted pair)."""
    working = px.bars_since

    def bars(symbol, since, mk, now_ms=None):
        if px.normalise_symbol(symbol) in symbols:
            raise RuntimeError("Invalid symbol")
        return working(symbol, since, mk, now_ms=now_ms)

    monkeypatch.setattr(px, "bars_since", bars)


def test_a_dead_feed_cannot_hold_an_orders_margin_forever(market, monkeypatch):
    """Two resting orders on pairs whose bars then fail for good, one with a
    time limit and one without. Neither could be cancelled nor expire, so
    1,500 of margin stayed locked for as long as anyone looked."""
    _wallet(fee=0.05)
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    timed = orders.place_order("XRPUSDT", "long", 1000.0, 95.0,
                               good_for_hours=2)["placed"]["order_id"]
    open_ended = orders.place_order("ADAUSDT", "long", 500.0,
                                    95.0)["placed"]["order_id"]
    assert store.get_wallet()["cash"] == pytest.approx(8_500.0)
    _dead_feed(monkeypatch, "XRPUSDT", "ADAUSDT")

    # Within a day of the last read, a failure may be a hiccup: refused.
    market.now = T0 + 23 * HOUR
    out = orders.cancel_order(open_ended)
    assert out["error"]["code"] == "UPSTREAM_ERROR"
    assert out["error"]["retryable"] is True
    assert out["error"]["cancellable_unchecked_after"]
    status = svc.wallet_status()
    assert len(status["pending_orders"]) == 2
    assert len(status["orders_unchecked"]) == 2

    # A day past its time limit, the timed order expires without the check.
    market.now = T0 + 30_000 + 2 * HOUR + 24 * HOUR + MIN
    status = svc.wallet_status()
    done = status["orders_resolved_this_check"]
    assert [(d["order_id"], d["outcome"]) for d in done] == [
        (timed, "expired_unchecked")]
    expired = store.get_order(timed)
    assert expired["status"] == store.EXPIRED
    assert expired["resolved_ms"] == T0 + 30_000 + 2 * HOUR
    assert "could not be read" in expired["resolution"]
    assert store.get_wallet()["cash"] == pytest.approx(9_500.0)

    # The order with no time limit can now be cancelled, its margin back.
    out = orders.cancel_order(open_ended)
    assert out["cancelled"]["status"] == store.CANCELLED
    assert "could not be read" in out["cancelled"]["resolution"]
    assert "without checking" in out["price_check"]
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0)


def test_a_cancel_counts_the_day_from_the_last_bars_read(market, monkeypatch):
    """An order placed days ago whose bars were read minutes ago: a failure
    now is a hiccup, not a dead feed, so the cancel still waits."""
    _wallet()
    market.flat(T0, T0 + 4 * 24 * HOUR, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0)["placed"]["order_id"]
    market.now = T0 + 2 * 24 * HOUR
    svc.wallet_status()
    read_through = store.get_order(oid)["settled_through_ms"]
    assert read_through >= T0 + 2 * 24 * HOUR - MIN
    _dead_feed(monkeypatch, "BTCUSDT")

    market.now = T0 + 2 * 24 * HOUR + 10 * MIN
    out = orders.cancel_order(oid)
    assert out["error"]["code"] == "UPSTREAM_ERROR", "read ten minutes ago"
    assert store.get_order(oid)["status"] == store.PENDING

    market.now = read_through + 24 * HOUR + MIN
    out = orders.cancel_order(oid)
    assert out["cancelled"]["status"] == store.CANCELLED
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0)


# ── Fills ─────────────────────────────────────────────────────────────────────

def test_the_fill_bar_high_cannot_take_profit(market):
    """s2 C: buy 95 with target 98; one minute fell 100 -> 94.5, then 96.

    The fill bar's 100 high came before the fill. Taking profit on it
    booked a winner on a price the position never saw.
    """
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    orders.place_order("BTCUSDT", "long", 1000.0, 95.0, stop_loss=90.0,
                       take_profit=98.0)
    market.bar(T0 + MIN, 100.0, 100.0, 94.5, 96.0)
    for k in range(2, 6):
        market.bar(T0 + k * MIN, 96.0, 96.5, 95.5, 96.0)
    market.now = T0 + 6 * MIN
    status = svc.wallet_status()
    assert status["orders_resolved_this_check"][0]["outcome"] == "filled"
    assert status["open_count"] == 1, "price never reached 98 after the fill"


def test_an_order_does_not_fill_on_the_bar_it_was_placed_in(market):
    """The placement minute's low may be a wick from before the order."""
    _wallet()
    market.bar(T0, 100.0, 100.0, 94.0, 100.0)
    market.now = T0 + 40_000
    orders.place_order("BTCUSDT", "long", 1000.0, 95.0)
    market.flat(T0 + MIN, T0 + 3 * MIN, 100.0)
    market.now = T0 + 2 * MIN + 30_000
    status = svc.wallet_status()
    assert status["orders_resolved_this_check"] is None
    assert len(status["pending_orders"]) == 1


def test_an_order_never_fills_after_it_expired(market):
    """s2 E: good for 2h, the price came 3h later, with no check between."""
    _wallet()
    market.flat(T0, T0 + 3 * HOUR, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0,
                             good_for_hours=2)["placed"]["order_id"]
    market.bar(T0 + 3 * HOUR, 100.0, 100.0, 94.0, 96.0)
    market.flat(T0 + 3 * HOUR + MIN, T0 + 3 * HOUR + 10 * MIN, 96.0)
    market.now = T0 + 3 * HOUR + 5 * MIN
    status = svc.wallet_status()
    assert status["orders_resolved_this_check"][0]["outcome"] == "expired"
    assert store.get_order(oid)["status"] == store.EXPIRED
    assert status["open_count"] == 0
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0)


def test_an_order_waits_for_bars_that_reach_its_expiry(market):
    """Expiry runs on the bars' clock: bars that stop short of it may still
    hold the fill, so the order keeps resting until they reach it."""
    _wallet()
    market.flat(T0, T0 + 2 * HOUR - MIN, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0,
                             good_for_hours=2)["placed"]["order_id"]
    market.now = T0 + 2 * HOUR + 30_000  # past expiry; bars end before it
    svc.wallet_status()
    assert store.get_order(oid)["status"] == store.PENDING
    market.flat(T0 + 2 * HOUR - MIN, T0 + 2 * HOUR + 2 * MIN, 100.0)
    market.now = T0 + 2 * HOUR + MIN + 30_000
    svc.wallet_status()
    assert store.get_order(oid)["status"] == store.EXPIRED


def test_an_order_whose_bars_never_reach_its_expiry_still_expires(market):
    """A feed that stopped (a delisted coin) must not hold margin forever."""
    _wallet()
    market.flat(T0, T0 + HOUR, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 1000.0, 95.0,
                             good_for_hours=2)["placed"]["order_id"]
    market.now = T0 + 2 * HOUR + 23 * HOUR
    svc.wallet_status()
    assert store.get_order(oid)["status"] == store.PENDING
    market.now = T0 + 2 * HOUR + 25 * HOUR
    svc.wallet_status()
    assert store.get_order(oid)["status"] == store.EXPIRED
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0)


# ── Fees: realised P&L is net of both fees ────────────────────────────────────

def test_realised_pnl_includes_the_entry_fee(market):
    """s3 A: gross +0.70, fees 0.50 + 0.50. It was booked as a +0.20 win."""
    _wallet(fee=0.05)
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0)["opened"][
        "position_id"]
    market.flat(T0 + MIN, T0 + 2 * MIN, 100.07)
    market.now = T0 + MIN + 30_000
    closed = svc.close_trade(pid)["closed"]

    exit_fee = 100.07 * 10.0 * 0.05 / 100
    expected = 0.70 - 0.50 - exit_fee
    assert closed["realised_pnl"] == pytest.approx(expected, abs=1e-4)
    cash = store.get_wallet()["cash"]
    assert cash - 10_000.0 == pytest.approx(expected, abs=1e-6), \
        "realised P&L is what the wallet's cash actually did"

    history = svc.trade_history(include_equity_curve=True)
    stats = history["statistics"]
    assert stats["wins"] == 0 and stats["losses"] == 1
    assert stats["net_pnl"] == pytest.approx(expected, abs=1e-4)
    point = history["equity_curve"][-1]
    assert point["equity"] == pytest.approx(cash, abs=0.01)
    assert point["gross_equity"] == pytest.approx(10_000.70, abs=0.01)
    assert "entry fee" in history["cost_note"]


def test_liquidation_takes_the_margin_and_the_fee_no_more(market):
    _wallet(fee=0.05)
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    svc.open_trade("BTCUSDT", "long", 2000.0, "futures", 10.0)
    market.bar(T0 + MIN, 89.0, 89.0, 50.0, 60.0)
    market.now = T0 + MIN + 30_000
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "liquidated"
    assert fill["realised_pnl"] == pytest.approx(-(200.0 + 1.0))
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0 - 201.0)


# ── Liquidation versus a nearer stop ──────────────────────────────────────────

def test_a_stop_above_the_liquidation_price_fills_first(market):
    """s6: 10x long at 100, stop 96, liquidation 90; one bar 100 -> 89.5."""
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    svc.open_trade("BTCUSDT", "long", 2000.0, "futures", 10.0, stop_loss=96.0)
    market.bar(T0 + MIN, 100.0, 100.0, 89.5, 90.0)
    market.now = T0 + MIN + 30_000
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "stop_loss"
    assert fill["realised_pnl"] == pytest.approx(-80.0)


def test_a_bar_that_opens_through_the_liquidation_price_liquidates(market):
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    svc.open_trade("BTCUSDT", "long", 2000.0, "futures", 10.0, stop_loss=96.0)
    market.bar(T0 + MIN, 89.0, 89.0, 85.0, 86.0)
    market.now = T0 + MIN + 30_000
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "liquidated"
    assert fill["realised_pnl"] == pytest.approx(-200.0)


# ── Reset ─────────────────────────────────────────────────────────────────────

def test_a_reset_deletes_resting_orders_too(market):
    """s2 D: cancelling an order left over from before a reset paid its
    margin into the new wallet: 14,000 cash on a 10,000 start."""
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    oid = orders.place_order("BTCUSDT", "long", 4000.0, 90.0)["placed"]["order_id"]

    refused = svc.reset_wallet(10_000.0)
    assert refused["error"]["resting_orders"] == 1, "orders alone need consent too"

    out = svc.reset_wallet(10_000.0, confirm_wipe=True)
    assert out["orders_discarded"] == 1
    assert store.list_orders() == []
    assert orders.cancel_order(oid)["error"]["code"] == "RECORD_NOT_FOUND"
    assert store.get_wallet()["cash"] == pytest.approx(10_000.0)


# ── One wallet, one change at a time ──────────────────────────────────────────

def test_two_parallel_opens_cannot_overspend(monkeypatch):
    """s4: two 6,000 opens at once on a 10,000 wallet both opened (-2,006)."""
    _wallet()

    def slow_price(symbol, market):
        time.sleep(0.05)  # widen the gap between the cash check and the write
        return 100.0, "test"

    monkeypatch.setattr(px, "mark_price", slow_price)
    monkeypatch.setattr(px, "bars_since", lambda s, ms, m, now_ms=None: ([], "1m"))
    results = []

    def open_one():
        results.append(svc.open_trade("BTCUSDT", "long", 6000.0, "futures", 1.0))

    threads = [threading.Thread(target=open_one) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    opened = [r for r in results if "opened" in r]
    assert len(opened) == 1, results
    assert store.get_wallet()["cash"] == pytest.approx(4_000.0)
    assert len(store.list_positions(store.OPEN)) == 1


# ── Bars per request ──────────────────────────────────────────────────────────

def test_spot_pages_its_bars_and_never_asks_for_more_than_1000(market):
    """s3 C: spot serves 1000 bars a request; asking 1500 lost the oldest
    third of a 20-hour window, and a stop crossed in it was never seen."""
    _wallet()
    market.flat(T0, T0 + 21 * HOUR, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "spot", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.bar(T0 + HOUR, 100.0, 100.0, 95.0, 100.0)
    market.now = T0 + 20 * HOUR
    market.calls.clear()
    svc.wallet_status()
    spot = [c for c in market.calls if c["market"] == "spot"]
    assert spot and all(c["limit"] <= 1000 for c in spot)
    assert len(spot) >= 2, "the window is paged"
    assert _position(pid)["close_reason"] == "stop_loss"


def test_settle_ticks_reuse_one_request_size(market):
    """ops: the request grew by one bar a minute, so every settle made a new
    cache key in the kline cache, which never forgets one."""
    _wallet()
    market.flat(T0, T0 + 2 * HOUR, 100.0)
    market.now = T0 + 30_000
    svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0, stop_loss=96.0)
    market.calls.clear()
    for minutes in range(1, 30, 3):
        market.now = T0 + minutes * MIN + 10_000
        svc.wallet_status()
    limits = {c["limit"] for c in market.calls}
    assert limits == {100}, limits


def test_request_sizes_are_a_few_fixed_steps():
    assert px._request_size(3, 1500) == 100
    assert px._request_size(101, 1500) == 500
    assert px._request_size(501, 1500) == 1500
    assert px._request_size(501, 1000) == 1000
    assert px.pick_interval(60_000 * 1001, "spot")[0] == "5m"
    assert px.pick_interval(60_000 * 1001, "futures")[0] == "1m"


# ── The ledger check ──────────────────────────────────────────────────────────

def test_a_wallet_whose_cash_its_trades_explain_reports_no_mismatch(market):
    _wallet(fee=0.05)
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    a = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 2.0)["opened"][
        "position_id"]
    market.flat(T0 + MIN, T0 + 2 * MIN, 103.0)
    market.now = T0 + MIN + 30_000
    svc.close_trade(a)
    svc.open_trade("BTCUSDT", "short", 500.0, "futures", 5.0)
    orders.place_order("BTCUSDT", "long", 300.0, 90.0)
    assert "ledger_mismatch" not in svc.wallet_status()


def test_unexplained_cash_is_reported_and_left_alone(market):
    """The main wallet showed +33% while its trades netted under 1%."""
    _wallet(fee=0.05)
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 2.0)
    store.adjust_cash(3250.0)  # a credit no trade explains
    before = store.get_wallet()["cash"]
    status = svc.wallet_status()
    gap = status["ledger_mismatch"]
    assert gap["difference"] == pytest.approx(3250.0)
    assert gap["actual"] - gap["expected"] == pytest.approx(3250.0, abs=0.01)
    assert store.get_wallet()["cash"] == before, "stored cash is never changed"


# ── Close notes, the first stop and the history of moves ──────────────────────

def test_the_close_note_the_first_stop_and_each_move_are_kept(market):
    _wallet()
    market.flat(T0, T0 + 10 * MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.now = T0 + 2 * MIN + 30_000
    svc.modify_trade(pid, stop_loss=98.0, note="trail under the last swing")
    assert _position(pid)["initial_stop"] == 96.0, "the first stop never moves"

    levels = store.list_levels(pid)
    assert [(r["kind"], r["price"]) for r in levels] == [
        ("stop_loss", 96.0), ("stop_loss", 98.0)]
    assert levels[1]["note"] == "trail under the last swing"
    assert levels[1]["effective_ms"] == T0 + 2 * MIN + 30_000

    market.now = T0 + 3 * MIN + 30_000
    svc.close_trade(pid, note="momentum faded")
    row = svc.trade_history()["trades"][0]
    assert row["close_note"] == "momentum faded"
    assert row["initial_stop"] == 96.0 and row["final_stop"] == 98.0
    assert _position(pid)["close_note"] == "momentum faded"


def test_a_stop_added_later_is_the_first_stop(market):
    _wallet()
    market.flat(T0, T0 + 10 * MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0)["opened"][
        "position_id"]
    assert _position(pid)["initial_stop"] is None
    market.now = T0 + MIN + 30_000
    svc.modify_trade(pid, stop_loss=95.0)
    svc.modify_trade(pid, stop_loss=97.0)
    assert _position(pid)["initial_stop"] == 95.0


def test_a_filled_order_keeps_its_stop_as_the_first_stop(market):
    _wallet()
    market.flat(T0, T0 + MIN, 100.0)
    market.now = T0 + 30_000
    orders.place_order("BTCUSDT", "long", 1000.0, 95.0, stop_loss=90.0)
    market.bar(T0 + MIN, 100.0, 100.0, 94.0, 96.0)
    market.flat(T0 + 2 * MIN, T0 + 3 * MIN, 96.0)
    market.now = T0 + 2 * MIN + 30_000
    svc.wallet_status()
    position = store.list_positions(store.OPEN)[0]
    assert position["initial_stop"] == 90.0


# ── Unpriced positions ────────────────────────────────────────────────────────

def test_equity_without_every_price_is_flagged(monkeypatch):
    _wallet()
    monkeypatch.setattr(px, "mark_price", lambda s, m: (100.0, "test"))
    monkeypatch.setattr(px, "bars_since", lambda s, ms, m, now_ms=None: ([], "1m"))
    svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0)

    def down(symbol, market):
        raise RuntimeError("delisted")

    monkeypatch.setattr(px, "mark_price", down)
    status = svc.wallet_status()
    assert status["wallet"]["equity_complete"] is False
    assert "incomplete" in status["equity_note"]

    from tradingview_mcp.core.arena import rules

    detail = rules.wallet_equity_detail()
    assert detail["complete"] is False
    assert detail["unpriced"][0]["symbol"] == "BTCUSDT"
    assert rules.wallet_equity() == pytest.approx(10_000.0), "counted at margin"


# ── Migrating an existing file ────────────────────────────────────────────────

_V2_POSITIONS = """
CREATE TABLE positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
    market TEXT NOT NULL, side TEXT NOT NULL, quantity REAL NOT NULL,
    entry_price REAL NOT NULL, notional REAL NOT NULL, leverage REAL NOT NULL,
    margin REAL NOT NULL, stop_loss REAL, take_profit REAL,
    status TEXT NOT NULL, opened_at TEXT NOT NULL, opened_ms INTEGER NOT NULL,
    entry_fee REAL NOT NULL DEFAULT 0, exit_fee REAL NOT NULL DEFAULT 0,
    funding_paid REAL NOT NULL DEFAULT 0, closed_at TEXT, closed_ms INTEGER,
    exit_price REAL, realised_pnl REAL, close_reason TEXT, note TEXT)
"""
_V2_ORDERS = """
CREATE TABLE orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
    market TEXT NOT NULL, side TEXT NOT NULL, notional REAL NOT NULL,
    leverage REAL NOT NULL, margin_held REAL NOT NULL,
    limit_price REAL NOT NULL, stop_loss REAL, take_profit REAL,
    status TEXT NOT NULL, placed_at TEXT NOT NULL, placed_ms INTEGER NOT NULL,
    expires_ms INTEGER, resolved_at TEXT, resolved_ms INTEGER,
    position_id INTEGER, resolution TEXT, note TEXT)
"""
_V2_WALLET = """
CREATE TABLE wallet (
    id INTEGER PRIMARY KEY CHECK (id = 1), currency TEXT NOT NULL,
    starting_balance REAL NOT NULL, cash REAL NOT NULL, fee_pct REAL NOT NULL,
    max_leverage REAL NOT NULL, created_at TEXT NOT NULL,
    reset_count INTEGER NOT NULL DEFAULT 0, note TEXT)
"""


def _old_file(path):
    conn = sqlite3.connect(str(path))
    for ddl in (_V2_WALLET, _V2_POSITIONS, _V2_ORDERS):
        conn.execute(ddl)
    # Cash as the old code left it: 10000, plus 10.0 realised on the closed
    # trade (gross 10.5 less its 0.5 exit fee, the old rule), less that
    # trade's 0.5 entry fee, less the open trade's 100 margin and 0.05 fee.
    conn.execute("INSERT INTO wallet VALUES (1, 'USDT', 10000, 9909.45, 0.05, "
                 "20, '2026-01-01', 0, NULL)")
    conn.execute(
        "INSERT INTO positions (symbol, market, side, quantity, entry_price, "
        "notional, leverage, margin, stop_loss, take_profit, status, opened_at, "
        "opened_ms, entry_fee, exit_fee, realised_pnl, closed_ms, close_reason) "
        "VALUES ('BTCUSDT', 'futures', 'long', 10, 100, 1000, 1, 1000, 96, NULL, "
        "'closed', 't', 1, 0.5, 0.5, 10.0, 2, 'manual')")
    conn.execute(
        "INSERT INTO positions (symbol, market, side, quantity, entry_price, "
        "notional, leverage, margin, stop_loss, take_profit, status, opened_at, "
        "opened_ms, entry_fee) VALUES ('ETHUSDT', 'futures', 'long', 1, 100, "
        "100, 1, 100, 95, 110, 'open', 't', 1000, 0.05)")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()


def test_an_old_file_is_migrated_in_place_once(tmp_path, monkeypatch):
    path = tmp_path / "paper.sqlite3"
    _old_file(path)
    store._initialised.clear()
    monkeypatch.setattr(store, "now_ms", lambda: T0)

    closed = store.list_positions(store.CLOSED)[0]
    assert closed["realised_pnl"] == pytest.approx(9.5), "entry fee taken off"
    assert closed["fees_in_pnl"] == 1
    open_row = store.list_positions(store.OPEN)[0]
    assert open_row["initial_stop"] is None, "unknown for a pre-existing trade"
    # When the levels were set is not known, so they count from the upgrade.
    levels = store.list_levels(open_row["id"])
    assert {(r["kind"], r["price"], r["effective_ms"]) for r in levels} == {
        ("stop_loss", 95.0, T0), ("take_profit", 110.0, T0)}
    assert store.get_order(1) is None  # the orders table works with its new column

    # An older build opening the file writes user_version 2 back. The next
    # start runs the migration again; no row is charged its fee twice.
    with sqlite3.connect(str(path)) as conn:
        conn.execute("PRAGMA user_version = 2")
    store._initialised.clear()
    again = store.list_positions(store.CLOSED)[0]
    assert again["realised_pnl"] == pytest.approx(9.5)
    assert len(store.list_levels(open_row["id"])) == 2, "levels not duplicated"
    with sqlite3.connect(str(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == store._SCHEMA_VERSION


def test_a_migrated_wallet_passes_the_ledger_check(tmp_path, monkeypatch):
    """The old rule left the entry fee out of realised P&L, so an old wallet
    whose cash was right would fail the ledger check by the sum of its
    closed trades' entry fees. After the migration it balances."""
    path = tmp_path / "paper.sqlite3"
    _old_file(path)
    store._initialised.clear()
    monkeypatch.setattr(px, "mark_price", lambda s, m: (100.0, "test"))
    monkeypatch.setattr(px, "bars_since", lambda s, ms, m, now_ms=None: ([], "1m"))
    status = svc.wallet_status()
    assert "ledger_mismatch" not in status
    assert status["wallet"]["realised_pnl"] == pytest.approx(9.5)


def _v2_file_with(path, positions, cash=10_000.0):
    """A file as the build before dated levels left it, with these rows."""
    conn = sqlite3.connect(str(path))
    for ddl in (_V2_WALLET, _V2_POSITIONS, _V2_ORDERS):
        conn.execute(ddl)
    conn.execute("INSERT INTO wallet VALUES (1, 'USDT', 10000, ?, 0, 20, "
                 "'2026-01-01', 0, NULL)", (cash,))
    for row in positions:
        conn.execute(
            f"INSERT INTO positions ({', '.join(row)}) "
            f"VALUES ({', '.join('?' for _ in row)})", list(row.values()))
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()


def _long(**fields):
    row = dict(symbol="BTCUSDT", market="futures", side="long", quantity=10.0,
               entry_price=100.0, notional=1000.0, leverage=1.0, margin=1000.0,
               stop_loss=None, take_profit=None, status="open", opened_at="t",
               opened_ms=T0, entry_fee=0.0)
    row.update(fields)
    return row


def test_an_upgrade_does_not_test_a_trailed_spot_stop_against_old_lows(
        tmp_path, market):
    """Spot long at 100 with stop 96; a dip to 99 an hour in; the old build
    trailed the stop to 102 at 20 hours with price at 105. Old spot reads
    saw only the newest 1000 bars, so they never met the dip. Dating the
    backfilled stop from the open closed the trade at 102 at the upgrade,
    stamped seconds after the open, with price at 105."""
    market.flat(T0, T0 + HOUR, 100.0)
    market.bar(T0 + HOUR, 100.0, 100.0, 99.0, 100.0)
    market.flat(T0 + HOUR + MIN, T0 + 21 * HOUR, 105.0)
    _v2_file_with(tmp_path / "paper.sqlite3",
                  [_long(market="spot", stop_loss=102.0, opened_ms=T0 + 30_000)],
                  cash=9_000.0)
    store._initialised.clear()

    upgrade = T0 + 20 * HOUR + 5 * MIN
    market.now = upgrade
    status = svc.wallet_status()
    assert status["open_count"] == 1, "102 was set at 20h; the 99 low came at 1h"
    pid = status["open_positions"][0]["position_id"]
    assert [(r["kind"], r["price"], r["effective_ms"])
            for r in store.list_levels(pid)] == [("stop_loss", 102.0, upgrade)]

    # From the upgrade on, the stop is enforced as usual.
    market.bar(T0 + 20 * HOUR + 10 * MIN, 105.0, 105.0, 101.5, 103.0)
    market.now = T0 + 20 * HOUR + 12 * MIN
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "stop_loss" and fill["exit_price"] == 102.0
    assert store.get_position(pid)["closed_ms"] == T0 + 20 * HOUR + 10 * MIN


def test_a_stop_moved_by_an_older_build_is_enforced_after_the_upgrade(market):
    """A rollback: this build opens a long at 100 with stop 96; the older
    build moves the stop to 98 by writing the column alone. Settlement kept
    using the 96 row while the wallet showed 98, so a later dip to 97.5
    did not stop it."""
    _wallet()
    market.flat(T0, T0 + 40 * MIN, 100.0)
    market.now = T0 + 30_000
    pid = svc.open_trade("BTCUSDT", "long", 1000.0, "futures", 1.0,
                         stop_loss=96.0)["opened"]["position_id"]
    market.now = T0 + 10 * MIN
    svc.wallet_status()

    conn = sqlite3.connect(str(store.db_path()))
    conn.execute("UPDATE positions SET stop_loss = 98 WHERE id = ?", (pid,))
    conn.execute("PRAGMA user_version = 2")  # what the older build writes
    conn.commit()
    conn.close()
    store._initialised.clear()  # this build starts again

    # The dip to 97 came before the upgrade, and when the stop moved to 98
    # is not known, so it is not taken as a stop-out at 98.
    market.bar(T0 + 40 * MIN, 100.0, 100.0, 97.0, 100.0)
    market.flat(T0 + 41 * MIN, T0 + 46 * MIN, 100.0)
    market.now = T0 + 45 * MIN
    status = svc.wallet_status()
    assert status["open_count"] == 1
    assert status["open_positions"][0]["stop_loss"] == 98.0
    last = store.list_levels(pid)[-1]
    assert (last["kind"], last["price"], last["effective_ms"]) == (
        "stop_loss", 98.0, T0 + 45 * MIN)
    assert "older build" in last["note"]

    market.bar(T0 + 47 * MIN, 100.0, 100.0, 97.5, 99.0)
    market.flat(T0 + 48 * MIN, T0 + 50 * MIN, 99.0)
    market.now = T0 + 49 * MIN
    fill = svc.wallet_status()["settled_this_check"][0]
    assert fill["reason"] == "stop_loss" and fill["exit_price"] == 98.0
    assert store.get_position(pid)["initial_stop"] == 96.0


def test_a_rerun_migration_adds_rows_only_where_a_column_moved(monkeypatch):
    """After a rollback each open position's columns are compared with its
    latest dated rows: unchanged ones get nothing, a stop the older build
    added becomes the first stop, and a position the older build opened
    gets rows from the upgrade on."""
    clock = {"now": T0}
    monkeypatch.setattr(store, "now_ms", lambda: clock["now"])
    store.reset_wallet(10_000.0, "USDT", 0.0, 20.0)
    kept = store.add_position(**_long(stop_loss=96.0, take_profit=110.0,
                                      opened_ms=T0 - HOUR))["id"]
    no_stop = store.add_position(**_long(take_profit=110.0,
                                         opened_ms=T0 - HOUR))["id"]
    # A filled order's target counts from the bar after the fill, which can
    # be ahead of the clock when the older build moves it.
    ahead = store.add_position(target_from_ms=T0 + HOUR + MIN,
                               **_long(take_profit=110.0, opened_ms=T0))["id"]

    conn = sqlite3.connect(str(store.db_path()))
    conn.execute("UPDATE positions SET stop_loss = 95 WHERE id = ?", (no_stop,))
    conn.execute("UPDATE positions SET take_profit = 108 WHERE id = ?", (ahead,))
    conn.execute(
        "INSERT INTO positions (symbol, market, side, quantity, entry_price, "
        "notional, leverage, margin, stop_loss, status, opened_at, opened_ms, "
        "entry_fee) VALUES ('ETHUSDT', 'futures', 'long', 1, 100, 100, 1, 100, "
        "90, 'open', 't', ?, 0)", (T0 + 10 * MIN,))
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()
    store._initialised.clear()
    clock["now"] = T0 + HOUR

    assert len(store.list_levels(kept)) == 2, "nothing moved, nothing added"
    added = store.list_levels(no_stop)[-1]
    assert (added["kind"], added["price"], added["effective_ms"]) == (
        "stop_loss", 95.0, T0 + HOUR)
    assert store.get_position(no_stop)["initial_stop"] == 95.0
    moved = store.list_levels(ahead)
    assert [(r["price"], r["effective_ms"]) for r in moved] == [
        (110.0, T0 + HOUR + MIN), (108.0, T0 + HOUR + MIN)]
    assert px.level_in_force(moved, "take_profit", T0 + HOUR + MIN) == 108.0
    opened_by_old = store.list_positions(store.OPEN)[0]
    assert opened_by_old["symbol"] == "ETHUSDT"
    assert opened_by_old["initial_stop"] is None, "unknown: it had no rows"
    assert [(r["kind"], r["price"], r["effective_ms"])
            for r in store.list_levels(opened_by_old["id"])] == [
        ("stop_loss", 90.0, T0 + HOUR)]

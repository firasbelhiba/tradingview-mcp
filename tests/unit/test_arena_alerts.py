"""Arena health and drawdown alerts, from the owner's watcher pass.
Offline: prices are faked and nothing reaches Telegram.

What matters most:
  * a recorder, runner or price feed that stops is said once, and its
    return once, only on proof (a fresh pass, a new price): a restart or the
    arena's end is not a recovery; a runner with Claude agents off is not a
    problem while it beats; nothing is said in the first minutes after a
    restart, and /status says "not checked yet" then, not "ok";
  * a warning still waiting (muted) when the problem ends becomes one
    message, not "down" then "back";
  * per agent, a drawdown line at most once per UTC day, the daily-loss
    block once per UTC day, the floor once per fall (not every day it stays
    below), and what one pass finds is one message;
  * all of it goes through the outbox: mute holds it, and it is the owner's.
"""
import pytest

from tradingview_mcp.core import daily_summary as ds
from tradingview_mcp.core import notify
from tradingview_mcp.core.arena import journal, service, store
from tradingview_mcp.core.services import paper_orders as orders
from tradingview_mcp.core.services import paper_store as wallet_store
from tradingview_mcp.core.services import paper_trading_service as svc

HOUR = 3_600_000
MIN = 60_000


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_WATCH_MINUTES", "TRADINGVIEW_MCP_QUIET_HOURS",
                "TRADINGVIEW_MCP_ARENA_TELEGRAM", "TRADINGVIEW_MCP_DRAWDOWN_ALERTS",
                "TRADINGVIEW_MCP_ARENA_TICK_MINUTES", "TRADINGVIEW_MCP_AGENTS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "111")
    monkeypatch.setattr(ds, "maybe_queue", lambda *a, **k: False)
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * HOUR)
    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (100.0, "test"))
        monkeypatch.setattr(mod, "bars_since", lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))
    # Nothing reaches Telegram: a flush records what it would have sent.
    monkeypatch.setattr(notify, "send_message", lambda chat, text, bot_token=None: None)
    for mod in (notify, store, journal, wallet_store):
        mod._initialised.clear()
    yield tmp_path
    for mod in (notify, store, journal, wallet_store):
        mod._initialised.clear()


def _arena(rules=None, **kw):
    out = service.create_arena("war", starting_balance=10_000, title="December war",
                               rules=rules, **kw)
    assert "created" in out, out
    return store.get_arena("war")


def _agent(name="bot"):
    out = service.add_agent("war", name, "trend following on BTC")
    assert "agent" in out, out
    return store.agent_by_name(store.get_arena("war")["id"], name)


def _healthy(arena, now):
    """Fresh heartbeats and a fresh BTC row: nothing to say."""
    store.set_setting("heartbeat-recorder", str(now))
    store.set_setting("heartbeat-runner", str(now))
    store.record_equity(arena["id"], 0, now, 10_000, price=100)


def _queued(prefix=""):
    with notify._connect() as conn:
        rows = conn.execute("SELECT key, text, sent_at FROM messages ORDER BY id").fetchall()
    return [dict(r) for r in rows if r["key"].startswith(prefix)]


# ── Health ────────────────────────────────────────────────────────────────────

def test_a_stalled_recorder_is_said_once_and_its_return_once():
    arena = _arena()
    now = store.now_ms()
    _healthy(arena, now)
    store.set_setting("heartbeat-recorder", str(now - 40 * MIN))
    assert notify.arena_watch(now) == {"health": 1, "drawdown": 0}
    assert notify.arena_watch(now + 5 * MIN)["health"] == 0, "said once"
    (warning,) = _queued("health:")
    assert warning["text"].startswith("⚠️ The arena recorder has made no pass for 40 min")
    assert "late after 15 min" in warning["text"]

    notify.flush()   # delivered before it came back
    store.set_setting("heartbeat-recorder", str(now + 10 * MIN))
    assert notify.health_check(now + 10 * MIN) == 1
    (back,) = _queued("health-ok:")
    assert back["text"].startswith("✅ The arena recorder is working again")
    assert notify.health_check(now + 15 * MIN) == 0


def test_a_runner_with_claude_agents_off_is_fine_while_it_beats():
    from tradingview_mcp.core.arena import runner

    arena = _arena()
    _agent()
    now = store.now_ms()
    _healthy(arena, now)
    assert runner.enabled()[0] is False
    assert notify.health_problems(now) == {}


def test_a_runner_that_stops_beating_is_said():
    arena = _arena()
    now = store.now_ms()
    _healthy(arena, now)
    store.set_setting("heartbeat-runner", str(now - 2 * HOUR))
    problems = notify.health_problems(now)
    assert set(problems) == {"runner"}
    assert "has made no pass for 2.0 h" in problems["runner"]
    assert "Agents are not being run." in problems["runner"]


def test_a_dead_price_feed_is_said_and_its_return():
    arena = _arena()
    now = store.now_ms() + 2 * HOUR
    store.set_setting("heartbeat-recorder", str(now))
    store.set_setting("heartbeat-runner", str(now))
    store.record_equity(arena["id"], 0, now - 30 * MIN, 10_000, price=100)
    problems = notify.health_problems(now)
    assert set(problems) == {"feed"}
    assert "No BTCUSDT price recorded for 30 min while the recorder runs" in problems["feed"]
    assert notify.health_check(now) == 1
    notify.flush()
    store.record_equity(arena["id"], 0, now + 5 * MIN, 10_000, price=100)
    assert notify.health_check(now + 5 * MIN) == 1
    assert [r["key"].split(":")[0] for r in _queued("health")] == ["health", "health-ok"]


def test_a_stalled_recorder_is_not_also_blamed_on_the_feed():
    arena = _arena()
    now = store.now_ms() + 2 * HOUR
    store.set_setting("heartbeat-recorder", str(now - HOUR))
    store.set_setting("heartbeat-runner", str(now))
    assert set(notify.health_problems(now)) == {"recorder"}


def test_nothing_is_said_just_after_a_restart(monkeypatch):
    arena = _arena()
    now = store.now_ms()
    monkeypatch.setattr(service, "_STARTED_MS", now - MIN)
    store.record_equity(arena["id"], 0, now - HOUR, 10_000, price=100)
    assert notify.health_problems(now) == {}


def test_nothing_is_said_when_no_arena_runs():
    arena = _arena()
    store.update_arena(arena["id"], ends_ms=store.now_ms() - HOUR)
    assert notify.health_problems(store.now_ms()) == {}


def test_a_warning_still_waiting_when_it_ends_becomes_one_message():
    arena = _arena()
    now = store.now_ms()
    _healthy(arena, now)
    notify.mute()
    store.set_setting("heartbeat-recorder", str(now - 40 * MIN))
    notify.health_check(now)
    store.set_setting("heartbeat-recorder", str(now + 5 * MIN))
    assert notify.health_check(now + 5 * MIN) == 0
    rows = _queued("health")
    assert len(rows) == 1
    assert rows[0]["text"].startswith("ℹ️ The arena recorder stopped for about")
    assert "working again" in rows[0]["text"]


def test_a_restart_mid_outage_is_not_called_a_recovery(monkeypatch):
    # Just after a restart nothing is judged late; that is not proof the
    # recorder is back, and saying so would be followed by a second warning.
    arena = _arena()
    now = store.now_ms()
    _healthy(arena, now)
    store.set_setting("heartbeat-recorder", str(now - 40 * MIN))
    assert notify.health_check(now) == 1
    notify.flush()
    later = now + 5 * MIN
    monkeypatch.setattr(service, "_STARTED_MS", later - 30_000)   # a deploy
    store.record_equity(arena["id"], 0, later, 10_000, price=100)
    assert notify.health_check(later) == 0
    assert notify.health_check(later + 20 * MIN) == 0, "still the same episode"
    assert [r["key"].split(":")[0] for r in _queued("health")] == ["health"]

    _healthy(arena, later + 25 * MIN)   # a fresh pass: really back
    assert notify.health_check(later + 25 * MIN) == 1
    (back,) = _queued("health-ok:")
    assert back["text"].startswith("✅ The arena recorder is working again "
                                   "(it was down for about 30 min)")


def test_a_fresh_pass_just_after_a_restart_is_a_recovery(monkeypatch):
    arena = _arena()
    now = store.now_ms()
    _healthy(arena, now)
    store.set_setting("heartbeat-runner", str(now - 2 * HOUR))
    notify.health_check(now)
    notify.flush()
    later = now + 10 * MIN
    monkeypatch.setattr(service, "_STARTED_MS", later - 60_000)
    store.set_setting("heartbeat-runner", str(later - 30_000))
    assert notify.health_check(later) == 1
    assert _queued("health-ok:runner")


def test_an_arena_that_ends_mid_outage_is_not_called_a_recovery():
    arena = _arena(days=1)
    now = store.now_ms()
    _healthy(arena, now)
    store.set_setting("heartbeat-recorder", str(now - 40 * MIN))
    assert notify.health_check(now) == 1
    notify.flush()
    assert notify.health_check(now + 2 * 86_400_000) == 0
    assert _queued("health-ok:") == []
    assert notify._get("health-recorder") is None, "the episode is closed"


def test_a_restart_mid_feed_outage_waits_for_a_new_price(monkeypatch):
    arena = _arena()
    now = store.now_ms() + 2 * HOUR
    store.set_setting("heartbeat-recorder", str(now))
    store.set_setting("heartbeat-runner", str(now))
    store.record_equity(arena["id"], 0, now - 30 * MIN, 10_000, price=100)
    assert notify.health_check(now) == 1
    notify.flush()
    monkeypatch.setattr(service, "_STARTED_MS", now + 4 * MIN)
    store.set_setting("heartbeat-recorder", str(now + 5 * MIN))
    assert notify.health_check(now + 5 * MIN) == 0, "no new price: not back"
    store.record_equity(arena["id"], 0, now + 10 * MIN, 10_000, price=100)
    assert notify.health_check(now + 10 * MIN) == 1
    assert _queued("health-ok:feed")


def test_a_late_recorder_hides_the_feed_warning_but_does_not_mend_it():
    arena = _arena()
    now = store.now_ms() + 2 * HOUR
    store.set_setting("heartbeat-recorder", str(now))
    store.set_setting("heartbeat-runner", str(now))
    store.record_equity(arena["id"], 0, now - 30 * MIN, 10_000, price=100)
    notify.health_check(now)
    notify.flush()
    # The recorder stops too: the feed is no longer judged, not fixed.
    store.set_setting("heartbeat-runner", str(now + 40 * MIN))
    assert notify.health_check(now + 40 * MIN) == 1
    assert _queued("health-ok:") == []
    assert [r["key"].split(":")[1] for r in _queued("health:")] == ["feed", "recorder"]


def test_status_just_after_a_restart_says_not_checked_yet(monkeypatch):
    arena = _arena()
    _agent()
    now = store.now_ms()
    store.set_setting("heartbeat-recorder", str(now - 45 * MIN))
    store.set_setting("heartbeat-runner", str(now - 45 * MIN))
    store.record_equity(arena["id"], 0, now, 10_000, price=100)
    monkeypatch.setattr(service, "_STARTED_MS", now - 30_000)
    status = ds.status_text()
    assert "Recorder: starting up, last pass 45 min ago (not checked yet)" in status
    assert "Runner: starting up, last pass 45 min ago (not checked yet)" in status
    assert ": ok," not in status
    line = ds._health_line(now)
    assert "on time" not in line
    assert "recorder starting up (last pass 45 min ago, not checked yet)" in line
    assert "runner starting up (last pass 45 min ago, not checked yet)" in line


def test_status_with_no_arena_running_does_not_call_an_old_pass_ok():
    arena = _arena()
    now = store.now_ms()
    store.update_arena(arena["id"], ends_ms=now - HOUR)
    store.set_setting("heartbeat-recorder", str(now - 3 * HOUR))
    store.set_setting("heartbeat-runner", str(now))
    status = ds.status_text()
    assert "Recorder: idle, last pass 3.0 h ago (no arena running)" in status
    assert "Runner: ok, last pass 0 min ago" in status


def test_arena_messages_off_silences_the_watch(monkeypatch):
    arena = _arena()
    now = store.now_ms()
    store.set_setting("heartbeat-recorder", str(now - HOUR))
    monkeypatch.setenv("TRADINGVIEW_MCP_ARENA_TELEGRAM", "off")
    assert notify.arena_watch(now) == {"health": 0, "drawdown": 0}
    assert _queued() == []


def test_no_watch_without_an_arena_or_a_chat(monkeypatch, tmp_path):
    assert notify.arena_watch() == {"health": 0, "drawdown": 0}
    assert not (tmp_path / "arena").exists(), "no arena file is made"
    _arena()
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID")
    assert notify.arena_watch() == {"health": 0, "drawdown": 0}


def test_a_broken_check_does_not_stop_the_other(monkeypatch, capsys):
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    now = store.now_ms()
    _healthy(arena, now)
    store.record_equity(arena["id"], bot["id"], now, 8_800)

    def broken(now_ms=None):
        raise RuntimeError("store locked")

    monkeypatch.setattr(notify, "health_problems", broken)
    assert notify.arena_watch(now) == {"health": 0, "drawdown": 1}
    assert "arena health check failed" in capsys.readouterr().err


# ── Drawdown ──────────────────────────────────────────────────────────────────

def test_drawdown_lines_come_from_the_setting(monkeypatch):
    assert notify.drawdown_levels() == (5.0, 10.0)
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "7.5%, 3")
    assert notify.drawdown_levels() == (3.0, 7.5)
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "off")
    assert notify.drawdown_levels() == ()
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "lots")
    assert notify.drawdown_levels() == (5.0, 10.0)


def test_each_drawdown_line_is_said_once_a_day():
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    now = store.now_ms()
    store.record_equity(arena["id"], bot["id"], now - 2 * HOUR, 11_000)
    store.record_equity(arena["id"], bot["id"], now, 10_400)
    assert notify.drawdown_check(now) == 1
    (first,) = _queued("arena-dd:")
    assert first["text"].startswith("📉 bot · December war: 5.5% below its peak "
                                    "(11,000.00 → 10,400.00 USDT at ")
    assert "past the 5% alert line" in first["text"]
    assert notify.drawdown_check(now) == 0, "not again while it stays down"

    store.record_equity(arena["id"], bot["id"], now, 9_800)
    assert notify.drawdown_check(now) == 1
    assert "past the 10% alert line" in _queued("arena-dd:")[-1]["text"]

    store.record_equity(arena["id"], bot["id"], now, 10_950)   # back near the peak
    assert notify.drawdown_check(now) == 0
    store.record_equity(arena["id"], bot["id"], now, 10_400)   # down again, same day
    assert notify.drawdown_check(now) == 0, "once per line per day"
    assert len(_queued("arena-dd:")) == 2


def test_a_jump_past_two_lines_is_one_message():
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 8_700)
    assert notify.drawdown_check() == 1
    (only,) = _queued("arena-dd:")
    assert "13.0% below its peak" in only["text"] and "past the 10% alert line" in only["text"]


def test_the_daily_loss_rule_blocking_an_agent_is_said_once_a_day(monkeypatch):
    # The drawdown lines off: a rule block still alerts, and alone here.
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "off")
    arena = _arena()
    bot = _agent()
    now = store.now_ms()
    midnight = now - now % 86_400_000
    store.record_equity(arena["id"], bot["id"], midnight - HOUR + MIN, 10_000)
    store.record_equity(arena["id"], bot["id"], now, 9_300)
    notify.drawdown_check(now)
    notify.drawdown_check(now)
    (blocked,) = _queued("arena-dayloss:")
    assert blocked["text"].startswith("🛑 bot · December war: down 7.0% today "
                                      "(10,000.00 → 9,300.00 USDT at ")
    assert "6% daily-loss rule blocks its new trades until 00:00 UTC" in blocked["text"]


def test_the_total_drawdown_floor_blocking_an_agent_is_said(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "off")
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 7_400)
    notify.drawdown_check()
    (floor,) = _queued("arena-floor:")
    assert floor["text"].startswith("🛑 bot · December war: 26.0% below its start")
    assert "25% drawdown rule blocks its new trades" in floor["text"]


def test_an_agent_below_its_floor_is_told_once_per_fall_not_every_day(monkeypatch):
    # A blocked agent usually stays below its floor: a message every UTC day
    # for the rest of the arena would say nothing new.
    arena = _arena(rules={"max_daily_loss_pct": 90.0}, days=10)
    bot = _agent()
    clock = {"now": store.now_ms()}
    monkeypatch.setattr(store, "now_ms", lambda: clock["now"])
    counts = []
    for day in range(5):
        clock["now"] += 86_400_000 if day else 0
        store.record_equity(arena["id"], bot["id"], clock["now"], 7_000)
        counts.append(notify.drawdown_check())
    assert counts == [1, 0, 0, 0, 0]
    assert len(_queued("arena-floor:")) == 0, "day 0 told it, with the rest, in one message"

    clock["now"] += 3_600_000
    store.record_equity(arena["id"], bot["id"], clock["now"], 8_000)   # back above
    assert notify.drawdown_check() == 0
    clock["now"] += 3_600_000
    store.record_equity(arena["id"], bot["id"], clock["now"], 7_200)   # below again
    assert notify.drawdown_check() == 1
    (again,) = _queued("arena-floor:")
    assert again["text"].startswith("🛑 bot · December war: 28.0% below its start")


def test_the_first_pass_after_a_deploy_is_one_message_per_agent():
    # Past the 10% line, the daily loss and the floor at once: one message.
    arena = _arena()
    bot = _agent()
    other = _agent("calm")
    now = store.now_ms()
    store.record_equity(arena["id"], bot["id"], now, 7_000)
    store.record_equity(arena["id"], other["id"], now, 9_450)
    assert notify.drawdown_check(now) == 2
    texts = {r["text"].split(":", 1)[0]: r["text"] for r in _queued("arena-")}
    worst = texts["🛑 bot · December war"]
    assert worst.count("\n• ") == 3
    assert "• 30.0% below its peak" in worst and "past the 10% alert line" in worst
    assert "• down 30.0% today" in worst and "6% daily-loss rule" in worst
    assert "• 30.0% below its start" in worst and "25% drawdown rule" in worst
    assert texts["📉 calm · December war"].startswith(
        "📉 calm · December war: 5.5% below its peak")
    assert notify.drawdown_check(now) == 0, "nothing new on the next pass"


def test_retired_agents_and_finished_arenas_are_left_alone():
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 8_000)
    service.retire_agent("war", "bot")
    assert notify.drawdown_check() == 0
    other = _agent("bot2")
    store.record_equity(arena["id"], other["id"], store.now_ms(), 8_000)
    store.update_arena(arena["id"], ends_ms=store.now_ms() - MIN)
    assert notify.drawdown_check() == 0


def test_the_watcher_sends_a_drawdown_to_the_owner_unless_muted(monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_message",
                        lambda chat, text, bot_token=None: sent.append((chat, text)))
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    now = store.now_ms()
    _healthy(arena, now)
    store.record_equity(arena["id"], bot["id"], now, 9_400)
    notify.mute()
    notify.watch_once()
    assert sent == [], "held while muted"
    notify.unmute()
    notify.watch_once()
    assert len(sent) == 1
    chat, text = sent[0]
    assert chat == "111" and "6.0% below its peak" in text


def test_no_drawdown_message_when_the_lines_are_off(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_DRAWDOWN_ALERTS", "off")
    arena = _arena(rules={"max_daily_loss_pct": 90.0})
    bot = _agent()
    store.record_equity(arena["id"], bot["id"], store.now_ms(), 8_000)
    assert notify.drawdown_check() == 0


def test_messages_read_in_plain_time_spans():
    assert notify._span(30) == "0 min"
    assert notify._span(40 * 60) == "40 min"
    assert notify._span(150 * 60) == "2.5 h"
    assert notify._span(3 * 86400) == "3.0 days"
    assert notify._span(None) == "?"

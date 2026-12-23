"""Telegram delivery: token safety, setup, failures, pacing, mute, quiet
hours, stale messages. Offline: every Telegram call is faked.

What matters most:
  * the bot token never reaches a terminal, a log or the database, whatever
    Telegram or the network answers;
  * a delivery that keeps failing says so in the status, instead of "on";
  * Telegram's 429 stops the pass until the time it asks for, and news is
    never delivered out of order;
  * muted or quiet means nothing is sent, and resuming does not replay a
    flood of old news.
"""
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests

from tradingview_mcp.core import daily_summary as ds
from tradingview_mcp.core import notify, spaces

TOKEN = "123456:SECRET-tok_en"
# The real scheduler, kept before the fixture below stands it in.
_REAL_MAYBE_QUEUE = ds.maybe_queue


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "TRADINGVIEW_MCP_WATCH_MINUTES",
                "TRADINGVIEW_MCP_QUIET_HOURS", "TRADINGVIEW_MCP_TIMEZONE",
                "TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "TRADINGVIEW_MCP_PAPER_DB",
                "TRADINGVIEW_MCP_ALERTS_DB"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", TOKEN)
    monkeypatch.setattr(ds, "maybe_queue", lambda *a, **k: False)
    waits = []
    monkeypatch.setattr(notify, "_wait", waits.append)
    notify._initialised.clear()
    yield waits
    notify._initialised.clear()


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", "111")


class _Resp:
    _REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized",
                403: "Forbidden", 404: "Not Found", 429: "Too Many Requests",
                502: "Bad Gateway"}

    def __init__(self, status, body=None, text=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else json.dumps(body)
        self.reason = self._REASONS.get(status, "")

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


def _telegram(monkeypatch, answers):
    """Fake the Bot API. ``answers`` maps a method to a response, a list of
    responses (taken in turn) or an exception to raise."""
    calls = []

    def answer(url, payload):
        method = url.rsplit("/", 1)[1]
        calls.append((method, payload))
        reply = answers[method]
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(requests, "get", lambda url, timeout=None: answer(url, None))
    monkeypatch.setattr(requests, "post",
                        lambda url, json=None, timeout=None: answer(url, json))
    return calls


def _ok(result=True):
    return _Resp(200, {"ok": True, "result": result})


def _refused(status, description, **extra):
    return _Resp(status, {"ok": False, "error_code": status,
                          "description": description, **extra})


def _sends(calls):
    return [p["text"] for m, p in calls if m == "sendMessage"]


def _age(key, hours, ref=None):
    """Make a queued message ``hours`` older than ``ref`` (epoch; now)."""
    base = datetime.fromtimestamp(ref, tz=timezone.utc) if ref else datetime.now(timezone.utc)
    then = (base - timedelta(hours=hours)).isoformat(timespec="seconds")
    with sqlite3.connect(notify.outbox_path()) as conn:
        conn.execute("UPDATE messages SET created_at = ? WHERE key = ?", (then, key))


def _row(key):
    with notify._connect() as conn:
        row = conn.execute("SELECT * FROM messages WHERE key = ?", (key,)).fetchone()
    return dict(row) if row else None


def _epoch(hour, minute=0):
    return datetime(2026, 12, 23, hour, minute, tzinfo=timezone.utc).timestamp()


# ── The token never shows ─────────────────────────────────────────────────────

def test_chats_with_a_refused_token_prints_no_token(monkeypatch, capsys):
    _telegram(monkeypatch, {"getUpdates": _refused(401, "Unauthorized")})
    assert notify.main(["chats"]) == 1
    out = capsys.readouterr()
    assert "Telegram refused: HTTP 401: Unauthorized" in out.out
    assert TOKEN not in out.out + out.err
    assert "SECRET" not in out.out + out.err


def test_a_network_error_carrying_the_url_prints_no_token(monkeypatch, capsys):
    url_error = requests.ConnectionError(
        f"HTTPSConnectionPool(host='api.telegram.org'): Max retries exceeded "
        f"with url: /bot{TOKEN}/getUpdates")
    _telegram(monkeypatch, {"getUpdates": url_error})
    assert notify.main(["chats"]) == 1
    out = capsys.readouterr()
    assert "could not reach Telegram (ConnectionError)" in out.out
    assert TOKEN not in out.out + out.err


def test_the_raised_error_hides_the_original_from_any_traceback(monkeypatch):
    _telegram(monkeypatch, {"getMe": requests.Timeout(f"/bot{TOKEN}/getMe")})
    with pytest.raises(notify.SendFailed) as err:
        notify.bot_username()
    assert err.value.__suppress_context__ is True
    assert err.value.__cause__ is None
    assert TOKEN not in str(err.value)


def test_a_body_that_is_not_json_is_scrubbed(monkeypatch):
    _telegram(monkeypatch, {"sendMessage": _Resp(502, None, text=f"proxy error at /bot{TOKEN}/x")})
    with pytest.raises(notify.SendFailed) as err:
        notify.send_message("111", "hi")
    assert TOKEN not in err.value.reason
    assert "bot<token>" in err.value.reason


def test_scrub_removes_any_bot_token():
    assert TOKEN not in notify._scrub(f"for url: https://api.telegram.org/bot{TOKEN}/x")
    assert notify._scrub("bot987:abc-DEF_1 failed") == "bot<token> failed"


# ── Check and setup ───────────────────────────────────────────────────────────

def test_check_shows_only_the_bots_username(monkeypatch, capsys):
    _telegram(monkeypatch, {"getMe": _ok({"id": 1, "username": "RobaBot"})})
    assert notify.main(["check"]) == 0
    out = capsys.readouterr().out
    assert "@RobaBot" in out and TOKEN not in out


def test_check_with_a_revoked_token_says_so(monkeypatch, capsys):
    _telegram(monkeypatch, {"getMe": _refused(401, "Unauthorized")})
    assert notify.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "Telegram refused the token: HTTP 401: Unauthorized" in out
    assert "@BotFather" in out and TOKEN not in out


def test_check_without_a_token(monkeypatch, capsys):
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN")
    assert notify.main(["check"]) == 1
    assert "not set" in capsys.readouterr().out


def _update(chat_id, first="Firas", kind="private", text="/start"):
    return {"update_id": chat_id, "message": {
        "text": text, "chat": {"id": chat_id, "type": kind, "first_name": first}}}


def test_setup_finds_the_one_chat_and_tests_it(monkeypatch, capsys):
    calls = _telegram(monkeypatch, {
        "getMe": _ok({"username": "RobaBot"}),
        "getUpdates": _ok([_update(4242), _update(-100, "Group", "group")]),
        "sendMessage": _ok({}),
    })
    assert notify.main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "TRADINGVIEW_MCP_TELEGRAM_CHAT_ID=4242" in out
    assert "-100" not in out, "groups are not offered as the owner's chat"
    assert [p["chat_id"] for m, p in calls if m == "sendMessage"] == ["4242"]
    assert TOKEN not in out


def test_setup_with_nobody_yet_says_what_to_do(monkeypatch, capsys):
    calls = _telegram(monkeypatch, {"getMe": _ok({"username": "RobaBot"}),
                                    "getUpdates": _ok([])})
    assert notify.main(["setup"]) == 1
    assert "send /start to @RobaBot" in capsys.readouterr().out
    assert _sends(calls) == []


def test_setup_with_several_people_lists_them_and_sends_nothing(monkeypatch, capsys):
    calls = _telegram(monkeypatch, {
        "getMe": _ok({"username": "RobaBot"}),
        "getUpdates": _ok([_update(1, "Firas"), _update(2, "Ahmed")])})
    assert notify.main(["setup"]) == 1
    out = capsys.readouterr().out
    assert "CHAT_ID=1" in out and "CHAT_ID=2" in out
    assert _sends(calls) == []


def test_setup_stops_at_a_bad_token(monkeypatch, capsys):
    calls = _telegram(monkeypatch, {"getMe": _refused(404, "Not Found")})
    assert notify.main(["setup"]) == 1
    assert [m for m, _ in calls] == ["getMe"]
    assert TOKEN not in capsys.readouterr().out


def test_setup_says_when_the_chat_is_already_set(monkeypatch, owner, capsys):
    _telegram(monkeypatch, {"getMe": _ok({"username": "RobaBot"}),
                            "getUpdates": _ok([_update(111)]),
                            "sendMessage": _ok({})})
    assert notify.main(["setup"]) == 0
    assert "already the owner's chat" in capsys.readouterr().out


# ── Failing delivery shows in the status ──────────────────────────────────────

def test_a_revoked_token_shows_as_failing_not_on(monkeypatch, owner, capsys):
    _telegram(monkeypatch, {"sendMessage": _refused(401, "Unauthorized")})
    notify.record("a", "one")
    notify.record("b", "two")
    assert notify.flush() == {"sent": 0, "failed": 1}
    state = notify.status()
    assert state["telegram"] == "on"
    assert state["delivery"] == "failing: HTTP 401: Unauthorized"
    assert state["failing_since"]
    assert "last_sent_at" not in state, "nothing was ever delivered"
    assert state["unsent"] == 1, "a is given up, b waits"
    assert TOKEN not in json.dumps(state)


def test_the_reason_is_logged_once_per_kind(monkeypatch, owner, capsys):
    _telegram(monkeypatch, {"sendMessage": _Resp(502, {"ok": False, "description": "Bad Gateway"})})
    notify.record("a", "one")
    notify.flush()
    notify.flush()
    err = capsys.readouterr().err
    assert err.count("HTTP 502: Bad Gateway") == 1


def test_a_success_clears_the_failure(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": [_Resp(502, {"ok": False, "description": "x"}),
                                            _ok({})]})
    notify.record("a", "one")
    notify.flush()
    assert "delivery" in notify.status()
    assert notify.flush() == {"sent": 1, "failed": 0}
    assert notify.status() == {"telegram": "on", "checked_every_minutes": 5.0}


def test_the_command_line_status_shows_the_failure(monkeypatch, owner, capsys):
    _telegram(monkeypatch, {"sendMessage": _refused(403, "Forbidden: bot was blocked by the user")})
    notify.record("a", "one")
    notify.flush()
    assert notify.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "delivery: failing: HTTP 403: Forbidden: bot was blocked" in out


# ── Pacing, 429, order ────────────────────────────────────────────────────────

def test_messages_go_one_a_second_in_order(monkeypatch, owner, _isolated):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    for i in range(3):
        notify.record(f"k{i}", f"msg {i}")
    assert notify.flush() == {"sent": 3, "failed": 0}
    assert _sends(calls) == ["msg 0", "msg 1", "msg 2"]
    assert _isolated == [1.0, 1.0], "a pause between sends, none before the first"


def test_a_429_stops_the_pass_until_telegram_says(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": [
        _refused(429, "Too Many Requests: retry after 30",
                 parameters={"retry_after": 30}),
        _ok({})]})
    for i in range(3):
        notify.record(f"k{i}", f"msg {i}")
    assert notify.flush() == {"sent": 0, "failed": 1}
    assert len(_sends(calls)) == 1, "nothing more is tried after a 429"
    assert _row("k0")["attempts"] == 0, "a rate limit spends no attempt"
    assert notify.status()["held"] == "Telegram asked to wait"

    assert notify.flush() == {"sent": 0, "failed": 0}
    assert len(_sends(calls)) == 1, "still waiting"
    assert notify.flush(now=time.time() + 31) == {"sent": 3, "failed": 0}
    assert _sends(calls)[1:] == ["msg 0", "msg 1", "msg 2"]


def test_a_blip_stops_the_pass_so_nothing_overtakes(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": [
        _Resp(502, {"ok": False, "description": "Bad Gateway"}), _ok({})]})
    notify.record("first", "first")
    notify.record("second", "second")
    assert notify.flush() == {"sent": 0, "failed": 1}
    assert _sends(calls) == ["first"]
    assert _row("first")["attempts"] == 0, "Telegram's 502 is not the message's fault"
    assert _row("second")["attempts"] == 0
    notify.flush()
    assert _sends(calls) == ["first", "first", "second"]


def test_an_outage_gives_up_nothing_and_keeps_the_order(monkeypatch, owner):
    """Two hours of 502s (24 passes), then Telegram is back: everything
    arrives in order, the arena's final report first."""
    down = _Resp(502, {"ok": False, "description": "Bad Gateway"})
    calls = _telegram(monkeypatch, {"sendMessage": [down] * 24 + [_ok({})]})
    notify.record("arena-final-7", "🏁 final standings")
    notify.record("position:main:1:closed", "stop hit")
    notify.record("alert:3:1", "alert")
    t0 = time.time()
    for p in range(24):
        assert notify.flush(now=t0 + p * 300) == {"sent": 0, "failed": 1}
    assert _row("arena-final-7")["attempts"] == 0
    assert notify.status()["unsent"] == 3, "all three still wait"
    assert notify.flush(now=t0 + 24 * 300) == {"sent": 3, "failed": 0}
    assert _sends(calls)[-3:] == ["🏁 final standings", "stop hit", "alert"]
    assert notify.pending() == []


def test_a_network_error_costs_no_attempt_either(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": requests.ConnectionError("down")})
    notify.record("k", "hello")
    for _ in range(notify._MAX_ATTEMPTS + 3):
        notify.flush()
    assert _row("k")["attempts"] == 0
    assert [r["key"] for r in notify.pending()] == ["k"]


def test_a_message_refused_for_good_is_counted_in_the_note(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": [
        _refused(400, "Bad Request: message text is empty"), _ok({})]})
    notify.record("a", "one")
    notify.record("b", "two")
    assert notify.flush() == {"sent": 0, "failed": 1}
    assert _row("a")["attempts"] == notify._MAX_ATTEMPTS, "a is given up"
    assert notify.flush() == {"sent": 2, "failed": 0}
    note, second = _sends(calls)[1:]
    assert note.startswith("⏸ 1 older message(s) were not sent"), "nothing lost silently"
    assert "refusing" in note
    assert second == "two"


def test_a_refused_note_does_not_count_itself(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": _refused(403, "Forbidden: bot was blocked by the user")})
    notify.record("old", "old")
    _age("old", 7)
    notify.flush()      # old is dropped; the note about it is refused
    notify.flush()      # a new note, with the same count
    with notify._connect() as conn:
        notes = [r["text"] for r in conn.execute(
            "SELECT text FROM messages WHERE key LIKE 'dropped:%'")]
    assert len(notes) == 1
    assert notes[0].startswith("⏸ 1 older message(s)")


def test_a_backlog_is_capped_and_the_rest_folded(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    for i in range(30):
        notify.record(f"k{i:02d}", f"event {i}")
    assert notify.flush() == {"sent": notify._MAX_PER_PASS, "failed": 0}
    texts = _sends(calls)
    assert texts[:3] == ["event 0", "event 1", "event 2"]
    digest = texts[-1]
    assert digest.startswith("📦 11 more update(s):")
    assert "event 19" in digest and "event 29" in digest
    assert notify.pending() == []


def test_what_does_not_fit_the_digest_waits(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    for i in range(40):
        notify.record(f"k{i:02d}", f"event {i}\n" + "x" * 400)
    notify.flush()
    digest = _sends(calls)[-1]
    assert len(digest) <= notify._TEXT_LIMIT
    assert "more in the next message" in digest
    left = notify.pending()
    assert left and left[0]["key"] > "k19"
    notify.flush()
    assert notify.pending() == [], "the next pass sends the rest"


def test_a_long_message_is_cut_at_a_line_with_a_marker(owner):
    text = "\n".join(f"line {i} " + "y" * 60 for i in range(200))
    notify.record("long", text)
    stored = _row("long")["text"]
    assert len(stored) <= notify._TEXT_LIMIT
    assert stored.endswith("(cut: ask Claude for the rest)")
    assert stored.split("\n")[-2].startswith("line "), "cut between lines"


# ── Mute ──────────────────────────────────────────────────────────────────────

def test_muted_sends_nothing_until_unmuted(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.mute()
    notify.record("k", "hello")
    assert notify.flush() == {"sent": 0, "failed": 0}
    state = notify.status()
    assert state["muted_until"] == "until unmuted" and state["held"] == "muted"
    assert state["unsent"] == 1
    notify.unmute()
    assert notify.flush() == {"sent": 1, "failed": 0}
    assert _sends(calls) == ["hello"]


def test_a_mute_ends_by_itself(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.mute(datetime.now(timezone.utc) + timedelta(hours=2))
    notify.record("k", "hello")
    assert notify.flush() == {"sent": 0, "failed": 0}
    assert notify.flush(now=time.time() + 2 * 3600 + 5) == {"sent": 1, "failed": 0}
    assert notify.muted_until(time.time() + 3 * 3600) is None
    assert _sends(calls) == ["hello"]


def test_resuming_drops_old_news_with_one_note(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.mute()
    for i in range(5):
        notify.record(f"old{i}", f"stop hit {i}")
        _age(f"old{i}", 9)
    notify.record("fresh", "fresh news")
    notify.unmute()
    assert notify.flush() == {"sent": 2, "failed": 0}
    first, second = _sends(calls)
    assert first.startswith("⏸ 5 older message(s) were not sent")
    assert second == "fresh news"
    assert _row("old0")["last_error"] == "stale: not sent"


def test_the_arena_final_report_is_never_dropped(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.record("arena-final-7", "🏁 final standings")
    _age("arena-final-7", 30)
    notify.flush()
    assert _sends(calls) == ["🏁 final standings"]


def test_a_long_outage_leaves_one_note_with_the_running_count(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": _Resp(502, {"ok": False, "description": "x"})})
    for i in range(3):
        notify.record(f"a{i}", "a")
        _age(f"a{i}", 7)
    notify.flush()
    for i in range(2):
        notify.record(f"b{i}", "b")
        _age(f"b{i}", 7)
    notify.flush()
    notes = [r for r in notify.pending() if r["key"].startswith("dropped:")]
    assert len(notes) == 1
    assert notes[0]["text"].startswith("⏸ 5 older message(s)")


def test_the_note_counter_resets_once_delivered(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.record("old", "old")
    _age("old", 7)
    notify.flush()
    notify.record("old2", "old2")
    _age("old2", 7)
    notify.flush()
    notes = [r for r in notify.pending() if r["key"].startswith("dropped:")]
    assert notes == []
    with notify._connect() as conn:
        texts = [r["text"] for r in conn.execute(
            "SELECT text FROM messages WHERE key LIKE 'dropped:%' ORDER BY id")]
    assert texts[-1].startswith("⏸ 1 older message(s)")


def test_old_messages_are_cleaned_up_even_while_muted(monkeypatch, owner):
    _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.mute()
    notify.record("ancient", "x")
    _age("ancient", 31 * 24)
    notify.flush()
    assert _row("ancient") is None


def test_mute_from_the_command_line(monkeypatch, owner, capsys):
    assert notify.main(["mute", "8h"]) == 0
    assert "Muted for the owner until" in capsys.readouterr().out
    assert notify.muted_until()
    assert notify.main(["unmute"]) == 0
    assert notify.muted_until() is None
    assert notify.main(["mute", "nobody"]) == 1, "no such space"


def test_a_friends_mute_is_their_own(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    spaces.add("alice")
    notify._set_chat("alice", "222")
    assert notify.main(["mute", "alice"]) == 0
    notify.record("k", "for the owner")
    assert notify.flush() == {"sent": 1, "failed": 0}, "the owner is not muted"
    assert _sends(calls) == ["for the owner"]


# ── Quiet hours ───────────────────────────────────────────────────────────────

def test_quiet_hours_span_midnight(monkeypatch, owner):
    monkeypatch.setenv("TRADINGVIEW_MCP_QUIET_HOURS", "23:00-07:00")
    at = lambda h, m=0: datetime(2026, 12, 23, h, m, tzinfo=timezone.utc)  # noqa: E731
    assert notify.in_quiet_hours(at(23, 30)) and notify.in_quiet_hours(at(6, 59))
    assert not notify.in_quiet_hours(at(7, 0)) and not notify.in_quiet_hours(at(12))


def test_nothing_is_sent_in_quiet_hours(monkeypatch, owner):
    monkeypatch.setenv("TRADINGVIEW_MCP_QUIET_HOURS", "23:00-07:00")
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.record("k", "night news")
    assert notify.flush(now=_epoch(23, 30)) == {"sent": 0, "failed": 0}
    assert _sends(calls) == []


def test_a_night_of_quiet_hours_is_delivered_not_dropped(monkeypatch, owner):
    monkeypatch.setenv("TRADINGVIEW_MCP_QUIET_HOURS", "23:00-07:00")
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.record("k", "stop hit at 23:10")
    _age("k", 8, ref=_epoch(8, 0))   # queued at midnight, read at 08:00
    assert notify.flush(now=_epoch(8, 0)) == {"sent": 1, "failed": 0}
    assert _sends(calls) == ["stop hit at 23:10"]


def test_quiet_hours_set_here_override_the_variable(monkeypatch, owner, capsys):
    monkeypatch.setenv("TRADINGVIEW_MCP_QUIET_HOURS", "23:00-07:00")
    assert notify.main(["quiet", "off"]) == 0
    assert notify.quiet_hours() is None
    assert notify.main(["quiet", "22:00-06:30"]) == 0
    assert "22:00-06:30" in capsys.readouterr().out
    assert notify.status()["quiet_hours"] == "22:00-06:30 (UTC)"
    assert notify.main(["quiet", "late"]) == 2


def test_bad_quiet_hours_in_the_variable_are_ignored(monkeypatch, owner):
    monkeypatch.setenv("TRADINGVIEW_MCP_QUIET_HOURS", "after dinner")
    assert notify.quiet_hours() is None


# ── The morning summary ───────────────────────────────────────────────────────

@pytest.fixture
def quiet_market(monkeypatch):
    from tradingview_mcp.core.services import paper_store

    monkeypatch.setattr(ds, "_market_line", lambda: "BTC 100 (+1.0% 24h)")
    monkeypatch.setattr(ds, "_calendar_block", lambda: [])
    monkeypatch.setattr(ds, "_alerts_block", lambda: [])
    monkeypatch.setattr(paper_store, "list_wallet_names", lambda: ["main"])
    monkeypatch.setattr(paper_store, "select_wallet", lambda name: None)
    monkeypatch.setattr(ds, "_wallet_block",
                        lambda name: (["💼 Wallet: 10,000.00 USDT (+0.0% total)"], 10000.0))


def test_the_arena_comes_right_after_the_market(monkeypatch, quiet_market):
    monkeypatch.setattr(ds, "_arena_blocks", lambda: [["⚔️ Arena", "1. bot +1.00% · 2 trades"]])
    text = ds.build(remember=False)
    assert text.index("📈 BTC") < text.index("⚔️ Arena") < text.index("💼 Wallet")


def test_a_long_summary_is_cut_by_section_with_a_marker(monkeypatch, quiet_market):
    monkeypatch.setattr(ds, "_arena_blocks", lambda: [["⚔️ Arena", "1. bot +1.00%"]])
    monkeypatch.setattr(ds, "_alerts_block",
                        lambda: ["🔔 Alerts"] + [f"• alert {i} " + "z" * 80 for i in range(30)])
    monkeypatch.setattr(ds, "_calendar_block",
                        lambda: ["📅 Releases"] + [f"• event {i} " + "w" * 80 for i in range(30)])
    text = ds.build(remember=False)
    assert len(text) <= notify._TEXT_LIMIT
    assert "⚔️ Arena" in text, "the arena survives the cut"
    assert "more section(s) cut: ask Claude for the full summary" in text
    assert text.endswith("Simulated trades, not advice.")


def test_one_giant_section_is_cut_inside(monkeypatch, quiet_market):
    monkeypatch.setattr(ds, "_market_line", lambda: None)
    monkeypatch.setattr(ds, "_arena_blocks",
                        lambda: [["⚔️ Arena"] + [f"{i}. agent " + "q" * 90 for i in range(80)]])
    text = ds.build(remember=False)
    assert len(text) <= notify._TEXT_LIMIT
    assert "(cut: ask Claude for the rest)" in text
    assert text.endswith("Simulated trades, not advice.")


def test_long_lists_end_in_plus_n_more(monkeypatch):
    from tradingview_mcp.core.services import alert_service, alert_store

    monkeypatch.setattr(alert_store, "db_path", lambda: type("P", (), {"exists": lambda self: True})())
    armed = [{"condition": f"C{i} price above {i}", "threshold": i, "last_value": None}
             for i in range(25)]
    monkeypatch.setattr(alert_service, "list_alerts", lambda status: {"alerts": armed})
    lines = ds._alerts_block()
    assert lines[0] == "🔔 Alerts (25 waiting)"
    assert lines[-1] == "• +15 more alerts"
    assert len(lines) == 1 + ds._MAX_ROWS + 1


def test_an_agent_line_reads_only_what_the_standings_carry():
    assert ds._agent_line({"rank": 1, "agent": "breakout", "return_pct": 1.5,
                           "trades": 3}) == "1. breakout +1.50% · 3 trades"
    line = ds._agent_line({"rank": 2, "agent": "claude", "return_pct": 2.0,
                           "return_after_ai_cost_pct": 1.2, "vs_buy_and_hold_pct": -0.5,
                           "trades": 4, "status": "failing: timeout"})
    assert "(+1.20% after AI cost)" in line and "(-0.50% vs BTC)" in line
    assert line.endswith("· failing: timeout")
    assert ds._agent_line({"agent": "x"}) == "– x · 0 trades", "no rank: a dash, never None or ?"


def _summary_env(monkeypatch):
    monkeypatch.setattr(ds, "_market_line", lambda: None)
    monkeypatch.setattr(ds, "_calendar_block", lambda: [])
    monkeypatch.setattr(ds, "_arena_blocks", lambda: [])


def test_a_summary_sent_by_hand_after_the_time_is_the_days_one(monkeypatch, owner):
    _summary_env(monkeypatch)
    at = lambda h, m=0: datetime(2026, 12, 23, h, m, tzinfo=timezone.utc)  # noqa: E731
    assert ds.note_sent_by_hand("☀️ by hand", now=at(9)) is True
    assert _row("summary:2026-12-23")["sent_at"], "recorded as already delivered"
    assert _REAL_MAYBE_QUEUE(at(9, 5)) is False, "no second summary that day"


def test_a_summary_sent_by_hand_before_the_time_does_not_count(monkeypatch, owner):
    _summary_env(monkeypatch)
    at = lambda h, m=0: datetime(2026, 12, 23, h, m, tzinfo=timezone.utc)  # noqa: E731
    assert ds.note_sent_by_hand("☀️ early", now=at(7)) is False
    assert _REAL_MAYBE_QUEUE(at(8, 5)) is True, "the scheduled one still goes"


def test_a_hand_sent_summary_supersedes_a_queued_one(monkeypatch, owner):
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    notify.record("summary:2026-12-23", "☀️ scheduled")
    ds.note_sent_by_hand("☀️ by hand", now=datetime(2026, 12, 23, 8, 30,
                                                     tzinfo=timezone.utc))
    assert notify.flush() == {"sent": 0, "failed": 0}
    assert _sends(calls) == []


def test_the_command_line_summary_stops_a_second_one(monkeypatch, owner, capsys):
    from tradingview_mcp.core.services import paper_store
    from tradingview_mcp.core.services import paper_trading_service as svc

    paper_store._initialised.clear()
    calls = _telegram(monkeypatch, {"sendMessage": _ok({})})
    _summary_env(monkeypatch)
    monkeypatch.setenv("TRADINGVIEW_MCP_DAILY_SUMMARY_AT", "00:00")
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    assert notify.main(["summary"]) == 0
    assert len(_sends(calls)) == 1
    today = datetime.now(timezone.utc).date().isoformat()
    assert _row(f"summary:{today}")["sent_at"]
    assert ds._previous_equity("main") is None, "a manual send moves no baseline"
    try:
        now = datetime.now(timezone.utc).replace(hour=0, minute=30)
        assert _REAL_MAYBE_QUEUE(now) is False, "today's summary is done"
    finally:
        paper_store._initialised.clear()

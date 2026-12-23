"""Telegram commands from the owner's chat. Offline: the Bot API is faked.

What matters most:
  * only the owner's chat is answered; anyone else gets nothing, not even a
    refusal;
  * no command can trade, reset, pause an agent or show a link or a key;
  * a command is answered once: the offset is saved before answering, and
    after a restart old commands are skipped, never replayed;
  * replies fit in one Telegram message;
  * ``notify chats`` still lists who wrote, after the reader consumed them.
"""
import json
import time

import pytest
import requests

from tradingview_mcp.core import daily_summary as ds
from tradingview_mcp.core import notify, spaces

TOKEN = "123456:SECRET-tok_en"
OWNER = "111"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for var in ("TRADINGVIEW_MCP_WATCH_MINUTES", "TRADINGVIEW_MCP_QUIET_HOURS",
                "TRADINGVIEW_MCP_TIMEZONE", "TRADINGVIEW_MCP_DAILY_SUMMARY_AT",
                "TRADINGVIEW_MCP_PAPER_DB", "TRADINGVIEW_MCP_ALERTS_DB",
                "TRADINGVIEW_MCP_TELEGRAM_COMMANDS", "TRADINGVIEW_MCP_AGENTS",
                "TRADINGVIEW_MCP_PUBLIC_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_TOKEN", TOKEN)
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID", OWNER)
    monkeypatch.setattr(ds, "maybe_queue", lambda *a, **k: False)
    monkeypatch.setattr(notify, "_wait", lambda s: None)
    monkeypatch.setitem(notify._poll_state, "live", True)
    monkeypatch.setitem(notify._poll_state, "error", None)
    from tradingview_mcp.core.arena import journal, store
    from tradingview_mcp.core.services import paper_store

    for mod in (notify, store, journal, paper_store):
        mod._initialised.clear()
    yield tmp_path
    for mod in (notify, store, journal, paper_store):
        mod._initialised.clear()


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)
        self.reason = ""

    def json(self):
        return self._body


def _ok(result=True):
    return _Resp(200, {"ok": True, "result": result})


def _refused(status, description):
    return _Resp(status, {"ok": False, "error_code": status, "description": description})


def _telegram(monkeypatch, updates=None, send=None):
    """Fake the Bot API. ``updates``: a list of getUpdates results, taken in
    turn (the last one repeats). ``send``: the sendMessage answer."""
    calls = []
    batches = list(updates or [[]])

    def answer(url, payload):
        method = url.rsplit("/", 1)[1]
        calls.append((method, payload))
        if method == "getUpdates":
            reply = batches.pop(0) if len(batches) > 1 else batches[0]
            return reply if isinstance(reply, _Resp) else _ok(reply)
        if method == "sendMessage":
            return send or _ok({"message_id": 1})
        raise AssertionError(f"unexpected Telegram call {method}")

    monkeypatch.setattr(requests, "get", lambda url, timeout=None: answer(url, None))
    monkeypatch.setattr(requests, "post",
                        lambda url, json=None, timeout=None: answer(url, json))
    return calls


def _msg(update_id, text, chat=OWNER, age_s=5.0, name="Owner"):
    return {"update_id": update_id, "message": {
        "message_id": update_id, "date": int(time.time() - age_s), "text": text,
        "chat": {"id": int(chat), "type": "private", "first_name": name}}}


def _replies(calls):
    return [(p["chat_id"], p["text"]) for m, p in calls if m == "sendMessage"]


# ── Who is answered ───────────────────────────────────────────────────────────

def test_only_the_owners_chat_is_answered(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help", chat="222", name="Stranger"),
                                     _msg(2, "/status", chat="-100", name="Group"),
                                     _msg(3, "/help")]])
    assert notify.poll_commands() == 1
    replies = _replies(calls)
    assert len(replies) == 1
    assert replies[0][0] == OWNER and "/standings" in replies[0][1]


def test_strangers_are_remembered_for_the_chats_command(monkeypatch, capsys):
    _telegram(monkeypatch, [[_msg(1, "hello bot", chat="222", name="Stranger")], []])
    notify.poll_commands()
    # The update is confirmed now, so Telegram no longer hands it out.
    assert notify.main(["chats"]) == 0
    out = capsys.readouterr().out
    assert "222" in out and "Stranger" in out and "hello bot" in out
    assert TOKEN not in out


def test_chats_still_answers_while_the_server_is_reading(monkeypatch, capsys):
    _telegram(monkeypatch, [[_msg(1, "hi", chat="333", name="Ahmed")],
                            _refused(409, "Conflict: terminated by other getUpdates request")])
    notify.poll_commands()
    assert notify.main(["chats"]) == 0
    assert "333" in capsys.readouterr().out


def test_a_refused_token_still_fails_chats_even_with_chats_known(monkeypatch, capsys):
    _telegram(monkeypatch, [[_msg(1, "hi", chat="333")], _refused(401, "Unauthorized")])
    notify.poll_commands()
    assert notify.main(["chats"]) == 1
    assert TOKEN not in capsys.readouterr().out


def test_plain_text_and_edits_are_not_commands(monkeypatch):
    edited = {"update_id": 2, "edited_message": _msg(2, "/status")["message"]}
    calls = _telegram(monkeypatch, [[_msg(1, "how is the arena?"), edited]])
    assert notify.poll_commands() == 0
    assert _replies(calls) == []


def test_a_forwarded_command_in_the_owners_chat_does_nothing(monkeypatch):
    # Its text came from another chat: it is not the owner asking.
    forwarded = _msg(1, "/mute 168")
    forwarded["message"].update(forward_origin={"type": "user", "sender_user": {"id": 999}},
                                forward_date=int(time.time() - 60))
    old_style = _msg(2, "/unmute")
    old_style["message"]["forward_from"] = {"id": 999}
    hidden = _msg(3, "/mute 2")
    hidden["message"]["forward_origin"] = {"type": "hidden_user", "sender_user_name": "X"}
    via_bot = _msg(4, "/mute 3")
    via_bot["message"]["via_bot"] = {"id": 42, "is_bot": True}
    channel = _msg(5, "/mute 4")
    channel["message"]["is_automatic_forward"] = True
    calls = _telegram(monkeypatch, [[forwarded, old_style, hidden, via_bot, channel]])
    assert notify.poll_commands() == 0
    assert _replies(calls) == []
    assert notify.muted_until() is None


def test_a_malformed_update_costs_only_itself(monkeypatch, capsys):
    odd = {"update_id": 1, "message": {"message_id": 1, "date": int(time.time()),
                                       "text": "/help", "chat": "oops"}}
    odder = {"update_id": 2, "message": {"message_id": 2, "date": "yesterday",
                                         "text": "/help", "chat": {"id": int(OWNER)}}}
    calls = _telegram(monkeypatch, [[odd, odder, _msg(3, "/status"), "junk"], []])
    monkeypatch.setattr(ds, "status_text", lambda: "STATUS")
    assert notify.poll_commands() == 1
    assert [t for _, t in _replies(calls)] == ["STATUS"]
    assert notify._get(notify._OFFSET_KEY) == "4"


def test_a_command_addressed_to_the_bot_by_name_works(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help@SomeTradingBot")]])
    assert notify.poll_commands() == 1
    assert "/wallet" in _replies(calls)[0][1]


def test_nothing_is_read_without_an_owner_chat_or_when_switched_off(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help")]])
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_COMMANDS", "off")
    assert notify.commands_on() is False
    assert notify.poll_commands() == 0
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_COMMANDS")
    monkeypatch.delenv("TRADINGVIEW_MCP_TELEGRAM_CHAT_ID")
    assert notify.poll_commands() == 0
    assert calls == [], "setup and chats keep seeing every update"


def test_nothing_is_read_while_telegram_asked_to_wait(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help")]])
    notify._put("retry_at", str(time.time() + 60))
    assert notify.poll_commands() == 0
    assert calls == []


# ── Once, never replayed ──────────────────────────────────────────────────────

def test_the_offset_is_saved_and_sent_on_the_next_poll(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(5, "/help"), _msg(6, "/help")], []])
    notify.poll_commands(timeout=20)
    notify.poll_commands(timeout=20)
    polls = [p for m, p in calls if m == "getUpdates"]
    assert "offset" not in polls[0] and polls[0]["timeout"] == 20
    assert polls[1]["offset"] == 7
    assert polls[0]["allowed_updates"] == ["message"]


def test_a_command_whose_reply_failed_is_not_answered_again(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help")], []],
                      send=_refused(502, "Bad Gateway"))
    assert notify.poll_commands() == 0
    assert notify.poll_commands() == 0
    assert len([m for m, _ in calls if m == "sendMessage"]) == 1


def test_after_a_restart_old_commands_are_skipped(monkeypatch):
    monkeypatch.setitem(notify._poll_state, "live", False)
    calls = _telegram(monkeypatch, [[_msg(1, "/status", age_s=3600),
                                     _msg(2, "/help", age_s=60)]])
    assert notify.poll_commands() == 1
    assert len(_replies(calls)) == 1 and "/standings" in _replies(calls)[0][1]
    assert notify._poll_state["live"] is True


def test_a_backlog_longer_than_one_batch_after_a_restart_is_still_skipped(monkeypatch):
    # getUpdates hands out 100 at most: the restart's limit holds until the
    # backlog is read, not only for the first batch.
    monkeypatch.setitem(notify._poll_state, "live", False)
    strangers = [_msg(i, "hi", chat="222", age_s=1500) for i in range(1, 101)]
    calls = _telegram(monkeypatch, [strangers,
                                    [_msg(101, "/help", age_s=1200)],
                                    [_msg(102, "/help", age_s=600)]])
    assert notify.poll_commands() == 0
    assert notify._poll_state["live"] is False, "a full batch: more may wait"
    assert notify.poll_commands() == 0, "20 minutes old, from before the restart"
    assert notify._poll_state["live"] is True
    assert notify.poll_commands() == 1, "running now: a 10-minute-old one is answered"
    assert len(_replies(calls)) == 1
    assert [p["limit"] for m, p in calls if m == "getUpdates"] == [100, 100, 100]


def test_once_running_a_command_a_few_minutes_old_is_still_answered(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(1, "/help", age_s=600),
                                     _msg(2, "/help", age_s=7200)]])
    assert notify.poll_commands() == 1
    assert len(_replies(calls)) == 1


def test_a_burst_of_commands_gets_at_most_five_answers_and_one_busy_line(monkeypatch):
    calls = _telegram(monkeypatch, [[_msg(i, f"/help {i}") for i in range(1, 9)]])
    assert notify.poll_commands() == 5
    replies = _replies(calls)
    assert len(replies) == 6
    assert replies[-1][1] == "⏳ Busy: not answered /help. Ask again in a minute."


def test_a_repeated_command_is_answered_once(monkeypatch):
    asked = []

    def slow():
        asked.append(1)
        return "STATUS"

    monkeypatch.setattr(ds, "status_text", slow)
    calls = _telegram(monkeypatch, [[_msg(i, "/status") for i in range(1, 6)]
                                    + [_msg(6, "/Status@SomeBot")]])
    assert notify.poll_commands() == 1
    assert asked == [1] and [t for _, t in _replies(calls)] == ["STATUS"]


def test_once_the_next_pass_is_due_the_rest_wait(monkeypatch):
    # A slow answer must not hold the watcher's next pass (stops, alerts,
    # the outbox) for the length of a whole burst of slow answers.
    clock = {"t": 100.0}

    def slow():
        clock["t"] += 40.0   # a summary with Binance slow to answer
        return "STATUS"

    monkeypatch.setattr(ds, "status_text", slow)
    calls = _telegram(monkeypatch, [[_msg(1, "/status"), _msg(2, "/wallet"),
                                     _msg(3, "/standings x")]])
    assert notify.poll_commands(deadline=130.0, clock=lambda: clock["t"]) == 1
    texts = [t for _, t in _replies(calls)]
    assert texts == ["STATUS",
                     "⏳ Busy: not answered /wallet, /standings. Ask again in a minute."]


# ── What the commands can and cannot do ───────────────────────────────────────

def test_no_command_trades_resets_or_pauses():
    assert set(notify._BOT_COMMANDS) == {"standings", "wallet", "status", "summary",
                                         "mute", "unmute", "help", "start"}
    for word in ("open", "close", "reset", "pause", "resume", "trade", "dashboard"):
        reply, after = notify.answer(f"/{word} BTCUSDT")
        assert reply.startswith("Unknown command"), word
        assert after is None


def test_an_unknown_command_does_not_echo_odd_characters():
    reply, _ = notify.answer("/<b>hi</b>")
    assert "<" not in reply and reply.startswith("Unknown command /bhib")


def test_mute_and_unmute_from_the_phone(monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_message",
                        lambda chat, text, bot_token=None: sent.append((chat, text)))
    reply, _ = notify.answer("/mute 2")
    assert reply.startswith("🔕 Muted until")
    ends = notify.muted_until()
    assert ends is not None and ends != "forever"
    left = notify.datetime.fromisoformat(ends).timestamp() - time.time()
    assert 7000 < left <= 7200

    notify.record("alert:1:1", "🔔 BTC above 100")
    assert notify.flush() == {"sent": 0, "failed": 0}, "held while muted"
    reply, after = notify.answer("/unmute")
    assert reply.startswith("🔔 Unmuted") and notify.muted_until() is None
    after()
    assert sent == [(OWNER, "🔔 BTC above 100")], "what waited goes out at once"


def test_mute_without_a_number_is_eight_hours_and_never_forever():
    notify.answer("/mute")
    left = notify.datetime.fromisoformat(notify.muted_until()).timestamp() - time.time()
    assert 8 * 3600 - 60 < left <= 8 * 3600
    notify.answer("/mute 30d")
    left = notify.datetime.fromisoformat(notify.muted_until()).timestamp() - time.time()
    assert left <= 7 * 86400, "capped at a week"


def test_mute_refuses_what_it_cannot_read():
    for arg in ("soon", "-2", "0", "nan", "inf", "-inf", "1e400"):
        reply, _ = notify.answer(f"/mute {arg}")
        assert reply.startswith("Use /mute"), arg
    assert notify.muted_until() is None
    reply, _ = notify.answer("/mute 30m")
    assert reply.startswith("🔕")


def test_a_mute_reply_gives_the_date_and_says_when_it_was_capped():
    # "Muted until Wed 17:43" on a Wednesday reads as "until now" for a week.
    reply, _ = notify.answer("/mute 30d")
    ends = notify.datetime.fromisoformat(notify.muted_until())
    assert reply.startswith(f"🔕 Muted until {ends:%a %d %b %H:%M} (UTC) (capped at 7 days).")
    reply, _ = notify.answer("/mute 2")
    ends = notify.datetime.fromisoformat(notify.muted_until())
    assert reply.startswith(f"🔕 Muted until {ends:%a %d %b %H:%M} (UTC). Alerts wait")
    assert "capped" not in reply
    assert f"muted until {ends:%a %d %b %H:%M}" in notify.answer("/status")[0]


def test_a_failing_command_says_so_without_details(monkeypatch):
    def broken():
        raise RuntimeError(f"secret path {TOKEN}")

    monkeypatch.setattr(ds, "status_text", broken)
    reply, after = notify.answer("/status")
    assert reply.startswith("Could not answer /status") and "RuntimeError" in reply
    assert TOKEN not in reply and after is None


def test_a_long_reply_fits_in_one_message(monkeypatch):
    monkeypatch.setattr(ds, "status_text", lambda: "line\n" * 5000)
    reply, _ = notify.answer("/status")
    assert len(reply) <= notify._TEXT_LIMIT
    assert reply.endswith(notify._CUT_MARK)


def test_summary_counts_as_todays_once_sent(monkeypatch):
    monkeypatch.setattr(ds, "build", lambda today=None, remember=True: f"SUMMARY {remember}")
    marked = []
    monkeypatch.setattr(ds, "note_sent_by_hand", lambda text, now=None: marked.append(text))
    calls = _telegram(monkeypatch, [[_msg(1, "/summary")]])
    assert notify.poll_commands() == 1
    assert _replies(calls)[0][1] == "SUMMARY False", "a preview does not move the baseline"
    assert marked == ["SUMMARY False"]


def test_summary_is_not_marked_sent_when_the_reply_failed(monkeypatch):
    monkeypatch.setattr(ds, "build", lambda today=None, remember=True: "SUMMARY")
    marked = []
    monkeypatch.setattr(ds, "note_sent_by_hand", lambda text, now=None: marked.append(text))
    _telegram(monkeypatch, [[_msg(1, "/summary")]], send=_refused(502, "Bad Gateway"))
    assert notify.poll_commands() == 0
    assert marked == []


# ── The answers ───────────────────────────────────────────────────────────────

def _prices(monkeypatch, price=100.0):
    from tradingview_mcp.core.services import paper_orders as orders
    from tradingview_mcp.core.services import paper_trading_service as svc

    for mod in (svc.px, orders.px):
        monkeypatch.setattr(mod, "mark_price", lambda s, m: (price, "test"))
        monkeypatch.setattr(mod, "bars_since", lambda s, since, m, now_ms=None: ([], "1m"))
        monkeypatch.setattr(mod, "funding_cost", lambda *a, **k: (0.0, 0))


def test_wallet_lists_every_wallet_or_the_one_named(monkeypatch):
    from tradingview_mcp.core.services import paper_trading_service as svc

    _prices(monkeypatch)
    assert ds.wallet_text() == "💼 No paper wallet yet."
    svc.reset_wallet(10000.0, "USDT", 0.0, 20.0)
    svc.reset_wallet(500.0, "USDT", 0.0, 20.0, wallet="swing")
    svc.open_trade("BTCUSDT", "long", 1000.0, market="spot", stop_loss=90.0)
    every = notify.answer("/wallet")[0]
    assert "Wallet: 10,000.00" in every and "Wallet swing: 500.00" in every
    assert "BTCUSDT long from 100" in every and "stop 90 (10.0% away)" in every
    one = notify.answer("/wallet swing")[0]
    assert "Wallet swing" in one and "10,000.00" not in one
    assert notify.answer("/wallet nope")[0] == "No wallet called 'nope'. Wallets: main, swing."


def _arena(monkeypatch, beats_fresh=True):
    from tradingview_mcp.core.arena import service, store

    _prices(monkeypatch)
    monkeypatch.setattr(service, "_STARTED_MS", store.now_ms() - 10 * 3_600_000)
    out = service.create_arena("war", starting_balance=10_000, title="December war")
    assert "created" in out, out
    service.add_agent("war", "bot", "trend following on BTC")
    arena = store.get_arena("war")
    bot = store.agent_by_name(arena["id"], "bot")
    now = store.now_ms()
    store.record_equity(arena["id"], 0, now, 10_100, price=101)
    store.record_equity(arena["id"], bot["id"], now, 10_300)
    if beats_fresh:
        store.set_setting("heartbeat-recorder", str(now))
        store.set_setting("heartbeat-runner", str(now))
    return arena, bot


def test_standings_shows_the_board_and_the_health_line(monkeypatch):
    _arena(monkeypatch)
    reply = notify.answer("/standings")[0]
    assert reply.startswith("⚔️ Standings · as of")
    assert "⚔️ December war" in reply and "bot +3.00%" in reply
    assert "🩺 recorder and runner on time" in reply
    assert notify.answer("/standings war")[0].count("December war") == 1
    assert notify.answer("/standings nope")[0] == "No arena called 'nope'. Arenas: war."


def test_standings_shows_a_failing_runs_kind_never_its_path(monkeypatch):
    from tradingview_mcp.core.arena import service, store

    arena, _ = _arena(monkeypatch)
    service.add_agent("war", "ema", "rule bot", model="rule:ema-trend")
    ema = store.agent_by_name(arena["id"], "ema")
    store.record_equity(arena["id"], ema["id"], store.now_ms(), 10_000)
    run = store.start_run(ema["id"], ema.get("model"))
    store.finish_run(run, error="FileNotFoundError: [Errno 2] No such file or "
                                "directory: '/srv/app/data/connectors/bot.json'")
    reply = notify.answer("/standings")[0]
    line = next(l for l in reply.splitlines() if " ema " in l)
    assert line.endswith("· failing: FileNotFoundError")
    assert "/srv" not in reply and "Errno" not in reply


def test_a_failing_status_keeps_only_the_kind_of_error():
    phone = ds._status_for_phone
    assert phone("failing: AuthenticationError 401: invalid x-api-key") == \
        "failing: AuthenticationError 401"
    assert phone("failing: last run never finished") == "failing: last run never finished"
    assert phone(r"failing: could not open C:\srv\app\key.json") == "failing: could not open <path>"
    assert phone("failing: cannot read /srv/app/data/x.json now") == \
        "failing: cannot read <path> now"
    assert phone("failing: : odd") == "failing"
    assert phone("paused") == "paused" and phone("idle: runner off") == "idle: runner off"


def test_standings_without_an_arena():
    assert notify.answer("/standings")[0] == "No arena yet."


def test_status_says_how_the_server_is_doing(monkeypatch):
    from tradingview_mcp.core.arena import store

    _arena(monkeypatch)
    store.set_setting("heartbeat-recorder", str(store.now_ms() - 40 * 60_000))
    reply = notify.answer("/status")[0]
    assert reply.startswith("🩺 Status · as of")
    assert "Recorder: ⚠️ late, last pass 40 min ago" in reply
    assert "Runner: ok, last pass 0 min ago" in reply
    assert "Arenas running: war (1 agent)" in reply
    assert "Claude agents: off (TRADINGVIEW_MCP_AGENTS is not on)" in reply
    assert "AI spend today: $0.00 of $10.00 (estimated)" in reply
    assert "Telegram: delivering" in reply


def test_status_shows_pauses_and_a_mute(monkeypatch):
    from tradingview_mcp.core.arena import service

    arena, _ = _arena(monkeypatch)
    service.pause("war")
    service.pause("all")
    notify.answer("/mute 1")
    reply = notify.answer("/status")[0]
    assert "Paused arenas: war" in reply and "paused everywhere" in reply
    assert "muted until" in reply


def test_no_reply_shows_a_key_a_link_or_the_token(monkeypatch):
    from tradingview_mcp.core.arena import store

    monkeypatch.setenv("TRADINGVIEW_MCP_PUBLIC_URL", "https://mcp.example.com/mcp")
    _arena(monkeypatch)
    key = store.dashboard_key()
    for command in ("/standings", "/status", "/wallet", "/help", "/summary"):
        monkeypatch.setattr(ds, "_market_line", lambda: None)
        reply = notify.answer(command)[0]
        for secret in (key, TOKEN, "mcp.example.com", "http"):
            assert secret not in reply, (command, secret)


def test_status_works_on_a_server_without_an_arena():
    reply = notify.answer("/status")[0]
    assert "No arena yet." in reply and "AI spend today: $0.00" in reply


def test_a_friend_never_gets_the_owners_arena(monkeypatch):
    import contextvars

    _arena(monkeypatch)
    spaces.add("alice")

    def as_alice():
        spaces.CURRENT.set("alice")
        return ds._arena_blocks()

    assert contextvars.Context().run(as_alice) == []


# ── The loop between passes ───────────────────────────────────────────────────

class _Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(round(seconds, 1))
        self.t += seconds


def test_between_passes_it_polls_until_the_next_pass(monkeypatch):
    clock = _Clock()
    asked = []

    def poll(timeout=0, now=None, **kw):
        asked.append(timeout)
        clock.t += timeout   # a long-poll that found nothing
        return 0

    monkeypatch.setattr(notify, "poll_commands", poll)
    notify._idle_until(clock.t + 50, clock=clock.now, sleep=clock.sleep)
    assert asked == [20, 20, 10]
    assert clock.t == 1050.0


def test_a_failing_poll_backs_off_and_is_logged_once(monkeypatch, capsys):
    clock = _Clock()

    def poll(timeout=0, now=None, **kw):
        raise notify.SendFailed(f"HTTP 409: Conflict bot{TOKEN}")

    monkeypatch.setattr(notify, "poll_commands", poll)
    notify._idle_until(clock.t + 100, clock=clock.now, sleep=clock.sleep)
    assert clock.slept == [30.0, 30.0, 30.0, 10.0]
    err = capsys.readouterr().err
    assert err.count("reading commands failed") == 1
    assert TOKEN not in err


def test_without_commands_it_just_sleeps(monkeypatch):
    clock = _Clock()
    monkeypatch.setenv("TRADINGVIEW_MCP_TELEGRAM_COMMANDS", "off")
    monkeypatch.setattr(notify, "poll_commands",
                        lambda **k: pytest.fail("polled while off"))
    notify._idle_until(clock.t + 300, clock=clock.now, sleep=clock.sleep)
    assert clock.slept == [300.0]


def test_a_poll_that_returns_at_once_does_not_spin(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(notify, "poll_commands", lambda timeout=0, now=None, **kw: 0)
    notify._idle_until(clock.t + 3, clock=clock.now, sleep=clock.sleep)
    assert clock.slept == [1.0, 1.0, 1.0]


def test_the_wait_between_passes_hands_its_deadline_to_the_poll(monkeypatch):
    clock = _Clock()
    seen = []

    def poll(timeout=0, now=None, **kw):
        seen.append((kw.get("deadline"), kw.get("clock")))
        clock.t += timeout
        return 0

    monkeypatch.setattr(notify, "poll_commands", poll)
    notify._idle_until(clock.t + 20, clock=clock.now, sleep=clock.sleep)
    assert seen == [(1020.0, clock.now)]

"""Unit tests for the first-run path and the alert schedule recipe. Offline.

Two things matter here. The steps must follow the state that was actually
measured — a wallet that exists must not be offered again, a key that is set
must not be asked for. And the recipe must keep its caveats, because a
schedule that quietly misses a wick is worse than no schedule at all.
"""
import pytest

from tradingview_mcp.core.services import onboarding_service as svc

_WORKING = {"working": True, "btc_price": 73000.0}


def _patch(monkeypatch, wallet=None, alerts=None, data=None, key=False, arena=None):
    monkeypatch.setattr(svc, "_wallet_state",
                        lambda: wallet if wallet is not None else {"exists": False})
    # None: not the owner's link, so no arena section (see the arena tests).
    monkeypatch.setattr(svc, "_arena_state", lambda: arena)
    monkeypatch.setattr(svc, "_alert_state",
                        lambda: alerts if alerts is not None
                        else {"total": 0, "armed": 0, "triggered": 0})
    monkeypatch.setattr(svc, "_data_layer_state",
                        lambda: data if data is not None else dict(_WORKING))
    if key:
        monkeypatch.setenv("MARKETAUX_API_TOKEN", "x")
    else:
        monkeypatch.delenv("MARKETAUX_API_TOKEN", raising=False)


def _steps(out):
    return [s["step"] for s in out["next_steps"]]


# ── get_started: the steps follow the state ───────────────────────────────────

def test_a_fresh_install_is_told_to_make_a_wallet_and_an_alert(monkeypatch):
    _patch(monkeypatch)
    steps = " | ".join(_steps(svc.get_started()))
    assert "practice wallet" in steps
    assert "standing alert" in steps


def test_an_existing_wallet_is_not_offered_again(monkeypatch):
    _patch(monkeypatch, wallet={"exists": True, "currency": "USDT",
                                "starting_balance": 5000.0, "open": 1,
                                "closed": 0})
    steps = _steps(svc.get_started())
    assert not any("Create a practice wallet" == s for s in steps)
    assert any("Take a practice trade" in s for s in steps)


def test_closed_trades_turn_the_step_into_a_review(monkeypatch):
    _patch(monkeypatch, wallet={"exists": True, "currency": "USDT",
                                "starting_balance": 5000.0, "open": 0,
                                "closed": 3})
    step = next(s for s in svc.get_started()["next_steps"]
                if "Review" in s["step"])
    assert "3 closed trade" in step["why"]


def test_armed_alerts_turn_the_step_into_scheduling_them(monkeypatch):
    _patch(monkeypatch, alerts={"total": 2, "armed": 2, "triggered": 0})
    step = next(s for s in svc.get_started()["next_steps"]
                if "schedule" in s["step"])
    assert "nothing fires" in step["why"]
    assert "2 alert(s) are armed" in step["why"]


def test_a_set_marketaux_key_is_not_asked_for(monkeypatch):
    _patch(monkeypatch, key=True)
    assert not any("Marketaux" in s or "MARKETAUX" in s
                   for s in _steps(svc.get_started()))
    assert svc.get_started()["state"]["marketaux_key_set"] is True


def test_a_missing_key_is_optional_and_names_the_free_alternative(monkeypatch):
    _patch(monkeypatch)
    step = next(s for s in svc.get_started()["next_steps"]
                if "Optional" in s["step"])
    assert "fear_greed" in step["why"]


# ── get_started: a broken data layer is said first ────────────────────────────

def test_a_dead_data_layer_is_the_first_thing_said(monkeypatch):
    _patch(monkeypatch, data={"working": False, "reason": "throttled"})
    first = svc.get_started()["next_steps"][0]
    assert "not answering" in first["step"]
    assert "throttled" in first["why"]


def test_a_working_data_layer_is_not_a_step(monkeypatch):
    _patch(monkeypatch)
    assert not any("not answering" in s for s in _steps(svc.get_started()))


def test_the_measured_state_is_returned_not_just_the_advice(monkeypatch):
    _patch(monkeypatch)
    state = svc.get_started()["state"]
    assert set(state) == {"paper_wallet", "alerts", "market_data",
                          "marketaux_key_set"}
    assert state["market_data"]["btc_price"] == 73000.0


def test_every_step_says_what_to_do_about_it(monkeypatch):
    """A step without a "do" is an observation, not a next step."""
    _patch(monkeypatch, data={"working": False, "reason": "throttled"})
    for step in svc.get_started()["next_steps"]:
        assert step["why"].strip(), step
        assert step["do"].strip(), step


def test_it_does_not_promise_real_trading(monkeypatch):
    _patch(monkeypatch)
    out = svc.get_started()
    blob = (out["note"] + " ".join(s["why"] for s in out["next_steps"])).lower()
    assert "nothing" in blob and "order" in blob


# ── alert_schedule_recipe ─────────────────────────────────────────────────────

def test_the_recipe_gives_a_cron_and_a_prompt(monkeypatch):
    _patch(monkeypatch, alerts={"total": 1, "armed": 1, "triggered": 0})
    out = svc.alert_schedule_recipe(15)
    assert out["schedule"]["cron"] == "*/15 * * * *"
    assert "alert_check" in out["task_prompt"]
    assert out["armed_now"] == 1


def test_hourly_and_longer_cadences_use_the_hour_field(monkeypatch):
    _patch(monkeypatch)
    assert svc.alert_schedule_recipe(60)["schedule"]["cron"] == "0 */1 * * *"
    assert svc.alert_schedule_recipe(240)["schedule"]["cron"] == "0 */4 * * *"


@pytest.mark.parametrize("bad", [0, 4, 1441, -15])
def test_an_impossible_cadence_is_refused(monkeypatch, bad):
    _patch(monkeypatch)
    out = svc.alert_schedule_recipe(bad)
    assert out["error"]["code"] == "INVALID_PARAMETER"
    assert str(bad) in out["error"]["message"]


def test_the_prompt_preserves_the_distinction_alerts_exist_to_keep(monkeypatch):
    """"Not evaluated" is not "not met" — a schedule must not blur that."""
    _patch(monkeypatch)
    prompt = svc.alert_schedule_recipe()["task_prompt"]
    assert "not_evaluated" in prompt
    assert "NOT checked" in prompt


def test_the_caveats_name_what_a_schedule_cannot_do(monkeypatch):
    _patch(monkeypatch)
    caveats = " ".join(svc.alert_schedule_recipe()["caveats"]).lower()
    assert "at check time" in caveats, "must admit it samples, not watches"
    assert "one-shot" in caveats
    assert "local" in caveats, "must say the DB is on this machine"


def test_the_recipe_does_not_claim_the_server_can_push(monkeypatch):
    _patch(monkeypatch)
    out = svc.alert_schedule_recipe()
    blob = (out["why"] + " ".join(out["how"])).lower()
    assert "nothing fires them" in blob
    for overclaim in ("notify you", "we will alert", "push notification"):
        assert overclaim not in blob, overclaim


# ── get_started: the arena, for the owner ─────────────────────────────────────

def _no_arena(on=False):
    return {"arenas": 0, "running": [], "agents_running": 0,
            "claude_agents_running": 0,
            "agent_runner": {"on": on, "reason": None if on else "TRADINGVIEW_MCP_AGENTS is not on"}}


def test_the_owner_with_no_arena_is_told_how_to_start_one(monkeypatch):
    _patch(monkeypatch, arena=_no_arena())
    out = svc.get_started()
    step = next(s for s in out["next_steps"] if "arena" in s["step"])
    assert step["step"].startswith("Optional")
    for word in ("arena_create", "arena_add_agent", "template", "rule:ema-trend",
                 "TRADINGVIEW_MCP_AGENTS=on"):
        assert word in step["do"], word
    assert out["state"]["arena"]["arenas"] == 0
    assert any("arena" in q for q in out["try_asking"])


def test_a_running_arena_points_at_the_dashboard_and_the_off_switch(monkeypatch):
    arena = {**_no_arena(), "arenas": 1, "running": ["war"], "agents_running": 3,
             "claude_agents_running": 2, "dashboard_url": "https://mcp.example.com/arena/k"}
    _patch(monkeypatch, arena=arena)
    out = svc.get_started()
    steps = {s["step"]: s for s in out["next_steps"]}
    assert "https://mcp.example.com/arena/k" in steps["Watch the arena"]["do"]
    off = steps["Claude agents are switched off"]
    assert "2 Claude agent(s)" in off["why"] and "ANTHROPIC_API_KEY" in off["do"]
    assert "who is winning the arena?" in out["try_asking"]


def test_the_off_switch_is_not_mentioned_when_agents_can_run(monkeypatch):
    arena = {**_no_arena(on=True), "arenas": 1, "running": ["war"],
             "agents_running": 2, "claude_agents_running": 2, "dashboard_path": "/arena/k"}
    _patch(monkeypatch, arena=arena)
    steps = _steps(svc.get_started())
    assert "Watch the arena" in steps
    assert not any("switched off" in s for s in steps)


def test_the_arena_state_is_read_for_the_owner_only(monkeypatch, tmp_path):
    import contextvars

    from tradingview_mcp.core import spaces
    from tradingview_mcp.core.arena import recorder, service, store
    from tradingview_mcp.core.services import paper_store

    # Adding to a running arena keeps BTC's price: never the live feed here.
    monkeypatch.setattr(recorder, "_benchmark_price", lambda symbol: 100.0)
    monkeypatch.setenv("TRADINGVIEW_MCP_DATA_DIR", str(tmp_path))
    for var in ("TRADINGVIEW_MCP_AGENTS", "TRADINGVIEW_MCP_PAPER_DB",
                "TRADINGVIEW_MCP_PUBLIC_URL"):
        monkeypatch.delenv(var, raising=False)
    store._initialised.clear()
    paper_store._initialised.clear()
    try:
        assert svc._arena_state()["arenas"] == 0
        assert not (tmp_path / "arena").exists(), "reading makes no arena file"
        service.create_arena("war")
        service.add_agent("war", "bot", "trend")
        service.add_agent("war", "free", None, model="rule:ema-trend")
        state = svc._arena_state()
        assert state["running"] == ["war"] and state["agents_running"] == 2
        assert state["claude_agents_running"] == 1
        assert state["dashboard_path"].startswith("/arena/")

        def as_friend():
            spaces.CURRENT.set("friend")
            return svc._arena_state()
        assert contextvars.Context().run(as_friend) is None
    finally:
        store._initialised.clear()
        paper_store._initialised.clear()

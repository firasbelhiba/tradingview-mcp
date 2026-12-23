"""
Onboarding Service — where to start, and how to make alerts actually alert.

Two tools that answer questions the other 72 cannot:

  * ``get_started`` looks at the real state of this installation — is there a
    wallet, are there alerts, is the Marketaux key set, does the data layer
    answer, and for the owner is an arena running and can its Claude agents
    run — and returns an ordered list of next steps. Not a feature tour: a
    feature list is what a README is for, and whoever needs this is precisely
    the person who did not read one.
  * ``alert_schedule_recipe`` closes the gap that makes alerts disappointing.
    They are stored and evaluated on demand, so a condition met at 3am is
    noticed at 9am. MCP has no way for a server to wake anyone up, so this
    returns the exact instruction to hand a scheduler — the honest answer,
    rather than pretending the server can push.

Neither invents anything. Both report measured state and say plainly what is
missing.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

_MARKETAUX_TOOLS = ("market_sentiment", "financial_news", "combined_analysis")


def _wallet_state() -> Dict[str, Any]:
    from tradingview_mcp.core.services import paper_store as store
    wallet = store.get_wallet()
    if not wallet:
        return {"exists": False}
    positions = store.list_positions()
    closed = [p for p in positions if p["status"] == store.CLOSED]
    return {
        "exists": True,
        "currency": wallet["currency"],
        "starting_balance": wallet["starting_balance"],
        "open": len(positions) - len(closed),
        "closed": len(closed),
    }


def _alert_state() -> Dict[str, Any]:
    from tradingview_mcp.core.services import alert_store as store
    alerts = store.list_alerts()
    return {
        "total": len(alerts),
        "armed": sum(1 for a in alerts if a["state"] == store.ARMED),
        "triggered": sum(1 for a in alerts if a["state"] == store.TRIGGERED),
    }


def _data_layer_state() -> Dict[str, Any]:
    """One cheap live call, so "is it working?" is answered, not assumed."""
    from tradingview_mcp.core.services.screener_provider import resilient_scan_columns
    try:
        rows = resilient_scan_columns("crypto", "1D", ["KUCOIN:BTCUSDT"], ["close"])
        price = (rows.get("KUCOIN:BTCUSDT") or {}).get("close")
        if price:
            return {"working": True, "btc_price": price}
        return {
            "working": False,
            "reason": "the scanner returned no rows — usually throttling after "
                      "a burst of requests; it clears within a minute",
        }
    except Exception as exc:  # noqa: BLE001
        return {"working": False, "reason": str(exc)[:120]}


def _arena_state() -> Optional[Dict[str, Any]]:
    """For the owner only: arenas, agents, whether Claude agents can run,
    and the dashboard address. None on a friend's or an agent's link."""
    from tradingview_mcp.core import spaces

    if spaces.CURRENT.get() is not None:
        return None
    from tradingview_mcp.core.arena import rulebots, runner, service, store

    on, why = runner.enabled()
    state: Dict[str, Any] = {"arenas": 0, "running": [], "agents_running": 0,
                             "claude_agents_running": 0,
                             "agent_runner": {"on": on, "reason": None if on else why}}
    if not store.db_path().exists():
        return state
    arenas = store.list_arenas()
    running = [a for a in arenas if store.arena_state(a) == "running"]
    agents = [ag for a in running
              for ag in store.list_agents(a["id"], include_retired=False)]
    state.update({
        "arenas": len(arenas),
        "running": [a["name"] for a in running],
        "agents_running": len(agents),
        "claude_agents_running": sum(1 for ag in agents
                                     if not rulebots.is_rule(ag.get("model"))),
    })
    if arenas:
        state.update(service.dashboard_link())
    return state


def _arena_steps(arena: Dict[str, Any]) -> List[Dict[str, str]]:
    steps: List[Dict[str, str]] = []
    if not arena["arenas"]:
        steps.append({
            "step": "Optional: start an AI trading arena",
            "why": "Claude agents and free rule bots each trade their own paper "
                   "wallet under the same rules, and the server scores them "
                   "every hour against simply holding BTC, after AI cost.",
            "do": "Ask for the arena templates, create an arena with "
                  "arena_create (starts_in_minutes leaves time to add every "
                  "agent before the start), then add agents with "
                  "arena_add_agent: a template for a Claude agent, or model "
                  "rule:ema-trend for a free rule bot."
                  + ("" if arena["agent_runner"]["on"] else
                     " Claude agents run only once TRADINGVIEW_MCP_AGENTS=on and "
                     "ANTHROPIC_API_KEY are set on the server; rule bots need "
                     "neither."),
        })
        return steps
    if arena["running"]:
        where = arena.get("dashboard_url") or (
            "the server's base address followed by dashboard_path")
        steps.append({
            "step": "Watch the arena",
            "why": f"{', '.join(arena['running'])} running with "
                   f"{arena['agents_running']} agent(s).",
            "do": f"Open the dashboard ({where}) or ask who is winning.",
        })
    if arena["claude_agents_running"] and not arena["agent_runner"]["on"]:
        steps.append({
            "step": "Claude agents are switched off",
            "why": f"{arena['claude_agents_running']} Claude agent(s) are entered "
                   f"but never run ({arena['agent_runner']['reason']}); rule "
                   "bots still trade.",
            "do": "On the server set TRADINGVIEW_MCP_AGENTS=on and "
                  "ANTHROPIC_API_KEY, then restart it. Or retire them.",
        })
    return steps


def get_started() -> dict:
    """What to do next, based on what this installation actually has."""
    wallet = _wallet_state()
    alerts = _alert_state()
    data = _data_layer_state()
    marketaux = bool(os.environ.get("MARKETAUX_API_TOKEN"))
    try:
        arena = _arena_state()
    except Exception:  # noqa: BLE001 - an unreadable arena never blocks onboarding
        arena = None

    steps: List[Dict[str, str]] = []

    if not data["working"]:
        steps.append({
            "step": "The market data layer is not answering right now",
            "why": data.get("reason", ""),
            "do": "Wait a minute and ask again — most tools depend on it.",
        })

    if not wallet["exists"]:
        steps.append({
            "step": "Create a practice wallet",
            "why": "It is the only way to find out whether a setup works "
                   "before it costs anything. Nothing here can place a real "
                   "order.",
            "do": "Decide a starting balance — it is deliberately required, "
                  "because it silently defines what every later number means "
                  "— then ask for a paper wallet with it.",
        })
    elif wallet["closed"] == 0:
        steps.append({
            "step": "Take a practice trade",
            "why": f"The wallet has {wallet['open']} open and no closed "
                   "trades, so there is no record to learn from yet.",
            "do": "Ask for a trade plan on a pair you follow, then open it on "
                  "the wallet with a stop and a target.",
        })
    else:
        steps.append({
            "step": "Review what the practice trades actually did",
            "why": f"{wallet['closed']} closed trade(s) are enough for a "
                   "first read, including what fees and funding consumed.",
            "do": "Ask for the paper trade history with its equity curve.",
        })

    if alerts["total"] == 0:
        steps.append({
            "step": "Set one standing alert",
            "why": "Everything else here only answers when asked. An alert "
                   "is the one thing that waits.",
            "do": "Pick a condition that would change your mind about a "
                  "position — funding flipping negative, breadth dropping "
                  "under 10% — and ask for an alert on it.",
        })
    else:
        steps.append({
            "step": "Have the alerts checked on a schedule",
            "why": f"{alerts['armed']} alert(s) are armed, but nothing fires "
                   "them: they are evaluated only when asked, so a condition "
                   "met overnight is noticed in the morning.",
            "do": "Ask for the alert schedule recipe and give it to a "
                  "scheduled task.",
        })

    if arena is not None:
        steps.extend(_arena_steps(arena))

    if not marketaux:
        steps.append({
            "step": "Optional: news sentiment needs a free key",
            "why": f"Without MARKETAUX_API_TOKEN, {', '.join(_MARKETAUX_TOOLS)} "
                   "return 'Unavailable'. fear_greed, social_sentiment and "
                   "crypto_headlines need no key and cover the same ground.",
            "do": "Get a free token at marketaux.com and set "
                  "MARKETAUX_API_TOKEN, or ignore this and use fear_greed, "
                  "social_sentiment (crowd tone per coin) and crypto_headlines.",
        })

    state: Dict[str, Any] = {
        "paper_wallet": wallet,
        "alerts": alerts,
        "market_data": data,
        "marketaux_key_set": marketaux,
    }
    try_asking = [
        "what's the market doing?",
        "where is the crowd most exposed right now?",
        "give me a trade plan for BTC on the 4h",
        "how is my paper wallet?",
        "what do Polymarket's odds say about BTC this week and the next Fed meeting?",
        "what are BTC options pricing, and are stablecoins being minted?",
    ]
    if arena is not None:
        state["arena"] = arena
        try_asking.append("who is winning the arena?" if arena["arenas"] else
                          "start an arena with two Claude agents and the free "
                          "rule bots")
    return {
        "state": state,
        "next_steps": steps,
        "try_asking": try_asking,
        "note": (
            "Every tool here is read-only against the market: nothing places "
            "an order, and the wallet is a simulation."
        ),
        "display_hint": (
            "If the person is looking at this, draw next_steps as a short "
            "ordered list (see this server's PRESENTATION instructions); keep "
            "it to the steps, not a feature tour."
        ),
    }


def alert_schedule_recipe(every_minutes: int = 15) -> dict:
    """The instruction to hand a scheduler so alerts actually fire.

    MCP is request/response: a server cannot wake anyone. What it can do is
    say exactly what a scheduler should run, and what the result means.

    Args:
        every_minutes: How often to check, 5-1440.
    """
    from tradingview_mcp.core.errors import ErrorCode, make_error

    if not 5 <= every_minutes <= 1440:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"every_minutes must be 5-1440, got {every_minutes}",
        )

    alerts = _alert_state()
    from tradingview_mcp.core import notify

    push = notify.status()
    if push["telegram"] == "on":
        return {
            "not_needed": (
                f"This server already checks every alert itself every "
                f"{push['checked_every_minutes']:g} minutes and sends a "
                "Telegram message when one fires, and when a paper trade hits "
                "its stop or target or a limit order fills. No scheduled task "
                "is needed."
            ),
            "armed_now": alerts["armed"],
            "push": push,
            "caveats": [
                "The check reads the price at check time, so a wick that came "
                "and went between two checks is missed.",
                "A one-shot alert turns off when it fires; create it with "
                "repeat_after_fire if it should keep watching.",
            ],
        }
    return {
        "why": (
            "Alerts are stored and evaluated on demand, so nothing fires them "
            "on its own. A scheduled task that calls alert_check turns them "
            "into real alerts."
        ),
        "armed_now": alerts["armed"],
        "schedule": {
            "every_minutes": every_minutes,
            "cron": f"*/{every_minutes} * * * *" if every_minutes < 60
                    else f"0 */{every_minutes // 60} * * *",
        },
        "task_prompt": (
            "Run alert_check on the tradingview server. If fired is empty, "
            "reply with nothing but 'no alerts'. If anything fired, report "
            "each one's condition and the value that triggered it. If "
            "not_evaluated is non-empty, say so explicitly — those conditions "
            "were NOT checked, which is different from not being met."
        ),
        "how": [
            "Create a scheduled task with the prompt above at the cadence in "
            "schedule.",
            "Point it at this server — the task needs the same connector you "
            "are using now.",
            "Keep the cadence honest: a 15-minute check cannot catch a wick "
            "that lasted seconds, and checking every minute mostly produces "
            "upstream throttling.",
        ],
        "caveats": [
            "The check reads the price AT CHECK TIME, so a condition met and "
            "unmet between two checks is missed entirely.",
            "A one-shot alert disarms when it fires; create it with "
            "repeat_after_fire if it should keep watching.",
            "The alerts live in a local database on this machine, so the "
            "scheduled task has to run on this machine too.",
        ],
        "display_hint": (
            "If the person is looking at this, show the schedule and the "
            "task_prompt plainly (see this server's PRESENTATION "
            "instructions); the caveats matter more than the steps."
        ),
    }

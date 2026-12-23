"""
Arena operations: create a competition, enter agents, read the standings.

Creating and changing arenas is the owner's alone: a friend's space or an
agent's own space gets a refusal, because an agent able to change its arena
could change its rules or its rivals' balances.
"""
from __future__ import annotations

import contextvars
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import stats, store
from tradingview_mcp.core.errors import ErrorCode, make_error

_DEFAULT_MODEL = "claude-opus-5-6"
# New arenas refuse new trades once an agent is this far below its start.
DEFAULT_TOTAL_DRAWDOWN_PCT = 25.0
_ALLOWED_RULES = set(store.DEFAULT_RULES) | {"max_total_drawdown_pct"}
# An agent added this long after the start would race a shorter window, so
# adding it needs force=True.
LATE_JOIN_GRACE_MS = 3_600_000
# The runner makes a pass every minute, but one pass can hold several runs
# of a few minutes each; later than this and it is not running at all.
RUNNER_STALE_MS = 30 * 60_000
# Roughly when this process started: the arena modules load at startup.
_STARTED_MS = store.now_ms()


def _owner_only(action: str) -> Optional[dict]:
    if spaces.CURRENT.get() is None:
        return None
    return make_error(
        ErrorCode.INVALID_PARAMETER,
        f"Only the server's owner can {action}. This link belongs to a "
        "friend or to an arena agent.",
        retryable=False,
    )


def space_name(arena: str, agent: str) -> str:
    """The agent's space: readable when it fits and is free, else a hash.

    "ar-<arena>-<agent>" can collide: truncation to 32 characters, and
    hyphens ("a-b" + "c" and "a" + "b-c" are both "ar-a-b-c")."""
    import hashlib

    readable = f"ar-{arena}-{agent}"
    taken = {e.get("name") for e in spaces.read_registry()["spaces"].values()}
    if len(readable) <= 32 and readable not in taken:
        return readable
    digest = hashlib.sha1(f"{arena}/{agent}".encode()).hexdigest()
    for n in range(10, 29):
        candidate = f"ar-{digest[:n]}"
        if candidate not in taken:
            return candidate
    raise ValueError("no free space name")


def in_space(space: Optional[str], fn, *args, **kwargs):
    """Run ``fn`` as if called through ``space``'s own link."""
    def run():
        spaces.CURRENT.set(space)
        return fn(*args, **kwargs)
    return contextvars.Context().run(run)


# ── Pause switches ────────────────────────────────────────────────────────────
# Settings, not environment variables, so the owner can flip them from Claude
# without a restart. The runner honours them; "1" is on, empty or missing off.

def _setting(key: str) -> Optional[str]:
    if not store.db_path().exists():
        return None
    try:
        return store.get_setting(key)
    except Exception:  # noqa: BLE001 - an unreadable switch reads as off
        return None


def paused_all() -> bool:
    """Every Claude agent everywhere is paused (rule bots still run)."""
    return _setting("paused-all") == "1"


def arena_paused(arena_id: int) -> bool:
    """Every agent of this arena is paused, rule bots included."""
    return _setting(f"paused-arena-{arena_id}") == "1"


def public_url() -> Optional[str]:
    """The server's base address, if the owner set TRADINGVIEW_MCP_PUBLIC_URL
    (e.g. https://mcp.example.com): the part before /mcp."""
    raw = os.environ.get("TRADINGVIEW_MCP_PUBLIC_URL", "").strip().rstrip("/")
    if raw.endswith("/mcp"):
        raw = raw[:-4].rstrip("/")
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw
    return raw


# ── Create ────────────────────────────────────────────────────────────────────

def create_arena(name: str, starting_balance: float = 10_000.0,
                 days: Optional[float] = 7.0, starts_in_minutes: float = 0.0,
                 fee_pct: float = 0.05, max_leverage: float = 5.0,
                 title: Optional[str] = None,
                 rules: Optional[Dict[str, Any]] = None) -> dict:
    refused = _owner_only("create an arena")
    if refused:
        return refused
    s = _arena_settings(name, starting_balance, days, starts_in_minutes,
                        fee_pct, max_leverage, rules)
    if "error" in s:
        return s
    starts_ms = store.now_ms() + int(s["starts_in_minutes"] * 60_000)
    ends_ms = None if s["days"] is None else starts_ms + int(s["days"] * 86_400_000)
    arena = store.add_arena(s["name"], title, starts_ms, ends_ms, s["starting_balance"],
                            s["fee_pct"], s["max_leverage"], s["rules"])
    return {
        "created": describe_arena(arena),
        **dashboard_link(),
        "next": "Add agents with arena_add_agent; each gets its own wallet "
                "and private link.",
    }


def _arena_settings(name: str, starting_balance: Any, days: Any,
                    starts_in_minutes: Any, fee_pct: Any, max_leverage: Any,
                    rules: Optional[Dict[str, Any]],
                    number_fields: str = ("starting_balance, days, fee_pct, "
                                          "max_leverage and starts_in_minutes")
                    ) -> Dict[str, Any]:
    """An arena's settings checked and normalised, or the refusal (a dict
    with "error"). Writes nothing, so a caller can check before creating.
    ``number_fields`` names, in the refusal, the fields of the caller's own
    tool that must be numbers."""
    name = (name or "").strip().lower()
    if not store.NAME_RE.match(name):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            "An arena name is 1-15 characters: lowercase letters, digits and "
            "hyphens, starting with a letter or digit, e.g. 'dec-war'.",
            name=name,
        )
    if name == "all":
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "'all' is kept for arena_pause and arena_resume; pick "
                          "another name.", name=name)
    if store.get_arena(name):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"An arena called {name!r} already exists.", name=name)
    try:
        starting_balance = float(starting_balance)
        fee_pct = float(fee_pct)
        max_leverage = float(max_leverage)
        starts_in_minutes = float(starts_in_minutes or 0)
        days = None if days in (None, 0, "") else float(days)
    except (TypeError, ValueError):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"{number_fields} must be numbers")
    if not 100 <= starting_balance <= 10_000_000:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "starting_balance must be 100 to 10,000,000")
    if not 0 <= fee_pct <= 1:
        return make_error(ErrorCode.INVALID_PARAMETER, "fee_pct must be 0 to 1")
    if not 1 <= max_leverage <= 50:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "max_leverage must be 1 to 50")
    if days is not None and not 0.04 <= days <= 366:
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "days must be about an hour (0.04) to 366, or omitted "
                          "for no end")
    merged = dict(store.DEFAULT_RULES)
    merged.setdefault("max_total_drawdown_pct", DEFAULT_TOTAL_DRAWDOWN_PCT)
    for key, value in (rules or {}).items():
        if key not in _ALLOWED_RULES:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"Unknown rule {key!r}. Rules: {', '.join(sorted(_ALLOWED_RULES))}",
            )
        if key == "max_total_drawdown_pct":
            try:
                if isinstance(value, bool):  # true would read as a 1% halt
                    raise TypeError("a yes/no is not a percentage")
                value = None if value in (None, "") else float(value)
            except (TypeError, ValueError):
                return make_error(ErrorCode.INVALID_PARAMETER,
                                  "max_total_drawdown_pct must be a number: 1 to "
                                  "100, or 0 to turn it off")
            if value is not None and not (value == 0 or 1 <= value <= 100):
                return make_error(ErrorCode.INVALID_PARAMETER,
                                  "max_total_drawdown_pct must be 1 to 100, or 0 "
                                  "to turn it off")
            merged[key] = value or None  # 0 turns it off
            continue
        merged[key] = bool(value) if key == "require_stop" else float(value)
    return {"name": name, "starting_balance": starting_balance, "days": days,
            "starts_in_minutes": starts_in_minutes, "fee_pct": fee_pct,
            "max_leverage": max_leverage, "rules": merged}


def dashboard_link() -> Dict[str, str]:
    path = f"/arena/{store.dashboard_key()}"
    base = public_url()
    if base:
        return {
            "dashboard_url": base + path,
            "dashboard_path": path,
            "dashboard_note": (
                "Open dashboard_url in a browser to watch every arena live. It "
                "is a secret: whoever has it can see the arenas (not trade)."
            ),
        }
    return {
        "dashboard_path": path,
        "dashboard_note": (
            "Open the server's base address (the part before /mcp) followed "
            "by this path in a browser to watch every arena live. The key in "
            "it is a secret: whoever has it can see the arenas (not trade). "
            "Setting TRADINGVIEW_MCP_PUBLIC_URL on the server gives a full "
            "link here instead."
        ),
    }


def _effort_problem(effort: Optional[str]) -> Optional[dict]:
    from tradingview_mcp.core.arena import runner

    if effort is None or str(effort).strip().lower() in runner.EFFORTS:
        return None
    return make_error(ErrorCode.INVALID_PARAMETER,
                      f"No effort level {effort!r}. Levels: "
                      + ", ".join(runner.EFFORTS) + ", or omit it for the "
                      "server default.", effort=effort)


def add_agent(arena: str, name: str, strategy: Optional[str] = None,
              model: Optional[str] = None, every_minutes: Optional[int] = None,
              template: Optional[str] = None, force: bool = False,
              effort: Optional[str] = None) -> dict:
    """Enter an agent: a private space with one wallet at the arena's balance.

    ``template`` fills in the strategy (and the interval, unless given) from
    a ready-made one; a strategy given as well is added to it. The template's
    name is kept with the agent, so results can be grouped by it. ``effort``
    (low to max) is how hard its model thinks; none means the server's
    default. An arena that started more than an hour ago takes a new agent
    only with ``force``: it would race a shorter window than the others.
    """
    refused = _owner_only("add agents")
    if refused:
        return refused
    bad_effort = _effort_problem(effort)
    if bad_effort:
        return bad_effort
    effort = str(effort).strip().lower() if effort is not None else None
    template_name: Optional[str] = None
    if template:
        from tradingview_mcp.core.arena import templates

        chosen = templates.get(template)
        if not chosen:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"No template {template!r}. Templates: "
                + ", ".join(templates.TEMPLATES) + ".")
        template_name = str(template).strip().lower()
        extra = (strategy or "").strip()
        strategy = str(chosen["strategy"]) + (f"\n\nAlso: {extra}" if extra else "")
        if every_minutes is None:
            every_minutes = int(chosen["every_minutes"])
    from tradingview_mcp.core.arena import rulebots

    if rulebots.is_rule(model):
        # A rule bot makes no model calls and follows its own fixed rules.
        effort = template_name = None
        bot = rulebots.BOTS.get(str(model).strip().lower())
        if bot is None:
            return make_error(ErrorCode.INVALID_PARAMETER,
                              f"No rule bot {model!r}. Rule bots: "
                              + ", ".join(rulebots.BOTS) + ".")
        model = str(model).strip().lower()
        strategy = (strategy or "").strip() or str(bot["strategy"])
        if every_minutes is None:
            every_minutes = int(bot["every_minutes"])
    if every_minutes is None:
        every_minutes = 60
    record = store.get_arena((arena or "").strip().lower())
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    if store.arena_state(record) == "finished":
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"Arena {record['name']!r} is over.")
    name = (name or "").strip().lower()
    if not store.NAME_RE.match(name):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            "An agent name is 1-15 characters: lowercase letters, digits and "
            "hyphens, e.g. 'trend-sonnet'.",
        )
    if store.agent_by_name(record["id"], name):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"Arena {record['name']!r} already has {name!r}.")
    if not (strategy or "").strip():
        return make_error(ErrorCode.INVALID_PARAMETER,
                          "Give the agent a strategy: what it trades, when, "
                          "and how it manages risk.")
    late_ms = store.now_ms() - int(record["starts_ms"])
    if store.arena_state(record) == "running" and late_ms > LATE_JOIN_GRACE_MS \
            and not force:
        hours = late_ms / 3_600_000
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Arena {record['name']!r} started {hours:.1f} hours ago. An agent "
            "added now is compared with BTC from the moment it joins, but it "
            "races a shorter window than the others, so its rank is not a "
            "like-for-like comparison. Pass force=true to add it anyway, or "
            "create a new arena and add every agent before it starts "
            "(starts_in_minutes).",
            retryable=False, needs_force=True, started_hours_ago=round(hours, 1))
    try:
        every_minutes = int(every_minutes)
    except (TypeError, ValueError):
        every_minutes = 60
    every_minutes = max(5, min(every_minutes, 1440))

    from tradingview_mcp.core.arena import pricing

    model = (model or _DEFAULT_MODEL).strip()
    rule = rulebots.is_rule(model)
    unknown_model = not rule and not pricing.is_known(model)
    space = space_name(record["name"], name)
    key = spaces.add(space)
    agent = store.add_agent(record["id"], name, space, model,
                            strategy.strip(), every_minutes,
                            template=template_name, effort=effort)
    _remember_join_price(record, agent)

    # The wallet is made as the owner would make it, before the guards know
    # the space is an agent's: the rules forbid an agent from resetting.
    def make_wallet():
        spaces.CURRENT.set(space)
        from tradingview_mcp.core.services import paper_store
        paper_store.select_wallet(None)
        paper_store.reset_wallet(record["starting_balance"], record["currency"],
                                 record["fee_pct"], record["max_leverage"],
                                 note=f"arena {record['name']} / {name}")
    contextvars.Context().run(make_wallet)

    base = public_url()
    out: Dict[str, Any] = {
        "agent": describe_agent(agent),
        **({"agent_link": base + spaces.link_suffix(key)} if base else {}),
        "link_suffix": spaces.link_suffix(key),
        "link_note": (
            "This link opens ONLY this agent's wallet. "
            + ("agent_link is the full address. " if base else
               "Append it to the server's base address (in place of /mcp). ")
            + "Connect a Claude to it to drive the agent yourself. Treat it "
            "as a secret: whoever has it trades for this agent."
        ),
        **({"model_warning": (
            f"{model!r} is not in the price table: if it is not a real model "
            "the runs will fail, and its cost is counted at the highest list "
            "price so the daily budget still holds.")} if unknown_model else {}),
    }
    blocked = _will_not_run(record, rule)
    if blocked:
        out["will_not_run"] = blocked
    if not rule:
        out["cost_estimate"] = cost_estimate(model, every_minutes)
    late_hours = round(max(0, late_ms) / 3_600_000, 1)
    if late_hours > 0 and store.arena_state(record) == "running":
        out["joined_late_hours"] = late_hours
        out["late_note"] = ("Its return and its comparison with BTC are both "
                            "measured from now, when it joins.")
    return out


def _remember_join_price(record: Dict[str, Any], agent: Dict[str, Any]) -> None:
    """Keep BTC's price when an agent joins a running arena, so its window
    against buy-and-hold starts with it. Kept even before the recorder has
    a start price (its first tick, or a feed that was down): the ratio to
    that start price is only taken when the standings are read."""
    if store.arena_state(record) != "running":
        return
    from tradingview_mcp.core.arena import recorder

    try:
        price = recorder._benchmark_price(record["benchmark"])
        if price:
            store.set_setting(f"join-price-{agent['id']}", repr(float(price)))
    except Exception:  # noqa: BLE001 - the recorded hours are the fallback
        pass


def _will_not_run(record: Dict[str, Any], rule: bool) -> Optional[Dict[str, str]]:
    """Why a newly added agent would sit idle, and how to change that."""
    if arena_paused(record["id"]):
        return {"reason": f"arena {record['name']!r} is paused",
                "to_turn_on": f"arena_resume with arena={record['name']!r}"}
    if rule:
        return None
    from tradingview_mcp.core.arena import runner

    on, why = runner.enabled()
    if not on:
        return {
            "reason": f"the agent runner is off: {why}",
            "to_turn_on": "On the server, set TRADINGVIEW_MCP_AGENTS=on and "
                          "ANTHROPIC_API_KEY, then restart it.",
            "meanwhile": "Rule bots (model rule:ema-trend, rule:rsi-dip, "
                         "rule:breakout) run for free. Or connect a Claude to "
                         "this agent's link and drive it yourself from your "
                         "own Claude plan: arena_agent_recipe gives the "
                         "connector, the prompt and a schedule.",
        }
    if paused_all():
        return {"reason": "Claude agents are paused everywhere",
                "to_turn_on": "arena_resume with arena='all'"}
    return None


# ── Cost preview ──────────────────────────────────────────────────────────────

# A guess at one run until real runs exist: about ten model calls over the
# cached tool list and a growing conversation.
_ASSUMED_RUN_TOKENS = {"input_tokens": 2_000, "output_tokens": 8_000,
                       "cache_read_tokens": 300_000, "cache_write_tokens": 45_000}


def _run_price(model: str) -> Tuple[float, int]:
    """Estimated USD per run of ``model``, and how many past runs it is the
    average of (0: list prices and an assumed run)."""
    costs: List[float] = []
    if store.db_path().exists():
        for arena in store.list_arenas():
            for agent in store.list_agents(arena["id"]):
                for run in store.list_runs(agent["id"], 50):
                    if run.get("model") == model and run.get("finished_ms") \
                            and run.get("cost_usd"):
                        costs.append(float(run["cost_usd"]))
    if len(costs) >= 3:
        return sum(costs) / len(costs), len(costs)
    from tradingview_mcp.core.arena import pricing

    return pricing.cost_usd(model, **_ASSUMED_RUN_TOKENS), 0


def _runs_per_day(every_minutes: int) -> float:
    from tradingview_mcp.core.arena import runner

    cap = runner._int_env("TRADINGVIEW_MCP_AGENT_DAILY_RUNS", 48, 1, 1440)
    return min(1440 / max(5, int(every_minutes or 60)), float(cap))


def _claude_usd_per_day(price) -> float:
    """Estimated USD a day of every active Claude agent in every arena that
    is not over; ``price(model)`` gives (USD per run, runs measured)."""
    from tradingview_mcp.core.arena import rulebots

    total = 0.0
    if store.db_path().exists():
        for arena in store.list_arenas():
            if store.arena_state(arena) == "finished":
                continue
            for agent in store.list_agents(arena["id"], include_retired=False):
                m = agent.get("model") or _DEFAULT_MODEL
                if not rulebots.is_rule(m):
                    total += price(m)[0] * _runs_per_day(agent["every_minutes"])
    return total


def cost_estimate(model: str, every_minutes: int) -> Dict[str, Any]:
    """What a Claude agent would cost a day, and whether every Claude agent
    together fits the shared daily cap. An estimate, labelled as one."""
    from tradingview_mcp.core.arena import runner

    prices: Dict[str, Tuple[float, int]] = {}

    def price(m: str) -> Tuple[float, int]:
        if m not in prices:
            prices[m] = _run_price(m)
        return prices[m]

    per_run, measured = price(model)
    per_day = per_run * _runs_per_day(every_minutes)
    total = _claude_usd_per_day(price)
    cap = runner.daily_budget_usd()
    fits = cap is None or total <= cap
    out: Dict[str, Any] = {
        "model": model,
        "runs_per_day": round(_runs_per_day(every_minutes), 1),
        "usd_per_run": round(per_run, 3),
        "usd_per_day": round(per_day, 2),
        "all_claude_agents_usd_per_day": round(total, 2),
        "daily_cap_usd": cap,
        "fits_daily_cap": fits,
        "basis": (f"Estimate: the average of {measured} past runs of this model."
                  if measured else
                  "Estimate: list prices and an assumed run of about ten model "
                  "calls. No runs of this model yet, so it is a guess."),
    }
    if not fits:
        out["warning"] = (
            f"Together the Claude agents would spend about ${total:.2f} a day, "
            f"over the ${cap:.2f} daily cap. Once the cap is reached every "
            "Claude agent waits until 00:00 UTC. Run this one less often "
            "(every_minutes) or on a cheaper model (claude-sonnet-5-6, "
            "claude-haiku-5-5).")
    return out


# ── One-call setup ────────────────────────────────────────────────────────────

# When no roster is given: three templates on Opus and one on Sonnet, the
# Sonnet one on the same template as an Opus one so the two models can be
# compared like for like. All decide on 4h candles, which keeps the four
# under the default $10 daily cap by the list-price estimate.
QUICKSTART_ROSTER: Tuple[Dict[str, str], ...] = (
    {"template": "trend", "model": "claude-opus-5-6", "effort": "medium"},
    {"template": "breakout", "model": "claude-opus-5-6", "effort": "medium"},
    {"template": "rotation", "model": "claude-opus-5-6", "effort": "medium"},
    {"template": "trend", "model": "claude-sonnet-5-6", "effort": "medium"},
)
QUICKSTART_MAX_AGENTS = 12
_ENTRY_KEYS = ("name", "template", "model", "effort", "strategy", "every_minutes")


def _rule_bot_names() -> List[Tuple[str, str]]:
    """(model, agent name) for each rule bot, e.g. rule-ema-trend."""
    from tradingview_mcp.core.arena import rulebots

    return [(model, ("rule-" + model.split(":", 1)[1])[:15]) for model in rulebots.BOTS]


def _default_agent_name(template: Optional[str], model: str, taken: set) -> str:
    """"<template>-<model family>", e.g. trend-opus, cut to fit 15
    characters, numbered when taken."""
    parts = model.split("-")
    family = parts[1] if len(parts) > 1 and parts[0] == "claude" else parts[0]
    family = _name_chars(family)[:6] or "claude"
    head = _name_chars(template or "custom")[:8].rstrip("-") or "custom"
    base = f"{head}-{family}"
    if base not in taken:
        return base
    n = 2
    while f"{base[:12].rstrip('-')}-{n}" in taken:
        n += 1
    return f"{base[:12].rstrip('-')}-{n}"


def _name_chars(text: str) -> str:
    """Lowercase letters, digits and hyphens only."""
    import re

    return re.sub(r"[^a-z0-9-]", "", str(text).lower())


def _nothing_created(message: str) -> str:
    """A quickstart refusal: its reason as one sentence, then that nothing
    was made (one period, whether or not the reason had its own)."""
    return message.rstrip().rstrip(".") + ". Nothing was created."


def _check_roster(agents: Optional[List[Any]], include_rule_bots: bool
                  ) -> Tuple[Optional[dict], List[Dict[str, Any]]]:
    """Every Claude agent of a quickstart checked before anything is made:
    (refusal, entries). Entries are normalised, names filled in."""
    from tradingview_mcp.core.arena import rulebots, runner, templates

    def bad(message: str, **extra: Any) -> Tuple[dict, List[Dict[str, Any]]]:
        return (make_error(ErrorCode.INVALID_PARAMETER, _nothing_created(message),
                           retryable=False, **extra), [])

    raw_list = [dict(e) for e in QUICKSTART_ROSTER] if agents is None else agents
    if not isinstance(raw_list, (list, tuple)):
        return bad("agents must be a list of {name, template, model, effort}.")
    if not raw_list and not include_rule_bots:
        return bad("No agents and no rule bots: there would be nobody to race.")
    if len(raw_list) > QUICKSTART_MAX_AGENTS:
        return bad(f"At most {QUICKSTART_MAX_AGENTS} Claude agents in one quickstart "
                   f"({len(raw_list)} given).")
    taken = {n for _, n in _rule_bot_names()} if include_rule_bots else set()
    entries: List[Dict[str, Any]] = []
    for i, raw in enumerate(raw_list, 1):
        where = f"Agent {i}"
        if not isinstance(raw, dict):
            return bad(f"{where} must be an object like "
                       "{\"template\": \"trend\", \"model\": \"claude-opus-5-6\"}.")
        unknown = sorted(set(raw) - set(_ENTRY_KEYS))
        if unknown:
            return bad(f"{where} has unknown fields {', '.join(unknown)}. Fields: "
                       + ", ".join(_ENTRY_KEYS) + ".", agent=i)
        template = str(raw.get("template") or "").strip().lower() or None
        strategy = str(raw.get("strategy") or "").strip() or None
        if template and not templates.get(template):
            return bad(f"{where}: no template {template!r}. Templates: "
                       + ", ".join(templates.TEMPLATES) + ".", agent=i)
        if not template and not strategy:
            return bad(f"{where} needs a template (see arena_templates) or a strategy.",
                       agent=i)
        model = str(raw.get("model") or _DEFAULT_MODEL).strip()
        if rulebots.is_rule(model):
            return bad(f"{where}: rule bots are added with include_rule_bots; list "
                       "only Claude agents here.", agent=i)
        problem = runner.model_problem(model)
        if problem:
            return bad(f"{where}: {problem}", agent=i)
        effort = raw.get("effort")
        if _effort_problem(effort):
            return bad(f"{where}: no effort level {effort!r}. Levels: "
                       + ", ".join(runner.EFFORTS) + ", or omit it for the server "
                       "default.", agent=i)
        effort = str(effort).strip().lower() if effort is not None else None
        every = raw.get("every_minutes")
        if every is None:
            every = int(templates.get(template)["every_minutes"]) if template else 60
        try:
            if isinstance(every, bool):
                raise TypeError("a yes/no is not a number of minutes")
            every = max(5, min(int(every), 1440))
        except (TypeError, ValueError):
            return bad(f"{where}: every_minutes must be a whole number, 5 to 1440.",
                       agent=i)
        name = raw.get("name")
        if name is not None:
            name = str(name).strip().lower()
            if not store.NAME_RE.match(name):
                return bad(f"{where}: an agent name is 1-15 characters: lowercase "
                           "letters, digits and hyphens, e.g. 'trend-opus'.", agent=i)
            if name in taken:
                return bad(f"{where}: the name {name!r} is used twice"
                           + (" (rule bots are named rule-...)."
                              if name.startswith("rule-") else "."), agent=i)
            taken.add(name)
        entries.append({"name": name, "template": template, "strategy": strategy,
                        "model": model, "effort": effort, "every_minutes": every})
    for entry in entries:  # after every given name is known
        if entry["name"] is None:
            entry["name"] = _default_agent_name(entry["template"], entry["model"], taken)
            taken.add(entry["name"])
    return None, entries


def _undo_arena(record: Dict[str, Any]) -> None:
    """Take back an arena whose setup failed part way: close its agents'
    links and delete its rows."""
    for agent in store.list_agents(record["id"]):
        try:
            spaces.remove(agent["space"])
        except Exception:  # noqa: BLE001 - the rows go regardless
            pass
    store.delete_arena(record["id"])


def quickstart(name: str, days: Optional[float] = 7.0,
               starting_balance: float = 10_000.0,
               agents: Optional[List[Any]] = None, include_rule_bots: bool = True,
               starts_in_minutes: float = 10.0,
               max_total_drawdown_pct: Optional[float] = DEFAULT_TOTAL_DRAWDOWN_PCT,
               title: Optional[str] = None, accept_cost: bool = False) -> dict:
    """Set up a whole AI trading war in one call: the arena with a delayed
    start, every Claude agent listed and fresh copies of the rule bots, all
    entered before the start so everyone races the same window against the
    same BTC benchmark. Checks everything first and creates nothing when any
    part is wrong, or when the projected spend per day is over the daily cap
    and ``accept_cost`` is not set. Returns the dashboard link, each agent's
    link and the projected spend per day against the daily cap (an
    estimate)."""
    refused = _owner_only("start an arena")
    if refused:
        return refused
    from tradingview_mcp.core.arena import runner

    try:
        starts_in_minutes = float(10.0 if starts_in_minutes is None else starts_in_minutes)
    except (TypeError, ValueError):
        starts_in_minutes = -1.0
    if not 1 <= starts_in_minutes <= 10_080:
        return make_error(ErrorCode.INVALID_PARAMETER, _nothing_created(
                          "starts_in_minutes must be 1 to 10,080 (a week): every "
                          "agent is entered before the start"), retryable=False)
    rules = {"max_total_drawdown_pct": (DEFAULT_TOTAL_DRAWDOWN_PCT
                                        if max_total_drawdown_pct is None
                                        else max_total_drawdown_pct)}
    # fee_pct and max_leverage are fixed here, and starts_in_minutes is
    # already a number: only this tool's own fields can fail to be one.
    settings = _arena_settings(name, starting_balance, days, starts_in_minutes,
                               0.05, 5.0, rules,
                               number_fields="starting_balance and days")
    if "error" in settings:
        settings["error"]["message"] = _nothing_created(settings["error"]["message"])
        return settings
    include_rule_bots = bool(include_rule_bots)
    problem, entries = _check_roster(agents, include_rule_bots)
    if problem:
        return problem

    # The projection, before anything is made: the arenas already running
    # plus this roster, at list prices.
    prices: Dict[str, Tuple[float, int]] = {}

    def price(m: str) -> Tuple[float, int]:
        if m not in prices:
            prices[m] = _run_price(m)
        return prices[m]

    others = _claude_usd_per_day(price)
    per_agent = {e["name"]: price(e["model"])[0] * _runs_per_day(e["every_minutes"])
                 for e in entries}
    this_arena = sum(per_agent.values())
    cap = runner.daily_budget_usd()
    total = others + this_arena
    fits = cap is None or total <= cap
    measured = sorted({e["model"] for e in entries if price(e["model"])[1]})
    cost = {
        "this_arena_usd_per_day": round(this_arena, 2),
        "other_arenas_usd_per_day": round(others, 2),
        "all_claude_agents_usd_per_day": round(total, 2),
        "daily_cap_usd": cap,
        "fits_daily_cap": fits,
        "basis": (
            "Estimate at list prices, not a bill. "
            + (f"Average of past runs for {', '.join(measured)}; " if measured else "")
            + "models with fewer than 3 past runs use an assumed run of about "
              "ten model calls. Higher effort usually costs more than that. "
              "Rule bots cost nothing."),
    }
    over_cap = None
    if not fits:
        over_cap = (
            f"Over the daily cap: together the Claude agents would spend about "
            f"${total:.2f} a day (this arena ${this_arena:.2f}, others "
            f"${others:.2f}) against a ${cap:.2f} cap. Runs are paced, so some "
            "turns are skipped, and once the cap is reached every Claude agent "
            "waits until 00:00 UTC. Fewer agents, longer intervals or cheaper "
            "models fit more in.")
    # Refused before anything is written, unless the owner accepts it. Rule
    # bots alone add nothing to the spend, so they are never held back.
    if over_cap and this_arena > 0 and not accept_cost:
        return make_error(ErrorCode.INVALID_PARAMETER, _nothing_created(
                          over_cap + " Pass accept_cost=true to create it anyway"),
                          retryable=False, cost=cost)

    created = create_arena(settings["name"], settings["starting_balance"], settings["days"],
                           settings["starts_in_minutes"], title=title, rules=rules)
    if "error" in created:
        return created
    record = store.get_arena(settings["name"])
    added: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    bots: List[Tuple[str, Dict[str, Any]]] = []
    try:
        for e in entries:
            out = add_agent(record["name"], e["name"], e["strategy"], e["model"],
                            e["every_minutes"], e["template"], False, e["effort"])
            if "error" in out:
                raise RuntimeError(f"{e['name']}: {out['error'].get('message')}")
            added.append((e, out))
        if include_rule_bots:
            for model, bot_name in _rule_bot_names():
                out = add_agent(record["name"], bot_name, None, model)
                if "error" in out:
                    raise RuntimeError(f"{bot_name}: {out['error'].get('message')}")
                bots.append((model, out))
    except Exception as exc:  # noqa: BLE001 - undone, then reported
        _undo_arena(record)
        return make_error(ErrorCode.INTERNAL_ERROR,
                          f"Setting up the arena failed ({exc}). It was undone: "
                          "nothing was created.", retryable=True)

    final = store.get_arena(record["id"])
    claude_rows = []
    for e, out in added:
        row = {**{k: out["agent"][k] for k in ("name", "model", "template", "effort",
                                               "runs_every_minutes")},
               "usd_per_day_estimate": round(per_agent[e["name"]], 2)}
        for key in ("agent_link", "link_suffix"):
            if key in out:
                row[key] = out[key]
        claude_rows.append(row)
    bot_rows = [{"name": out["agent"]["name"], "model": model,
                 "runs_every_minutes": out["agent"]["runs_every_minutes"],
                 "usd_per_day_estimate": 0.0} for model, out in bots]

    warnings: List[str] = []
    if over_cap:
        warnings.append(over_cap)
    on, why = runner.enabled()
    if entries and not on:
        warnings.append(
            f"The agent runner is off ({why}): the Claude agents will not run. "
            "On the server, set TRADINGVIEW_MCP_AGENTS=on and ANTHROPIC_API_KEY, "
            "then restart it. Rule bots run anyway. To drive a Claude agent from "
            "your own Claude plan meanwhile, use arena_agent_recipe.")
    elif entries and paused_all():
        warnings.append("Claude agents are paused everywhere: arena_resume with "
                        "arena='all' lets them run.")
    base = public_url()
    return {
        "created": describe_arena(final),
        **dashboard_link(),
        "claude_agents": claude_rows,
        "rule_bots": bot_rows,
        "links_note": (
            "Each agent link opens only that agent's wallet: treat it as a "
            "secret. "
            + ("agent_link is the full address." if base else
               "Append link_suffix to the server's base address (in place of /mcp).")),
        "cost": cost,
        "runner": {"on": on, "reason": None if on else why,
                   "claude_agents_paused": paused_all()},
        "warnings": warnings,
        "next": ("Every agent joined before the start, so all share one window and "
                 "one BTC benchmark. Watch it on the dashboard, or with "
                 "arena_standings once it starts."),
        "as_of": store.iso(store.now_ms()),
    }


def stop_arena(arena: str) -> dict:
    refused = _owner_only("stop an arena")
    if refused:
        return refused
    record = store.get_arena((arena or "").strip().lower())
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.")
    if store.arena_state(record) == "finished":
        return {"already_finished": describe_arena(record)}
    from tradingview_mcp.core.arena import recorder

    stopped = store.now_ms()
    store.update_arena(record["id"], stopped_ms=stopped)
    final = store.get_arena(record["id"])
    recorder.record_arena(final, stopped)  # the final values, at the end
    recorder.mark_final(final, stopped)
    queue_final_report(final)
    return {"stopped": describe_arena(final),
            "final": standings(final["name"]).get("leaderboard")}


def final_report(record: Dict[str, Any]) -> str:
    """The closing message for a finished arena: who won, by how much,
    against holding BTC, and after paying for the model."""
    board = standings(record["name"])
    rows = board.get("leaderboard") or []
    hold = ((board.get("benchmarks") or {}).get("buy_and_hold") or {}).get("return_pct")
    days = board.get("hours_recorded", 0) / 24
    lines = [f"🏁 {record.get('title') or record['name']} is over"
             + (f" after {days:.1f} days" if days else "") + "."]
    if not rows:
        return lines[0] + " No agents took part."
    for r in rows[:8]:
        after = (f", {r['return_after_ai_cost_pct']:+.2f}% after ${r['ai_cost_usd']:.2f} of AI"
                 if r.get("ai_cost_usd") else "")
        place = f"{r['rank']}." if r.get("rank") else "–"
        late = (f" · joined {r['joined_late_hours']:g} h late"
                if (r.get("joined_late_hours") or 0) >= 1 else "")
        lines.append(f"{place} {r['agent']} {r['return_pct']:+.2f}%{after} · "
                     f"{r['trades']} trades · max drawdown {r['max_drawdown_pct']:.1f}%{late}")
    ranked = [r for r in rows if r.get("rank")]
    if hold is not None:
        lines.append(f"BTC buy & hold {hold:+.2f}%")
        # Each ranked agent against BTC over its own window (a late joiner's
        # is shorter). One that never ran or traded beat nothing: it sat out.
        net = [r for r in ranked if r.get("vs_buy_and_hold_after_ai_cost_pct",
                                           r["return_pct"] - hold) > 0]
        if not ranked:
            lines.append("No agent ran or traded, so none is compared with BTC.")
        else:
            lines.append(f"{len(net)} of {len(ranked)} ranked agents beat holding "
                         "BTC after AI cost." if net
                         else "Nobody beat holding BTC after AI cost.")
    idle = len(rows) - len(ranked)
    if idle == 1:
        lines.append("1 Claude agent never ran or traded and is not ranked.")
    elif idle:
        lines.append(f"{idle} Claude agents never ran or traded and are not ranked.")
    winner = next((r for r in rows if r.get("rank") == 1), None)
    edge = winner and ((winner.get("edge_after_ai_cost") or winner.get("edge") or {})
                       .get("read"))
    if edge:
        lines.append(f"Winner after AI cost: {winner['agent']}, {edge}.")
    if board.get("reliability"):
        lines.append(f"⚠️ {board['reliability']}")
    late = store.get_setting(f"final-late-{record['id']}")
    if late:
        lines.append(f"⚠️ Final values were taken {late} minutes after the end "
                     "(the server was not running at the end).")
    return "\n".join(lines)


def queue_final_report(record: Dict[str, Any]) -> bool:
    """Send the closing message to the owner's Telegram, once per arena."""
    from tradingview_mcp.core import notify

    def queue() -> bool:
        spaces.CURRENT.set(None)
        return notify.record(f"arena-final-{record['id']}", final_report(record))
    try:
        return contextvars.Context().run(queue)
    except Exception:  # noqa: BLE001 - a message never breaks the arena
        return False


def retire_agent(arena: str, agent: str) -> dict:
    refused = _owner_only("retire agents")
    if refused:
        return refused
    record = store.get_arena((arena or "").strip().lower())
    found = record and store.agent_by_name(record["id"], (agent or "").lower())
    if not found:
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"No agent {agent!r} in arena {arena!r}.")
    store.update_agent(found["id"], retired_ms=store.now_ms())
    return {"retired": describe_agent(store.get_agent(found["id"])),
            "note": "It keeps its positions and place on the board; it opens "
                    "nothing new and is no longer run."}


def _set_pause(arena: str, on: bool) -> dict:
    action = "pause arenas" if on else "resume arenas"
    refused = _owner_only(action)
    if refused:
        return refused
    target = (arena or "").strip().lower()
    value = "1" if on else ""
    if target == "all":
        store.set_setting("paused-all", value)
        return {
            ("paused" if on else "resumed"): "every Claude agent, in every arena",
            "note": ("The runner starts no Claude agent until arena_resume "
                     "with arena='all'. Rule bots keep running (they cost "
                     "nothing). Open positions keep their stops and targets."
                     if on else
                     "Claude agents run again on their schedules. A pause "
                     "set on one arena stays until that arena is resumed."),
            "as_of": store.iso(store.now_ms()),
        }
    record = store.get_arena(target) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"No arena {arena!r}. Give an arena's name, or 'all' "
                          "for every Claude agent.", retryable=False)
    store.set_setting(f"paused-arena-{record['id']}", value)
    agents = [a["name"] for a in store.list_agents(record["id"], include_retired=False)]
    out = {
        ("paused" if on else "resumed"): record["name"],
        "agents": agents,
        "note": ("The runner starts none of its agents, rule bots included, "
                 "until arena_resume. Open positions keep their stops and "
                 "targets, and equity is still recorded every hour."
                 if on else "Its agents run again on their schedules."),
        "as_of": store.iso(store.now_ms()),
    }
    if not on and paused_all():
        out["still_paused"] = ("Claude agents are still paused everywhere; "
                               "arena_resume with arena='all' lifts that.")
    if store.arena_state(record) == "finished":
        out["note"] = f"Arena {record['name']!r} is over, so nothing runs in it anyway."
    return out


def pause(arena: str) -> dict:
    """Stop the runner starting agents: one arena's (rule bots included), or
    with ``arena="all"`` every Claude agent's. Reversible with resume()."""
    return _set_pause(arena, True)


def resume(arena: str) -> dict:
    return _set_pause(arena, False)


# ── Read ──────────────────────────────────────────────────────────────────────

def describe_arena(arena: Dict[str, Any]) -> Dict[str, Any]:
    stored = arena.get("rules") or {}
    rules = {**store.DEFAULT_RULES, **stored}
    # Off unless the arena itself has it: arenas made before it existed.
    rules["max_total_drawdown_pct"] = stored.get("max_total_drawdown_pct")
    return {
        "name": arena["name"],
        "title": arena.get("title"),
        "state": store.arena_state(arena),
        "starts_at": store.iso(arena["starts_ms"]),
        "ends_at": store.iso(store.arena_end_ms(arena)),
        "starting_balance": arena["starting_balance"],
        "currency": arena["currency"],
        "fee_pct_per_side": arena["fee_pct"],
        "max_leverage": arena["max_leverage"],
        "rules": rules,
        "benchmark": f"{arena['benchmark']} buy and hold",
        "paused": arena_paused(arena["id"]) if "id" in arena else False,
    }


def effort_view(agent: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """The effort the agent's runs use, and whether it is the agent's own
    setting or the server's default. None for a rule bot (no model calls)."""
    from tradingview_mcp.core.arena import rulebots, runner

    model = agent.get("model") or _DEFAULT_MODEL
    if rulebots.is_rule(model):
        return {"effort": None, "effort_source": None}
    own = agent.get("effort")
    return {"effort": runner.effort_for(model, own),
            "effort_source": "agent" if own else "server default"}


def describe_agent(agent: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": agent["name"],
        "model": agent.get("model"),
        "template": agent.get("template"),
        **effort_view(agent),
        "strategy": agent.get("strategy"),
        "runs_every_minutes": agent.get("every_minutes"),
        "joined_at": store.iso(agent.get("created_ms")),
        "retired": bool(agent.get("retired_ms")),
    }


def strategy_templates() -> dict:
    from tradingview_mcp.core.arena import templates

    from tradingview_mcp.core.arena import rulebots

    return {"templates": templates.catalogue(),
            "rule_bots": rulebots.catalogue(),
            "rule_bots_use": "arena_add_agent with model=<rule bot>: free baselines "
                             "that need no API key; a Claude agent should beat them "
                             "after its AI cost.",
            "use": "arena_add_agent with template=<name>; add a strategy to "
                   "append your own instructions to it.",
            "quickstart": "arena_quickstart creates a new arena and enters "
                          "several templates, models and effort levels at "
                          "once, with fresh rule bots, before it starts."}


def list_arenas() -> dict:
    arenas = store.list_arenas() if store.db_path().exists() else []
    out = {
        "arenas": [
            {**describe_arena(a),
             "agents": [describe_agent(x) for x in store.list_agents(a["id"])]}
            for a in arenas
        ],
        "count": len(arenas),
    }
    if spaces.CURRENT.get() is None:
        if arenas:
            out.update(dashboard_link())
        from tradingview_mcp.core.arena import runner
        on, why = runner.enabled()
        out["agent_runner"] = {"on": on, "reason": None if on else why,
                               "budget": runner.budget(),
                               "claude_agents_paused": paused_all()}
    return out


def run_agent_now(arena: str, agent: str) -> Dict[str, Any]:
    """Run one agent once, now, whatever its schedule. Owner only."""
    refused = _owner_only("run an agent")
    if refused:
        return refused
    from tradingview_mcp.core.arena import rulebots, runner

    record = store.get_arena(arena)
    found = store.agent_by_name(record["id"], agent) if record else None
    rule = bool(found) and rulebots.is_rule(found.get("model"))
    on, why = runner.enabled()
    if not on and not rule:
        return make_error(
            ErrorCode.DEPENDENCY_MISSING,
            f"The agent runner is off: {why}. On the server, the owner sets "
            "TRADINGVIEW_MCP_AGENTS=on and ANTHROPIC_API_KEY, then restarts.",
            retryable=False)
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"no arena named {arena}")
    if not found:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"no agent {agent} in {arena}")
    if found.get("retired_ms"):
        return make_error(ErrorCode.INVALID_PARAMETER, f"{agent} is retired")
    if store.arena_state(record) != "running":
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"{arena} is {store.arena_state(record)}, not running")
    if runner.running_now(found["id"]):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"{agent} is in the middle of a run; try again when it ends.",
                          retryable=True)
    spend = runner.budget()
    if spend["exhausted"] and not rule:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Today's agent budget is spent (${spend['spent_today_usd']} of "
            f"${spend['daily_cap_usd']}). It resets at 00:00 UTC; the owner can "
            "raise TRADINGVIEW_MCP_AGENT_DAILY_USD on the server.", retryable=False)
    return {"run": runner.run_agent(found, record), "budget": runner.budget()}


def _closed_positions(space: str) -> List[Dict[str, Any]]:
    from tradingview_mcp.core.services import paper_store

    def read():
        paper_store.select_wallet(None)
        if not paper_store.db_path(None).exists():
            return []
        return paper_store.list_positions(paper_store.CLOSED)
    return in_space(space, read)


def _all_positions(space: str) -> List[Dict[str, Any]]:
    from tradingview_mcp.core.services import paper_store

    def read():
        paper_store.select_wallet(None)
        if not paper_store.db_path(None).exists():
            return []
        return paper_store.list_positions(None)
    return in_space(space, read)


_EDGE_CACHE: Dict[tuple, Dict[str, Any]] = {}


def _edge_cached(arena_id: int, agent_id: int, series: list, bench: list,
                 competitors: int, trades: Optional[int] = None,
                 kind: str = "raw") -> Dict[str, Any]:
    """The bootstrap is the slow part of the standings; its inputs change only
    when a new hour is recorded (or the current one is rewritten)."""
    key = (kind, arena_id, agent_id, competitors, trades, len(series), len(bench),
           series[-1]["equity"] if series else None,
           bench[-1]["equity"] if bench else None)
    hit = _EDGE_CACHE.get(key)
    if hit is None:
        if len(_EDGE_CACHE) > 500:
            _EDGE_CACHE.clear()
        hit = _EDGE_CACHE[key] = stats.edge(series, bench, competitors=competitors,
                                            trades=trades)
    return hit


def _join_baseline(record: Dict[str, Any], agent: Dict[str, Any],
                   bench: List[Dict[str, Any]]) -> float:
    """BTC buy-and-hold's equity when this agent joined: the start of the
    window its own return is compared over. An agent entered before the
    start shares the arena's window."""
    start = float(record["starting_balance"])
    joined = int(agent.get("created_ms") or 0)
    if joined <= int(record["starts_ms"]):
        return start
    try:
        price = float(_setting(f"join-price-{agent['id']}") or 0)
    except ValueError:
        price = 0.0
    if price > 0 and record.get("benchmark_start"):
        return start * price / float(record["benchmark_start"])
    # No price kept at the join: the last benchmark value recorded before it.
    before = [r for r in bench if r["at_ms"] <= joined]
    if before:
        return float(before[-1]["equity"])
    if price <= 0 and joined - int(record["starts_ms"]) > LATE_JOIN_GRACE_MS:
        # A late joiner with no price at its join and nothing recorded before
        # it (the feed was down): the first value recorded after it, not
        # BTC's whole move since the arena started.
        after = [r for r in bench if r["at_ms"] > joined]
        if after:
            return float(after[0]["equity"])
    return start


def _after_cost_series(series: List[Dict[str, Any]],
                       runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Hourly equity less the AI cost of every run started by that hour."""
    costs = sorted((int(r["started_ms"]), float(r.get("cost_usd") or 0.0)) for r in runs)
    out, spent, i = [], 0.0, 0
    for row in series:
        while i < len(costs) and costs[i][0] <= row["at_ms"]:
            spent += costs[i][1]
            i += 1
        out.append({**row, "equity": float(row["equity"]) - spent})
    return out


def _short_error(error: str) -> str:
    line = " ".join(str(error).split())
    return line if len(line) <= 80 else line[:77] + "..."


def agent_status(agent: Dict[str, Any], record: Dict[str, Any], runs: int,
                 last: Optional[Dict[str, Any]],
                 runner_state: Optional[Dict[str, Any]] = None,
                 active: bool = False, owner: bool = True) -> str:
    """What the agent is doing now, in a word or two, so an idle Claude
    agent is not mistaken for one that chose to sit out.

    ``active``: its wallet has traded or moved. With no runner runs, that is
    someone driving it through its link, so it is running whatever the
    runner's switch. ``owner``: only the owner reads a failing run's error
    text (it can name an auth or billing problem); other links see
    "failing"."""
    from tradingview_mcp.core.arena import rulebots

    rule = rulebots.is_rule(agent.get("model"))
    if agent.get("retired_ms"):
        return "retired"
    state = store.arena_state(record)
    if state == "finished":
        return "idle: arena over"
    if state == "upcoming":
        return "idle: not started"
    if arena_paused(record["id"]) or (not rule and paused_all()):
        return "paused"
    if runs == 0:
        if active:  # driven by hand through its link: the runner plays no part
            return "running"
        return _runner_idle(rule, runner_state) or "never run"
    idle = _runner_idle(rule, runner_state)
    if idle:
        return idle
    if last:
        if last.get("error"):
            return ("failing: " + _short_error(last["error"])) if owner else "failing"
        if not last.get("finished_ms") and store.now_ms() - last["started_ms"] >= 3_600_000:
            return "failing: last run never finished"
    return "running"


def _runner_idle(rule: bool, runner_state: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why the runner would not run a Claude agent now, if it would not."""
    if rule:
        return None
    if runner_state is None:
        from tradingview_mcp.core.arena import runner

        on, _ = runner.enabled()
        runner_state = {"on": on, "exhausted": runner.budget()["exhausted"]}
    if not runner_state["on"]:
        return "idle: runner off"
    if runner_state["exhausted"]:
        return "idle: budget spent"
    return None


def heartbeat_state(now_ms: Optional[int] = None) -> Dict[str, Any]:
    """When the recorder and the runner last made a pass, and whether either
    is late. Late only matters while an arena runs, and not in the first
    minutes after a restart, before either loop has had its first turn."""
    from tradingview_mcp.core.arena import recorder

    now = now_ms if now_ms is not None else store.now_ms()
    exists = store.db_path().exists()
    running = exists and any(store.arena_state(a, now) == "running"
                             for a in store.list_arenas())
    limits = {"recorder": int(3 * recorder.tick_minutes() * 60_000),
              "runner": RUNNER_STALE_MS}
    out: Dict[str, Any] = {}
    for kind, limit in limits.items():
        try:
            at = int(float(_setting(f"heartbeat-{kind}") or 0)) or None
        except ValueError:
            at = None
        age = None if at is None else max(0, now - at)
        late = (running and now - _STARTED_MS > limit
                and (age is None or age > limit))
        out[kind] = {"at": store.iso(at), "age_seconds": None if age is None else age // 1000,
                     "late_after_seconds": limit // 1000, "stale": late}
    out["arena_running"] = running
    return out


def _heartbeats_block() -> Dict[str, Any]:
    beats = heartbeat_state()
    stale = [k for k in ("recorder", "runner") if beats[k]["stale"]]
    out: Dict[str, Any] = {"recorder": beats["recorder"]["at"],
                           "runner": beats["runner"]["at"], "stale": bool(stale)}
    if stale:
        out["note"] = (" and ".join(stale).capitalize() + " has not made a pass "
                       "for longer than it should: "
                       + ("the numbers here may be old." if "recorder" in stale
                          else "agents are not being run."))
    return out


def standings(arena: str, include_series: bool = False) -> dict:
    """The leaderboard: every agent ranked by return after AI cost, each
    against BTC over its own window, with what it cost and what it is doing.
    ``include_series`` adds each agent's hourly equity and BTC buy-and-hold,
    thinned so all lines share SERIES_POINT_BUDGET points, and P&L per UTC
    day for the last SERIES_DAYS_MAX days."""
    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    from tradingview_mcp.core.arena import rulebots, runner

    on, _ = runner.enabled()
    runner_state = {"on": on, "exhausted": runner.budget()["exhausted"]}
    owner = spaces.CURRENT.get() is None
    start = float(record["starting_balance"])
    rows = []
    agents = store.list_agents(record["id"])
    bench = store.equity_series(record["id"], 0)
    bench_equity = float(bench[-1]["equity"]) if bench else start
    recorded: Dict[str, List[Dict[str, Any]]] = {}
    for agent in agents:
        series = store.equity_series(record["id"], agent["id"])
        recorded[agent["name"]] = series
        values = [float(r["equity"]) for r in series]
        equity = values[-1] if values else start
        closed = _closed_positions(agent["space"])
        trades = stats.trade_stats(closed)
        last = store.last_run(agent["id"])
        spend = store.run_cost(agent["id"])
        pnl = equity - start
        rule = rulebots.is_rule(agent.get("model"))
        return_pct = stats.total_return_pct(start, equity) or 0.0
        after_pct = (pnl - spend["cost_usd"]) / start * 100
        joined_bench = _join_baseline(record, agent, bench)
        bench_pct = stats.total_return_pct(joined_bench, bench_equity) or 0.0
        late_ms = max(0, int(agent.get("created_ms") or 0) - int(record["starts_ms"]))
        edge = _edge_cached(record["id"], agent["id"], series, bench, len(agents),
                            trades["trades"])
        if spend["cost_usd"] > 0:
            costed = _after_cost_series(series, store.list_runs(agent["id"], 100_000))
            edge_after = _edge_cached(record["id"], agent["id"], costed, bench,
                                      len(agents), trades["trades"], kind="after-cost")
        else:
            edge_after = edge
        open_count = series[-1]["open_count"] if series else 0
        # A wallet that traded or moved is in the race even with no runner
        # runs: someone drives it through its link.
        active = trades["trades"] > 0 or (open_count or 0) > 0 or abs(equity - start) >= 0.01
        rows.append({
            "agent": agent["name"],
            "model": agent.get("model"),
            "template": agent.get("template"),
            "effort": effort_view(agent)["effort"],
            "status": agent_status(agent, record, spend["runs"], last, runner_state,
                                   active=active, owner=owner),
            "equity": round(equity, 2),
            "return_pct": round(return_pct, 2),
            "max_drawdown_pct": round(stats.max_drawdown_pct([start, *values]), 2),
            "sharpe": (round(s, 2) if (s := stats.sharpe(values)) is not None else None),
            "open_positions": open_count,
            **{k: trades[k] for k in ("trades", "win_rate_pct", "profit_factor",
                                      "fees_paid", "best", "worst")},
            "last_run_at": store.iso(last["started_ms"]) if last else None,
            "runs": spend["runs"],
            "ai_cost_usd": round(spend["cost_usd"], 2),
            # What the strategy made after paying for the model that ran it.
            "pnl_after_ai_cost": round(pnl - spend["cost_usd"], 2),
            "return_after_ai_cost_pct": round(after_pct, 2),
            "joined_at": store.iso(agent.get("created_ms")),
            "joined_late_hours": round(late_ms / 3_600_000, 1),
            # BTC buy and hold over this agent's own window, from when it joined.
            "benchmark_return_pct": round(bench_pct, 2),
            "vs_buy_and_hold_pct": round(return_pct - bench_pct, 2),
            "vs_buy_and_hold_after_ai_cost_pct": round(after_pct - bench_pct, 2),
            "retired": bool(agent.get("retired_ms")),
            "edge": edge,
            "edge_after_ai_cost": edge_after,
            "_rankable": rule or spend["runs"] > 0 or active,
        })
    # A Claude agent that neither ran nor traded has no result to rank, only
    # a balance.
    ranked = sorted((r for r in rows if r["_rankable"]),
                    key=lambda r: (-r["return_after_ai_cost_pct"], r["max_drawdown_pct"],
                                   -r["return_pct"]))
    unranked = sorted((r for r in rows if not r["_rankable"]),
                      key=lambda r: -r["return_pct"])
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    for row in unranked:
        row["rank"] = None
    rows = ranked + unranked
    for row in rows:
        del row["_rankable"]

    bench_return = stats.total_return_pct(start, bench_equity) or 0.0
    hours = len(bench) or max((len(store.equity_series(record["id"], a["id"]))
                               for a in store.list_agents(record["id"])), default=0)
    total_trades = sum(r["trades"] for r in rows)
    out = {
        "arena": describe_arena(record),
        "leaderboard": rows,
        "ranking": (
            "Ranked by return after AI cost (rule bots cost nothing). A Claude "
            "agent that has neither run nor traded has no rank; one driven "
            "through its link is ranked. vs_buy_and_hold_pct compares each "
            "agent with holding BTC from the moment it joined."
        ),
        "heartbeats": _heartbeats_block(),
        "benchmarks": {
            "buy_and_hold": {
                "symbol": record["benchmark"],
                "equity": round(bench_equity, 2),
                "return_pct": round(bench_return, 2),
                "max_drawdown_pct": round(stats.max_drawdown_pct(
                    [start, *[float(r["equity"]) for r in bench]]), 2),
            },
            "do_nothing": {"equity": start, "return_pct": 0.0},
        },
        "hours_recorded": hours,
        "ai_cost_note": (
            "ai_cost_usd is estimated from token counts at list prices; the "
            "Anthropic Console has the bill. Paper P&L is in the arena's "
            "currency, cost in USD."
        ),
        "reliability": stats.reliability_note(
            hours, min((r["trades"] for r in rows), default=0)),
        "as_of": store.iso(store.now_ms()),
        "display_hint": (
            "If the person is looking at this, draw the leaderboard as a "
            "table with the buy-and-hold and do-nothing rows included, show "
            "each agent's status, and say plainly whether anyone beats simply "
            "holding BTC after AI cost. If heartbeats.stale, say so first."
        ),
    }
    if include_series:
        out["series"] = _series_block(record, recorded, bench)
        out["display_hint"] += (
            " With series: draw one equity line per agent and a dashed BTC "
            "buy-and-hold line (x is t0 plus each point's hours), with the "
            "starting balance as a reference, and a daily P&L bar strip under it.")
    return out


# ── Equity over time ──────────────────────────────────────────────────────────

# A tool result has to stay small enough to read: every line of a series
# shares one budget of points, so a month with eight agents stays under
# 20 KB of JSON (200 points a line with full timestamps was over 80 KB).
SERIES_POINT_BUDGET = 1000
SERIES_MIN_POINTS = 24       # per line, however many agents there are
SERIES_DAYS_MAX = 60         # UTC days of P&L listed, the most recent
_HOUR_MS = 3_600_000
_DAY_MS = 86_400_000


def series_points_per_line(agents: int) -> int:
    """Each line's share of SERIES_POINT_BUDGET: one line per agent plus
    one for the benchmark, and never fewer than SERIES_MIN_POINTS."""
    return max(SERIES_MIN_POINTS, SERIES_POINT_BUDGET // (max(0, int(agents)) + 1))


def series_step_ms(first_ms: Optional[int], last_ms: Optional[int],
                   max_points: int) -> int:
    """The window that keeps every line at or under ``max_points`` points:
    one hour, or as many whole hours as needed. One window for every line,
    so they stay aligned."""
    if first_ms is None or last_ms is None:
        return _HOUR_MS
    hours = (last_ms - first_ms) // _HOUR_MS + 1
    return _HOUR_MS * max(1, -(-hours // max(1, max_points - 2)))


def thin_series(points: List[List[Any]], step_ms: int) -> List[List[Any]]:
    """The first point, then each window's close (its last point), so the
    newest value is always kept. At most series_step_ms's ``max_points``
    points when ``step_ms`` comes from it over the same span."""
    if step_ms <= _HOUR_MS or len(points) <= 2:
        return list(points)
    out = [points[0]]
    window = None
    for p in points[1:]:
        w = p[0] - p[0] % step_ms
        if w == window:
            out[-1] = p
        else:
            out.append(p)
            window = w
    return out


def _daily(rows: List[Dict[str, Any]], start: float) -> Dict[str, float]:
    """P&L per UTC day, by 'YYYY-MM-DD', from the whole series (so each
    day is measured from the day before, whatever is listed)."""
    return {(store.iso(d["period_ms"]) or "")[:10]: d["pnl"]
            for d in stats.period_pnl(rows, _DAY_MS, start)}


def _minute_iso(ms: Optional[int]) -> Optional[str]:
    """A UTC time to the minute, e.g. '2026-12-01T09:00Z'."""
    return None if ms is None else (store.iso(ms) or "")[:16] + "Z"


def _series_block(record: Dict[str, Any], recorded: Dict[str, List[Dict[str, Any]]],
                  bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hourly equity per agent and for BTC buy-and-hold as [hours after t0,
    equity] pairs, every line sharing SERIES_POINT_BUDGET, and P&L per UTC
    day for the last SERIES_DAYS_MAX days, aligned with one list of days."""
    start = float(record["starting_balance"])
    lines = {name: [[r["hour_ms"], round(float(r["equity"]), 2)] for r in rows]
             for name, rows in recorded.items()}
    bench_line = [[r["hour_ms"], round(float(r["equity"]), 2)] for r in bench]
    ends = [p[0] for line in [*lines.values(), bench_line] for p in line[:1] + line[-1:]]
    t0 = min(ends, default=None)
    per_line = series_points_per_line(len(lines))
    step = series_step_ms(t0, max(ends, default=None), per_line)

    def shown(line: List[List[Any]]) -> List[List[Any]]:
        return [[int((t - t0) // _HOUR_MS), v] for t, v in thin_series(line, step)]

    daily = {name: _daily(rows, start) for name, rows in recorded.items()}
    bench_daily = _daily(bench, start)
    every_day = sorted({day for d in [*daily.values(), bench_daily] for day in d})
    days = every_day[-SERIES_DAYS_MAX:]
    left_out = len(every_day) - len(days)

    def by_day(pnl: Dict[str, float]) -> List[Optional[float]]:
        return [pnl.get(day) for day in days]

    out = {
        "t0": _minute_iso(t0),
        "equity": {name: shown(line) for name, line in lines.items()},
        "benchmark": shown(bench_line),
        "benchmark_name": f"{record['benchmark']} buy and hold",
        "starting_balance": start,
        "step_hours": step // _HOUR_MS,
        "points_per_line_max": per_line,
        "days": days,
        "daily_pnl": {name: by_day(d) for name, d in daily.items()},
        "benchmark_daily_pnl": by_day(bench_daily),
        "note": (
            "Each equity point is [hours after t0, equity] (t0 in UTC): measured "
            "equity recorded each hour, before AI cost, at the hour's close (the "
            f"current hour: its latest value). All lines share about "
            f"{SERIES_POINT_BUDGET} points, so a line longer than "
            "points_per_line_max keeps one point per window of step_hours (that "
            "window's close). daily_pnl is each line's change per UTC day, in the "
            "order of days (null: nothing recorded for it that day); "
            + (f"only the last {SERIES_DAYS_MAX} days are listed ({left_out} "
               "earlier left out), so they add up to the change over those days, "
               "not the total." if left_out else "the days add up to the total.")),
    }
    if left_out:
        out["days_left_out"] = left_out
    return out


def trades(arena: str, agent: Optional[str] = None, limit: int = 50) -> dict:
    """Every agent's positions, newest first, with the reasoning in its note."""
    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.")
    agents = store.list_agents(record["id"])
    if agent:
        agents = [a for a in agents if a["name"] == agent.lower()]
        if not agents:
            return make_error(ErrorCode.RECORD_NOT_FOUND,
                              f"No agent {agent!r} in arena {record['name']!r}.")
    out = []
    for a in agents:
        for p in _all_positions(a["space"]):
            out.append({
                "agent": a["name"],
                "position_id": p["id"],
                "symbol": p["symbol"],
                "side": p["side"],
                "market": p["market"],
                "leverage": p["leverage"],
                "notional": round(p["notional"], 2),
                "entry_price": p["entry_price"],
                "stop_loss": p["stop_loss"],
                "take_profit": p["take_profit"],
                "status": p["status"],
                "exit_price": p.get("exit_price"),
                "close_reason": p.get("close_reason"),
                "realised_pnl": (round(p["realised_pnl"], 2)
                                 if p.get("realised_pnl") is not None else None),
                "opened_at": p["opened_at"],
                "opened_ms": p["opened_ms"],
                "closed_at": p.get("closed_at"),
                "reasoning": p.get("note"),
                **{k: p[k] for k in ("initial_stop", "close_note")
                   if p.get(k) is not None},
            })
    out.sort(key=lambda t: t["opened_ms"], reverse=True)
    limit = max(1, min(int(limit or 50), 500))
    return {"arena": record["name"], "trades": out[:limit],
            "count": len(out), "shown": min(len(out), limit)}


def my_standing() -> dict:
    """For an agent: its arena's rules, its numbers and its rank."""
    from tradingview_mcp.core.arena import rules

    agent, arena = rules.current()
    if agent is None:
        return make_error(
            ErrorCode.NO_DATA,
            "This link is not an arena agent's, so there are no arena rules "
            "here. The owner sees arenas with arena_list.",
        )
    board = standings(arena["name"])
    mine = next((r for r in board.get("leaderboard", [])
                 if r["agent"] == agent["name"]), None)
    end = store.arena_end_ms(arena)
    return {
        "you_are": agent["name"],
        "strategy": agent.get("strategy"),
        "arena": describe_arena(arena),
        "time_left_hours": (round((end - store.now_ms()) / 3_600_000, 1)
                            if end else None),
        "your_standing": mine,
        "agents_in_arena": len(board.get("leaderboard", [])),
        "buy_and_hold_return_pct": board["benchmarks"]["buy_and_hold"]["return_pct"],
        "how_to_win": (
            "Rank is by return after the cost of the model calls that run you "
            "(rule bots cost nothing); the board also shows drawdown and "
            "whether you beat holding BTC since you joined. Every trade needs "
            "a stop and is capped by the rules above; a refused trade says "
            "which rule and what would fit."
        ),
    }


# ── One agent, in detail ──────────────────────────────────────────────────────

def _open_book() -> Dict[str, Any]:
    """Open positions (at live marks where a price can be had) and resting
    orders of the wallet of the space this runs in."""
    from tradingview_mcp.core.services import paper_pricing as px
    from tradingview_mcp.core.services import paper_store

    paper_store.select_wallet(None)
    if not paper_store.db_path(None).exists():
        return {"positions": [], "orders": [], "price_errors": []}
    positions, errors = [], []
    for p in paper_store.list_positions(paper_store.OPEN):
        item = {
            "position_id": p["id"], "symbol": p["symbol"], "side": p["side"],
            "market": p["market"], "notional": round(p["notional"], 2),
            "leverage": p["leverage"], "entry_price": p["entry_price"],
            "stop_loss": p["stop_loss"], "take_profit": p["take_profit"],
            "opened_at": p["opened_at"], "reasoning": p.get("note"),
            **({"initial_stop": p["initial_stop"]} if p.get("initial_stop") is not None else {}),
        }
        try:
            mark, _ = px.mark_price(p["symbol"], p["market"])
            item["mark"] = mark
            item["unrealised_pnl"] = round(px.position_pnl(
                p["side"], p["entry_price"], mark, p["quantity"]), 2)
        except Exception as exc:  # noqa: BLE001 - shown, not raised
            errors.append(f"{p['symbol']}: no live price ({type(exc).__name__})")
        positions.append(item)
    orders = [{"order_id": o["id"], "symbol": o["symbol"], "side": o["side"],
               "notional": round(o["notional"], 2), "limit_price": o["limit_price"],
               "stop_loss": o["stop_loss"], "take_profit": o["take_profit"],
               "placed_at": o["placed_at"], "reasoning": o.get("note")}
              for o in paper_store.list_orders(paper_store.PENDING)]
    return {"positions": positions, "orders": orders, "price_errors": errors}


def _journal_summary(agent: Dict[str, Any]) -> Dict[str, Any]:
    """The agent's latest plan, its latest thesis per coin and its last
    lessons, read in its own space."""
    from tradingview_mcp.core.arena import journal

    try:
        notes = in_space(agent["space"], journal.read, 200).get("notes", [])
    except Exception:  # noqa: BLE001 - a journal must never break the answer
        return {"notes": 0, "plan": None, "theses": [], "lessons": []}
    plan, theses, lessons = None, {}, []
    for n in notes:  # oldest first, so later notes win
        brief = {"at": n.get("at"), "symbol": n.get("symbol"),
                 "text": str(n.get("text") or "")[:600]}
        if n.get("kind") == "plan":
            plan = brief
        elif n.get("kind") == "thesis":
            theses[n.get("symbol") or "general"] = brief
        elif n.get("kind") == "lesson":
            lessons.append(brief)
    return {"notes": len(notes), "plan": plan,
            "theses": sorted(theses.values(), key=lambda t: t["at"] or "",
                             reverse=True)[:5],
            "lessons": lessons[-3:][::-1]}


def agent_detail(arena: str, agent: str) -> dict:
    """One agent for the owner: what it is doing, its last runs and their
    errors, its open positions, what it wrote in its journal, its numbers."""
    refused = _owner_only("look inside an arena agent")
    if refused:
        return refused
    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    found = store.agent_by_name(record["id"], (agent or "").strip().lower())
    if not found:
        names = ", ".join(a["name"] for a in store.list_agents(record["id"])) or "none yet"
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"No agent {agent!r} in arena {record['name']!r}. "
                          f"Agents: {names}.", retryable=False)
    board = standings(record["name"])
    row = next((r for r in board.get("leaderboard", [])
                if r["agent"] == found["name"]), {})
    runs = [{
        "started_at": store.iso(r["started_ms"]),
        "seconds": (round((r["finished_ms"] - r["started_ms"]) / 1000)
                    if r.get("finished_ms") else None),
        "model": r.get("model"),
        "tool_calls": r.get("tool_calls"),
        "tokens": (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0),
        "cost_usd": r.get("cost_usd"),
        "summary": (r.get("summary") or None) and str(r["summary"])[:600],
        "error": r.get("error"),
    } for r in store.list_runs(found["id"], 10)]
    book = in_space(found["space"], _open_book)
    return {
        "arena": record["name"],
        "agent": describe_agent(found),
        "status": row.get("status"),
        "standing": row,
        "runs_total": row.get("runs", len(runs)),
        "recent_runs": runs,
        "failed_runs_shown": sum(1 for r in runs if r["error"]),
        "open_positions": book["positions"],
        "resting_orders": book["orders"],
        "price_errors": book["price_errors"],
        "recent_trades": trades(record["name"], found["name"], 10).get("trades", []),
        "journal": _journal_summary(found),
        "heartbeats": board.get("heartbeats"),
        "as_of": store.iso(store.now_ms()),
        "display_hint": (
            "If the person is looking at this, draw one card: the status line, "
            "the recent runs as a timeline with errors in red, the latest plan "
            "and theses, and the open positions. Show price_errors if any."
        ),
    }


# ── One run, step by step ─────────────────────────────────────────────────────

_PREVIEW_CHARS = 160
_SUMMARY_CHARS = 600


def _clip(text: Any, limit: int) -> Optional[str]:
    """One line, at most ``limit`` characters; None stays None."""
    if text is None:
        return None
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[:limit - 3] + "..."


def _step_view(n: int, step: Dict[str, Any], full: bool) -> Dict[str, Any]:
    """One recorded step: a model call or a tool call. Compact clips the
    texts to a line; full gives everything kept (texts up to 500
    characters, the tool input as sent)."""
    out: Dict[str, Any] = {"step": n, "kind": step.get("kind"), "at": store.iso(step.get("at_ms"))}
    if step.get("kind") == "model":
        out.update({
            "stop_reason": step.get("stop_reason"),
            "model": step.get("model"),  # the model that answered
            "input_tokens": step.get("input_tokens"),
            "output_tokens": step.get("output_tokens"),
            "cost_usd": step.get("cost_usd"),
            "text": step.get("text") if full else _clip(step.get("text"), _PREVIEW_CHARS),
        })
        if full:
            out.update({k: step.get(k) for k in ("cache_read_tokens", "cache_write_tokens",
                                                 "request_id")})
        return out
    raw = step.get("tool_input")
    if full:
        try:
            shown: Any = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            shown = raw
    else:
        shown = _clip(raw, _PREVIEW_CHARS)
    out.update({
        "name": step.get("name"),
        "input": shown,
        "is_error": bool(step.get("is_error")),
        "seconds": step.get("seconds"),
        "result": step.get("result") if full else _clip(step.get("result"), _PREVIEW_CHARS),
    })
    return out


def run_detail(arena: str, agent: str, run: Any = "latest", full: bool = False) -> dict:
    """One run of one agent, step by step, for the owner: each model call
    (stop reason, the model that answered, tokens, cost) and each tool call
    (name, input, error or not, seconds, the start of its result), with the
    run's totals, summary and error."""
    refused = _owner_only("read an arena agent's runs")
    if refused:
        return refused
    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    found = store.agent_by_name(record["id"], (agent or "").strip().lower())
    if not found:
        names = ", ".join(a["name"] for a in store.list_agents(record["id"])) or "none yet"
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"No agent {agent!r} in arena {record['name']!r}. "
                          f"Agents: {names}.", retryable=False)
    recent = [{"run_id": r["id"], "started_at": store.iso(r["started_ms"]),
               **({"skipped": r["skipped"]} if r.get("skipped") else {}),
               "failed": bool(r.get("error"))}
              for r in store.list_runs(found["id"], 10)]
    wanted = "latest" if run is None else str(run).strip().lower().lstrip("#")
    if wanted in ("", "latest", "last"):
        chosen = store.last_run(found["id"])
        if chosen is None:
            return make_error(ErrorCode.NO_DATA,
                              f"{found['name']} has not run yet, so there is no run to "
                              "show.", retryable=False, recent_runs=recent)
    else:
        try:
            run_id = int(wanted)
        except ValueError:
            return make_error(ErrorCode.INVALID_PARAMETER,
                              "run is 'latest' or a run id (see recent_runs).",
                              retryable=False, recent_runs=recent)
        chosen = store.get_run(run_id)
        if not chosen or chosen["agent_id"] != found["id"]:
            return make_error(ErrorCode.RECORD_NOT_FOUND,
                              f"No run {run_id} for {found['name']}.",
                              retryable=False, recent_runs=recent)
    steps = store.run_steps(chosen["id"])
    started, finished = chosen.get("started_ms"), chosen.get("finished_ms")
    summary = chosen.get("summary")
    detail: Dict[str, Any] = {
        "run_id": chosen["id"],
        "started_at": store.iso(started),
        "finished_at": store.iso(finished),
        "seconds": round((finished - started) / 1000) if finished and started else None,
        "model": chosen.get("model"),
        "answered_by": [m for m in (chosen.get("answered_by") or "").split(",") if m] or None,
        "model_calls": sum(1 for s in steps if s.get("kind") == "model"),
        "tool_calls": chosen.get("tool_calls"),
        "tool_errors": sum(1 for s in steps if s.get("kind") == "tool" and s.get("is_error")),
        "input_tokens": chosen.get("input_tokens"),
        "output_tokens": chosen.get("output_tokens"),
        "cache_read_tokens": chosen.get("cache_read_tokens"),
        "cache_write_tokens": chosen.get("cache_write_tokens"),
        "cost_usd": chosen.get("cost_usd"),
        "summary": summary if full else _clip(summary, _SUMMARY_CHARS),
        "error": chosen.get("error"),
    }
    if chosen.get("skipped"):
        detail["skipped"] = chosen["skipped"]
        detail["skip_count"] = chosen.get("skip_count")
    out: Dict[str, Any] = {
        "arena": record["name"],
        "agent": found["name"],
        "run": detail,
        "steps": [_step_view(n, s, full) for n, s in enumerate(steps, 1)],
        "detail": "full" if full else "compact",
        "recent_runs": recent,
        "cost_note": "cost_usd is estimated from token counts at list prices.",
        "as_of": store.iso(store.now_ms()),
        "display_hint": (
            "If the person is looking at this, draw the run as a timeline: each "
            "model call with its stop reason and cost, each tool call with its "
            "name, seconds and a red mark if it failed, then the summary and any "
            "error."
        ),
    }
    if chosen.get("skipped"):
        out["note"] = f"This turn was skipped ({chosen['skipped']}): no model was called."
    elif not finished:
        out["note"] = "This run has not finished: it is still going or was cut off."
    elif not steps:
        out["note"] = ("No steps recorded for this run: steps are kept 90 days, and "
                       "runs from before step recording have none.")
    if not full:
        out["full_note"] = "Pass full=true for the whole texts kept and the tool inputs as sent."
    return out


# ── Running an agent from the owner's own Claude plan ─────────────────────────

def _space_key(space: str) -> Optional[str]:
    """The link key that opens ``space``, or None if its link was closed."""
    for key, entry in spaces.read_registry()["spaces"].items():
        if isinstance(entry, dict) and entry.get("name") == space:
            return key
    return None


def agent_recipe(arena: str, agent: str) -> dict:
    """How to run one Claude agent today from the owner's own Claude plan,
    through the agent's link, without the server's API key: the connector
    to add, the prompt to paste, a schedule, and what differs from the
    runner. Owner only: the answer carries the agent's secret link."""
    refused = _owner_only("get an arena agent's link")
    if refused:
        return refused
    from tradingview_mcp.core.arena import rulebots, runner

    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    found = store.agent_by_name(record["id"], (agent or "").strip().lower())
    if not found:
        names = ", ".join(a["name"] for a in store.list_agents(record["id"])) or "none yet"
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"No agent {agent!r} in arena {record['name']!r}. "
                          f"Agents: {names}.", retryable=False)
    if rulebots.is_rule(found.get("model")):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"{found['name']} is a rule bot: the server runs it by "
                          "itself, for free, with no Claude involved.", retryable=False)
    if found.get("retired_ms"):
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"{found['name']} is retired: it opens nothing new.",
                          retryable=False)
    state = store.arena_state(record)
    if state == "finished":
        return make_error(ErrorCode.INVALID_PARAMETER,
                          f"Arena {record['name']!r} is over.", retryable=False)
    key = _space_key(found["space"])
    if key is None:
        return make_error(ErrorCode.RECORD_NOT_FOUND,
                          f"{found['name']}'s link was closed, so nothing can drive "
                          "it from outside.", retryable=False)
    suffix = spaces.link_suffix(key)
    base = public_url()
    connector_name = f"trader-{found['name']}"
    every = int(found.get("every_minutes") or 60)
    on, why = runner.enabled()
    arena_view = describe_arena(record)
    if base:
        add_step = (f"In Claude, add a custom connector named {connector_name!r} with "
                    "connector.url as its address.")
    else:
        add_step = (f"In Claude, add a custom connector named {connector_name!r} whose "
                    "address is the server's base address (the part before /mcp) "
                    "followed by connector.link_suffix. Setting "
                    "TRADINGVIEW_MCP_PUBLIC_URL on the server gives the full address here.")
    cron = runner.cron_utc(every)
    out: Dict[str, Any] = {
        "arena": record["name"],
        "agent": found["name"],
        "state": state,
        "starts_at": arena_view["starts_at"],
        "ends_at": arena_view["ends_at"],
        "connector": {"name": connector_name, **({"url": base + suffix} if base else {}),
                      "link_suffix": suffix},
        "schedule": {"every_minutes": every, "cadence": runner._cadence(every),
                     **({"cron_utc": cron} if cron else {})},
        "task_prompt": runner.own_plan_prompt(record, found, connector_name),
        "steps": [
            add_step,
            "Make a scheduled task in Claude (or start a chat by hand) with only "
            "that connector turned on, and paste task_prompt as its instructions.",
            "Schedule it " + runner._cadence(every)
            + (f" (cron {cron}, in UTC)" if cron else "")
            + (", from the start" if state == "upcoming" else "")
            + (" until the arena ends." if arena_view["ends_at"] else " while the arena runs."),
            "Watch it on the dashboard or with arena_standings: it is ranked once it trades.",
        ],
        "caveats": [
            "It runs on your Claude plan and its usage limits, not the server's API key, "
            "and on whatever model your Claude chat uses, not this agent's model setting "
            f"({found.get('model') or _DEFAULT_MODEL}).",
            "No AI cost is recorded for these runs: its ai_cost_usd stays 0, so its return "
            "after AI cost is not like for like with agents the runner pays for.",
            "These runs are not in the runs table, so arena_run_detail and arena_agent show "
            "no runs for it. Its trades, equity and journal are recorded as usual.",
            "The link is a secret: whoever has it trades for this agent.",
            "Through the link Claude sees every tool of this server, not only the list in "
            "the prompt. The arena's rules still hold: the wallet enforces them.",
            "One connector per agent: each link opens one wallet.",
            ("The server's runner is on, so it also runs this agent on its schedule: two "
             "drivers on one wallet. Run it from one place only."
             if on else
             "The server's runner is off now. If it is switched on, it will also run this "
             "agent on its schedule; then stop the scheduled task, so only one drives "
             "the wallet."),
        ],
        "runner": {"on": on, "reason": None if on else why},
        "as_of": store.iso(store.now_ms()),
    }
    if state == "upcoming":
        out["note"] = (f"Trading opens at {arena_view['starts_at']}; a run before then "
                       "can read but not trade.")
    return out

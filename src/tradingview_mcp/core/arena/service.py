"""
Arena operations: create a competition, enter agents, read the standings.

Creating and changing arenas is the owner's alone: a friend's space or an
agent's own space gets a refusal, because an agent able to change its arena
could change its rules or its rivals' balances.
"""
from __future__ import annotations

import contextvars
from typing import Any, Dict, List, Optional

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import stats, store
from tradingview_mcp.core.errors import ErrorCode, make_error

_DEFAULT_MODEL = "claude-opus-5-6"
_ALLOWED_RULES = set(store.DEFAULT_RULES)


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


# ── Create ────────────────────────────────────────────────────────────────────

def create_arena(name: str, starting_balance: float = 10_000.0,
                 days: Optional[float] = 7.0, starts_in_minutes: float = 0.0,
                 fee_pct: float = 0.05, max_leverage: float = 5.0,
                 title: Optional[str] = None,
                 rules: Optional[Dict[str, Any]] = None) -> dict:
    refused = _owner_only("create an arena")
    if refused:
        return refused
    name = (name or "").strip().lower()
    if not store.NAME_RE.match(name):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            "An arena name is 1-15 characters: lowercase letters, digits and "
            "hyphens, starting with a letter or digit, e.g. 'dec-war'.",
            name=name,
        )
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
                          "starting_balance, days, fee_pct, max_leverage and "
                          "starts_in_minutes must be numbers")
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
    for key, value in (rules or {}).items():
        if key not in _ALLOWED_RULES:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"Unknown rule {key!r}. Rules: {', '.join(sorted(_ALLOWED_RULES))}",
            )
        merged[key] = bool(value) if key == "require_stop" else float(value)

    starts_ms = store.now_ms() + int(starts_in_minutes * 60_000)
    ends_ms = None if days is None else starts_ms + int(days * 86_400_000)
    arena = store.add_arena(name, title, starts_ms, ends_ms, starting_balance,
                            fee_pct, max_leverage, merged)
    return {
        "created": describe_arena(arena),
        **dashboard_link(),
        "next": "Add agents with arena_add_agent; each gets its own wallet "
                "and private link.",
    }


def dashboard_link() -> Dict[str, str]:
    return {
        "dashboard_path": f"/arena/{store.dashboard_key()}",
        "dashboard_note": (
            "Open the server's base address (the part before /mcp) followed "
            "by this path in a browser to watch every arena live. The key in "
            "it is a secret: whoever has it can see the arenas (not trade)."
        ),
    }


def add_agent(arena: str, name: str, strategy: Optional[str] = None,
              model: Optional[str] = None, every_minutes: Optional[int] = None,
              template: Optional[str] = None) -> dict:
    """Enter an agent: a private space with one wallet at the arena's balance.

    ``template`` fills in the strategy (and the interval, unless given) from
    a ready-made one; a strategy given as well is added to it.
    """
    refused = _owner_only("add agents")
    if refused:
        return refused
    if template:
        from tradingview_mcp.core.arena import templates

        chosen = templates.get(template)
        if not chosen:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"No template {template!r}. Templates: "
                + ", ".join(templates.TEMPLATES) + ".")
        extra = (strategy or "").strip()
        strategy = str(chosen["strategy"]) + (f"\n\nAlso: {extra}" if extra else "")
        if every_minutes is None:
            every_minutes = int(chosen["every_minutes"])
    from tradingview_mcp.core.arena import rulebots

    if rulebots.is_rule(model):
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
    try:
        every_minutes = int(every_minutes)
    except (TypeError, ValueError):
        every_minutes = 60
    every_minutes = max(5, min(every_minutes, 1440))

    from tradingview_mcp.core.arena import pricing

    model = (model or _DEFAULT_MODEL).strip()
    unknown_model = not rulebots.is_rule(model) and not pricing.is_known(model)
    space = space_name(record["name"], name)
    key = spaces.add(space)
    agent = store.add_agent(record["id"], name, space, model,
                            strategy.strip(), every_minutes)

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

    return {
        "agent": describe_agent(agent),
        "link_suffix": spaces.link_suffix(key),
        "link_note": (
            "This link opens ONLY this agent's wallet. Append it to the "
            "server's base address (in place of /mcp) to connect a Claude to "
            "it. Treat it as a secret: whoever has it trades for this agent."
        ),
        **({"model_warning": (
            f"{model!r} is not in the price table: if it is not a real model "
            "the runs will fail, and its cost is counted at the highest list "
            "price so the daily budget still holds.")} if unknown_model else {}),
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
        lines.append(f"{r['rank']}. {r['agent']} {r['return_pct']:+.2f}%{after} · "
                     f"{r['trades']} trades · max drawdown {r['max_drawdown_pct']:.1f}%")
    if hold is not None:
        lines.append(f"BTC buy & hold {hold:+.2f}%")
        net = [r for r in rows if r.get("return_after_ai_cost_pct", r["return_pct"]) > hold]
        lines.append(f"{len(net)} of {len(rows)} beat holding BTC after AI cost."
                     if net else "Nobody beat holding BTC after AI cost.")
    edge = (rows[0].get("edge") or {}).get("read")
    if edge:
        lines.append(f"Winner: {edge}.")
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


# ── Read ──────────────────────────────────────────────────────────────────────

def describe_arena(arena: Dict[str, Any]) -> Dict[str, Any]:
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
        "rules": {**store.DEFAULT_RULES, **(arena.get("rules") or {})},
        "benchmark": f"{arena['benchmark']} buy and hold",
    }


def describe_agent(agent: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": agent["name"],
        "model": agent.get("model"),
        "strategy": agent.get("strategy"),
        "runs_every_minutes": agent.get("every_minutes"),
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
                   "append your own instructions to it."}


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
                               "budget": runner.budget()}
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
                 competitors: int, trades: Optional[int] = None) -> Dict[str, Any]:
    """The bootstrap is the slow part of the standings; its inputs change only
    when a new hour is recorded (or the current one is rewritten)."""
    key = (arena_id, agent_id, competitors, trades, len(series), len(bench),
           series[-1]["equity"] if series else None,
           bench[-1]["equity"] if bench else None)
    hit = _EDGE_CACHE.get(key)
    if hit is None:
        if len(_EDGE_CACHE) > 500:
            _EDGE_CACHE.clear()
        hit = _EDGE_CACHE[key] = stats.edge(series, bench, competitors=competitors,
                                            trades=trades)
    return hit


def standings(arena: str) -> dict:
    """The leaderboard: every agent ranked by return, with what it cost."""
    record = store.get_arena((arena or "").strip().lower()) if store.db_path().exists() else None
    if not record:
        return make_error(ErrorCode.RECORD_NOT_FOUND, f"No arena {arena!r}.",
                          retryable=False)
    start = float(record["starting_balance"])
    rows = []
    agents = store.list_agents(record["id"])
    bench = store.equity_series(record["id"], 0)
    for agent in agents:
        series = store.equity_series(record["id"], agent["id"])
        values = [float(r["equity"]) for r in series]
        equity = values[-1] if values else start
        closed = _closed_positions(agent["space"])
        trades = stats.trade_stats(closed)
        last = store.last_run(agent["id"])
        spend = store.run_cost(agent["id"])
        pnl = equity - start
        rows.append({
            "agent": agent["name"],
            "model": agent.get("model"),
            "equity": round(equity, 2),
            "return_pct": round(stats.total_return_pct(start, equity) or 0.0, 2),
            "max_drawdown_pct": round(stats.max_drawdown_pct([start, *values]), 2),
            "sharpe": (round(s, 2) if (s := stats.sharpe(values)) is not None else None),
            "open_positions": series[-1]["open_count"] if series else 0,
            **{k: trades[k] for k in ("trades", "win_rate_pct", "profit_factor",
                                      "fees_paid", "best", "worst")},
            "last_run_at": store.iso(last["started_ms"]) if last else None,
            "runs": spend["runs"],
            "ai_cost_usd": round(spend["cost_usd"], 2),
            # What the strategy made after paying for the model that ran it.
            "pnl_after_ai_cost": round(pnl - spend["cost_usd"], 2),
            "return_after_ai_cost_pct": round((pnl - spend["cost_usd"]) / start * 100, 2),
            "retired": bool(agent.get("retired_ms")),
            "edge": _edge_cached(record["id"], agent["id"], series, bench, len(agents),
                                 trades["trades"]),
        })
    rows.sort(key=lambda r: (-r["return_pct"], r["max_drawdown_pct"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank

    bench_equity = float(bench[-1]["equity"]) if bench else start
    bench_return = stats.total_return_pct(start, bench_equity) or 0.0
    for row in rows:
        row["vs_buy_and_hold_pct"] = round(row["return_pct"] - bench_return, 2)

    hours = len(bench) or max((len(store.equity_series(record["id"], a["id"]))
                               for a in store.list_agents(record["id"])), default=0)
    total_trades = sum(r["trades"] for r in rows)
    return {
        "arena": describe_arena(record),
        "leaderboard": rows,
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
            "table with the buy-and-hold and do-nothing rows included, and "
            "say plainly whether anyone beats simply holding BTC."
        ),
    }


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
            "Rank is by return; the board also shows drawdown and whether you "
            "beat holding BTC. Every trade needs a stop and is capped by the "
            "rules above; a refused trade says which rule and what would fit."
        ),
    }

"""
Arena rules — the risk guards an agent cannot argue with.

The paper wallet calls in here before it opens a position, places an order,
resets a wallet or picks a wallet by name. Outside an arena agent's space
every check returns None and nothing changes, so the owner's and friends'
wallets behave exactly as before.

Inside one, the arena's rules apply:

  * trading only while the arena runs, and only in the agent's one wallet;
  * no reset, so a loss cannot be wiped and the start replayed;
  * a stop on every position and order (``require_stop``);
  * the loss at that stop within ``max_risk_pct`` of equity;
  * the position's value within ``max_position_pct`` of equity;
  * leverage within the arena's maximum;
  * at most ``max_open`` positions plus resting orders;
  * no new trade once the day's loss passes ``max_daily_loss_pct``;
  * no new trade once equity is ``max_total_drawdown_pct`` below the
    starting balance (arenas created before this rule have it off);
  * no new trade while an open position cannot be priced, because every
    limit above is a share of an equity that is then unknown.

Each refusal says which rule, the numbers, and what would be allowed, so an
agent can correct the trade rather than guess.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from tradingview_mcp.core import spaces
from tradingview_mcp.core.arena import store
from tradingview_mcp.core.errors import ErrorCode, make_error


def current() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(agent, arena)`` for the space this call runs in, or ``(None, None)``."""
    try:
        agent = store.agent_by_space(spaces.CURRENT.get())
    except Exception:  # noqa: BLE001 - an unreadable arena must not stop trading
        return None, None
    if agent is None:
        return None, None
    return agent, store.get_arena(agent["arena_id"])


def _refuse(rule: str, message: str, **extra: Any) -> dict:
    return make_error(ErrorCode.ARENA_RULE, message, rule=rule,
                      retryable=False, **extra)


def check_wallet(name: Optional[str]) -> Optional[dict]:
    """An arena agent has one wallet, the default one."""
    agent, _ = current()
    if agent is None:
        return None
    if name is None or str(name).strip().lower() in ("", "main"):
        return None
    return _refuse(
        "one_wallet",
        "In an arena each agent trades one wallet, the default one. Leave "
        "out the wallet name.",
        wallet=name,
    )


def check_reset() -> Optional[dict]:
    agent, arena = current()
    if agent is None:
        return None
    return _refuse(
        "no_reset",
        f"Agents in arena {arena['name']!r} cannot reset their wallet: the "
        "starting balance is set by the arena and a loss stays on the record.",
    )


def wallet_equity_detail() -> Optional[Dict[str, Any]]:
    """The current wallet's equity at live marks, and whether it is complete.

    ``{"equity", "unpriced", "complete"}``. A position whose price cannot be
    read is counted at its margin, which keeps the number continuous but is
    a placeholder: ``unpriced`` lists those positions so a reader can flag
    the figure (or an equity row) instead of trusting it. None if there is
    no wallet.
    """
    from tradingview_mcp.core.services import paper_store as wallet_store

    wallet = wallet_store.get_wallet()
    if not wallet:
        return None
    equity = wallet["cash"]
    unpriced = []
    for position, mark, error in _marked_positions():
        equity += position["margin"]
        if mark is None:
            unpriced.append({"position_id": position["id"],
                             "symbol": position["symbol"], "error": error})
            continue  # unmarked: counted at its margin
        equity += _pnl_at(position, mark)
    for order in wallet_store.list_orders(wallet_store.PENDING):
        equity += order["margin_held"]
    return {"equity": equity, "unpriced": unpriced, "complete": not unpriced}


def _marked_positions():
    """``(position, mark or None, error or None)`` for each open position."""
    from tradingview_mcp.core.services import paper_pricing as px
    from tradingview_mcp.core.services import paper_store as wallet_store

    out = []
    for position in wallet_store.list_positions(wallet_store.OPEN):
        try:
            mark, _ = px.mark_price(position["symbol"], position["market"])
            out.append((position, mark, None))
        except Exception as exc:  # noqa: BLE001
            out.append((position, None, str(exc)[:80]))
    return out


def _pnl_at(position: Dict[str, Any], mark: float) -> float:
    from tradingview_mcp.core.services import paper_pricing as px

    return px.position_pnl(position["side"], position["entry_price"], mark,
                           position["quantity"])


def unpriced_positions() -> list:
    """Open positions of this call's wallet that cannot be priced right now."""
    return [{"position_id": p["id"], "symbol": p["symbol"], "error": error}
            for p, mark, error in _marked_positions() if mark is None]


def wallet_equity() -> Optional[float]:
    """The current wallet's equity at live marks, or None if unreadable.

    Positions that cannot be priced count at their margin; use
    ``wallet_equity_detail`` to know whether that happened.
    """
    detail = wallet_equity_detail()
    return None if detail is None else detail["equity"]


def day_start_equity(agent: Dict[str, Any], arena: Dict[str, Any]) -> float:
    """Equity when today (UTC) began: the last value recorded before midnight.

    An hour's row is rewritten on every tick during that hour, so today's
    first row is not the open: it follows the price. The 23:00 row, last
    written just before midnight, is. With no row before today (the arena
    started today), the starting balance is the day's open."""
    now = store.now_ms()
    day_start = now - now % 86_400_000
    before = None
    for row in store.equity_series(arena["id"], agent["id"]):
        if row["hour_ms"] >= day_start:
            break
        before = row
    if before is not None:
        return float(before["equity"])
    return float(arena["starting_balance"])


def check_open(symbol: str, side: str, notional: float, market: str,
               leverage: float, stop_loss: Optional[float],
               entry_price: Optional[float], kind: str = "position") -> Optional[dict]:
    """Refuse a new position or order that breaks the arena's rules."""
    agent, arena = current()
    if agent is None:
        return None
    if arena is None:
        return _refuse("arena_missing", "This agent's arena no longer exists.")
    if agent.get("retired_ms"):
        return _refuse("retired", f"Agent {agent['name']!r} has been retired "
                       "from the arena and cannot open trades.")

    state = store.arena_state(arena)
    if state == "upcoming":
        return _refuse(
            "not_started",
            f"Arena {arena['name']!r} starts at {store.iso(arena['starts_ms'])}; "
            "no trading before then.",
            starts_at=store.iso(arena["starts_ms"]),
        )
    if state == "finished":
        return _refuse(
            "finished",
            f"Arena {arena['name']!r} is over "
            f"({store.iso(store.arena_end_ms(arena))}); the results are final.",
        )

    rules = {**store.DEFAULT_RULES, **(arena.get("rules") or {})}
    what = "order" if kind == "order" else "position"

    if leverage and leverage > arena["max_leverage"]:
        return _refuse(
            "max_leverage",
            f"Leverage {leverage:g}x is over the arena's maximum of "
            f"{arena['max_leverage']:g}x.",
            max_leverage=arena["max_leverage"],
        )

    if rules.get("require_stop") and stop_loss is None:
        return _refuse(
            "require_stop",
            f"Every {what} in arena {arena['name']!r} needs a stop_loss. Decide "
            "where the idea is wrong and put the stop there.",
        )

    from tradingview_mcp.core.services import paper_store as wallet_store

    open_now = (len(wallet_store.list_positions(wallet_store.OPEN))
                + len(wallet_store.list_orders(wallet_store.PENDING)))
    if open_now >= int(rules["max_open"]):
        return _refuse(
            "max_open",
            f"{open_now} positions and orders are already open; the arena "
            f"allows {int(rules['max_open'])}. Close or cancel one first.",
            open_now=open_now, max_open=int(rules["max_open"]),
        )

    equity = wallet_equity()
    if equity is None or equity <= 0:
        return _refuse("no_equity", "The wallet has nothing left to trade with.")
    unpriced = unpriced_positions()
    if unpriced:
        names = ", ".join(f"{u['symbol']} (#{u['position_id']})" for u in unpriced)
        return make_error(
            ErrorCode.ARENA_RULE,
            f"No price for {names}, so this wallet's equity is unknown and "
            "the arena's limits, which are shares of equity, cannot be "
            "checked. Try again once it can be priced.",
            rule="unpriced", unpriced=unpriced, retryable=True,
        )

    # Read from the arena's own rules, not the defaults: an arena created
    # before this rule existed has no such key and keeps trading as agreed.
    floor_pct = (arena.get("rules") or {}).get("max_total_drawdown_pct")
    if floor_pct is not None:
        wallet = wallet_store.get_wallet() or {}
        starting = float(wallet.get("starting_balance")
                         or arena.get("starting_balance") or 0.0)
        floor = starting * (1 - float(floor_pct) / 100)
        if starting > 0 and equity < floor:
            return _refuse(
                "max_total_drawdown",
                f"Equity is {equity:,.2f}, "
                f"{(starting - equity) / starting * 100:.1f}% below the "
                f"starting {starting:,.2f}; the arena stops new trades "
                f"{float(floor_pct):g}% down ({floor:,.2f}). Open positions "
                "keep their stops and can still be closed.",
                equity=round(equity, 2), floor=round(floor, 2),
                max_total_drawdown_pct=float(floor_pct),
            )

    start = day_start_equity(agent, arena)
    if start > 0:
        day_loss_pct = (start - equity) / start * 100
        if day_loss_pct >= float(rules["max_daily_loss_pct"]):
            return _refuse(
                "max_daily_loss",
                f"Down {day_loss_pct:.1f}% today (from {start:,.2f} to "
                f"{equity:,.2f}); the arena stops new trades at "
                f"{float(rules['max_daily_loss_pct']):g}% for the rest of the "
                "UTC day. Existing positions keep their stops.",
                day_loss_pct=round(day_loss_pct, 2),
            )

    max_notional = equity * float(rules["max_position_pct"]) / 100
    if notional > max_notional * 1.0001:
        return _refuse(
            "max_position",
            f"A {notional:,.2f} {what} is "
            f"{notional / equity * 100:.1f}% of equity ({equity:,.2f}); the "
            f"arena allows {float(rules['max_position_pct']):g}%, so at most "
            f"{max_notional:,.2f}.",
            max_notional=round(max_notional, 2),
        )

    if stop_loss is not None and entry_price:
        distance = abs(entry_price - float(stop_loss)) / entry_price
        risk = notional * distance
        max_risk = equity * float(rules["max_risk_pct"]) / 100
        if risk > max_risk * 1.0001:
            allowed = max_risk / distance if distance else 0.0
            return _refuse(
                "max_risk",
                f"With the stop {distance * 100:.2f}% from entry, this {what} "
                f"loses {risk:,.2f} at the stop, "
                f"{risk / equity * 100:.2f}% of equity; the arena allows "
                f"{float(rules['max_risk_pct']):g}% ({max_risk:,.2f}). Either "
                f"size it at most {allowed:,.2f} or move the stop closer.",
                risk_at_stop=round(risk, 2), max_risk=round(max_risk, 2),
                max_notional_for_this_stop=round(allowed, 2),
            )
    return None


def check_modify(position: Dict[str, Any], new_stop: float, price: float) -> Optional[dict]:
    """Refuse moving a stop further away than the arena's risk limit allows.

    Tightening is always fine. Loosening is checked like a new trade, from
    the current price: otherwise a trade opened at 1% risk could have its
    stop moved to nearly zero and carry half the wallet."""
    agent, arena = current()
    if agent is None or arena is None:
        return None
    old = position.get("stop_loss")
    long = position["side"] == "long"
    if old is not None and ((long and new_stop >= old) or (not long and new_stop <= old)):
        return None  # tighter, or the same
    rules = {**store.DEFAULT_RULES, **(arena.get("rules") or {})}
    equity = wallet_equity()
    if not equity or equity <= 0 or not price:
        return None
    quantity = float(position["quantity"])
    risk = quantity * abs(price - new_stop)
    max_risk = equity * float(rules["max_risk_pct"]) / 100
    if risk > max_risk * 1.0001:
        furthest = price - max_risk / quantity if long else price + max_risk / quantity
        return _refuse(
            "max_risk",
            f"A stop at {new_stop:g} would put {risk:,.2f} "
            f"({risk / equity * 100:.1f}% of equity) at risk from the current "
            f"price {price:g}; the arena allows {float(rules['max_risk_pct']):g}%. "
            f"The furthest stop that fits is {furthest:g}.",
            furthest_stop=round(furthest, 8),
        )
    return None

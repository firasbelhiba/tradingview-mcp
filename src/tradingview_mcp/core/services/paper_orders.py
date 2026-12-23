"""
Paper Orders — resting limit orders for the simulated wallet.

The wallet could only ever fill at the current market price, which is the
one thing a swing trader does not do. "Sell at resistance, buy at support"
means leaving an order at a level and walking away; without that, the only
way to enter at 72,461 was to sit and watch for it.

Nothing here watches anything. The wallet already settles retroactively —
every check pulls the bars since you last looked and asks whether a stop or
target was reached — and a resting order is the same question asked about an
entry price. So an order placed on Monday and checked on Friday fills at the
bar that reached it, with its stop and target settling from that bar onward.

Three rules shape it, and each one is a way this could have taught something
false:

  * **Margin is held from the moment the order is placed**, the way an
    exchange holds it. Without that, two orders resting on the same cash
    would both fill, and a wallet could carry more risk than it has money.
  * **A fill at a touched level is a BEST CASE.** The stop logic treats a
    touch as a fill, which is pessimistic and right. The same rule on an
    entry is optimistic: in a real book you sit behind everyone already
    resting at that price, and a level merely tagged often fills nobody.
  * **An order that would fill immediately is refused.** A buy resting above
    the market is a market order with extra steps, and letting it through
    would quietly turn "wait for support" into "buy now".
"""
from __future__ import annotations
from tradingview_mcp.core.utils.rounding import keep_digits as round  # noqa: A001 - a small price must keep its digits

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core import limits
from tradingview_mcp.core.errors import ErrorCode, make_error
from tradingview_mcp.core.services import display_hints
from tradingview_mcp.core.services import paper_pricing as px
from tradingview_mcp.core.services import paper_store as store

_FILL_NOTICE = (
    "A resting order is filled when a bar's range reaches the level, at the "
    "level exactly. That is a BEST CASE: in a real book you queue behind the "
    "orders already there, and a price merely tagged often fills nobody. "
    "Treat simulated entry quality the way you treat simulated exits."
)

_MAX_GOOD_FOR_HOURS = 24 * 90
# An order expires on the bars' clock, once bars reach its expiry. If they
# never do (a delisted coin, a stuck feed, bars that fail to load at all),
# the wall clock decides this long after the expiry. The same wait lets an
# order whose bars have not been read for this long be cancelled without
# the check. Either way a dead feed cannot hold an order's margin forever.
_EXPIRY_GRACE_MS = 24 * 3_600_000


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _order_row(order: Dict[str, Any], mark: Optional[float] = None) -> dict:
    """One order as the caller sees it, with the distance left to run."""
    row = {
        "order_id": order["id"],
        "symbol": order["symbol"],
        "market": order["market"],
        "side": order["side"],
        "limit_price": order["limit_price"],
        "notional": round(order["notional"], 2),
        "leverage": order["leverage"],
        "margin_held": round(order["margin_held"], 2),
        "stop_loss": order["stop_loss"],
        "take_profit": order["take_profit"],
        "status": order["status"],
        "placed_at": order["placed_at"],
        "expires_at": None if order["expires_ms"] is None
        else _iso(order["expires_ms"]),
        "note": order["note"],
    }
    if mark is not None:
        row["current_price"] = mark
        away = (mark - order["limit_price"]) / mark * 100.0
        row["distance_pct"] = round(abs(away), 2)
    if order["status"] != store.PENDING:
        row["resolution"] = order["resolution"]
        row["resolved_at"] = order["resolved_at"]
        row["position_id"] = order["position_id"]
    return row


# ── Placing ───────────────────────────────────────────────────────────────────

def place_order(symbol: str, side: str, notional: float, limit_price: float,
                market: str = "futures", leverage: float = 1.0,
                stop_loss: Optional[float] = None,
                take_profit: Optional[float] = None,
                good_for_hours: Optional[float] = None,
                note: Optional[str] = None,
                wallet: Optional[str] = None) -> dict:
    """Leave an order resting at a level until a later check reaches it."""
    from tradingview_mcp.core.services.paper_trading_service import (
        _use_wallet, wallet_lock,
    )

    error = _use_wallet(wallet)
    if error:
        return error
    with wallet_lock():
        return _place_order(symbol, side, notional, limit_price, market,
                            leverage, stop_loss, take_profit, good_for_hours,
                            note)


def _place_order(symbol: str, side: str, notional: float, limit_price: float,
                 market: str, leverage: float, stop_loss: Optional[float],
                 take_profit: Optional[float], good_for_hours: Optional[float],
                 note: Optional[str]) -> dict:
    from tradingview_mcp.core.services.paper_trading_service import (
        _SIMULATION_NOTICE, _wallet_or_error, settle,
    )

    wallet, error = _wallet_or_error("placing an order")
    if error:
        return error

    side = (side or "").strip().lower()
    market = (market or "").strip().lower()
    if side not in (px.LONG, px.SHORT):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"side must be 'long' or 'short', got {side!r}",
        )
    if market not in (store.SPOT, store.FUTURES):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"market must be 'spot' or 'futures', got {market!r}",
        )
    if market == store.SPOT:
        if side == px.SHORT:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                "Spot cannot be shorted. Use market='futures' to go short.",
            )
        if float(leverage) != 1.0:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                "Spot is unlevered; leverage must be 1.",
            )
    try:
        notional = float(notional)
        leverage = float(leverage)
        limit_price = float(limit_price)
    except (TypeError, ValueError):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            "notional, leverage and limit_price must be numbers",
        )
    if notional <= 0:
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"notional must be positive, got {notional}"
        )
    if limit_price <= 0:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"limit_price must be positive, got {limit_price}",
        )
    if leverage < 1 or leverage > wallet["max_leverage"]:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"leverage must be 1-{wallet['max_leverage']} for this wallet",
            wallet_max_leverage=wallet["max_leverage"],
        )
    if good_for_hours is not None:
        try:
            good_for_hours = float(good_for_hours)
        except (TypeError, ValueError):
            return make_error(
                ErrorCode.INVALID_PARAMETER, "good_for_hours must be a number"
            )
        if not 0 < good_for_hours <= _MAX_GOOD_FOR_HOURS:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"good_for_hours must be 0-{_MAX_GOOD_FOR_HOURS}, "
                f"got {good_for_hours}",
            )

    settle(wallet)
    wallet = store.get_wallet()

    try:
        mark, source = px.mark_price(symbol, market)
    except px.PriceUnavailable as exc:
        return make_error(ErrorCode.SYMBOL_NOT_FOUND, str(exc), symbol=symbol)
    except Exception as exc:  # noqa: BLE001
        return make_error(
            ErrorCode.UPSTREAM_ERROR, f"Price fetch failed: {str(exc)[:100]}",
            retryable=True,
        )

    # An order that is already through the market is not a resting order.
    # Letting it stand would turn "wait for support" into "buy now" on the
    # very next check, which is the opposite of what it was placed for.
    if side == px.LONG and limit_price >= mark:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"A resting buy has to sit below the market: limit {limit_price} "
            f"is at or above {mark}. Use paper_trade_open to buy now.",
            limit_price=limit_price, current_price=mark,
        )
    if side == px.SHORT and limit_price <= mark:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"A resting sell has to sit above the market: limit {limit_price} "
            f"is at or below {mark}. Use paper_trade_open to sell now.",
            limit_price=limit_price, current_price=mark,
        )

    # Levels are checked against the LIMIT, not the market: the limit is where
    # this trade would start, so that is what a stop has to be the wrong side
    # of to be a stop at all.
    if stop_loss is not None:
        stop_loss = float(stop_loss)
        if side == px.LONG and stop_loss >= limit_price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A long's stop must be below its entry: stop {stop_loss} vs "
                f"limit {limit_price}",
            )
        if side == px.SHORT and stop_loss <= limit_price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A short's stop must be above its entry: stop {stop_loss} vs "
                f"limit {limit_price}",
            )
    if take_profit is not None:
        take_profit = float(take_profit)
        if side == px.LONG and take_profit <= limit_price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A long's target must be above its entry: target "
                f"{take_profit} vs limit {limit_price}",
            )
        if side == px.SHORT and take_profit >= limit_price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A short's target must be below its entry: target "
                f"{take_profit} vs limit {limit_price}",
            )

    from tradingview_mcp.core.arena import rules as arena_rules

    refused = arena_rules.check_open(symbol, side, notional, market, leverage,
                                     stop_loss, limit_price, kind="order")
    if refused:
        return refused

    resting = len(store.list_orders(store.PENDING))
    if resting >= limits.MAX_PENDING_ORDERS:
        return make_error(
            ErrorCode.LIMIT_REACHED,
            f"This wallet has {resting} resting orders, which is its "
            "limit. Cancel one before placing another.",
            limit=limits.MAX_PENDING_ORDERS, retryable=False,
        )
    margin = notional / leverage
    entry_fee = notional * wallet["fee_pct"] / 100.0
    if margin + entry_fee > wallet["cash"]:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Not enough cash: this holds {margin:.2f} margin and the fee at "
            f"fill is about {entry_fee:.2f}, against {wallet['cash']:.2f} "
            f"{wallet['currency']} free. Cash resting on other orders is "
            f"already excluded.",
            required=round(margin + entry_fee, 2),
            available=round(wallet["cash"], 2),
        )

    placed_ms = store.now_ms()
    expires_ms = (
        None if good_for_hours is None
        else placed_ms + int(good_for_hours * 3600 * 1000)
    )
    try:
        order = store.add_order(
            debit=margin,
            symbol=px.normalise_symbol(symbol), market=market, side=side,
            notional=notional, leverage=leverage, margin_held=margin,
            limit_price=limit_price, stop_loss=stop_loss, take_profit=take_profit,
            status=store.PENDING, placed_at=_iso(placed_ms), placed_ms=placed_ms,
            expires_ms=expires_ms, note=note,
        )
    except store.NotEnoughCash:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Not enough cash: this holds {margin:.2f} margin and the wallet "
            "no longer has it free.",
            required=round(margin + entry_fee, 2),
            available=round(store.get_wallet()["cash"], 2),
        )

    away_pct = abs((mark - limit_price) / mark * 100.0)
    risk = None
    if stop_loss is not None:
        quantity = notional / limit_price
        loss = abs(px.position_pnl(side, limit_price, stop_loss, quantity))
        risk = {
            "loss_at_stop": round(loss + entry_fee, 2),
            "pct_of_wallet": round(
                (loss + entry_fee) / wallet["starting_balance"] * 100, 2
            ),
        }
        if take_profit is not None:
            reward = abs(px.position_pnl(side, limit_price, take_profit, quantity))
            risk["reward_at_target"] = round(reward, 2)
            risk["risk_reward"] = round(reward / loss, 2) if loss else None

    return {
        "placed": _order_row(order, mark),
        "distance_to_fill_pct": round(away_pct, 2),
        "margin_held_now": round(margin, 2),
        "cash_free": round(store.get_wallet()["cash"], 2),
        "risk_if_filled": risk,
        "price_source": source,
        "how_it_fills": (
            "Nothing watches the market. The next time the wallet is checked, "
            "the bars that opened since now are scanned; if one reached the "
            "limit before the order expired, it fills at that bar's time. The "
            "stop counts from that bar (the bar does not say whether price "
            "went on to the stop before or after the fill), the target from "
            "the next one."
        ),
        "fill_realism": _FILL_NOTICE,
        "display_hint": display_hints.ORDER_PLACED,
        "simulation": _SIMULATION_NOTICE,
    }


# ── Cancelling ────────────────────────────────────────────────────────────────

def cancel_order(order_id: int, note: Optional[str] = None,
                 wallet: Optional[str] = None) -> dict:
    """Take a resting order off the book and give its margin back.

    The wallet is settled first: an order that the bars show was already
    reached has filled, and cancelling it afterwards would erase a trade
    (and its loss, if the stop followed) that happened.
    """
    from tradingview_mcp.core.services.paper_trading_service import (
        _use_wallet, wallet_lock,
    )

    error = _use_wallet(wallet)
    if error:
        return error
    with wallet_lock():
        return _cancel_order(order_id, note)


def _cancel_order(order_id: int, note: Optional[str]) -> dict:
    from tradingview_mcp.core.services.paper_trading_service import (
        _SIMULATION_NOTICE, _wallet_or_error, settle_everything,
    )

    wallet, error = _wallet_or_error("cancelling an order")
    if error:
        return error

    order = store.get_order(int(order_id))
    if not order:
        return make_error(
            ErrorCode.RECORD_NOT_FOUND, f"No order with id {order_id}",
            order_id=order_id, retryable=False,
        )
    if order["status"] != store.PENDING:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Order {order_id} is already {order['status']} "
            f"({order['resolution']})",
            order_id=order_id, status=order["status"],
        )

    resolved, unchecked, _fills, _failures = settle_everything(wallet)
    order = store.get_order(int(order_id)) or order
    if order["status"] != store.PENDING:
        position_id = order.get("position_id")
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Order {order_id} was already {order['status']} before this "
            f"cancel ({order['resolution']}), so there is nothing to cancel."
            + (f" It opened position {position_id}; close that to get out."
               if order["status"] == store.FILLED and position_id else ""),
            order_id=order_id, status=order["status"],
            position_id=position_id,
            resolved_by_settlement=next(
                (r for r in resolved if r.get("order_id") == order["id"]), None
            ),
            retryable=False,
        )
    price_check = None
    resolution = note or "cancelled before it filled"
    if any(u.get("order_id") == order["id"] for u in unchecked):
        # A failure soon after the last good read is most likely a hiccup,
        # and cancelling then could erase a fill that happened. After a day
        # with nothing read (a delisted pair, say), refusing would lock the
        # margin for good, so the cancel goes through and says it was blind.
        last_read = order.get("settled_through_ms") or order["placed_ms"]
        if store.now_ms() - last_read <= _EXPIRY_GRACE_MS:
            after = _iso(last_read + _EXPIRY_GRACE_MS)
            return make_error(
                ErrorCode.UPSTREAM_ERROR,
                f"Could not check whether order {order_id} was already "
                "reached (price bars unavailable), so it was not cancelled. "
                "Try again shortly. If its bars stay unreadable, it can be "
                f"cancelled without that check after {after}.",
                order_id=order_id, retryable=True,
                cancellable_unchecked_after=after,
            )
        resolution = (
            f"{note or 'cancelled'}, while its price bars could not be read: "
            "whether the price reached it first is unknown"
        )
        price_check = (
            f"Not checked: its price bars have not been read since "
            f"{_iso(last_read)} and cannot be read now, so it was cancelled "
            "without checking whether the price reached it first."
        )

    if not store.resolve_order(order["id"], store.CANCELLED, resolution,
                               cash_delta=order["margin_held"]):
        latest = store.get_order(order["id"]) or {}
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Order {order_id} was {latest.get('status')} a moment ago "
            f"({latest.get('resolution')})",
            order_id=order_id, status=latest.get("status"),
        )
    out = {
        "cancelled": _order_row(store.get_order(order["id"])),
        "margin_released": round(order["margin_held"], 2),
        "cash_free": round(store.get_wallet()["cash"], 2),
        "simulation": _SIMULATION_NOTICE,
    }
    if price_check:
        out["price_check"] = price_check
    return out


# ── Settlement ────────────────────────────────────────────────────────────────

def _scan_order(order: Dict[str, Any], bars: List[dict], step_ms: int,
                now_ms: int) -> Tuple[Optional[dict], Optional[int], bool]:
    """``(fill, settled_through, past_expiry)`` for one resting order.

    Only bars that opened after the order was placed can fill it: the bar
    forming at placement traded partly before the order existed, and its
    low may be a wick from before. Bars that opened at or after the expiry
    are dropped too, so an order can never fill after it has expired.
    ``past_expiry`` says the bars reached the expiry time, which is what
    lets the order expire on the bars' clock rather than on a stale read.
    """
    cursor = order.get("settled_through_ms")
    expires = order.get("expires_ms")
    through: Optional[int] = None
    forming = False
    for bar in sorted((b for b in bars if b.get("open_ms") is not None),
                      key=lambda b: b["open_ms"]):
        opened = int(bar["open_ms"])
        closes = opened + step_ms
        if cursor is not None and closes <= cursor:
            continue
        if expires is not None and opened >= expires:
            return None, through, True
        if opened >= order["placed_ms"]:
            hit = px.scan_bars_for_fill([bar], order["side"], order["limit_price"])
            if hit:
                return hit, through, False
        if bar.get("complete", True) is False or closes > now_ms:
            forming = True
        if not forming:
            through = closes
    past = expires is not None and through is not None and through >= expires
    return None, through, past


def settle_orders(wallet: Dict[str, Any]) -> Tuple[List[dict], List[dict]]:
    """Fill or expire whatever the bars since placement decided.

    Runs before positions settle, so an order that filled and then hit its
    stop inside the same window resolves both in one check: the fill makes a
    position stamped with the fill bar's own time, and the position scan that
    follows starts from that bar. Each order keeps a cursor, so a check reads
    only the bars since the last one.

    Returns ``(resolved, unchecked)``. They mean opposite things: resolved is
    a decided outcome, unchecked means the bars never came back and the order
    is still resting with its fate unknown. One resolved outcome,
    ``expired_unchecked``, is both: a day past its expiry with no bars, the
    order was expired without knowing whether the price reached it.
    """
    resolved: List[dict] = []
    unchecked: List[dict] = []

    for order in store.list_orders(store.PENDING):
        try:
            bars, interval = px.bars_since(
                order["symbol"], order.get("settled_through_ms") or order["placed_ms"],
                order["market"],
            )
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {str(exc)[:80]}"
            # Bars that fail to load at all get the same grace as bars that
            # stop short of the expiry: a day after it, the order expires
            # unchecked rather than holding its margin for good.
            if (order["expires_ms"] is not None
                    and store.now_ms() > order["expires_ms"] + _EXPIRY_GRACE_MS):
                if store.resolve_order(
                    order["id"], store.EXPIRED,
                    "the time limit passed while its price bars could not be "
                    "read, so whether the price reached it is unknown",
                    resolved_ms=order["expires_ms"],
                    cash_delta=order["margin_held"],
                ):
                    resolved.append({
                        "order_id": order["id"],
                        "symbol": order["symbol"],
                        "outcome": "expired_unchecked",
                        "limit_price": order["limit_price"],
                        "margin_released": round(order["margin_held"], 2),
                        "note": (
                            "expired without a price check: its bars could "
                            f"not be read a day after its time limit ({reason})"
                        ),
                    })
                continue
            unchecked.append({
                "order_id": order["id"],
                "symbol": order["symbol"],
                "unchecked": reason,
                "consequence": (
                    "the bars could not be read, so this order is still "
                    "resting and may already have been reached"
                ),
            })
            continue

        now = store.now_ms()
        step = px.interval_ms(interval)
        hit, through, past_expiry = _scan_order(order, bars, step, now)
        if hit:
            filled = _fill(order, hit, wallet, step)
            if filled:
                resolved.append(filled)
            continue

        # Expiry only after the fill scan, and on the bars' clock: an order
        # reached on Tuesday and expired on Wednesday was filled on Tuesday,
        # and one whose bars do not yet reach its expiry may still fill.
        expired = order["expires_ms"] is not None and now > order["expires_ms"] and (
            past_expiry or not bars
            or now > order["expires_ms"] + _EXPIRY_GRACE_MS
        )
        if expired:
            if not store.resolve_order(
                order["id"], store.EXPIRED,
                "the time limit passed without the price reaching it",
                resolved_ms=order["expires_ms"],
                cash_delta=order["margin_held"],
            ):
                continue  # resolved by someone else a moment ago
            resolved.append({
                "order_id": order["id"],
                "symbol": order["symbol"],
                "outcome": "expired",
                "limit_price": order["limit_price"],
                "margin_released": round(order["margin_held"], 2),
            })
            continue
        if through is not None:
            store.set_order_cursor(order["id"], through)

    return resolved, unchecked


def _fill(order: Dict[str, Any], hit: Dict[str, Any],
          wallet: Dict[str, Any], step_ms: int = 60_000) -> Optional[dict]:
    """Turn a reached order into a position stamped with the bar's own time."""
    price = float(hit["price"])
    filled_ms = int(hit["bar"].get("open_ms") or store.now_ms())
    entry_fee = order["notional"] * wallet["fee_pct"] / 100.0

    # The margin was taken when the order was placed; only the fee is new. If
    # the wallet cannot pay it the order dies rather than opening a position
    # the wallet cannot afford.
    if entry_fee > store.get_wallet()["cash"]:
        if not store.resolve_order(
            order["id"], store.CANCELLED,
            f"reached {price} but the wallet could not pay the "
            f"{entry_fee:.2f} entry fee",
            resolved_ms=filled_ms, cash_delta=order["margin_held"],
        ):
            return None
        return {
            "order_id": order["id"],
            "symbol": order["symbol"],
            "outcome": "cancelled_at_fill",
            "reason": "not enough cash for the entry fee when it was reached",
            "margin_released": round(order["margin_held"], 2),
        }

    # Claim the order before the position exists: whoever claims it first
    # opens the one position; a second settlement finds it no longer pending.
    if not store.resolve_order(order["id"], store.FILLED,
                               f"reached {price}", resolved_ms=filled_ms):
        return None
    quantity = order["notional"] / price
    # The fill bar does not record whether its high came before or after
    # the fill. The stop counts from that bar (if price went on down to it,
    # it was stopped: the pessimistic reading), the target only from the
    # next bar, so a high from before the fill cannot take profit.
    position = store.add_position(
        debit=entry_fee, debit_must_fit=False,  # checked above, under the lock
        stop_from_ms=filled_ms, target_from_ms=filled_ms + step_ms,
        symbol=order["symbol"], market=order["market"], side=order["side"],
        quantity=quantity, entry_price=price, notional=order["notional"],
        leverage=order["leverage"], margin=order["margin_held"],
        stop_loss=order["stop_loss"], take_profit=order["take_profit"],
        status=store.OPEN, opened_at=_iso(filled_ms), opened_ms=filled_ms,
        entry_fee=entry_fee,
        note=order["note"] or f"filled from resting order {order['id']}",
    )
    store.link_order_position(order["id"], position["id"])
    store.set_order_resolution(
        order["id"], f"reached {price} and opened position {position['id']}")
    return {
        "order_id": order["id"],
        "symbol": order["symbol"],
        "outcome": "filled",
        "side": order["side"],
        "fill_price": price,
        "filled_at": _iso(filled_ms),
        "position_id": position["id"],
        "entry_fee": round(entry_fee, 4),
        "note": (
            "filled at the level exactly; a real book may not have filled "
            "you there"
        ),
    }


# ── Listing ───────────────────────────────────────────────────────────────────

def list_orders(status: Optional[str] = None, limit: int = 50,
                wallet: Optional[str] = None) -> dict:
    """Resting orders, or the history of what became of them."""
    from tradingview_mcp.core.services.paper_trading_service import (
        _SIMULATION_NOTICE, _use_wallet, _wallet_or_error, settle,
    )

    error = _use_wallet(wallet)
    if error:
        return error
    wallet, error = _wallet_or_error("listing orders")
    if error:
        return error
    if status is not None:
        status = str(status).strip().lower()
        valid = (store.PENDING, store.FILLED, store.CANCELLED, store.EXPIRED)
        if status not in valid:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"status must be one of {', '.join(valid)}, got {status!r}",
            )
    if not 1 <= int(limit) <= 500:
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"limit must be 1-500, got {limit}"
        )

    settled = settle(wallet)
    rows: List[dict] = []
    marks: Dict[str, Optional[float]] = {}
    for order in store.list_orders(status, int(limit)):
        mark = None
        if order["status"] == store.PENDING:
            key = (order["symbol"], order["market"])
            if key not in marks:
                try:
                    marks[key] = px.mark_price(order["symbol"], order["market"])[0]
                except Exception:  # noqa: BLE001
                    marks[key] = None
            mark = marks[key]
        rows.append(_order_row(order, mark))

    pending = [r for r in rows if r["status"] == store.PENDING]
    return {
        "orders": rows,
        "counts": {
            "pending": len(store.list_orders(store.PENDING)),
            "returned": len(rows),
        },
        "margin_held_by_pending": round(
            sum(o["margin_held"] for o in store.list_orders(store.PENDING)), 2
        ),
        "nearest_fill": min(
            (r for r in pending if r.get("distance_pct") is not None),
            key=lambda r: r["distance_pct"], default=None,
        ),
        "settled_this_check": settled[0] if isinstance(settled, tuple) else None,
        "fill_realism": _FILL_NOTICE if pending else None,
        "display_hint": (
            display_hints.ORDERS_LISTED if rows else None
        ),
        "simulation": _SIMULATION_NOTICE,
    }

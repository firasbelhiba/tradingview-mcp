"""
Paper Trading Service — a simulated wallet priced against real markets.

**This is a simulator. It cannot place a real order.** The package holds no
exchange credentials and calls no authenticated endpoint; a position is a row
in a local SQLite file, marked against live prices. Nothing here can move
money, and no amount of prompting makes it able to.

What it is for: testing whether a strategy actually works before risking
anything on it. The other 64 tools say what the market is doing; these let a
decision be recorded, priced, and scored honestly afterwards.

Honest by construction, because a flattering simulator is worse than none:

  * Stops and targets settle against bar highs and lows since they were
    set, so a stop-out that price later recovered from still counts, and a
    stop moved today is never tested against yesterday's prices.
  * When one bar holds both the stop and the target, the stop fills.
  * Taker fees are charged on entry and exit; futures positions pay real
    funding, read from Binance's history.
  * Liquidation is checked on every settle, against Binance's own mark price.
  * Slippage is not modelled, and every result says so.

Spot and futures differ deliberately: spot is long-only, unlevered, and
cash-settled from the wallet; futures allow shorts and leverage, post margin,
pay funding and can be liquidated.
"""
from __future__ import annotations
from tradingview_mcp.core.utils.rounding import keep_digits as round  # noqa: A001 - a small price must keep its digits

import threading
from typing import Any, Dict, List, Optional, Tuple

from tradingview_mcp.core import limits
from tradingview_mcp.core.errors import ErrorCode, make_error
from tradingview_mcp.core.services import paper_pricing as px
from tradingview_mcp.core.services import display_hints
from tradingview_mcp.core.services import paper_store as store

_DEFAULT_BALANCE = 10_000.0
_DEFAULT_FEE_PCT = 0.05        # taker, roughly Binance's rate
_DEFAULT_MAX_LEVERAGE = 20.0
_MIN_BALANCE = 10.0
_MAX_BALANCE = 100_000_000.0

_SIMULATION_NOTICE = (
    "SIMULATED. No real order was placed and no real money moved — this "
    "wallet is a local database priced against live market data."
)
_SLIPPAGE_NOTICE = (
    "Fills land exactly on the level; slippage is not modelled. Real stops "
    "slip, most in the fast moves where they matter, so treat simulated exit "
    "quality as a best case."
)

# A hint to the assistant reading this result, not to the user.
#
# The server cannot draw anything — the ui:// resource it can emit is ignored
# by a local desktop host (measured 2026-11-11). But the assistant usually
# CAN draw, through whatever artifact or inline-visual tool it has, and it
# reads tool results. So the result asks for the panel rather than hoping the
# person thinks to.
#
# Phrased as a conditional preference, not a command: a caller mid-way
# through reasoning about a strategy should not be forced to stop and render,
# and an assistant with no rendering tool should ignore it without ceremony.
# Deliberately terse. The full policy travels once, in the server's
# connection instructions; repeating it in every result cost 890 bytes a call
# and took over half the payload of an empty wallet. This is the trigger, not
# the policy.
_DISPLAY_HINT = (
    "If the person is looking at this rather than you reading it to reason "
    "with, draw it as a panel (see this server's PRESENTATION instructions); "
    "surface unsettled_positions and price_errors, not just the healthy "
    "numbers."
)

# Only when something is actually marked live. A wallet holding nothing has
# no moving number on it, so a refresh control is furniture, and the extra
# sentence would be a quarter of an otherwise tiny payload.
_DISPLAY_HINT_LIVE = _DISPLAY_HINT[:-1] + (
    ", and these marks move: stamp it with as_of and add a refresh control "
    "if you can send a prompt."
)


class SettleFailed(RuntimeError):
    """A position could not be settled because its bars were unavailable.

    Kept separate from a fill so that `settled` holds one shape only: an
    unsettled position is a gap in knowledge, not an exit, and must never be
    read as "nothing happened".
    """

    def __init__(self, position_id: int, reason: str):
        super().__init__(reason)
        self.position_id = position_id
        self.reason = reason


def _use_wallet(name):
    """Point this call at a wallet, or explain why the name is refused.

    Returns an error envelope on a bad name and None on success, so callers
    read `if error: return error` exactly as they do for a missing wallet.
    """
    from tradingview_mcp.core.arena import rules as arena_rules

    refused = arena_rules.check_wallet(name)
    if refused:
        return refused
    try:
        store.select_wallet(name)
    except store.BadWalletName as exc:
        return make_error(ErrorCode.INVALID_PARAMETER, str(exc), wallet=name)
    return None


def _wallet_or_error(action: str):
    wallet = store.get_wallet()
    if not wallet:
        return None, make_error(
            ErrorCode.NO_DATA,
            f"No paper wallet exists yet — create one with paper_wallet_reset "
            f"before {action}.",
        )
    return wallet, None


# ── Reset ─────────────────────────────────────────────────────────────────────

def reset_wallet(balance: float, currency: str = "USDT",
                 fee_pct: float = _DEFAULT_FEE_PCT,
                 max_leverage: float = _DEFAULT_MAX_LEVERAGE,
                 note: Optional[str] = None,
                 confirm_wipe: bool = False,
                 wallet: Optional[str] = None) -> dict:
    """Create the wallet, or wipe it and start again.

    ``balance`` has no default on purpose. How much someone practises with is
    their decision and it changes what every later number means — a 2% risk
    rule is a different trade on 500 than on 100,000. A default would get
    picked silently and then quietly define the whole exercise.

    Resetting over a wallet that holds positions requires ``confirm_wipe``.
    A practice history is work: the trades someone took, what they cost, what
    the strategy actually did. Deleting it is unrecoverable, so it cannot
    happen as a side effect of asking for a fresh wallet.
    """
    # Before anything reads or writes: a name settled after the first
    # database touch would already have created the wrong file.
    from tradingview_mcp.core.arena import rules as arena_rules

    error = _use_wallet(wallet) or arena_rules.check_reset()
    if error:
        return error
    with wallet_lock():
        return _reset_wallet(balance, currency, fee_pct, max_leverage, note,
                             confirm_wipe)


def _reset_wallet(balance: float, currency: str, fee_pct: float,
                  max_leverage: float, note: Optional[str],
                  confirm_wipe: bool) -> dict:
    # A wallet is a file. Without a ceiling, a loop over wallet names is
    # a way to fill the disk of whoever is hosting this.
    if (not store.db_path().exists()
            and len(store.list_wallet_names()) >= limits.MAX_WALLETS):
        return make_error(
            ErrorCode.LIMIT_REACHED,
            f"This server holds {limits.MAX_WALLETS} wallets already, which "
            "is its limit. Reset one that exists instead of making another.",
            limit=limits.MAX_WALLETS, existing=store.list_wallet_names(),
            retryable=False,
        )
    try:
        balance = float(balance)
        fee_pct = float(fee_pct)
        max_leverage = float(max_leverage)
    except (TypeError, ValueError):
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            "balance, fee_pct and max_leverage must be numbers",
        )
    if not _MIN_BALANCE <= balance <= _MAX_BALANCE:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"balance must be {_MIN_BALANCE}-{_MAX_BALANCE}, got {balance}",
        )
    if not 0 <= fee_pct <= 1:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"fee_pct must be 0-1 (percent per side), got {fee_pct}",
        )
    if not 1 <= max_leverage <= 125:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"max_leverage must be 1-125, got {max_leverage}",
        )

    previous = store.get_wallet()
    existing = store.list_positions() if previous else []
    orders = store.list_orders() if previous else []
    resting = [o for o in orders if o["status"] == store.PENDING]
    if (existing or resting) and not confirm_wipe:
        closed = [p for p in existing if p["status"] == store.CLOSED]
        realised = sum(p["realised_pnl"] or 0.0 for p in closed)
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"This wallet already holds {len(existing)} position(s) "
            f"({len(existing) - len(closed)} open, {len(closed)} closed, "
            f"{realised:+.2f} realised) and {len(resting)} resting order(s). "
            "Resetting deletes all of it "
            "permanently. Ask the person first, then pass confirm_wipe=true. "
            "If they wanted a NEW wallet rather than a fresh start, leave "
            "this one alone and pass wallet='<a name>' instead: a named "
            "wallet is separate and nothing here is touched. "
            "To keep the history, read it with paper_trade_history instead.",
            open_positions=len(existing) - len(closed),
            closed_positions=len(closed),
            resting_orders=len(resting),
            realised_pnl=round(realised, 2),
            needs="confirm_wipe=true",
            or_instead="wallet='<name>' to create a separate wallet",
        )

    discarded = len(existing)
    wallet = store.reset_wallet(balance, currency.strip().upper(), fee_pct,
                                max_leverage, note)
    return {
        "wallet": {
            "currency": wallet["currency"],
            "starting_balance": wallet["starting_balance"],
            "cash": wallet["cash"],
            "fee_pct_per_side": wallet["fee_pct"],
            "max_leverage": wallet["max_leverage"],
            "created_at": wallet["created_at"],
            "reset_count": wallet["reset_count"],
            "note": wallet["note"],
        },
        "positions_discarded": discarded,
        "orders_discarded": len(orders),
        "display_hint": display_hints.WALLET_CREATED,
        "simulation": _SIMULATION_NOTICE,
        "database": str(store.db_path()),
    }


# ── Settlement ────────────────────────────────────────────────────────────────

def _levels_of(position: Dict[str, Any]) -> List[dict]:
    """The position's dated stops and targets, oldest first.

    A row written by an older build may have a level with no dated row;
    it is treated as set when the position opened, as it always was.
    """
    rows = store.list_levels(position["id"])
    kinds = {r["kind"] for r in rows}
    for kind in (store.STOP, store.TARGET):
        if kind not in kinds and position.get(kind) is not None:
            rows.append({"kind": kind, "price": position[kind],
                         "effective_ms": position["opened_ms"], "id": 0})
    return sorted(rows, key=lambda r: (r["effective_ms"], r.get("id") or 0))


def _settle_one(position: Dict[str, Any], wallet: Dict[str, Any]) -> Optional[dict]:
    """Close the position if a level was reached since it was last checked.

    Only bars after the position's cursor are read, and each is checked
    against the stop and target in force when it opened. Without that, a
    stop trailed up today was tested against every low since entry and
    booked an exit at a price that was never there.
    """
    liq = (
        px.liquidation_price(position["side"], position["entry_price"],
                             position["leverage"])
        if position["market"] == store.FUTURES else None
    )
    levels = _levels_of(position)
    if liq is None and all(r.get("price") is None for r in levels):
        return None

    cursor = position.get("settled_through_ms")
    try:
        bars, interval = px.bars_since(
            position["symbol"], cursor or position["opened_ms"], position["market"]
        )
    except Exception as exc:  # noqa: BLE001
        # Raised, not returned: a failure has nothing in common with a fill,
        # and returning it into the same list gave `settled` two different
        # shapes — a consumer iterating it hit KeyError on the first failure.
        raise SettleFailed(position["id"], str(exc)[:100]) from exc

    hit, through = px.scan_dated(
        bars, position["side"], levels, liq, position["opened_ms"],
        px.interval_ms(interval), cursor, store.now_ms(),
    )
    if not hit:
        if through is not None:
            store.set_position_cursor(position["id"], through)
        return None

    exit_price = float(hit["price"])
    closed_ms = int(hit["bar"].get("open_ms") or store.now_ms())
    gross = px.position_pnl(position["side"], position["entry_price"],
                            exit_price, position["quantity"])
    entry_fee = position.get("entry_fee") or 0.0
    exit_fee = abs(exit_price * position["quantity"]) * wallet["fee_pct"] / 100.0
    funding, payments = (0.0, 0)
    if position["market"] == store.FUTURES:
        funding, payments = px.funding_cost(
            position["symbol"], position["side"], position["notional"],
            position["opened_ms"], closed_ms,
        )
    # Every cost of the trade, the entry fee included: it was paid from cash
    # at the open, so it is handed back to cash below with the margin.
    realised = gross - entry_fee - exit_fee - funding
    if hit["reason"] == "liquidated":
        # A liquidation takes the margin (and the fee already paid); it
        # cannot take more than that here.
        realised = max(realised, -(position["margin"] + entry_fee))

    if not store.close_position(
        position["id"], exit_price, realised, hit["reason"], exit_fee,
        funding, closed_ms, cash_delta=position["margin"] + realised + entry_fee,
    ):
        return None  # settled by someone else a moment ago
    return {
        "position_id": position["id"],
        "symbol": position["symbol"],
        "side": position["side"],
        "reason": hit["reason"],
        "exit_price": exit_price,
        "gross_pnl": round(gross, 4),
        "entry_fee": round(entry_fee, 4),
        "exit_fee": round(exit_fee, 4),
        "funding_paid": round(funding, 4),
        "funding_payments": payments,
        "realised_pnl": round(realised, 4),
        "settled_from_bars": interval,
        "ambiguous_bar": hit["ambiguous"],
        "ambiguity_note": (
            "stop and target were both inside one bar; the stop was taken "
            "because the bar does not record which came first"
            if hit["ambiguous"] else None
        ),
    }


def _pending_rows(orders: Optional[List[dict]] = None) -> list:
    """Resting orders, shown with the wallet because margin they hold is
    cash that is gone from `cash` and not yet in any position."""
    from tradingview_mcp.core.services import paper_orders

    if orders is None:
        orders = store.list_orders(store.PENDING)
    return [paper_orders._order_row(o) for o in orders]


def settle_everything(
    wallet: Optional[Dict[str, Any]] = None,
) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    """Resting orders first, then positions. Safe to call repeatedly.

    Returns ``(orders_resolved, orders_unchecked, fills, failures)``.

    Orders go first because a fill stamps its position with the bar that
    reached it, so the position scan that follows starts from that bar. That
    is what lets an order filled on Tuesday and stopped out on Wednesday
    resolve both in one check on Friday — and it carries the existing bias
    with it, since a bar holding both the fill and the stop ends as a loss.
    """
    from tradingview_mcp.core import notify
    from tradingview_mcp.core.services import paper_orders

    wallet = wallet or store.get_wallet()
    if not wallet:
        return [], [], [], []
    # One settlement per wallet at a time: the background watcher and a
    # person's tool call can arrive together, and the store's guards only
    # make the loser a no-op — the lock makes it wait and see the result.
    with wallet_lock():
        orders_resolved, orders_unchecked = paper_orders.settle_orders(wallet)
        if orders_resolved:
            wallet = store.get_wallet()  # a fill moves cash
        fills, failures = _settle_positions(wallet)
    name = store.active_wallet()
    for result in orders_resolved:
        notify.order_resolved(result, name)
    for fill in fills:
        notify.position_settled(fill, name, wallet.get("currency") or "USDT")
    return orders_resolved, orders_unchecked, fills, failures


_wallet_locks: Dict[str, threading.RLock] = {}
_wallet_locks_guard = threading.Lock()


def wallet_lock() -> threading.RLock:
    """The lock for the wallet this call has selected.

    Held around every call that changes a wallet, settlement included, so a
    check (enough cash? a free slot? still open?) and the write it allows
    happen with nothing in between: two opens sent in parallel both passed
    the cash check and took the wallet below zero. Re-entrant, because those
    calls settle first and settlement takes it too.
    """
    key = str(store.db_path())
    with _wallet_locks_guard:
        return _wallet_locks.setdefault(key, threading.RLock())


def settle(wallet: Optional[Dict[str, Any]] = None) -> Tuple[List[dict], List[dict]]:
    """The positions-only view of settlement, for callers that only need fills.

    Resting orders are still resolved — they have to be, or a position could
    settle before the order that created it existed.
    """
    _, _, fills, failures = settle_everything(wallet)
    return fills, failures


def _settle_positions(
    wallet: Optional[Dict[str, Any]] = None,
) -> Tuple[List[dict], List[dict]]:
    """``(fills, failures)``. They mean opposite things: a fill is a decided
    outcome, a failure means the position could not be checked at all and is
    still live with its levels unknown."""
    wallet = wallet or store.get_wallet()
    if not wallet:
        return [], []
    fills: List[dict] = []
    failures: List[dict] = []
    for position in store.list_positions(store.OPEN):
        try:
            result = _settle_one(position, wallet)
        except SettleFailed as exc:
            failures.append({
                "position_id": exc.position_id,
                "symbol": position["symbol"],
                "unsettled": exc.reason,
                "consequence": (
                    "levels could not be checked, so this position stays open "
                    "and may already have hit its stop or target"
                ),
            })
            continue
        if result:
            fills.append(result)
    return fills, failures


# ── Open ──────────────────────────────────────────────────────────────────────

def open_trade(symbol: str, side: str, notional: float,
               market: str = "futures", leverage: float = 1.0,
               stop_loss: Optional[float] = None,
               take_profit: Optional[float] = None,
               note: Optional[str] = None,
               wallet: Optional[str] = None) -> dict:
    """Open a simulated position at the current market price.

    ``notional`` is position value in the wallet's currency; the margin
    deducted is ``notional / leverage``.
    """
    error = _use_wallet(wallet)
    if error:
        return error
    with wallet_lock():
        return _open_trade(symbol, side, notional, market, leverage,
                           stop_loss, take_profit, note)


def _open_trade(symbol: str, side: str, notional: float, market: str,
                leverage: float, stop_loss: Optional[float],
                take_profit: Optional[float], note: Optional[str]) -> dict:
    wallet, error = _wallet_or_error("opening a trade")
    if error:
        return error

    side = (side or "").strip().lower()
    market = (market or "").strip().lower()
    if side not in (px.LONG, px.SHORT):
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"side must be 'long' or 'short', got {side!r}"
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
                "Spot cannot be shorted — selling an asset the wallet does not "
                "hold is a margin trade. Use market='futures' to go short.",
            )
        if float(leverage) != 1.0:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                "Spot is unlevered; leverage must be 1. Use market='futures' "
                "for leverage.",
            )
    try:
        notional = float(notional)
        leverage = float(leverage)
    except (TypeError, ValueError):
        return make_error(
            ErrorCode.INVALID_PARAMETER, "notional and leverage must be numbers"
        )
    if notional <= 0:
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"notional must be positive, got {notional}"
        )
    if leverage < 1 or leverage > wallet["max_leverage"]:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"leverage must be 1-{wallet['max_leverage']} for this wallet",
            wallet_max_leverage=wallet["max_leverage"],
        )

    settled, settle_failures = settle(wallet)
    wallet = store.get_wallet()  # settlement may have returned margin

    try:
        price, source = px.mark_price(symbol, market)
    except px.PriceUnavailable as exc:
        return make_error(ErrorCode.SYMBOL_NOT_FOUND, str(exc), symbol=symbol)
    except Exception as exc:  # noqa: BLE001
        return make_error(
            ErrorCode.UPSTREAM_ERROR, f"Price fetch failed: {str(exc)[:100]}",
            retryable=True,
        )

    open_now = len(store.list_positions(store.OPEN))
    if open_now >= limits.MAX_OPEN_POSITIONS:
        return make_error(
            ErrorCode.LIMIT_REACHED,
            f"This wallet has {open_now} open positions, which is its "
            "limit. Close one before opening another.",
            limit=limits.MAX_OPEN_POSITIONS, retryable=False,
        )
    margin = notional / leverage
    entry_fee = notional * wallet["fee_pct"] / 100.0
    required = margin + entry_fee
    if required > wallet["cash"]:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Not enough cash: this needs {required:.2f} "
            f"({margin:.2f} margin + {entry_fee:.2f} fee) and the wallet has "
            f"{wallet['cash']:.2f} {wallet['currency']}.",
            required=round(required, 2),
            available=round(wallet["cash"], 2),
        )

    quantity = notional / price
    # Validate levels against direction before charging anything: a stop above
    # entry on a long would fill instantly on the next settle, which is a typo
    # rather than a strategy.
    if stop_loss is not None:
        stop_loss = float(stop_loss)
        if side == px.LONG and stop_loss >= price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A long's stop must be below entry: stop {stop_loss} vs price {price}",
            )
        if side == px.SHORT and stop_loss <= price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A short's stop must be above entry: stop {stop_loss} vs price {price}",
            )
    if take_profit is not None:
        take_profit = float(take_profit)
        if side == px.LONG and take_profit <= price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A long's target must be above entry: target {take_profit} vs "
                f"price {price}",
            )
        if side == px.SHORT and take_profit >= price:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A short's target must be below entry: target {take_profit} vs "
                f"price {price}",
            )

    from tradingview_mcp.core.arena import rules as arena_rules

    refused = arena_rules.check_open(symbol, side, notional, market, leverage,
                                     stop_loss, price)
    if refused:
        return refused

    opened_ms = store.now_ms()
    from datetime import datetime, timezone
    try:
        # The stop and target are dated from this moment: the bar forming
        # now traded partly before the position existed, so they start
        # with the next one.
        position = store.add_position(
            debit=required,
            symbol=px.normalise_symbol(symbol), market=market, side=side,
            quantity=quantity, entry_price=price, notional=notional,
            leverage=leverage, margin=margin, stop_loss=stop_loss,
            take_profit=take_profit, status=store.OPEN,
            opened_at=datetime.fromtimestamp(opened_ms / 1000.0, tz=timezone.utc)
            .isoformat(timespec="seconds"),
            opened_ms=opened_ms, entry_fee=entry_fee, note=note,
        )
    except store.NotEnoughCash:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Not enough cash: this needs {required:.2f} and the wallet no "
            "longer has it.",
            required=round(required, 2),
            available=round(store.get_wallet()["cash"], 2),
        )

    liq = (
        px.liquidation_price(side, price, leverage)
        if market == store.FUTURES else None
    )
    risk = None
    if stop_loss is not None:
        loss_at_stop = abs(px.position_pnl(side, price, stop_loss, quantity))
        risk = {
            "loss_at_stop": round(loss_at_stop + entry_fee, 2),
            "pct_of_wallet": round(
                (loss_at_stop + entry_fee) / wallet["starting_balance"] * 100, 2
            ),
            "distance_pct": round(abs(stop_loss - price) / price * 100, 2),
        }
        if take_profit is not None:
            reward = abs(px.position_pnl(side, price, take_profit, quantity))
            risk["reward_at_target"] = round(reward, 2)
            risk["risk_reward"] = (
                round(reward / loss_at_stop, 2) if loss_at_stop else None
            )

    return {
        "opened": {
            "position_id": position["id"],
            "symbol": position["symbol"],
            "market": market,
            "side": side,
            "entry_price": price,
            "price_source": source,
            "quantity": round(quantity, 10),
            "notional": round(notional, 2),
            "leverage": leverage,
            "margin": round(margin, 2),
            "entry_fee": round(entry_fee, 4),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "liquidation_price": None if liq is None else round(liq, 6),
            "opened_at": position["opened_at"],
            "note": note,
        },
        "risk": risk,
        "risk_note": (
            None if stop_loss is not None else
            "No stop set, so this position has no defined loss and can only be "
            "closed by hand or, on futures, by liquidation."
        ),
        "cash_remaining": round(store.get_wallet()["cash"], 2),
        "settled_before_opening": settled or None,
        "unsettled_positions": settle_failures or None,
        "display_hint": display_hints.TRADE_OPENED,
        "simulation": _SIMULATION_NOTICE,
        "slippage": _SLIPPAGE_NOTICE,
    }


# ── Close / modify ────────────────────────────────────────────────────────────

def close_trade(position_id: int, note: Optional[str] = None,
                wallet: Optional[str] = None) -> dict:
    """Close an open position at the current market price.

    ``note`` is saved on the position as ``close_note``, so the reason for
    an exit can be read back later, not only in this reply.
    """
    error = _use_wallet(wallet)
    if error:
        return error
    with wallet_lock():
        return _close_trade(position_id, note)


def _close_trade(position_id: int, note: Optional[str]) -> dict:
    wallet, error = _wallet_or_error("closing a trade")
    if error:
        return error

    position = store.get_position(int(position_id))
    if not position:
        return make_error(
            ErrorCode.RECORD_NOT_FOUND, f"No position with id {position_id}",
            position_id=position_id, retryable=False,
        )
    if position["status"] != store.OPEN:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Position {position_id} is already closed "
            f"({position['close_reason']}) at {position['exit_price']}.",
            position_id=position_id,
        )

    # Settle first: a level may already have been reached, and closing at the
    # current price would silently overwrite that exit at a better number.
    settled, settle_failures = settle(wallet)
    refreshed = store.get_position(int(position_id))
    if refreshed and refreshed["status"] == store.CLOSED:
        return {
            "closed_by_settlement": next(
                (e for e in settled if e.get("position_id") == refreshed["id"]), None
            ),
            "note": (
                "This position had already reached its stop, target or "
                "liquidation price before the close request; the recorded exit "
                "is that level, not the current price."
            ),
            "simulation": _SIMULATION_NOTICE,
        }

    wallet = store.get_wallet()
    try:
        price, source = px.mark_price(position["symbol"], position["market"])
    except Exception as exc:  # noqa: BLE001
        return make_error(
            ErrorCode.UPSTREAM_ERROR, f"Price fetch failed: {str(exc)[:100]}",
            retryable=True,
        )

    closed_ms = store.now_ms()
    gross = px.position_pnl(position["side"], position["entry_price"], price,
                            position["quantity"])
    entry_fee = position.get("entry_fee") or 0.0
    exit_fee = abs(price * position["quantity"]) * wallet["fee_pct"] / 100.0
    funding, payments = (0.0, 0)
    if position["market"] == store.FUTURES:
        funding, payments = px.funding_cost(
            position["symbol"], position["side"], position["notional"],
            position["opened_ms"], closed_ms,
        )
    # Net of every cost, the entry fee included; that fee left cash at the
    # open, so cash gets it back here along with the margin and the result.
    realised = gross - entry_fee - exit_fee - funding
    if not store.close_position(position["id"], price, realised, "manual",
                                exit_fee, funding, closed_ms, close_note=note,
                                cash_delta=position["margin"] + realised + entry_fee):
        latest = store.get_position(position["id"]) or {}
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Position {position_id} was closed a moment ago "
            f"({latest.get('close_reason')}) at {latest.get('exit_price')}.",
            position_id=position_id,
        )

    held_h = (closed_ms - position["opened_ms"]) / 3_600_000.0
    return {
        "closed": {
            "position_id": position["id"],
            "symbol": position["symbol"],
            "side": position["side"],
            "entry_price": position["entry_price"],
            "exit_price": price,
            "price_source": source,
            "held_hours": round(held_h, 2),
            "gross_pnl": round(gross, 4),
            "entry_fee": round(position["entry_fee"], 4),
            "exit_fee": round(exit_fee, 4),
            "funding_paid": round(funding, 4),
            "funding_payments": payments,
            "realised_pnl": round(realised, 4),
            "return_on_margin_pct": (
                round(realised / position["margin"] * 100, 2)
                if position["margin"] else None
            ),
            "reason": "manual",
            "note": note,
        },
        "cash_after": round(store.get_wallet()["cash"], 2),
        "also_settled": [e for e in settled if e.get("position_id") != position["id"]]
        or None,
        "unsettled_positions": settle_failures or None,
        "display_hint": display_hints.TRADE_CLOSED,
        "simulation": _SIMULATION_NOTICE,
    }


def modify_trade(position_id: int, stop_loss: Optional[float] = None,
                 take_profit: Optional[float] = None,
                 wallet: Optional[str] = None,
                 note: Optional[str] = None) -> dict:
    """Set or move the stop and target on an open position.

    The wallet is settled first: a stop already reached must close the
    trade, not be moved out of the way after the fact. A new level then
    applies from now on only; the bars before the change are never checked
    against it. Each change is kept, with ``note``, in the position's level
    history.
    """
    error = _use_wallet(wallet)
    if error:
        return error
    with wallet_lock():
        return _modify_trade(position_id, stop_loss, take_profit, note)


def _modify_trade(position_id: int, stop_loss: Optional[float],
                  take_profit: Optional[float], note: Optional[str]) -> dict:
    wallet, error = _wallet_or_error("modifying a trade")
    if error:
        return error
    if stop_loss is None and take_profit is None:
        return make_error(
            ErrorCode.INVALID_PARAMETER, "Pass stop_loss, take_profit, or both"
        )
    position = store.get_position(int(position_id))
    if not position:
        return make_error(
            ErrorCode.RECORD_NOT_FOUND, f"No position with id {position_id}",
            position_id=position_id, retryable=False,
        )
    if position["status"] != store.OPEN:
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"Position {position_id} is closed"
        )

    # Settle first. Moving a stop that price had already reached would
    # quietly erase a stop-out that happened while nobody was looking.
    settled, settle_failures = settle(wallet)
    position = store.get_position(int(position_id))
    if position["status"] != store.OPEN:
        return make_error(
            ErrorCode.INVALID_PARAMETER,
            f"Position {position_id} had already closed before this change: "
            f"{position['close_reason']} at {position['exit_price']}. Its "
            "levels can no longer be moved.",
            position_id=position["id"],
            closed_by_settlement=next(
                (e for e in settled if e.get("position_id") == position["id"]),
                None,
            ),
            retryable=False,
        )
    if any(f.get("position_id") == position["id"] for f in settle_failures):
        # The bars since the last check could not be read, so whether the
        # current stop or target was already crossed is unknown. A new level
        # set now could hide that, so nothing is changed.
        return make_error(
            ErrorCode.UPSTREAM_ERROR,
            f"Could not check whether position {position_id} already reached "
            "its stop or target (price bars unavailable), so its levels were "
            "not changed. Try again shortly.",
            position_id=position["id"], retryable=True,
        )

    try:
        price, _ = px.mark_price(position["symbol"], position["market"])
    except Exception as exc:  # noqa: BLE001
        return make_error(
            ErrorCode.UPSTREAM_ERROR, f"Price fetch failed: {str(exc)[:100]}",
            retryable=True,
        )

    side = position["side"]
    changes: Dict[str, Any] = {}
    if stop_loss is not None:
        stop_loss = float(stop_loss)
        wrong = (side == px.LONG and stop_loss >= price) or (
            side == px.SHORT and stop_loss <= price
        )
        if wrong:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A {side}'s stop must be "
                f"{'below' if side == px.LONG else 'above'} the current price "
                f"({price}); {stop_loss} would fill immediately.",
            )
        from tradingview_mcp.core.arena import rules as arena_rules
        refused = arena_rules.check_modify(position, stop_loss, float(price))
        if refused:
            return refused
        if stop_loss != position["stop_loss"]:
            changes[store.STOP] = stop_loss
    if take_profit is not None:
        take_profit = float(take_profit)
        wrong = (side == px.LONG and take_profit <= price) or (
            side == px.SHORT and take_profit >= price
        )
        if wrong:
            return make_error(
                ErrorCode.INVALID_PARAMETER,
                f"A {side}'s target must be "
                f"{'above' if side == px.LONG else 'below'} the current price "
                f"({price}); {take_profit} would fill immediately.",
            )
        if take_profit != position["take_profit"]:
            changes[store.TARGET] = take_profit

    effective_ms = store.now_ms()
    if changes:
        store.set_levels(int(position_id), changes, effective_ms, note)
    updated = store.get_position(int(position_id))
    return {
        "modified": {
            "position_id": updated["id"],
            "symbol": updated["symbol"],
            "side": updated["side"],
            "current_price": price,
            "stop_loss": updated["stop_loss"],
            "take_profit": updated["take_profit"],
            "initial_stop": updated.get("initial_stop"),
            "effective_from": store.iso_ms(effective_ms) if changes else None,
            "note": note,
        },
        "levels_note": (
            "A new level applies to price action from now on: bars from "
            "before this change are never checked against it."
            if changes else "Nothing changed: the levels were already these."
        ),
        "settled_before_change": [
            e for e in settled if e.get("position_id") != updated["id"]
        ] or None,
        "display_hint": display_hints.TRADE_MODIFIED,
        "simulation": _SIMULATION_NOTICE,
    }


# ── Status and history ────────────────────────────────────────────────────────

def wallet_status(include_closed: int = 0,
                  wallet: Optional[str] = None) -> dict:
    """The wallet: cash, open positions marked to live prices, and equity."""
    error = _use_wallet(wallet)
    if error:
        return error
    wallet, error = _wallet_or_error("checking the wallet")
    if error:
        return error

    orders_done, orders_stuck, settled, settle_failures = (
        settle_everything(wallet)
    )
    # One consistent snapshot: a trade landing between two of these reads
    # would make the ledger check below report a gap that is not there.
    with wallet_lock():
        wallet = store.get_wallet()
        open_positions = store.list_positions(store.OPEN)
        closed = store.list_positions(store.CLOSED)
        pending = store.list_orders(store.PENDING)

    open_rows: List[dict] = []
    unrealised_total = 0.0
    price_errors: List[dict] = []
    for position in open_positions:
        try:
            price, source = px.mark_price(position["symbol"], position["market"])
        except Exception as exc:  # noqa: BLE001
            price_errors.append({
                "position_id": position["id"], "symbol": position["symbol"],
                "error": str(exc)[:80],
            })
            open_rows.append({
                "position_id": position["id"], "symbol": position["symbol"],
                "side": position["side"], "entry_price": position["entry_price"],
                "current_price": None, "unrealised_pnl": None,
                "note": "price unavailable, so this position is not marked",
            })
            continue
        unrealised = px.position_pnl(position["side"], position["entry_price"],
                                     price, position["quantity"])
        unrealised_total += unrealised
        liq = (
            px.liquidation_price(position["side"], position["entry_price"],
                                 position["leverage"])
            if position["market"] == store.FUTURES else None
        )
        open_rows.append({
            "position_id": position["id"],
            "symbol": position["symbol"],
            "market": position["market"],
            "side": position["side"],
            "entry_price": position["entry_price"],
            "current_price": price,
            "price_source": source,
            "quantity": round(position["quantity"], 10),
            "notional": round(position["notional"], 2),
            "leverage": position["leverage"],
            "margin": round(position["margin"], 2),
            "unrealised_pnl": round(unrealised, 4),
            "unrealised_pct_of_margin": (
                round(unrealised / position["margin"] * 100, 2)
                if position["margin"] else None
            ),
            "stop_loss": position["stop_loss"],
            "take_profit": position["take_profit"],
            "initial_stop": position.get("initial_stop"),
            "liquidation_price": None if liq is None else round(liq, 6),
            "opened_at": position["opened_at"],
            "note": position["note"],
        })

    realised_total = sum(p["realised_pnl"] or 0.0 for p in closed)
    margin_posted = sum(p["margin"] for p in open_positions)
    # Margin held for a resting order has left `cash` but not the wallet.
    # Leaving it out made a wallet with a 300 order waiting read as 300
    # down, and disagree with paper_wallet_list, which always counted it.
    held_for_orders = sum(o["margin_held"] for o in pending)
    equity = wallet["cash"] + margin_posted + held_for_orders + unrealised_total
    mismatch = _ledger_mismatch(wallet, open_positions, closed, pending)

    result: Dict[str, Any] = {
        "wallet": {
            "currency": wallet["currency"],
            "starting_balance": round(wallet["starting_balance"], 2),
            "cash": round(wallet["cash"], 2),
            "margin_posted": round(margin_posted, 2),
            "margin_on_resting_orders": round(held_for_orders, 2),
            "unrealised_pnl": round(unrealised_total, 4),
            "equity": round(equity, 2),
            "total_return_pct": round(
                (equity - wallet["starting_balance"]) / wallet["starting_balance"]
                * 100, 2
            ),
            "realised_pnl": round(realised_total, 4),
            # False when a position could not be priced: equity then counts
            # it at its margin, which is a placeholder, not a measurement.
            "equity_complete": not price_errors,
            "fee_pct_per_side": wallet["fee_pct"],
            "max_leverage": wallet["max_leverage"],
            "created_at": wallet["created_at"],
            "reset_count": wallet["reset_count"],
        },
        "open_positions": open_rows,
        "open_count": len(open_rows),
        "closed_count": len(closed),
        "settled_this_check": settled or None,
        "unsettled_positions": settle_failures or None,
        "orders_resolved_this_check": orders_done or None,
        "orders_unchecked": orders_stuck or None,
        "pending_orders": _pending_rows(pending) or None,
        # When these marks were read. A panel drawn from this is a
        # photograph of a moving thing, and without a time on it there
        # is no way to tell a fresh one from one left open for an hour.
        "as_of": store._now(),
        "equity_note": (
            "equity = cash + margin posted + margin held for resting "
            "orders + unrealised pnl"
            + ("" if not price_errors else
               f". {len(price_errors)} position(s) could not be priced and "
               "are counted at their margin, so equity is incomplete")
        ),
        "display_hint": (
            _DISPLAY_HINT_LIVE if open_rows else _DISPLAY_HINT
        ),
        "simulation": _SIMULATION_NOTICE,
        "slippage": _SLIPPAGE_NOTICE,
    }
    if price_errors:
        result["price_errors"] = price_errors
    if mismatch:
        result["ledger_mismatch"] = mismatch
    if include_closed:
        result["recent_closed"] = _closed_rows(
            store.list_positions(store.CLOSED, limit=int(include_closed))
        )
    return result


# Above this, the gap is real money unaccounted for, not float rounding.
_LEDGER_TOLERANCE = 0.01


def _ledger_mismatch(wallet: Dict[str, Any], open_positions: List[dict],
                     closed: List[dict], pending: List[dict]) -> Optional[dict]:
    """Whether the wallet's cash is explained by its own trades.

    Every cash movement is a trade's: margin out and back, fees, results.
    So cash + margin in open positions + margin on resting orders must
    equal the starting balance + the realised P&L of closed trades, less
    the entry fees already paid on positions still open (those are inside
    no realised P&L yet). A wallet reporting +33% while its trades net
    under 1% fails this, and saying so beats showing the +33%.
    Stored cash is never changed here.
    """
    actual = (wallet["cash"] + sum(p["margin"] for p in open_positions)
              + sum(o["margin_held"] for o in pending))
    expected = (wallet["starting_balance"]
                + sum(p["realised_pnl"] or 0.0 for p in closed)
                - sum(p.get("entry_fee") or 0.0 for p in open_positions))
    difference = actual - expected
    if abs(difference) <= _LEDGER_TOLERANCE:
        return None
    return {
        "expected": round(expected, 2),
        "actual": round(actual, 2),
        "difference": round(difference, 2),
        "note": (
            f"Cash plus margin is {difference:+.2f} away from what this "
            "wallet's trades explain (starting balance + realised P&L of "
            "closed trades - entry fees paid on open ones). Equity and "
            "return above include that gap; the trades do not account for it."
        ),
    }


def _closed_rows(rows: List[Dict[str, Any]]) -> List[dict]:
    out = []
    for p in rows:
        held = (
            None if not p.get("closed_ms")
            else round((p["closed_ms"] - p["opened_ms"]) / 3_600_000.0, 2)
        )
        out.append({
            "position_id": p["id"],
            "symbol": p["symbol"],
            "market": p["market"],
            "side": p["side"],
            "leverage": p["leverage"],
            "entry_price": p["entry_price"],
            "exit_price": p["exit_price"],
            "reason": p["close_reason"],
            "held_hours": held,
            "entry_fee": round(p["entry_fee"], 4),
            "exit_fee": round(p["exit_fee"], 4),
            "funding_paid": round(p["funding_paid"], 4),
            "realised_pnl": round(p["realised_pnl"] or 0.0, 4),
            "return_on_margin_pct": (
                round((p["realised_pnl"] or 0.0) / p["margin"] * 100, 2)
                if p["margin"] else None
            ),
            "initial_stop": p.get("initial_stop"),
            "final_stop": p.get("stop_loss"),
            "closed_at": p["closed_at"],
            "note": p["note"],
            "close_note": p.get("close_note"),
        })
    return out


def _equity_curve(closed: List[Dict[str, Any]], starting_balance: float) -> List[dict]:
    """Equity after each closed trade, in close order, with the drawdown.

    Statistics describe a record; a curve shows its shape, and they are not
    the same thing. Two strategies can share a win rate and an expectancy
    while one grinds upward and the other makes it all back in a single
    trade after sitting underwater for weeks — only the curve says which.

    ``gross_equity`` runs the same trades with fees and funding added back,
    so the gap between the two lines is literally what trading cost. A
    strategy that is profitable gross and flat net is a common and expensive
    thing to discover late. ``realised_pnl`` has both fees and funding taken
    off, so adding all three back gives the gross result exactly, and the
    net line ends where the wallet's cash does.
    """
    ordered = sorted(
        (p for p in closed if p.get("closed_ms")), key=lambda p: p["closed_ms"]
    )
    points: List[dict] = []
    cumulative = gross_cumulative = 0.0
    peak = starting_balance
    for p in ordered:
        pnl = p.get("realised_pnl") or 0.0
        costs = (p.get("entry_fee") or 0.0) + (p.get("exit_fee") or 0.0) + (
            p.get("funding_paid") or 0.0
        )
        cumulative += pnl
        gross_cumulative += pnl + costs
        equity = starting_balance + cumulative
        peak = max(peak, equity)
        drawdown = equity - peak
        points.append({
            "closed_at": p.get("closed_at"),
            "symbol": p.get("symbol"),
            "trade_pnl": round(pnl, 4),
            "equity": round(equity, 2),
            "gross_equity": round(starting_balance + gross_cumulative, 2),
            "peak": round(peak, 2),
            "drawdown": round(drawdown, 2),
            "drawdown_pct": round(drawdown / peak * 100, 2) if peak else None,
            "won": pnl > 0,
        })
    return points


def trade_history(limit: int = 50, include_equity_curve: bool = False,
                  wallet: Optional[str] = None) -> dict:
    """Closed positions and the performance they add up to."""
    error = _use_wallet(wallet)
    if error:
        return error
    wallet, error = _wallet_or_error("reading history")
    if error:
        return error
    if not 1 <= int(limit) <= 500:
        return make_error(
            ErrorCode.INVALID_PARAMETER, f"limit must be 1-500, got {limit}"
        )

    _, settle_failures = settle(wallet)
    closed = store.list_positions(store.CLOSED)
    if not closed:
        return {
            "trades": [],
            "statistics": None,
            "note": "No closed positions yet — open one with paper_trade_open.",
            "simulation": _SIMULATION_NOTICE,
        }

    pnls = [p["realised_pnl"] or 0.0 for p in closed]
    wins = [v for v in pnls if v > 0]
    losses = [v for v in pnls if v < 0]
    fees = sum((p["entry_fee"] or 0.0) + (p["exit_fee"] or 0.0) for p in closed)
    funding = sum(p["funding_paid"] or 0.0 for p in closed)
    gross_profit, gross_loss = sum(wins), abs(sum(losses))

    # Equity curve in close order, for a drawdown that sees the sequence.
    ordered = sorted(
        (p for p in closed if p.get("closed_ms")), key=lambda p: p["closed_ms"]
    )
    cumulative, peak, worst = 0.0, 0.0, 0.0
    for p in ordered:
        cumulative += p["realised_pnl"] or 0.0
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)

    reasons: Dict[str, int] = {}
    for p in closed:
        reasons[p["close_reason"] or "unknown"] = (
            reasons.get(p["close_reason"] or "unknown", 0) + 1
        )

    return {
        "trades": _closed_rows(store.list_positions(store.CLOSED, limit=int(limit))),
        "statistics": {
            "trades": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else None,
            "net_pnl": round(sum(pnls), 4),
            "gross_profit": round(gross_profit, 4),
            "gross_loss": round(gross_loss, 4),
            "profit_factor": (
                None if not wins or not losses
                else round(gross_profit / gross_loss, 2)
            ),
            "avg_win": round(gross_profit / len(wins), 4) if wins else None,
            "avg_loss": round(gross_loss / len(losses), 4) if losses else None,
            "expectancy_per_trade": round(sum(pnls) / len(pnls), 4) if pnls else None,
            "best_trade": round(max(pnls), 4) if pnls else None,
            "worst_trade": round(min(pnls), 4) if pnls else None,
            "realised_drawdown": round(worst, 4),
            "total_fees_paid": round(fees, 4),
            "total_funding_paid": round(funding, 4),
            "costs_vs_gross": (
                None if not pnls else
                round((fees + funding) / max(abs(sum(pnls)) + fees + funding, 1e-9)
                      * 100, 1)
            ),
            "closed_by": reasons,
        },
        "unsettled_positions": settle_failures or None,
        "equity_curve": (
            _equity_curve(closed, wallet["starting_balance"])
            if include_equity_curve else None
        ),
        "curve_note": (
            "equity is after costs; gross_equity adds fees and funding back, "
            "so the gap between the two lines is what trading cost"
            if include_equity_curve else None
        ),
        "cost_note": (
            "realised_pnl is after every cost: the entry fee, the exit fee "
            "and funding. total_fees_paid and total_funding_paid show how "
            "much of the result they consumed."
        ),
        "display_hint": display_hints.TRADE_HISTORY,
        "simulation": _SIMULATION_NOTICE,
        "slippage": _SLIPPAGE_NOTICE,
    }


def wallet_names() -> dict:
    """Every simulated wallet that has a file, with enough to tell them apart.

    Deliberately cheap: one SQLite read per wallet and no network. Marking
    open positions live would mean a price fetch per symbol per wallet, so
    the figures here are the settled ones and `equity_excl_unrealised` says
    which part is missing. Ask for a wallet's status to price it live.

    Each name is a separate file, so the balances, positions, resting orders
    and history of one wallet are invisible to another. That is separation,
    not privacy: anything that can reach this server can name any wallet.
    """
    names = store.list_wallet_names()
    active = store.active_wallet()
    rows = []
    for name in names:
        selected = None if name == store.DEFAULT_WALLET else name
        store.select_wallet(selected)
        wallet = store.get_wallet()
        if not wallet:
            continue
        positions = store.list_positions()
        closed = [p for p in positions if p["status"] == store.CLOSED]
        realised = sum(p["realised_pnl"] or 0.0 for p in closed)
        margin = sum(p["margin"] for p in positions
                     if p["status"] == store.OPEN)
        held = sum(o["margin_held"] for o in store.list_orders(store.PENDING))
        rows.append({
            "wallet": name,
            "currency": wallet["currency"],
            "starting_balance": wallet["starting_balance"],
            "cash": round(wallet["cash"], 2),
            "margin_in_positions": round(margin, 2),
            "margin_on_resting_orders": round(held, 2),
            "equity_excl_unrealised": round(wallet["cash"] + margin + held, 2),
            "realised_pnl": round(realised, 2),
            "realised_return_pct": round(
                realised / wallet["starting_balance"] * 100, 2
            ) if wallet["starting_balance"] else None,
            "open_positions": len(positions) - len(closed),
            "closed_trades": len(closed),
            "pending_orders": len(store.list_orders(store.PENDING)),
            "created_at": wallet["created_at"],
            "note": wallet["note"],
        })
    store.select_wallet(None if active == store.DEFAULT_WALLET else active)

    return {
        "wallets": rows,
        "names": names,
        "default": store.DEFAULT_WALLET,
        "count": len(rows),
        "figures_note": (
            "equity_excl_unrealised is cash plus the margin sitting in open "
            "positions and resting orders. It does NOT include unrealised "
            "profit or loss, which needs a live price per symbol - ask for a "
            "wallet's status for that."
        ),
        "note": (
            "Pass `wallet` to any paper tool to work in one of these; omit it "
            f"for {store.DEFAULT_WALLET}. A name with no file yet is created "
            "by resetting a wallet with it."
        ),
        "scope": (
            "Separate balances, not separate accounts - every caller can "
            "name every wallet."
        ),
        "display_hint": display_hints.WALLETS_LISTED,
        "simulation": _SIMULATION_NOTICE,
    }

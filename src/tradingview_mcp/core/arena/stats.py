"""
Leaderboard numbers from an agent's recorded equity and its closed trades.

Pure functions over plain lists, so every number here can be checked by
hand. Each says what it is and when it is too thin to mean much: a Sharpe
ratio from three days of hourly points is mostly noise, and a 100% win rate
over two trades is two trades.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

HOURS_PER_YEAR = 24 * 365


def total_return_pct(start: float, end: float) -> Optional[float]:
    if not start:
        return None
    return (end - start) / start * 100


def max_drawdown_pct(values: Sequence[float]) -> float:
    """Largest fall from a running peak, as a positive percentage."""
    peak = None
    worst = 0.0
    for v in values:
        if peak is None or v > peak:
            peak = v
        if peak and peak > 0:
            worst = max(worst, (peak - v) / peak * 100)
    return worst


def hourly_returns(values: Sequence[float]) -> List[float]:
    return [
        (b - a) / a for a, b in zip(values, values[1:]) if a
    ]


def sharpe(values: Sequence[float]) -> Optional[float]:
    """Annualised Sharpe from hourly equity, risk-free 0. None under 48 points."""
    returns = hourly_returns(values)
    if len(returns) < 48:
        return None
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std == 0:
        return None
    return mean / std * math.sqrt(HOURS_PER_YEAR)


def trade_stats(closed: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Win rate, profit factor, average win/loss, fees, from closed positions."""
    pnls: List[float] = []
    fees = 0.0
    for p in closed:
        pnls.append(float(p.get("realised_pnl") or 0.0))
        fees += float(p.get("entry_fee") or 0.0) + float(p.get("exit_fee") or 0.0)
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    return {
        "trades": len(pnls),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else None,
        # None when nothing has lost yet: a ratio over zero losses is not a
        # number, and "infinite" after two winning trades says nothing.
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "avg_win": round(gross_win / len(wins), 2) if wins else None,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else None,
        "best": round(max(pnls), 2) if pnls else None,
        "worst": round(min(pnls), 2) if pnls else None,
        "fees_paid": round(fees, 2),
    }


def period_pnl(series: Sequence[Dict[str, Any]], period_ms: int,
               start_equity: float) -> List[Dict[str, Any]]:
    """Change in equity per period (hour or day), from the hourly series.

    Each period's change is its last value minus the previous period's last
    value (the starting balance for the first), so the changes add up to the
    total.
    """
    buckets: Dict[int, float] = {}
    for row in series:
        bucket = row["hour_ms"] - row["hour_ms"] % period_ms
        buckets[bucket] = float(row["equity"])  # rows are in time order
    out = []
    previous = start_equity
    for bucket in sorted(buckets):
        close = buckets[bucket]
        out.append({"period_ms": bucket, "equity": round(close, 2),
                    "pnl": round(close - previous, 2)})
        previous = close
    return out


def reliability_note(hours: int, trades: int) -> Optional[str]:
    if trades < 30 or hours < 24 * 14:
        return (
            f"{trades} closed trades over {hours} hours: too few to tell skill "
            "from luck. Look again after at least 30 trades and two weeks."
        )
    return None

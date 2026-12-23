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


# ── Skill or luck ─────────────────────────────────────────────────────────────

MIN_EDGE_HOURS = 72


def _log_returns(values: List[float]) -> List[float]:
    return [math.log(b / a) for a, b in zip(values, values[1:]) if a > 0 and b > 0]


def probabilistic_sharpe(returns: List[float]) -> Optional[float]:
    """Probability that the true Sharpe ratio is above zero (Bailey and
    Lopez de Prado), allowing for a short sample, skew and fat tails."""
    n = len(returns)
    if n < MIN_EDGE_HOURS:
        return None
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1)
    if var <= 0:
        return None
    sd = math.sqrt(var)
    sr = mean / sd
    skew = sum(((r - mean) / sd) ** 3 for r in returns) / n
    kurt = sum(((r - mean) / sd) ** 4 for r in returns) / n
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return None
    z = sr * math.sqrt(n - 1) / math.sqrt(denom)
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bootstrap_beats(excess: List[float], block: int = 24, draws: int = 2000,
                    seed: int = 7) -> Optional[float]:
    """Share of block-bootstrap resamples whose mean excess return is above
    zero. Blocks of a day keep the hour-to-hour dependence of the series."""
    import random

    n = len(excess)
    if n < MIN_EDGE_HOURS:
        return None
    rng = random.Random(seed)
    block = max(1, min(block, n // 3))
    above = 0
    for _ in range(draws):
        total, count = 0.0, 0
        while count < n:
            start = rng.randrange(n)
            for i in range(block):
                if count >= n:
                    break
                total += excess[(start + i) % n]
                count += 1
        if total > 0:
            above += 1
    return above / draws


MIN_EDGE_TRADES = 10


def edge(agent_series: List[Dict[str, Any]], bench_series: List[Dict[str, Any]],
         competitors: int = 1, trades: Optional[int] = None) -> Dict[str, Any]:
    """Evidence that an agent beats holding the benchmark, on matching hours."""
    bench = {r["hour_ms"]: float(r["equity"]) for r in bench_series}
    pairs = [(float(r["equity"]), bench[r["hour_ms"]])
             for r in agent_series if r["hour_ms"] in bench]
    hours = len(pairs)
    if hours <= MIN_EDGE_HOURS:
        return {"hours": hours, "read": f"needs more than {MIN_EDGE_HOURS} hours "
                                         f"of data, has {hours}"}
    mine = _log_returns([a for a, _ in pairs])
    theirs = _log_returns([b for _, b in pairs])
    excess = [a - b for a, b in zip(mine, theirs)]
    beats = bootstrap_beats(excess)
    psr = probabilistic_sharpe(mine)
    # With several agents, the best of them looks good by chance alone, so
    # the bar for "strong" rises with the number competing (Bonferroni).
    strong = 1 - 0.05 / max(1, competitors)
    if beats is None:
        read = "not enough data"
    elif beats >= strong:
        read = "strong evidence it beats holding BTC"
    elif beats >= 0.80:
        read = "some evidence it beats holding BTC, not conclusive"
    elif beats <= 1 - strong:
        read = "strong evidence it does worse than holding BTC"
    else:
        read = "no evidence either way yet: could be luck"
    # A smooth curve from two or three trades resamples as a sure thing; it is
    # not. Hourly returns say little until there are enough decisions behind them.
    few = trades is not None and trades < MIN_EDGE_TRADES
    if few and read.startswith(("strong", "some")):
        ahead = "ahead of" if "beats" in read else "behind"
        read = (f"{ahead} holding BTC so far, but on {trades} closed trade(s): "
                f"too few to call it skill (needs {MIN_EDGE_TRADES})")
    out = {
        "hours": hours,
        # Withheld under the trade minimum: "beats BTC in 99% of resamples"
        # next to three trades reads as a verdict it is not.
        "p_beats_buy_and_hold": round(beats, 3) if beats is not None and not few else None,
        "p_sharpe_above_zero": round(psr, 3) if psr is not None and not few else None,
        "bar_for_strong": round(strong, 4),
        "read": read,
    }
    if few:
        out["withheld"] = (f"the probabilities are shown from {MIN_EDGE_TRADES} "
                           f"closed trades; {trades} so far")
    return out
